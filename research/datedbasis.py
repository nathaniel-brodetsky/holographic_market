#!/usr/bin/env python3
"""
datedbasis.py -- quarterly (dated) futures on public data, hourly: the basis, cash-and-carry, and same-expiry spreads
across venues.

  download  Binance USDT-M and COIN-M quarterlies (the continuous CURRENT_QUARTER / NEXT_QUARTER series, split by
            expiry), their index prices, perps and funding; Deribit, OKX (inverse and USDT) and Bybit (inverse and
            USDC) quarterlies by expiry, where the venue still serves expired contracts
  coverage  what came back: contracts per venue, hours, and how close each contract was to its index in its last hour
            (a contract that does not converge is either mis-dated or bad data)
  basis     annualised basis of the front quarterly by quarter, next to perp funding
  carry     long spot (index) / short a quarterly. Enter when the annualised basis clears a threshold; hold to expiry,
            or exit early once most of it has been earned. Against: holding the perp carry (long spot / short perp)
            over the same hours, and a switch that hedges the spot with whichever pays more ("hold while it pays")
  datedx    same coin, same expiry, two venues: short the rich future, long the cheap one, hold until the spread closes
            or both settle (they converge to their own indices at the same minute)
  selftest  synthetic data with known answers

  python research/datedbasis.py download --since 2021-01-01
  python research/datedbasis.py coverage
  python research/datedbasis.py basis
  python research/datedbasis.py carry --fee-spot 7.5 --fee-fut 5 --fee-deliv 2 --slip-bp 1
  python research/datedbasis.py datedx --fee-fut 5 --fee-deliv 2 --slip-bp 1
  python research/datedbasis.py risk --venues binance_cm,deribit,bybit_inv --symbols BTC,ETH --fin 7
  python research/datedbasis.py selftest

P&L is in bp of notional per leg. Basis b = 1e4 ln(F / index); annualised = b / years to expiry. Decisions use the
close of hour t, P&L starts at t+1. Nothing here sends orders.
"""
from __future__ import annotations

import argparse
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from numba import njit
except ImportError:                                            # pragma: no cover
    def njit(*a, **k):
        return (lambda f: f) if not (a and callable(a[0])) else a[0]

HOUR = 3_600_000
YEAR_S = 365.25 * 86400
BASES = "BTC,ETH,SOL,XRP,BNB,ADA,LINK,DOT,LTC,BCH,DOGE"
VENUES = ("binance_um", "binance_cm", "deribit", "okx_inv", "okx_lin", "bybit_inv", "bybit_usdc")
INVERSE = {"binance_cm", "deribit", "okx_inv", "bybit_inv"}
MON = "JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC".split()
BYBIT_CODE = {3: "H", 6: "M", 9: "U", 12: "Z"}


# ── calendar ───────────────────────────────────────────────────────────────────
def _last_friday(y: int, m: int) -> pd.Timestamp:
    d = pd.Timestamp(year=y, month=m, day=1) + pd.offsets.MonthEnd(0)
    while d.weekday() != 4:
        d -= pd.Timedelta(days=1)
    return d + pd.Timedelta(hours=8)


def _quarterlies(lo: pd.Timestamp, hi: pd.Timestamp) -> list[pd.Timestamp]:
    """Quarterly expiries (last Friday of Mar/Jun/Sep/Dec, 08:00 UTC) from a little before lo to well after hi."""
    out = [_last_friday(y, m) for y in range(lo.year - 1, hi.year + 2) for m in (3, 6, 9, 12)]
    return sorted(e for e in out if lo - pd.Timedelta(days=100) <= e <= hi + pd.Timedelta(days=400))


# ── download ───────────────────────────────────────────────────────────────────
def _ex(name: str):
    import ccxt
    e = getattr(ccxt, name)({"enableRateLimit": True, "timeout": 30_000})
    for k in range(4):
        try:
            e.load_markets()
            return e
        except Exception as err:                               # noqa: BLE001
            print(f"  {name}: load_markets failed ({type(err).__name__}), retry {k + 1}", flush=True)
            time.sleep(5 * (k + 1))
    raise SystemExit(f"{name}: cannot load markets")


def _retry(fn, *args, tries: int = 4, **kw):
    """Retry network trouble only; an exchange error (no such contract, bad parameter) is raised at once."""
    import ccxt
    for k in range(tries):
        try:
            return fn(*args, **kw)
        except Exception as err:                               # noqa: BLE001
            if k == tries - 1 or not isinstance(err, ccxt.NetworkError):
                raise
            time.sleep(30 if isinstance(err, ccxt.DDoSProtection) else 3 * (k + 1))
    return None


def _save(df: pd.DataFrame, path: Path) -> int:
    df = df.drop_duplicates("ts", keep="last").sort_values("ts")
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return len(df)


def _bn_klines(fn, params: dict, since: int, now: int) -> pd.DataFrame:
    rows, t = [], since
    while t < now:
        end = min(t + 1_500 * HOUR - 1, now)
        rows += _retry(fn, {**params, "interval": "1h", "startTime": t, "endTime": end, "limit": 1500}) or []
        t = end + 1
    return pd.DataFrame([(int(x[0]), float(x[4]), float(x[5])) for x in rows], columns=["ts", "close", "vol"])


def _bn_funding(fn, symbol: str, since: int, now: int) -> pd.DataFrame:
    rows, t = [], since
    while t < now:
        end = min(t + 2_500 * HOUR - 1, now)
        rows += _retry(fn, {"symbol": symbol, "startTime": t, "endTime": end, "limit": 1000}) or []
        t = end + 1
    return pd.DataFrame([(int(r["fundingTime"]), float(r["fundingRate"])) for r in rows], columns=["ts", "rate"])


def _split_by_expiry(frames: list[tuple[pd.DataFrame, int]]) -> dict[pd.Timestamp, pd.DataFrame]:
    """Continuous CURRENT_QUARTER (rank 0) / NEXT_QUARTER (rank 1) candles -> one frame per expiry. A candle that opens
    at t belongs to the first quarterly expiry after t (rank 0) or the one after that (rank 1)."""
    parts = []
    for df, rank in frames:
        if not len(df):
            continue
        t = pd.to_datetime(df.ts, unit="ms")
        E = np.array(_quarterlies(t.min(), t.max()), dtype="datetime64[ns]")
        i = np.searchsorted(E, t.to_numpy(), side="right") + rank
        d = df.copy()
        d["exp"] = E[np.minimum(i, len(E) - 1)]
        parts.append(d)
    if not parts:
        return {}
    allp = pd.concat(parts)
    return {pd.Timestamp(e): g[["ts", "close", "vol"]] for e, g in allp.groupby("exp")}


def _job_binance(a, root: Path, since: int) -> str:
    e = _ex("binance")
    now = e.milliseconds()
    for b in _bases(a):
        for venue, kl, ix, fr, pair, perp_sym in (
                ("binance_um", e.fapiPublicGetContinuousKlines, e.fapiPublicGetIndexPriceKlines, e.fapiPublicGetFundingRate,
                 f"{b}USDT", f"{b}USDT"),
                ("binance_cm", e.dapiPublicGetContinuousKlines, e.dapiPublicGetIndexPriceKlines, e.dapiPublicGetFundingRate,
                 f"{b}USD", f"{b}USD_PERP")):
            msg, d = [f"{venue:10s} {b:5s}"], root / venue
            try:
                q = [(_bn_klines(kl, {"pair": pair, "contractType": ct}, since, now), r)
                     for r, ct in enumerate(("CURRENT_QUARTER", "NEXT_QUARTER"))]
                by = _split_by_expiry(q)
                for E, g in by.items():
                    _save(g, d / f"{b}_{E:%y%m%d}.csv.gz")
                msg.append(f"quarterlies {len(by)}" + (f" ({min(by):%Y-%m}..{max(by):%Y-%m})" if by else ""))
            except Exception as err:                           # noqa: BLE001
                msg.append(f"quarterlies ERROR {type(err).__name__}: {str(err)[:80]}")
            for label, fn in (("index", lambda: _bn_klines(ix, {"pair": pair}, since, now)),
                              ("perp", lambda: _bn_klines(kl, {"pair": pair, "contractType": "PERPETUAL"}, since, now)),
                              ("funding", lambda: _bn_funding(fr, perp_sym, since, now))):
                try:
                    n = _save(fn(), d / f"{b}_{label}.csv.gz")
                    msg.append(f"{label} {n:,}")
                except Exception as err:                       # noqa: BLE001
                    msg.append(f"{label} ERROR {type(err).__name__}: {str(err)[:60]}")
            print("  " + " ".join(msg), flush=True)
    return "binance: done"


def _job_deribit(a, root: Path, since: int) -> str:
    e = _ex("deribit")
    now = e.milliseconds()
    lo = pd.Timestamp(since, unit="ms")
    hi = pd.Timestamp(now, unit="ms")
    for b in (x for x in _bases(a) if x in ("BTC", "ETH")):
        names = {}
        for expired in ("true", "false"):
            try:
                r = _retry(e.publicGetGetInstruments, {"currency": b, "kind": "future", "expired": expired}) or {}
                for x in r.get("result", []):
                    if x.get("settlement_period") != "perpetual":
                        names[x["instrument_name"]] = pd.Timestamp(int(x["expiration_timestamp"]), unit="ms")
            except Exception as err:                           # noqa: BLE001
                print(f"  deribit {b}: instruments ({expired}) ERROR {type(err).__name__}", flush=True)
        for E in _quarterlies(lo, hi):                        # names the venue no longer lists
            names.setdefault(f"{b}-{E.day}{MON[E.month - 1]}{E:%y}", E)
        qs = set(_quarterlies(lo, hi))
        got = 0
        for name, E in sorted(names.items(), key=lambda kv: kv[1]):
            if E not in qs or E < lo:
                continue
            rows, t = [], max(since, int((E - pd.Timedelta(days=400)).value // 1_000_000))
            end_all = min(int(E.value // 1_000_000), now)
            try:
                while t < end_all:
                    end = min(t + 1_000 * HOUR, end_all)
                    r = (_retry(e.publicGetGetTradingviewChartData, {"instrument_name": name, "start_timestamp": t,
                                                                     "end_timestamp": end, "resolution": "60"}) or {})
                    res = r.get("result", {}) or {}
                    if res.get("status") == "ok" and res.get("ticks"):
                        rows += list(zip(res["ticks"], res["close"], res.get("volume", [0] * len(res["ticks"]))))
                    t = end + 1
            except Exception as err:                           # noqa: BLE001
                import ccxt
                if isinstance(err, ccxt.NetworkError):
                    print(f"  deribit {name}: ERROR {type(err).__name__}: {str(err)[:80]}", flush=True)
            if rows:
                got += 1
                _save(pd.DataFrame(rows, columns=["ts", "close", "vol"]).astype({"ts": "int64"}),
                      root / "deribit" / f"{b}_{E:%y%m%d}.csv.gz")
        print(f"  deribit    {b:5s} quarterlies {got}", flush=True)
    return "deribit: done"


def _job_okx(a, root: Path, since: int) -> str:
    e = _ex("okx")
    now = e.milliseconds()
    lo, hi = pd.Timestamp(since, unit="ms"), pd.Timestamp(now, unit="ms")
    for b in _bases(a):
        for venue, quote in (("okx_inv", "USD"), ("okx_lin", "USDT")):
            got, missing = 0, 0
            for E in _quarterlies(lo, hi):
                if E < lo or E > hi + pd.Timedelta(days=200):
                    continue
                inst = f"{b}-{quote}-{E:%y%m%d}"
                rows, after = [], min(int(E.value // 1_000_000) + HOUR, now)
                try:
                    for _ in range(120):
                        r = _retry(e.publicGetMarketHistoryCandles, {"instId": inst, "bar": "1H", "after": str(after),
                                                                     "limit": "100"}) or {}
                        data = r.get("data") or []
                        if not data:
                            break
                        rows += [(int(x[0]), float(x[4]), float(x[5])) for x in data]
                        after = min(int(x[0]) for x in data)
                        if after <= since:
                            break
                except Exception:                              # noqa: BLE001  (instrument never existed)
                    pass
                if rows:
                    got += 1
                    _save(pd.DataFrame(rows, columns=["ts", "close", "vol"]), root / venue / f"{b}_{E:%y%m%d}.csv.gz")
                else:
                    missing += 1
            print(f"  {venue:10s} {b:5s} quarterlies {got} (none returned for {missing})", flush=True)
    return "okx: done"


def _job_bybit(a, root: Path, since: int) -> str:
    e = _ex("bybit")
    now = e.milliseconds()
    lo, hi = pd.Timestamp(since, unit="ms"), pd.Timestamp(now, unit="ms")
    for b in _bases(a):
        for venue, cat in (("bybit_inv", "inverse"), ("bybit_usdc", "linear")):
            got = 0
            for E in _quarterlies(lo, hi):
                if E < lo or E > hi + pd.Timedelta(days=200):
                    continue
                syms = ([f"{b}USD{BYBIT_CODE[E.month]}{E:%y}"] if cat == "inverse" else
                        [f"{b}-{E:%d}{MON[E.month - 1]}{E:%y}", f"{b}-{E.day}{MON[E.month - 1]}{E:%y}"])
                for sym in dict.fromkeys(syms):
                    rows, t = [], max(since, int((E - pd.Timedelta(days=400)).value // 1_000_000))
                    end_all = min(int(E.value // 1_000_000), now)
                    try:
                        while t < end_all:
                            end = min(t + 999 * HOUR, end_all)
                            r = _retry(e.publicGetV5MarketKline, {"category": cat, "symbol": sym, "interval": "60",
                                                                  "start": t, "end": end, "limit": 1000}) or {}
                            rows += [(int(x[0]), float(x[4]), float(x[5])) for x in (r.get("result") or {}).get("list", [])]
                            t = end + 1
                    except Exception:                          # noqa: BLE001
                        rows = []
                    if rows:
                        got += 1
                        _save(pd.DataFrame(rows, columns=["ts", "close", "vol"]), root / venue / f"{b}_{E:%y%m%d}.csv.gz")
                        break
            print(f"  {venue:10s} {b:5s} quarterlies {got}", flush=True)
    return "bybit: done"


def cmd_download(a) -> int:
    root = Path(a.data).expanduser()
    since = int(pd.Timestamp(a.since).value // 1_000_000)
    jobs = {"binance": _job_binance, "deribit": _job_deribit, "okx": _job_okx, "bybit": _job_bybit}
    want = [v.strip() for v in a.sources.split(",") if v.strip() in jobs]
    with ThreadPoolExecutor(max_workers=len(want)) as ex:     # one thread per venue: each keeps its own rate limit
        futs = {v: ex.submit(jobs[v], a, root, since) for v in want}
        for v, f in futs.items():
            try:
                print(f.result(), flush=True)
            except Exception as err:                           # noqa: BLE001
                print(f"{v}: FAILED {type(err).__name__}: {str(err)[:120]}", flush=True)
    return 0


# ── loading ────────────────────────────────────────────────────────────────────
def _bases(a):
    return [x.strip() for x in a.symbols.split(",") if x.strip()]


def _load(path: Path, col: str = "close") -> pd.Series:
    if not path.exists():
        return pd.Series(dtype=float)
    df = pd.read_csv(path)
    if not len(df):
        return pd.Series(dtype=float)
    s = pd.Series(df[col].astype(float).to_numpy(), index=pd.to_datetime(df.ts.astype("int64"), unit="ms"))
    return s[~s.index.duplicated(keep="last")].sort_index()


def _hourly(s: pd.Series) -> pd.Series:
    if not len(s):
        return s
    h = s.groupby(s.index.floor("h")).last()
    return h[h > 0]


def _contracts(root: Path, venue: str, b: str) -> dict:
    out = {}
    for p in sorted((root / venue).glob(f"{b}_[0-9]*.csv.gz")):
        m = re.match(rf"{re.escape(b)}_(\d{{6}})\.csv\.gz$", p.name)
        if not m:
            continue
        E = pd.to_datetime(m.group(1), format="%y%m%d") + pd.Timedelta(hours=8)
        s = _hourly(_load(p))
        s = s[s.index < E]                                    # bars that close by the expiry
        if len(s) >= 48:
            out[E] = s
    return out


def _contract_vol(root: Path, venue: str, b: str, E: pd.Timestamp) -> pd.Series:
    v = _load(root / venue / f"{b}_{E:%y%m%d}.csv.gz", "vol")
    return v.groupby(v.index.floor("h")).sum() if len(v) else v


def _ref(root: Path, venue: str, b: str):
    order = ("binance_cm", "binance_um") if venue in INVERSE else ("binance_um", "binance_cm")
    for v in order:
        s = _hourly(_load(root / v / f"{b}_index.csv.gz"))
        if len(s):
            return s, v
    return pd.Series(dtype=float), None


def _funding_paid(f: pd.Series, grid: pd.DatetimeIndex) -> np.ndarray:
    """Funding received by a short perp in each hourly bar, bp (print at T is booked into the bar containing T)."""
    paid = np.zeros(len(grid))
    if len(f):
        pos = grid.searchsorted(f.index.floor("h"), side="left")
        ok = (pos < len(grid)) & (grid[np.minimum(pos, len(grid) - 1)] == f.index.floor("h"))
        np.add.at(paid, pos[ok], 1e4 * f.to_numpy()[ok])
    return paid


def _matrix(root: Path, venue: str, b: str, guard_h: int = 0, max_ann: float = 0.0):
    """Hourly grid; basis bp B[t, k] and years to expiry TAU[t, k] for every contract k; last bar of each contract;
    whether that bar is the one that settles; the reference index; and which index was used.
    guard_h > 0: the last guard_h hours before every expiry are dropped for ALL contracts of the venue (the continuous
    Binance series can already show the next contract there, and a future's last prints track an average, not the
    index), and a contract that settles is marked at basis 0 in its last bar: it settles on the average index and the
    spot is sold over the same window.
    max_ann > 0: prints whose annualised basis is beyond +-max_ann %/yr with more than a week left are dropped as bad
    data (a stale or broken print on a thin contract, not a price anyone could trade).
    VOL[t, k]: traded volume of contract k in bar t (0 = no trade: its close is an old price)."""
    C = _contracts(root, venue, b)
    I, refv = _ref(root, venue, b)
    if not C or not len(I):
        return None
    exps = sorted(C)
    lo = max(min(s.index.min() for s in C.values()), I.index.min())
    hi = min(max(s.index.max() for s in C.values()), I.index.max())
    if hi - lo < pd.Timedelta(days=30):
        return None
    grid = pd.date_range(lo, hi, freq="h")
    Iv = I.reindex(grid).ffill(limit=2).to_numpy()
    T, K = len(grid), len(exps)
    B = np.full((T, K), np.nan)
    TAU = np.full((T, K), np.nan)
    VOL = np.zeros((T, K))
    LAST = np.full(K, -1, np.int64)
    SETOK = np.zeros(K, np.bool_)
    for k, E in enumerate(exps):
        s = C[E]
        s = s[(s.index >= lo) & (s.index <= hi)]
        if len(s) < 48:
            continue
        i0, i1 = grid.searchsorted(s.index.min()), grid.searchsorted(s.index.max())
        F = s.reindex(grid).ffill(limit=3).to_numpy()
        with np.errstate(invalid="ignore", divide="ignore"):
            bk = 1e4 * np.log(F / Iv)
        bk[:i0] = np.nan
        bk[i1 + 1:] = np.nan
        TAU[:, k] = ((E - (grid + pd.Timedelta(hours=1))).total_seconds() / YEAR_S).to_numpy()
        if max_ann > 0:
            with np.errstate(invalid="ignore", divide="ignore"):
                bad = (np.abs(bk / 1e4 / TAU[:, k] * 100) > max_ann) & (TAU[:, k] > 7 / 365.25)
            bk[bad] = np.nan
        B[:, k] = bk
        VOL[:, k] = _contract_vol(root, venue, b, E).reindex(grid).fillna(0).to_numpy()
        LAST[k] = i1
        SETOK[k] = s.index.max() >= E - pd.Timedelta(hours=3)  # last bar closes within 2 h of the expiry
    keep = LAST >= 0
    B, TAU, VOL, LAST, SETOK = B[:, keep], TAU[:, keep], VOL[:, keep], LAST[keep], SETOK[keep]
    exps = [e for e, k in zip(exps, keep) if k]
    if guard_h > 0:
        for k, E in enumerate(exps):
            if SETOK[k]:
                w = (grid >= E - pd.Timedelta(hours=guard_h)) & (grid < E)
                B[w, :] = np.nan
                B[LAST[k], k] = 0.0
    return {"grid": grid, "B": B, "TAU": TAU, "VOL": VOL, "LAST": LAST, "SETOK": SETOK, "exps": exps, "I": Iv,
            "ref": refv}


def _perp_inputs(root: Path, venue: str, b: str, grid: pd.DatetimeIndex, Iv: np.ndarray):
    """The perp hedge on Binance (COIN-M for inverse venues, USDT-M otherwise): funding received by a short in each
    bar (bp) and the perp's basis to the same index (bp)."""
    pv = "binance_cm" if venue in INVERSE else "binance_um"
    P = _hourly(_load(root / pv / f"{b}_perp.csv.gz"))
    f = _load(root / pv / f"{b}_funding.csv.gz", "rate")
    if not len(P) or not len(f):
        return None
    Pv = P.reindex(grid).ffill(limit=3).to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        pb = 1e4 * np.log(Pv / Iv)
    fpay = _funding_paid(f, grid)
    fc = pd.Series(fpay).rolling(168, min_periods=24).sum().to_numpy() * (8760 / 168) / 100   # trailing 7 d, %/yr
    fc30 = pd.Series(fpay).rolling(720, min_periods=168).sum().to_numpy() * (8760 / 720) / 100
    return {"pb": pb, "fpay": fpay, "fc": fc, "fc30": fc30, "venue": pv}


# ── simulation cores ───────────────────────────────────────────────────────────
@njit(cache=True)
def _carry_core(B, Bd, TAU, LAST, SETOK, entry_ann, exit_ann, pick_best, dmin_y, c_in, c_out, c_settle):
    """Long spot / short one quarterly at a time. Flat: among contracts with data and at least dmin_y years left, take
    the front one (pick_best=0) or the one with the highest annualised basis (1); enter if it clears entry_ann (%/yr).
    In: mark to market -(b_t - b_prev); settle at the contract's last bar; exit early if exit_ann > -1e8 and the
    annualised basis falls to exit_ann with more than a day left. Decisions read Bd (B, or B seen late); fills and
    marks use B. Returns hourly P&L and per-trade records."""
    T, K = B.shape
    pnl = np.zeros(T)
    t_in = np.zeros(T, np.int64)
    t_out = np.zeros(T, np.int64)
    k_of = np.zeros(T, np.int64)
    ann_in = np.zeros(T)
    gross = np.zeros(T)
    how = np.zeros(T, np.int64)                                # 1 settled, 2 early exit, 3 data ended early
    pos, n, bprev = -1, 0, 0.0
    for t in range(1, T):
        if pos >= 0:
            bn = B[t, pos]
            if not np.isnan(bn):
                pnl[t] -= bn - bprev
                gross[n] -= bn - bprev
                bprev = bn
            if t >= LAST[pos]:
                c = c_settle if SETOK[pos] else c_out
                pnl[t] -= c
                t_out[n] = t
                how[n] = 1 if SETOK[pos] else 3
                n += 1
                pos = -1
                continue
            bd = Bd[t, pos]
            if exit_ann > -1e8 and not np.isnan(bd) and not np.isnan(bn) and TAU[t, pos] > 1.0 / 365:
                if bd / 1e4 / TAU[t, pos] * 100 <= exit_ann:
                    pnl[t] -= c_out
                    t_out[n] = t
                    how[n] = 2
                    n += 1
                    pos = -1
            continue
        best, best_v = -1, -1e18
        for k in range(K):
            if t >= LAST[k] or np.isnan(B[t, k]) or np.isnan(Bd[t, k]) or TAU[t, k] < dmin_y:
                continue
            v = -TAU[t, k] if pick_best == 0 else Bd[t, k] / 1e4 / TAU[t, k] * 100
            if v > best_v:
                best, best_v = k, v
        if best < 0:
            continue
        a_ = Bd[t, best] / 1e4 / TAU[t, best] * 100
        if a_ >= entry_ann:
            pos = best
            bprev = B[t, best]
            pnl[t] -= c_in
            t_in[n] = t
            k_of[n] = best
            ann_in[n] = a_
            gross[n] = 0.0
    if pos >= 0:
        pnl[T - 1] -= c_out
        t_out[n] = T - 1
        how[n] = 3
        n += 1
    return pnl, t_in[:n], t_out[:n], k_of[:n], ann_in[:n], gross[:n], how[:n]


@njit(cache=True)
def _perp_core(pb, fpay):
    """Long spot / short perp all the time: funding received minus the change of the perp's basis."""
    T = pb.shape[0]
    pnl = np.zeros(T)
    prev = pb[0]
    for t in range(1, T):
        pnl[t] += fpay[t]
        if not np.isnan(pb[t]):
            if not np.isnan(prev):
                pnl[t] -= pb[t] - prev
            prev = pb[t]
    return pnl


@njit(cache=True)
def _switch_core(B, Bd, TAU, LAST, SETOK, pb, fpay, fc, hurdle, dmin_y, c_switch, c_settle, dec, VOL, front_only):
    """Always long spot; hedge with the perp, or with the quarterly paying the most when its annualised basis beats the
    trailing 7-day funding (annualised) by `hurdle` %/yr; back to the perp when it falls below funding - hurdle, or at
    settlement. Returns hourly P&L and the share of hours hedged with a quarterly."""
    T, K = B.shape
    pnl = np.zeros(T)
    k_ = -1
    bprev = 0.0
    pprev = pb[0]
    dated_h = 0
    switches = 0
    for t in range(1, T):
        if k_ < 0:
            pnl[t] += fpay[t]
            if not np.isnan(pb[t]) and not np.isnan(pprev):
                pnl[t] -= pb[t] - pprev
        else:
            dated_h += 1
            bn = B[t, k_]
            if not np.isnan(bn):
                pnl[t] -= bn - bprev
                bprev = bn
            if t >= LAST[k_]:
                pnl[t] -= c_settle
                k_ = -1
                switches += 1
        if not np.isnan(pb[t]):
            pprev = pb[t]
        if np.isnan(fc[t]) or not dec[t]:
            continue
        if k_ < 0:
            best, best_v = -1, -1e18
            for k in range(K):
                if t >= LAST[k] or np.isnan(B[t, k]) or np.isnan(Bd[t, k]) or TAU[t, k] < dmin_y:
                    continue
                v = Bd[t, k] / 1e4 / TAU[t, k] * 100
                if front_only:
                    if best < 0 or TAU[t, k] < TAU[t, best]:
                        best, best_v = k, v
                elif v > best_v:
                    best, best_v = k, v
            if best >= 0 and VOL[t, best] <= 0:                 # no trade in the bar: its close is an old price
                best = -1
            if best >= 0 and best_v - fc[t] >= hurdle:
                k_ = best
                bprev = B[t, best]
                pnl[t] -= c_switch
                switches += 1
        elif not np.isnan(Bd[t, k_]) and TAU[t, k_] > 1.0 / 365 and VOL[t, k_] > 0:
            if Bd[t, k_] / 1e4 / TAU[t, k_] * 100 < fc[t] - hurdle:
                pnl[t] -= c_switch
                k_ = -1
                switches += 1
    return pnl, dated_h / max(T - 1, 1), switches


@njit(cache=True)
def _x_core(s, sdec, can_enter, has_data, last, settles, entry, exitb, c_in, c_out, c_settle):
    """Two futures with the same expiry on two venues; s = 1e4 ln(F_A / F_B). Enter at the close of t when can_enter
    and |sdec| >= entry: d = +1 short A / long B. P&L from t+1: -d * ds. Exit when d * sdec <= exitb, when a quote is
    missing, or at the last common bar (settlement when `settles`). sdec = s, or s seen late."""
    T = s.shape[0]
    pnl = np.zeros(T)
    t_in = np.zeros(T, np.int64)
    t_out = np.zeros(T, np.int64)
    dirs = np.zeros(T, np.int64)
    s_in = np.zeros(T)
    pos, n = 0, 0
    for t in range(1, T):
        if t > last:
            break
        if pos != 0:
            pnl[t] -= pos * (s[t] - s[t - 1])
            if t == last:
                pnl[t] -= c_settle if settles else c_out
                t_out[n] = t
                n += 1
                pos = 0
                continue
            if not has_data[t] or pos * sdec[t] <= exitb:
                pnl[t] -= c_out
                t_out[n] = t
                n += 1
                pos = 0
            continue
        if can_enter[t] and t < last and abs(sdec[t]) >= entry:
            pos = 1 if sdec[t] > 0 else -1
            pnl[t] -= c_in
            t_in[n] = t
            dirs[n] = pos
            s_in[n] = s[t]
    return pnl, t_in[:n], t_out[:n], dirs[:n], s_in[:n]


# ── reports ────────────────────────────────────────────────────────────────────
def _fmt():
    pd.set_option("display.width", 260)
    pd.set_option("display.max_columns", 40)
    pd.set_option("display.max_rows", 2000)
    pd.set_option("display.float_format", lambda x: f"{x:,.2f}")


def _venues(a):
    return [v for v in a.venues.split(",") if v in VENUES]


def cmd_coverage(a) -> int:
    """Contracts per venue, and whether each one converged. In its last minutes a future tracks its settlement price,
    which is an AVERAGE of the venue's index over the last 30 or 60 minutes, not the index at 08:00; so the last close
    is compared with the index close and with two hourly-data proxies of those averages. Raw data, no guard window."""
    root = Path(a.data).expanduser()
    g_h = a.guard_h
    rows, per = [], []
    for v in _venues(a):
        for b in _bases(a):
            M = _matrix(root, v, b)
            if M is None:
                continue
            I, Bm = M["I"], M["B"]
            got, edge, tails = [], [], []
            for k in range(len(M["exps"])):
                L = M["LAST"][k]
                bl = Bm[L, k]
                if not M["SETOK"][k] or L < 1 or not np.isfinite(bl) or not np.isfinite(I[L - 1]):
                    continue
                F = I[L] * np.exp(bl / 1e4)
                c = (bl, 1e4 * np.log(F / (0.5 * (I[L - 1] + I[L]))), 1e4 * np.log(F / (0.25 * I[L - 1] + 0.75 * I[L])))
                got.append(c)
                j = L - g_h
                if j > 0 and np.isfinite(Bm[j, k]):
                    edge.append(abs(Bm[j, k]))
                run = 0
                for x_ in Bm[max(L - 72, 0):L + 1, k][::-1]:     # hours at the end with |b| > 30 bp
                    if np.isfinite(x_) and abs(x_) > 30:
                        run += 1
                    else:
                        break
                tails.append(run)
                per.append({"venue": v, "sym": b, "expiry": f"{M['exps'][k]:%Y-%m-%d}", "vs_close": c[0],
                            "vs_1h_avg": c[1], "vs_30m_avg": c[2], "best": min(abs(c[1]), abs(c[2])),
                            "index_last_h_bp": 1e4 * np.log(I[L] / I[L - 1]), "bad_tail_h": run,
                            "last_12h_bp": " ".join(f"{x_:.0f}" for x_ in Bm[max(L - 11, 0):L + 1, k])})
            G = np.abs(np.array(got)) if got else np.full((1, 3), np.nan)
            best = np.nanmin(G[:, 1:], axis=1)
            Mg = _matrix(root, v, b, g_h)                      # outside the expiry windows
            Mf = _matrix(root, v, b, g_h, a.max_ann)
            n_bad = int(np.isfinite(Mg["B"]).sum() - np.isfinite(Mf["B"]).sum())
            dB = np.abs(np.diff(Mg["B"], axis=0))
            jumps = int(np.nansum(dB > 50))
            K_ = Mg["B"].shape[1]
            dup = int(sum(np.nansum((Mg["B"][:, k] == Mg["B"][:, k + 1]) & np.isfinite(Mg["B"][:, k]))
                          for k in range(K_ - 1)))
            if jumps:
                ti, ki = np.unravel_index(np.nanargmax(np.where(np.isfinite(dB), dB, -1)), dB.shape)
                jtxt = (f"{Mg['grid'][ti + 1]:%Y-%m-%d %H}h {Mg['exps'][ki]:%y%m%d} "
                        f"{Mg['B'][ti, ki]:.0f}->{Mg['B'][ti + 1, ki]:.0f}")
            else:
                jtxt = ""
            yj = pd.Series((dB > 50).sum(axis=1), index=Mg["grid"][1:]).groupby(Mg["grid"][1:].year).sum()
            rows_extra = {"jumps>50bp": jumps, "jumps_by_year": " ".join(f"{y % 100}:{n}" for y, n in yj.items() if n),
                          "largest_jump": jtxt, "same_price_h": dup, f"bad_prints(>{a.max_ann:g}%)": n_bad,
                          "no_trade_h_%": 100 * float(((Mg["VOL"] <= 0) & np.isfinite(Mg["B"])).sum()
                                                      / max(np.isfinite(Mg["B"]).sum(), 1))}
            rows.append({"venue": v, "sym": b, "index": M["ref"], "contracts": len(M["exps"]),
                         "first": f"{M['exps'][0]:%Y-%m-%d}", "last": f"{M['exps'][-1]:%Y-%m-%d}",
                         "not_settled": int((~M["SETOK"]).sum()),
                         "vs_close_med": float(np.nanmedian(G[:, 0])), "vs_1h_avg_med": float(np.nanmedian(G[:, 1])),
                         "vs_30m_avg_med": float(np.nanmedian(G[:, 2])), "best_max": float(np.nanmax(best)),
                         f"at_E-{g_h}h_med": float(np.median(edge)) if edge else np.nan,
                         f"at_E-{g_h}h_max": float(np.max(edge)) if edge else np.nan,
                         "bad_tail_max_h": int(max(tails)) if tails else 0, **rows_extra,
                         "flag": ("TAIL>GUARD" if tails and max(tails) >= g_h else
                                  "CHECK" if edge and np.max(edge) > 30 else "")})
    _fmt()
    R = pd.DataFrame(rows)
    print("contracts per venue; |basis| in the contract's last hour, bp: vs the index close, vs the last-hour average "
          "(Binance, OKX),\nvs the last-30-minute average (Deribit, Bybit). Each venue settles on its OWN index, so a few "
          "bp remain. not_settled = still trading or data stops > 2 h early.\n"
          f"at_E-{g_h}h = |basis| {g_h} h before expiry, where the backtests stop marking (should be a few bp); "
          f"bad_tail = hours at the end with |basis| > 30 bp\n(e.g. the continuous series already showing the next "
          f"contract); TAIL>GUARD = raise --guard-h.\njumps = hours where a contract's basis moved > 50 bp (outside the "
          f"expiry windows); same_price_h = hours where two contracts show the very same price (a mislabelled series)")
    print(R.to_string(index=False) if len(R) else "   nothing: run download")
    if per:
        Pt = pd.DataFrame(per).sort_values("best", ascending=False)
        print("\nworst contracts (by the better of the two averages); last_12h_bp = basis in each of the last 12 hours")
        print(Pt.head(15).to_string(index=False))
    return 0


def cmd_basis(a) -> int:
    root = Path(a.data).expanduser()
    _fmt()
    for b in _bases(a):
        cols, summ = {}, []
        for v in _venues(a):
            M = _matrix(root, v, b, a.guard_h)
            if M is None:
                continue
            B, TAU, LAST, grid = M["B"], M["TAU"], M["LAST"], M["grid"]
            ok = np.isfinite(B) & (TAU > 14 / 365.25) & (np.arange(len(grid))[:, None] < LAST[None, :])
            k = np.argmin(np.where(ok, TAU, np.inf), axis=1)   # front = nearest contract with > 14 days left
            r_ = np.arange(len(grid))
            with np.errstate(invalid="ignore", divide="ignore"):
                ann = np.where(ok.any(axis=1), B[r_, k] / 1e4 / TAU[r_, k] * 100, np.nan)
            sr = pd.Series(ann, index=grid)
            cols[v] = sr.groupby(sr.index.to_period("Q")).median()
            q = sr.dropna()
            if len(q):
                summ.append({"venue": v, "hours": len(q), "median": q.median(), "p10": q.quantile(.1),
                             "p90": q.quantile(.9), "share_below_0_%": 100 * (q < 0).mean(),
                             "share_above_10_%": 100 * (q > 10).mean()})
        for pv in ("binance_um", "binance_cm"):
            f = _load(root / pv / f"{b}_funding.csv.gz", "rate")
            if len(f):
                fq = f.groupby(f.index.to_period("Q")).sum()
                days = f.groupby(f.index.to_period("Q")).apply(lambda x: max((x.index.max() - x.index.min()).days, 1))
                cols[f"funding_{pv[-2:]}"] = 100 * fq * 365.25 / days
        if not cols:
            continue
        print(f"\n{b}: front quarterly, annualised basis %/yr (median of the quarter's hours), and perp funding "
              f"annualised (%/yr, what a short perp received)")
        print(pd.DataFrame(cols).to_string())
        if summ:
            print(pd.DataFrame(summ).to_string(index=False))
    return 0


def _costs(a):
    c_in = a.fee_spot + a.fee_fut + 2 * a.slip_bp
    return c_in, c_in, a.fee_spot + a.fee_deliv + a.slip_bp


def _carry_cells(a):
    out = []
    for e in (float(x) for x in a.entries.split(",")):
        for x in (float(y) for y in a.exits.split(",")):
            if x < e or x <= -1e8:
                for pb in (0, 1):
                    out.append((e, x, pb))
    return out


def _years(mask_hours: int) -> float:
    return max(mask_hours / 8760, 1e-9)


def _lagged(x: np.ndarray, k: int) -> np.ndarray:
    """What was known k hours ago (NaN for the first k hours); k = 0 returns x."""
    if k == 0:
        return x
    out = np.full_like(x, np.nan)
    out[k:] = x[:-k]
    return out


def _carry_run(M, cell, lag, dmin, costs, split):
    e, x, pbst = cell
    c_in, c_out, c_set = costs
    pnl, t_in, t_out, k_of, ann_in, gross, how = _carry_core(M["B"], _lagged(M["B"], lag), M["TAU"], M["LAST"],
                                                             M["SETOK"], e, x, pbst, dmin, c_in, c_out, c_set)
    g = M["grid"]
    h2 = g >= split
    sel = g[t_in] >= split
    held = np.zeros(len(g), bool)
    for i, j in zip(t_in, t_out):
        held[i + 1:j + 1] = True
    row = {"trades": int(sel.sum()), "ann_at_entry": float(ann_in[sel].mean()) if sel.any() else np.nan,
           "net_bp/tr": float((gross[sel] - c_in - np.where(how[sel] == 1, c_set, c_out)).mean()) if sel.any() else np.nan,
           "days/tr": float(((t_out[sel] - t_in[sel]) / 24).mean()) if sel.any() else np.nan,
           "in_pos_%": 100 * float(held[h2].mean()), "yield_%/yr": float(pnl[h2].sum()) / 100 / _years(int(h2.sum())),
           "while_in_%/yr": float(pnl[h2].sum()) / 100 / _years(int((held & h2).sum())) if (held & h2).any() else np.nan,
           "settled/early/gap": f"{int((how[sel] == 1).sum())}/{int((how[sel] == 2).sum())}/{int((how[sel] == 3).sum())}"}
    return row, pnl


def _cell_name(cell) -> str:
    e, x, pbst = cell
    return (f"enter >= {e:g}%, " + ("hold to expiry" if x <= -1e8 else f"exit <= {x:g}%") + ", "
            + ("best contract" if pbst else "front"))


def cmd_carry(a) -> int:
    root = Path(a.data).expanduser()
    costs = _costs(a)
    c_in, c_out, c_set = costs
    dmin = a.dmin_days / 365.25
    _fmt()
    print(f"CASH-AND-CARRY  long spot (index) / short a quarterly. Costs: entry/early exit {c_in:g} bp, settlement "
          f"{c_set:g} bp\n  (spot {a.fee_spot:g} + futures {a.fee_fut:g} + slippage {a.slip_bp:g} per leg; delivery "
          f"{a.fee_deliv:g}); no entry with < {a.dmin_days:g} days left. Yields are %/yr on notional, unlevered; with "
          f"financing at f, subtract f x time in position.\n  Timed rules are chosen on the first half with fills 1 h "
          f"after the signal (last-trade closes of thin futures bounce; a rule that trades the bounce looks great on "
          f"same-bar fills).")
    rows, rows2, rows3, yearly = [], [], [], []
    for v in _venues(a):
        mats = {b: _matrix(root, v, b, a.guard_h, a.max_ann) for b in _bases(a)}
        mats = {b: M for b, M in mats.items() if M is not None}
        if not mats:
            continue
        t_all = pd.DatetimeIndex(sorted(set().union(*[set(M["grid"][[0, -1]]) for M in mats.values()])))
        split = pd.Timestamp(a.split) if a.split else t_all.min() + (t_all.max() - t_all.min()) / 2
        best, best_v = None, -np.inf
        for cell in _carry_cells(a):
            tot = 0.0
            for M in mats.values():
                pnl, *_ = _carry_core(M["B"], _lagged(M["B"], 1), M["TAU"], M["LAST"], M["SETOK"], cell[0], cell[1],
                                      cell[2], dmin, c_in, c_out, c_set)
                tot += pnl[M["grid"] < split].sum()
            if tot > best_v:
                best, best_v = cell, tot
        always = (-1e9, -1e9, 0)
        for b, M in mats.items():
            g = M["grid"]
            h2 = g >= split
            for name, cell, lag in (("always in: front, hold to expiry", always, 0),
                                    (f"timed ({_cell_name(best)}), 1 h late", best, 1),
                                    ("   same rule, same-bar fills", best, 0)):
                r, pnl = _carry_run(M, cell, lag, dmin, costs, split)
                rows.append({"venue": v, "sym": b, "variant": name, **r})
                if name.startswith("always"):
                    yr = pd.Series(pnl, index=g).groupby(g.year).sum() / 100
                    hrs = pd.Series(1, index=g).groupby(g.year).sum()
                    for y in yr.index:
                        yearly.append({"venue": v, "sym": b, "year": y, "what": "dated", "v": yr[y] / _years(int(hrs[y]))})
            P = _perp_inputs(root, v, b, g, M["I"])
            if P is None:
                continue
            ok = h2 & np.isfinite(P["pb"])
            pp = _perp_core(P["pb"], P["fpay"])
            r2 = {"venue": v, "sym": b, "split": f"{split.date()}",
                  "perp_carry_%/yr": float(np.nansum(pp[ok])) / 100 / _years(int(ok.sum()))}
            every = np.ones(len(g), np.bool_)
            daily = np.asarray(g.hour == 0)
            for tag, lag, dec, fo in (("same bar", 0, every, False), ("1 h late", 1, every, False),
                                      ("daily, 1 d late, front", 24, daily, True)):
                sp, share, nsw = _switch_core(M["B"], _lagged(M["B"], lag), M["TAU"], M["LAST"], M["SETOK"], P["pb"],
                                              P["fpay"], _lagged(P["fc"], lag), a.hurdle, dmin,
                                              2 * a.fee_fut + 2 * a.slip_bp, a.fee_deliv + a.fee_fut + a.slip_bp, dec,
                                              M["VOL"], fo)
                r2[f"switch ({tag})"] = float(np.nansum(sp[ok])) / 100 / _years(int(ok.sum()))
                if lag == 24:
                    r2["dated_share_%"] = 100 * share
                    r2["switches"] = nsw
                    yr = pd.Series(sp, index=g).groupby(g.year).sum() / 100
                    hrs = pd.Series(1, index=g).groupby(g.year).sum()
                    for y in yr.index:
                        yearly.append({"venue": v, "sym": b, "year": y, "what": "switch", "v": yr[y] / _years(int(hrs[y]))})
            rows2.append(r2)
            r3 = {"venue": v, "sym": b, "perp_carry": r2["perp_carry_%/yr"]}
            for fdays, fkey in ((7, "fc"), (30, "fc30")):
                for hur in (2.0, 4.0):
                    sp, share, nsw = _switch_core(M["B"], _lagged(M["B"], 24), M["TAU"], M["LAST"], M["SETOK"],
                                                  P["pb"], P["fpay"], _lagged(P[fkey], 24), hur, dmin,
                                                  2 * a.fee_fut + 2 * a.slip_bp, a.fee_deliv + a.fee_fut + a.slip_bp,
                                                  daily, M["VOL"], True)
                    r3[f"funding {fdays}d, hurdle {hur:g}%"] = float(np.nansum(sp[ok])) / 100 / _years(int(ok.sum()))
                    r3[f"sw {fdays}d/{hur:g}%"] = nsw
            rows3.append(r3)
            py = pd.Series(pp, index=g).groupby(g.year).sum() / 100
            hrs = pd.Series(1, index=g).groupby(g.year).sum()
            for y in py.index:
                yearly.append({"venue": v, "sym": b, "year": y, "what": "perp", "v": py[y] / _years(int(hrs[y]))})
    if not rows:
        print("nothing: run download")
        return 1
    print("\n1. second half of each venue's history. yield = all P&L / all hours (idle hours earn 0); while_in = per "
          "hour in position;\n   settled/early/gap = how trades ended")
    print(pd.DataFrame(rows).to_string(index=False))
    if rows2:
        print(f"\n2. the perp alternative over the same hours, %/yr: perp_carry = long spot / short the Binance perp; "
              f"switch = always long spot, hedged with the\n   quarterly when its annualised basis beats trailing 7-day "
              f"funding by {a.hurdle:g}%/yr, otherwise with the perp. The first two pick the best-paying quarterly; "
              f"'daily, 1 d late,\n   front' decides once a day at 00 UTC on what was known a day earlier, uses only "
              f"the front quarterly and acts only in an hour it traded:\n   what survives there is the slow regime "
              f"effect, not noise or stale prices. dated_share and switches are for that variant")
        print(pd.DataFrame(rows2).to_string(index=False))
    if rows3:
        print("\n2b. the daily front-quarterly switch under other settings (second half, %/yr; sw = number of switches): "
              "funding forecast over 7 or 30 days,\n   hurdle 2 or 4 %/yr. Nothing here is chosen; if most settings beat "
              "the perp carry the effect is not a fitted accident")
        print(pd.DataFrame(rows3).to_string(index=False))
    Y = pd.DataFrame(yearly)
    if len(Y):
        print("\n3. by calendar year, whole period, %/yr: dated = always in the front quarterly; perp = perp carry; "
              "switch = daily, 1 d late, front")
        piv = Y.pivot_table(index=["sym", "year"], columns=["what", "venue"], values="v")
        print(piv.to_string())
    out = root / "carry.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"\nsaved {out}")
    return 0


def _x_pairs(root: Path, venues, bases, guard_h: int = 0):
    """Every (coin, expiry) traded on two venues: hourly spread inputs on the common hours."""
    out = []
    for b in bases:
        C = {v: _contracts(root, v, b) for v in venues}
        for i, vA in enumerate(venues):
            for vB in venues[i + 1:]:
                for E in sorted(set(C[vA]) & set(C[vB])):
                    A, Bs = C[vA][E], C[vB][E]
                    lo, hi = max(A.index.min(), Bs.index.min()), min(A.index.max(), Bs.index.max())
                    if guard_h > 0:                            # leave before the expiry window (see _matrix)
                        hi = min(hi, E - pd.Timedelta(hours=guard_h + 1))
                    if hi - lo < pd.Timedelta(days=7):
                        continue
                    grid = pd.date_range(lo, hi, freq="h")
                    rA, rB = A.reindex(grid), Bs.reindex(grid)
                    with np.errstate(invalid="ignore", divide="ignore"):
                        s = 1e4 * np.log(rA.ffill(limit=2).to_numpy() / rB.ffill(limit=2).to_numpy())
                    valid = rA.notna().to_numpy() & rB.notna().to_numpy()
                    s = pd.Series(s).ffill().bfill().to_numpy()
                    settles = bool(hi >= E - pd.Timedelta(hours=3)) and guard_h == 0
                    out.append({"lab": f"{b} {vA}/{vB} {E:%y%m%d}", "sym": b, "pair": f"{vA}/{vB}", "E": E,
                                "grid": grid, "s": s, "valid": valid, "settles": settles,
                                "tau_d": ((E - grid).total_seconds() / 86400).to_numpy()})
    return out


def _x_eval(X, cell, costs, split, lag=0, dmin_d=1.0):
    e, x = cell
    c_in, c_out, c_set = costs
    rows, daily, opens = [], [], []
    for P in X:
        s, has = P["s"], P["valid"]
        sdec = np.r_[np.full(lag, 0.0), s[:-lag]] if lag else s
        can = has & (P["tau_d"] >= dmin_d)                    # entries need quotes now and dmin_d days left
        if lag:
            can = can & np.r_[np.zeros(lag, bool), has[:-lag]]
        pnl, t_in, t_out, dirs, s_in = _x_core(s, sdec, can, has, len(s) - 1, P["settles"], e, x, *costs)
        g = P["grid"]
        daily.append(pd.Series(pnl, index=g))
        op = np.zeros(len(g), np.float32)
        for i, j in zip(t_in, t_out):
            op[i:j] = 1
        opens.append(pd.Series(op, index=g))
        for k in range(len(t_in)):
            gross = -dirs[k] * (s[t_out[k]] - s[t_in[k]])
            settled = P["settles"] and t_out[k] == len(s) - 1
            rows.append({"lab": P["lab"], "sym": P["sym"], "pair": P["pair"], "t": g[t_in[k]], "s_in": s_in[k],
                         "gross": gross, "net": gross - c_in - (c_set if settled else c_out), "settled": settled,
                         "hours": int(t_out[k] - t_in[k])})
    T = pd.DataFrame(rows)
    if not daily:
        return T, pd.Series(dtype=float), 1.0
    D = pd.concat(daily, axis=1).fillna(0).sum(axis=1)
    D = D.groupby(D.index.floor("D")).sum()
    C = pd.concat(opens, axis=1).fillna(0).sum(axis=1)
    C2 = C[C.index >= split]
    return T, D, max(float(C2.quantile(0.95)) if len(C2) else 1.0, 1.0)


def cmd_datedx(a) -> int:
    root = Path(a.data).expanduser()
    venues = _venues(a)
    X = _x_pairs(root, venues, _bases(a), a.guard_h)
    if not X:
        print("no coin/expiry traded on two venues: run download")
        return 1
    c_in = 2 * a.fee_fut + 2 * a.slip_bp
    costs = (c_in, c_in, 2 * a.fee_deliv)
    t_all = pd.DatetimeIndex(sorted(set().union(*[set(P["grid"][[0, -1]]) for P in X])))
    split = pd.Timestamp(a.split) if a.split else t_all.min() + (t_all.max() - t_all.min()) / 2
    cells = [(e, x) for e in (float(v) for v in a.x_entries.split(",")) for x in (float(v) for v in a.x_exits.split(","))
             if x < e]
    best, best_v = None, -np.inf
    for cell in cells:
        _, D, _ = _x_eval(X, cell, costs, split)
        v = D[D.index < split.floor("D")].sum()
        if v > best_v:
            best, best_v = cell, v
    _fmt()
    print(f"SAME-EXPIRY SPREADS across venues: {len(X)} coin/expiry/venue-pair series. Costs: entry/early exit "
          f"{c_in:g} bp (two futures legs), settlement {costs[2]:g} bp.\nCell chosen on the first half (before "
          f"{split.date()}): enter at |spread| >= {best[0]:g} bp, exit at <= {best[1]:g} bp or at settlement")
    rows = []
    for name, cell, cst, lag in (("base", best, costs, 0), ("signals 1 h late", best, costs, 1),
                                 ("fees x2", best, tuple(2 * c for c in costs), 0),
                                 ("+5 bp slippage per leg", best, (c_in + 10, c_in + 10, costs[2]), 0)):
        T, D, load = _x_eval(X, cell, cst, split, lag)
        T2 = T[T.t >= split] if len(T) else T
        D2 = D[D.index >= split.floor("D")]
        sd = D2.std(ddof=1)
        rows.append({"variant": name, "trades": len(T2), "net_bp": D2.sum(),
                     "net_bp/tr": T2.net.mean() if len(T2) else np.nan,
                     "gross_bp/tr": T2.gross.mean() if len(T2) else np.nan,
                     "win_%": 100 * (T2.net > 0).mean() if len(T2) else np.nan,
                     "settled_%": 100 * T2.settled.mean() if len(T2) else np.nan,
                     "hours/tr": T2.hours.median() if len(T2) else np.nan,
                     "t_day": D2.mean() / (sd / np.sqrt(len(D2))) if sd > 0 else np.nan, "load95": load,
                     "roc_3x_%/yr": D2.sum() / 100 / max(len(D2) / 365, 1e-9) / (load * 2 / 3)})
        if name == "base":
            base_T = T2
    print("\n1. second half (roc_3x = per year on capital at 3x per leg, capital for the 95th-percentile number of "
          "open spreads)")
    print(pd.DataFrame(rows).to_string(index=False))
    if len(base_T):
        print("\n2. by venue pair and coin, second half, base")
        g = base_T.groupby(["pair", "sym"]).agg(trades=("net", "size"), net_bp=("net", "sum"), net_tr=("net", "mean"),
                                                 s_in_abs=("s_in", lambda z: np.abs(z).mean()),
                                                 win=("net", lambda z: 100 * (z > 0).mean()))
        print(g.sort_values("net_bp", ascending=False).to_string())
        print("\n3. by year (whole period, base)")
        T, _, _ = _x_eval(X, best, costs, split)
        print(T.groupby(T.t.dt.year).agg(trades=("net", "size"), net_bp=("net", "sum"),
                                         net_tr=("net", "mean")).to_string())
    resid = [P["s"][-1] for P in X if P["settles"]]
    if resid:
        r = np.abs(np.array(resid))
        print(f"\n4. spread in the last hour before settlement (should be near 0): median |s| {np.median(r):.1f} bp, "
              f"90th {np.quantile(r, .9):.1f} bp, max {r.max():.1f} bp over {len(r)} settled series")
    spread_stats = pd.DataFrame([{"pair": P["pair"], "sym": P["sym"], "abs_med": np.median(np.abs(P["s"][P["valid"]])),
                                  "abs_p90": np.quantile(np.abs(P["s"][P["valid"]]), .9)}
                                 for P in X if P["valid"].sum() > 24])
    if len(spread_stats):
        print("\n5. how wide the spreads are (bp, all hours with both quotes): median of each series' median and 90th")
        print(spread_stats.groupby(["pair", "sym"])[["abs_med", "abs_p90"]].median().to_string())
    return 0


def cmd_risk(a) -> int:
    """How much leverage a cash-and-carry takes. (1) Same venue or prime-broker cross-margin: price risk nets out and
    what is left is the basis widening against the short future before it converges: worst move per contract held.
    (2) Futures leg margined on its own (USDT at the exchange, netting at the PB too slow): the worst rally over 1, 3,
    7 and 30 days. (3) Financing: return on equity = L x carry - (L - 1) x financing rate, by year."""
    root = Path(a.data).expanduser()
    c_in, c_out, c_set = _costs(a)
    dmin = a.dmin_days / 365.25
    lo_t = pd.Timestamp(a.risk_since)
    _fmt()
    rows, worst, fin = [], [], []
    for v in _venues(a):
        for b in _bases(a):
            M = _matrix(root, v, b, a.guard_h, a.max_ann)
            if M is None:
                continue
            g, B = M["grid"], M["B"]
            pnl, t_in, t_out, k_of, ann_in, gross, how = _carry_core(B, B, M["TAU"], M["LAST"], M["SETOK"], -1e9, -1e9,
                                                                     0, dmin, c_in, c_out, c_set)
            maes = []
            for i, j, k in zip(t_in, t_out, k_of):
                if g[i] < lo_t:
                    continue
                path = B[i + 1:j + 1, k] - B[i, k]
                if not np.isfinite(path).any():
                    continue
                m = int(np.nanargmax(path))
                maes.append(float(path[m]))
                worst.append({"venue": v, "sym": b, "contract": f"{M['exps'][k]:%y%m%d}", "entered": f"{g[i]:%Y-%m-%d}",
                              "basis_at_entry_bp": float(B[i, k]), "worst_widening_bp": float(path[m]),
                              "on": f"{g[i + 1 + m]:%Y-%m-%d}"})
            if maes:
                mx = max(maes) / 1e4
                rows.append({"venue": v, "sym": b, "contracts": len(maes), "median_bp": float(np.median(maes)),
                             "p90_bp": float(np.quantile(maes, .9)), "max_bp": max(maes),
                             "max_lev (mm 1%)": 1 / (mx + 0.01), "max_lev (mm 1% + 2% buffer)": 1 / (mx + 0.03)})
            yrs = pd.Series(pnl, index=g).groupby(g.year).sum() / 100
            hrs = pd.Series(1, index=g).groupby(g.year).sum()
            ok = np.isfinite(B) & (M["TAU"] > 14 / 365.25) & (np.arange(len(g))[:, None] < M["LAST"][None, :])
            kk = np.argmin(np.where(ok, M["TAU"], np.inf), axis=1)
            r_ = np.arange(len(g))
            with np.errstate(invalid="ignore", divide="ignore"):
                ann = np.where(ok.any(axis=1), B[r_, kk] / 1e4 / M["TAU"][r_, kk] * 100, np.nan)
            above = pd.Series(ann > a.fin, index=g).where(np.isfinite(ann)).groupby(g.year).mean() * 100
            for y in yrs.index:
                c = yrs[y] / _years(int(hrs[y]))
                fin.append({"venue": v, "sym": b, "year": y, "carry_%": c, f"hours_basis>{a.fin:g}%_%": above.get(y),
                            **{f"ROE {L}:1": L * c - (L - 1) * a.fin for L in (1, 2, 3, 5)}})
    print(f"1. same venue / cross-margined at the PB: the short quarterly marks against you when the basis widens "
          f"before expiry.\n   Worst widening after entry, bp of notional, always in the front quarterly, contracts "
          f"entered since {lo_t.date()}.\n   max_lev = leverage at which that widening would have eaten the equity down "
          f"to a 1% maintenance margin (and with 2% more buffer)")
    print(pd.DataFrame(rows).to_string(index=False) if rows else "   no data")
    if worst:
        print("\n   the five worst contracts")
        print(pd.DataFrame(worst).sort_values("worst_widening_bp", ascending=False).head(5).to_string(index=False))
    # 2) the futures leg on its own: worst rally of the index
    prow = []
    for b in _bases(a):
        I = _hourly(_load(root / "binance_um" / f"{b}_index.csv.gz"))
        I = I[I.index >= lo_t]
        if not len(I):
            continue
        I = I.reindex(pd.date_range(I.index.min(), I.index.max(), freq="h")).ffill()
        r = {"sym": b}
        for lab, h in (("1d", 24), ("3d", 72), ("7d", 168), ("30d", 720)):
            fwd = I[::-1].rolling(h, min_periods=1).max()[::-1].shift(-1)     # highest close in the next h hours
            rise = (fwd / I - 1).dropna()
            r[f"worst_rally_{lab}_%"] = 100 * float(rise.max())
            r[f"on_{lab}"] = f"{rise.idxmax():%Y-%m-%d}"
            r[f"max_lev_{lab}"] = 1 / (float(rise.max()) + 0.01)
        prow.append(r)
    print(f"\n2. futures leg margined on its own (USDT at the exchange, spot elsewhere): worst rally of the index since "
          f"{lo_t.date()}\n   over the next 1/3/7/30 days; max_lev = leverage on that leg that survives it without a "
          f"top-up (1% maintenance). Shorter top-up cycle = more leverage")
    print(pd.DataFrame(prow).to_string(index=False) if prow else "   no index data")
    if fin:
        F = pd.DataFrame(fin)
        print(f"\n3. financing at {a.fin:g}%/yr: return on equity = L x carry - (L - 1) x {a.fin:g}%, by calendar year "
              f"(carry = always in the front quarterly, after fees,\n   on notional); hours_basis = share of hours the "
              f"front quarterly paid more than the financing rate")
        print(F.to_string(index=False))
    return 0


# ── selftest ───────────────────────────────────────────────────────────────────
def cmd_selftest(a) -> int:
    import tempfile
    ok_all = []
    # 1) calendar
    e24 = _last_friday(2024, 3)
    ok_all.append((f"last Friday of March 2024 is {e24}", e24 == pd.Timestamp("2024-03-29 08:00")))
    # 2) splitting continuous series by expiry
    ts = pd.date_range("2024-03-28", periods=48, freq="h")
    df = pd.DataFrame({"ts": (ts - pd.Timestamp("1970-01-01")) // pd.Timedelta(milliseconds=1), "close": 1.0, "vol": 1})
    by = _split_by_expiry([(df, 0)])
    k = sorted(by)
    ok_all.append(("continuous CURRENT_QUARTER split at 08:00 on expiry day",
                   len(k) == 2 and k[0] == e24 and pd.to_datetime(by[k[0]].ts.max(), unit="ms") == e24 - pd.Timedelta(hours=1)))
    # 3) synthetic venue: constant 10%/yr basis decaying to 0 at each expiry; hold to expiry from the first bar
    rng = np.random.default_rng(1)
    root = Path(tempfile.mkdtemp(prefix="datedbasis_"))
    grid = pd.date_range("2024-01-01", "2025-12-31", freq="h")
    msf = (grid - pd.Timestamp("1970-01-01")) // pd.Timedelta(milliseconds=1)
    I = 50_000 * np.exp(np.cumsum(rng.normal(0, 0.004, len(grid))))
    exps = [e for e in _quarterlies(grid[0], grid[-1]) if grid[0] < e <= grid[-1]]
    for v in ("binance_um", "binance_cm", "deribit"):
        (root / v).mkdir()
    for v in ("binance_um", "binance_cm"):
        pd.DataFrame({"ts": msf, "close": I, "vol": 0}).to_csv(root / v / "BTC_index.csv.gz", index=False)
    prev = grid[0]
    for E in exps:
        m = (grid >= max(prev - pd.Timedelta(days=90), grid[0])) & (grid < E)
        tau = ((E - (grid[m] + pd.Timedelta(hours=1))).total_seconds() / YEAR_S).to_numpy()
        F = I[m] * np.exp(0.10 * tau)
        pd.DataFrame({"ts": msf[m], "close": F, "vol": 1}).to_csv(root / "binance_um" / f"BTC_{E:%y%m%d}.csv.gz", index=False)
        Fd = I[m] * np.exp(0.10 * tau + 25e-4 * tau / max(tau.max(), 1e-9))   # Deribit 25 bp rich, closing to 0
        pd.DataFrame({"ts": msf[m], "close": Fd, "vol": 1}).to_csv(root / "deribit" / f"BTC_{E:%y%m%d}.csv.gz", index=False)
        prev = E
    fts = msf[grid.hour % 8 == 0]
    pd.DataFrame({"ts": msf, "close": I, "vol": 1}).to_csv(root / "binance_um" / "BTC_perp.csv.gz", index=False)
    pd.DataFrame({"ts": fts, "rate": 0.05 / 1095}).to_csv(root / "binance_um" / "BTC_funding.csv.gz", index=False)
    M = _matrix(root, "binance_um", "BTC")
    pnl, t_in, t_out, k_of, ann_in, gross, how = _carry_core(M["B"], M["B"], M["TAU"], M["LAST"], M["SETOK"], 0.0, -1e9, 0,
                                                             7 / 365.25, 0.0, 0.0, 0.0)
    exp_gross = sum(M["B"][i, k] - M["B"][j, k] for i, j, k in zip(t_in, t_out, k_of))
    yld = pnl.sum() / 100 / (len(M["grid"]) / 8760)
    ok_all.append((f"hold to expiry, no costs: P&L = sum of (entry basis - last-bar basis) = {pnl.sum():,.1f} bp, "
                   f"{len(t_in)} contracts, yield {yld:.2f}%/yr for a 10%/yr basis",
                   abs(pnl.sum() - exp_gross) < 1e-6 and all(how == 1) and 7 < yld < 10.5))
    conv = np.array([M["B"][M["LAST"][k], k] for k in range(len(M["exps"]))])
    ok_all.append((f"each contract converges in its last hour (max |b| {np.abs(conv).max():.2f} bp)", np.abs(conv).max() < 0.5))
    # 3b) the continuous series shows the next contract in the last 3 hours of one contract: with the guard the hold
    #     P&L is the entry basis, without it the fake last prints cost the trade
    import shutil
    root2 = Path(tempfile.mkdtemp(prefix="datedbasis_g_"))
    shutil.copytree(root / "binance_um", root2 / "binance_um")
    e0, e1 = exps[1], exps[2]
    f0, f1 = root2 / "binance_um" / f"BTC_{e0:%y%m%d}.csv.gz", root2 / "binance_um" / f"BTC_{e1:%y%m%d}.csv.gz"
    d0, d1 = pd.read_csv(f0), pd.read_csv(f1)
    tail = d0.ts >= (e0 - pd.Timedelta(hours=3) - pd.Timestamp("1970-01-01")) // pd.Timedelta(milliseconds=1)
    d0.loc[tail, "close"] = d1.set_index("ts").close.reindex(d0.ts[tail]).to_numpy()
    d0.to_csv(f0, index=False)
    res = {}
    for gh in (0, 6):
        Mg = _matrix(root2, "binance_um", "BTC", gh)
        pg, ti, to, kk, *_ = _carry_core(Mg["B"], Mg["B"], Mg["TAU"], Mg["LAST"], Mg["SETOK"], 0.0, -1e9, 0, 7 / 365.25,
                                         0.0, 0.0, 0.0)
        res[gh] = pg.sum()
    ok_all.append((f"next contract leaking into the last 3 h: hold P&L {res[0]:,.0f} bp without the guard, {res[6]:,.0f} "
                   f"with it (clean data: {pnl.sum():,.0f})", abs(res[6] - pnl.sum()) < 5 and res[0] < pnl.sum() - 50))
    # 4) no look-ahead: a basis jump in the entry bar is not earned
    B1 = np.full((50, 1), 100.0)
    B1[10:, 0] = 60.0
    TAU1 = np.full((50, 1), 0.25)
    p1, ti1, *_ = _carry_core(B1, B1, TAU1, np.array([49]), np.array([True]), 0.0, -1e9, 0, 0.0, 0.0, 0.0, 0.0)
    B2 = B1.copy()
    B2[:10, 0] = np.nan                                       # contract appears at t=10 already at 60: nothing earned
    p2, ti2, *_ = _carry_core(B2, B2, TAU1, np.array([49]), np.array([True]), 0.0, -1e9, 0, 0.0, 0.0, 0.0, 0.0)
    ok_all.append(("no look-ahead: entered at t=1 earns the 40 bp drop, entered at the drop earns nothing",
                   abs(p1.sum() - 40.0) < 1e-9 and abs(p2.sum()) < 1e-9 and ti2[0] == 10))
    # 4b) a timed rule on a noisy close: same-bar fills harvest the noise, fills 1 h late do not
    rng2 = np.random.default_rng(7)
    Bn = (100.0 + rng2.normal(0, 20, 4000)).reshape(-1, 1)
    TAUn = np.full((4000, 1), 0.25)
    pn0, tn0, *_ = _carry_core(Bn, Bn, TAUn, np.array([3999]), np.array([True]), 6.0, 2.0, 0, 0.0, 0.0, 0.0, 0.0)
    pn1, tn1, *_ = _carry_core(Bn, _lagged(Bn, 1), TAUn, np.array([3999]), np.array([True]), 6.0, 2.0, 0, 0.0, 0.0,
                               0.0, 0.0)
    ok_all.append((f"noise in the close: same-bar fills {pn0.sum():+,.0f} bp over {len(tn0)} trades, 1 h late "
                   f"{pn1.sum():+,.0f} bp over {len(tn1)}", pn0.sum() > 1000 and abs(pn1.sum()) < 0.25 * pn0.sum()))
    # 5) switch: dated 10%/yr vs funding 5%/yr -> mostly dated, beats the perp carry
    P = _perp_inputs(root, "binance_um", "BTC", M["grid"], M["I"])
    sp, share, nsw = _switch_core(M["B"], M["B"], M["TAU"], M["LAST"], M["SETOK"], P["pb"], P["fpay"], P["fc"], 2.0,
                                  7 / 365.25, 0.0, 0.0, np.ones(len(M["grid"]), np.bool_), M["VOL"], False)
    pp = _perp_core(P["pb"], P["fpay"])
    yrs = len(M["grid"]) / 8760
    ok_all.append((f"switch picks the quarterly when it pays more: {100 * share:.0f}% of hours dated, "
                   f"{sp.sum() / 100 / yrs:.2f}%/yr vs perp {pp.sum() / 100 / yrs:.2f}%/yr",
                   share > 0.7 and sp.sum() > pp.sum() and abs(pp.sum() / 100 / yrs - 5.0) < 0.2))
    # 6) same-expiry spread: Deribit 25 bp rich, closing to 0 at expiry
    a2 = argparse.Namespace(**vars(a))
    a2.data, a2.symbols, a2.venues = str(root), "BTC", "binance_um,deribit"
    X = _x_pairs(root, ["binance_um", "deribit"], ["BTC"])
    T, D, _ = _x_eval(X, (20.0, 0.0), (0.0, 0.0, 0.0), pd.Timestamp("2025-01-01"))
    ok_all.append((f"same-expiry spread 25 bp closing to 0: {len(T)} trades, gross {T.gross.mean():.1f} bp each "
                   f"(entered at 20-25 bp, held to settlement)",
                   len(T) >= len(exps) - 1 and (T.gross > 15).all() and T.settled.all()))
    # 7) the reports run
    a2.risk_since, a2.fin = "2021-01-01", 7.0
    for name, fn in (("coverage", cmd_coverage), ("basis", cmd_basis), ("carry", cmd_carry), ("datedx", cmd_datedx),
                     ("risk", cmd_risk)):
        try:
            rc = fn(a2)
        except Exception as err:                               # noqa: BLE001
            print(f"{name}: {type(err).__name__}: {err}")
            rc = 1
        ok_all.append((f"{name} runs on synthetic files", rc == 0))
    print()
    for name, ok in ok_all:
        print(f"   {'PASS' if ok else 'FAIL'}  {name}")
    good = all(ok for _, ok in ok_all)
    print(f"   VERDICT: {'ALL PASS' if good else 'SOMETHING FAILED'}")
    return 0 if good else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("download", "coverage", "basis", "carry", "datedx", "risk", "selftest"):
        p = sub.add_parser(name)
        p.add_argument("--data", default="~/hma_data/dated")
        p.add_argument("--since", default="2021-01-01")
        p.add_argument("--symbols", default=BASES)
        p.add_argument("--sources", default="binance,deribit,okx,bybit", help="download: venues to fetch")
        p.add_argument("--venues", default=",".join(VENUES), help="reports: venue series to use")
        p.add_argument("--fee-spot", type=float, default=7.5, help="spot fee per side, bp")
        p.add_argument("--fee-fut", type=float, default=5.0, help="futures fee per side, bp")
        p.add_argument("--fee-deliv", type=float, default=2.0, help="futures delivery (settlement) fee, bp")
        p.add_argument("--slip-bp", type=float, default=1.0, help="slippage per leg per trade, bp")
        p.add_argument("--entries", default="0,3,5,8,10,15", help="carry: entry thresholds, annualised basis %%/yr")
        p.add_argument("--exits", default="-1e9,1,2,3", help="carry: early exit at <= this %%/yr (-1e9 = hold)")
        p.add_argument("--dmin-days", type=float, default=7.0, help="carry: no entry with fewer days to expiry")
        p.add_argument("--hurdle", type=float, default=2.0, help="carry: switch to the quarterly when it beats "
                                                                  "funding by this much, %%/yr")
        p.add_argument("--x-entries", default="5,10,15,20,30,50", help="datedx: entry thresholds, bp")
        p.add_argument("--x-exits", default="0,2,5", help="datedx: exit thresholds, bp")
        p.add_argument("--split", default="", help="date that splits choice and test (default: middle)")
        p.add_argument("--guard-h", type=int, default=6, help="hours before each expiry that are not traded or marked")
        p.add_argument("--risk-since", default="2021-01-01", help="risk: contracts and moves from this date")
        p.add_argument("--fin", type=float, default=7.0, help="risk: financing rate on borrowed capital, %%/yr")
        p.add_argument("--max-ann", type=float, default=100.0, help="drop prints with |annualised basis| above this "
                                                                    "(%%/yr, > 7 days left) as bad data; 0 = keep all")
    a = ap.parse_args()
    return {"download": cmd_download, "coverage": cmd_coverage, "basis": cmd_basis, "carry": cmd_carry,
            "datedx": cmd_datedx, "risk": cmd_risk, "selftest": cmd_selftest}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
