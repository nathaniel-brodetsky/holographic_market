#!/usr/bin/env python3
"""
fundspread.py -- funding trades where "both legs get paid", on public data (ccxt), hourly.

  1. download  perp 1h closes + funding history per venue and symbol (and spot 1h with --spot)
  2. coverage  how much history each venue actually returned: start, end, funding interval, gaps
  3. backtest  perp vs perp across venues. Leaders (Binance, OKX, Bybit) against laggers (Gate, KuCoin, HTX, Bitget).
               Short the perp whose funding pays more, long the other. Enter when the funding gap (per 8h, last print)
               clears a threshold, optionally only when the price gap is also in our favour; HOLD while the next
               epochs still pay (exit when the gap falls below the exit level). P&L per hour, bp of notional per leg:
                   funding on both legs + change of the price gap (perp_G / perp_L) - fees on entry and exit
               Grid of thresholds: one cell is chosen on the first half of the period and judged on the second.
               Also: how long gaps last, how much comes from funding vs the price gap, single-leg adverse moves
               (legs on different venues are margined separately: leverage per leg must survive the price move).
  4. carry     the same logic on one venue: long spot, short the perp while its funding pays
  5. selftest  synthetic data with known answers

  python research/fundspread.py download --since 2023-01-01
  python research/fundspread.py download --since 2023-01-01 --spot --venues binance,bybit,okx,gate
  python research/fundspread.py coverage
  python research/fundspread.py backtest --fee-maker 2 --fee-taker 5 --slip-bp 2
  python research/fundspread.py carry --venues binance,bybit
  python research/fundspread.py verify                       # data integrity, cross-venue sanity, accounting
  python research/fundspread.py robust                       # one configuration under every stress
  python research/fundspread.py download --only-mark         # mark-price candles, for the gap check in `robust`
  python research/fundspread.py deepdive --lagger htx        # realistic case vs always-in, by quarter/symbol, tails
  python research/fundspread.py htxraw                       # raw HTX funding records vs what is stored (network)
  python research/fundspread.py selftest

The forecast of the next funding is the last print (live trading would use the venue's predicted rate).
Nothing here sends orders.
"""
from __future__ import annotations

import argparse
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

VENUES = {"binance": "binance", "bybit": "bybit", "okx": "okx", "gate": "gate", "kucoin": "kucoinfutures",
          "htx": "htx", "bitget": "bitget"}
SPOT_CLASS = {"kucoin": "kucoin"}
SYMBOLS = ("BTC,ETH,SOL,XRP,DOGE,ADA,BNB,LINK,AVAX,LTC,DOT,TRX,SUI,TON,NEAR,APT,ARB,OP,INJ,TIA,SEI,ENA,ONDO,WLD,AAVE,"
           "UNI,FIL,ATOM,ETC,BCH,HBAR")
HOUR = 3_600_000


# ── download ───────────────────────────────────────────────────────────────────
def _ex(venue: str, spot: bool = False):
    import ccxt
    cls = SPOT_CLASS.get(venue, VENUES[venue]) if spot else VENUES[venue]
    e = getattr(ccxt, cls)({"enableRateLimit": True, "timeout": 30_000})
    for k in range(4):
        try:
            e.load_markets()
            return e
        except Exception as err:                               # noqa: BLE001
            print(f"  {venue}: load_markets failed ({type(err).__name__}), retry {k + 1}", flush=True)
            time.sleep(5 * (k + 1))
    raise SystemExit(f"{venue}: cannot load markets")


def _retry(fn, *args, tries: int = 4, **kw):
    for k in range(tries):
        try:
            return fn(*args, **kw)
        except Exception as err:                               # noqa: BLE001
            if k == tries - 1:
                raise
            time.sleep(3 * (k + 1) if "RateLimit" not in type(err).__name__ else 30)
    return None


def _resolve(e, base: str, spot: bool) -> tuple[str | None, float]:
    """Unified symbol and the price multiplier (1000-unit contracts are divided back to one unit)."""
    q = "USDT" if spot else "USDT:USDT"
    for pre, mult in (("", 1.0), ("1000", 1000.0)):
        sym = f"{pre}{base}/{q}"
        if sym in e.markets and e.markets[sym].get("active", True) is not False:
            return sym, mult
    return None, 1.0


def _ohlcv(e, sym: str, since: int, venue: str = "", price: str | None = None) -> pd.DataFrame:
    now = e.milliseconds()
    extra = {"price": price} if price else {}
    if venue == "gate":                                       # Gate serves only the last 10,000 candles per interval
        since = max(since, now - 9_900 * HOUR)
    if venue == "htx" and price == "mark":                   # HTX mark candles need a size and take no dates:
        rows = _retry(e.fetch_ohlcv, sym, "1h", None, 2000, extra) or []   # only the last 2,000 hours exist
        df = pd.DataFrame(rows, columns=["ts", "o", "h", "l", "close", "vol"])
        return df[["ts", "close", "vol"]].drop_duplicates("ts").sort_values("ts")
    if venue == "htx":                                        # HTX ignores from/to when a size is sent: walk windows
        rows, t = [], since
        while t < now:
            end = min(t + 1_999 * HOUR, now)
            rows += _retry(e.fetch_ohlcv, sym, "1h", t, None, {"until": end, **extra}) or []
            t = end + 1
    else:
        calls = int((now - since) / (HOUR * 100)) + 10
        rows = _retry(e.fetch_ohlcv, sym, "1h", since, None, {"paginate": True, "paginationCalls": calls, **extra})
    df = pd.DataFrame(rows or [], columns=["ts", "o", "h", "l", "close", "vol"])
    return df[["ts", "close", "vol"]].drop_duplicates("ts").sort_values("ts")


def _funding(e, venue: str, sym: str, since: int) -> pd.DataFrame:
    now = e.milliseconds()
    out: list = []
    if venue == "gate":                                       # Gate serves funding for the last 180 days only
        since = max(since, now - 179 * 24 * HOUR)
    if venue in ("binance", "bybit", "gate", "kucoin"):
        cap = {"binance": 1000, "bybit": 200, "gate": 1000, "kucoin": 100}[venue]
        t, win = since, cap * HOUR                            # a window can never hold more than `cap` hourly prints
        while t < now:
            end = min(t + win, now)
            rows = _retry(e.fetch_funding_rate_history, sym, t, None if venue == "kucoin" else cap, {"until": end})
            if rows and len(rows) >= 0.98 * cap and win > 8 * HOUR:
                win //= 2
                continue
            out += rows or []
            t = end + 1
    elif venue == "okx":                                      # walks back from now ("after" cursor); keeps ~3 months
        cursor = None
        for _ in range(200):
            rows = _retry(e.fetch_funding_rate_history, sym, None, 100, {"after": cursor} if cursor else {})
            rows = [r for r in (rows or []) if cursor is None or r["timestamp"] < cursor]
            if not rows:
                break
            out += rows
            cursor = min(r["timestamp"] for r in rows)
            if cursor <= since:
                break
    else:                                                     # htx (page cursor), bitget (page number, ~3 months)
        out = _retry(e.fetch_funding_rate_history, sym, since, None, {"paginate": True, "paginationCalls": 600}) or []
    df = pd.DataFrame([(r["timestamp"], r["fundingRate"]) for r in out if r.get("fundingRate") is not None],
                      columns=["ts", "rate"])
    return df[df.ts >= since].drop_duplicates("ts").sort_values("ts")


def cmd_download(a) -> int:
    root = Path(a.data).expanduser()
    since = int(pd.Timestamp(a.since).value // 1_000_000)
    bases = [x.strip() for x in a.symbols.split(",") if x.strip()]

    def venue_job(venue: str) -> str:
        d = root / venue
        d.mkdir(parents=True, exist_ok=True)
        lines = []
        try:
            e = _ex(venue)
            es = _ex(venue, spot=True) if a.spot else None
        except SystemExit as err:
            return f"{venue}: {err}"
        for b in bases:
            msg = [f"{venue:8s} {b:6s}"]
            sym, mult = _resolve(e, b, spot=False)
            if sym is None:
                lines.append(" ".join(msg + ["no perp"]))
                continue
            def step(label, fn):
                try:
                    fn()
                except Exception as err:                       # noqa: BLE001
                    msg.append(f"{label} ERROR {type(err).__name__}: {str(err)[:100]}")

            def perp():
                if a.skip_existing and (d / f"{b}_perp1h.csv.gz").exists():
                    return
                k = _ohlcv(e, sym, since, venue)
                k["close"] = k.close / mult
                k.to_csv(d / f"{b}_perp1h.csv.gz", index=False)
                first = pd.to_datetime(k.ts.min(), unit="ms").date() if len(k) else "-"
                msg.append(f"perp {len(k):,} h from {first}")

            def funding():
                if a.skip_existing and (d / f"{b}_funding.csv.gz").exists():
                    return
                f = _funding(e, venue, sym, since)
                f.to_csv(d / f"{b}_funding.csv.gz", index=False)
                first = pd.to_datetime(f.ts.min(), unit="ms").date() if len(f) else "-"
                msg.append(f"funding {len(f):,} from {first}")

            def mark():
                if a.skip_existing and (d / f"{b}_mark1h.csv.gz").exists():
                    return
                k = _ohlcv(e, sym, since, venue, price="mark")
                k["close"] = k.close / mult
                k.to_csv(d / f"{b}_mark1h.csv.gz", index=False)
                first = pd.to_datetime(k.ts.min(), unit="ms").date() if len(k) else "-"
                msg.append(f"mark {len(k):,} h from {first}")

            def spot():
                ssym, _ = _resolve(es, b, spot=True)
                if ssym:
                    sp = _ohlcv(es, ssym, since, venue)
                    sp.to_csv(d / f"{b}_spot1h.csv.gz", index=False)
                    msg.append(f"spot {len(sp):,} h")

            if not a.only_mark:
                step("perp", perp)
                step("funding", funding)
            if a.mark or a.only_mark:
                step("mark", mark)
            if es is not None:
                step("spot", spot)
            lines.append(" ".join(msg))
            print("  " + lines[-1], flush=True)
        return f"{venue}: done ({len(lines)} symbols)"

    venues = [v.strip() for v in a.venues.split(",") if v.strip()]
    with ThreadPoolExecutor(max_workers=len(venues)) as ex:  # one thread per venue: each keeps its own rate limit
        for r in ex.map(venue_job, venues):
            print(r, flush=True)
    return 0


# ── loading ────────────────────────────────────────────────────────────────────
def _read(path: Path, col: str) -> pd.Series:
    if not path.exists():
        return pd.Series(dtype=float)
    df = pd.read_csv(path)
    if not len(df):
        return pd.Series(dtype=float)
    s = pd.Series(df[col].astype(float).to_numpy(), index=pd.to_datetime(df.ts.astype("int64"), unit="ms"))
    return s[~s.index.duplicated()].sort_index()


def _funding_frame(f: pd.Series, grid: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per hourly bar: funding paid in the bar (bp), the last known rate per 8h (bp), and whether it is fresh."""
    paid = np.zeros(len(grid))
    if not len(f):
        return paid, np.full(len(grid), np.nan), np.zeros(len(grid), bool)
    pos = grid.searchsorted(f.index.floor("h"), side="left")
    ok = pos < len(grid)
    np.add.at(paid, pos[ok], 1e4 * f.to_numpy()[ok])
    gap_h = f.index.to_series().diff().dt.total_seconds().div(3600).bfill().fillna(8).to_numpy()
    iv = np.select([gap_h <= 1.5, gap_h <= 3, gap_h <= 6], [1.0, 2.0, 4.0], 8.0)
    per8 = pd.Series(1e4 * f.to_numpy() * 8 / iv, index=f.index.floor("h"))
    per8 = per8[~per8.index.duplicated(keep="last")]
    ivs = pd.Series(iv, index=f.index.floor("h"))
    ivs = ivs[~ivs.index.duplicated(keep="last")]
    last_t = pd.Series(f.index.floor("h"), index=f.index.floor("h"))
    last_t = last_t[~last_t.index.duplicated(keep="last")]
    fc = per8.reindex(grid, method="ffill").to_numpy()
    lt = last_t.reindex(grid, method="ffill")
    iv_now = ivs.reindex(grid, method="ffill").fillna(8).to_numpy()
    age_h = ((grid - pd.DatetimeIndex(lt.to_numpy())).total_seconds() / 3600).to_numpy()
    fresh = np.isfinite(fc) & (age_h <= 1.5 * iv_now + 1)
    return paid, fc, fresh


def _price(path: Path, grid: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray]:
    s = _read(path, "close")
    if not len(s):
        return np.full(len(grid), np.nan), np.zeros(len(grid), bool)
    s.index = s.index.floor("h")
    raw = s.reindex(grid)
    return raw.ffill(limit=2).to_numpy(), raw.notna().to_numpy()


# ── simulation core ────────────────────────────────────────────────────────────
@njit(cache=True)
def _core(s, z, gfc, fpay, valid, entry, exitb, gapmode, cost, allow_pos, allow_neg, patience=0):
    """s: price gap ln(G/L) in bp; gfc: forecast funding gap per 8h (G minus L, bp); fpay: funding paid in the bar for
    d = +1 (short G, long L), bp. d = +1 when G pays more. patience > 0: when the exit signal comes, wait up to that many
    hours for the price gap to come back to its recent median before unwinding (payer-side covering spikes the price
    right after a print); funding that falls in the wait is booked. Returns hourly P&L (bp) and per-trade records."""
    T = s.shape[0]
    pnl = np.zeros(T)
    t_in = np.zeros(T, np.int64)
    t_out = np.zeros(T, np.int64)
    dirs = np.zeros(T, np.int64)
    fund = np.zeros(T)
    gap = np.zeros(T)
    mae = np.zeros(T)
    pos = 0
    n = 0
    tp = 0.0
    wait_until = -1
    for t in range(1, T):
        if pos != 0:
            g = -pos * (s[t] - s[t - 1])
            f = pos * fpay[t]
            pnl[t] += g + f
            gap[n] += g
            fund[n] += f
            tp += g + f
            if tp < mae[n]:
                mae[n] = tp
            leave = False
            if not valid[t]:
                leave = True
            elif wait_until >= 0:                              # waiting to unwind
                if pos * gfc[t] >= entry:                       # the gap pays again: keep holding
                    wait_until = -1
                elif pos * z[t] <= 0 or t >= wait_until:        # price gap back to normal, or out of time
                    leave = True
            elif pos * gfc[t] < exitb:
                if patience > 0 and pos * z[t] > 0:             # gap still stretched against the unwind: wait
                    wait_until = t + patience
                else:
                    leave = True
            if leave:
                pnl[t] -= cost
                t_out[n] = t
                n += 1
                pos = 0
                wait_until = -1
            continue
        if valid[t] and abs(gfc[t]) >= entry:
            d = 1 if gfc[t] > 0 else -1
            if (d == 1 and not allow_pos) or (d == -1 and not allow_neg):
                continue
            if gapmode == 1 and d * z[t] < 0:
                continue
            pos = d
            pnl[t] -= cost
            t_in[n] = t
            dirs[n] = d
            fund[n] = 0.0
            gap[n] = 0.0
            mae[n] = -cost
            tp = -cost
    if pos != 0:
        pnl[T - 1] -= cost
        t_out[n] = T - 1
        n += 1
    return pnl, t_in[:n], t_out[:n], dirs[:n], fund[:n], gap[:n], mae[:n]


def _pair_inputs(root: Path, base: str, vG: str, vL: str, kindL: str = "perp1h", fundL: bool = True,
                 kindG: str = "perp1h"):
    if kindG == "mark1h" and kindL == "perp1h":
        kindL = "mark1h"
        for v in (vG, vL):                                    # some venues return trade candles for "mark": reject them
            mk = _read(root / v / f"{base}_mark1h.csv.gz", "close")
            tr = _read(root / v / f"{base}_perp1h.csv.gz", "close")
            if not len(mk) or not len(tr):
                return None
            j = pd.concat([mk.groupby(mk.index.floor("h")).last(), tr.groupby(tr.index.floor("h")).last()],
                          axis=1, join="inner").dropna()
            if not len(j) or (j.iloc[:, 0] == j.iloc[:, 1]).mean() > 0.95:
                return None
    pG = _read(root / vG / f"{base}_{kindG}.csv.gz", "close")
    pL = _read(root / vL / f"{base}_{kindL}.csv.gz", "close")
    if not len(pG) or not len(pL):
        return None
    lo = max(pG.index.min(), pL.index.min()).floor("h")
    hi = min(pG.index.max(), pL.index.max()).floor("h")
    if hi - lo < pd.Timedelta(days=30):
        return None
    grid = pd.date_range(lo, hi, freq="h")
    PG, okG = _price(root / vG / f"{base}_{kindG}.csv.gz", grid)
    PL, okL = _price(root / vL / f"{base}_{kindL}.csv.gz", grid)
    volG = _read(root / vG / f"{base}_perp1h.csv.gz", "vol")
    volL = _read(root / vL / f"{base}_{'spot1h' if kindL == 'spot1h' else 'perp1h'}.csv.gz", "vol")
    volG = (volG.groupby(volG.index.floor("h")).last().reindex(grid).fillna(0).to_numpy() if len(volG)
            else np.zeros(len(grid)))
    volL = (volL.groupby(volL.index.floor("h")).last().reindex(grid).fillna(0).to_numpy() if len(volL)
            else np.zeros(len(grid)))
    payG, fcG, frG = _funding_frame(_read(root / vG / f"{base}_funding.csv.gz", "rate"), grid)
    if fundL:
        payL, fcL, frL = _funding_frame(_read(root / vL / f"{base}_funding.csv.gz", "rate"), grid)
    else:                                                     # spot leg: no funding
        payL, fcL, frL = np.zeros(len(grid)), np.zeros(len(grid)), np.ones(len(grid), bool)
    with np.errstate(invalid="ignore", divide="ignore"):
        s = 1e4 * np.log(PG / PL)
    s_ser = pd.Series(s, index=grid)
    z = (s_ser - s_ser.rolling(72, min_periods=24).median()).to_numpy()
    valid = np.isfinite(s) & frG & frL & np.isfinite(z)
    s = pd.Series(s).ffill().fillna(0).to_numpy()
    z = np.nan_to_num(z)
    gfc = np.nan_to_num(fcG - fcL)
    fpay = payG - payL
    return {"grid": grid, "s": s, "z": z, "gfc": gfc, "fpay": fpay, "valid": valid, "PG": PG, "PL": PL,
            "payG": payG, "cover": float(valid.mean()), "okG": okG, "okL": okL, "volG": volG, "volL": volL,
            "valid_days": float(valid.sum() / 24)}


def _leg_moves(PG, PL, t_in, t_out, dirs):
    """Worst single-leg adverse move (fraction) during each trade: d=+1 is short G (hurt by G rising) and long L."""
    out = np.zeros(len(t_in))
    for k in range(len(t_in)):
        a, b = t_in[k], t_out[k] + 1
        g, l_ = PG[a:b], PL[a:b]
        g0, l0 = PG[a], PL[a]
        if dirs[k] == 1:
            up_g, dn_l = np.nanmax(g) / g0 - 1, 1 - np.nanmin(l_) / l0
        else:
            up_g, dn_l = 1 - np.nanmin(g) / g0, np.nanmax(l_) / l0 - 1
        out[k] = max(up_g, dn_l)
    return out


def _grid_cells(a):
    return [(e, x, gm, pt) for e in (float(v) for v in a.entries.split(",")) for x in (float(v) for v in a.exits.split(","))
            for gm in ((0, 1) if a.gapmode == "both" else ((1,) if a.gapmode == "favourable" else (0,)))
            for pt in (int(v) for v in a.patience.split(",")) if x < e]


def _run(a, pairs, cost: float, allow_neg: bool, title: str) -> int:
    """pairs: list of (label, inputs). Grid on the first half, the chosen cell judged on the second half."""
    if not pairs:
        print("no pair with data: run `download` (and check `coverage`)")
        return 1
    t_all = pd.DatetimeIndex(sorted(set().union(*[set(p[1]["grid"][[0, -1]]) for p in pairs])))
    split = pd.Timestamp(a.split) if a.split else t_all.min() + (t_all.max() - t_all.min()) / 2
    cells = _grid_cells(a)
    rows, keep = [], {}
    for cell in cells:
        e, x, gm, pt = cell
        tot = {"first": 0.0, "second": 0.0}
        hours = {"first": 0, "second": 0}
        ntr = {"first": 0, "second": 0}
        for lab, P in pairs:
            pnl, t_in, t_out, dirs, fund, gap, mae = _core(P["s"], P["z"], P["gfc"], P["fpay"], P["valid"],
                                                           e, x, gm, cost, True, allow_neg, pt)
            first = P["grid"] < split
            tot["first"] += pnl[first].sum()
            tot["second"] += pnl[~first].sum()
            for k in range(len(t_in)):
                half = "first" if P["grid"][t_in[k]] < split else "second"
                ntr[half] += 1
                hours[half] += int(t_out[k] - t_in[k])
        rows.append({"entry_bp8h": e, "exit_bp8h": x, "gap_rule": "favourable" if gm else "any", "wait_h": pt,
                     "trades_1st": ntr["first"], "net_bp_1st": tot["first"],
                     "deployed_%yr_1st": tot["first"] / 100 / max(hours["first"] / 8760, 1e-9),
                     "trades_2nd": ntr["second"], "net_bp_2nd": tot["second"],
                     "deployed_%yr_2nd": tot["second"] / 100 / max(hours["second"] / 8760, 1e-9)})
    G = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    pd.set_option("display.max_rows", 400)
    pd.set_option("display.float_format", lambda v: f"{v:,.2f}")
    print(f"{title}\nperiod {t_all.min()} .. {t_all.max()}, split {split}; {len(pairs)} pairs; cost per side "
          f"{cost:.2f} bp (round trip {2 * cost:.2f}); funding forecast = last print; net bp summed over all pairs "
          f"($1 notional per leg per position)")
    print("\n1. grid (chosen on the FIRST half only)")
    print(G.to_string(index=False))
    best = G.sort_values("net_bp_1st", ascending=False).iloc[0]
    e, x, gm, pt = best.entry_bp8h, best.exit_bp8h, 1 if best.gap_rule == "favourable" else 0, int(best.wait_h)
    print(f"\n   chosen on the first half: entry {e:g} bp/8h, exit {x:g} bp/8h, gap rule {best.gap_rule}, "
          f"wait to unwind up to {pt} h")
    if len(set(int(v) for v in a.patience.split(","))) > 1:
        same = G[(G.entry_bp8h == e) & (G.exit_bp8h == x) & (G.gap_rule == best.gap_rule)]
        print("   waiting to unwind vs unwinding at once, same entry/exit, second half: "
              + "; ".join(f"wait {int(r.wait_h)} h: {r.net_bp_2nd:,.0f} bp" for r in same.itertuples()))

    per, trades, daily, conc = [], [], [], []
    for lab, P in pairs:
        pnl, t_in, t_out, dirs, fund, gap, mae = _core(P["s"], P["z"], P["gfc"], P["fpay"], P["valid"],
                                                       e, x, gm, cost, True, allow_neg, pt)
        legmv = _leg_moves(P["PG"], P["PL"], t_in, t_out, dirs) if len(t_in) else np.zeros(0)
        g = P["grid"]
        sec = g >= split
        d = pd.Series(pnl, index=g)
        daily.append(d)
        open_ = np.zeros(len(g))
        for k in range(len(t_in)):
            open_[t_in[k]:t_out[k]] = 1
        conc.append(pd.Series(open_, index=g))
        hold = (t_out - t_in).astype(float)
        n = len(t_in)
        net = fund + gap - 2 * cost
        for k in range(n):
            trades.append({"pair": lab, "t_in": g[t_in[k]], "hours": hold[k], "dir": int(dirs[k]), "fund_bp": fund[k],
                           "gap_bp": gap[k], "net_bp": net[k], "mae_bp": mae[k], "leg_move_%": 100 * legmv[k]})
        per.append({"pair": lab, "cover_%": 100 * P["cover"], "trades": n,
                    "hold_med_h": float(np.median(hold)) if n else np.nan,
                    "fund_bp/tr": fund.mean() if n else np.nan, "gap_bp/tr": gap.mean() if n else np.nan,
                    "net_bp/tr": net.mean() if n else np.nan, "win_%": 100 * (net > 0).mean() if n else np.nan,
                    "net_bp_2nd": pnl[sec].sum(), "deployed_%yr": pnl.sum() / 100 / max(hold.sum() / 8760, 1e-9),
                    "worst_mae_bp": mae.min() if n else np.nan,
                    "worst_leg_move_%": 100 * legmv.max() if n else np.nan})
    Pt = pd.DataFrame(per).sort_values("net_bp_2nd", ascending=False)
    print("\n2. every pair at the chosen cell (net_bp_2nd = second half only; deployed = return while a position is open)")
    print(Pt.to_string(index=False))
    T = pd.DataFrame(trades)
    if not len(T):
        print("no trades")
        return 0
    D = pd.concat(daily, axis=1).fillna(0).sum(axis=1)
    D = D.groupby(D.index.floor("D")).sum()
    D2 = D[D.index >= split.floor("D")]
    C = pd.concat(conc, axis=1).fillna(0).sum(axis=1)
    t2 = D2.mean() / (D2.std(ddof=1) / np.sqrt(len(D2))) if len(D2) > 2 and D2.std() > 0 else np.nan
    top3 = D2.sort_values(ascending=False).head(3).sum() / D2.sum() * 100 if D2.sum() > 0 else np.nan
    print("\n3. second half, all pairs combined (bp, $1 notional per leg per position)")
    print(f"   net {D2.sum():,.0f} bp over {len(D2)} days; t by day {t2:.2f}; positive days "
          f"{(D2 > 0).mean() * 100:.0f}%; best 3 days = {top3:.0f}% of the total; without them "
          f"{D2.sort_values(ascending=False).iloc[3:].sum():,.0f} bp")
    T2 = T[T.t_in >= split]
    if len(T2):
        print(f"   trades {len(T2)}; hold median {T2.hours.median():.0f} h, 90th pct {T2.hours.quantile(0.9):.0f} h; "
              f"per trade: funding {T2.fund_bp.mean():+.1f} bp, price gap {T2.gap_bp.mean():+.1f} bp, fees "
              f"{-2 * cost:.1f} bp, net {T2.net_bp.mean():+.1f} bp; win {100 * (T2.net_bp > 0).mean():.0f}%")
    q95 = C.quantile(0.95)
    ann = D.sum() / 100 / (len(D) / 365)                       # % of $1 per year, summed over pairs
    print(f"\n4. capital: open positions at once median {C.median():.0f}, 95th pct {q95:.0f}, max {C.max():.0f}; "
          f"P&L {ann:.1f}% a year of $1 per leg, summed over pairs")
    for L in (3.0, 5.0, 10.0):
        cap = max(q95, 1) * 2 / L                              # two legs, each margined at 1/L
        print(f"   at {L:g}x per leg, capital for the 95th-pct load = {cap:.2f} -> {ann / cap:.1f}% a year on capital "
              f"(second half: {D2.sum() / 100 / (len(D2) / 365) / cap:.1f}%)")
    lm = T["leg_move_%"]
    print(f"   single-leg adverse move during a trade: median {lm.median():.1f}%, 99th pct {lm.quantile(0.99):.1f}%, "
          f"max {lm.max():.1f}%  -> without topping up margin, a leg at L x is liquidated near a {100 / 3:.0f}% move "
          f"at 3x, 20% at 5x, 10% at 10x; trades that would have hit it: "
          + ", ".join(f"{L:g}x {(lm >= 100 / L * 0.9).sum()}" for L in (3, 5, 10)))
    _print_event_study(pairs)
    out = Path(a.data).expanduser() / f"{a.cmd}_trades.csv"
    T.to_csv(out, index=False)
    print(f"\nsaved {out}")
    return 0


def _print_event_study(pairs, big_bp: float = 2.0):
    """Price gap (G vs L) around large funding prints on G, signed by the print: positive = the paying side's price
    rises after the print (payers covering), as James describes. bp, mean over prints of |rate| >= big_bp."""
    ks = (0, 1, 2, 4, 8)
    acc = {k: [] for k in ks}
    for _, P in pairs:
        s, pay, v = P["s"], P["payG"], P["valid"]
        idx = np.where((np.abs(pay) >= big_bp) & v)[0]
        idx = idx[(idx >= 1) & (idx + max(ks) < len(s))]
        for k in ks:
            acc[k].append(np.sign(pay[idx]) * (s[idx + k] - s[idx - 1]))
    allk = {k: np.concatenate(acc[k]) if acc[k] else np.zeros(0) for k in ks}
    n = len(allk[0])
    if not n:
        return
    print(f"\n5. price gap around large funding prints on the lagger (|print| >= {big_bp:g} bp; {n:,} prints), bp, "
          f"signed so that + means the payers' side got more expensive vs the leader after the print")
    print("   " + "   ".join(f"+{k} h: {allk[k].mean():+.2f} (t {allk[k].mean() / (allk[k].std(ddof=1) / np.sqrt(n)):.1f})"
                           for k in ks))


def _bases(a):
    return [x.strip() for x in a.symbols.split(",") if x.strip()]


def cmd_backtest(a) -> int:
    root = Path(a.data).expanduser()
    leaders = [v for v in a.leaders.split(",") if v]
    laggers = [v for v in a.laggers.split(",") if v]
    fee_l = a.fee_maker if a.maker_leg == "leader" else a.fee_taker
    fee_g = a.fee_taker if a.maker_leg == "leader" else a.fee_maker
    cost = fee_l + fee_g + a.slip_bp
    pairs = []
    for b in _bases(a):
        for vL in leaders:
            for vG in laggers:
                P = _pair_inputs(root, b, vG, vL)
                if P is not None:
                    pairs.append((f"{b} {vG}/{vL}", P))
    title = (f"FUNDING SPREAD perp vs perp: laggers {laggers} against leaders {leaders}; fees: leader "
             f"{'maker' if a.maker_leg == 'leader' else 'taker'} {fee_l:g} bp, lagger "
             f"{'taker' if a.maker_leg == 'leader' else 'maker'} {fee_g:g} bp, slippage {a.slip_bp:g} bp per side")
    return _run(a, pairs, cost, True, title)


def cmd_carry(a) -> int:
    root = Path(a.data).expanduser()
    cost = a.fee_spot + a.fee_maker + a.slip_bp
    pairs = []
    for v in (x for x in a.venues.split(",") if x):
        for b in _bases(a):
            P = _pair_inputs(root, b, v, v, kindL="spot1h", fundL=False)
            if P is not None:
                pairs.append((f"{b} {v} spot/perp", P))
    title = (f"CARRY long spot / short perp on one venue; fees: spot {a.fee_spot:g} bp, perp maker {a.fee_maker:g} bp, "
             f"slippage {a.slip_bp:g} bp per side; shorting spot not allowed")
    return _run(a, pairs, cost, False, title)


def cmd_coverage(a) -> int:
    root = Path(a.data).expanduser()
    rows = []
    for vdir in sorted(p for p in root.iterdir() if p.is_dir()):
        for b in _bases(a):
            f = _read(vdir / f"{b}_funding.csv.gz", "rate")
            k = _read(vdir / f"{b}_perp1h.csv.gz", "close")
            if not len(f) and not len(k):
                continue
            gaps = f.index.to_series().diff().dt.total_seconds().div(3600) if len(f) else pd.Series(dtype=float)
            rows.append({"venue": vdir.name, "symbol": b, "funding_from": f.index.min() if len(f) else None,
                         "prints": len(f), "interval_h_mode": gaps.round().mode().iloc[0] if len(gaps.dropna()) else None,
                         "max_gap_h": gaps.max() if len(gaps) else None, "perp_from": k.index.min() if len(k) else None,
                         "perp_hours": len(k)})
    R = pd.DataFrame(rows)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_rows", 500)
    print(R.to_string(index=False))
    if len(R):
        print("\nby venue: earliest funding print (median over symbols)")
        print(R.groupby("venue").funding_from.median().to_string())
    return 0


# ── verification ───────────────────────────────────────────────────────────────
def _stamp_alignment(pv: pd.Series, pb: pd.Series, f: pd.Series):
    """Correlation of each funding print with the mean price gap (this venue vs a reference, bp) over the closes in
    (T-16h, T-8h], (T-8h, T] and (T, T+8h] around its timestamp T. Bars are labelled by their open, so bar t closes
    at t+1h. Returns the three correlations, or None when there is too little data or no variation."""
    if not len(pv) or not len(pb) or len(f) < 100:
        return None
    j = pd.concat([pv.groupby(pv.index.floor("h")).last(), pb.groupby(pb.index.floor("h")).last()],
                  axis=1, join="inner").dropna()
    if len(j) < 500:
        return None
    s = 1e4 * np.log(j.iloc[:, 0] / j.iloc[:, 1])
    s = s.reindex(pd.date_range(s.index.min(), s.index.max(), freq="h"))
    m = s.rolling(8, min_periods=6).mean()                    # m[t]: closes of bars t-7..t, i.e. (t-7h, t+1h]
    T = f.index.floor("h")
    x = pd.DataFrame({"r": 1e4 * f.to_numpy(), "a": m.shift(9).reindex(T).to_numpy(),
                      "b": m.shift(1).reindex(T).to_numpy(), "c": m.shift(-7).reindex(T).to_numpy()}).dropna()
    if len(x) < 100 or x.r.std() == 0:
        return None
    return tuple(float(x.r.corr(x[c])) for c in ("a", "b", "c"))


def _late(P, k: int = 1):
    """Signals (funding forecast, price-gap z, validity) arrive k hours late; prices and payments do not move."""
    g = np.r_[np.zeros(k), P["gfc"][:-k]]
    zz = np.r_[np.zeros(k), P["z"][:-k]]
    vv = np.r_[np.zeros(k, bool), P["valid"][:-k]] & P["valid"]
    return P["s"], zz, g, P["fpay"], vv


def _fund_late(P, k: int = 1):
    s, z, g, fp, vv = _late(P, k)
    return np.zeros_like(s), z, g, fp, vv


def _fund_late_clip(c: float):
    """Funding only, 1 h late, and every payment on each leg clipped to +-c bp: what is left without the fat tail."""
    def f(P):
        s, z, g, _, vv = _late(P)
        payG = P["payG"]
        payL = payG - P["fpay"]
        return np.zeros_like(s), z, g, np.clip(payG, -c, c) - np.clip(payL, -c, c), vv
    return f


def _usd_vol_daily(path: Path, days: int = 90) -> float:
    """Median daily traded value over the last `days` days: candle volume x close (ccxt base units; check per venue)."""
    k, v = _read(path, "close"), _read(path, "vol")
    if not len(k) or not len(v):
        return np.nan
    u = (k * v).dropna()
    d = u.groupby(u.index.floor("D")).sum()
    d = d[d.index >= d.index.max() - pd.Timedelta(days=days)]
    return float(d.median()) if len(d) else np.nan


def cmd_verify(a) -> int:
    """Data integrity per venue and symbol, cross-venue sanity against Binance, and the P&L accounting identity."""
    root = Path(a.data).expanduser()
    venues = sorted(p.name for p in root.iterdir() if p.is_dir())
    now = pd.Timestamp.utcnow().tz_localize(None)
    rows = []
    for b in _bases(a):
        ref = _read(root / "binance" / f"{b}_perp1h.csv.gz", "close")
        ref_h = ref.groupby(ref.index.floor("h")).last() if len(ref) else ref
        ref_f = _read(root / "binance" / f"{b}_funding.csv.gz", "rate")
        for v in venues:
            k = _read(root / v / f"{b}_perp1h.csv.gz", "close")
            vol = _read(root / v / f"{b}_perp1h.csv.gz", "vol")
            f = _read(root / v / f"{b}_funding.csv.gz", "rate")
            m = _read(root / v / f"{b}_mark1h.csv.gz", "close")
            if not len(k) and not len(f):
                continue
            r, flags = {"venue": v, "sym": b}, []
            if len(k):
                kh = k.groupby(k.index.floor("h")).last()
                span = int((kh.index.max() - kh.index.min()) / pd.Timedelta(hours=1)) + 1
                r.update(perp_from=kh.index.min().strftime("%Y-%m-%d"), perp_h=len(kh),
                         perp_missing_pct=100 * (1 - len(kh) / span), perp_dup=int(k.index.floor("h").duplicated().sum()),
                         zero_vol_pct=100 * float((vol == 0).mean()) if len(vol) else np.nan,
                         flat_pct=100 * float((kh.diff() == 0).mean()),
                         max_1h_move_pct=100 * float(np.abs(np.log(kh).diff()).max()))
                if kh.index.max() < now - pd.Timedelta(days=2):
                    flags.append("ENDS-EARLY")
                if len(ref_h) and len(kh) < 0.9 * min(len(ref_h), 24 * (now - pd.Timestamp(a.since)).days) and v not in (
                        "gate", "kucoin"):
                    flags.append("SHORT-HISTORY")
                if r["zero_vol_pct"] > 5:
                    flags.append("ZERO-VOLUME")
                if r["max_1h_move_pct"] > 30:
                    flags.append("SPIKE")
                if r["perp_missing_pct"] > 2:
                    flags.append("GAPS")
                if len(ref_h) and v != "binance":
                    j = pd.concat([kh, ref_h], axis=1, join="inner").dropna()
                    if len(j):
                        gbp = 1e4 * np.log(j.iloc[:, 0] / j.iloc[:, 1])
                        r.update(gap_vs_binance_med_bp=float(gbp.median()), gap_abs_p99_bp=float(gbp.abs().quantile(.99)),
                                 gap_abs_max_bp=float(gbp.abs().max()))
                        if abs(r["gap_vs_binance_med_bp"]) > 50:
                            flags.append("PRICE-SCALE?")
                        if r["gap_abs_max_bp"] > 1000:
                            flags.append("PRICE-OUTLIER")
            if len(f):
                gh = f.index.to_series().diff().dt.total_seconds().div(3600).round()
                mode = float(gh.mode().iloc[0]) if len(gh.dropna()) else np.nan
                sec = f.index.minute * 60 + f.index.second            # a second or two past the hour is still on it
                r.update(fund_from=f.index.min().strftime("%Y-%m-%d"), prints=len(f), interval_h=mode,
                         irregular_pct=100 * float((gh.dropna() != mode).mean()) if len(gh.dropna()) else np.nan,
                         off_hour_pct=100 * float((np.minimum(sec, 3600 - sec) > 60).mean()),
                         rate_absmax_bp=1e4 * float(f.abs().max()), mean_bp_per_8h=1e4 * float(f.mean()) * 8 / (mode or 8))
                if len(ref_f) and v != "binance":
                    fd = f.groupby(f.index.floor("D")).sum()
                    rd = ref_f.groupby(ref_f.index.floor("D")).sum()
                    j = pd.concat([fd, rd], axis=1, join="inner").dropna()
                    if len(j) > 30:
                        r["fund_corr_binance"] = float(j.iloc[:, 0].corr(j.iloc[:, 1]))
                        if r["fund_corr_binance"] < 0.3:
                            flags.append("FUNDING-UNRELATED?")
                if r["rate_absmax_bp"] > 300:
                    flags.append("FUNDING-EXTREME")
                if r["off_hour_pct"] > 1:
                    flags.append("PRINT-TIMES")
                if len(k) and f.index.max() > k.index.max() + pd.Timedelta(hours=2):
                    flags.append("FUTURE-PRINT")                      # a print stamped after the last candle
            if len(m) and len(k):
                j = pd.concat([k.groupby(k.index.floor("h")).last(), m.groupby(m.index.floor("h")).last()],
                              axis=1, join="inner").dropna()
                if len(j):
                    d = (1e4 * np.log(j.iloc[:, 0] / j.iloc[:, 1])).abs()
                    r.update(last_vs_mark_med_bp=float(d.median()), last_vs_mark_p99_bp=float(d.quantile(.99)))
            r["flags"] = " ".join(flags)
            rows.append(r)
    V = pd.DataFrame(rows)
    pd.set_option("display.width", 320)
    pd.set_option("display.max_columns", 40)
    pd.set_option("display.max_rows", 1000)
    pd.set_option("display.float_format", lambda x: f"{x:,.2f}")
    print("1. data per venue and symbol (gap = this venue's perp vs Binance perp, same hour)")
    print(V.to_string(index=False))
    print("\n2. flags")
    flagged = V[V["flags"] != ""]
    print(flagged[["venue", "sym", "flags"]].to_string(index=False) if len(flagged) else "   none")
    print("\n3. per venue (medians over symbols)")
    cols = [c for c in ("perp_h", "zero_vol_pct", "flat_pct", "gap_abs_p99_bp", "prints", "fund_corr_binance",
                        "mean_bp_per_8h", "last_vs_mark_med_bp") if c in V]
    print(V.groupby("venue")[cols].median().to_string())
    print("\n3b. funding print times as stored (first four of BTC per venue; a print just before the hour is booked "
          "one bar early)")
    for v in venues:
        f = _read(root / v / "BTC_funding.csv.gz", "rate")
        if len(f):
            print(f"   {v:8s} " + "  ".join(t.strftime("%Y-%m-%d %H:%M:%S") for t in f.index[:4]))
    print("\n3c. what does a funding timestamp mean? Correlation of each print with the mean price gap (this venue's perp "
          "vs the reference perp)\n    in the 8 h before T-8, the 8 h before T, and the 8 h after T. Stamped at "
          "settlement -> the middle window wins.\n    The window after T winning means the stamp is the START of the "
          "period: booking the print at T would be look-ahead.\n    (median over symbols; reference Binance, Bybit "
          "for Binance itself)")
    al = []
    for v in venues:
        ref_v = "bybit" if v == "binance" else "binance"
        c3 = [x for x in (_stamp_alignment(_read(root / v / f"{b}_perp1h.csv.gz", "close"),
                                           _read(root / ref_v / f"{b}_perp1h.csv.gz", "close"),
                                           _read(root / v / f"{b}_funding.csv.gz", "rate")) for b in _bases(a)) if x]
        if not c3:
            continue
        m3 = np.nanmedian(np.array(c3), axis=0)
        wins = np.bincount(np.nanargmax(np.nan_to_num(np.array(c3), nan=-9), axis=1), minlength=3)
        verdict = ["computed a period earlier (known in advance: conservative)", "settlement (as booked)",
                   "START OF PERIOD: LOOK-AHEAD"][int(np.nanargmax(m3))]
        al.append({"venue": v, "symbols": len(c3), "T-16..T-8": m3[0], "T-8..T": m3[1], "T..T+8": m3[2],
                   "symbols won by each window": f"{wins[0]}/{wins[1]}/{wins[2]}", "stamp means": verdict})
    print(pd.DataFrame(al).to_string(index=False) if al else "   not enough data")
    # accounting identity on every pair: hourly P&L sums to funding + gap - fees per trade
    leaders = [v for v in a.leaders.split(",") if v]
    laggers = [v for v in a.laggers.split(",") if v]
    bad, n = 0, 0
    for b in _bases(a):
        for vL in leaders:
            for vG in laggers:
                P = _pair_inputs(root, b, vG, vL)
                if P is None:
                    continue
                pnl, t_in, t_out, dirs, fund, gap, mae = _core(P["s"], P["z"], P["gfc"], P["fpay"], P["valid"],
                                                               3.0, 0.0, 1, 3.0, True, True, 6)
                n += 1
                if abs(pnl.sum() - (fund.sum() + gap.sum() - 2 * 3.0 * len(t_in))) > 1e-6:
                    bad += 1
    print(f"\n4. accounting identity (hourly P&L = funding + price gap - fees, per trade): {n - bad} of {n} pairs OK")
    out = root / "verify.csv"
    V.to_csv(out, index=False)
    print(f"saved {out}")
    return 0


def _all_pairs(a, root: Path, kindG: str = "perp1h"):
    pairs = []
    for b in _bases(a):
        for vL in (v for v in a.leaders.split(",") if v):
            for vG in (v for v in a.laggers.split(",") if v):
                P = _pair_inputs(root, b, vG, vL, kindG=kindG)
                if P is not None:
                    pairs.append((f"{b} {vG}/{vL}", P))
    return pairs


def _evaluate(pairs, cell, cost, split, mutate=None) -> dict:
    e, x, gm, pt = cell
    daily, rows, opens = [], [], []
    for lab, P in pairs:
        s, z, gfc, fpay, valid = P["s"], P["z"], P["gfc"], P["fpay"], P["valid"]
        if mutate is not None:
            s, z, gfc, fpay, valid = mutate(P)
        pnl, t_in, t_out, dirs, fund, gap, mae = _core(s, z, gfc, fpay, valid, e, x, gm, cost, True, True, pt)
        daily.append(pd.Series(pnl, index=P["grid"]))
        op = np.zeros(len(pnl), np.float32)
        for k in range(len(t_in)):
            op[t_in[k]:t_out[k]] = 1
        opens.append(pd.Series(op, index=P["grid"]))
        for k in range(len(t_in)):
            rows.append({"pair": lab, "lagger": lab.split()[1].split("/")[0], "leader": lab.split("/")[1],
                         "sym": lab.split()[0], "t": P["grid"][t_in[k]], "fund": fund[k], "gap": gap[k],
                         "net": fund[k] + gap[k] - 2 * cost, "hours": int(t_out[k] - t_in[k])})
    if not daily:
        return {}
    D = pd.concat(daily, axis=1).fillna(0).sum(axis=1)
    D = D.groupby(D.index.floor("D")).sum()
    D2 = D[D.index >= split.floor("D")]
    T = pd.DataFrame(rows)
    T2 = T[T.t >= split] if len(T) else T
    rng = np.random.default_rng(0)
    boot = np.array([rng.choice(D2.to_numpy(), len(D2)).sum() for _ in range(2000)]) if len(D2) > 5 else np.array([np.nan])
    sd = D2.std(ddof=1)
    C = pd.concat(opens, axis=1).fillna(0).sum(axis=1)
    C2 = C[C.index >= split]
    load = max(float(C2.quantile(0.95)) if len(C2) else 1.0, 1.0)
    roc5 = D2.sum() / 100 / max(len(D2) / 365, 1e-9) / (load * 2 / 5)
    by_lag = (T2.groupby("lagger").net.mean() if len(T2) else pd.Series(dtype=float))
    return {"trades": len(T2), "net_bp": D2.sum(), "ci95_lo": np.nanpercentile(boot, 2.5),
            "ci95_hi": np.nanpercentile(boot, 97.5), "t_day": D2.mean() / (sd / np.sqrt(len(D2))) if sd > 0 else np.nan,
            "pos_days_%": 100 * (D2[D2 != 0] > 0).mean() if (D2 != 0).any() else np.nan,
            "fund_bp/tr": T2.fund.mean() if len(T2) else np.nan, "gap_bp/tr": T2.gap.mean() if len(T2) else np.nan,
            "net_bp/tr": T2.net.mean() if len(T2) else np.nan, "win_%": 100 * (T2.net > 0).mean() if len(T2) else np.nan,
            "load95": load, "roc_5x_%yr": roc5,
            "net_bp/tr by lagger": " ".join(f"{k}:{v:+.1f}" for k, v in by_lag.items()),
            "_T": T, "_D": D}


def _choose(pairs, a, cost, split):
    best, best_v = None, -np.inf
    for cell in _grid_cells(a):
        e, x, gm, pt = cell
        tot = 0.0
        for _, P in pairs:
            pnl, *_ = _core(P["s"], P["z"], P["gfc"], P["fpay"], P["valid"], e, x, gm, cost, True, True, pt)
            tot += pnl[P["grid"] < split].sum()
        if tot > best_v:
            best, best_v = cell, tot
    return best


def cmd_robust(a) -> int:
    """One configuration under every stress we can think of; second half only unless stated."""
    root = Path(a.data).expanduser()
    fee_l = a.fee_maker if a.maker_leg == "leader" else a.fee_taker
    fee_g = a.fee_taker if a.maker_leg == "leader" else a.fee_maker
    cost = fee_l + fee_g + a.slip_bp
    pairs = _all_pairs(a, root)
    if not pairs:
        print("no pairs: run download")
        return 1
    t_all = pd.DatetimeIndex(sorted(set().union(*[set(p[1]["grid"][[0, -1]]) for p in pairs])))
    split = pd.Timestamp(a.split) if a.split else t_all.min() + (t_all.max() - t_all.min()) / 2
    if a.cell:
        v = [float(x) for x in a.cell.split(",")]
        cell = (v[0], v[1], int(v[2]), int(v[3]))
    else:
        cell = _choose(pairs, a, cost, split)
    print(f"ROBUSTNESS  cell: entry {cell[0]:g} bp/8h, exit {cell[1]:g}, gap rule {'favourable' if cell[2] else 'any'}, "
          f"wait {cell[3]} h ({'given' if a.cell else 'chosen on the first half'}); cost per side {cost:g} bp; "
          f"split {split}; {len(pairs)} pairs")

    def shift(P, k):
        g = np.r_[np.zeros(k), P["gfc"][:-k]]
        zz = np.r_[np.zeros(k), P["z"][:-k]]
        vv = np.r_[np.zeros(k, bool), P["valid"][:-k]] & P["valid"]
        return P["s"], zz, g, P["fpay"], vv

    def novol(P):
        ok = (P["volG"] > 0) & (P["volL"] > 0)
        ok = ok & np.r_[False, ok[:-1]]
        return P["s"], P["z"], P["gfc"], P["fpay"], P["valid"] & ok

    variants = [
        ("base", pairs, cost, None),
        ("funding only (price-gap P&L removed)", pairs, cost,
         lambda P: (np.zeros_like(P["s"]), P["z"], P["gfc"], P["fpay"], P["valid"])),
        ("signals 1 h late", pairs, cost, lambda P: shift(P, 1)),
        ("signals 2 h late", pairs, cost, lambda P: shift(P, 2)),
        ("fees x2", pairs, 2 * cost, None),
        ("+5 bp slippage per side", pairs, cost + 5, None),
        ("+10 bp slippage per side", pairs, cost + 10, None),
        ("hours with zero volume excluded", pairs, cost, novol),
        ("pairs with >= 180 valid days only", [p for p in pairs if p[1]["valid_days"] >= 180], cost, None),
        ("pairs with >= 365 valid days only", [p for p in pairs if p[1]["valid_days"] >= 365], cost, None),
        ("funding only AND signals 1 h late", pairs, cost,
         lambda P: (np.zeros_like(P["s"]),) + shift(P, 1)[1:]),
        ("signals 1 h late AND +5 bp slippage", pairs, cost + 5, lambda P: shift(P, 1)),
        ("without HTX", [p for p in pairs if " htx/" not in p[0]], cost, None),
        ("HTX only", [p for p in pairs if " htx/" in p[0]], cost, None),
        ("HTX only, signals 1 h late", [p for p in pairs if " htx/" in p[0]], cost, lambda P: shift(P, 1)),
        ("HTX only, funding only AND 1 h late", [p for p in pairs if " htx/" in p[0]], cost,
         lambda P: (np.zeros_like(P["s"]),) + shift(P, 1)[1:]),
    ]
    base = _evaluate(pairs, cell, cost, split)
    if len(base.get("_T", [])):
        top = (base["_T"][base["_T"].t >= split].groupby("pair").net.sum().sort_values(ascending=False).head(5).index)
        variants.append(("without the 5 best pairs", [p for p in pairs if p[0] not in set(top)], cost, None))
    mark_pairs = _all_pairs(a, root, kindG="mark1h")
    if mark_pairs:
        labs = {p[0] for p in mark_pairs} & {p[0] for p in pairs}
        lo = {p[0]: p[1]["grid"][0] for p in mark_pairs}

        def same_window(P_list):                          # same pairs AND the same hours as the mark data
            out = []
            for lab, P in P_list:
                if lab in labs:
                    m = P["grid"] >= lo[lab]
                    out.append((lab, {k: (v[m] if isinstance(v, np.ndarray) and len(v) == len(P["grid"]) else v)
                                      for k, v in P.items()} | {"grid": P["grid"][m]}))
            return out
        variants.append(("mark subset: last-trade prices", same_window(pairs), cost, None))
        variants.append(("mark subset: MARK prices", [p for p in mark_pairs if p[0] in labs], cost, None))
        variants.append(("mark subset: MARK prices, 1 h late", [p for p in mark_pairs if p[0] in labs], cost,
                         lambda P: shift(P, 1)))
    rows = []
    for name, ps, c, mut in variants:
        r = base if (name == "base") else _evaluate(ps, cell, c, split, mut)
        if not r:
            continue
        rows.append({"variant": name, "pairs": len(ps), **{k: v for k, v in r.items() if not k.startswith("_")}})
    R = pd.DataFrame(rows)
    pd.set_option("display.width", 260)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.max_rows", 500)
    pd.set_option("display.float_format", lambda x: f"{x:,.2f}")
    print("\n1. stresses, second half (net_bp summed over pairs; ci95 = bootstrap over days)")
    print(R.to_string(index=False))
    T, D = base["_T"], base["_D"]
    T2 = T[T.t >= split]
    for key in ("lagger", "leader"):
        g = T2.groupby(key).agg(trades=("net", "size"), net_bp=("net", "sum"), net_bp_tr=("net", "mean"),
                                fund_tr=("fund", "mean"), gap_tr=("gap", "mean"), win=("net", lambda x: 100 * (x > 0).mean()))
        print(f"\n2. by {key}, second half")
        print(g.sort_values("net_bp", ascending=False).to_string())
    print("\n3. by year, whole period (selection was on the first half, so earlier years are in-sample)")
    yr = T.groupby(T.t.dt.year).agg(trades=("net", "size"), net_bp=("net", "sum"), net_bp_tr=("net", "mean"),
                                     fund_tr=("fund", "mean"), gap_tr=("gap", "mean"))
    print(yr.to_string())
    s_ = T2.groupby("sym").net.sum().sort_values()
    print("\n4. by symbol, second half: worst 8 / best 8 (bp)")
    print("   worst: " + ", ".join(f"{k} {v:,.0f}" for k, v in s_.head(8).items()))
    print("   best:  " + ", ".join(f"{k} {v:,.0f}" for k, v in s_.tail(8)[::-1].items()))
    hz = T2.hours
    print(f"\n5. holding time, second half: median {hz.median():.0f} h, 75th {hz.quantile(.75):.0f} h, "
          f"90th {hz.quantile(.9):.0f} h, max {hz.max():.0f} h; trades closed within one print interval: "
          f"{100 * (hz <= 8).mean():.0f}%")
    out = root / "robust.csv"
    R.to_csv(out, index=False)
    print(f"\nsaved {out}")
    return 0


def cmd_deepdive(a) -> int:
    """One lagger (default HTX) in the realistic case -- funding only, signals 1 h late -- against holding the spread
    all the time; by quarter; by symbol; how much of the funding comes from large prints; how much it can take."""
    root = Path(a.data).expanduser()
    lag = a.lagger
    costs = [float(x) for x in a.costs.split(",") if x]
    v = [float(x) for x in (a.cell or "3,0,1,6").split(",")]
    cell = (v[0], v[1], int(v[2]), int(v[3]))
    pairs = []
    for b in _bases(a):
        for vL in (x for x in a.leaders.split(",") if x):
            P = _pair_inputs(root, b, lag, vL)
            if P is not None:
                pairs.append((f"{b} {lag}/{vL}", P))
    if not pairs:
        print(f"no pairs with {lag}: run download")
        return 1
    t_all = pd.DatetimeIndex(sorted(set().union(*[set(p[1]["grid"][[0, -1]]) for p in pairs])))
    split = pd.Timestamp(a.split) if a.split else t_all.min() + (t_all.max() - t_all.min()) / 2
    print(f"DEEP DIVE  lagger {lag}, {len(pairs)} pairs; cell: entry {cell[0]:g} bp/8h, exit {cell[1]:g}, gap rule "
          f"{'favourable' if cell[2] else 'any'}, wait {cell[3]} h; costs per side {costs} bp; second half from {split}")
    pd.set_option("display.width", 260)
    pd.set_option("display.max_columns", 40)
    pd.set_option("display.max_rows", 500)
    pd.set_option("display.float_format", lambda x: f"{x:,.2f}")

    REAL = "funding only, signals 1 h late  <- realistic"
    variants = [
        ("as backtested: last-trade price gap, same bar", pairs, None),
        ("funding only", pairs, lambda P: (np.zeros_like(P["s"]), P["z"], P["gfc"], P["fpay"], P["valid"])),
        (REAL, pairs, _fund_late),
        ("   same, signals 2 h late", pairs, lambda P: _fund_late(P, 2)),
        ("   same, every print clipped to +-5 bp per leg", pairs, _fund_late_clip(5.0)),
        ("   same, every print clipped to +-2 bp per leg", pairs, _fund_late_clip(2.0)),
        ("   same, Binance as the only leader", [p for p in pairs if p[0].endswith("/binance")], _fund_late),
    ]
    rows, keep = [], {}
    for name, ps, mut in variants:
        row = {"variant": name, "pairs": len(ps)}
        for c in costs:
            r = _evaluate(ps, cell, c, split, mut)
            if not r:
                break
            keep[(name, c)] = r
            if "trades" not in row:
                row.update({"trades": r["trades"], "fund/tr": r["fund_bp/tr"], "gap/tr": r["gap_bp/tr"],
                            "load95": r["load95"]})
            row.update({f"net/tr@{c:g}": r["net_bp/tr"], f"t_day@{c:g}": r["t_day"], f"roc5x%@{c:g}": r["roc_5x_%yr"]})
        rows.append(row)
    # static: short the lagger and long the leader all the time (one round trip per pair), funding only
    st, daily = [], []
    for lab, P in pairs:
        m = (P["grid"] >= split) & P["valid"]
        if m.sum() < 24 * 30:
            continue
        F, yrs = float(P["fpay"][m].sum()), m.sum() / 8760
        st.append({"pair": lab, "sym": lab.split()[0], "leader": lab.split("/")[1], "bp_8h": F / m.sum() * 8,
                   **{f"roc{c:g}": (F - 2 * c) / 100 / yrs / (2 / 5) for c in costs}})
        daily.append(pd.Series(np.where(m, P["fpay"], 0.0), index=P["grid"]))
    S = pd.DataFrame(st)
    if len(S):
        Dd = pd.concat(daily, axis=1).fillna(0).sum(axis=1)
        Dd = Dd.groupby(Dd.index.floor("D")).sum()
        Dd = Dd[Dd.index >= split.floor("D")]
        t_st = Dd.mean() / (Dd.std(ddof=1) / np.sqrt(len(Dd))) if Dd.std() > 0 else np.nan
        row = {"variant": "static: always short the lagger, long the leader", "pairs": len(S), "trades": len(S),
               "fund/tr": np.nan, "gap/tr": np.nan, "load95": float(len(S))}
        for c in costs:
            row.update({f"net/tr@{c:g}": np.nan, f"t_day@{c:g}": t_st, f"roc5x%@{c:g}": S[f"roc{c:g}"].mean()})
        rows.append(row)
        for ldr in sorted(S.leader.unique()):
            sub = S[S.leader == ldr]
            row = {"variant": f"   static, {ldr} as the leader", "pairs": len(sub), "trades": len(sub),
                   "fund/tr": np.nan, "gap/tr": np.nan, "load95": float(len(sub))}
            for c in costs:
                row.update({f"net/tr@{c:g}": np.nan, f"t_day@{c:g}": np.nan, f"roc5x%@{c:g}": sub[f"roc{c:g}"].mean()})
            rows.append(row)
    print("\n1. second half. roc5x% = net per year on capital at 5x per leg (capital for the 95th-percentile number "
          "of open pairs);\n   the static row needs capital for every pair all the time. t_day: daily P&L over all pairs.")
    print(pd.DataFrame(rows).to_string(index=False))

    rs = {c: keep.get((REAL, c)) for c in costs}
    if not all(rs.values()):
        return 0
    cL, cH = costs[0], costs[-1]
    T = rs[cH]["_T"].copy()
    if not len(T):                                            # no trades at this cell: keep the static parts
        T = pd.DataFrame({"sym": pd.Series(dtype=object), "t": pd.Series(dtype="datetime64[ns]"),
                          "fund": pd.Series(dtype=float), "gap": pd.Series(dtype=float), "net": pd.Series(dtype=float)})
    T["q"] = T.t.dt.to_period("Q")
    Fh = pd.concat([pd.Series(np.where(P["valid"], P["fpay"], 0.0), index=P["grid"]) for _, P in pairs],
                   axis=1).fillna(0).sum(axis=1)
    Hh = pd.concat([pd.Series(P["valid"].astype(float), index=P["grid"]) for _, P in pairs], axis=1).fillna(0).sum(axis=1)
    Dq = rs[cH]["_D"].groupby(rs[cH]["_D"].index.to_period("Q")).sum()
    Fq, Hq = Fh.groupby(Fh.index.to_period("Q")).sum(), Hh.groupby(Hh.index.to_period("Q")).sum()
    Q = T.groupby("q").agg(trades=("net", "size"), fund_tr=("fund", "mean"))
    Q[f"net_tr@{cL:g}"] = Q.fund_tr - 2 * cL
    Q[f"net_tr@{cH:g}"] = Q.fund_tr - 2 * cH
    Q[f"timed bp/pair-day@{cH:g}"] = Dq.reindex(Q.index) / (Hq.reindex(Q.index) / 24)
    Q["static bp/pair-day"] = Fq.reindex(Q.index) / (Hq.reindex(Q.index) / 24)
    Q["static bp/8h"] = Fq.reindex(Q.index) / Hq.reindex(Q.index) * 8
    Q["pairs"] = (Hq.reindex(Q.index) / (24 * 91)).round(1)
    print(f"\n2. by quarter, realistic case (whole period; the cell was fixed in advance, quarters before {split.date()} "
          f"were used to choose it)\n   timed = the strategy; static = always in. bp per pair-day is per unit of "
          f"notional on each leg.")
    print(Q.to_string())

    T2 = T[T.t >= split]
    G = T2.groupby("sym").agg(trades=("net", "size"), fund_tr=("fund", "mean"))
    G[f"net_tr@{cH:g}"] = G.fund_tr - 2 * cH
    G[f"net_bp@{cH:g}"] = T2.groupby("sym").net.sum()
    if len(S):
        G = G.reindex(sorted(set(G.index) | set(S.sym)))
        G["static bp/8h"] = S.groupby("sym").bp_8h.mean()
    G[f"{lag} $M/day"] = [_usd_vol_daily(root / lag / f"{b}_perp1h.csv.gz") / 1e6 for b in G.index]
    G["binance $M/day"] = [_usd_vol_daily(root / "binance" / f"{b}_perp1h.csv.gz") / 1e6 for b in G.index]
    G = G.sort_values(f"net_bp@{cH:g}", ascending=False)
    print(f"\n3. by symbol, second half, realistic case at {cH:g} bp per side; traded value = median day of the last "
          f"90 (candle volume x close)")
    print(G.to_string())
    ratio = (G[f"{lag} $M/day"] / G["binance $M/day"]).median()
    print(f"   median {lag}/Binance traded value: {ratio:.3f}"
          + ("   <- implausible: check the volume units of this venue" if np.isfinite(ratio) and not 0.002 < ratio < 5
             else ""))
    if "static bp/8h" in G:
        for lo_ in (1.0, 5.0):
            liq = G[G[f"{lag} $M/day"] >= lo_]
            if len(liq):
                r8 = liq["static bp/8h"].mean()
                print(f"   symbols trading >= ${lo_:g}M/day on {lag}: {len(liq)} ({', '.join(liq.index)}); static gap "
                      f"{r8:.2f} bp/8h = {r8 * 3 * 365 / 100:.1f}% a year on notional, unlevered")

    # where the funding comes from: size of the lagger's print in each bar we were paid
    bins, labs = [1e-9, 1, 2, 5, 10, 30], ["no lagger print", "<=1 bp", "1-2", "2-5", "5-10", "10-30", ">30"]
    acc, cnt, allc = np.zeros(7), np.zeros(7), []
    for _, P in pairs:
        s, z, g, fp, vv = _fund_late(P)
        _, t_in, t_out, dirs, *_ = _core(s, z, g, fp, vv, cell[0], cell[1], cell[2], 0.0, True, True, cell[3])
        for k in range(len(t_in)):
            bars = np.arange(t_in[k] + 1, t_out[k] + 1)
            bars = bars[P["grid"][bars] >= split]
            if not len(bars):
                continue
            con = dirs[k] * fp[bars]
            idx = np.digitize(np.abs(P["payG"][bars]), bins, right=True)
            np.add.at(acc, idx, con)
            np.add.at(cnt, idx, 1)
            allc.append(con[con != 0])
    tot = acc.sum()
    print(f"\n4. where the funding P&L comes from (second half, realistic case): size of the {lag} print in the bar")
    print(pd.DataFrame({"bucket": labs, "bars held": cnt.astype(int), "funding bp": acc,
                        "share %": 100 * acc / tot if tot else np.nan}).to_string(index=False))
    if allc:
        cc = np.sort(np.concatenate(allc))[::-1]
        top = cc[: max(1, len(cc) // 100)].sum()
        print(f"   best 1% of paid bars: {100 * top / cc.sum():.0f}% of the funding P&L ({len(cc):,} paid bars)")

    # capacity: 1% of the lagger's daily traded value per symbol, at the static rate
    if len(S) and G[f"{lag} $M/day"].notna().any():
        cap = 0.01 * G[f"{lag} $M/day"].fillna(0)
        rate = S.groupby("sym").bp_8h.mean().reindex(cap.index).fillna(0)
        usd = float((cap * 1e6 * rate.clip(lower=0) * 3 * 365 / 1e4).sum())
        print(f"\n5. capacity guess: 1% of each symbol's daily {lag} traded value per position = ${cap.sum():,.1f}M "
              f"notional per leg in total;\n   at the static funding gap that earns ~${usd / 1e6:,.2f}M a year before "
              f"costs (one leader per symbol)")

    # holding the spread: each leg sits on its own venue with its own margin. Worst move against a leg within a UTC
    # day, measured from the previous day's last close (margin topped up once a day); hourly closes, so a lower bound
    print(f"\n6. holding the spread (short {lag}, long Binance): worst move against a leg within one UTC day, from the "
          f"previous close;\n   hourly closes, so wicks are missed (a lower bound). 'days over Lx' = days the move "
          f"exceeds 1/L - 1% (isolated margin gone)")
    rows6, hit = [], []
    for b in G.index:
        pg, pl = (_read(root / v_ / f"{b}_perp1h.csv.gz", "close") for v_ in (lag, "binance"))
        if not len(pg) or not len(pl):
            continue
        pg, pl = (x.groupby(x.index.floor("h")).last() for x in (pg, pl))

        def day_move(px, up):
            d = px.index.floor("D")
            prev = px.groupby(d).last().shift(1)
            return (px.groupby(d).max() / prev - 1) if up else (1 - px.groupby(d).min() / prev)
        w = pd.concat([day_move(pg, True), day_move(pl, False)], axis=1).max(axis=1).dropna()
        if not len(w):
            continue
        r6 = {"sym": b, "days": len(w), "worst %": 100 * w.max(), "worst day": w.idxmax().date()}
        for L in (2, 3, 5):
            r6[f"days over {L}x"] = int((w >= 1 / L - 0.01).sum())
        rows6.append(r6)
        hit.append((w >= 1 / 3 - 0.01).rename(b))
    if rows6:
        R6 = pd.DataFrame(rows6).sort_values("worst %", ascending=False)
        print(R6.to_string(index=False))
        print("   total symbol-days over: " + ", ".join(f"{L}x {int(R6[f'days over {L}x'].sum())}" for L in (2, 3, 5)))
        Hd = pd.concat(hit, axis=1).fillna(False).sum(axis=1)
        top = Hd[Hd > 0].sort_values(ascending=False).head(5)
        if len(top):
            print("   days with most symbols over 3x: " + ", ".join(f"{d.date()} ({int(n)})" for d, n in top.items()))
    return 0


def cmd_htxraw(a) -> int:
    """Raw HTX funding records next to what is stored: which field ccxt keeps, whether a 'realized' rate differs,
    what the timestamp of the current record means. Needs the network (run it on the machine that downloads)."""
    from datetime import datetime, timezone
    root = Path(a.data).expanduser()
    e = _ex("htx")
    now = e.milliseconds()
    fmt = lambda ms: datetime.fromtimestamp(int(ms) / 1000, timezone.utc).strftime("%Y-%m-%d %H:%M:%S")  # noqa: E731
    print(f"now {fmt(now)} UTC, ccxt {__import__('ccxt').__version__}")
    for b in (x.strip() for x in a.raw_symbols.split(",") if x.strip()):
        sym, _ = _resolve(e, b, spot=False)
        if sym is None:
            print(f"{b}: no perp")
            continue
        print(f"\n{b}  ({sym})")
        try:
            cur = _retry(e.fetch_funding_rate, sym)
            ci = cur.get("info", {}) or {}
            print("   current record: " + ", ".join(f"{k}={ci[k]}" + (f" ({fmt(ci[k])})" if "time" in k and ci[k] else "")
                                                   for k in ci if k not in ("contract_code", "symbol")))
        except Exception as err:                               # noqa: BLE001
            print(f"   current record: ERROR {type(err).__name__}: {str(err)[:120]}")
        try:
            hist = _retry(e.fetch_funding_rate_history, sym, None, 100) or []
        except Exception as err:                               # noqa: BLE001
            print(f"   history: ERROR {type(err).__name__}: {str(err)[:120]}")
            continue
        if not hist:
            print("   history: empty")
            continue
        H = pd.DataFrame([{"ts": r["timestamp"], "kept": r["fundingRate"],
                           **{k: r["info"].get(k) for k in ("funding_rate", "realized_rate", "avg_premium_index")}}
                          for r in hist]).sort_values("ts")
        for k in ("funding_rate", "realized_rate", "avg_premium_index"):
            H[k] = pd.to_numeric(H[k], errors="coerce")
        print(f"   history: {len(H)} records {fmt(H.ts.min())} .. {fmt(H.ts.max())}; latest is "
              f"{(H.ts.max() - now) / HOUR:+.1f} h from now; raw keys: {sorted(hist[-1]['info'].keys())}")
        print("   last 3 raw: " + " | ".join(str(r["info"]) for r in hist[-3:]))
        if H.realized_rate.notna().any():
            d = 1e4 * (H.funding_rate - H.realized_rate)
            print(f"   funding_rate - realized_rate: equal in {100 * (d.abs() < 1e-6).mean():.0f}% of records, "
                  f"mean {d.mean():+.3f} bp, max |.| {d.abs().max():.3f} bp")
        else:
            print("   realized_rate: not in this endpoint")
        if H.avg_premium_index.notna().any():
            p = 1e4 * H.avg_premium_index
            formula = p + np.clip(1.0 - p, -5.0, 5.0)        # premium + clamp(interest - premium, +-5 bp), interest 1 bp
            dd = (1e4 * H.funding_rate - formula).abs()
            print(f"   funding_rate vs premium + clamp(1 bp - premium, +-5 bp) of the same record: within 0.1 bp in "
                  f"{100 * (dd < 0.1).mean():.0f}% (same-record premium -> the rate belongs to the period that ends at "
                  f"its stamp)")
        stored = _read(root / "htx" / f"{b}_funding.csv.gz", "rate")
        if len(stored):
            j = pd.concat([stored.rename("stored"),
                           pd.Series(H.funding_rate.to_numpy(), index=pd.to_datetime(H.ts, unit="ms")).rename("raw")],
                          axis=1, join="inner").dropna()
            print(f"   stored file vs raw funding_rate on {len(j)} common stamps: max |diff| "
                  f"{1e4 * (j.stored - j.raw).abs().max() if len(j) else float('nan'):.4f} bp")
    return 0


def cmd_selftest(a) -> int:
    import tempfile
    ok_all = []
    # 1) deterministic: G pays 3 bp per 8h more than L, prices identical, no fees -> 3 bp per print held
    T = 24 * 30
    s = np.zeros(T)
    gfc = np.full(T, 3.0)
    fpay = np.zeros(T)
    fpay[::8] = 3.0
    valid = np.ones(T, np.bool_)
    pnl, t_in, t_out, dirs, fund, gap, mae = _core(s, s, gfc, fpay, valid, 2.0, 0.0, 0, 0.0, True, True)
    exp = 3.0 * (len(range(8, T, 8)))
    ok = len(t_in) == 1 and abs(pnl.sum() - exp) < 1e-9 and abs(fund[0] - exp) < 1e-9
    ok_all.append(("constant funding gap held for the whole period, P&L = prints x 3 bp", ok))
    # 2) price gap moves against the short leg by 50 bp, funding 0 -> -50 bp - fees
    s2 = np.zeros(T)
    s2[100:] = 50.0
    g2 = np.full(T, 3.0)
    pnl2, t_in2, *_ = _core(s2, s2, g2, np.zeros(T), valid, 2.0, 0.0, 0, 4.0, True, True)
    ok_all.append(("price gap +50 bp against a short-G position costs 50 bp + 2 x fees", abs(pnl2.sum() + 58.0) < 1e-9))
    # 3) exit when the forecast flips; re-entry in the other direction
    g3 = np.where(np.arange(T) < 200, 3.0, -3.0)
    _, t_in3, t_out3, d3, *_ = _core(s, s, g3, np.zeros(T), valid, 2.0, 0.0, 0, 0.0, True, True)
    ok_all.append(("hold while it pays, exit on the flip, re-enter the other way",
                   len(t_in3) == 2 and t_out3[0] == 200 and d3[0] == 1 and d3[1] == -1))
    # 3b) patient exit: the gap spikes 20 bp against the unwind when the signal ends, then comes back two hours later
    s4 = np.zeros(T)
    z4 = np.zeros(T)
    s4[300:302] = 20.0
    z4[300:302] = 20.0
    g4 = np.where(np.arange(T) < 300, 3.0, -0.5)
    v4 = np.ones(T, np.bool_)
    p_now, *_ = _core(s4, z4, g4, np.zeros(T), v4, 2.0, 0.0, 0, 0.0, True, False, 0)
    p_wait, *_ = _core(s4, z4, g4, np.zeros(T), v4, 2.0, 0.0, 0, 0.0, True, False, 4)
    ok_all.append((f"waiting out a post-print spike: unwind at once {p_now.sum():+.0f} bp, wait {p_wait.sum():+.0f} bp",
                   abs(p_now.sum() + 20) < 1e-9 and abs(p_wait.sum()) < 1e-9))
    # 3c) no look-ahead: a print in the bar where we enter is NOT ours; the next one is
    s5 = np.zeros(20)
    g5 = np.r_[np.zeros(5), np.full(15, 5.0)]
    f5 = np.zeros(20)
    f5[5] = 100.0                                             # print in the entry bar (paid at its open, before we are in)
    f5[13] = 7.0                                              # next print
    p5, t5, *_ = _core(s5, s5, g5, f5, np.ones(20, np.bool_), 2.0, 0.0, 0, 0.0, True, True, 0)
    ok_all.append(("no look-ahead: the print in the entry bar is not earned, the next one is",
                   len(t5) == 1 and t5[0] == 5 and abs(p5.sum() - 7.0) < 1e-9))
    # 4) full pipeline on synthetic files: AR(1) funding gap with no edge and fees -> net negative;
    #    a persistent gap -> positive
    rng = np.random.default_rng(5)
    root = Path(tempfile.mkdtemp(prefix="fundspread_"))
    n = 24 * 400
    grid = pd.date_range("2024-01-01", periods=n, freq="h")
    ts = (grid - pd.Timestamp("1970-01-01")) // pd.Timedelta(milliseconds=1)
    px = 100 * np.exp(np.cumsum(rng.normal(0, 0.006, n)))
    for v in ("lead", "lag"):
        (root / v).mkdir()
    for base, mean_gap in (("EDGE", 4e-4), ("NOISE", 0.0)):
        if base == "EDGE":                                   # persistent gap: the last print predicts the next
            x = np.zeros(n)
            for i in range(1, n):
                x[i] = 0.995 * x[i - 1] + rng.normal(0, 2e-5)
        else:                                                # independent prints: the last one predicts nothing
            x = rng.normal(0, 3e-4, n)
        rate_lag = 1e-4 + mean_gap + x
        fts = ts[grid.hour % 8 == 0]
        pd.DataFrame({"ts": ts, "close": px * np.exp(rng.normal(0, 2e-4, n)), "vol": 1}).to_csv(
            root / "lag" / f"{base}_perp1h.csv.gz", index=False)
        pd.DataFrame({"ts": ts, "close": px, "vol": 1}).to_csv(root / "lead" / f"{base}_perp1h.csv.gz", index=False)
        pd.DataFrame({"ts": fts, "rate": rate_lag[grid.hour % 8 == 0]}).to_csv(root / "lag" / f"{base}_funding.csv.gz",
                                                                               index=False)
        pd.DataFrame({"ts": fts, "rate": 1e-4}).to_csv(root / "lead" / f"{base}_funding.csv.gz", index=False)
    res = {}
    for base in ("EDGE", "NOISE"):
        P = _pair_inputs(root, base, "lag", "lead")
        pnl, *_ = _core(P["s"], P["z"], P["gfc"], P["fpay"], P["valid"], 2.0, 0.5, 0, 4.0, True, True)
        res[base] = pnl.sum()
    ok_all.append((f"persistent +4 bp/8h gap is profitable ({res['EDGE']:,.0f} bp)", res["EDGE"] > 0))
    ok_all.append((f"independent prints (no edge) lose to fees ({res['NOISE']:,.0f} bp)", res["NOISE"] < 0))
    a.data, a.symbols, a.leaders, a.laggers = str(root), "EDGE,NOISE", "lead", "lag"
    rc = cmd_backtest(a)
    ok_all.append(("full backtest runs on synthetic files", rc == 0))
    a.cell = ""
    rc2 = cmd_robust(a)
    ok_all.append(("robustness report runs on synthetic files", rc2 == 0))
    rc3 = cmd_verify(a)
    ok_all.append(("verify runs on synthetic files", rc3 == 0))
    a.lagger, a.costs = "lag", "3,9"
    rc4 = cmd_deepdive(a)
    ok_all.append(("deep dive runs on synthetic files", rc4 == 0))
    # 5) the timestamp test tells a settlement stamp from a start-of-period stamp
    rng = np.random.default_rng(11)
    n5 = 24 * 200
    g5 = pd.date_range("2024-01-01", periods=n5, freq="h")
    x5 = np.zeros(n5)
    for i in range(1, n5):
        x5[i] = 0.9 * x5[i - 1] + rng.normal(0, 3.0)          # this venue's premium over the reference, bp
    pb5 = pd.Series(100.0, index=g5)
    pv5 = pd.Series(100 * np.exp(x5 / 1e4), index=g5)
    st5 = g5[g5.hour % 8 == 0][3:-3]
    ix = g5.get_indexer(st5)
    f_settle = pd.Series([1e-4 * x5[i - 8:i].mean() for i in ix], index=st5)   # premium of the period ending at T
    f_start = pd.Series([1e-4 * x5[i:i + 8].mean() for i in ix], index=st5)    # stamped when the period starts
    c_set, c_sta = _stamp_alignment(pv5, pb5, f_settle), _stamp_alignment(pv5, pb5, f_start)
    ok_all.append((f"timestamp test: settlement stamp -> middle window ({c_set[1]:.2f} vs {c_set[2]:.2f}), "
                   f"start stamp -> window after ({c_sta[2]:.2f} vs {c_sta[1]:.2f})",
                   int(np.argmax(c_set)) == 1 and int(np.argmax(c_sta)) == 2))
    print()
    for name, ok in ok_all:
        print(f"   {'PASS' if ok else 'FAIL'}  {name}")
    good = all(ok for _, ok in ok_all)
    print(f"   VERDICT: {'ALL PASS' if good else 'SOMETHING FAILED'}")
    return 0 if good else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("download", "coverage", "backtest", "carry", "selftest", "verify", "robust", "deepdive", "htxraw"):
        p = sub.add_parser(name)
        p.add_argument("--data", default="~/hma_data/fundspread")
        p.add_argument("--venues", default="binance,okx,bybit,gate,kucoin,htx,bitget",
                       help="download / carry: venues (ccxt: binance, okx, bybit, gate, kucoin, htx, bitget)")
        p.add_argument("--symbols", default=SYMBOLS, help="base assets (USDT perps; 1000x contracts are rescaled)")
        p.add_argument("--since", default="2023-01-01")
        p.add_argument("--spot", action="store_true", help="download: also spot 1h closes (for `carry`)")
        p.add_argument("--skip-existing", action="store_true", help="download: keep files already on disk")
        p.add_argument("--leaders", default="binance,okx,bybit")
        p.add_argument("--laggers", default="gate,kucoin,htx,bitget")
        p.add_argument("--entries", default="1,2,3,5,10", help="entry thresholds, bp of funding gap per 8h")
        p.add_argument("--exits", default="0,0.5,1", help="exit thresholds, bp per 8h (hold while the gap stays above)")
        p.add_argument("--gapmode", default="both", choices=["both", "any", "favourable"],
                       help="enter regardless of the price gap, only when it is in our favour, or test both")
        p.add_argument("--fee-maker", type=float, default=2.0)
        p.add_argument("--fee-taker", type=float, default=5.0)
        p.add_argument("--fee-spot", type=float, default=10.0, help="carry: spot fee per side, bp")
        p.add_argument("--slip-bp", type=float, default=2.0, help="extra cost per side on the taker leg, bp")
        p.add_argument("--maker-leg", default="leader", choices=["leader", "lagger"],
                       help="which venue gets the resting order (default: the leader; the lagger takes)")
        p.add_argument("--split", default="", help="date that splits choice and test (default: middle of the period)")
        p.add_argument("--patience", default="0,6", help="hours to wait for the price gap to normalise before unwinding")
        p.add_argument("--mark", action="store_true", help="download: also mark-price 1h candles (for `robust`)")
        p.add_argument("--only-mark", action="store_true", help="download: mark-price candles only")
        p.add_argument("--cell", default="", help="robust: fixed cell 'entry,exit,gaprule(0/1),wait_h' (default: chosen "
                                                  "on the first half; deepdive default 3,0,1,6)")
        p.add_argument("--lagger", default="htx", help="deepdive: the lagger venue to take apart")
        p.add_argument("--costs", default="3,9", help="deepdive: costs per side to report, bp (prime, standard)")
        p.add_argument("--raw-symbols", default="BTC,ETH,DOGE,XRP,ENA,TIA", help="htxraw: symbols to fetch raw")
    a = ap.parse_args()
    return {"download": cmd_download, "coverage": cmd_coverage, "backtest": cmd_backtest, "carry": cmd_carry,
            "selftest": cmd_selftest, "verify": cmd_verify, "robust": cmd_robust, "deepdive": cmd_deepdive,
            "htxraw": cmd_htxraw}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
