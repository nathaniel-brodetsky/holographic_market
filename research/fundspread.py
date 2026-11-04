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


def _ohlcv(e, sym: str, since: int, venue: str = "") -> pd.DataFrame:
    now = e.milliseconds()
    if venue == "gate":                                       # Gate serves only the last 10,000 candles per interval
        since = max(since, now - 9_900 * HOUR)
    if venue == "htx":                                        # HTX ignores from/to when a size is sent: walk windows
        rows, t = [], since
        while t < now:
            end = min(t + 1_999 * HOUR, now)
            rows += _retry(e.fetch_ohlcv, sym, "1h", t, None, {"until": end}) or []
            t = end + 1
    else:
        calls = int((now - since) / (HOUR * 100)) + 10
        rows = _retry(e.fetch_ohlcv, sym, "1h", since, None, {"paginate": True, "paginationCalls": calls})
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

            def spot():
                ssym, _ = _resolve(es, b, spot=True)
                if ssym:
                    sp = _ohlcv(es, ssym, since, venue)
                    sp.to_csv(d / f"{b}_spot1h.csv.gz", index=False)
                    msg.append(f"spot {len(sp):,} h")

            step("perp", perp)
            step("funding", funding)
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


def _pair_inputs(root: Path, base: str, vG: str, vL: str, kindL: str = "perp1h", fundL: bool = True):
    pG = _read(root / vG / f"{base}_perp1h.csv.gz", "close")
    pL = _read(root / vL / f"{base}_{kindL}.csv.gz", "close")
    if not len(pG) or not len(pL):
        return None
    lo = max(pG.index.min(), pL.index.min()).floor("h")
    hi = min(pG.index.max(), pL.index.max()).floor("h")
    if hi - lo < pd.Timedelta(days=30):
        return None
    grid = pd.date_range(lo, hi, freq="h")
    PG, okG = _price(root / vG / f"{base}_perp1h.csv.gz", grid)
    PL, okL = _price(root / vL / f"{base}_{kindL}.csv.gz", grid)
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
            "payG": payG, "cover": float(valid.mean())}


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


# ── selftest ───────────────────────────────────────────────────────────────────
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
    print()
    for name, ok in ok_all:
        print(f"   {'PASS' if ok else 'FAIL'}  {name}")
    good = all(ok for _, ok in ok_all)
    print(f"   VERDICT: {'ALL PASS' if good else 'SOMETHING FAILED'}")
    return 0 if good else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("download", "coverage", "backtest", "carry", "selftest"):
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
    a = ap.parse_args()
    return {"download": cmd_download, "coverage": cmd_coverage, "backtest": cmd_backtest, "carry": cmd_carry,
            "selftest": cmd_selftest}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
