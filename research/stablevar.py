#!/usr/bin/env python3
"""
stablevar.py -- James's stablecoin book, other ways to run it (what else could be done with the same idea).

The base is stablelab's book exactly as James wrote it (ARB Matrix 1.02): from 2024-01-01, his initial direction per
pair, never reversed; a ladder 4 bp out from the pair's 7-day mean, 10 levels 1 bp apart, Auto-Ratchet sizes
(1, 1, 4, 12 ...); pessimistic fills (one tick through, one side a minute); maker fee 0; 5%/yr interest on what is
borrowed; liquidation at equity < 0.05 x notional. Every variant changes one thing:
  stops      a hard stop N bp past the mean: the whole position is closed (filled halfway between the stop and the
             minute's extreme, then --slip-bp taker cost) and the pair rests --cool-hours
  BTC pause  flat (at the minute's close, --slip-bp) and no new ladder for --btc-hours after BTC moved --btc-move % in
             an hour: depegs tend to come on crash days
  ladder     equal sizes instead of the ratchet; a wide ladder (10 equal levels spread 4..40 bp) with a stop; finer
             steps (0.5 bp from 2 bp) on pairs quoted in 0.00001
  anchor     the mean over 1 day or 30 days instead of 7; or the peg 1.0000 itself
  sides      both directions, reversing at the extremes (his original rule)
Then: the portfolio of his liquid pairs marked minute by minute (a depeg that comes back within the day counts);
the direction picked each month from the past 90 days instead of his matrix (is the matrix hindsight?); the borrow
rate at which each book stops paying; how big the fills are against the minute's volume; three-way gaps
(X/USDT / X/USDC against USDC/USDT); every other stablecoin pair Binance lists.

  python research/stablevar.py discover    (asks Binance Vision which stablecoin-stablecoin pairs exist; writes the
                                            new ones to ~/hma_data/stable/discovered.txt)
  python research/stablevar.py run
  python research/stablevar.py selftest
Nothing here sends orders.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import time
import urllib.error
import urllib.request
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import stablelab as sl

# James's liquid pairs (stablelab's thin check left these in at $1M x 5)
LIQ = ["USDCUSDT", "FDUSDUSDT", "FDUSDUSDC", "RLUSDUSDT", "USD1USDT", "USD1USDC"]
JAMES = {p[0]: p[3] for p in sl.PAIRS}
STABLES = ["USDT", "USDC", "FDUSD", "TUSD", "USDP", "DAI", "RLUSD", "USD1", "U", "USDE", "USDS", "BFUSD", "PYUSD",
           "XUSD", "BUSD", "USDD", "FRAX", "USD0", "GHO", "LUSD", "USDF", "USDG", "USDQ", "AUSD"]

# name, sides (james | flip | both | LONG | SHORT), ladder (james | flat | wide | fine), stop bp, stop on (close |
# print), BTC pause, anchor, in portfolio. Stops go on the minute's close: Binance's 1-minute highs and lows carry
# one-minute spikes (USDC/USDT 3 Jan 2024: -24% at the low, -47 bp at the worst close) that a stop on any print would
# sell into; "print" keeps one such book to show it
CONFIGS = [
    ("James",                  "james", "james", None, "close", False, "7d",  True),
    ("James stop 30",          "james", "james", 30,   "close", False, "7d",  False),
    ("James stop 50",          "james", "james", 50,   "close", False, "7d",  True),
    ("James stop 100",         "james", "james", 100,  "close", False, "7d",  True),
    ("James stop 50 any print", "james", "james", 50,  "print", False, "7d",  True),
    ("James BTC pause",        "james", "james", None, "close", True,  "7d",  True),
    ("James stop 50 + BTC",    "james", "james", 50,   "close", True,  "7d",  True),
    ("FDUSD/USDT short",       "flip",  "james", None, "close", False, "7d",  True),
    ("FDUSD/USDT short stop 50", "flip", "james", 50,  "close", False, "7d",  True),
    ("equal sizes",            "james", "flat",  None, "close", False, "7d",  True),
    ("wide 4-40 stop 60",      "james", "wide",  60,   "close", False, "7d",  True),
    ("fine 0.5 bp",            "james", "fine",  None, "close", False, "7d",  False),
    ("mean 1 day",             "james", "james", None, "close", False, "1d",  True),
    ("mean 30 days",           "james", "james", None, "close", False, "30d", False),
    ("peg 1.0000",             "james", "james", None, "close", False, "peg", False),
    ("both sides",             "both",  "james", None, "close", False, "7d",  True),
    ("both sides stop 50",     "both",  "james", 50,   "close", False, "7d",  True),
]
FLIP = {"FDUSDUSDT": "SHORT"}       # never long FDUSD: the coin that broke on 2 Apr 2025


# ── the book, with stops and pauses ─────────────────────────────────────────────────────────────────────────────
def ladder(kind: str, tick: float) -> tuple[np.ndarray, float, np.ndarray] | None:
    """(level offsets in units, the unit in price, weights). James: 4..13 steps of max(1 bp, tick), ratchet."""
    step = max(1e-4, tick)
    if kind in ("james", "flat"):
        return 4.0 + np.arange(10), step, sl.ladder_weights(10, "ratchet" if kind == "james" else "flat")
    if kind == "wide":
        return np.round(np.geomspace(4, 40, 10), 2), 1e-4, sl.ladder_weights(10, "flat")
    if kind == "fine":
        if tick > 0.5e-4 + 1e-12:
            return None
        return 4.0 + np.arange(10), 0.5e-4, sl.ladder_weights(10, "ratchet")
    raise ValueError(kind)


def sim2(o, h, l, c, mean, tick: float, offs_u: np.ndarray, unit: float, w: np.ndarray, sides: str, pess: bool = True,
         stop: float | None = None, cool: int = 0, pause: np.ndarray | None = None, slip_bp: float = 5.0,
         stop_on: str = "close") -> dict:
    """stablelab.simulate with any level spacing, a hard stop and an outside pause. Levels sit at mean +- offs_u x unit
    (rounded to the tick). With stop=None and pause=None it is stablelab.simulate (selftest). Stop, stop_on="close":
    once a minute closes mean +- stop or further against the position, it is closed at that close less slip_bp;
    stop_on="print": once the minute's high or low touches it, closed halfway between the stop and that extreme, less
    slip_bp. Then nothing trades for `cool` minutes. Pause: while pause[i], the position is closed at the minute's close
    (less slip_bp) and no ladder starts. Taker exits pay slip_bp in the cash, not the maker fee."""
    n = len(c)
    offs_u = np.asarray(offs_u, dtype=float)
    D = len(offs_u)
    thr = tick if pess else 0.0
    fin = np.isfinite(mean)
    with np.errstate(invalid="ignore"):
        du = np.where(fin, (h - thr - mean) / unit + 1e-6, -np.inf)
        dd = np.where(fin, (mean - (l + thr)) / unit + 1e-6, -np.inf)
        nu = np.searchsorted(offs_u, du, side="right")
        nd = np.searchsorted(offs_u, dd, side="right")
        if stop is not None:
            hi, lo = (c, c) if stop_on == "close" else (h, l)
            st_up = fin & (hi - mean >= stop - 1e-12)
            st_dn = fin & (mean - lo >= stop - 1e-12)
        else:
            st_up = st_dn = np.zeros(n, dtype=bool)
    pstart = np.zeros(n, dtype=bool) if pause is None else (pause & ~np.r_[False, pause[:-1]])
    act = np.flatnonzero((nu >= 1) | (nd >= 1) | st_up | st_dn | pstart)
    can_short = sides in ("both", "SHORT", "EITHER")
    can_long = sides in ("both", "LONG", "EITHER")
    sl_ = slip_bp / 1e4
    q = cash = filled = 0.0
    ns = nl = 0
    rev = stops = pauses = 0
    until = -1
    ev_i, ev_q, ev_cash, ev_f, bounds = [], [], [], [], []

    def px(i, k):
        return round((mean[i] + k * unit) / tick) * tick

    for i in act:
        changed = False
        if pause is not None and pause[i]:
            if q != 0.0:
                cash += q * c[i] * ((1 - sl_) if q > 0 else (1 + sl_))
                q, ns, nl = 0.0, 0, 0
                pauses += 1
                ev_i.append(i)
                ev_q.append(q)
                ev_cash.append(cash)
                ev_f.append(filled)
            continue
        if i < until:
            continue
        order = ("dn", "up") if c[i] >= o[i] else ("up", "dn")
        for side in order:
            if pess and changed:
                break
            if side == "up" and (nu[i] >= 1 or st_up[i]):
                if q > 0 and nu[i] >= 1:                    # the other extreme: sell the long in full
                    p = px(i, offs_u[0])
                    cash += q * p
                    filled += q * p
                    q, nl, changed = 0.0, 0, True
                    rev += 1
                if can_short and nu[i] >= 1 and q <= 0:
                    top = min(int(nu[i]), D)
                    if ns < top and q == 0.0:
                        bounds.append((i, cash, filled))
                    while ns < top:
                        p = px(i, offs_u[ns])
                        q -= w[ns] / p
                        cash += w[ns]
                        filled += w[ns]
                        ns += 1
                        changed = True
                if q < 0 and st_up[i]:                      # the stop: buy the short back
                    if stop_on == "close":
                        cash += q * c[i] * (1 + sl_)
                    else:
                        sp = round((mean[i] + stop) / tick) * tick
                        cash += q * (sp + 0.5 * max(h[i] - sp, 0.0)) * (1 + sl_)
                    q, ns, changed = 0.0, 0, True
                    stops += 1
                    until = i + cool
                    break
            elif side == "dn" and (nd[i] >= 1 or st_dn[i]):
                if q < 0 and nd[i] >= 1:                    # the other extreme: buy the short back in full
                    p = px(i, -offs_u[0])
                    cash += q * p
                    filled += -q * p
                    q, ns, changed = 0.0, 0, True
                    rev += 1
                if can_long and nd[i] >= 1 and q >= 0:
                    top = min(int(nd[i]), D)
                    if nl < top and q == 0.0:
                        bounds.append((i, cash, filled))
                    while nl < top:
                        p = px(i, -offs_u[nl])
                        q += w[nl] / p
                        cash -= w[nl]
                        filled += w[nl]
                        nl += 1
                        changed = True
                if q > 0 and st_dn[i]:                      # the stop: sell the long
                    if stop_on == "close":
                        cash += q * c[i] * (1 - sl_)
                    else:
                        sp = round((mean[i] - stop) / tick) * tick
                        cash += q * (sp - 0.5 * max(sp - l[i], 0.0)) * (1 - sl_)
                    q, nl, changed = 0.0, 0, True
                    stops += 1
                    until = i + cool
                    break
        if changed:
            ev_i.append(i)
            ev_q.append(q)
            ev_cash.append(cash)
            ev_f.append(filled)
    Q, CA, F = np.zeros(n), np.zeros(n), np.zeros(n)
    if ev_i:
        ix = np.searchsorted(np.array(ev_i), np.arange(n), side="right") - 1
        has = ix >= 0
        Q[has] = np.array(ev_q)[ix[has]]
        CA[has] = np.array(ev_cash)[ix[has]]
        F[has] = np.array(ev_f)[ix[has]]
    return {"q": Q, "cash": CA, "filled": F, "reversals": rev, "bounds": bounds, "stops": stops, "pauses": pauses}


def btc_pause(idx: pd.DatetimeIndex, btc: pd.Series | None, move_pct: float, hours: float) -> np.ndarray | None:
    """True for `hours` after BTC moved move_pct % or more (either way) over the previous 60 minutes."""
    if btc is None or btc.empty:
        return None
    b = btc[~btc.index.duplicated()].sort_index()
    cur = b.reindex(idx, method="ffill").to_numpy()
    prev = b.reindex(idx - pd.Timedelta(minutes=60), method="ffill").to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        trig = np.abs(cur / prev - 1) >= move_pct / 100
    t = idx.as_unit("ms").asi8
    tt = t[trig]
    if not len(tt):
        return np.zeros(len(idx), dtype=bool)
    k = np.searchsorted(tt, t, side="right") - 1
    last = np.where(k >= 0, tt[np.maximum(k, 0)], -10**18)
    return (k >= 0) & (t - last < hours * 3_600_000)


def walk_forward(dl: pd.Series, ds: pd.Series, look: int = 90) -> tuple[pd.Series, dict]:
    """Each calendar month, the one-sided book (LONG or SHORT) that earned more over the previous `look` days; flat if
    neither earned anything. dl, ds: daily equity of the two books. Returns the daily returns and the picks."""
    rl, rs = dl.pct_change().fillna(0.0), ds.pct_change().fillna(0.0)
    per = rl.index.to_period("M")
    out = pd.Series(0.0, index=rl.index)
    picks = {}
    for m in per.unique():
        msk = per == m
        t0 = rl.index[msk][0]
        past = (rl.index < t0) & (rl.index >= t0 - pd.Timedelta(days=look))
        if past.sum() < 0.8 * look:
            picks[str(m)] = "warm-up"
            continue
        gl, gs = (1 + rl[past]).prod() - 1, (1 + rs[past]).prod() - 1
        if max(gl, gs) <= 0:
            picks[str(m)] = "flat"
            continue
        picks[str(m)] = "LONG" if gl >= gs else "SHORT"
        out[msk] = (rl if picks[str(m)] == "LONG" else rs)[msk]
    return out, picks


def tri_gap(xt: pd.Series, xc: pd.Series, ct: pd.Series) -> pd.Series:
    """Three-way gap, bp: X/USDT against X/USDC x USDC/USDT, at the minutes all three printed."""
    j = pd.concat([xt, xc, ct], axis=1, join="inner").dropna()
    return ((j.iloc[:, 0] / (j.iloc[:, 1] * j.iloc[:, 2])) - 1) * 1e4


def runs_over(x: np.ndarray, thr: float) -> np.ndarray:
    """Lengths (in rows) of the runs where |x| > thr."""
    b = np.r_[False, np.abs(x) > thr, False].astype(np.int8)
    d = np.diff(b)
    return np.flatnonzero(d == -1) - np.flatnonzero(d == 1)


class Port:
    """Equal capital in each pair alive at the start of the UTC day, rebalanced once a day at 00:00; within the day
    each pair's capital moves with it, marked every minute (its last price carried over minutes without a trade). A
    liquidated pair keeps what is left that day and drops out from the next. t0 must be a midnight."""
    def __init__(self, t0: pd.Timestamp, t1: pd.Timestamp):
        self.t0 = t0
        self.n = int((t1 - t0) / pd.Timedelta(minutes=1))
        self.n -= self.n % 1440
        self.S, self.C = {}, {}

    def add(self, key, idx: pd.DatetimeIndex, e: np.ndarray, liq_t: pd.Timestamp | None = None):
        if key not in self.S:
            self.S[key] = np.zeros(self.n, dtype=np.float64)
            self.C[key] = np.zeros(self.n, dtype=np.int16)
        pos = (idx.as_unit("ms").asi8 - self.t0.value // 10**6) // 60_000
        m = (pos >= 0) & (pos < self.n)
        G = pd.Series(np.nan, index=np.arange(self.n))
        G.iloc[pos[m]] = e[m]
        G = G.ffill().to_numpy(copy=True)
        if liq_t is not None:                              # gone from the day after its liquidation
            d_cut = int((liq_t - self.t0) / pd.Timedelta(days=1))
            G[max(d_cut + 1, 0) * 1440:] = np.nan
        base = G[::1440]                                   # each day's opening value
        b = np.repeat(base, 1440)
        ok = np.isfinite(b) & (b > 0) & np.isfinite(G)
        v = np.where(ok, G / np.where(ok, b, 1.0), 0.0)
        self.S[key] += v
        self.C[key] += ok

    def report(self, key) -> dict:
        S, C = self.S[key], self.C[key]
        ratio = np.where(C > 0, S / np.maximum(C, 1), 1.0)          # the book against its value at 00:00
        close = ratio[1439::1440]
        prev_close = np.r_[1.0, np.cumprod(close)[:-1]]
        eq = np.repeat(prev_close, 1440) * ratio
        grid = pd.date_range(self.t0, periods=self.n, freq="min")
        days = grid[::1440]
        dlast = pd.Series(prev_close * close, index=days)
        intraday = pd.Series(ratio.reshape(-1, 1440).min(axis=1) - 1, index=days)
        st = sl.stats_eq(dlast)
        return {"%/yr": st.get("%/yr", np.nan), "maxDD% minute": sl.minute_dd(eq),
                "maxDD% daily close": st.get("maxDD%", np.nan), "worst day% intraday": 100 * intraday.min(),
                "when": f"{intraday.idxmin():%Y-%m-%d}", "sharpe (daily)": st.get("sharpe", np.nan),
                "pairs (median)": float(np.median(C[C > 0])) if (C > 0).any() else 0.0}


# ── discover ───────────────────────────────────────────────────────────────────────────────────────────────────
def _head(url: str, timeout: float, tries: int) -> bool | None:
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=timeout) as r:
                return r.status == 200
        except urllib.error.HTTPError as e:
            if e.code in (403, 404):
                return False
        except (urllib.error.URLError, TimeoutError, OSError):
            pass
        time.sleep(min(10, 2 ** k))
    return None


def cmd_discover(a) -> int:
    months = [m.strip() for m in a.check_months.split(",") if m.strip()]
    combos = [b + q for b in STABLES for q in STABLES if b != q]
    print(f"DISCOVER  {len(combos)} stablecoin-stablecoin symbols x months {', '.join(months)} on Binance Vision spot",
          flush=True)
    found, unknown = {}, []
    jobs = {}
    with cf.ThreadPoolExecutor(max_workers=a.jobs) as pool:
        for s in combos:
            for m in months:
                url = f"{a.base_url}/monthly/klines/{s}/1m/{s}-1m-{m}.zip"
                jobs[pool.submit(_head, url, a.timeout, a.tries)] = (s, m)
        for f in cf.as_completed(jobs):
            s, m = jobs[f]
            ok = f.result()
            if ok:
                found.setdefault(s, []).append(m)
            elif ok is None:
                unknown.append(f"{s} {m}")
    known = {p[0] for p in sl.PAIRS}
    new = sorted(s for s in found if s not in known)
    for s in sorted(found):
        print(f"  {s:<12} {'in the lab' if s in known else 'NEW':<10} months seen: {', '.join(sorted(found[s]))}")
    missing = sorted(known - set(found))
    if missing:
        print(f"  in the lab but not seen in those months: {', '.join(missing)}")
    if unknown:
        print(f"  no answer for {len(unknown)} checks (e.g. {', '.join(unknown[:5])})")
    out = Path(a.root).expanduser() / "discovered.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(",".join(new) + "\n")
    print(f"{len(new)} new pairs written to {out}: {', '.join(new) or '(none)'}")
    return 0


# ── run ────────────────────────────────────────────────────────────────────────────────────────────────────────
def load(a, sym: str, start: pd.Timestamp) -> pd.DataFrame | None:
    root = Path(a.root).expanduser()
    df = sl.load_pair(root / "spot1m", sym, root / "cache")
    if df is None:
        return None
    df = df[(df.index >= start - pd.Timedelta(days=35)) & (df.index <= pd.Timestamp(a.to) + pd.Timedelta(days=1))]
    return df if len(df) > 30 * 1440 else None


def anchors(c: pd.Series, live: np.ndarray) -> dict:
    out = {"7d": sl.rolling_mean(c, 7.0), "1d": sl.rolling_mean(c, 1.0), "30d": sl.rolling_mean(c, 30.0),
           "peg": np.ones(len(c))}
    return {k: np.where(live, v, np.nan) for k, v in out.items()}


def book_sides(cfg_sides: str, james: str, sym: str = "") -> str:
    if cfg_sides == "flip":
        return FLIP.get(sym, book_sides("james", james))
    if cfg_sides == "james":
        return james if james in ("LONG", "SHORT") else "both"
    return cfg_sides


def cmd_run(a) -> int:
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    pd.set_option("display.float_format", lambda x: f"{x:,.2f}")
    t_0 = time.time()
    start = pd.Timestamp(a.start)
    levs = [float(x) for x in a.levs.split(",")]
    cool = int(a.cool_hours * 60)
    print(f"STABLEVAR  James's stablecoin book and other ways to run it. Binance spot 1-minute data, trading "
          f"{a.start} .. {a.to}; pessimistic fills; maker fee {a.fee:g} bp; interest {a.rate:g}%/yr on what is "
          f"borrowed; liquidation at equity < {a.maint:g} x notional; stops and pauses pay {a.slip_bp:g} bp; a pair "
          f"rests {a.cool_hours:g} h after a stop; BTC pause: {a.btc_move:g}% in an hour -> {a.btc_hours:g} h flat. "
          f"({time.strftime('%H:%M:%S')})", flush=True)
    root = Path(a.root).expanduser()
    btc_df = sl.load_pair(root / "spot1m", "BTCUSDT", root / "cache")
    btc = None if btc_df is None else btc_df["c"]
    print(f"   BTC data: {'none (fetch BTCUSDT; the BTC-pause books are skipped)' if btc is None else f'{len(btc):,} minutes'}")
    port = Port(start, pd.Timestamp(a.to) + pd.Timedelta(days=1))
    summary, wf_rows, be_rows, cap_rows, closes, vols = [], [], [], [], {}, {}
    pairs = [s.strip() for s in a.pairs.split(",") if s.strip()]
    for sym in pairs:
        james = JAMES.get(sym, "?")
        df = load(a, sym, start)
        if df is None:
            print(f"\n== {sym}: no data")
            continue
        idx = df.index
        o, h, l, c = (df[k].to_numpy() for k in ("o", "h", "l", "c"))
        closes[sym] = df["c"][idx >= start]
        vols[sym] = df["qv"][idx >= start]
        tick = sl.tick_size(c)
        live = np.asarray(idx >= start)
        sel = live
        means = anchors(df["c"], live)
        pz = btc_pause(idx, btc, a.btc_move, a.btc_hours)
        npz = 0 if pz is None else int(np.sum(pz[sel] & ~np.r_[False, pz[sel][:-1]]))
        yrs = max((idx[-1] - idx[sel][0]).days / 365, 1e-9)
        dvol = df["qv"][sel].groupby(idx[sel].floor("D")).sum().median()
        print(f"\n== {sym} (James: {james}). trading {idx[sel][0]:%Y-%m-%d} .. {idx[-1]:%Y-%m-%d}; tick {tick:g}; median "
              f"daily volume ${dvol / 1e6:,.1f}M; BTC pauses {npz / yrs:.1f} a year", flush=True)
        rows, daily_by = [], {}
        for name, cs, lk, stop_bp, stop_on, use_btc, anc, in_port in CONFIGS:
            lad = ladder(lk, tick)
            if lad is None or (use_btc and pz is None):
                continue
            offs_u, unit, w = lad
            sides = book_sides(cs, james, sym)
            stop = None if stop_bp is None else stop_bp * 1e-4
            if stop is not None:
                keep = offs_u * unit < stop - 2 * tick
                offs_u, w = offs_u[keep], w[keep] / w[keep].sum()
            sim = sim2(o, h, l, c, means[anc], tick, offs_u, unit, w, sides, True, stop, cool,
                       pz if use_btc else None, a.slip_bp, stop_on)
            row = {"book": name, "sides": sides, "reversals/yr": sim["reversals"] / yrs, "stops/yr": sim["stops"] / yrs,
                   "pauses/yr": sim["pauses"] / yrs}
            for L in levs:
                eq, liq = sl.equity(sim, c, L, a.fee, a.rate, a.maint)
                d = sl.daily(eq[sel], idx[sel])
                st = sl.stats_eq(d)
                row[f"{L:g}x %/yr"] = st.get("%/yr", np.nan)
                row[f"{L:g}x DD%"] = sl.minute_dd(eq[sel])
                row[f"{L:g}x liq"] = f"{idx[liq]:%y-%m-%d}" if liq >= 0 else ""
                if in_port and sym in LIQ and L in (5.0, 10.0):
                    port.add((name, L), idx[sel], eq[sel], idx[liq] if liq >= 0 else None)
                if L == 5.0:
                    daily_by[name] = d
                    summary.append({"pair": sym, "book": name, "%/yr": st.get("%/yr", np.nan),
                                    "minute DD%": sl.minute_dd(eq[sel])})
                if name in ("James", "James stop 50") and L in (5.0, 10.0):
                    r0 = sl.stats_eq(sl.daily(sl.equity(sim, c, L, a.fee, 0.0, a.maint)[0][sel], idx[sel])).get("%/yr", np.nan)
                    r10 = sl.stats_eq(sl.daily(sl.equity(sim, c, L, a.fee, 10.0, a.maint)[0][sel], idx[sel])).get("%/yr", np.nan)
                    if not (np.isfinite(r0) and np.isfinite(r10)):
                        be = np.nan
                    elif r0 <= 0:
                        be = 0.0
                    else:                               # inf: interest hardly touches it (little is borrowed)
                        be = 10 * r0 / (r0 - r10) if r0 - r10 > 1e-6 else np.inf
                    be_rows.append({"pair": sym, "book": name, "lev": f"{L:g}x", "%/yr at 0% interest": r0,
                                    f"at {a.rate:g}%": st.get("%/yr", np.nan), "at 10%": r10,
                                    "pays nothing above, %/yr": be})
            if name == "James":
                dF = np.diff(sim["filled"], prepend=0.0)[sel]
                qv = df["qv"].to_numpy()[sel]
                m = dF > 0
                for K in (0.25e6, 1e6, 5e6):
                    ours = dF[m] * K * 5
                    ratio = ours / np.maximum(qv[m], 1.0)
                    cap_rows.append({"pair": sym, "capital $M at 5x": K / 1e6, "fill minutes/yr": m.sum() / yrs,
                                     "our fill / minute volume, median %": 100 * np.median(ratio) if m.any() else np.nan,
                                     "90th %": 100 * np.quantile(ratio, 0.9) if m.any() else np.nan,
                                     "minutes over 25%, share %": 100 * np.mean(ratio > 0.25) if m.any() else np.nan,
                                     "our volume / pair volume %": 100 * ours.sum() / max(qv.sum(), 1.0)})
            rows.append(row)
        print(pd.DataFrame(rows).to_string(index=False))
        if james in ("LONG", "SHORT"):
            offs_u, unit, w = ladder("james", tick)
            other = "SHORT" if james == "LONG" else "LONG"
            sim_o = sim2(o, h, l, c, means["7d"], tick, offs_u, unit, w, other, True)
            d_o = sl.daily(sl.equity(sim_o, c, 5.0, a.fee, a.rate, a.maint)[0][sel], idx[sel])
            d_j = daily_by["James"]
            dl, ds = (d_j, d_o) if james == "LONG" else (d_o, d_j)
            r_wf, picks = walk_forward(dl, ds, a.look)
            real = [v for v in picks.values() if v in ("LONG", "SHORT", "flat")]
            go = [pd.Period(k).start_time for k, v in picks.items() if v != "warm-up"]
            if go:                                      # all compared over the months the pick exists
                t1 = min(go)

                def cut(d):
                    return d[d.index >= t1 - pd.Timedelta(days=1)]
                st_wf = sl.stats_eq((1 + r_wf[r_wf.index >= t1]).cumprod())
                wf_rows.append({"pair": sym, "from": f"{t1:%Y-%m}", "James's side": james,
                                "his side %/yr": sl.stats_eq(cut(d_j)).get("%/yr"),
                                "his maxDD%": sl.stats_eq(cut(d_j)).get("maxDD%"),
                                "other side %/yr": sl.stats_eq(cut(d_o)).get("%/yr"),
                                "both sides %/yr": sl.stats_eq(cut(daily_by["both sides"])).get("%/yr")
                                if "both sides" in daily_by else np.nan,
                                "picked monthly %/yr": st_wf.get("%/yr"), "picked maxDD%": st_wf.get("maxDD%"),
                                "months his side / other / flat": f"{sum(v == james for v in real)} / "
                                                                  f"{sum(v == other for v in real)} / "
                                                                  f"{sum(v == 'flat' for v in real)}"})
        print(f"   ({time.time() - t_0:,.0f} s)", flush=True)

    print("\nSUMMARY at 5x: %/yr by pair (rows: books)")
    S = pd.DataFrame(summary)
    if not S.empty:
        order = [c_[0] for c_ in CONFIGS]
        P1 = S.pivot_table(index="book", columns="pair", values="%/yr", aggfunc="first").reindex(order).dropna(how="all")
        P2 = S.pivot_table(index="book", columns="pair", values="minute DD%", aggfunc="first").reindex(order).dropna(how="all")
        print(P1.to_string())
        print("\n... and the deepest minute-by-minute drawdown, %")
        print(P2.to_string())

    print(f"\nPORTFOLIO  equal capital in James's liquid pairs ({', '.join(LIQ)}), rebalanced at 00:00 UTC among the "
          f"pairs trading that day, marked minute by minute; drawdown by the minute and from daily closes, and the "
          f"worst fall within a day from the day's opening (a liquidated pair keeps what is left that day, then drops "
          f"out). Daily-close Sharpe")
    prow = []
    for name, *_rest in CONFIGS:
        for L in (5.0, 10.0):
            if (name, L) in port.S:
                prow.append({"book": name, "lev": f"{L:g}x", **port.report((name, L))})
    if prow:
        print(pd.DataFrame(prow).to_string(index=False))

    print(f"\nDIRECTION  James's matrix against a side picked each month from the past {a.look} days (the one-sided book "
          f"that earned more; flat if neither did), 5x, all over the months the pick exists (daily-close drawdowns; "
          f"the monthly splice ignores what is still open at a month's turn). If the pick does about as well as his "
          f"fixed side, the matrix needs no hindsight; if his side does much better, it may have been chosen looking "
          f"back")
    if wf_rows:
        print(pd.DataFrame(wf_rows).to_string(index=False))

    print("\nBORROW  what each book earns at 0%, the main rate and 10% interest, and the rate above which it pays nothing")
    if be_rows:
        print(pd.DataFrame(be_rows).to_string(index=False))

    print("\nCAPACITY  James's book: each minute it fills, our fill against all the volume that minute (the pessimistic "
          "fills already need a trade one tick through); at $0.25M / $1M / $5M of capital, 5x")
    if cap_rows:
        print(pd.DataFrame(cap_rows).to_string(index=False))

    print("\nTRIANGLES  X/USDT against X/USDC x USDC/USDT at the minutes all three closed: the gap in bp, how often and "
          "how long it is open, and whether it is still there a minute later (closes are not simultaneous: an upper "
          "bound on what three orders could catch)")
    tri = []
    for X in STABLES:
        if X in ("USDT", "USDC") or "USDCUSDT" not in closes:
            continue
        for s_ in (f"{X}USDT", f"{X}USDC"):
            if s_ not in closes and (root / "spot1m" / s_).exists():
                d_ = load(a, s_, start)
                if d_ is not None:
                    closes[s_], vols[s_] = d_["c"][d_.index >= start], d_["qv"][d_.index >= start]
        if f"{X}USDT" not in closes or f"{X}USDC" not in closes:
            continue
        g = tri_gap(closes[f"{X}USDT"], closes[f"{X}USDC"], closes["USDCUSDT"])
        if len(g) < 1440:
            continue
        x = g.to_numpy()
        days = len(g) / 1440
        big = np.abs(x) > 5
        nxt = np.r_[x[1:], np.nan]
        same = big[:-1] & (np.abs(nxt[:-1]) > 3) & (np.sign(nxt[:-1]) == np.sign(x[:-1]))
        r5 = runs_over(x, 5)
        vmin = pd.concat([vols[f"{X}USDT"], vols[f"{X}USDC"], vols["USDCUSDT"]], axis=1, join="inner").min(axis=1)
        vmin = vmin.reindex(g.index).to_numpy()
        tri.append({"X": X, "days": days, "median |gap| bp": np.median(np.abs(x)), "90th": np.quantile(np.abs(x), 0.9),
                    "99th": np.quantile(np.abs(x), 0.99), "minutes/day > 2 bp": np.sum(np.abs(x) > 2) / days,
                    "> 5 bp": big.sum() / days, "> 10 bp": np.sum(np.abs(x) > 10) / days,
                    "openings/day > 5 bp": len(r5) / days, "median length, min": np.median(r5) if len(r5) else np.nan,
                    "still > 3 bp a minute later %": 100 * same.sum() / max(big[:-1].sum(), 1),
                    "thinnest leg's volume then, median $k": np.nanmedian(vmin[big]) / 1e3 if big.any() else np.nan})
    if tri:
        print(pd.DataFrame(tri).to_string(index=False))
    else:
        print("   (no X with both X/USDT and X/USDC)")

    disc = root / "discovered.txt"
    extra = [s.strip() for s in disc.read_text().split(",") if s.strip()] if disc.exists() else []
    extra = [s for s in extra if s not in pairs and s != "BTCUSDT"]
    print(f"\nOTHER PAIRS  stablecoin pairs Binance lists that are not in James's matrix ({len(extra)} from discover), "
          f"his ladder, each side and both, with and without a 50 bp stop")
    xrows = []
    for sym in extra:
        df = load(a, sym, start)
        if df is None:
            xrows.append({"pair": sym, "note": "no data (fetch it), or under 30 days"})
            continue
        idx = df.index
        o, h, l, c = (df[k].to_numpy() for k in ("o", "h", "l", "c"))
        tick = sl.tick_size(c)
        live = np.asarray(idx >= start)
        mean = np.where(live, sl.rolling_mean(df["c"], 7.0), np.nan)
        dvol = df["qv"][live].groupby(idx[live].floor("D")).sum().median()
        offs_u, unit, w = ladder("james", tick)
        for sides, stop_bp in (("LONG", None), ("SHORT", None), ("both", None), ("both", 50)):
            oo, ww = offs_u, w
            if stop_bp:
                keep = offs_u * unit < stop_bp * 1e-4 - 2 * tick
                oo, ww = offs_u[keep], w[keep] / w[keep].sum()
            sim = sim2(o, h, l, c, mean, tick, oo, unit, ww, sides, True, None if stop_bp is None else stop_bp * 1e-4, cool)
            r = {"pair": sym, "from": f"{idx[live][0]:%Y-%m-%d}", "daily vol $M": dvol / 1e6,
                 "note": "THIN for $1M at 5x" if 5e6 > 0.2 * dvol else "", "sides": sides,
                 "stop": stop_bp or ""}
            for L in levs:
                eq, liq = sl.equity(sim, c, L, a.fee, a.rate, a.maint)
                r[f"{L:g}x %/yr"] = sl.stats_eq(sl.daily(eq[live], idx[live])).get("%/yr", np.nan)
                r[f"{L:g}x DD%"] = sl.minute_dd(eq[live])
                r[f"{L:g}x liq"] = f"{idx[liq]:%y-%m-%d}" if liq >= 0 else ""
            xrows.append(r)
    if xrows:
        print(pd.DataFrame(xrows).to_string(index=False))
    print(f"\ndone in {time.time() - t_0:,.0f} s")
    return 0


# ── selftest ───────────────────────────────────────────────────────────────────────────────────────────────────
def cmd_selftest(a) -> int:
    oks = []
    rng = np.random.default_rng(1)
    n = 20_000
    x = np.zeros(n)
    for i in range(1, n):
        x[i] = 0.97 * x[i - 1] + rng.normal(0, 1.2e-4)
    c = np.round((1 + x) / 1e-4) * 1e-4
    o = np.r_[c[0], c[:-1]]
    h = np.maximum(o, c) + np.round(np.abs(rng.normal(0, 1e-4, n)) / 1e-4) * 1e-4
    l = np.minimum(o, c) - np.round(np.abs(rng.normal(0, 1e-4, n)) / 1e-4) * 1e-4
    mean = np.r_[np.full(500, np.nan), np.full(n - 500, 1.0)]
    same = True
    for sides, pess in (("both", True), ("both", False), ("LONG", True), ("SHORT", True)):
        w = sl.ladder_weights(10, "ratchet")
        A = sl.simulate(o, h, l, c, mean, 1e-4, 4, 10, w, sides, pess, 1e-4)
        B = sim2(o, h, l, c, mean, 1e-4, 4.0 + np.arange(10), 1e-4, w, sides, pess)
        same &= (np.allclose(A["q"], B["q"], atol=1e-12) and np.allclose(A["cash"], B["cash"], atol=1e-12)
                 and A["reversals"] == B["reversals"] and len(A["bounds"]) == len(B["bounds"]))
    oks.append((f"with no stop and no pause it is stablelab's book exactly (4 cases, {A['reversals']} reversals in the "
                f"last)", same))
    # a stop: long ladder fills (2 levels), then the price falls 60 bp; stop at 50 bp
    m = 100
    cc = np.full(m, 1.0)
    hh, ll, oo = cc.copy(), cc.copy(), cc.copy()
    ll[10] = 0.9994                                    # fills the long ladder (4 and 5 bp)
    cc[20:40] = 0.9930
    oo[20:40] = 0.9930
    hh[20:40] = 0.9930
    ll[20] = 0.9940                                    # the stop minute: low -60 bp
    ll[21:40] = 0.9930
    ll[60] = 0.9994                                    # after the rest: fills again
    st = sim2(oo, hh, ll, cc, np.full(m, 1.0), 1e-4, np.array([4.0, 5.0]), 1e-4, np.array([0.5, 0.5]), "LONG", False,
              stop=0.0050, cool=30, slip_bp=5.0, stop_on="print")
    q0 = 0.5 / 0.9996 + 0.5 / 0.9995
    exp_cash = -1.0 + q0 * (0.9950 - 0.5 * 0.0010) * (1 - 5e-4)
    oks.append((f"a 50 bp stop on any print: long until minute 20 ({st['q'][15]:.3f}), flat after ({st['q'][25]:.3f}), sold halfway "
                f"between the stop and the low less 5 bp (cash {st['cash'][25]:.6f}, expected {exp_cash:.6f}); resting "
                f"30 minutes, then buying again ({st['q'][65]:.3f})",
                abs(st["q"][15] - q0) < 1e-12 and st["q"][25] == 0 and abs(st["cash"][25] - exp_cash) < 1e-12
                and st["q"][45] == 0 and st["q"][65] > 0 and st["stops"] == 1))
    # a stop on the close: a one-minute spike to -60 bp that closes at 1.0000 does nothing; a close at -70 bp sells there
    cw, hw, lw, ow = (np.full(m, 1.0) for _ in range(4))
    lw[10] = 0.9994
    lw[15] = 0.9940                                    # the spike: low -60 bp, close 1.0000
    cw[30:40], ow[30:40], hw[30:40], lw[30:40] = 0.9930, 0.9930, 0.9930, 0.9930
    sc = sim2(ow, hw, lw, cw, np.full(m, 1.0), 1e-4, np.array([4.0, 5.0]), 1e-4, np.array([0.5, 0.5]), "LONG", False,
              stop=0.0050, cool=30, slip_bp=5.0, stop_on="close")
    exp_c = -1.0 + q0 * 0.9930 * (1 - 5e-4)
    oks.append((f"a 50 bp stop on the close: the -60 bp spike that closes at 1.0000 leaves the long on ({sc['q'][20]:.3f}); "
                f"the close at -70 bp sells there less 5 bp (cash {sc['cash'][35]:.6f}, expected {exp_c:.6f})",
                abs(sc["q"][20] - q0) < 1e-12 and sc["q"][35] == 0 and abs(sc["cash"][35] - exp_c) < 1e-12
                and sc["stops"] == 1))
    # a pause: flat at the close less 5 bp; nothing while paused
    pz = np.zeros(m, dtype=bool)
    pz[15:50] = True
    pp = sim2(oo, hh, ll, cc, np.full(m, 1.0), 1e-4, np.array([4.0, 5.0]), 1e-4, np.array([0.5, 0.5]), "LONG", False,
              pause=pz, slip_bp=5.0)
    oks.append((f"a pause: flat at its first minute at the close less 5 bp (cash {pp['cash'][16]:.6f}, expected "
                f"{-1 + q0 * 1.0 * (1 - 5e-4):.6f}), no trades while it lasts, buying again after ({pp['q'][65]:.3f})",
                abs(pp["cash"][16] - (-1 + q0 * (1 - 5e-4))) < 1e-12 and pp["q"][30] == 0 and pp["q"][65] > 0
                and pp["pauses"] == 1))
    # BTC pause: a 4% drop in an hour pauses 6 hours
    idx = pd.date_range("2024-01-01", periods=2000, freq="min")
    b = pd.Series(100.0, index=idx)
    b.iloc[600:] = 96.0
    pm = btc_pause(idx, b, 3.0, 6.0)
    oks.append((f"BTC pause: a 4% fall at minute 600 pauses minutes {np.flatnonzero(pm)[0]} .. {np.flatnonzero(pm)[-1]} "
                f"(600 .. {600 + 59 + 359}: the last minute that still sees the move, plus 6 h)",
                np.flatnonzero(pm)[0] == 600 and np.flatnonzero(pm)[-1] == 600 + 59 + 359))
    # portfolio: two pairs, one falls 50% for an hour and comes back
    P = Port(pd.Timestamp("2024-01-01"), pd.Timestamp("2024-02-10"))
    i2 = pd.date_range("2024-01-01", periods=40 * 1440, freq="min")
    e1 = np.ones(len(i2))
    e1[2000:2060] = 0.5
    P.add("k", i2, e1)
    P.add("k", i2, np.ones(len(i2)))
    rp = P.report("k")
    oks.append((f"portfolio marked by the minute: a pair at -50% for an hour shows -25% (minute DD {rp['maxDD% minute']:.1f}%, "
                f"daily-close DD {rp['maxDD% daily close']:.1f}%)", abs(rp["maxDD% minute"] + 25) < 0.5
                and abs(rp["maxDD% daily close"]) < 1.0))
    # walk-forward: LONG earns for 4 months then SHORT does; the pick follows a month or two late
    di = pd.date_range("2024-01-01", "2024-12-31", freq="D")
    rl = pd.Series(np.where(di < pd.Timestamp("2024-05-01"), 0.001, -0.001), index=di)
    dl, ds = (1 + rl).cumprod(), (1 - rl).cumprod()
    _, pk = walk_forward(dl, ds, 90)
    oks.append((f"monthly pick from the past 90 days: Apr {pk['2024-04']}, Jun {pk['2024-06']}, Sep {pk['2024-09']}",
                pk["2024-04"] == "LONG" and pk["2024-09"] == "SHORT"))
    ti = pd.date_range("2024-01-01", periods=3, freq="min")
    g = tri_gap(pd.Series([1.0010] * 3, index=ti), pd.Series([1.0] * 3, index=ti), pd.Series([1.0] * 3, index=ti))
    oks.append((f"three-way gap: X/USDT 1.0010, X/USDC 1.0000, USDC/USDT 1.0000 -> {g.iloc[0]:.1f} bp",
                abs(g.iloc[0] - 10) < 1e-6))
    oks.append((f"runs over 5: {[int(v) for v in runs_over(np.array([0, 6, 7, 0, 9, 0, 0, 6]), 5)]} (2, 1, 1)",
                list(runs_over(np.array([0, 6, 7, 0, 9, 0, 0, 6]), 5)) == [2, 1, 1]))
    for s_, ok in oks:
        print(f"  {'PASS' if ok else 'FAIL'}  {s_}")
    print("ALL PASS" if all(ok for _, ok in oks) else "SOME FAILED")
    return 0 if all(ok for _, ok in oks) else 1


def main() -> int:
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    cmds = {"discover": cmd_discover, "run": cmd_run, "selftest": cmd_selftest}
    for name in cmds:
        p = sub.add_parser(name)
        p.add_argument("--root", default="~/hma_data/stable")
        p.add_argument("--start", default="2024-01-01")
        p.add_argument("--to", default="2026-10-31")
        p.add_argument("--pairs", default=",".join(LIQ), help="run: James's pairs to vary")
        p.add_argument("--levs", default="3,5,10")
        p.add_argument("--fee", type=float, default=0.0, help="maker fee, bp a fill")
        p.add_argument("--rate", type=float, default=5.0, help="margin interest, %%/yr")
        p.add_argument("--maint", type=float, default=0.05)
        p.add_argument("--slip-bp", type=float, default=5.0, help="taker fee and slippage on stops and pauses, bp")
        p.add_argument("--cool-hours", type=float, default=24.0, help="a pair rests this long after a stop")
        p.add_argument("--btc-move", type=float, default=3.0, help="BTC move in an hour that pauses, %%")
        p.add_argument("--btc-hours", type=float, default=6.0, help="how long the pause lasts")
        p.add_argument("--look", type=int, default=90, help="days behind the monthly pick of a side")
        p.add_argument("--check-months", default="2024-06,2025-06,2026-10", help="discover: months to look for")
        p.add_argument("--base-url", default=sl.BASE, help=argparse.SUPPRESS)
        p.add_argument("--jobs", type=int, default=16)
        p.add_argument("--tries", type=int, default=3)
        p.add_argument("--timeout", type=float, default=20.0)
    a = ap.parse_args()
    return cmds[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
