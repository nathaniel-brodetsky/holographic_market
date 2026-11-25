#!/usr/bin/env python3
"""
stablelab.py -- James's stablecoin outrights (ABANX_ARB_Matrix 1.02, sheet Outrights) on Binance spot, with his
Auto-Ratchet sizing, from 1-minute klines.

The rule as written: measure each pair's mean (it sits a little off 1.0000); park limit orders above and below it;
ride a position from one extreme to the other, then exit and reverse; never exit at the mean; 5-10x on margin. Here:
  mean       the average close of the last --mean-days days (past only; no trading before it exists)
  ladder     sells at mean + e, e+1, ..., e+D-1 ticks; buys at mean - e, ... (e = --entry, D = --depth); a level once
             filled stays filled until the position is reversed
  reverse    a short is bought back in full at mean - e ticks (the first buy level) and the buy ladder starts filling;
             a long is sold in full at mean + e
  sizing     ratchet (James's recursion, skew 0.5 tick: 1, 1, 4, 12, 36 ... each level 3x the sum before it) or flat;
             the whole ladder on one side = the leverage x the capital
  sides      both (his rule) or only his initial direction (buy-only for LONG, sell-only for SHORT: a one-sided book
             that never ends up holding the riskier coin)
  fills      optimistic: a limit fills when the minute's high (low) touches it; pessimistic: only when the price trades
             one tick through it (the queue ahead of us is unknown: Binance publishes no spot order book history)
  costs      maker fee on every fill (--fees bp, default 0 and 1) and margin interest on what is borrowed
             (--rates %/yr, default 0, 5, 10): the whole short in the coin sold; a long's notional beyond the capital
  margin     a position is liquidated (closed at the minute's close with a 5 bp taker cost; the book stops) once
             equity falls below --maint x its notional (0.05: at 10x, a 5% move against a full ladder; roughly a
             margin level of 1.05 -- check the account's actual liquidation level)
  drawdowns  minute by minute: a depeg that comes back within the day still counts
Report: each pair's behaviour around its mean (spread of deviations, Ornstein-Uhlenbeck half-life, the worst
depeg), the books at 5x and 10x by year, cost sensitivity, the equal-weight portfolio of all pairs.

  python research/stablelab.py fetch            (Binance Vision, checksummed; again fetches nothing twice)
  python research/stablelab.py run
  python research/stablelab.py selftest
Nothing here sends orders.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import datetime as dt
import hashlib
import io
import itertools
import math
import sys
import time
import urllib.error
import urllib.request
import warnings
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

BASE = "https://data.binance.vision/data/spot"
# (symbol, base, quote, James's initial entry)
PAIRS = [("USDCUSDT", "USDC", "USDT", "LONG"), ("FDUSDUSDT", "FDUSD", "USDT", "LONG"),
         ("FDUSDUSDC", "FDUSD", "USDC", "SHORT"), ("RLUSDUSDT", "RLUSD", "USDT", "LONG"),
         ("USD1USDT", "USD1", "USDT", "SHORT"), ("USD1USDC", "USD1", "USDC", "SHORT"),
         ("UUSDT", "U", "USDT", "SHORT"), ("UUSDC", "U", "USDC", "SHORT"),
         ("USDEUSDT", "USDE", "USDT", "SHORT"), ("USDSUSDT", "USDS", "USDT", "EITHER"),
         ("BFUSDUSDT", "BFUSD", "USDT", "SHORT"),
         ("TUSDUSDT", "TUSD", "USDT", "reference (not on his list: its 2023-24 depeg)")]
MIN = 60_000
YEAR_MIN = 525_600


# ── data ────────────────────────────────────────────────────────────────────────────────────────────────────────
def _get(url: str, timeout: float, tries: int) -> bytes | None:
    for k in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            err = e
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            err = e
        time.sleep(min(30, 2 ** k))
    raise RuntimeError(f"{url}: {err}")


def fetch_one(sym: str, kind: str, stamp: str, root: Path, timeout: float, tries: int, base: str = BASE) -> str:
    name = f"{sym}-1m-{stamp}.zip"
    dest = root / sym / name
    if dest.exists() and (root / sym / (name + ".CHECKSUM")).exists():
        return "have"
    url = f"{base}/{kind}/klines/{sym}/1m/{name}"
    body = _get(url, timeout, tries)
    if body is None:
        return "missing"
    chk = _get(url + ".CHECKSUM", timeout, tries)
    if chk is not None:
        want = chk.decode().split()[0].strip().lower()
        if hashlib.sha256(body).hexdigest() != want:
            raise RuntimeError(f"{name}: checksum mismatch")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    tmp.write_bytes(body)
    tmp.replace(dest)
    (root / sym / (name + ".CHECKSUM")).write_bytes(chk or b"")
    return "ok"


def cmd_fetch(a) -> int:
    root = Path(a.root).expanduser() / "spot1m"
    first = dt.date.fromisoformat(a.since)
    last = dt.date.fromisoformat(a.to)
    months = []
    d = first.replace(day=1)
    while d <= last:
        months.append(f"{d:%Y-%m}")
        d = (d.replace(day=28) + dt.timedelta(days=4)).replace(day=1)
    syms = [p[0] for p in PAIRS] + [s.strip() for s in a.extra.split(",") if s.strip()]
    if a.only:
        syms = [s.strip() for s in a.only.split(",") if s.strip()]
    jobs = [(s, "monthly", m) for s in syms for m in months]
    print(f"FETCH  {len(syms)} pairs x {len(months)} months of Binance spot 1-minute klines -> {root}", flush=True)
    status, failed, have_any = {}, [], {s: 0 for s in syms}
    with cf.ThreadPoolExecutor(max_workers=a.jobs) as pool:
        fut = {pool.submit(fetch_one, s, k, m, root, a.timeout, a.tries, a.base_url): (s, m) for s, k, m in jobs}
        for n, f in enumerate(cf.as_completed(fut), 1):
            s, m = fut[f]
            try:
                st = f.result()
            except (RuntimeError, OSError) as e:
                st = "failed"
                failed.append(f"{s} {m}: {e}")
            status[st] = status.get(st, 0) + 1
            if st in ("ok", "have"):
                have_any[s] += 1
            if n % 100 == 0 or n == len(jobs):
                print(f"  {n}/{len(jobs)}: {dict(sorted(status.items()))}", flush=True)
    for s in syms:
        print(f"  {s:<10} {have_any[s]:>3} months" + ("   (not on Binance spot: ask what is meant)" if not have_any[s] else ""))
    if failed:
        print("FAILED: " + "; ".join(failed[:10]), file=sys.stderr)
    return 1 if failed else 0


def load_pair(root: Path, sym: str, cache: Path) -> pd.DataFrame | None:
    """1-minute open/high/low/close/quote volume, indexed by the minute's open time (UTC); cached."""
    files = sorted((root / sym).glob(f"{sym}-1m-*.zip"))
    if not files:
        return None
    cf_ = cache / f"{sym}_1m_{len(files)}.parquet.npz"
    if cf_.exists():
        z = np.load(cf_)
        return pd.DataFrame({k: z[k] for k in ("o", "h", "l", "c", "qv")},
                            index=pd.to_datetime(z["t"], unit="ms"))
    T, O, H, L, C, Q = [], [], [], [], [], []
    for f in files:
        try:
            with zipfile.ZipFile(f) as z:
                text = z.read(next(x for x in z.namelist() if x.endswith(".csv"))).decode()
        except (zipfile.BadZipFile, StopIteration, OSError):
            continue
        for r in csv.reader(io.StringIO(text)):
            if not r or not r[0].isdigit():
                continue
            t = int(r[0])
            T.append(t // 1000 if t > 10**14 else t)
            O.append(float(r[1]))
            H.append(float(r[2]))
            L.append(float(r[3]))
            C.append(float(r[4]))
            Q.append(float(r[7]))
    t = np.array(T, dtype=np.int64)
    o = np.argsort(t, kind="stable")
    keep = np.r_[True, np.diff(t[o]) > 0]
    o = o[keep]
    arr = {"t": t[o], "o": np.array(O)[o], "h": np.array(H)[o], "l": np.array(L)[o], "c": np.array(C)[o],
           "qv": np.array(Q)[o]}
    cache.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cf_, **arr)
    return pd.DataFrame({k: arr[k] for k in ("o", "h", "l", "c", "qv")}, index=pd.to_datetime(arr["t"], unit="ms"))


def tick_size(c: np.ndarray) -> float:
    u = np.unique(np.round(c[np.isfinite(c)], 8))
    d = np.diff(u)
    d = d[d > 1e-9]
    if not len(d):
        return 1e-4
    return float(10 ** round(math.log10(np.percentile(d, 5))))


def rolling_mean(c: pd.Series, days: float) -> np.ndarray:
    """The average close over the previous `days` (this minute excluded); NaN until a full window exists."""
    w = int(days * 1440)
    return c.rolling(w, min_periods=int(0.9 * w)).mean().shift(1).to_numpy()


# ── the book ────────────────────────────────────────────────────────────────────────────────────────────────────
def ladder_weights(depth: int, sizing: str, skew: float = 0.5) -> np.ndarray:
    """Each level's share of the whole ladder. ratchet = James's recursion in ticks from the first level:
    q_n = (cum_qty x (P_n + skew) - cum_cost) / -skew for buys at P_n = -n ticks (1, 1, 4, 12, 36 ... at skew 0.5)."""
    if sizing == "flat":
        w = np.ones(depth)
    else:
        q = [1.0]
        cum_q, cum_c = 1.0, 0.0
        for n in range(1, depth):
            P = -float(n)
            qn = max((cum_q * (P + skew) - cum_c) / -skew, 0.0)
            q.append(qn)
            cum_q += qn
            cum_c += qn * P
        w = np.array(q)
    return w / w.sum()


def simulate(o, h, l, c, mean, tick, entry: int, depth: int, w: np.ndarray, sides: str, pessimistic: bool) -> dict:
    """The book on a notional of 1 for a full ladder on one side (positions in units of the base coin, cash in the
    quote). Returns per-minute position q and cash, the cumulative notional filled, and the number of reversals."""
    n = len(c)
    with np.errstate(invalid="ignore"):
        up = np.floor((h - mean) / tick + 1e-6)
        dn = np.ceil((l - mean) / tick - 1e-6)
    if pessimistic:
        up, dn = up - 1, dn + 1
    act = np.flatnonzero(np.isfinite(mean) & ((up >= entry) | (dn <= -entry)))
    can_short = sides in ("both", "SHORT", "EITHER")
    can_long = sides in ("both", "LONG", "EITHER")
    q = cash = filled = 0.0
    ns = nl = 0
    rev = 0
    ev_i, ev_q, ev_cash, ev_f = [], [], [], []

    def px(i, k):
        return round((mean[i] + k * tick) / tick) * tick

    for i in act:
        order = ("dn", "up") if c[i] >= o[i] else ("up", "dn")
        changed = False
        for side in order:
            if side == "up" and up[i] >= entry:
                if q > 0:                                  # the other extreme: sell the long in full
                    p = px(i, entry)
                    cash += q * p
                    filled += q * p
                    q, nl, changed = 0.0, 0, True
                    rev += 1
                if can_short:
                    top = min(int(up[i]) - entry + 1, depth)
                    while ns < top:
                        p = px(i, entry + ns)
                        q -= w[ns] / p
                        cash += w[ns]
                        filled += w[ns]
                        ns += 1
                        changed = True
            elif side == "dn" and dn[i] <= -entry:
                if q < 0:                                  # the other extreme: buy the short back in full
                    p = px(i, -entry)
                    cash += q * p
                    filled += -q * p
                    q, ns, changed = 0.0, 0, True
                    rev += 1
                if can_long:
                    top = min(int(-dn[i]) - entry + 1, depth)
                    while nl < top:
                        p = px(i, -(entry + nl))
                        q += w[nl] / p
                        cash -= w[nl]
                        filled += w[nl]
                        nl += 1
                        changed = True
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
    return {"q": Q, "cash": CA, "filled": F, "reversals": rev}


def equity(sim: dict, c: np.ndarray, lev: float, fee_bp: float, rate: float, maint: float) -> tuple[np.ndarray, int]:
    """Capital 1, the ladder at lev x capital: equity each minute after fees and margin interest; liquidated (and
    stopped) at the first minute equity < maint x notional. Returns (equity, index of the liquidation or -1)."""
    q, cash = sim["q"], sim["cash"]
    expo = np.abs(q) * c
    pnl = cash + q * c
    borrowed = np.where(q < 0, expo * lev, np.maximum(expo * lev - 1.0, 0.0))
    interest = np.cumsum(borrowed * rate / 100 / YEAR_MIN)
    eq = 1.0 + lev * pnl - lev * sim["filled"] * fee_bp / 1e4 - interest
    bad = np.flatnonzero((expo > 0) & (eq < maint * lev * expo))
    if len(bad):
        k = bad[0]
        eq = eq.copy()
        eq[k:] = max(eq[k] - lev * expo[k] * 5 / 1e4, 0.0)   # closed with a 5 bp taker cost, then nothing
        return eq, int(k)
    return eq, -1


def daily(eq: np.ndarray, idx: pd.DatetimeIndex) -> pd.Series:
    s = pd.Series(eq, index=idx)
    return s.groupby(s.index.floor("D")).last()


def stats_eq(d: pd.Series) -> dict:
    d = d.dropna()
    if len(d) < 30 or d.iloc[0] <= 0:
        return {}
    r = d.pct_change().dropna()
    yrs = len(d) / 365
    out = {"%/yr": 100 * ((d.iloc[-1] / d.iloc[0]) ** (1 / yrs) - 1) if d.iloc[-1] > 0 else -100.0,
           "maxDD%": 100 * (d / d.cummax() - 1).min(), "worst day%": 100 * r.min() if len(r) else np.nan}
    out["sharpe"] = r.mean() / r.std() * np.sqrt(365) if r.std() > 0 else np.nan
    return out


def minute_dd(eq: np.ndarray) -> float:
    """The deepest fall of equity from its high, minute by minute (a depeg that comes back within the day still
    counts)."""
    return float(100 * (eq / np.maximum.accumulate(eq) - 1).min())


def ou_half_life_hours(dev: pd.Series) -> float:
    """Half-life of the hourly deviation from the mean as a discrete Ornstein-Uhlenbeck (AR(1)) process."""
    x = dev.groupby(dev.index.floor("h")).last().dropna()
    if len(x) < 100:
        return np.nan
    b = np.corrcoef(x.to_numpy()[:-1], x.to_numpy()[1:])[0, 1]
    return float(np.log(2) / -np.log(b)) if 0 < b < 1 else np.nan


# ── run ─────────────────────────────────────────────────────────────────────────────────────────────────────────
def cmd_run(a) -> int:
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    pd.set_option("display.float_format", lambda x: f"{x:,.2f}")
    t0 = time.time()
    root = Path(a.root).expanduser() / "spot1m"
    cache = Path(a.root).expanduser() / "cache"
    entries = [int(x) for x in a.entries.split(",")]
    depths = [int(x) for x in a.depths.split(",")]
    levs = [float(x) for x in a.levs.split(",")]
    fees = [float(x) for x in a.fees.split(",")]
    rates = [float(x) for x in a.rates.split(",")]
    print(f"STABLELAB  Binance spot stablecoin pairs, 1-minute klines, to {a.to}. Mean over the last {a.mean_days:g} "
          f"days; ladder from {a.entries} ticks out, {a.depths} levels; ratchet or flat; both sides or only James's "
          f"direction; fills optimistic (touch) or pessimistic (one tick through). Liquidation at equity < "
          f"{a.maint:g} x notional. ({time.strftime('%H:%M:%S')})", flush=True)
    base_rows, port, depeg_rows, by_year, cost_rows = [], {}, [], [], []
    only = {s.strip() for s in a.only.split(",") if s.strip()}
    for sym, b, qte, james in PAIRS:
        if only and sym not in only:
            continue
        df = load_pair(root, sym, cache)
        if df is None or len(df) < 30 * 1440:
            print(f"\n== {sym}: no data (not fetched, or not on Binance spot)")
            continue
        df = df[df.index <= pd.Timestamp(a.to) + pd.Timedelta(days=1)]
        idx = df.index
        o, h, l, c = (df[k].to_numpy() for k in ("o", "h", "l", "c"))
        tick = tick_size(c)
        mean = rolling_mean(df["c"], a.mean_days)
        dev_t = (c - mean) / tick
        devs = pd.Series(dev_t, index=idx).dropna()
        dev_bp = pd.Series((c / mean - 1) * 1e4, index=idx).dropna()
        hl = ou_half_life_hours(devs)
        lo_i, hi_i = dev_bp.idxmin(), dev_bp.idxmax()
        print(f"\n== {sym} ({b} against {qte}; James: {james}). {idx[0]:%Y-%m-%d} .. {idx[-1]:%Y-%m-%d}, "
              f"{len(df):,} minutes, tick {tick:g}, median price {np.median(c):.5f}, median daily quote volume "
              f"${df['qv'].groupby(idx.floor('D')).sum().median() / 1e6:,.0f}M")
        print(f"   deviation from the mean, ticks: median |dev| {devs.abs().median():.1f}, 95th {devs.abs().quantile(0.95):.1f}, "
              f"99th {devs.abs().quantile(0.99):.1f}; share of minutes beyond +-2 ticks {100 * (devs.abs() >= 2).mean():.1f}%, "
              f"+-4 {100 * (devs.abs() >= 4).mean():.1f}%, +-8 {100 * (devs.abs() >= 8).mean():.2f}%; Ornstein-Uhlenbeck "
              f"half-life {hl:.1f} h; worst below {dev_bp.min():,.0f} bp ({lo_i:%Y-%m-%d %H:%M}), above "
              f"{dev_bp.max():,.0f} bp ({hi_i:%Y-%m-%d %H:%M})")
        depeg_rows.append({"pair": sym, "worst below bp": dev_bp.min(), "when": f"{lo_i:%Y-%m-%d}",
                           "worst above bp": dev_bp.max(), "when ": f"{hi_i:%Y-%m-%d}"})
        sides_set = ["both"] + ([james] if james in ("LONG", "SHORT") else [])
        rows = []
        for e, D, sizing, sides, pess in itertools.product(entries, depths, ("ratchet", "flat"), sides_set,
                                                           (False, True)):
            w = ladder_weights(D, sizing)
            sim = simulate(o, h, l, c, mean, tick, e, D, w, sides, pess)
            yrs = (idx[-1] - idx[0]).days / 365
            row = {"entry": e, "depth": D, "sizing": sizing, "sides": sides, "fills": "pess" if pess else "opt",
                   "reversals/yr": sim["reversals"] / yrs, "max filled %": 100 * np.max(np.abs(sim["q"]) * c)}
            for L in levs:
                eq, liq = equity(sim, c, L, fees[0], rates[min(1, len(rates) - 1)], a.maint)
                st = stats_eq(daily(eq, idx))
                row[f"{L:g}x %/yr"] = st.get("%/yr", np.nan)
                row[f"{L:g}x maxDD%"] = minute_dd(eq)
                row[f"{L:g}x liquidated"] = f"{idx[liq]:%Y-%m-%d}" if liq >= 0 else ""
                key = (sym, e, D, sizing, sides, pess, L)
                if e == a.base_entry and D == a.base_depth and sizing == "ratchet" and sides == "both" and pess:
                    port[(sym, L)] = daily(eq, idx)
                    yr = daily(eq, idx)
                    g = yr.groupby(yr.index.year).agg(["first", "last"])
                    by_year.append({"pair": sym, "lev": f"{L:g}x", **{str(k): 100 * (v["last"] / v["first"] - 1)
                                                                      for k, v in g.iterrows()},
                                    "liquidated": row[f"{L:g}x liquidated"]})
                    for fee, rate in itertools.product(fees, rates):
                        eq2, liq2 = equity(sim, c, L, fee, rate, a.maint)
                        st2 = stats_eq(daily(eq2, idx))
                        cost_rows.append({"pair": sym, "lev": f"{L:g}x", "maker fee bp": fee, "interest %/yr": rate,
                                          "%/yr": st2.get("%/yr"), "maxDD%": minute_dd(eq2),
                                          "liquidated": f"{idx[liq2]:%Y-%m-%d}" if liq2 >= 0 else ""})
                del key
            rows.append(row)
        R = pd.DataFrame(rows)
        print(f"   books (maker fee {fees[0]:g} bp, interest {rates[min(1, len(rates) - 1)]:g}%/yr on what is borrowed):")
        print(R.to_string(index=False))
        base_rows.append({"pair": sym, **{k: v for k, v in R.iloc[0].items()}})
        print(f"   ({time.time() - t0:,.0f} s)", flush=True)

    print("\nDEPEGS  the worst minutes against each pair's own mean")
    print(pd.DataFrame(depeg_rows).to_string(index=False))
    print(f"\nBY YEAR  James's book as written: {a.base_entry} ticks out, {a.base_depth} levels, ratchet, both sides, "
          f"pessimistic fills, fee {fees[0]:g} bp, interest {rates[min(1, len(rates) - 1)]:g}%: return each calendar "
          f"year, % (a partial first or last year is not annualised)")
    if by_year:
        print(pd.DataFrame(by_year).to_string(index=False))
    print("\nCOSTS  the same book under each maker fee and interest rate")
    if cost_rows:
        print(pd.DataFrame(cost_rows).to_string(index=False))
    for L in levs:
        cols = {s: v.pct_change() for (s, LL), v in port.items() if LL == L}
        if not cols:
            continue
        Pf = pd.DataFrame(cols).sort_index()
        pr = Pf.mean(axis=1, skipna=True).fillna(0.0)
        eq = (1 + pr).cumprod()
        st = stats_eq(eq)
        print(f"\nPORTFOLIO {L:g}x  equal capital in every pair trading that day (James's book as written; drawdown "
              f"from daily closes, the pairs' own tables have it minute by minute): "
              f"{st.get('%/yr', np.nan):.1f}%/yr, max drawdown {st.get('maxDD%', np.nan):.1f}%, worst day "
              f"{st.get('worst day%', np.nan):.1f}%, Sharpe {st.get('sharpe', np.nan):.2f}; pairs over time: "
              f"{int(Pf.notna().sum(axis=1).median())} on a median day")
    print(f"\ndone in {time.time() - t0:,.0f} s")
    return 0


# ── selftest ────────────────────────────────────────────────────────────────────────────────────────────────────
def cmd_selftest(a) -> int:
    oks = []
    w = ladder_weights(10, "ratchet") * 13_122_000 / 1000
    q = w / w[0]
    oks.append((f"ratchet sizes match James's sheet (1, 1, 4, 12 ... 8748 thousand): {np.round(q[:5]).astype(int)} ... "
                f"{q[-1]:,.0f}", np.allclose(q[:4], [1, 1, 4, 12]) and abs(q[-1] - 8748) < 1e-6))
    # the sheet's average long price: 0.99875 for levels 0.9996 .. 0.9987
    wv = ladder_weights(10, "ratchet")
    prices = 0.9996 - 0.0001 * np.arange(10)
    avg = (wv * 13_122_000).sum() / ((wv * 13_122_000) / prices).sum()
    oks.append((f"... and the average long price is about 0.99875 ({avg:.5f})", abs(avg - 0.99875) < 2e-5))
    # one full cycle: up to +5 ticks then down to -5 ticks around 1.0000, flat ladder of 2 levels from 4 ticks
    n = 60
    base = np.full(n, 1.0)
    h, l = base.copy(), base.copy()
    h[10] = 1.0005
    l[30] = 0.9995
    o, c = base.copy(), base.copy()
    mean = np.full(n, 1.0)
    sim = simulate(o, h, l, c, mean, 1e-4, 4, 2, ladder_weights(2, "flat"), "both", False)
    pnl = sim["cash"][-1] + sim["q"][-1] * 1.0
    # sold 0.5 at 1.0004 and 0.5 at 1.0005, bought back at 0.9996, then bought 0.5 at 0.9996 and 0.5 at 0.9995
    exp_short = 0.5 / 1.0004 * (1.0004 - 0.9996) + 0.5 / 1.0005 * (1.0005 - 0.9996)
    exp_long = 0.5 / 0.9996 * (1.0 - 0.9996) + 0.5 / 0.9995 * (1.0 - 0.9995)
    oks.append((f"one cycle up then down: {sim['reversals']} reversal, P&L {1e4 * pnl:.2f} bp of the ladder "
                f"(expected {1e4 * (exp_short + exp_long):.2f})", sim["reversals"] == 1
                and abs(pnl - exp_short - exp_long) < 1e-9))
    sim_p = simulate(o, h, l, c, mean, 1e-4, 4, 2, ladder_weights(2, "flat"), "both", True)
    oks.append((f"pessimistic fills need one tick through: only the first level fills each way "
                f"({sim_p['reversals']} reversal, max short {-sim_p['q'].min():.3f})",
                sim_p["reversals"] == 1 and abs(-sim_p["q"].min() - 0.5 / 1.0004) < 1e-9))
    sim_l = simulate(o, h, l, c, mean, 1e-4, 4, 2, ladder_weights(2, "flat"), "LONG", False)
    oks.append((f"buy-only never shorts (lowest position {sim_l['q'].min():.3f})", sim_l["q"].min() >= 0))
    # liquidation: a long ladder filled, then the coin falls 20%: 10x is liquidated, 1x is not
    c2 = np.r_[np.full(10, 1.0), np.full(10, 0.80)]
    q2 = np.r_[np.zeros(3), np.full(17, 1.0)]
    simx = {"q": q2, "cash": -q2 * 1.0, "filled": q2.copy(), "reversals": 0}
    e10, k10 = equity(simx, c2, 10, 0, 0, 0.05)
    e1, k1 = equity(simx, c2, 1, 0, 0, 0.05)
    oks.append((f"a 20% fall with the ladder full: 10x liquidated at minute {k10}, 1x not ({k1}); 1x equity "
                f"{e1[-1]:.2f}", k10 == 10 and k1 == -1 and abs(e1[-1] - 0.8) < 1e-12))
    # interest: a short of notional 1 at 10%/yr for a year costs 0.1 at 1x
    n3 = YEAR_MIN
    sim3 = {"q": np.full(n3, -1.0), "cash": np.full(n3, 1.0), "filled": np.ones(n3), "reversals": 0}
    e3, _ = equity(sim3, np.ones(n3), 1, 0, 10, 0.0)
    oks.append((f"interest: a short of the full capital at 10%/yr costs {1 - e3[-1]:.4f} in a year",
                abs(1 - e3[-1] - 0.10) < 1e-6))
    for s_, ok in oks:
        print(f"  {'PASS' if ok else 'FAIL'}  {s_}")
    print("ALL PASS" if all(ok for _, ok in oks) else "SOME FAILED")
    return 0 if all(ok for _, ok in oks) else 1


def main() -> int:
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("fetch", "run", "selftest"):
        p = sub.add_parser(name)
        p.add_argument("--root", default="~/hma_data/stable")
        p.add_argument("--since", default="2021-01-01")
        p.add_argument("--to", default="2026-10-31")
        p.add_argument("--extra", default="", help="fetch: more spot symbols, comma separated")
        p.add_argument("--only", default="", help="fetch/run: just these symbols, comma separated")
        p.add_argument("--base-url", default=BASE, help=argparse.SUPPRESS)
        p.add_argument("--jobs", type=int, default=8)
        p.add_argument("--tries", type=int, default=5)
        p.add_argument("--timeout", type=float, default=60.0)
        p.add_argument("--mean-days", type=float, default=7.0)
        p.add_argument("--entries", default="2,4,6", help="ticks from the mean to the first level")
        p.add_argument("--depths", default="10,5")
        p.add_argument("--base-entry", type=int, default=4, help="James's sheet: 4 ticks")
        p.add_argument("--base-depth", type=int, default=10, help="James's sheet: 10 levels")
        p.add_argument("--levs", default="5,10")
        p.add_argument("--fees", default="0,1", help="maker fee, bp a fill (the first is the main tables')")
        p.add_argument("--rates", default="0,5,10", help="margin interest, %%/yr (the second is the main tables')")
        p.add_argument("--maint", type=float, default=0.05, help="liquidation once equity < this x notional")
    a = ap.parse_args()
    return {"fetch": cmd_fetch, "run": cmd_run, "selftest": cmd_selftest}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
