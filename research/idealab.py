#!/usr/bin/env python3
"""
idealab.py -- five ideas from physics and mathematics, each tested the same honest way: settings and direction fixed
on 2022-23 ("dev"), read on 2024-26 ("held out"); every variant tried is counted; the dev pick is set next to our
crowd and trend books.

  clock      funding settlement as a periodic force: the price in the hours before and after each funding print,
             by how much the print charges; a market-neutral book around the prints
  flush      liquidation cascades (self-exciting): days on which open interest in contracts collapses while the price
             moves hard -- fade it or follow it, held 1, 3 or 7 days
  diffusion  anomalous diffusion: is a coin's variance ratio (VR > 1 trending, VR < 1 mean-reverting) a lasting
             property of the coin, and does a trend signal earn more where VR > 1?
  rmt        random matrices: factors above the Marchenko-Pastur edge, residuals as Ornstein-Uhlenbeck processes,
             trading the s-score (Avellaneda and Lee 2010); and market coupling (largest eigenvalue / N) as a regime
             for the crowd book
  csd        critical slowing down: rising autocorrelation and variance of the long/short ratio, open interest or
             price before a squeeze; the crowd book with its warned shorts swapped for the next coin
  kelly      growth, Kelly fraction and the chance of losing a third or half of the capital: in theory, and by block
             bootstrap of our portfolio's own held-out days (portlab wide's wide_series.csv)

  python research/idealab.py all --data ~/projects/marketlab/binance-data --strategy research/crowd_strategy.py
  python research/idealab.py selftest

Daily books trade at 01:00 UTC on the day's signals (crowdlab's convention) and pay funding as settled; event books
keep fixed weights while held. Nothing here sends orders.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cfut
import csv
import hashlib
import io
import itertools
import math
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import warnings
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import crowdlab as cl  # noqa: E402
import nightlab as nl  # noqa: E402

HOUR, DAY = 3_600_000, 86_400_000


# ── shared ──────────────────────────────────────────────────────────────────────────────────────────────────────
def shift(a: np.ndarray, k: int) -> np.ndarray:
    if k <= 0:
        return a
    return np.vstack([np.full((k,) + a.shape[1:], np.nan), a[:-k]])


def ctx_panel(a) -> dict:
    cs = cl.load_strategy(a.strategy)
    root = Path(a.data).expanduser()
    P = cl.load_panel(cs, root, a.dev_from, a.to, 1, Path(a.cache).expanduser(), False)
    start = P.dates.index(a.dev_from)
    with np.errstate(all="ignore"):
        r = np.log(P.close / shift(P.close, 1))
    return {"P": P, "root": root, "start": start, "idx": pd.DatetimeIndex(P.dates), "r": r,
            "inu50": cl.universe(P.close, P.qvol, 50), "inu100": cl.universe(P.close, P.qvol, 100)}


def periods(a):
    d0 = pd.Timestamp(a.dev_from) + pd.Timedelta(days=a.warmup)
    return (d0, pd.Timestamp(a.dev_to)), (pd.Timestamp(a.hold_from), pd.Timestamp(a.to))


def spearman(x, y) -> float:
    """Rank correlation without scipy (pandas' method="spearman" needs it)."""
    return float(pd.Series(x).rank().corr(pd.Series(y).rank()))


def per(s: pd.Series, p) -> pd.Series:
    return s[(s.index >= p[0]) & (s.index <= p[1])]


def two(s: pd.Series, a) -> dict:
    dv, ho = periods(a)
    d, h = cl.stats(per(s, dv)), cl.stats(per(s, ho))
    return {"sharpe dev": d.get("sharpe", np.nan), "sharpe held out": h.get("sharpe", np.nan),
            "%/yr dev": d.get("%/yr", np.nan), "%/yr held out": h.get("%/yr", np.nan),
            "vol% held out": h.get("vol%/yr", np.nan), "maxDD% held out": h.get("maxDD%", np.nan)}


def run_weights(W: np.ndarray, P, start: int, cost_bp_side: float) -> pd.Series:
    """Fixed weights: W[i] is set on day i's signals, traded at 01:00 next day and held over pr[i+1] (crowdlab's
    convention), paying funding; each change of weight pays cost_bp_side."""
    ok = np.isfinite(P.pr)
    rr = np.where(ok, P.pr, 0.0) - np.where(ok, P.fund, 0.0)
    W = np.nan_to_num(W)
    held = shift(W, 1)
    held[0] = 0.0
    dW = np.abs(W - np.vstack([np.zeros((1, W.shape[1])), W[:-1]]))
    cost = shift(dW, 1)
    cost[0] = 0.0
    net = (held * rr).sum(axis=1) - cost.sum(axis=1) * cost_bp_side / 1e4
    return pd.Series(net[start:], index=pd.DatetimeIndex(P.dates[start:]))


def choose_and_read(rows: list[dict], series: dict, a, n_label: str) -> pd.DataFrame:
    """The variants' table sorted by dev Sharpe, the share positive held out, and the dev pick deflated by the
    number tried."""
    if not rows:
        print("   nothing to read (no events)")
        return pd.DataFrame()
    Z = pd.DataFrame(rows).sort_values("sharpe dev", ascending=False)
    dv, _ = periods(a)
    best = Z.iloc[0]
    sr_d = np.array([cl.stats(per(series[k], dv)).get("sharpe", np.nan) for k in Z["variant"]]) / np.sqrt(365)
    p, sr0 = cl.deflated_sharpe(per(series[best["variant"]], dv), len(Z), float(np.nanvar(sr_d)))
    print(Z.head(12).to_string(index=False))
    print(f"   {len(Z)} {n_label} tried; held out, {100 * (Z['sharpe held out'] > 0).mean():.0f}% of them are positive "
          f"(median Sharpe {Z['sharpe held out'].median():.2f}). The dev pick ({best['variant']}) held out: Sharpe "
          f"{best['sharpe held out']:.2f}, {best['%/yr held out']:.1f}%/yr. Counting the tries, a no-skill best would "
          f"show a dev Sharpe of {sr0:.2f}; the pick clears it with probability {100 * p:.0f}%.")
    return Z


def next_to_books(s: pd.Series, a, ctx: dict | None, label: str) -> None:
    """Held-out correlation with the crowd book (all-accounts ratio faded, 20% a side, 7 days, as traded) and the
    trend book (trendlab's saved returns)."""
    _, ho = periods(a)
    parts = {"this": s}
    if ctx is not None:
        P = ctx["P"]
        x = -nl._log(P.metrics["count_long_short_ratio"])
        parts["crowd"] = cl.book_bh(P, x, ctx["start"], ctx["inu50"], hold=7, q=0.2, cost_bp=9.0)["net"]
    tr, _ = cl.our_books(a)
    if tr is not None:
        tr = tr.copy()
        tr.index = pd.DatetimeIndex(tr.index).normalize()
        parts["trend"] = tr
    J = per(pd.concat(parts, axis=1, sort=True).dropna(), ho)
    if len(J) > 60 and J.shape[1] > 1:
        c = J.corr()["this"].drop("this")
        print(f"   {label} next to our books, held out: " + ", ".join(f"correlation with {k} {v:.2f}" for k, v in c.items()))


# ── 1. clock ────────────────────────────────────────────────────────────────────────────────────────────────────
def hourly_opens(root: Path, syms: list[str], h0: int, h1: int, cache: Path) -> tuple[np.ndarray, list[str]]:
    """Hourly opens (the price at each whole hour), hours h0..h1-1 x syms, from the 1h kline zips; cached."""
    cf = cache / f"ideas_hourly_{h0}_{h1}_{len(syms)}.npz"
    if cf.exists():
        z = np.load(cf, allow_pickle=False)
        if list(map(str, z["syms"])) == syms:
            return z["H"], syms
    H = np.full((h1 - h0, len(syms)), np.nan)
    for j, s in enumerate(syms):
        for zf in sorted((root / "um" / "klines" / s / "1h").glob(f"{s}-1h-*.zip")):
            try:
                with zipfile.ZipFile(zf) as f:
                    text = f.read(next(x for x in f.namelist() if x.endswith(".csv"))).decode()
            except (zipfile.BadZipFile, StopIteration, OSError):
                continue
            for r in csv.reader(io.StringIO(text)):
                if r and r[0].isdigit():
                    t = int(r[0])
                    t = t // 1000 if t > 10**14 else t
                    h = t // HOUR - h0
                    if 0 <= h < h1 - h0:
                        H[h, j] = float(r[1])
        if (j + 1) % 50 == 0:
            print(f"   read the hourly klines of {j + 1} of {len(syms)} coins", flush=True)
    cache.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cf, H=H, syms=np.array(syms))
    return H, syms


def funding_events(root: Path, syms: list[str], h0: int, h1: int) -> pd.DataFrame:
    """Every funding print: coin, the whole hour it settles at, the rate, and the rate scaled to an 8-hour print."""
    rows = []
    for j, s in enumerate(syms):
        fr = root / "um" / "fundingRate" / s / f"{s}-fundingRate.csv"
        if not fr.exists():
            continue
        with fr.open(newline="") as f:
            ts, rates = [], []
            for r in csv.DictReader(f):
                try:
                    ts.append(int(r["funding_time"]) // HOUR)
                    rates.append(float(r["funding_rate"]))
                except (KeyError, ValueError):
                    continue
        if len(ts) < 3:
            continue
        T = np.array(ts)
        R = np.array(rates)
        o = np.argsort(T)
        T, R = T[o], R[o]
        gap = np.diff(T, prepend=T[0] - 8)
        gap = pd.Series(np.where(gap > 0, gap, 8)).rolling(5, min_periods=1).median().to_numpy()
        keep = (T >= h0) & (T < h1)
        r8 = R * 8 / gap
        prev8 = np.r_[np.nan, r8[:-1]]
        rows.append(pd.DataFrame({"j": j, "T": T[keep], "rate": R[keep], "rate8": r8[keep], "prev8": prev8[keep]}))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["j", "T", "rate", "rate8", "prev8"])


CLOCK_WIN = (("before 4h", -4, 0), ("before 2h", -2, 0), ("before 1h", -1, 0),
             ("after 1h", 0, 1), ("after 2h", 0, 2), ("after 4h", 0, 4))
CLOCK_BUCKETS = (-np.inf, -5, 0, 1.0001, 3, 10, 30, np.inf)


def clock_frame(H: np.ndarray, E: pd.DataFrame, h0: int, inu: np.ndarray, day0: int) -> pd.DataFrame:
    """Each print with its window returns (log, raw and less the mean of the coins printing at the same hour)."""
    E = E.copy()
    d = (E["T"].to_numpy() // 24) - day0
    okd = (d >= 0) & (d < len(inu))
    E = E[okd].copy()
    d = d[okd]
    E = E[inu[d, E["j"].to_numpy()]].copy()
    hi = E["T"].to_numpy() - h0
    jj = E["j"].to_numpy()
    n = len(H)
    with np.errstate(all="ignore"):
        for name, a0, a1 in CLOCK_WIN:
            i0, i1 = hi + a0, hi + a1
            ok = (i0 >= 0) & (i1 < n)
            v = np.full(len(E), np.nan)
            v[ok] = np.log(H[i1[ok], jj[ok]] / H[i0[ok], jj[ok]])
            E[name] = v
    E = E.dropna(subset=[w[0] for w in CLOCK_WIN])
    cnt = E.groupby("T")["j"].transform("size")
    E = E[cnt >= 10].copy()
    for name, _, _ in CLOCK_WIN:
        E[name + " x"] = E[name] - E.groupby("T")[name].transform("mean")
    E["time"] = pd.to_datetime(E["T"] * HOUR, unit="ms")
    return E


def clock_book(E: pd.DataFrame, win: str, how: str, sign: float, cost_rt_bp: float) -> pd.Series:
    """Each settlement hour: long the coins with the lowest funding, short the highest (a fifth or a tenth of those
    printing, or every print beyond 10 bp an 8 hours), over the window; one round trip a print. Daily sums."""
    out = {}
    col = "prev8" if win.startswith("before") else "rate8"    # before the print only the last one is known for sure
    for T, g in E.dropna(subset=[col]).groupby("T"):
        if how == "beyond 10 bp":
            lo, hi = g[g[col] <= -0.001], g[g[col] >= 0.001]
        else:
            q = float(how)
            k = max(1, int(round(q * len(g))))
            o = g.sort_values(col)
            lo, hi = o.head(k), o.tail(k)
        if len(lo) == 0 and len(hi) == 0:
            continue
        legs = []
        if len(lo):
            legs.append(np.expm1(lo[win]).mean())
        if len(hi):
            legs.append(-np.expm1(hi[win]).mean())
        pnl = sign * float(np.mean(legs)) - cost_rt_bp / 1e4
        out[T] = pnl
    s = pd.Series(out)
    s.index = pd.to_datetime(s.index * HOUR, unit="ms")
    return s.groupby(s.index.floor("D")).sum()


def cmd_clock(a) -> int:
    cl._fmt()
    t0 = time.time()
    ctx = ctx_panel(a)
    P, root = ctx["P"], ctx["root"]
    day0 = (pd.Timestamp(P.dates[0]) - pd.Timestamp("1970-01-01")).days
    h0, h1 = day0 * 24, (day0 + len(P.dates) + 1) * 24
    inu = ctx["inu100"]
    use = [j for j in range(len(P.syms)) if inu[ctx["start"]:, j].any()]
    syms = [P.syms[j] for j in use]
    print(f"1. CLOCK  funding prints of the {len(syms)} coins that were ever among the 100 most traded, "
          f"{P.dates[ctx['start']]} .. {P.dates[-1]}; prices at whole hours (1h kline opens). Reading ...", flush=True)
    H, _ = hourly_opens(root, syms, h0, h1, Path(a.cache).expanduser())
    E = funding_events(root, syms, h0, h1)
    E = clock_frame(H, E, h0, inu[:, use], day0)
    dv, ho = periods(a)
    print(f"   {len(E):,} prints at {E['T'].nunique():,} settlement hours with 10 or more coins ({time.time() - t0:,.0f} s)")
    print("\n   a) the move against the other coins printing at the same hour, bp (t-statistic over settlement hours), by "
          "the print scaled to 8 hours, bp (the print itself: before it settles, traders see an estimate of it)")
    E["bucket"] = pd.cut(E.rate8 * 1e4, CLOCK_BUCKETS, labels=["<= -5", "-5..0", "0..1", "1..3", "3..10", "10..30", "> 30"])
    for pname, p in (("dev", dv), ("held out", ho)):
        G = E[(E.time >= p[0]) & (E.time <= p[1] + pd.Timedelta(days=1))]
        rows = []
        for b, g in G.groupby("bucket", observed=True):
            row = {"funding bp/8h": b, "prints": len(g)}
            for name, _, _ in CLOCK_WIN:
                m = g.groupby("T")[name + " x"].mean() * 1e4
                t = m.mean() / m.std() * np.sqrt(len(m)) if len(m) > 2 and m.std() > 0 else np.nan
                row[name] = f"{m.mean():+.1f} ({t:+.1f})"
            rows.append(row)
        print(f"\n   {pname}")
        print(pd.DataFrame(rows).to_string(index=False))

    print(f"\n   b) the book: at each settlement hour long the lowest-funding coins and short the highest (or the "
          f"opposite, fixed on dev), over the window, {a.clock_cost:g} bp a round trip; daily sums. Windows before the "
          f"print sort on the previous print (the one known for sure then), windows after on the print itself. "
          f"'gross bp' = the average before costs per print: the cost a maker would have to beat")
    rows, series = [], {}
    for (win, _, _), how in itertools.product(CLOCK_WIN, ("0.1", "0.2", "beyond 10 bp")):
        s0 = clock_book(E, win, how, 1.0, 0.0)
        sign = 1.0 if cl.stats(per(s0, dv)).get("sharpe", 0) >= 0 else -1.0
        s = clock_book(E, win, how, sign, a.clock_cost)
        k = f"{win}, {how}{'' if sign > 0 else ', turned round'}"
        series[k] = s
        gross = clock_book(E[(E.time >= ho[0])], win, how, sign, 0.0)
        per_print = gross.sum() / max(1, E[(E.time >= ho[0])]["T"].nunique())
        rows.append({"variant": k, **two(s, a), "gross bp a print held out": 1e4 * per_print})
    Z = choose_and_read(rows, series, a, "clock books")
    if len(Z):
        next_to_books(series[Z.iloc[0]["variant"]], a, ctx, "the dev pick")
    print(f"   ({time.time() - t0:,.0f} s)")
    return 0


# ── 2. flush ────────────────────────────────────────────────────────────────────────────────────────────────────
def flush_events(ctx: dict) -> tuple[np.ndarray, np.ndarray]:
    """Daily change of open interest in contracts (value / price) and the day's log return."""
    P = ctx["P"]
    with np.errstate(all="ignore"):
        oic = P.metrics["sum_open_interest_value"] / P.close
        doi = np.log(oic / shift(oic, 1))
    return doi, ctx["r"]


def event_weights(E: np.ndarray, H: int, kmin: int = 5) -> np.ndarray:
    """Signed events (days x coins, +1 long, -1 short, 0 none) held H days from the next trade: each active event
    gets 1 / max(active events, kmin) of the capital."""
    S = np.zeros_like(E, dtype=float)
    A = np.zeros_like(E, dtype=float)
    for k in range(H):
        S += shift(E, k) if k else E
        A += np.abs(shift(E, k) if k else E)
    S, A = np.nan_to_num(S), np.nan_to_num(A)
    n = A.sum(axis=1, keepdims=True)
    return S / np.maximum(n, kmin)


def cmd_flush(a) -> int:
    cl._fmt()
    t0 = time.time()
    ctx = ctx_panel(a)
    P, inu, start = ctx["P"], ctx["inu50"], ctx["start"]
    doi, r = flush_events(ctx)
    dv, ho = periods(a)
    idx = ctx["idx"]
    print(f"\n2. FLUSH  the 50 most traded perpetuals, daily: open interest in contracts (value / price, last reading of "
          f"the day) falling at least theta in a day while the price moves at least rho. 'down' = fell (longs "
          f"liquidated), 'up' = rose (shorts squeezed). Fade = trade against the day's move, follow = with it; held "
          f"H days from 01:00 the next day; each event 1 / max(active events, 5) of the capital; 4.5 bp a side.")
    ok = inu & np.isfinite(doi) & np.isfinite(r)
    # event study at theta = rho = 10%
    with np.errstate(all="ignore"):
        pr = np.where(np.isfinite(P.pr), P.pr - np.nan_to_num(P.fund), np.nan)
        xs = pr - np.nanmean(np.where(inu, pr, np.nan), axis=1, keepdims=True)
    rows = []
    for side, cond in (("down", r <= -0.10), ("up", r >= 0.10)):
        ev = ok & (doi <= -0.10) & cond
        for pname, p in (("dev", dv), ("held out", ho)):
            mask = ev & ((idx >= p[0]) & (idx <= p[1]))[:, None]
            row = {"events": side, "period": pname, "count": int(mask.sum())}
            for k in (1, 3, 7):
                f = sum(shift(xs, -j) if False else np.vstack([xs[j:], np.full((j, xs.shape[1]), np.nan)])
                        for j in range(1, k + 1))
                v = pd.DataFrame(np.where(mask, f, np.nan), index=idx).stack()
                m = v.groupby(level=0).mean()
                t = m.mean() / m.std() * np.sqrt(len(m)) if len(m) > 2 and m.std() > 0 else np.nan
                row[f"next {k}d vs others %"] = f"{100 * v.mean():+.2f} ({t:+.1f})" if len(v) else ""
            rows.append(row)
    print("\n   a) what came next, theta = rho = 10%: the coin's return less the other 49's, % (t-statistic over days)")
    print(pd.DataFrame(rows).to_string(index=False))

    rows, series = [], {}
    for th, rho, H, sides, mode in itertools.product((0.05, 0.10, 0.15), (0.05, 0.10, 0.15), (1, 3, 7),
                                                     ("down", "up", "both"), ("fade", "follow")):
        E = np.zeros_like(r)
        if sides in ("down", "both"):
            E += np.where(ok & (doi <= -th) & (r <= -rho), 1.0, 0.0)
        if sides in ("up", "both"):
            E += np.where(ok & (doi <= -th) & (r >= rho), -1.0, 0.0)
        if mode == "follow":
            E = -E
        k = f"oi -{th:.0%}, move {rho:.0%}, {sides}, {mode}, {H}d"
        s = run_weights(event_weights(E, H), P, start, 4.5)
        series[k] = s
        n_ev = int((E[start:] != 0).sum())
        rows.append({"variant": k, "events": n_ev, **two(s, a)})
    print("\n   b) every variant (3 theta x 3 rho x 3 holds x 3 sides x fade/follow), the best 12 by dev Sharpe:")
    Z = choose_and_read(rows, series, a, "flush books")
    if len(Z):
        next_to_books(series[Z.iloc[0]["variant"]], a, ctx, "the dev pick")
    print(f"   ({time.time() - t0:,.0f} s)")
    return 0


# ── 3. diffusion ────────────────────────────────────────────────────────────────────────────────────────────────
def variance_ratio(r: np.ndarray, L: int, q: int = 7) -> np.ndarray:
    """Lo-MacKinlay variance ratio over the last L days: variance of q-day sums / (q x variance of daily returns).
    1 = random walk; above 1 = trending (superdiffusive), below 1 = mean-reverting (subdiffusive)."""
    R = pd.DataFrame(r)
    v1 = R.rolling(L, min_periods=int(0.8 * L)).var()
    sq = R.rolling(q, min_periods=q).sum()
    vq = sq.rolling(L, min_periods=int(0.8 * L)).var()
    with np.errstate(all="ignore"):
        return (vq / (q * v1)).to_numpy()


def cmd_diffusion(a) -> int:
    cl._fmt()
    t0 = time.time()
    ctx = ctx_panel(a)
    P, inu, start, r, idx = ctx["P"], ctx["inu100"], ctx["start"], ctx["r"], ctx["idx"]
    dv, ho = periods(a)
    print(f"\n3. DIFFUSION  the 100 most traded perpetuals, daily. Variance ratio VR(7) over the last L days.")
    rows = []
    for L in (60, 120, 250):
        VR = variance_ratio(r, L)
        cs = []
        for t in range(start, len(idx) - L, 15):
            past, fut = VR[t], VR[t + L]
            m = inu[t] & np.isfinite(past) & np.isfinite(fut)
            if m.sum() >= 20:
                cs.append((idx[t], spearman(past[m], fut[m]),
                           np.nanmedian(past[m])))
        C = pd.DataFrame(cs, columns=["t", "rho", "med"]).set_index("t")
        for pname, p in (("dev", dv), ("held out", ho)):
            c = per(C["rho"], p)
            rows.append({"L days": L, "period": pname, "rank corr past VR -> next VR": c.mean(),
                         "share of dates > 0": (c > 0).mean(), "median VR": per(C["med"], p).mean(), "dates": len(c)})
    print("\n   a) the physics first: is VR a lasting property of a coin? Rank correlation, across coins, between VR over "
          "the last L days and VR over the next L days (every 15 days; 0 = no memory)")
    print(pd.DataFrame(rows).to_string(index=False))

    with np.errstate(all="ignore"):
        vol = pd.DataFrame(r).rolling(60, min_periods=40).std().to_numpy()
    mom = np.sign(pd.DataFrame(r).rolling(30, min_periods=25).sum().to_numpy())
    raw = np.where(inu & np.isfinite(vol) & (vol > 0), mom / np.where(vol > 0, vol, 1.0), np.nan)
    rows, series = [], {}

    def norm(w):
        w = np.nan_to_num(w)
        g = np.abs(w).sum(axis=1, keepdims=True)
        return np.divide(w, g, out=np.zeros_like(w), where=g > 0)

    s = run_weights(norm(raw), P, start, 5.0)
    series["plain trend (sign of 30 days, equal risk)"] = s
    rows.append({"variant": "plain trend (sign of 30 days, equal risk)", **two(s, a)})
    for L, d, how in itertools.product((60, 120, 250), (0.0, 0.1, 0.2), ("trend where VR > 1+d", "fade where VR < 1-d",
                                                                          "both")):
        VR = variance_ratio(r, L)
        up, dn = VR > 1 + d, VR < 1 - d
        if how.startswith("trend"):
            w = np.where(up, raw, 0.0)
        elif how.startswith("fade"):
            w = np.where(dn, -raw, 0.0)
        else:
            w = np.where(up, raw, np.where(dn, -raw, 0.0))
        k = f"L {L}, d {d:g}, {how}"
        s = run_weights(norm(w), P, start, 5.0)
        series[k] = s
        rows.append({"variant": k, **two(s, a)})
    print("\n   b) books, 1x gross, daily, 5 bp a side: plain trend vs trend only where superdiffusive, fading only where "
          "subdiffusive, or both")
    Z = choose_and_read(rows, series, a, "diffusion books")
    if len(Z):
        next_to_books(series[Z.iloc[0]["variant"]], a, ctx, "the dev pick")
    print(f"   ({time.time() - t0:,.0f} s)")
    return 0


# ── 4. rmt ──────────────────────────────────────────────────────────────────────────────────────────────────────
def rmt_day(R: np.ndarray, ou_days: int = 60) -> tuple[np.ndarray, int, float]:
    """One day: R = T x N daily log returns (complete). Factors = eigenvectors of the correlation matrix above the
    Marchenko-Pastur edge (1 + sqrt(N/T))^2, at least one; eigenportfolio returns; each coin's residual over the last
    ou_days cumulated and fitted as AR(1) (discrete Ornstein-Uhlenbeck); s = (X - m) / sigma_eq where it mean-reverts
    with a half-life under 30 days, else NaN. Returns (s, number of factors, largest eigenvalue / N)."""
    T, N = R.shape
    mu, sd = R.mean(axis=0), R.std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    Zs = (R - mu) / sd
    C = Zs.T @ Zs / T
    lam, V = np.linalg.eigh(C)
    lam, V = lam[::-1], V[:, ::-1]
    edge = (1 + np.sqrt(N / T)) ** 2
    K = max(1, int((lam > edge).sum()))
    Q = V[:, :K] / sd[:, None]                         # eigenportfolio weights on raw returns
    F = R @ Q
    Fc = np.column_stack([np.ones(T), F])
    beta, *_ = np.linalg.lstsq(Fc, R, rcond=None)
    e = R - Fc @ beta
    X = np.cumsum(e[-ou_days:], axis=0)
    x0, x1 = X[:-1], X[1:]
    mx0, mx1 = x0.mean(axis=0), x1.mean(axis=0)
    cov = ((x0 - mx0) * (x1 - mx1)).mean(axis=0)
    var0 = ((x0 - mx0) ** 2).mean(axis=0)
    b = np.where(var0 > 0, cov / np.where(var0 > 0, var0, 1.0), np.nan)
    a0 = mx1 - b * mx0
    z = x1 - (a0 + b * x0)
    with np.errstate(all="ignore"):
        hl = np.log(2) / -np.log(b)
        m = a0 / (1 - b)
        seq = np.sqrt(z.var(axis=0) / (1 - b ** 2))
        s = (X[-1] - m) / seq
    s = np.where((b > 0) & (b < 1) & (hl < 30) & np.isfinite(s), s, np.nan)
    return s, K, float(lam[0] / N)


def rmt_signal(ctx: dict, T: int = 120) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    inu, r = ctx["inu50"], ctx["r"]
    n, m = r.shape
    S = np.full((n, m), np.nan)
    K = np.full(n, np.nan)
    coup = np.full(n, np.nan)
    for i in range(max(T, ctx["start"] - 5), n):
        cols = np.flatnonzero(inu[i] & np.isfinite(r[i - T + 1:i + 1]).all(axis=0))
        if len(cols) < 15:
            continue
        s, k, c = rmt_day(r[i - T + 1:i + 1][:, cols])
        S[i, cols] = s
        K[i], coup[i] = k, c
    return S, K, coup


def cmd_rmt(a) -> int:
    cl._fmt()
    t0 = time.time()
    ctx = ctx_panel(a)
    P, inu, start, idx, r = ctx["P"], ctx["inu50"], ctx["start"], ctx["idx"], ctx["r"]
    S, K, coup = rmt_signal(ctx)
    dv, ho = periods(a)
    Ks = pd.Series(K, index=idx)
    Cs = pd.Series(coup, index=idx)
    print(f"\n4. RMT  the 50 most traded perpetuals with 120 complete days, daily: factors above the Marchenko-Pastur "
          f"edge, residuals as Ornstein-Uhlenbeck over 60 days, s-score where the half-life is under 30 days "
          f"({time.time() - t0:,.0f} s). Factors found: dev median {per(Ks, dv).median():.0f}, held out "
          f"{per(Ks, ho).median():.0f}; market coupling (largest eigenvalue / N): dev {per(Cs, dv).mean():.2f}, held "
          f"out {per(Cs, ho).mean():.2f}")
    rows, series = [], {}
    cands = {"s-score (fade the residual)": -S, "1-day reversal (baseline)": -r,
             "5-day reversal (baseline)": -pd.DataFrame(r).rolling(5, min_periods=5).sum().to_numpy()}
    for (name, x), q, h in itertools.product(cands.items(), (0.1, 0.2), (1, 3, 7)):
        k = f"{name}, {q:.0%} a side, {h}d"
        s = cl.book_bh(P, x, start, inu, hold=h, q=q, cost_bp=9.0)["net"]
        series[k] = s
        rows.append({"variant": k, **two(s, a)})
    print("\n   a) books on the s-score next to plain reversal (the s-score must beat these to be worth its maths), as "
          "traded, 9 bp a round trip")
    Z = choose_and_read(rows, series, a, "rmt books")
    if len(Z):
        next_to_books(series[Z.iloc[0]["variant"]], a, ctx, "the dev pick")
    x = -nl._log(P.metrics["count_long_short_ratio"])
    crowd = cl.book_bh(P, x, start, inu, hold=7, q=0.2, cost_bp=9.0)["net"]
    cp = Cs.shift(1).reindex(crowd.index)
    rows = []
    for pname, p in (("dev", dv), ("held out", ho)):
        c, k = per(crowd, p), per(cp, p)
        qs = k.quantile([1 / 3, 2 / 3]).to_numpy()
        for lab, m in (("low coupling", k <= qs[0]), ("middle", (k > qs[0]) & (k <= qs[1])), ("high coupling", k > qs[1])):
            st = cl.stats(c[m.to_numpy()]) if m.sum() > 30 else {}
            rows.append({"period": pname, "coupling (yesterday's)": lab, "crowd %/yr arith": st.get("%/yr arith"),
                         "crowd sharpe": st.get("sharpe"), "days": int(m.sum())})
    print("\n   b) the crowd book by market coupling (thirds within each period): does a cross-sectional book suffer when "
          "everything moves together?")
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"   ({time.time() - t0:,.0f} s)")
    return 0


# ── 5. csd ──────────────────────────────────────────────────────────────────────────────────────────────────────
def rolling_ar1(x: np.ndarray, W: int) -> np.ndarray:
    X = pd.DataFrame(x)
    return X.rolling(W, min_periods=int(0.8 * W)).corr(X.shift(1)).to_numpy()


def xs_rank(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    A = pd.DataFrame(np.where(mask & np.isfinite(x), x, np.nan))
    return A.rank(axis=1, pct=True).to_numpy()


def csd_scores(ctx: dict, W: int) -> dict[str, np.ndarray]:
    P, inu, r = ctx["P"], ctx["inu50"], ctx["r"]
    with np.errstate(all="ignore"):
        lr = nl._log(P.metrics["count_long_short_ratio"])
        oic = np.log(P.metrics["sum_open_interest_value"] / P.close)
    parts = {"ratio": np.vstack([np.full((1, r.shape[1]), np.nan), np.diff(lr, axis=0)]),
             "open interest": np.vstack([np.full((1, r.shape[1]), np.nan), np.diff(oic, axis=0)]), "price": r}
    out = {}
    for k, d in parts.items():
        ar = rolling_ar1(d, W)
        var = pd.DataFrame(d).rolling(W, min_periods=int(0.8 * W)).var().to_numpy()
        out[k] = xs_rank(ar, inu) + xs_rank(var, inu)
    out["ratio + open interest"] = out["ratio"] + out["open interest"]
    return out


def swap_shorts(x: np.ndarray, warn: np.ndarray, inu: np.ndarray, q: float) -> np.ndarray:
    """The crowd signal with the warned coins of its would-be short leg set to the day's median: the next coins take
    their place."""
    x2 = x.copy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        xm = np.where(inu & np.isfinite(x), x, np.nan)
        lo = np.nanquantile(xm, q, axis=1)
        med = np.nanmedian(xm, axis=1)
    hit = inu & np.isfinite(x) & (x < lo[:, None]) & warn
    x2[hit] = np.broadcast_to(med[:, None], x.shape)[hit]
    return x2


def cmd_csd(a) -> int:
    cl._fmt()
    t0 = time.time()
    ctx = ctx_panel(a)
    P, inu, start, idx = ctx["P"], ctx["inu50"], ctx["start"], ctx["idx"]
    dv, ho = periods(a)
    x = -nl._log(P.metrics["count_long_short_ratio"])
    with np.errstate(all="ignore"):
        xm = np.where(inu & np.isfinite(x), x, np.nan)
        short_leg = inu & np.isfinite(x) & (x < np.nanquantile(xm, 0.2, axis=1)[:, None])
        fr7 = np.vstack([P.close[7:] / P.close[:-7] - 1, np.full((7, P.close.shape[1]), np.nan)])
        hi7 = pd.DataFrame(P.close[::-1]).rolling(7, min_periods=1).max().to_numpy()[::-1]
        up7 = np.vstack([hi7[1:], np.full((1, P.close.shape[1]), np.nan)]) / P.close - 1
    print(f"\n5. CSD  critical slowing down, the 50 most traded perpetuals, daily. Score = cross-sectional rank of the "
          f"lag-1 autocorrelation plus the rank of the variance of the day-to-day change, over the last W days, of the "
          f"long/short ratio, open interest (contracts) or price. A squeeze = the coin's highest close of the next 7 "
          f"days at least 25% above today's.")
    rows = []
    for W in (20, 40):
        for name, sc in csd_scores(ctx, W).items():
            for pname, p in (("dev", dv), ("held out", ho)):
                pm = ((idx >= p[0]) & (idx <= p[1]))[:, None]
                m = short_leg & pm & np.isfinite(sc) & np.isfinite(up7)
                v, s = sc[m], up7[m] >= 0.25
                if len(v) < 200:
                    continue
                qn = pd.qcut(pd.Series(v), 5, labels=False, duplicates="drop")
                pq = pd.Series(s).groupby(qn).mean()
                mall = inu & pm & np.isfinite(sc) & np.isfinite(fr7)
                rc = spearman(sc[mall], np.abs(fr7[mall]))
                rows.append({"W": W, "score": name, "period": pname,
                             "squeeze odds, calmest fifth %": 100 * pq.iloc[0], "hottest fifth %": 100 * pq.iloc[-1],
                             "all %": 100 * s.mean(), "rank corr with next |7d move|": rc})
    print("\n   a) the coins in the crowd book's short leg: how often a squeeze followed, by the score's fifth")
    print(pd.DataFrame(rows).to_string(index=False))

    rows, series = [], {}
    base = cl.book_bh(P, x, start, inu, hold=7, q=0.2, cost_bp=9.0)
    series["crowd book as it is"] = base["net"]
    wk = cl.worst_coin_weeks(base["pc"] + base["fc"], base["expo"] < 0, P, start, k=1)
    rows.append({"variant": "crowd book as it is", **two(base["net"], a),
                 "worst short coin-week %": wk["% of capital"].iloc[0] if len(wk) else np.nan})
    for W in (20, 40):
        scores = csd_scores(ctx, W)
        for (name, sc), phi in itertools.product(scores.items(), (0.1, 0.2, 0.3)):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                thr = np.nanquantile(np.where(inu & np.isfinite(sc), sc, np.nan), 1 - phi, axis=1)
            warn = np.isfinite(sc) & (sc >= thr[:, None])
            R = cl.book_bh(P, swap_shorts(x, warn, inu, 0.2), start, inu, hold=7, q=0.2, cost_bp=9.0)
            k = f"W {W}, {name}, swap the hottest {phi:.0%}"
            series[k] = R["net"]
            wk = cl.worst_coin_weeks(R["pc"] + R["fc"], R["expo"] < 0, P, start, k=1)
            rows.append({"variant": k, **two(R["net"], a),
                         "worst short coin-week %": wk["% of capital"].iloc[0] if len(wk) else np.nan})
    print("\n   b) the crowd book (20% a side, 7 days, as traded) with its warned shorts swapped for the next coin")
    choose_and_read(rows, series, a, "filters")
    print(f"   ({time.time() - t0:,.0f} s)")
    return 0


# ── 6. kelly ────────────────────────────────────────────────────────────────────────────────────────────────────
def kelly_fraction(sr: float, growth: float) -> float:
    """The fraction f of full Kelly whose long-run growth exp(SR^2 (f - f^2/2)) - 1 equals `growth` (NaN if out of
    reach: the most it can give is exp(SR^2 / 2) - 1, at f = 1)."""
    g = math.log1p(growth)
    d = 1 - 2 * g / sr ** 2
    return 1 - math.sqrt(d) if d >= 0 else float("nan")


def p_ever_below(f: float, x: float) -> float:
    """Geometric Brownian motion at f x Kelly: the chance the capital ever falls to x of where it started =
    x^(2/f - 1)."""
    return x ** (2 / f - 1) if f > 0 else 0.0


def cmd_kelly(a) -> int:
    cl._fmt()  # noqa
    print("\n6. KELLY  in theory (geometric Brownian motion, the Sharpe known exactly): growth = exp(SR^2 (f - f^2/2)) - 1 "
          "at f x the Kelly leverage, volatility = f x SR, chance of ever falling to x of the start = x^(2/f - 1). "
          "The last columns: the same leverage when the true Sharpe is half the one assumed.")
    rows = []
    for sr, tgt in itertools.product((1.0, 1.5, 1.8, 2.2), (0.4, 0.6, 0.9)):
        f = kelly_fraction(sr, tgt)
        if not np.isfinite(f):
            rows.append({"SR": sr, "target %": 100 * tgt, "f of Kelly": "out of reach"})
            continue
        fe = 2 * f
        g_true = math.exp((sr / 2) ** 2 * (fe - fe ** 2 / 2)) - 1
        rows.append({"SR": sr, "target %": 100 * tgt, "f of Kelly": round(f, 3), "vol %": 100 * f * sr,
                     "P(ever -30%) %": 100 * p_ever_below(f, 0.7), "P(ever -50%) %": 100 * p_ever_below(f, 0.5),
                     "if SR half: %/yr": 100 * g_true,
                     "if SR half: P(-50%) %": 100 * (p_ever_below(fe, 0.5) if fe < 2 else 1.0)})
    print(pd.DataFrame(rows).to_string(index=False))
    f = Path(a.series).expanduser()
    if not f.exists():
        print(f"   ({f} not found: run portlab wide for the empirical half)")
        return 0
    S = pd.read_csv(f, index_col=0, parse_dates=True)
    _, ho = periods(a)
    rng = np.random.default_rng(11)
    rows = []
    for col in S.columns:
        if not col.startswith(("A|", "D|")) or not col.endswith(("|0", "|0.2")):
            continue
        s = per(S[col].dropna(), ho).to_numpy()
        if len(s) < 200 or s.std() == 0:
            continue
        sr = s.mean() / s.std() * np.sqrt(365)
        vol = s.std() * np.sqrt(365)
        n, B, paths = len(s), 20, 2000
        lows, mdds = [], []
        for _ in range(paths):
            st = rng.integers(0, n, int(np.ceil(1095 / B)))
            ix = ((st[:, None] + np.arange(B)[None, :]) % n).ravel()[:1095]
            eq = np.cumprod(1 + s[ix])
            lows.append(eq.min())
            mdds.append((eq / np.maximum.accumulate(eq) - 1).min())
        lows, mdds = np.array(lows), np.array(mdds)
        fk = vol / sr if sr > 0 else np.nan
        rows.append({"series": col, "sharpe": sr, "vol %": 100 * vol, "f of Kelly (vol / SR)": fk,
                     "3y paths ever -30% %": 100 * (lows <= 0.7).mean(), "theory %": 100 * p_ever_below(fk, 0.7),
                     "ever -50% %": 100 * (lows <= 0.5).mean(), "theory -50% %": 100 * p_ever_below(fk, 0.5),
                     "median worst drawdown %": 100 * np.median(mdds)})
    print(f"\n   our portfolios ({f.name}; A = every family, D = walk-forward; vol target | carry share), held-out days "
          f"resampled in 20-day blocks into 2,000 three-year paths. Theory is over an infinite horizon, the paths over "
          f"three years; fat tails push the paths above theory where they bite")
    print(pd.DataFrame(rows).to_string(index=False) if rows else "   (fewer than 200 held-out days in the series)")
    return 0


# ── 1b. clock2 and 2b. flush2: the two leads, tested on their own ─────────────────────────────────────────────
def slot_book(entry_t: np.ndarray, exit_t: np.ndarray, pnl: np.ndarray, slots: int = 10) -> pd.Series:
    """Events in time order, each on 1/slots of the capital while it lasts; an event that finds every slot taken is
    skipped. Daily sums of P&L (booked on the exit day)."""
    o = np.argsort(entry_t, kind="stable")
    busy: list[int] = []
    out = {}
    for k in o:
        busy = [x for x in busy if x > entry_t[k]]
        if len(busy) >= slots:
            continue
        busy.append(exit_t[k])
        d = exit_t[k] // 24
        out[d] = out.get(d, 0.0) + pnl[k] / slots
    s = pd.Series(out).sort_index()
    s.index = pd.to_datetime(s.index * DAY, unit="ms")
    return s.asfreq("D", fill_value=0.0) if len(s) else s


def cmd_clock2(a) -> int:
    cl._fmt()
    t0 = time.time()
    ctx = ctx_panel(a)
    P, root = ctx["P"], ctx["root"]
    day0 = (pd.Timestamp(P.dates[0]) - pd.Timestamp("1970-01-01")).days
    h0, h1 = day0 * 24, (day0 + len(P.dates) + 1) * 24
    inu = ctx["inu100"]
    use = [j for j in range(len(P.syms)) if inu[ctx["start"]:, j].any()]
    syms = [P.syms[j] for j in use]
    H, _ = hourly_opens(root, syms, h0, h1, Path(a.cache).expanduser())
    E = clock_frame(H, funding_events(root, syms, h0, h1), h0, inu[:, use], day0)
    dv, ho = periods(a)
    d = (E["T"].to_numpy() // 24) - day0
    E["qv"] = P.qvol[d, np.array(use)[E["j"].to_numpy()]]
    cost = a.clock2_cost / 1e4
    print(f"\n1b. CLOCK2  the lead from the clock table: coins whose funding is deeply negative (shorts pay) rise into the "
          f"settlement. Here the selection is the PREVIOUS print (known for sure): long the coin from h hours before the "
          f"print, hedged with the other coins printing that hour (its move less theirs), out at the print (before it, "
          f"no funding), or through it (collect the funding), or one hour after; {a.clock2_cost:g} bp a round trip with "
          f"the hedge. Book: 10 slots of 10% of the capital, an event finding them all taken is skipped.")
    rows, series = [], {}
    for X, h, ex in itertools.product((5, 10, 20), (1, 2, 4), ("out before the print", "through the print",
                                                                 "one hour after")):
        g = E[E.prev8 <= -X / 1e4]
        if len(g) < 30:
            continue
        r = np.expm1(g[f"before {h}h x"].to_numpy())
        if ex != "out before the print":
            r = r - g["rate"].to_numpy()                   # a long receives -rate when funding is negative
        if ex == "one hour after":
            r = r + np.expm1(g["after 1h x"].to_numpy())
        net = r - cost
        T = g["T"].to_numpy()
        entry = T - h
        exit_ = T + (1 if ex == "one hour after" else 0)
        k = f"funding <= -{X} bp, from {h}h before, {ex}"
        s = slot_book(entry, exit_, net)
        series[k] = s
        tm = pd.to_datetime(T * HOUR, unit="ms")
        row = {"variant": k}
        for pname, pp in (("dev", dv), ("held out", ho)):
            m = (tm >= pp[0]) & (tm <= pp[1] + pd.Timedelta(days=1))
            byT = pd.Series(net[m], index=T[m]).groupby(level=0).mean()
            row[f"events {pname}"] = int(m.sum())
            row[f"net bp/event {pname}"] = 1e4 * net[m].mean() if m.any() else np.nan
            row[f"t {pname}"] = byT.mean() / byT.std() * np.sqrt(len(byT)) if len(byT) > 2 and byT.std() > 0 else np.nan
        row["median coin volume $M/day"] = np.nanmedian(g["qv"]) / 1e6
        row.update(two(s, a))
        rows.append(row)
    Z = choose_and_read(rows, series, a, "clock2 books")
    if len(Z):
        next_to_books(series[Z.iloc[0]["variant"]], a, ctx, "the dev pick")
    print(f"   ({time.time() - t0:,.0f} s)")
    return 0


def cmd_flush2(a) -> int:
    cl._fmt()
    t0 = time.time()
    ctx = ctx_panel(a)
    P, inu, start = ctx["P"], ctx["inu50"], ctx["start"]
    doi, r = flush_events(ctx)
    ok = inu & np.isfinite(doi) & np.isfinite(r)
    with np.errstate(all="ignore"):
        pr = np.where(np.isfinite(P.pr), P.pr, np.nan)
        xs = np.nanmean(np.where(inu, pr, np.nan), axis=1, keepdims=True)

    class PH:
        pass
    Ph = PH()
    Ph.pr, Ph.fund, Ph.dates = pr - xs, P.fund, P.dates
    print(f"\n2b. FLUSH2  the lead from the flush table: after a short squeeze that flushes open interest (the price up "
          f"at least rho, open interest in contracts down at least theta, in a day) the coin kept beating the others. "
          f"Follow it: long for H days from 01:00 next day, each event 1 / max(active events, 10) of the capital, "
          f"4.5 bp a side; 'hedged' = the coin's return less the 50 coins' average (the hedge leg's cost not counted).")
    rows, series = [], {}
    for th, rho, H, hedged in itertools.product((0.05, 0.10, 0.15), (0.05, 0.10, 0.15), (3, 7, 14), (False, True)):
        E = np.where(ok & (doi <= -th) & (r >= rho), 1.0, 0.0)
        W = event_weights(E, H, kmin=10)
        s = run_weights(W, Ph if hedged else P, start, 4.5)
        k = f"oi -{th:.0%}, up {rho:.0%}, {H}d{', hedged' if hedged else ''}"
        series[k] = s
        rows.append({"variant": k, "events": int(E[start:].sum()), **two(s, a)})
    Z = choose_and_read(rows, series, a, "flush2 books")
    if len(Z):
        next_to_books(series[Z.iloc[0]["variant"]], a, ctx, "the dev pick")
    print(f"   ({time.time() - t0:,.0f} s)")
    return 0


# ── 1c. clock3: the settlement minute by minute ────────────────────────────────────────────────────────────────
VISION_UM = "https://data.binance.vision/data/futures/um/daily/klines"
MINUTE = 60_000


def _get(url: str, timeout: float = 60, tries: int = 5) -> bytes | None:
    err = None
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


def fetch_minute_day(sym: str, day: str, root: Path, base: str = VISION_UM) -> str:
    """One day of a USD-M perpetual's 1-minute klines from Binance Vision, checked against its checksum."""
    name = f"{sym}-1m-{day}.zip"
    dest = root / sym / name
    if dest.exists():
        return "have"
    url = f"{base}/{urllib.parse.quote(sym)}/1m/{urllib.parse.quote(name)}"   # some symbols are not ASCII
    body = _get(url)
    if body is None:
        return "missing"
    chk = _get(url + ".CHECKSUM")
    if chk is not None and hashlib.sha256(body).hexdigest() != chk.decode().split()[0].strip().lower():
        raise RuntimeError(f"{name}: checksum mismatch")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    tmp.write_bytes(body)
    tmp.replace(dest)
    return "ok"


def minute_points(root: Path, need: dict) -> dict:
    """need: (sym, day) -> set of minutes (since 1970) wanted; returns (sym, minute) -> (open, close)."""
    out = {}
    for (sym, day), mins in need.items():
        f = root / sym / f"{sym}-1m-{day}.zip"
        if not f.exists():
            continue
        try:
            with zipfile.ZipFile(f) as z:
                text = z.read(next(x for x in z.namelist() if x.endswith(".csv"))).decode()
        except (zipfile.BadZipFile, StopIteration, OSError):
            continue
        for r in csv.reader(io.StringIO(text)):
            if r and r[0].isdigit():
                t = int(r[0])
                t = t // 1000 if t > 10**14 else t
                m = t // MINUTE
                if m in mins:
                    out[(sym, m)] = (float(r[1]), float(r[4]))
    return out


def cmd_clock3(a) -> int:
    cl._fmt()
    t0 = time.time()
    ctx = ctx_panel(a)
    P, root = ctx["P"], ctx["root"]
    day0 = (pd.Timestamp(P.dates[0]) - pd.Timestamp("1970-01-01")).days
    h0, h1 = day0 * 24, (day0 + len(P.dates) + 1) * 24
    inu = ctx["inu100"]
    use = [j for j in range(len(P.syms)) if inu[ctx["start"]:, j].any()]
    syms = [P.syms[j] for j in use]
    H, _ = hourly_opens(root, syms, h0, h1, Path(a.cache).expanduser())
    E = clock_frame(H, funding_events(root, syms, h0, h1), h0, inu[:, use], day0)
    E = E[E.prev8 <= -5 / 1e4].copy()
    E["sym"] = [syms[j] for j in E["j"]]
    d = (E["T"].to_numpy() // 24) - day0
    E["qv"] = P.qvol[d, np.array(use)[E["j"].to_numpy()]]
    sig = pd.DataFrame(ctx["r"]).rolling(30, min_periods=20).std().to_numpy()
    E["sig1h"] = sig[np.maximum(d - 1, 0), np.array(use)[E["j"].to_numpy()]] / np.sqrt(24)
    M = E["T"].to_numpy() * 60                         # the settlement minute
    offs = {"in 2h": -120, "in 1h": -60, "before": -1, "first": 0, "1m": 0, "5m": 4, "60m": 59}
    need: dict = {}
    for sym, m0 in zip(E["sym"], M):
        for o in set(offs.values()):
            for s_ in (sym, "BTCUSDT"):
                m = m0 + o
                day = str(pd.Timestamp(m * MINUTE, unit="ms").date())
                need.setdefault((s_, day), set()).add(m)
    mroot = Path(a.minute_root).expanduser()
    jobs = sorted(need)
    print(f"\n1c. CLOCK3  the clock2 events (previous print <= -5 bp an 8 hours), minute by minute: {len(E):,} prints; "
          f"{len(jobs):,} coin-days of 1-minute klines (Binance Vision, checksummed, kept in {mroot}). Fetching what is "
          f"missing ...", flush=True)
    status, failed = {}, []
    with cfut.ThreadPoolExecutor(max_workers=a.jobs) as pool:
        futs = {pool.submit(fetch_minute_day, s_, dday, mroot): (s_, dday) for s_, dday in jobs}
        for k, f in enumerate(cfut.as_completed(futs), 1):
            try:
                st = f.result()
            except Exception as e:                        # one bad file must not stop the run
                st = "failed"
                failed.append(f"{futs[f]}: {type(e).__name__}: {e}")
            status[st] = status.get(st, 0) + 1
            if k % 2000 == 0 or k == len(jobs):
                print(f"   {k}/{len(jobs)}: {dict(sorted(status.items()))} ({time.time() - t0:,.0f} s)", flush=True)
    if failed:
        print("   FAILED: " + "; ".join(failed[:5]))
    px = minute_points(mroot, need)
    print(f"   read the minutes ({time.time() - t0:,.0f} s)", flush=True)

    def get(sym, m, k):                                 # k 0 = open, 1 = close
        v = px.get((sym, m))
        return v[k] if v else np.nan

    cols = {}
    for name, o in offs.items():
        k = 0 if name in ("in 2h", "in 1h", "first") else 1
        cols[name] = np.array([get(s_, m + o, k) for s_, m in zip(E["sym"], M)])
        cols["btc " + name] = np.array([get("BTCUSDT", m + o, k) for m in M])
    for k, v in cols.items():
        E[k] = v
    E = E.dropna(subset=list(cols)).copy()
    dv, ho = periods(a)
    E["time"] = pd.to_datetime(E["T"] * HOUR, unit="ms")

    def xret(a_, b_):
        return (E[b_] / E[a_] - 1) - (E["btc " + b_] / E["btc " + a_] - 1)

    print(f"   {len(E):,} prints with every minute needed ({time.time() - t0:,.0f} s)")
    E["jump"] = xret("before", "first")
    E["next1"] = xret("first", "1m")
    E["next5"] = xret("first", "5m")
    E["into"] = xret("in 1h", "before")
    E["bucket"] = pd.cut(E.prev8 * 1e4, [-np.inf, -20, -10, -5], labels=["<= -20", "-20..-10", "-10..-5"])
    rows = []
    for pname, p in (("dev", dv), ("held out", ho)):
        G = E[(E.time >= p[0]) & (E.time <= p[1] + pd.Timedelta(days=1))]
        for b, g in G.groupby("bucket", observed=True):
            rows.append({"period": pname, "previous print bp/8h": b, "prints": len(g),
                         "funding paid at the print bp": -1e4 * g["rate"].mean(),
                         "last hour into it bp": 1e4 * g["into"].mean(),
                         "jump at the print (last trade before -> first after) bp": 1e4 * g["jump"].mean(),
                         "next 1 min bp": 1e4 * g["next1"].mean(), "next 5 min bp": 1e4 * g["next5"].mean()})
    print("\n   a) around the print, the coin less BTC: does the price fall by the funding the moment it is paid?")
    print(pd.DataFrame(rows).to_string(index=False))

    cost = a.clock2_cost / 1e4
    exits = {"just before (no funding)": ("before", False, 0), "first trade after": ("first", True, 0),
             "1 minute after": ("1m", True, 0), "5 minutes after": ("5m", True, 0), "1 hour after": ("60m", True, 1)}
    rows, series = [], {}
    for X, h, (ename, (col, paid, extra_h)) in itertools.product((5, 10, 20), (1, 2), exits.items()):
        g = E[E.prev8 <= -X / 1e4]
        if len(g) < 30:
            continue
        ent = "in 1h" if h == 1 else "in 2h"
        r = ((g[col] / g[ent] - 1) - (g["btc " + col] / g["btc " + ent] - 1)).to_numpy()
        if paid:
            r = r - g["rate"].to_numpy()
        net = r - cost
        T = g["T"].to_numpy()
        k = f"funding <= -{X} bp, in {h}h before, out {ename}"
        s = slot_book(T - h, T + extra_h, net)
        series[k] = s
        tm = g["time"]
        row = {"variant": k}
        for pname, pp in (("dev", dv), ("held out", ho)):
            m = ((tm >= pp[0]) & (tm <= pp[1] + pd.Timedelta(days=1))).to_numpy()
            byT = pd.Series(net[m], index=T[m]).groupby(level=0).mean()
            row[f"net bp {pname}"] = 1e4 * net[m].mean() if m.any() else np.nan
            row[f"t {pname}"] = byT.mean() / byT.std() * np.sqrt(len(byT)) if len(byT) > 2 and byT.std() > 0 else np.nan
        row.update(two(s, a))
        rows.append(row)
    print(f"\n   b) the trade with real exits, {a.clock2_cost:g} bp a round trip, BTC as the hedge, 10 slots of 10%")
    Z = choose_and_read(rows, series, a, "clock3 books")
    if len(Z):
        best = Z.iloc[0]["variant"]
        X = int(best.split("<= -")[1].split(" bp")[0])
        h = int(best.split("in ")[1].split("h")[0])
        ename = best.split("out ")[1]
        col, paid, extra_h = exits[ename]
        g = E[E.prev8 <= -X / 1e4]
        ent = "in 1h" if h == 1 else "in 2h"
        r = ((g[col] / g[ent] - 1) - (g["btc " + col] / g["btc " + ent] - 1)).to_numpy() - (g["rate"].to_numpy() if paid else 0)
        rows = []
        for cap in (0.1e6, 0.5e6, 1e6, 5e6):
            q = 0.1 * cap
            with np.errstate(all="ignore"):
                imp = 2 * 0.5 * g["sig1h"].to_numpy() * np.sqrt(q / (g["qv"].to_numpy() / 24))
            net = r - cost - np.nan_to_num(imp, nan=0.01)
            s = slot_book(g["T"].to_numpy() - h, g["T"].to_numpy() + extra_h, net)
            st = two(s, a)
            hm = (g["time"] >= ho[0]).to_numpy()
            rows.append({"capital $M": cap / 1e6, "a slot $k": q / 1e3,
                         "impact bp a round trip (median)": 1e4 * np.nanmedian(imp[hm]),
                         "net bp held out": 1e4 * net[hm].mean(), "%/yr held out": st["%/yr held out"],
                         "sharpe held out": st["sharpe held out"], "maxDD% held out": st["maxDD% held out"]})
        print(f"\n   c) the dev pick ({best}) at size: square-root impact, Y 0.5, the coin's hourly volatility and "
              f"hourly volume (its day's volume / 24), on top of the {a.clock2_cost:g} bp")
        print(pd.DataFrame(rows).to_string(index=False))
        next_to_books(series[best], a, ctx, "the dev pick")
    print(f"   ({time.time() - t0:,.0f} s)")
    return 0


# ── all, selftest, main ─────────────────────────────────────────────────────────────────────────────────────────
def cmd_all(a) -> int:
    out = 0
    for name, fn in (("csd", cmd_csd), ("flush", cmd_flush), ("diffusion", cmd_diffusion), ("rmt", cmd_rmt),
                     ("kelly", cmd_kelly), ("clock", cmd_clock)):
        try:
            out |= fn(a)
        except Exception as e:                            # one idea failing must not stop the others
            import traceback
            print(f"\n{name}: FAILED {type(e).__name__}: {e}")
            traceback.print_exc()
            out = 1
    return out


def cmd_selftest(a) -> int:
    oks = []
    rng = np.random.default_rng(5)
    # weights timing: a weight set on day i earns pr[i+1]
    n, m = 30, 3

    class FP:
        pass
    P = FP()
    P.pr = np.zeros((n, m))
    P.pr[11, 0] = 0.10
    P.fund = np.zeros((n, m))
    P.dates = [str(d.date()) for d in pd.date_range("2024-01-01", periods=n)]
    W = np.zeros((n, m))
    W[10, 0] = 1.0
    s = run_weights(W, P, 0, 0.0)
    oks.append((f"a weight set on day 10 earns day 11's return (got {s.iloc[11]:.2f} on day 11, {s.iloc[10]:.2f} on day 10)",
                abs(s.iloc[11] - 0.10) < 1e-12 and s.iloc[10] == 0))
    s = run_weights(W, P, 0, 10.0)
    oks.append((f"... and pays 10 bp to open (day 11) and 10 bp to close (day 12): {1e4 * s.iloc[12]:.0f} bp on day 12",
                abs(s.iloc[12] + 0.001) < 1e-12 and abs(s.iloc[11] - 0.099) < 1e-12))
    # variance ratio: random walk ~ 1, trending (AR(1) returns, phi 0.3) > 1, reverting (phi -0.3) < 1
    e = rng.normal(0, 0.02, (3000, 3))
    x = e.copy()
    for t in range(1, 3000):
        x[t, 1] = 0.3 * x[t - 1, 1] + e[t, 1]
        x[t, 2] = -0.3 * x[t - 1, 2] + e[t, 2]
    vr = np.nanmean(variance_ratio(x, 250)[300:], axis=0)
    oks.append((f"variance ratio: random walk {vr[0]:.2f} (1), trending {vr[1]:.2f} (> 1), reverting {vr[2]:.2f} (< 1)",
                abs(vr[0] - 1) < 0.1 and vr[1] > 1.3 and vr[2] < 0.75))
    # rmt: a planted market factor is found, noise is not; an OU residual far from its mean gives |s| > 1.5
    T, N = 120, 30
    f = rng.normal(0, 0.03, T)
    R = 0.8 * f[:, None] + rng.normal(0, 0.02, (T, N))
    s1, K1, c1 = rmt_day(R)
    s0, K0, c0 = rmt_day(rng.normal(0, 0.02, (T, N)))
    oks.append((f"random matrices: planted market factor -> {K1} factor(s), coupling {c1:.2f}; pure noise -> {K0}, "
                f"coupling {c0:.2f}", K1 >= 1 and c1 > 0.4 and c0 < 0.15))
    ss = []
    for _ in range(20):
        R2 = rng.normal(0, 0.02, (T, N))
        X = np.zeros(T)
        for t in range(1, T):
            X[t] = 0.8 * X[t - 1] + rng.normal(0, 0.01)
        X[-1] = 0.06                                   # about 3.6 equilibrium deviations above its mean
        R2[:, 0] = np.diff(np.r_[0.0, X])
        ss.append(rmt_day(R2)[0][0])
    med = np.nanmedian(ss)
    oks.append((f"an Ornstein-Uhlenbeck residual pushed far up has a high s-score (median of 20 tries {med:.1f})",
                med > 1.5))
    # csd: rolling AR(1) of an AR(1) with phi 0.8 is about 0.8
    y = np.zeros((2000, 1))
    for t in range(1, 2000):
        y[t] = 0.8 * y[t - 1] + rng.normal()
    ar = np.nanmean(rolling_ar1(y, 40)[100:])
    oks.append((f"rolling lag-1 autocorrelation of an AR(1) with 0.8: {ar:.2f}", 0.65 < ar < 0.85))
    # swap shorts: a warned short-leg coin goes to the median, others untouched
    xx = np.array([[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]])
    mk = np.ones_like(xx, dtype=bool)
    wn = np.zeros_like(mk)
    wn[0, 0] = True
    x2 = swap_shorts(xx, wn, mk, 0.2)
    oks.append((f"a warned coin of the short leg goes to the median ({x2[0, 0]:.1f}); the rest stay",
                x2[0, 0] == 5.5 and (x2[0, 1:] == xx[0, 1:]).all()))
    # events: each active event 1 / max(active, 5), held H days
    E = np.zeros((10, 2))
    E[2, 0], E[3, 1] = 1.0, -1.0
    Wt = event_weights(E, 3)
    oks.append((f"event weights: day 3 {Wt[3]}, day 5 {Wt[5]} (held 3 days, a fifth each)",
                np.allclose(Wt[3], [0.2, -0.2]) and np.allclose(Wt[5], [0.0, -0.2]) and np.allclose(Wt[6], [0, 0])))
    # kelly: f for SR 1.5 and 60% is 0.24; P(ever -50%) at f 0.25 is 0.5^7
    fk = kelly_fraction(1.5, 0.6)
    oks.append((f"Kelly: SR 1.5 for 60% a year needs f {fk:.3f} (0.24); at f 0.25 the chance of ever losing half is "
                f"{p_ever_below(0.25, 0.5):.4f} (0.5^7 = 0.0078)", abs(fk - 0.24) < 0.01
                and abs(p_ever_below(0.25, 0.5) - 0.5 ** 7) < 1e-12))
    # kelly by simulation: GBM at f = 0.5 of Kelly, the share of long paths ever below 0.5 ~ 0.5^3 = 12.5%
    mu, sig, f = 0.5, 0.5, 0.5
    L = f * mu / sig ** 2
    dt, steps, paths = 1 / 365, 365 * 40, 1500
    z = rng.normal(size=(paths, steps)).astype(np.float32)
    lw = np.cumsum((L * mu - 0.5 * (L * sig) ** 2) * dt + L * sig * np.sqrt(dt) * z, axis=1)
    share = (lw.min(axis=1) <= np.log(0.5)).mean()
    oks.append((f"... and by simulation: {100 * share:.1f}% of 40-year paths at half Kelly ever lose half (theory 12.5%)",
                abs(share - 0.125) < 0.035))
    sb = slot_book(np.array([0, 1, 2, 30]), np.array([10, 11, 12, 40]), np.array([0.1, 0.2, 0.3, 0.4]), slots=2)
    oks.append((f"slots: with 2 slots the third overlapping event is skipped (day 0 books {sb.iloc[0]:.3f}, expect 0.15; "
                f"day 1 {sb.iloc[1]:.3f}, expect 0.2)", abs(sb.iloc[0] - 0.15) < 1e-12 and abs(sb.iloc[1] - 0.2) < 1e-12))
    for s_, ok in oks:
        print(f"  {'PASS' if ok else 'FAIL'}  {s_}")
    print("ALL PASS" if all(ok for _, ok in oks) else "SOME FAILED")
    return 0 if all(ok for _, ok in oks) else 1


def main() -> int:
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    cmds = {"clock": cmd_clock, "clock2": cmd_clock2, "clock3": cmd_clock3, "flush2": cmd_flush2, "flush": cmd_flush, "diffusion": cmd_diffusion, "rmt": cmd_rmt, "csd": cmd_csd,
            "kelly": cmd_kelly, "all": cmd_all, "selftest": cmd_selftest}
    for name in cmds:
        p = sub.add_parser(name)
        p.add_argument("--strategy", default="research/crowd_strategy.py")
        p.add_argument("--data", default="~/projects/marketlab/binance-data")
        p.add_argument("--cache", default="~/hma_data/crowd")
        p.add_argument("--dev-from", default="2022-01-01")
        p.add_argument("--dev-to", default="2023-12-31")
        p.add_argument("--hold-from", default="2024-01-01")
        p.add_argument("--to", default="2026-10-31")
        p.add_argument("--warmup", type=int, default=60, help="days at the start left out of the dev numbers")
        p.add_argument("--trend-file", default="~/hma_data/report/t2_trend_majors/trend_returns_majors.csv")
        p.add_argument("--trend-vol", type=float, default=40.0)
        p.add_argument("--carry-file", default="")
        p.add_argument("--carry-col", default="")
        p.add_argument("--clock-cost", type=float, default=10.0, help="clock: bp a round trip per print")
        p.add_argument("--clock2-cost", type=float, default=12.0, help="clock2/3: bp a round trip, coin and hedge")
        p.add_argument("--minute-root", default="~/hma_data/clock1m", help="clock3: where the 1-minute klines go")
        p.add_argument("--jobs", type=int, default=16, help="clock3: downloads at once")
        p.add_argument("--series", default="~/hma_data/port/wide_2024/wide_series.csv", help="kelly: portlab's series")
    a = ap.parse_args()
    return cmds[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
