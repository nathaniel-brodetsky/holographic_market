#!/usr/bin/env python3
"""
idealab2.py -- a second round of ideas, each a mechanism other than the crowd book's, tested the same honest way as
idealab.py: settings and direction fixed on 2022-23 ("dev"), read on 2024-26 ("held out"), every variant counted,
the dev pick set next to our crowd and trend books.

  flow     order flow and trade size, daily from the 1h klines: taker buy imbalance over 1, 3 and 7 days; the average
           trade size against its own last month (small trades = retail crowding, large = big traders); the surprise
           in the number of trades. Cross-sectional books on the 100 most traded perpetuals.
  lag      information propagation: after an hour in which BTC moved a lot, do the alts that lagged their usual beta
           catch up over the next 1-4 hours? A market-neutral book around each such hour.
  gauge    the stablecoin pressure gauge: USDC/USDT and FDUSD/USDT away from their own last month's mean (bp) as a
           timing signal for BTC and for the market; and our books by the gauge's thirds.
  hours    periodic forcing: BTC's return and the alts' return against BTC by hour of the day (UTC) and by weekday;
           a book holding BTC only in the hours that were best on dev.
  hmm      hidden regimes: a two-state Gaussian hidden Markov model of the market's daily return (fitted on dev only,
           then filtered forward without refitting); our books by yesterday's state; the books with their risk cut
           in proportion to the probability of the turbulent state (a dynamic Kelly fraction).

  python research/idealab2.py all --data ~/projects/marketlab/binance-data --strategy research/crowd_strategy.py
  python research/idealab2.py selftest
Nothing here sends orders.
"""
from __future__ import annotations

import argparse
import csv
import io
import itertools
import sys
import time
import warnings
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import crowdlab as cl  # noqa: E402
import idealab as il  # noqa: E402

HOUR, DAY = 3_600_000, 86_400_000


# ── shared data ─────────────────────────────────────────────────────────────────────────────────────────────────
def hourly_ctx(a) -> dict:
    """The panel, and the hourly opens of every coin ever among the 100 most traded (idealab's cache)."""
    ctx = il.ctx_panel(a)
    P = ctx["P"]
    day0 = (pd.Timestamp(P.dates[0]) - pd.Timestamp("1970-01-01")).days
    h0, h1 = day0 * 24, (day0 + len(P.dates) + 1) * 24
    use = [j for j in range(len(P.syms)) if ctx["inu100"][ctx["start"]:, j].any()]
    syms = [P.syms[j] for j in use]
    H, _ = il.hourly_opens(ctx["root"], syms, h0, h1, Path(a.cache).expanduser())
    ctx.update({"day0": day0, "h0": h0, "h1": h1, "use": np.array(use), "syms": syms, "H": H})
    return ctx


def daily_flow(root: Path, syms: list[str], day0: int, ndays: int, cache: Path) -> dict[str, np.ndarray]:
    """Per coin-day sums from the 1h klines: quote volume, taker buy quote volume, number of trades; cached."""
    cf = cache / f"ideas2_flow_{day0}_{ndays}_{len(syms)}.npz"
    if cf.exists():
        z = np.load(cf, allow_pickle=False)
        if list(map(str, z["syms"])) == syms:
            return {k: z[k] for k in ("qv", "tbq", "cnt")}
    qv, tbq, cnt = (np.zeros((ndays, len(syms))) for _ in range(3))
    seen = np.zeros((ndays, len(syms)), dtype=bool)
    for j, s in enumerate(syms):
        for zf in sorted((root / "um" / "klines" / s / "1h").glob(f"{s}-1h-*.zip")):
            try:
                with zipfile.ZipFile(zf) as f:
                    text = f.read(next(x for x in f.namelist() if x.endswith(".csv"))).decode()
            except (zipfile.BadZipFile, StopIteration, OSError):
                continue
            for r in csv.reader(io.StringIO(text)):
                if r and r[0].isdigit() and len(r) >= 11:
                    t = int(r[0])
                    t = t // 1000 if t > 10**14 else t
                    d = t // DAY - day0
                    if 0 <= d < ndays:
                        qv[d, j] += float(r[7])
                        cnt[d, j] += float(r[8])
                        tbq[d, j] += float(r[10])
                        seen[d, j] = True
        if (j + 1) % 100 == 0:
            print(f"   read the hourly klines' flow of {j + 1} of {len(syms)} coins", flush=True)
    for x in (qv, tbq, cnt):
        x[~seen] = np.nan
    cache.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cf, qv=qv, tbq=tbq, cnt=cnt, syms=np.array(syms))
    return {"qv": qv, "tbq": tbq, "cnt": cnt}


def to_panel(x: np.ndarray, use: np.ndarray, m: int) -> np.ndarray:
    out = np.full((x.shape[0], m), np.nan)
    out[:, use] = x
    return out


def roll_mean(x: np.ndarray, L: int, minp: int | None = None) -> np.ndarray:
    return pd.DataFrame(x).rolling(L, min_periods=minp or max(2, int(0.8 * L))).mean().to_numpy()


def roll_sum(x: np.ndarray, L: int) -> np.ndarray:
    return pd.DataFrame(x).rolling(L, min_periods=L).sum().to_numpy()


# ── 1. flow ─────────────────────────────────────────────────────────────────────────────────────────────────────
def taker_imbalance(qv: np.ndarray, tbq: np.ndarray, L: int) -> np.ndarray:
    """(taker buys - taker sells) / volume over the last L days: +1 all aggressive buying, -1 all selling."""
    with np.errstate(all="ignore"):
        return (2 * roll_sum(tbq, L) - roll_sum(qv, L)) / roll_sum(qv, L)


def flow_signals(F: dict, use: np.ndarray, m: int) -> dict[str, tuple[str, np.ndarray]]:
    qv, tbq, cnt = (to_panel(F[k], use, m) for k in ("qv", "tbq", "cnt"))
    with np.errstate(all="ignore"):
        size = np.log(qv / cnt)
        lcnt = np.log(cnt)
    past = lambda x: il.shift(roll_mean(x, 30), 1)        # noqa: E731  the last month, today excluded
    return {
        "taker imbalance 1d": ("aggressive buys less sells over the day, / volume", taker_imbalance(qv, tbq, 1)),
        "taker imbalance 3d": ("the same over 3 days", taker_imbalance(qv, tbq, 3)),
        "taker imbalance 7d": ("the same over 7 days", taker_imbalance(qv, tbq, 7)),
        "trade size shock": ("log average trade size today less its last month's mean (large = big traders)",
                             size - past(size)),
        "trade count shock": ("log number of trades today less its last month's mean (retail attention)",
                              lcnt - past(lcnt)),
    }


def cmd_flow(a) -> int:
    cl._fmt()
    t0 = time.time()
    ctx = il.ctx_panel(a)
    P, start, inu = ctx["P"], ctx["start"], ctx["inu100"]
    use = np.array([j for j in range(len(P.syms)) if inu[start:, j].any()])
    syms = [P.syms[j] for j in use]
    day0 = (pd.Timestamp(P.dates[0]) - pd.Timestamp("1970-01-01")).days
    print(f"\n1. FLOW  order flow and trade size of the {len(syms)} coins ever among the 100 most traded, daily from the "
          f"1h klines (taker buy volume, number of trades). Books: the 100 most traded, as traded, 9 bp a round trip; "
          f"each signal's direction fixed on dev (3-day hold).", flush=True)
    F = daily_flow(ctx["root"], syms, day0, len(P.dates), Path(a.cache).expanduser())
    if not np.isfinite(F["tbq"]).any():
        print("   the 1h klines carry no taker-buy or trade-count columns: nothing to test")
        return 1
    S = flow_signals(F, use, len(P.syms))
    dv, _ = il.periods(a)
    rows, series = [], {}
    for name, (desc, x) in S.items():
        base = cl.book_bh(P, x, start, inu, hold=3, q=0.2, cost_bp=9.0)["net"]
        sign = 1.0 if cl.stats(il.per(base, dv)).get("sharpe", 0) >= 0 else -1.0
        for h, q in itertools.product((1, 3, 7), (0.1, 0.2)):
            k = f"{name}{'' if sign > 0 else ' (faded)'}, {q:.0%} a side, {h}d"
            s = cl.book_bh(P, sign * x, start, inu, hold=h, q=q, cost_bp=9.0)["net"]
            series[k] = s
            rows.append({"variant": k, **il.two(s, a)})
    print(f"   ({time.time() - t0:,.0f} s)")
    Z = il.choose_and_read(rows, series, a, "flow books")
    for name, (desc, _) in S.items():
        print(f"   {name:<20} {desc}")
    if len(Z):
        il.next_to_books(series[Z.iloc[0]["variant"]], a, ctx, "the dev pick")
    return 0


# ── 2. lag ──────────────────────────────────────────────────────────────────────────────────────────────────────
def rolling_beta(R: np.ndarray, rb: np.ndarray, L: int) -> np.ndarray:
    """Each coin's beta to BTC over the previous L hours (this hour excluded)."""
    Rf = pd.DataFrame(R.astype(np.float32))
    b = pd.Series(rb.astype(np.float32))
    mp = int(0.8 * L)
    exy = Rf.mul(b, axis=0).rolling(L, min_periods=mp).mean()
    ex = Rf.rolling(L, min_periods=mp).mean()
    eb = b.rolling(L, min_periods=mp).mean()
    vb = b.rolling(L, min_periods=mp).var(ddof=0)
    beta = exy.sub(ex.mul(eb, axis=0)).div(vb, axis=0)
    return beta.shift(1).to_numpy()


def cmd_lag(a) -> int:
    cl._fmt()
    t0 = time.time()
    ctx = hourly_ctx(a)
    H, syms, h0, day0 = ctx["H"], ctx["syms"], ctx["h0"], ctx["day0"]
    if "BTCUSDT" not in syms:
        print("lag: BTCUSDT not among the coins")
        return 1
    with np.errstate(all="ignore"):
        R = np.log(H[1:] / H[:-1])                         # R[t] = the move during hour t
    ib = syms.index("BTCUSDT")
    rb = R[:, ib]
    beta = rolling_beta(R, rb, 720)
    inu = ctx["inu100"][:, ctx["use"]]
    nd = inu.shape[0]
    dv, ho = il.periods(a)
    cost = a.lag_cost / 1e4
    print(f"\n2. LAG  information propagation, hourly, {len(syms)} coins (each only while among the 100 most traded): "
          f"after an hour in which BTC moved at least theta, each alt's gap = beta x BTC's move - its own move (beta over "
          f"the previous 30 days). Long the most lagging, short the most overshooting, a fifth or a tenth a side, over "
          f"the next k hours; {a.lag_cost:g} bp a round trip; 4 slots of 25% ({time.time() - t0:,.0f} s).", flush=True)
    rows, series = [], {}
    for th, k, q in itertools.product((0.01, 0.015, 0.02), (1, 2, 4), (0.1, 0.2)):
        ev = np.flatnonzero(np.abs(np.nan_to_num(rb)) >= th)
        ev = ev[ev + k < len(R)]
        pnl, T = [], []
        for t in ev:
            d = (h0 + t) // 24 - day0
            if not (0 <= d < nd):
                continue
            gap = beta[t] * rb[t] - R[t]
            fwd = np.nansum(R[t + 1:t + 1 + k], axis=0) - np.nan_to_num(beta[t]) * np.nansum(rb[t + 1:t + 1 + k])
            ok = inu[d] & np.isfinite(gap) & np.isfinite(R[t + 1:t + 1 + k]).all(axis=0)
            ok[ib] = False
            if ok.sum() < 20:
                continue
            g, f = gap[ok], fwd[ok]
            n = max(1, int(round(q * ok.sum())))
            o = np.argsort(g)
            pnl.append(0.5 * (np.expm1(f[o[-n:]]).mean() - np.expm1(f[o[:n]]).mean()) - cost)
            T.append(h0 + t)
        if len(pnl) < 30:
            continue
        pnl, T = np.array(pnl), np.array(T)
        s0 = il.slot_book(T + 1, T + 1 + k, pnl + cost, slots=4)
        sign = 1.0 if cl.stats(il.per(s0, dv)).get("sharpe", 0) >= 0 else -1.0
        net = sign * (pnl + cost) - cost
        s = il.slot_book(T + 1, T + 1 + k, net, slots=4)
        key = f"BTC hour >= {th:.1%}, next {k}h, {q:.0%} a side{'' if sign > 0 else ', turned round (fade the laggards)'}"
        series[key] = s
        tm = pd.to_datetime(T * HOUR, unit="ms")
        row = {"variant": key}
        for pname, pp in (("dev", dv), ("held out", ho)):
            mm = (tm >= pp[0]) & (tm <= pp[1] + pd.Timedelta(days=1))
            row[f"events {pname}"] = int(mm.sum())
            row[f"gross bp {pname}"] = 1e4 * (sign * (pnl[mm] + cost)).mean() if mm.any() else np.nan
        row.update(il.two(s, a))
        rows.append(row)
    print(f"   ({time.time() - t0:,.0f} s)")
    Z = il.choose_and_read(rows, series, a, "lag books")
    if len(Z):
        il.next_to_books(series[Z.iloc[0]["variant"]], a, ctx, "the dev pick")
    return 0


# ── 3. gauge ────────────────────────────────────────────────────────────────────────────────────────────────────
def gauge_series(root: Path, sym: str) -> pd.Series | None:
    """A stablecoin pair's daily average price, in bp away from its own previous 30 days' average."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import stablelab as sl
    df = sl.load_pair(root / "spot1m", sym, root / "cache")
    if df is None:
        return None
    d = df["c"].groupby(df.index.floor("D")).mean()
    m = d.rolling(30, min_periods=20).mean().shift(1)
    return (d / m - 1) * 1e4


def cmd_gauge(a) -> int:
    cl._fmt()
    ctx = il.ctx_panel(a)
    P, start, idx = ctx["P"], ctx["start"], ctx["idx"]
    dv, ho = il.periods(a)
    if "BTCUSDT" not in P.syms:
        print("gauge: BTCUSDT not in the panel")
        return 1
    jb = P.syms.index("BTCUSDT")
    ok = np.isfinite(P.pr)
    btc = pd.Series(np.where(ok[:, jb], P.pr[:, jb] - P.fund[:, jb], 0.0), index=idx)   # day i: 01:00 i -> 01:00 i+1
    inu = ctx["inu50"]
    with np.errstate(all="ignore"):
        mkt = pd.Series(np.nanmean(np.where(inu & ok, P.pr - np.nan_to_num(P.fund), np.nan), axis=1), index=idx)
    x = -il.nl._log(P.metrics["count_long_short_ratio"])
    crowd = cl.book_bh(P, x, start, inu, hold=7, q=0.2, cost_bp=9.0)["net"]
    tr, _ = cl.our_books(a)
    print(f"\n3. GAUGE  stablecoin pairs on Binance spot (stablelab's data in {a.stable_root}): the day's average price "
          f"in bp away from its previous 30 days' average. A positive USDC/USDT gauge = USDT cheap (people leaving it); "
          f"negative = USDT dear (people paying up to get in). Read against what came next, from 01:00 the next day.")
    root = Path(a.stable_root).expanduser()
    rows, series = [], {}
    for sym in ("USDCUSDT", "FDUSDUSDT"):
        g = gauge_series(root, sym)
        if g is None:
            print(f"   {sym}: no data (run stablelab fetch)")
            continue
        g = g.reindex(idx)
        z = (g / g.rolling(90, min_periods=30).std().shift(1)).clip(-5, 5)
        for pname, pp in (("dev", dv), ("held out", ho)):
            gg = il.per(z, pp)
            for tname, tgt in (("BTC", btc), ("market", mkt)):
                nxt1 = tgt.shift(-1).reindex(gg.index)
                nxt7 = tgt[::-1].rolling(7, min_periods=7).sum()[::-1].shift(-1).reindex(gg.index)
                rows.append({"gauge": sym, "period": pname, "target": tname, "days": int(gg.notna().sum()),
                             "rank corr next day": il.spearman(gg, nxt1) if gg.notna().sum() > 30 else np.nan,
                             "rank corr next 7 days": il.spearman(gg, nxt7) if gg.notna().sum() > 30 else np.nan})
        zz = z.shift(0)
        for thr in (0.0, 1.0, 2.0):
            pos0 = np.where(zz > thr, 1.0, np.where(zz < -thr, -1.0, 0.0))
            ret0 = pd.Series(pos0, index=idx).shift(1).fillna(0) * btc
            sign = 1.0 if cl.stats(il.per(ret0[idx >= idx[start]], dv)).get("sharpe", 0) >= 0 else -1.0
            pos = pd.Series(sign * pos0, index=idx)
            ret = pos.shift(1).fillna(0) * btc - pos.diff().abs().fillna(0) * 5 / 1e4
            k = f"{sym} gauge beyond {thr:g} sd -> BTC{'' if sign > 0 else ' (the other way)'}"
            series[k] = ret[idx >= idx[start]]
            rows_b = {"variant": k, **il.two(series[k], a)}
            rows.append(rows_b)
        # our books by the gauge's thirds (yesterday's gauge, thirds within each period)
        for bname, b in (("crowd", crowd), ("trend", tr)):
            if b is None:
                continue
            b = b.copy()
            b.index = pd.DatetimeIndex(b.index).normalize()
            J = pd.concat({"g": z.shift(1), "b": b}, axis=1, sort=True).dropna()
            for pname, pp in (("dev", dv), ("held out", ho)):
                Jp = il.per(J, pp)
                if len(Jp) < 90:
                    continue
                qs = Jp["g"].quantile([1 / 3, 2 / 3]).to_numpy()
                parts = {"low": Jp[Jp.g <= qs[0]], "mid": Jp[(Jp.g > qs[0]) & (Jp.g <= qs[1])], "high": Jp[Jp.g > qs[1]]}
                rows.append({"gauge": sym, "period": pname, "target": f"{bname} book by gauge third",
                             **{f"{k_} %/yr arith": 100 * 365 * v["b"].mean() for k_, v in parts.items()}})
    R = pd.DataFrame(rows)
    corr = R[R["target"].isin(["BTC", "market"])] if "target" in R else R
    print("\n   a) the gauge against what came next (rank correlation)")
    print(corr.dropna(axis=1, how="all").to_string(index=False))
    third = R[R["target"].astype(str).str.contains("third")] if "target" in R else R
    if len(third):
        print("\n   b) our books' yearly return (arithmetic) by yesterday's gauge, thirds within each period")
        print(third.dropna(axis=1, how="all").to_string(index=False))
    brows = [r for r in rows if "variant" in r]
    print("\n   c) BTC timed by the gauge (long or short when beyond the threshold, direction fixed on dev), 5 bp a change")
    il.choose_and_read(brows, series, a, "gauge books")
    return 0


# ── 4. hours ────────────────────────────────────────────────────────────────────────────────────────────────────
def cmd_hours(a) -> int:
    cl._fmt()
    ctx = hourly_ctx(a)
    H, syms, h0, day0 = ctx["H"], ctx["syms"], ctx["h0"], ctx["day0"]
    ib = syms.index("BTCUSDT")
    with np.errstate(all="ignore"):
        R = np.log(H[1:] / H[:-1])
    inu = ctx["inu100"][:, ctx["use"]]
    hrs = h0 + np.arange(len(R))
    d = hrs // 24 - day0
    okd = (d >= 0) & (d < inu.shape[0])
    M = np.where(inu[np.clip(d, 0, inu.shape[0] - 1)] & okd[:, None], R, np.nan)
    M[:, ib] = np.nan
    with np.errstate(all="ignore"):
        alts = np.nanmean(M, axis=1)
    t = pd.to_datetime(hrs * HOUR, unit="ms")
    df = pd.DataFrame({"btc": R[:, ib], "alts-btc": alts - R[:, ib]}, index=t)
    dv, ho = il.periods(a)
    print("\n4. HOURS  mean move in each UTC hour, bp (t-statistic): BTC, and the equal-weight alts (the 100 most traded) "
          "less BTC")
    rows = []
    for hr in range(24):
        row = {"hour UTC": hr}
        for pname, pp in (("dev", dv), ("held out", ho)):
            g = il.per(df, pp)
            g = g[g.index.hour == hr]
            for c in ("btc", "alts-btc"):
                x = g[c].dropna()
                tt = x.mean() / x.std() * np.sqrt(len(x)) if len(x) > 30 and x.std() > 0 else np.nan
                row[f"{c} {pname}"] = f"{1e4 * x.mean():+.1f} ({tt:+.1f})"
        rows.append(row)
    print(pd.DataFrame(rows).to_string(index=False))
    dd = df["btc"].groupby(df.index.floor("D")).sum()
    rows = []
    for wd, name in enumerate(("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")):
        row = {"weekday": name}
        for pname, pp in (("dev", dv), ("held out", ho)):
            x = il.per(dd, pp)
            x = x[x.index.weekday == wd]
            tt = x.mean() / x.std() * np.sqrt(len(x)) if len(x) > 10 and x.std() > 0 else np.nan
            row[f"BTC {pname}"] = f"{1e4 * x.mean():+.1f} ({tt:+.1f})"
        rows.append(row)
    print("\n   BTC by weekday, bp a day (t-statistic)")
    print(pd.DataFrame(rows).to_string(index=False))
    # a book: hold BTC (or the alts against BTC) only in the k hours best on dev; 10 bp each time it goes in and out
    rows, series = [], {}
    devdf = il.per(df, dv)
    for c, k in itertools.product(("btc", "alts-btc"), (2, 4, 6)):
        mh = devdf.groupby(devdf.index.hour)[c].mean()
        best = list(mh.sort_values(ascending=False).index[:k])
        worst = list(mh.sort_values().index[:k])
        pos = pd.Series(np.where(df.index.hour.isin(best), 1.0, np.where(df.index.hour.isin(worst), -1.0, 0.0)),
                        index=df.index)
        r = pos * df[c].fillna(0) - pos.diff().abs().fillna(0) * (10 if c == "btc" else 20) / 2 / 1e4
        s = r.groupby(r.index.floor("D")).sum()
        key = f"{c}: long its {k} best dev hours {sorted(best)}, short its {k} worst {sorted(worst)}"
        series[key] = s
        rows.append({"variant": key, **il.two(s, a)})
    print("\n   books on the dev-best hours (BTC: 10 bp a round trip; alts against BTC: 20 bp)")
    il.choose_and_read(rows, series, a, "hour books")
    return 0


# ── 5. hmm ──────────────────────────────────────────────────────────────────────────────────────────────────────
def hmm_fit(x: np.ndarray, iters: int = 200, seed: int = 0) -> dict:
    """Two-state Gaussian hidden Markov model by Baum-Welch (scaled forward-backward). State 0 = the calmer."""
    x = np.asarray(x, float)
    n = len(x)
    mu = np.array([x.mean(), x.mean()])
    sd = np.array([x.std() * 0.6, x.std() * 1.6])
    A = np.array([[0.97, 0.03], [0.05, 0.95]])
    pi = np.array([0.5, 0.5])
    for _ in range(iters):
        B = np.exp(-0.5 * ((x[:, None] - mu) / sd) ** 2) / (sd * np.sqrt(2 * np.pi)) + 1e-300
        al = np.zeros((n, 2))
        c = np.zeros(n)
        al[0] = pi * B[0]
        c[0] = al[0].sum()
        al[0] /= c[0]
        for t in range(1, n):
            al[t] = (al[t - 1] @ A) * B[t]
            c[t] = al[t].sum()
            al[t] /= c[t]
        be = np.ones((n, 2))
        for t in range(n - 2, -1, -1):
            be[t] = (A @ (B[t + 1] * be[t + 1])) / c[t + 1]
        g = al * be
        g /= g.sum(axis=1, keepdims=True)
        xi = np.zeros((2, 2))
        for t in range(n - 1):
            m = al[t][:, None] * A * (B[t + 1] * be[t + 1])[None, :] / c[t + 1]
            xi += m / m.sum()
        A_new = xi / xi.sum(axis=1, keepdims=True)
        mu_new = (g * x[:, None]).sum(axis=0) / g.sum(axis=0)
        sd_new = np.sqrt((g * (x[:, None] - mu_new) ** 2).sum(axis=0) / g.sum(axis=0))
        done = np.allclose(A_new, A, atol=1e-7) and np.allclose(sd_new, sd, rtol=1e-7)
        A, mu, sd, pi = A_new, mu_new, np.maximum(sd_new, 1e-6), g[0]
        if done:
            break
    if sd[0] > sd[1]:
        A, mu, sd, pi = A[::-1, ::-1], mu[::-1], sd[::-1], pi[::-1]
    return {"A": A, "mu": mu, "sd": sd, "pi": pi}


def hmm_filter(x: np.ndarray, m: dict) -> np.ndarray:
    """P(turbulent state | returns up to and including day t), fixed parameters (no refitting)."""
    A, mu, sd = m["A"], m["mu"], m["sd"]
    p = np.array([0.5, 0.5])
    out = np.full(len(x), np.nan)
    for t, v in enumerate(x):
        p = p @ A
        if np.isfinite(v):
            lik = np.exp(-0.5 * ((v - mu) / sd) ** 2) / sd
            p = p * lik
            p = p / p.sum()
        out[t] = p[1]
    return out


def cmd_hmm(a) -> int:
    cl._fmt()
    ctx = il.ctx_panel(a)
    P, start, idx, inu = ctx["P"], ctx["start"], ctx["idx"], ctx["inu50"]
    dv, ho = il.periods(a)
    ok = np.isfinite(P.pr)
    with np.errstate(all="ignore"):
        mkt = pd.Series(np.nanmean(np.where(inu & ok, P.pr, np.nan), axis=1), index=idx)
    fit_on = il.per(mkt, dv).dropna()
    m = hmm_fit(fit_on.to_numpy())
    pt = pd.Series(hmm_filter(mkt.to_numpy(), m), index=idx)
    print(f"\n5. HMM  two states of the market (the 50 most traded, equal weight, daily), fitted on {dv[0]:%Y-%m-%d}.."
          f"{dv[1]:%Y-%m-%d} only, then filtered forward with those parameters. Calm: mean {1e4 * m['mu'][0]:+.0f} bp a "
          f"day, volatility {100 * m['sd'][0] * np.sqrt(365):.0f}%/yr, stays {100 * m['A'][0, 0]:.1f}% of days; "
          f"turbulent: {1e4 * m['mu'][1]:+.0f} bp, {100 * m['sd'][1] * np.sqrt(365):.0f}%/yr, stays "
          f"{100 * m['A'][1, 1]:.1f}%. Share of days turbulent (p > 0.5): dev {100 * (il.per(pt, dv) > 0.5).mean():.0f}%, "
          f"held out {100 * (il.per(pt, ho) > 0.5).mean():.0f}%.")
    books = {}
    x = -il.nl._log(P.metrics["count_long_short_ratio"])
    books["crowd"] = cl.book_bh(P, x, start, inu, hold=7, q=0.2, cost_bp=9.0)["net"]
    tr, _ = cl.our_books(a)
    if tr is not None:
        tr = tr.copy()
        tr.index = pd.DatetimeIndex(tr.index).normalize()
        books["trend"] = tr
    f = Path(a.series).expanduser()
    if f.exists():
        S = pd.read_csv(f, index_col=0, parse_dates=True)
        for col in ("A|0.4|0.4", "A|0.4|0.2", "A|0.5|0.4"):
            if col in S:
                books[f"portfolio {col}"] = S[col].dropna()
    rows, srows = [], []
    for bname, b in books.items():
        J = pd.concat({"p": pt.shift(1), "b": b}, axis=1, sort=True).dropna()
        for pname, pp in (("dev", dv), ("held out", ho)):
            Jp = il.per(J, pp)
            for lab, mm in (("calm (p <= 0.5)", Jp.p <= 0.5), ("turbulent (p > 0.5)", Jp.p > 0.5)):
                st = cl.stats(Jp.b[mm]) if mm.sum() > 30 else {}
                rows.append({"book": bname, "period": pname, "yesterday": lab, "days": int(mm.sum()),
                             "%/yr arith": st.get("%/yr arith"), "vol%": st.get("vol%/yr"), "sharpe": st.get("sharpe")})
        for kappa in (0.0, 0.5, 0.75, 1.0):
            sc = (1 - kappa * J.p) * J.b
            row = {"book": bname, "risk cut in the turbulent state": f"{100 * kappa:.0f}%"}
            st = cl.stats(il.per(sc, ho))
            row.update({"%/yr held out": st.get("%/yr"), "vol% held out": st.get("vol%/yr"),
                        "sharpe held out": st.get("sharpe"), "maxDD% held out": st.get("maxDD%"),
                        "sharpe dev": cl.stats(il.per(sc, dv)).get("sharpe")})
            srows.append(row)
    print("\n   a) our books by yesterday's state")
    print(pd.DataFrame(rows).to_string(index=False))
    print("\n   b) the books with their size cut by kappa x P(turbulent) (0% = as they are). Sharpe up and drawdown down "
          "at the same return per unit of risk is the test; the cut's size is not fitted")
    print(pd.DataFrame(srows).to_string(index=False))
    return 0


# ── all, selftest, main ─────────────────────────────────────────────────────────────────────────────────────────
def cmd_all(a) -> int:
    out = 0
    for name, fn in (("hmm", cmd_hmm), ("gauge", cmd_gauge), ("flow", cmd_flow), ("hours", cmd_hours), ("lag", cmd_lag)):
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
    rng = np.random.default_rng(9)
    qv = np.full((5, 1), 100.0)
    tb = np.full((5, 1), 75.0)
    ti = taker_imbalance(qv, tb, 3)
    oks.append((f"taker imbalance: 75% of the volume bought by takers -> {ti[-1, 0]:.2f} (0.50)", abs(ti[-1, 0] - 0.5) < 1e-12))
    n = 3000
    rb = rng.normal(0, 0.01, n)
    alt = 1.5 * rb + rng.normal(0, 0.005, n)
    be = rolling_beta(np.column_stack([alt, rb]), rb, 720)
    oks.append((f"rolling beta of an alt built as 1.5 x BTC + noise: {np.nanmean(be[1000:, 0]):.2f} (1.5); BTC's own "
                f"{np.nanmean(be[1000:, 1]):.2f} (1)", abs(np.nanmean(be[1000:, 0]) - 1.5) < 0.05
                and abs(np.nanmean(be[1000:, 1]) - 1) < 1e-4))
    oks.append(("... and it excludes the current hour (NaN until the window fills, then shifted by one)",
                np.isnan(be[:576, 0]).all() and np.isfinite(be[700, 0])))
    # hmm: two regimes, 0.5% and 3% daily vol, sticky
    st = np.zeros(2000, dtype=int)
    for t in range(1, 2000):
        st[t] = st[t - 1] if rng.random() < 0.97 else 1 - st[t - 1]
    xs = np.where(st == 0, rng.normal(0.001, 0.005, 2000), rng.normal(-0.002, 0.03, 2000))
    mdl = hmm_fit(xs)
    pf = hmm_filter(xs, mdl)
    acc = ((pf > 0.5) == (st == 1)).mean()
    oks.append((f"hidden Markov model: vols {100 * mdl['sd'][0]:.2f}% / {100 * mdl['sd'][1]:.2f}% (0.50 / 3.00), stays "
                f"{mdl['A'][0, 0]:.3f} / {mdl['A'][1, 1]:.3f} (0.97), the filtered state right {100 * acc:.0f}% of days",
                abs(mdl["sd"][0] - 0.005) < 0.001 and abs(mdl["sd"][1] - 0.03) < 0.004 and acc > 0.9))
    pf2 = hmm_filter(np.r_[xs[:1000], np.full(5, 0.2)], mdl)
    oks.append((f"... the filter uses only the past: the first 1000 days are the same with or without later shocks",
                np.allclose(pf2[:1000], pf[:1000])))
    for s_, ok in oks:
        print(f"  {'PASS' if ok else 'FAIL'}  {s_}")
    print("ALL PASS" if all(ok for _, ok in oks) else "SOME FAILED")
    return 0 if all(ok for _, ok in oks) else 1


def main() -> int:
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    cmds = {"flow": cmd_flow, "lag": cmd_lag, "gauge": cmd_gauge, "hours": cmd_hours, "hmm": cmd_hmm, "all": cmd_all,
            "selftest": cmd_selftest}
    for name in cmds:
        p = sub.add_parser(name)
        p.add_argument("--strategy", default="research/crowd_strategy.py")
        p.add_argument("--data", default="~/projects/marketlab/binance-data")
        p.add_argument("--cache", default="~/hma_data/crowd")
        p.add_argument("--dev-from", default="2022-01-01")
        p.add_argument("--dev-to", default="2023-12-31")
        p.add_argument("--hold-from", default="2024-01-01")
        p.add_argument("--to", default="2026-10-31")
        p.add_argument("--warmup", type=int, default=60)
        p.add_argument("--trend-file", default="~/hma_data/report/t2_trend_majors/trend_returns_majors.csv")
        p.add_argument("--trend-vol", type=float, default=40.0)
        p.add_argument("--carry-file", default="")
        p.add_argument("--carry-col", default="")
        p.add_argument("--series", default="~/hma_data/port/wide_2024/wide_series.csv", help="hmm: portlab's series")
        p.add_argument("--stable-root", default="~/hma_data/stable", help="gauge: stablelab's data")
        p.add_argument("--lag-cost", type=float, default=12.0, help="lag: bp a round trip per event")
    a = ap.parse_args()
    return cmds[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
