#!/usr/bin/env python3
"""
portlab.py -- what it takes to reach a yearly return with three books together, calibrated without hindsight.

The books (daily returns on their own capital, after costs and funding):
  carry   a fixed share of capital at a constant 8, 12 or 16% a year (the Hyperliquid replay covers only two years;
          its real days are used for a check at the end). Carry is capacity-bound and near riskless in the replay,
          so it gets a fixed capital share, never a risk weight.
  trend   27 variants: trading every 1, 3 or 7 days (tranches) x signal (breakout + EMA, breakout, EMA) x short size
          (half, quarter, full), on the 13 large Binance perpetuals, run at 20% volatility (the portfolio scales it).
  crowd   27 variants, as traded (positions held through the week): signal (crowd, smart - crowd, crowd + smart) x
          share a side (10/20/30%) x hold (3/7/14 days), on the 50 most traded Binance perpetuals.
The risk sleeve (trend + crowd) is mixed by a fixed crowd share (25/50/75%) or by inverse volatility over the last
60/120/250 days, then scaled to a volatility target (10-40%) on its own last 60 days (at most 3x), paying 5 bp on
each change of scale. The whole: carry share s x carry + (1 - s) x sleeve.

Honesty: every weight and scale uses only past days. Choices are made on 2022-23 and read on 2024-26 (2026 to the
end of October). Beyond that, a walk-forward run re-picks the sleeve each quarter from the last two years only.

  python research/portlab.py selftest
  python research/portlab.py run --data ~/projects/marketlab/binance-data --strategy research/crowd_strategy.py
  python research/portlab.py wide --data ~/projects/marketlab/binance-data --strategy research/crowd_strategy.py

wide: six families of books instead of two -- trend on the 13 majors, trend on the alts, the crowd book on the 50 most
traded coins, on the 150 most traded, on the 51st-150th only, and listing age -- each family either its variants
averaged or its dev-best variant; every subset of families on equal risk, scaled up to 80% volatility (at most --kmax);
the price of 40-90% a year in drawdown, leverage, and market impact at $0.25M-$10M. A crowd family is left out when the
metrics data covers too few of its coins; metrics-days lists the (coin, day) files to download for the wide universe.

Nothing here sends orders.
"""
from __future__ import annotations

import argparse
import itertools
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import crowdlab as cl  # noqa: E402
import nightlab as nl  # noqa: E402
import trendlab as tl  # noqa: E402

TREND_SIG = {"brk+ema": [("brk", [5, 10, 20, 40]), ("ema", [10, 20, 40, 80])],
             "brk": [("brk", [5, 10, 20, 40])],
             "ema": [("ema", [10, 20, 40, 80])]}
CROWD_SIG = ("crowd", "smart - crowd", "crowd + smart")
METHODS = [("fixed", 0.25), ("fixed", 0.5), ("fixed", 0.75), ("invvol", 60), ("invvol", 120), ("invvol", 250)]
TARGETS = (0.10, 0.15, 0.20, 0.25, 0.30, 0.40)
CARRY_CONST = (8.0, 12.0, 16.0)
CARRY_SHARE = (0.0, 0.2, 0.3, 0.4, 0.5, 0.6)
KMAX, SCALE_BP, VOL_L = 3.0, 5.0, 60


# ── the books ───────────────────────────────────────────────────────────────────────────────────────────────────
def trend_ctx(a) -> dict:
    return {"D": tl.load_daily(Path(a.trend_data).expanduser(), tl.MAJORS.split(","), min_days=365, kind="perp")}


def one_trend(ctx: dict, key: str, cost_bp: float = 5.0) -> pd.Series:
    _, rb, sig, mode = key.split("|")
    rebal = int(rb[:-1])
    R = tl.run_trend(ctx["D"], [0], 0.20, mode, cost_bp, 4.0, 0.5, fast=20, regime=True, rebal=rebal,
                     ensemble=TREND_SIG[sig], phase="all" if rebal > 1 else "start")
    s = R["ret"].copy()
    s.index = pd.DatetimeIndex(s.index).normalize()
    return s


def trend_books(ctx: dict, days: pd.DatetimeIndex) -> pd.DataFrame:
    keys = [f"T|{r}d|{g}|{m}" for r, g, m in itertools.product((1, 3, 7), TREND_SIG, ("ls50", "ls25", "ls"))]
    return pd.DataFrame({k: one_trend(ctx, k).reindex(days) for k in keys})


def crowd_ctx(a) -> dict:
    cs = cl.load_strategy(a.strategy)
    root = Path(a.data).expanduser()
    P = cl.load_panel(cs, root, a.dev_from, a.to, 1, Path(a.cache).expanduser(), False)
    start = P.dates.index(a.dev_from)
    inu = cl.universe(P.close, P.qvol, 50)
    lst = cl.listing_dates(root, P.syms)
    dd = np.array(P.dates, dtype="datetime64[D]")
    lt = np.array([np.datetime64(lst[s].date(), "D") if pd.notna(lst[s]) else np.datetime64("1990-01-01", "D")
                   for s in P.syms])
    S = nl.build_signals(P, inu, (dd[:, None] - lt[None, :]).astype(float))
    S = {k: S[k] for k in CROWD_SIG}
    ctx = {"P": P, "start": start, "inu": inu, "S": S}
    d0 = pd.Timestamp(a.dev_from) + pd.Timedelta(days=a.warmup)
    for k in CROWD_SIG:                                   # each signal's direction from dev only, as in nightlab
        b = one_crowd(ctx, f"X|{k}|0.2|7d")
        sr = cl.stats(b[(b.index >= d0) & (b.index <= pd.Timestamp(a.dev_to))]).get("sharpe", 0.0)
        if sr < 0:
            S[k] = (S[k][0] + " (turned round: its dev Sharpe was negative)", -S[k][1])
        print(f"   {k}: dev Sharpe {sr:.2f} at 20% a side, 7 days{', turned round' if sr < 0 else ''}", flush=True)
    return ctx


def one_crowd(ctx: dict, key: str, cost_bp: float = 9.0) -> pd.Series:
    _, sig, q, h = key.split("|")
    s = cl.book_bh(ctx["P"], ctx["S"][sig][1], ctx["start"], ctx["inu"], hold=int(h[:-1]), q=float(q),
                   cost_bp=cost_bp)["net"].copy()
    s.index = pd.DatetimeIndex(s.index).normalize()
    return s


def crowd_books(ctx: dict, days: pd.DatetimeIndex) -> pd.DataFrame:
    out = {}
    for sig, q, h in itertools.product(CROWD_SIG, (0.1, 0.2, 0.3), (3, 7, 14)):
        k = f"X|{sig}|{q:g}|{h}d"
        out[k] = one_crowd(ctx, k).reindex(days)
        print(f"   {k}", flush=True)
    return pd.DataFrame(out)


def method_of(label: str):
    kind, p = label.split()
    return (kind, float(p)) if kind == "fixed" else (kind, int(p))


def sleeve_of(t: np.ndarray, x: np.ndarray, label: str, tau: float) -> np.ndarray:
    """One sleeve rebuilt from its two books (for the cost check)."""
    m = method_of(label)
    Ls = [m[1]] if m[0] == "invvol" else []
    vt = {L: trailing_vol(t[:, None], L)[:, 0] for L in Ls}
    vx = {L: trailing_vol(x[:, None], L)[:, 0] for L in Ls}
    return scale(mix(t, x, m, vt, vx), (tau,))[:, 0]


# ── the sleeve: weights and scale from past days only ──────────────────────────────────────────────────────────
def trailing_vol(R: np.ndarray, L: int, minp: int = 30) -> np.ndarray:
    """Annual volatility over the previous L days (today excluded), columns independent."""
    v = pd.DataFrame(R).rolling(L, min_periods=minp).std().shift(1).to_numpy() * np.sqrt(365)
    return v


def mix(t: np.ndarray, x: np.ndarray, method, vt: dict, vx: dict) -> np.ndarray:
    """Daily sleeve return before scaling: crowd capital share w_t, trend 1 - w_t. Days a book has no return yet
    count as 0 for it (the other carries the sleeve)."""
    kind, p = method
    if kind == "fixed":
        w = np.full(len(t), p)
    else:
        st, sx = vt[p], vx[p]
        with np.errstate(divide="ignore", invalid="ignore"):
            w = (1 / sx) / (1 / sx + 1 / st)
        w = np.where(np.isfinite(w), w, 0.5)
    has_t, has_x = np.isfinite(t), np.isfinite(x)
    w = np.where(has_x & ~has_t, 1.0, np.where(has_t & ~has_x, 0.0, w))
    return np.where(has_t, t, 0.0) * (1 - w) + np.where(has_x, x, 0.0) * w


def scale_k(raw: np.ndarray, tau: float, kmax: float = KMAX) -> tuple[np.ndarray, np.ndarray]:
    """The sleeve at one volatility target: k = tau / its own last-60-day volatility (at most kmax), paying SCALE_BP on
    each change of k. Returns (scaled returns, k)."""
    v = trailing_vol(raw[:, None], VOL_L)[:, 0]
    k = np.where(np.isfinite(v) & (v > 0), np.minimum(tau / np.where(v > 0, v, 1.0), kmax), 0.0)
    dk = np.abs(np.diff(k, prepend=0.0))
    return k * raw - dk * SCALE_BP / 1e4, k


def scale(raw: np.ndarray, targets, kmax: float = KMAX) -> np.ndarray:
    """The sleeve at each volatility target (days x targets)."""
    return np.column_stack([scale_k(raw, tau, kmax)[0] for tau in targets])


def risk_parity(R: np.ndarray, L: int = 120) -> tuple[np.ndarray, np.ndarray]:
    """Books (columns) on equal risk: weight ~ 1 / the book's volatility over the previous L days, among the books
    with a return that day; a book without a volatility yet takes the average of the others' (all equal if none has
    one). Returns (the mixed daily return, the weights)."""
    has = np.isfinite(R)
    v = trailing_vol(R, L)
    inv = np.where(np.isfinite(v) & (v > 0), 1 / np.where(v > 0, v, 1.0), np.nan)
    with np.errstate(all="ignore"), __import__("warnings").catch_warnings():
        __import__("warnings").simplefilter("ignore", RuntimeWarning)
        rowmean = np.nanmean(np.where(has, inv, np.nan), axis=1)
    inv = np.where(np.isnan(inv), rowmean[:, None], inv)
    inv = np.where(np.isnan(inv), 1.0, inv)
    inv = np.where(has, inv, 0.0)
    tot = inv.sum(axis=1, keepdims=True)
    w = np.divide(inv, tot, out=np.zeros_like(inv), where=tot > 0)
    return (w * np.where(has, R, 0.0)).sum(axis=1), w


def period_stats(R: np.ndarray) -> dict[str, np.ndarray]:
    """Columns of daily returns -> compounded %/yr, vol %/yr, Sharpe, max drawdown %."""
    n = R.shape[0]
    eq = np.cumprod(1 + R, axis=0)
    yrs = n / 365
    cagr = 100 * (np.clip(eq[-1], 1e-12, None) ** (1 / yrs) - 1)
    sd = R.std(axis=0, ddof=1)
    sharpe = np.where(sd > 0, R.mean(axis=0) / np.where(sd > 0, sd, 1) * np.sqrt(365), np.nan)
    dd = 100 * (eq / np.maximum.accumulate(eq, axis=0) - 1).min(axis=0)
    return {"%/yr": cagr, "vol%": 100 * sd * np.sqrt(365), "sharpe": sharpe, "maxDD%": dd}


# ── run ─────────────────────────────────────────────────────────────────────────────────────────────────────────
def boot_cagr(r: np.ndarray, block: int = 20, reps: int = 1000, seed: int = 3) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = len(r)
    out = np.empty(reps)
    for i in range(reps):
        st = rng.integers(0, n, int(np.ceil(n / block)))
        ix = ((st[:, None] + np.arange(block)[None, :]) % n).ravel()[:n]
        out[i] = 100 * (np.prod(1 + r[ix]) ** (365 / n) - 1)
    return out


def walk_forward(Sub: np.ndarray, days: pd.DatetimeIndex, qstarts, first_ok: int, lookback: int = 730,
                 top: int = 20) -> tuple[np.ndarray, np.ndarray, list]:
    """Columns of daily returns; at each quarter start, rank them by Sharpe over the previous `lookback` days (never
    before first_ok, never the day itself) and hold the best one, or the average of the `top` best, to the next start."""
    z = np.zeros(Sub.shape[1])
    csum = np.vstack([z, np.cumsum(Sub, axis=0)])
    csq = np.vstack([z, np.cumsum(Sub ** 2, axis=0)])
    r1, rt = np.zeros(len(days)), np.zeros(len(days))
    chosen = []
    for qi, q0 in enumerate(qstarts):
        i0 = days.get_indexer([q0])[0]
        i1 = days.get_indexer([qstarts[qi + 1]])[0] if qi + 1 < len(qstarts) else len(days)
        lb = max(first_ok, i0 - lookback)
        n_ = max(i0 - lb, 1)
        m_ = (csum[i0] - csum[lb]) / n_
        v_ = (csq[i0] - csq[lb]) / n_ - m_ ** 2
        srs = np.where(v_ > 1e-14, m_ / np.sqrt(np.maximum(v_, 1e-18)), -np.inf)
        order = np.argsort(-srs, kind="stable")
        r1[i0:i1] = Sub[i0:i1, order[0]]
        rt[i0:i1] = Sub[i0:i1, order[:top]].mean(axis=1)
        chosen.append((int(order[0]), float(srs[order[0]] * np.sqrt(365))))
    return r1, rt, chosen


def cmd_run(a) -> int:
    cl._fmt()
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    days = pd.date_range(a.dev_from, a.to, freq="D")
    d0 = pd.Timestamp(a.dev_from) + pd.Timedelta(days=a.warmup)
    dev = (days >= d0) & (days <= pd.Timestamp(a.dev_to))
    hol = (days >= pd.Timestamp(a.hold_from)) & (days <= pd.Timestamp(a.to))
    DV, HO = f"{d0:%Y-%m-%d}..{a.dev_to}", f"{a.hold_from}..{a.to}"
    print(f"PORTLAB  chosen on {DV} (\"dev\"; the books start {a.dev_from}, the first {a.warmup} days warm up the "
          f"volatility estimates), read on {HO} (\"held out\"). Carry is a constant; trend and crowd are backtests "
          f"after costs and funding. Building the books ...", flush=True)
    tctx = trend_ctx(a)
    T = trend_books(tctx, days)
    print(f"   {T.shape[1]} trend books ({time.time() - t0:,.0f} s)", flush=True)
    xctx = crowd_ctx(a)
    X = crowd_books(xctx, days)
    print(f"   {X.shape[1]} crowd books ({time.time() - t0:,.0f} s)", flush=True)
    T.to_csv(out / "books_trend.csv")
    X.to_csv(out / "books_crowd.csv")

    print(f"\n1. the books alone (trend at 20% vol; crowd as traded, 1x gross)")
    rows = []
    for name, s in list(T.items()) + list(X.items()):
        r = np.nan_to_num(s.to_numpy())
        d_, h_ = period_stats(r[dev][:, None]), period_stats(r[hol][:, None])
        rows.append({"book": name, "sharpe dev": d_["sharpe"][0], "sharpe held out": h_["sharpe"][0],
                     "%/yr dev": d_["%/yr"][0], "%/yr held out": h_["%/yr"][0], "vol% held out": h_["vol%"][0],
                     "maxDD% held out": h_["maxDD%"][0]})
    print(pd.DataFrame(rows).to_string(index=False))
    C = pd.concat([T, X], axis=1)[hol].corr()
    tc = C.loc[T.columns, X.columns].to_numpy()
    print(f"\n   correlation trend x crowd held out: median {np.nanmedian(tc):.2f}, range {np.nanmin(tc):.2f} .. "
          f"{np.nanmax(tc):.2f}")

    # every sleeve: trend i x crowd j x mix x volatility target
    Tn, Xn = T.to_numpy(), X.to_numpy()
    Ls = sorted({p for k, p in METHODS if k == "invvol"})
    vT = {L: trailing_vol(Tn, L) for L in Ls}
    vX = {L: trailing_vol(Xn, L) for L in Ls}
    keys, sleeves = [], []
    for i, j in itertools.product(range(Tn.shape[1]), range(Xn.shape[1])):
        for m in METHODS:
            raw = mix(Tn[:, i], Xn[:, j], m, {L: vT[L][:, i] for L in Ls}, {L: vX[L][:, j] for L in Ls})
            sc = scale(raw, TARGETS)
            for ti, tau in enumerate(TARGETS):
                keys.append((T.columns[i], X.columns[j], f"{m[0]} {m[1]}", tau))
                sleeves.append(sc[:, ti].astype(np.float32))
    S = np.column_stack(sleeves)
    del sleeves
    K = pd.DataFrame(keys, columns=["trend", "crowd", "mix", "vol target"])
    print(f"\n   {S.shape[1]:,} sleeves built ({time.time() - t0:,.0f} s)", flush=True)

    # every portfolio: carry rate x carry share x sleeve, on both periods
    parts = []
    Sd, Sh = S[dev].astype(np.float64), S[hol].astype(np.float64)
    for c, sh in itertools.product(CARRY_CONST, CARRY_SHARE):
        if sh == 0 and c != CARRY_CONST[0]:
            continue                                      # no carry: the rate does not matter, count it once
        cd = (1 + c / 100) ** (1 / 365) - 1
        cols = {"carry %": np.full(S.shape[1], c if sh > 0 else 0.0), "carry share": np.full(S.shape[1], sh),
                "sleeve": np.arange(S.shape[1])}
        for lab, M in (("dev", Sd), ("held out", Sh)):
            acc = {k: [] for k in ("%/yr", "vol%", "sharpe", "maxDD%")}
            for c0 in range(0, M.shape[1], 4000):
                st = period_stats(sh * cd + (1 - sh) * M[:, c0:c0 + 4000])
                for k in acc:
                    acc[k].append(st[k])
            for k in acc:
                cols[f"{k} {lab}"] = np.concatenate(acc[k])
        parts.append(pd.DataFrame(cols))
        print(f"   carry {c:g}%/yr on {sh:g} of capital ({time.time() - t0:,.0f} s)", flush=True)
    del Sd, Sh
    W = pd.concat(parts, ignore_index=True).join(K, on="sleeve")
    W.to_csv(out / "portfolios.csv.gz", index=False)
    print(f"\n2. {len(W):,} portfolios: {len(CARRY_CONST)} carry rates x {len(CARRY_SHARE)} carry shares x "
          f"{S.shape[1]:,} sleeves ({T.shape[1]} trend x {X.shape[1]} crowd x {len(METHODS)} mixes x {len(TARGETS)} "
          f"volatility targets). The average at each level of each choice, over all the other choices:")
    for col in ("vol target", "carry share", "mix", "trend", "crowd", "carry %"):
        G = W.groupby(col)[["sharpe dev", "sharpe held out", "%/yr dev", "%/yr held out", "maxDD% held out"]].mean()
        print(f"\n   {col}")
        print(G.to_string())

    print(f"\n3. aiming at a yearly return, chosen on dev only: of the portfolios that made between the target and 1.25 x "
          f"the target on dev (so as not to buy more risk than the target needs), the one with the smallest dev "
          f"drawdown, and how the 50 best by that rule did held out")
    show = ["carry %", "carry share", "trend", "crowd", "mix", "vol target", "%/yr dev", "maxDD% dev", "%/yr held out",
            "maxDD% held out", "sharpe held out"]
    picks = {}
    for tgt in (20, 30, 40, 50, 60):
        ok = W[(W["%/yr dev"] >= tgt) & (W["%/yr dev"] <= 1.25 * tgt)].sort_values("maxDD% dev", ascending=False)
        if ok.empty:
            print(f"\n   {tgt}%/yr: no portfolio made {tgt} to {1.25 * tgt:g}% on dev")
            continue
        top = ok.head(50)
        picks[tgt] = ok.iloc[0]
        print(f"\n   {tgt}%/yr: {len(ok):,} of {len(W):,} made {tgt} to {1.25 * tgt:g}% on dev. The pick:")
        print(ok.head(1)[show].to_string(index=False))
        print(f"   the 50 best, held out: median {top['%/yr held out'].median():.1f}%/yr (worst "
              f"{top['%/yr held out'].min():.1f}, best {top['%/yr held out'].max():.1f}), median drawdown "
              f"{top['maxDD% held out'].median():.1f}%; {100 * (top['%/yr held out'] >= tgt).mean():.0f}% of them made "
              f"the target again")

    print(f"\n   the same rule the other way round (chosen on the held-out period, read on dev): if the choices that "
          f"win one period also win the other, the grid is finding something; if not, it is fitting noise")
    for tgt in (30, 40, 50):
        ok = W[(W["%/yr held out"] >= tgt) & (W["%/yr held out"] <= 1.25 * tgt)].sort_values("maxDD% held out",
                                                                                              ascending=False)
        if ok.empty:
            print(f"   {tgt}%/yr: none made it held out")
            continue
        top = ok.head(50)
        p0 = ok.iloc[0]
        print(f"   {tgt}%/yr: pick {p0.trend}, {p0.crowd}, {p0.mix}, vol {p0['vol target']:g}, carry "
              f"{p0['carry share']:g}: dev {p0['%/yr dev']:.1f}%/yr, drawdown {p0['maxDD% dev']:.1f}%; the 50 best on "
              f"dev: median {top['%/yr dev'].median():.1f}%/yr, {100 * (top['%/yr dev'] >= tgt).mean():.0f}% made it")

    print(f"\n4. the best dev Sharpe at each volatility target and carry share (carry 12%), read held out")
    fr = []
    for tau in TARGETS:
        for sh in CARRY_SHARE:
            g = W[(W["vol target"] == tau) & (W["carry share"] == sh) & ((W["carry %"] == 12.0) | (sh == 0))]
            if g.empty:
                continue
            b = g.loc[g["sharpe dev"].idxmax()]
            fr.append({"vol target": tau, "carry share": sh, "%/yr dev": b["%/yr dev"], "maxDD% dev": b["maxDD% dev"],
                       "%/yr held out": b["%/yr held out"], "maxDD% held out": b["maxDD% held out"],
                       "sharpe held out": b["sharpe held out"], "trend": b.trend, "crowd": b.crowd, "mix": b.mix})
    print(pd.DataFrame(fr).to_string(index=False))

    print(f"\n5. walk-forward, no hindsight at all: at the start of each quarter of the held-out period, the sleeve(s) "
          f"with the best Sharpe over the previous two years (dev days included) are held for that quarter; carry "
          f"12%/yr on its share. 'best 1' holds the single best sleeve, 'top 20' the average of the 20 best.")
    hs = pd.Timestamp(a.hold_from)
    qstarts = [hs] + [q for q in pd.date_range(hs, a.to, freq="QS") if q > hs]
    first_ok = int(np.argmax(days >= d0))
    kt = K["vol target"].to_numpy()
    cd12 = (1 + 12 / 100) ** (1 / 365) - 1
    wf_rows, wf_series, wf_used = [], {}, []
    for tau in TARGETS:
        cols = np.flatnonzero(kt == tau)
        r1, r20, ch = walk_forward(S[:, cols].astype(np.float64), days, qstarts, first_ok)
        for q0, (b, sr) in zip(qstarts, ch):
            k0 = keys[cols[b]]
            wf_used.append({"vol target": tau, "quarter": f"{q0:%Y-%m}", "trend": k0[0], "crowd": k0[1], "mix": k0[2],
                            "its past Sharpe": sr})
        for how, r_ in (("best 1", r1), ("top 20", r20)):
            for sh in CARRY_SHARE:
                rr = (sh * cd12 + (1 - sh) * r_)[hol]
                st = period_stats(rr[:, None])
                wf_rows.append({"vol target": tau, "sleeves": how, "carry share": sh, "%/yr held out": st["%/yr"][0],
                                "vol%": st["vol%"][0], "sharpe": st["sharpe"][0], "maxDD%": st["maxDD%"][0]})
                wf_series[f"tau{tau:g}|{how}|cs{sh:g}"] = pd.Series(rr, index=days[hol])
    WF = pd.DataFrame(wf_rows)
    print(WF.to_string(index=False))
    pd.DataFrame(wf_series).to_csv(out / "walkforward.csv")
    U = pd.DataFrame(wf_used)
    U.to_csv(out / "walkforward_choices.csv", index=False)
    print(f"\n   what the walk-forward held (best 1), at 20% volatility:")
    print(U[U["vol target"] == 0.20].to_string(index=False))
    print(f"\n   the walk-forward rows that made each target held out, the smallest drawdown first:")
    for tgt in (30, 40, 50):
        g = WF[WF["%/yr held out"] >= tgt].sort_values("maxDD%", ascending=False).head(3)
        print(f"   {tgt}%/yr: " + ("none" if g.empty else "; ".join(
            f"vol {r['vol target']:g}, {r['sleeves']}, carry {r['carry share']:g}: {r['%/yr held out']:.1f}%/yr, "
            f"drawdown {r['maxDD%']:.1f}%" for _, r in g.iterrows())))

    print(f"\n6. the picks of section 3, held out: a block bootstrap of the yearly return (20-day blocks, 1000 draws); "
          f"with the real carry replay instead of the constant; with double costs (trend 10 bp a side, crowd 18 bp a "
          f"round trip); and the sleeve's scale (x its books)")
    tr, cr = cl.our_books(a)
    for tgt, p in picks.items():
        idx = int(p.sleeve)
        sh, cc = float(p["carry share"]), float(p["carry %"])
        cd = (1 + cc / 100) ** (1 / 365) - 1
        rr = (sh * cd + (1 - sh) * S[:, idx].astype(np.float64))[hol]
        bs = boot_cagr(rr)
        line = (f"   {tgt}%/yr pick: held out {period_stats(rr[:, None])['%/yr'][0]:.1f}%/yr; bootstrap 5th "
                f"{np.percentile(bs, 5):.1f}, median {np.median(bs):.1f}, 95th {np.percentile(bs, 95):.1f}")
        if cr is not None and sh > 0:
            J = pd.concat({"c": cr, "s": pd.Series(S[:, idx].astype(np.float64), index=days)}, axis=1,
                          sort=True).dropna()
            J = J[J.index >= pd.Timestamp(a.hold_from)]
            if len(J) > 60:
                st2 = period_stats((sh * J.c + (1 - sh) * J.s).to_numpy()[:, None])
                st3 = period_stats((sh * cd + (1 - sh) * J.s).to_numpy()[:, None])
                line += (f"\n      real carry {J.index[0]:%Y-%m-%d}..{J.index[-1]:%Y-%m-%d}: {st2['%/yr'][0]:.1f}%/yr, "
                         f"drawdown {st2['maxDD%'][0]:.1f}% (constant over the same days: {st3['%/yr'][0]:.1f}%/yr)")
        t2 = one_trend(tctx, p.trend, cost_bp=10.0).reindex(days).to_numpy()
        x2 = one_crowd(xctx, p.crowd, cost_bp=18.0).reindex(days).to_numpy()
        s2 = sleeve_of(t2, x2, p.mix, float(p["vol target"]))
        r2 = (sh * cd + (1 - sh) * s2)[hol]
        st4 = period_stats(r2[:, None])
        line += f"\n      double costs: {st4['%/yr'][0]:.1f}%/yr, drawdown {st4['maxDD%'][0]:.1f}%"
        m = method_of(p.mix)
        tt, xx = T[p.trend].to_numpy(), X[p.crowd].to_numpy()
        Ls2 = [m[1]] if m[0] == "invvol" else []
        raw = mix(tt, xx, m, {L: trailing_vol(tt[:, None], L)[:, 0] for L in Ls2},
                  {L: trailing_vol(xx[:, None], L)[:, 0] for L in Ls2})
        v = trailing_vol(raw[:, None], VOL_L)[:, 0]
        k = np.where(np.isfinite(v) & (v > 0), np.minimum(float(p["vol target"]) / v, KMAX), 0.0)[hol]
        line += (f"\n      sleeve scale held out: median {np.median(k):.2f}x, 95th {np.percentile(k, 95):.2f}x, at the "
                 f"cap {100 * (k >= KMAX - 1e-9).mean():.0f}% of days (the trend book itself runs up to 4x gross at "
                 f"20% vol; the crowd book is 1x)")
        print(line)
    print(f"\n   done in {time.time() - t0:,.0f} s; tables in {out}")
    return 0


# ── wide: more books, more coins, more risk ────────────────────────────────────────────────────────────────────
WIDE_TARGETS = (0.2, 0.3, 0.4, 0.5, 0.6, 0.8)
WIDE_SHARES = (0.0, 0.2, 0.4)
WIDE_CAPS = (0.25e6, 1e6, 3e6, 10e6)
WIDE_Y = 0.5


def trend_rg(D: dict, rebal: int, cost_bp: float = 5.0) -> tuple[pd.Series, pd.Series]:
    """The trend book (breakout + EMA, half-size shorts, 20% vol, BTC regime) and its gross held over each day."""
    R = tl.run_trend(D, [0], 0.20, "ls50", cost_bp, 4.0, 0.5, fast=20, regime=True, rebal=rebal,
                     ensemble=TREND_SIG["brk+ema"], phase="all" if rebal > 1 else "start")
    ret, g = R["ret"].copy(), R["gross"].shift(1)
    ret.index = pd.DatetimeIndex(ret.index).normalize()
    g.index = pd.DatetimeIndex(g.index).normalize()
    return ret, g.reindex(ret.index)


def impact_load(held: np.ndarray, sig_p: np.ndarray, vol_p: np.ndarray, Y: float = WIDE_Y) -> np.ndarray:
    """Square-root impact of a book's daily trades, per sqrt($) of the book's capital: impact as a share of the book
    on day t = A_t x sqrt(the book's capital $). (Y x daily vol x sqrt(trade $ / daily volume $) x trade, summed.)"""
    trade = np.abs(np.diff(held, axis=0, prepend=held[:1]))
    with np.errstate(invalid="ignore", divide="ignore"):
        a = Y * sig_p * trade ** 1.5 / np.sqrt(np.where(vol_p > 0, vol_p, np.nan))
    return np.nansum(np.where(trade > 0, a, 0.0), axis=1)


def wide_books(a, days: pd.DatetimeIndex, d0: pd.Timestamp) -> dict:
    """Families of books, each with its variants: name -> {"ret": DataFrame, "gross": DataFrame, "A": DataFrame or
    None, "note": str}."""
    fams = {}
    t0 = time.time()
    root_t = Path(a.trend_data).expanduser()
    have = sorted(p.name.split("_perp1h")[0] for p in root_t.glob("*_perp1h.csv.gz"))
    not_btc = set(tl.MAJORS.split(",")) - {"BTC"}
    for fname, syms in (("trend majors", tl.MAJORS.split(",")), ("trend alts", [b for b in have if b not in not_btc])):
        D = tl.load_daily(root_t, syms, min_days=365, kind="perp")
        rets, gros = {}, {}
        for rb in (1, 3, 7):
            r, g = trend_rg(D, rb)
            rets[f"{rb}d"], gros[f"{rb}d"] = r.reindex(days), g.reindex(days)
        fams[fname] = {"ret": pd.DataFrame(rets), "gross": pd.DataFrame(gros), "A": None,
                       "note": f"{D['P'].shape[1]} coins, trading every 1, 3 or 7 days"}
        print(f"   {fname}: {D['P'].shape[1]} coins ({time.time() - t0:,.0f} s)", flush=True)

    cs = cl.load_strategy(a.strategy)
    root = Path(a.data).expanduser()
    P = cl.load_panel(cs, root, a.dev_from, a.to, 1, Path(a.cache).expanduser(), False)
    start = P.dates.index(a.dev_from)
    un, uw = cl.universe(P.close, P.qvol, a.top), cl.universe(P.close, P.qvol, a.top_wide)
    inus = {"n": un, "w": uw, "m": uw & ~un}
    lst = cl.listing_dates(root, P.syms)
    dd = np.array(P.dates, dtype="datetime64[D]")
    lt = np.array([np.datetime64(lst[x].date(), "D") if pd.notna(lst[x]) else np.datetime64("1990-01-01", "D")
                   for x in P.syms])
    ages = (dd[:, None] - lt[None, :]).astype(float)
    lr = np.log(P.close / np.vstack([np.full((1, P.close.shape[1]), np.nan), P.close[:-1]]))
    sig = pd.DataFrame(lr).rolling(30, min_periods=20).std().to_numpy()
    vol = cl.trailing_mean(P.qvol, 30)
    sig_p = np.vstack([np.full((1, sig.shape[1]), np.nan), sig[:-1]])
    vol_p = np.vstack([np.full((1, vol.shape[1]), np.nan), vol[:-1]])
    idx = pd.DatetimeIndex(P.dates[start:]).normalize()
    specs = [(f"crowd top {a.top}", "n", ("crowd", "crowd + smart")),
             (f"crowd top {a.top_wide}", "w", ("crowd", "crowd + smart")),
             (f"crowd {a.top + 1}-{a.top_wide}", "m", ("crowd", "crowd + smart")),
             (f"listing age, trimmed at {a.age_cap:g}x", "n", ("listing age",))]
    sigs = {}
    for tag in sorted({t for _, t, _ in specs}):
        with __import__("warnings").catch_warnings():
            __import__("warnings").simplefilter("ignore", RuntimeWarning)
            S = nl.build_signals(P, inus[tag], ages)
        sigs[tag] = {k: S[k][1] for k in ("crowd", "crowd + smart", "listing age")}
    dev_m = (idx >= d0) & (idx <= pd.Timestamp(a.dev_to))
    for fname, tag, sl in specs:
        inu = inus[tag]
        if inu[start:].sum() == 0:
            print(f"   {fname}: no coins, left out", flush=True)
            continue
        n_coins = int(np.median(inu[start:].sum(axis=1)))
        n_read = int(np.median((inu & np.isfinite(sigs[tag]["crowd"]))[start:].sum(axis=1)))
        if not fname.startswith("listing age") and n_read < a.min_coverage * n_coins:
            print(f"   {fname}: LEFT OUT -- only {n_read} of its {n_coins} coins have a long/short reading on a median "
                  f"day. The metrics data covers too few of these coins, and which ones it covers may depend on "
                  f"later volume (a look into the future); download the metrics for every coin in the universe first",
                  flush=True)
            continue
        kw = {"cap": a.age_cap} if fname.startswith("listing age") else {}
        rets, gros, As, notes = {}, {}, {}, []
        for sn in sl:
            x = sigs[tag][sn]
            b = cl.book_bh(P, x, start, inu, hold=7, q=0.2, cost_bp=9.0, **kw)["net"]
            sr = cl.stats(pd.Series(b.to_numpy()[dev_m], index=idx[dev_m])).get("sharpe", 0.0)
            if sr < 0:
                x = -x
                notes.append(f"{sn} turned round")
            for q, h in itertools.product((0.1, 0.2), (7, 14)):
                R = cl.book_bh(P, x, start, inu, hold=h, q=q, cost_bp=9.0, **kw)
                k = f"{sn}|{q:g}|{h}d"
                rets[k] = pd.Series(R["net"].to_numpy(), index=idx).reindex(days)
                gros[k] = pd.Series(np.abs(R["expo"]).sum(axis=1)[start:], index=idx).reindex(days)
                held = cl.holdings(x, inu, start, h, q)[0]
                As[k] = pd.Series(impact_load(held, sig_p, vol_p)[start:], index=idx).reindex(days)
        if all(np.nanstd(v.to_numpy()) == 0 for v in rets.values()):
            print(f"   {fname}: never traded (no spread in the signal), left out", flush=True)
            continue
        fams[fname] = {"ret": pd.DataFrame(rets), "gross": pd.DataFrame(gros), "A": pd.DataFrame(As),
                       "note": f"{n_coins} coins in the universe, {n_read} with a reading on a median day; "
                               f"{', '.join(sl)}; 10 or 20% a side; held 7 or 14 days"
                               + (f"; a position that drifts past {a.age_cap:g}x its size is trimmed back" if kw else "")
                               + (f"; {', '.join(notes)} (dev)" if notes else "")}
        print(f"   {fname}: {n_coins} coins ({time.time() - t0:,.0f} s)", flush=True)
    return fams


def by_year(r: pd.Series) -> dict:
    g = (1 + r).groupby(r.index.year).prod() - 1
    return {f"{y}": 100 * v for y, v in g.items()}


def worst_month(r: pd.Series) -> float:
    return 100 * ((1 + r).groupby(r.index.to_period("M")).prod() - 1).min()


def cmd_wide(a) -> int:
    cl._fmt()
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    days = pd.date_range(a.dev_from, a.to, freq="D")
    d0 = pd.Timestamp(a.dev_from) + pd.Timedelta(days=a.warmup)
    dev = (days >= d0) & (days <= pd.Timestamp(a.dev_to))
    hol = (days >= pd.Timestamp(a.hold_from)) & (days <= pd.Timestamp(a.to))
    print(f"WIDE  more books, more coins, more risk. Chosen on {d0:%Y-%m-%d}..{a.dev_to} (dev), read on "
          f"{a.hold_from}..{a.to} (held out). Books on equal risk (1 / volatility over 120 days), the mix scaled to a "
          f"volatility target on its last 60 days, at most {a.kmax:g}x; carry 12%/yr on its share. Building ...",
          flush=True)
    fams = wide_books(a, days, d0)
    names = list(fams)

    print(f"\n1. every book (net of costs and funding; trend at 20% vol, crowd-type books as traded at 1x gross)")
    rows = []
    for fn in names:
        for k, sr in fams[fn]["ret"].items():
            r = np.nan_to_num(sr.to_numpy())
            d_, h_ = period_stats(r[dev][:, None]), period_stats(r[hol][:, None])
            rows.append({"family": fn, "book": k, "sharpe dev": d_["sharpe"][0], "sharpe held out": h_["sharpe"][0],
                         "%/yr dev": d_["%/yr"][0], "%/yr held out": h_["%/yr"][0], "vol% held out": h_["vol%"][0],
                         "maxDD% held out": h_["maxDD%"][0]})
    B = pd.DataFrame(rows)
    print(B.to_string(index=False))
    for fn in names:
        print(f"   {fn}: {fams[fn]['note']}")

    # each family as one book: all its variants averaged ("all"), or the one with the best dev Sharpe ("pick")
    FB = {"all": {}, "pick": {}}
    FG = {"all": {}, "pick": {}}
    FA = {"all": {}, "pick": {}}
    for fn in names:
        R, G = fams[fn]["ret"], fams[fn]["gross"]
        FB["all"][fn], FG["all"][fn] = R.mean(axis=1), G.mean(axis=1)
        sub = B[B.family == fn]
        best = sub.loc[sub["sharpe dev"].fillna(-np.inf).idxmax(), "book"]
        FB["pick"][fn], FG["pick"][fn] = R[best], G[best]
        if fams[fn]["A"] is not None:
            # the average of the variants' loads is an upper bound on the averaged book's (square root is concave in
            # size, and trades that net between variants only lower it)
            FA["all"][fn] = fams[fn]["A"].mean(axis=1)
            FA["pick"][fn] = fams[fn]["A"][best]
        fams[fn]["pick"] = best
    print(f"\n2. each family as one book: 'all' = its variants averaged (no choice), 'pick' = the variant with the best "
          f"dev Sharpe")
    rows = []
    for mode in ("all", "pick"):
        for fn in names:
            r = np.nan_to_num(FB[mode][fn].to_numpy())
            d_, h_ = period_stats(r[dev][:, None]), period_stats(r[hol][:, None])
            rows.append({"mode": mode, "family": fn, "variant": fams[fn]["pick"] if mode == "pick" else "all",
                         "sharpe dev": d_["sharpe"][0], "sharpe held out": h_["sharpe"][0],
                         "%/yr held out": h_["%/yr"][0], "vol% held out": h_["vol%"][0],
                         "maxDD% held out": h_["maxDD%"][0]})
    print(pd.DataFrame(rows).to_string(index=False))
    C = pd.DataFrame(FB["all"])[hol].corr()
    print("\n   correlation of the families ('all'), held out:")
    print(C.to_string())

    # every subset of families on equal risk, at every volatility target
    nf = len(names)
    subsets = [tuple(i for i in range(nf) if m >> i & 1) for m in range(1, 2 ** nf)]
    keys, cols = [], []
    for mode in ("all", "pick"):
        M = np.column_stack([FB[mode][fn].to_numpy() for fn in names])
        for ss in subsets:
            raw, _ = risk_parity(M[:, ss])
            for tau in WIDE_TARGETS:
                keys.append((mode, ss, tau))
                cols.append(scale_k(raw, tau, a.kmax)[0])
    S = np.column_stack(cols)
    del cols
    cd = (1 + 12 / 100) ** (1 / 365) - 1
    rows = []
    for j, (mode, ss, tau) in enumerate(keys):
        for sh in WIDE_SHARES:
            r = sh * cd + (1 - sh) * S[:, j]
            d_, h_ = period_stats(r[dev][:, None]), period_stats(r[hol][:, None])
            rows.append({"mode": mode, "books": " + ".join(names[i] for i in ss), "n": len(ss), "vol target": tau,
                         "carry share": sh, "j": j, "sharpe dev": d_["sharpe"][0], "sharpe held out": h_["sharpe"][0],
                         "%/yr dev": d_["%/yr"][0], "%/yr held out": h_["%/yr"][0], "vol% held out": h_["vol%"][0],
                         "maxDD% dev": d_["maxDD%"][0], "maxDD% held out": h_["maxDD%"][0]})
    W = pd.DataFrame(rows)
    W.to_csv(out / "wide_portfolios.csv", index=False)

    print(f"\n3. does adding books raise the Sharpe? Every subset of the {nf} families on equal risk (vol target 40%, no "
          f"carry). Average by the number of books:")
    base = W[(W["vol target"] == 0.4) & (W["carry share"] == 0)]
    print(base.groupby(["mode", "n"])[["sharpe dev", "sharpe held out", "%/yr held out", "maxDD% held out"]]
          .mean().to_string())
    print("\n   the 12 subsets with the best dev Sharpe ('all' variants), and how they did held out:")
    show = ["books", "sharpe dev", "sharpe held out", "%/yr held out", "vol% held out", "maxDD% held out"]
    ba = base[base["mode"] == "all"].sort_values("sharpe dev", ascending=False)
    print(ba.head(12)[show].to_string(index=False))
    old = base[(base["mode"] == "all") & (base.books == f"trend majors + crowd top {a.top}")]
    print(base[base["mode"] == "all"].sort_values("sharpe held out", ascending=False)[show].to_string(index=False)
          if len(subsets) <= 15 else "")
    if len(old):
        print(f"\n   for reference, the two books of the last run (trend majors + crowd top {a.top}): held out Sharpe "
              f"{old['sharpe held out'].iloc[0]:.2f}")

    # the portfolios to read in full
    full = len(subsets) - 1                               # all families
    nt = len(WIDE_TARGETS)
    bp = base[base["mode"] == "pick"].sort_values("sharpe dev", ascending=False)
    best_all = (int(ba.iloc[0]["j"]) // nt) % len(subsets)
    best_pick = (int(bp.iloc[0]["j"]) // nt) % len(subsets)
    choices = {"A  every family, all variants (nothing chosen)": ("all", full),
               "B  the subset with the best dev Sharpe, all variants": ("all", best_all),
               "C  the subset with the best dev Sharpe, picked variants": ("pick", best_pick)}
    qstarts = [pd.Timestamp(a.hold_from)] + [q for q in pd.date_range(a.hold_from, a.to, freq="QS")
                                              if q > pd.Timestamp(a.hold_from)]
    first_ok = int(np.argmax(days >= d0))
    series = {}
    print(f"\n4. what each portfolio made held out at each volatility target and carry share (D = walk-forward: each "
          f"quarter the 5 subsets with the best Sharpe over the previous two years, averaged)")
    reach = []
    for label in list(choices) + ["D  walk-forward over the subsets"]:
        rows = []
        for ti, tau in enumerate(WIDE_TARGETS):
            if label.startswith("D"):
                jj = [j for j, kk in enumerate(keys) if kk[0] == "all" and kk[2] == tau]
                _, sl, _ = walk_forward(S[:, jj], days, qstarts, first_ok, top=5)
                books = "changes each quarter"
            else:
                mode, si = choices[label]
                j = keys.index((mode, subsets[si], tau))
                sl = S[:, j]
                books = " + ".join(names[i] for i in subsets[si])
            for sh in WIDE_SHARES:
                r = pd.Series(sh * cd + (1 - sh) * sl, index=days)
                h = r[hol]
                st = period_stats(h.to_numpy()[:, None])
                row = {"vol target": tau, "carry": sh, "%/yr": st["%/yr"][0], "vol%": st["vol%"][0],
                       "sharpe": st["sharpe"][0], "maxDD%": st["maxDD%"][0], "worst month%": worst_month(h)}
                row.update(by_year(r[(days >= d0)]))
                rows.append(row)
                series[f"{label[:1]}|{tau:g}|{sh:g}"] = r
                reach.append({"portfolio": label[:1], "vol target": tau, "carry": sh, "%/yr": st["%/yr"][0],
                              "maxDD%": st["maxDD%"][0]})
        print(f"\n   {label}: {books}")
        print("   (years: dev and held out together, 2022 from the warm-up's end, the last year to the last day)")
        print(pd.DataFrame(rows).to_string(index=False))
    pd.DataFrame(series).to_csv(out / "wide_series.csv")
    RC = pd.DataFrame(reach)
    print("\n   the price of each target held out: the setting with the smallest drawdown that made it")
    for tgt in (40, 60, 70, 80, 90):
        parts = []
        for pn in "ABCD":
            g = RC[(RC.portfolio == pn) & (RC["%/yr"] >= tgt)].sort_values("maxDD%", ascending=False)
            parts.append(f"{pn}: " + ("not reached" if g.empty else
                                      f"vol {g.iloc[0]['vol target']:g}, carry {g.iloc[0]['carry']:g} -> "
                                      f"{g.iloc[0]['%/yr']:.0f}%/yr, drawdown {g.iloc[0]['maxDD%']:.0f}%"))
        print(f"   {tgt}%/yr  " + "; ".join(parts))

    print(f"\n5. leverage and capacity, held out, carry 20%: how far the mix is scaled (k), the gross of the risk books "
          f"(x capital; the carry legs come on top), and the yearly return after market impact (Y {WIDE_Y}, square "
          f"root of trade over the coin's daily volume) at each capital. Impact counted on the crowd-type books only; "
          f"the alt trend book's impact is not modelled.")
    for label in list(choices):
        mode, si = choices[label]
        ss = subsets[si]
        fsel = [names[i] for i in ss]
        M = np.column_stack([FB[mode][fn].to_numpy() for fn in fsel])
        Gm = np.column_stack([np.nan_to_num(FG[mode][fn].to_numpy()) for fn in fsel])
        Am = np.column_stack([np.nan_to_num(FA[mode][fn].to_numpy()) if fn in FA[mode] else np.zeros(len(days))
                              for fn in fsel])
        raw, w = risk_parity(M)
        rows = []
        sh = 0.2
        for tau in WIDE_TARGETS:
            sc, k = scale_k(raw, tau, a.kmax)
            port = sh * cd + (1 - sh) * sc
            share = (1 - sh) * k[:, None] * w                     # each book's capital, x the portfolio's
            gross = (share * Gm).sum(axis=1)[hol]
            row = {"vol target": tau, "k median": np.median(k[hol]), "k 95th": np.percentile(k[hol], 95),
                   "at cap %": 100 * (k[hol] >= a.kmax - 1e-9).mean(), "gross median": np.median(gross),
                   "gross 95th": np.percentile(gross, 95), "gross max": gross.max(),
                   "%/yr no impact": period_stats(port[hol][:, None])["%/yr"][0]}
            for cap in WIDE_CAPS:
                imp = (share * Am * np.sqrt(np.maximum(share, 0) * cap)).sum(axis=1)
                row[f"%/yr ${cap / 1e6:g}M"] = period_stats((port - imp)[hol][:, None])["%/yr"][0]
            rows.append(row)
        print(f"\n   {label}: {' + '.join(fsel)}")
        print(pd.DataFrame(rows).to_string(index=False))
    print(f"\n   done in {time.time() - t0:,.0f} s; tables in {out}")
    return 0


# ── selftest ───────────────────────────────────────────────────────────────────────────────────────────────────
def cmd_metrics_days(a) -> int:
    """The (symbol, day) pairs whose Binance metrics file the wide universe needs and the folder does not have yet,
    as a days file for marketlab's scripts/fetch_metrics.py. The universe on a day is the --top-wide coins by quote
    volume over the 30 days to that day (crowdlab.universe), so the list never depends on later data."""
    cs = cl.load_strategy(a.strategy)
    root = Path(a.data).expanduser()
    P = cl.load_panel(cs, root, a.dev_from, a.to, 1, Path(a.cache).expanduser(), False)
    uw = cl.universe(P.close, P.qvol, a.top_wide)
    i0 = P.dates.index(a.dev_from)
    need, have, syms_new = [], 0, set()
    for i in range(i0, len(P.dates)):
        d = P.dates[i]
        for j in np.flatnonzero(uw[i]):
            sym = P.syms[j]
            if (root / "um" / "metrics" / sym / f"{sym}-metrics-{d}.zip").exists():
                have += 1
            else:
                need.append((sym, d))
                if not (root / "um" / "metrics" / sym).is_dir():
                    syms_new.add(sym)
    out = Path(a.out_file).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = __import__("csv").writer(f)
        w.writerow(("symbol", "day"))
        w.writerows(need)
    sizes = [z.stat().st_size for z in itertools.islice((root / "um" / "metrics").glob("*/*-metrics-*.zip"), 500)]
    kb = np.mean(sizes) / 1024 if sizes else float("nan")
    print(f"METRICS DAYS  the {a.top_wide} most traded coins each day (30-day quote volume to that day), "
          f"{a.dev_from} .. {a.to}: {have + len(need):,} (coin, day) pairs; the folder has {have:,}, missing "
          f"{len(need):,} over {len({x for x, _ in need})} coins ({len(syms_new)} with no metrics at all yet). "
          f"At ~{kb:,.0f} KB a file that is ~{len(need) * kb / 1024 ** 2:,.1f} GB. Written to {out}")
    return 0


def cmd_selftest(a) -> int:
    oks = []
    rng = np.random.default_rng(4)
    n = 3000
    t = rng.normal(0, 0.02, n)              # 38% a year
    x = rng.normal(0, 0.01, n)              # 19% a year
    vt = {120: trailing_vol(t[:, None], 120)[:, 0]}
    vx = {120: trailing_vol(x[:, None], 120)[:, 0]}
    raw = mix(t, x, ("invvol", 120), vt, vx)
    w = (1 / vx[120]) / (1 / vx[120] + 1 / vt[120])
    oks.append((f"inverse volatility: crowd share {np.nanmean(w[200:]):.2f} when it is half as volatile (expect 0.67)",
                abs(np.nanmean(w[200:]) - 2 / 3) < 0.03))
    sc = scale(raw, (0.20,))[:, 0]
    v = sc[300:].std() * np.sqrt(365)
    oks.append((f"volatility target 20%: realised {100 * v:.1f}% (expect about 20)", 0.18 < v < 0.22))
    R = rng.normal(0.001, 0.01, (500, 3))
    st = period_stats(R)
    ref = [cl.stats(pd.Series(R[:, k], index=pd.date_range("2024-01-01", periods=500))) for k in range(3)]
    d = max(abs(st["maxDD%"][k] - ref[k]["maxDD%"]) + abs(st["%/yr"][k] - ref[k]["%/yr"]) for k in range(3))
    oks.append((f"stats on many columns at once = crowdlab's one by one (largest difference {d:.1e})", d < 1e-9))
    tt = np.where(np.arange(n) < 100, np.nan, t)
    raw2 = mix(tt, x, ("fixed", 0.5), vt, vx)
    oks.append((f"a book with no return yet leaves the sleeve to the other: day 50 = crowd's {raw2[50] == x[50]}",
                raw2[50] == x[50] and abs(raw2[200] - 0.5 * (t[200] + x[200])) < 1e-15))
    days = pd.date_range("2022-01-01", periods=1200, freq="D")
    M = rng.normal(0, 0.01, (1200, 5))
    M[:, 3] += 0.002                                   # column 3 is good all along
    M[:900, 1] -= 0.001                                # column 1 loses until day 900 ...
    M[900:, 1] += 0.02                                 # ... and is great from then on
    qs = [days[800], days[900], days[1000], days[1100]]
    r1, rt, ch = walk_forward(M, days, qs, 0, top=2)
    picks = [b for b, _ in ch]
    oks.append((f"walk-forward holds the best past column and does not see ahead: picks {picks} (expect 3, 3, then 1 "
                f"once its good days are in the past)", picks[:2] == [3, 3] and picks[2] in (1, 3)
                and np.allclose(r1[800:900], M[800:900, 3]) and not r1[:800].any()))
    r1b, _, chb = walk_forward(M[:, [0, 2, 4, 1]], days, qs[:2], 0)
    oks.append((f"... and with the good column gone, the future-only one is not picked before its days: {[b for b, _ in chb]}",
                all(b != 3 for b, _ in chb)))
    R2 = np.column_stack([rng.normal(0, 0.01, 2000), rng.normal(0, 0.02, 2000), np.r_[np.full(500, np.nan),
                                                                                    rng.normal(0, 0.01, 1500)]])
    mixed, w2 = risk_parity(R2)
    oks.append((f"equal risk: weights {np.round(w2[1500], 2)} for books at 1, 2 and 1% a day (expect 0.4, 0.2, 0.4); "
                f"a book with no returns yet gets none ({w2[100, 2]:.2f})",
                np.allclose(w2[1500], [0.4, 0.2, 0.4], atol=0.05) and w2[100, 2] == 0 and abs(w2[100, :2].sum() - 1) < 1e-12))
    held = rng.uniform(-0.1, 0.1, (50, 6))
    sg, vv = rng.uniform(0.02, 0.08, (50, 6)), rng.uniform(1e6, 1e8, (50, 6))
    d_imp = np.abs(impact_load(held, sg, vv, 0.5) * np.sqrt(3e6) - cl.impact_cost(held, sg, vv, 3e6, 0.5)).max()
    oks.append((f"impact per sqrt($) x sqrt(capital) = crowdlab's impact at that capital (largest difference {d_imp:.1e})",
                d_imp < 1e-12))
    for s_, ok in oks:
        print(f"  {'PASS' if ok else 'FAIL'}  {s_}")
    print("ALL PASS" if all(ok for _, ok in oks) else "SOME FAILED")
    return 0 if all(ok for _, ok in oks) else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "wide", "metrics-days", "selftest"):
        p = sub.add_parser(name)
        p.add_argument("--strategy", default="research/crowd_strategy.py")
        p.add_argument("--data", default="~/projects/marketlab/binance-data")
        p.add_argument("--cache", default="~/hma_data/crowd")
        p.add_argument("--trend-data", default="~/hma_data/trend/binance")
        p.add_argument("--dev-from", default="2022-01-01")
        p.add_argument("--dev-to", default="2023-12-31")
        p.add_argument("--hold-from", default="2024-01-01")
        p.add_argument("--to", default="2026-10-31")
        p.add_argument("--trend-file", default="~/hma_data/report/t2_trend_majors/trend_returns_majors.csv")
        p.add_argument("--trend-vol", type=float, default=40.0)
        p.add_argument("--carry-file", default="~/hma_data/report/carry_hl_small/margin_curve_equity.csv")
        p.add_argument("--carry-col", default="lev5_Y0.03_cap5")
        p.add_argument("--carry-const", type=float, default=12.0)
        p.add_argument("--warmup", type=int, default=60, help="days at the start left out of the dev numbers")
        p.add_argument("--top", type=int, default=50, help="wide: the crowd book's universe (most traded coins)")
        p.add_argument("--top-wide", type=int, default=150, help="wide: the wider universe")
        p.add_argument("--kmax", type=float, default=8.0, help="wide: largest scale of the risk mix")
        p.add_argument("--min-coverage", type=float, default=0.9, help="wide: a crowd family is left out when fewer "
                                                                        "than this share of its coins have a reading")
        p.add_argument("--age-cap", type=float, default=2.0, help="wide: the listing-age book trims a position that "
                                                                  "drifts past this multiple of its size")
        p.add_argument("--out", default="~/hma_data/port")
        p.add_argument("--out-file", default="~/hma_data/port/metrics_days_top150.csv", help="metrics-days: the list")
    a = ap.parse_args()
    return {"run": cmd_run, "wide": cmd_wide, "metrics-days": cmd_metrics_days, "selftest": cmd_selftest}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
