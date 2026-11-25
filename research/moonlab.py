#!/usr/bin/env python3
"""
moonlab.py -- what 1000% a year would take. 1000% = 11x a year = log growth 2.40. A book with Sharpe S at volatility
s grows at S*s - s^2/2 a year (before the swings' luck): at portfolio A's held-out Sharpe of ~2.7 that is about 108%
volatility, ~0.4 of the growth-optimal (Kelly) size. So leverage alone gets there on paper. This prices it:

  1. portfolio A (every family on equal risk, nothing chosen; coinlab's rebuild, coin by coin) at volatility targets
     up to 300% and a scale limit of 10x / 20x / 40x, no carry: yearly return, drawdown, worst day and month, the
     scale k, the net gross and the largest coin (all books together)
  2. market impact on the net trades (square root, Y 0.5, each coin's own 30-day volume and volatility) with the
     capital growing with the account: started at $0.1M / $1M / $10M, held out
  3. the hill: yearly log growth against the volatility target, as held out and with the edge cut by 25 / 50%; where
     it tops out (the growth-optimal size) and what 1000% sits on
  4. the three-year odds of ever losing half / 80% (held-out days in 20-day blocks), as held out and with half the edge
  5. the price of 1000%: the settings that made it held out, cheapest drawdown first

  python research/moonlab.py run --data ~/projects/marketlab/binance-data --strategy research/crowd_strategy.py
  python research/moonlab.py selftest
Nothing here sends orders.
"""
from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import coinlab as ko  # noqa: E402
import crowdlab as cl  # noqa: E402
import portlab as pl  # noqa: E402

TAUS = (0.6, 0.8, 1.0, 1.2, 1.5, 2.0, 2.5, 3.0)
KMAXS = (10.0, 20.0, 40.0)
CUTS = (0.0, 0.25, 0.5)
STARTS = (0.1e6, 1e6, 10e6)
Y = 0.5


def impact_path(r: np.ndarray, A: np.ndarray, c0: float) -> np.ndarray:
    """Daily returns after market impact when the capital grows with the account: impact on day t = A_t x sqrt(the
    capital at the start of day t), A_t = the impact per sqrt($) of the net trades."""
    out = np.empty_like(r)
    eq = 1.0
    for t in range(len(r)):
        out[t] = r[t] - A[t] * np.sqrt(c0 * eq)
        eq = max(eq * (1 + out[t]), 1e-9)
    return out


def impact_load_net(E: np.ndarray, pr: np.ndarray, sig: np.ndarray, adv: np.ndarray) -> np.ndarray:
    """Square-root impact of the portfolio's net trades per sqrt($) of capital: sum over coins of
    Y x daily vol x trade^1.5 / sqrt(30-day daily volume $); a trade is the change from yesterday's position after
    it drifted with the price."""
    prev = np.vstack([np.zeros((1, E.shape[1])), E[:-1] * (1 + pr[:-1])])
    tr = np.abs(E - prev)
    with np.errstate(all="ignore"):
        a = Y * sig * tr ** 1.5 / np.sqrt(np.where(adv > 0, adv, np.nan))
    return np.nansum(np.where(tr > 0, a, 0.0), axis=1)


def boot_low(r: np.ndarray, levels=(0.5, 0.2), years: int = 3, paths: int = 2000, block: int = 20,
             seed: int = 11) -> list[float]:
    """Share of block-bootstrapped paths ever at or below each level of the start."""
    rng = np.random.default_rng(seed)
    n, L = len(r), 365 * years
    lows = np.empty(paths)
    for i in range(paths):
        st = rng.integers(0, n, int(np.ceil(L / block)))
        ix = ((st[:, None] + np.arange(block)[None, :]) % n).ravel()[:L]
        lows[i] = np.min(np.cumprod(1 + r[ix]))
    return [100 * float((lows <= x).mean()) for x in levels]


def stats(r: np.ndarray, days: pd.DatetimeIndex, msk: np.ndarray) -> dict:
    st = pl.period_stats(r[msk][:, None])
    s = pd.Series(r[msk], index=days[msk])
    lg = np.log1p(np.maximum(r[msk], -0.999999)).mean() * 365
    return {"%/yr": st["%/yr"][0], "log growth/yr": lg, "vol%": st["vol%"][0], "sharpe": st["sharpe"][0],
            "maxDD%": st["maxDD%"][0], "worst day%": 100 * r[msk].min(), "worst month%": pl.worst_month(s)}


def cmd_run(a) -> int:
    cl._fmt()
    t0 = time.time()
    days = pd.date_range(a.dev_from, a.to, freq="D")
    d0 = pd.Timestamp(a.dev_from) + pd.Timedelta(days=a.warmup)
    dev = np.asarray((days >= d0) & (days <= pd.Timestamp(a.dev_to)))
    hol = np.asarray((days >= pd.Timestamp(a.hold_from)) & (days <= pd.Timestamp(a.to)))
    print(f"MOON  what 1000% a year would take: portfolio A (every family on equal risk, nothing chosen), no carry, "
          f"volatility targets {TAUS}, scale limits {KMAXS}. Dev {d0:%Y-%m-%d}..{a.dev_to}, held out "
          f"{a.hold_from}..{a.to}. Building ...", flush=True)
    fams, ctx, ref = ko.build(a, days, d0)
    P, start = ctx["P"], ctx["start"]
    names = [n for n in list(ref) + ["flow top 100", "flow top 200"] if n in fams]
    idx = pd.DatetimeIndex(P.dates[start:]).normalize()
    rows = idx.get_indexer(days)
    okr = rows >= 0
    m = len(P.syms)

    def on_days(X):
        out = np.zeros((len(days), m))
        out[okr] = X[start:][rows[okr]]
        return out
    ok = np.isfinite(P.pr)
    pr = on_days(np.where(ok, P.pr, 0.0))
    lr = np.log(P.close / np.vstack([np.full((1, m), np.nan), P.close[:-1]]))
    sig = pd.DataFrame(lr).rolling(30, min_periods=20).std().to_numpy()
    adv = cl.trailing_mean(P.qvol, 30)
    sig_p = on_days(np.vstack([np.full((1, m), np.nan), sig[:-1]]))
    adv_p = on_days(np.vstack([np.full((1, m), np.nan), adv[:-1]]))
    M = np.column_stack([fams[n]["ret"].to_numpy() for n in names])
    raw, w = pl.risk_parity(M)
    pos = [fams[n]["pos"] for n in names]
    print(f"   books built ({time.time() - t0:,.0f} s)", flush=True)

    res, series, rows_out = {}, {}, []
    for kmax in KMAXS:
        for tau in TAUS:
            sc, k = pl.scale_k(raw, tau, kmax)
            E, _ = ko.exposure(k, w, pos, 0.0)
            A = impact_load_net(E, pr, sig_p, adv_p)
            ng = np.abs(E).sum(axis=1)
            mx = np.abs(E).max(axis=1)
            row = {"k limit": kmax, "vol target": tau}
            sd = stats(sc, days, dev)
            row["dev %/yr"] = sd["%/yr"]
            row.update(stats(sc, days, hol))
            row.update({"k median": np.median(k[hol]), "k at limit %": 100 * (k[hol] >= kmax - 1e-9).mean(),
                        "net gross median": np.median(ng[hol]), "net gross max": ng[hol].max(),
                        "largest coin max %": 100 * mx[hol].max()})
            for c0 in STARTS:
                ri = impact_path(sc[hol], A[hol], c0)
                row[f"%/yr from ${c0 / 1e6:g}M"] = pl.period_stats(ri[:, None])["%/yr"][0]
            rows_out.append(row)
            res[(kmax, tau)] = row
            series[(kmax, tau)] = sc
        print(f"   k limit {kmax:g} ({time.time() - t0:,.0f} s)", flush=True)
    T = pd.DataFrame(rows_out)
    print(f"\n1-2. portfolio A, no carry, held out (dev %/yr alongside); market impact on the net trades with the capital "
          f"growing with the account, started at $0.1M / $1M / $10M")
    for kmax in KMAXS:
        print(f"\n   scale limit {kmax:g}x")
        print(T[T["k limit"] == kmax].drop(columns="k limit").to_string(index=False))

    print("\n3. the hill: log growth a year held out against the target (scale limit 40x), as held out and with the edge "
          "(mean return) cut by 25 / 50%. Growth = the log of (1 + yearly return); 1000% a year = 2.40, 300% = 1.39, "
          "100% = 0.69. Past the top more risk buys less growth")
    hill = []
    for tau in TAUS:
        sc = series[(40.0, tau)][hol]
        row = {"vol target": tau}
        for c in CUTS:
            x = sc - c * sc.mean()
            g = np.log1p(np.maximum(x, -0.999999)).mean() * 365
            row[f"edge -{100 * c:g}%: growth"] = g
            row[f"edge -{100 * c:g}%: %/yr"] = 100 * np.expm1(g)
        hill.append(row)
    H = pd.DataFrame(hill)
    print(H.to_string(index=False))
    s1 = series[(40.0, 1.0)][hol]
    S = s1.mean() / s1.std() * np.sqrt(365)
    print(f"   held-out Sharpe of the mix {S:.2f}: growth-optimal volatility = Sharpe = {100 * S:.0f}% a year, top growth "
          f"S^2/2 = {S * S / 2:.2f} ({100 * np.expm1(S * S / 2):,.0f}%/yr); with half the edge, optimal volatility "
          f"{50 * S:.0f}% and top growth {S * S / 8:.2f} ({100 * np.expm1(S * S / 8):,.0f}%/yr)")

    print("\n4. three-year odds of ever losing half / 80% of the account (2,000 paths of held-out days in 20-day "
          "blocks), scale limit 40x; as held out and with half the edge")
    odds = []
    for tau in TAUS:
        sc = series[(40.0, tau)][hol]
        r0 = boot_low(sc)
        r5 = boot_low(sc - 0.5 * sc.mean())
        odds.append({"vol target": tau, "P(-50%) %": r0[0], "P(-80%) %": r0[1], "half edge: P(-50%) %": r5[0],
                     "half edge: P(-80%) %": r5[1]})
    print(pd.DataFrame(odds).to_string(index=False))

    print("\n5. the price of 1000% a year held out: every setting that made it before impact, the smallest drawdown "
          "first, with its result from $0.1M / $1M with impact, and with half the edge")
    got = T[T["%/yr"] >= 1000].sort_values("maxDD%", ascending=False)
    if got.empty:
        print("   none of the settings made 1000% held out")
    else:
        rows = []
        for _, g in got.head(8).iterrows():
            sc = series[(g["k limit"], g["vol target"])][hol]
            x = sc - 0.5 * sc.mean()
            st = pl.period_stats(x[:, None])
            rows.append({"k limit": g["k limit"], "vol target": g["vol target"], "%/yr": g["%/yr"],
                         "maxDD%": g["maxDD%"], "worst day%": g["worst day%"], "dev %/yr": g["dev %/yr"],
                         "from $0.1M": g["%/yr from $0.1M"], "from $1M": g["%/yr from $1M"],
                         "half edge: %/yr": st["%/yr"][0], "half edge: maxDD%": st["maxDD%"][0]})
        print(pd.DataFrame(rows).to_string(index=False))
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({f"{k:g}|{t:g}": v for (k, t), v in series.items()}, index=days).to_csv(out / "moon_series.csv")
    print(f"\n   done in {time.time() - t0:,.0f} s; daily returns of every setting in {out / 'moon_series.csv'}")
    return 0


def cmd_selftest(a) -> int:
    oks = []
    r = np.full(50, 0.05)
    A = np.full(50, 1e-5)
    x = impact_path(r, A, 1e4)
    oks.append((f"impact grows with the account: day 1 costs {x[0] - 0.05:+.4f} (-0.0010); after 49 days of +5% the "
                f"account is ~10x and a day costs {x[-1] - 0.05:+.4f} (about -0.0031)",
                abs(x[0] - 0.049) < 1e-12 and -0.0035 < x[-1] - 0.05 < -0.0028))
    E = np.array([[0.0], [0.1], [0.1]])
    pr = np.array([[0.0], [0.0], [0.0]])
    a_ = impact_load_net(E, pr, np.full((3, 1), 0.05), np.full((3, 1), 1e6))
    want = Y * 0.05 * 0.1 ** 1.5 / 1e3
    oks.append((f"square-root impact of buying 10% of capital: {a_[1]:.3e} per sqrt($) ({want:.3e}); holding costs nothing",
                abs(a_[1] - want) < 1e-15 and a_[2] == 0))
    calm = np.random.default_rng(1).normal(0.001, 0.001, 300)
    p = boot_low(calm, paths=200)
    oks.append((f"a calm rising series never halves ({p[0]:.1f}%)", p[0] == 0 and p[1] == 0))
    for s_, ok in oks:
        print(f"  {'PASS' if ok else 'FAIL'}  {s_}")
    print("ALL PASS" if all(ok for _, ok in oks) else "SOME FAILED")
    return 0 if all(ok for _, ok in oks) else 1


def main() -> int:
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    cmds = {"run": cmd_run, "selftest": cmd_selftest}
    for name in cmds:
        p = sub.add_parser(name)
        p.add_argument("--strategy", default="research/crowd_strategy.py")
        p.add_argument("--data", default="~/projects/marketlab/binance-data")
        p.add_argument("--cache", default="~/hma_data/crowd")
        p.add_argument("--trend-data", default="~/hma_data/trend/binance")
        p.add_argument("--dev-from", default="2022-01-01")
        p.add_argument("--dev-to", default="2023-12-31")
        p.add_argument("--hold-from", default="2024-01-01")
        p.add_argument("--to", default="2026-10-31")
        p.add_argument("--warmup", type=int, default=60)
        p.add_argument("--trend-file", default="~/hma_data/report/t2_trend_majors/trend_returns_majors.csv")
        p.add_argument("--trend-vol", type=float, default=40.0)
        p.add_argument("--carry-file", default="")
        p.add_argument("--carry-col", default="")
        p.add_argument("--top", type=int, default=50)
        p.add_argument("--top-wide", type=int, default=150)
        p.add_argument("--min-coverage", type=float, default=0.9)
        p.add_argument("--age-cap", type=float, default=2.0)
        p.add_argument("--out", default="~/hma_data/check/moon")
    a = ap.parse_args()
    return cmds[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
