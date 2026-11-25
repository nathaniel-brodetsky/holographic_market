#!/usr/bin/env python3
"""
brakelab.py -- three brakes for portfolio A's worst days, each a rule set in advance and read on dev and held out:

  beta hedge   the books are flat in dollars but not in market beta: they short coins that move more than the market,
               so a news rally (2 March 2025) costs the shorts more than the longs make. Each day the portfolio's
               beta is read off its positions (each coin's beta to the 50 most traded, equal weight, over the previous
               60 days) and offset with the top-50 basket or with BTC. Main form: only the cross-sectional books (the
               trend books are meant to point somewhere); also all books. Hedge trades pay 9 bp a round trip.
  coin limit   any one coin outside the 20 most traded held within 10% of capital (REEF, BANANAS31, RAVE)
  vol floor    the scale k set on the larger of the mix's volatility over 60 days and over a year, so a quiet stretch
               does not lever the book up just before the storm

  Each brake alone and all three together, at volatility targets 60% / 10x, 100% / 20x and 120% / 20x, no carry:
  yearly return, volatility, Sharpe, drawdown, worst day, days below -10%, the market beta left, the named bad days,
  three-year odds of losing a third / half (held-out days in 20-day blocks).

  python research/brakelab.py run --data ~/projects/marketlab/binance-data --strategy research/crowd_strategy.py
  python research/brakelab.py selftest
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
import flowlab as fl  # noqa: E402
import portlab as pl  # noqa: E402

SETS = ((0.6, 10.0), (1.0, 20.0), (1.2, 20.0))
NAMED = ("2025-03-02", "2024-03-05", "2024-08-08", "2024-10-15", "2025-07-11", "2026-04-18")
CONFIGS = ("none", "beta hedge, basket (cross-sectional books)", "beta hedge, basket (all books)",
           "beta hedge, BTC (cross-sectional books)", "coin limit 10% outside top 20", "vol floor (60 days / 1 year)",
           "all three (basket hedge on cross-sectional books)")
BETA_L, BETA_MIN = 60, 30
BETA_CLIP = (-0.5, 3.0)


# ── pieces ──────────────────────────────────────────────────────────────────────────────────────────────────────
def rolling_beta(R: np.ndarray, x: np.ndarray, L: int = BETA_L, minp: int = BETA_MIN) -> np.ndarray:
    """Each column's beta to x over the previous L days (today excluded); NaN where too short."""
    Rd = pd.DataFrame(R)
    xs = pd.Series(x)
    both = Rd.notna() & xs.notna().to_numpy()[:, None]
    Rm = Rd.where(both)
    Xm = pd.DataFrame(np.where(both, x[:, None], np.nan))
    mxy = (Rm * Xm).rolling(L, min_periods=minp).mean()
    mx, my = Xm.rolling(L, min_periods=minp).mean(), Rm.rolling(L, min_periods=minp).mean()
    vx = (Xm ** 2).rolling(L, min_periods=minp).mean() - mx ** 2
    b = ((mxy - mx * my) / vx.where(vx > 0)).shift(1)
    return b.to_numpy()


def fill_beta(b: np.ndarray) -> np.ndarray:
    """Coins without a beta yet take the day's median; all clipped to BETA_CLIP."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(b, axis=1)
    med = np.where(np.isfinite(med), med, 1.0)
    return np.clip(np.where(np.isfinite(b), b, med[:, None]), *BETA_CLIP)


def hedge_raw(E1: np.ndarray, beta: np.ndarray, hx: np.ndarray, hx_pr: np.ndarray, bp: float = 9.0) -> tuple:
    """Per unit of the unscaled mix: the hedge position H = -(the positions' beta), its daily return H x hx (the
    hedge instrument's return, after funding), less the cost of changing it (from yesterday's H after it drifted)."""
    H = -(E1 * beta).sum(axis=1)
    prev = np.r_[0.0, H[:-1] * (1 + hx_pr[:-1])]
    return H, H * hx - np.abs(H - prev) * bp / 2 / 1e4


def scale_floor(raw: np.ndarray, tau: float, kmax: float, long_l: int = 365) -> tuple:
    """pl.scale_k with the volatility floored at the mix's own volatility over the previous year."""
    v60 = pl.trailing_vol(raw[:, None], pl.VOL_L)[:, 0]
    vl = pl.trailing_vol(raw[:, None], long_l, minp=120)[:, 0]
    v = np.fmax(v60, vl)
    k = np.where(np.isfinite(v) & (v > 0), np.minimum(tau / np.where(v > 0, v, 1.0), kmax), 0.0)
    dk = np.abs(np.diff(k, prepend=0.0))
    return k * raw - dk * pl.SCALE_BP / 1e4, k


def beta_of(r: np.ndarray, x: np.ndarray) -> float:
    ok = np.isfinite(r) & np.isfinite(x)
    return float(np.cov(r[ok], x[ok])[0, 1] / np.var(x[ok], ddof=1)) if ok.sum() > 30 else np.nan


# ── run ─────────────────────────────────────────────────────────────────────────────────────────────────────────
def cmd_run(a) -> int:
    cl._fmt()
    t0 = time.time()
    days = pd.date_range(a.dev_from, a.to, freq="D")
    d0 = pd.Timestamp(a.dev_from) + pd.Timedelta(days=a.warmup)
    dev = np.asarray((days >= d0) & (days <= pd.Timestamp(a.dev_to)))
    hol = np.asarray((days >= pd.Timestamp(a.hold_from)) & (days <= pd.Timestamp(a.to)))
    print(f"BRAKES  portfolio A (every family on equal risk, nothing chosen, no carry) with three brakes set in "
          f"advance. Dev {d0:%Y-%m-%d}..{a.dev_to}, held out {a.hold_from}..{a.to}. Building ...", flush=True)
    fams, ctx, ref = ko.build(a, days, d0)
    P, start = ctx["P"], ctx["start"]
    names = [n for n in list(ref) + ["flow top 100", "flow top 200"] if n in fams]
    xs_i = [i for i, n in enumerate(names) if not n.startswith("trend")]
    idx = pd.DatetimeIndex(P.dates[start:]).normalize()
    rows = idx.get_indexer(days)
    okr = rows >= 0
    m = len(P.syms)

    def on_days(X, fill=0.0):
        out = np.full((len(days), m), fill)
        out[okr] = X[start:][rows[okr]]
        return out
    rr_n = on_days(np.where(np.isfinite(P.pr), P.pr - P.fund, np.nan), np.nan)
    pr_n = on_days(P.pr, np.nan)
    rr, pr = np.nan_to_num(rr_n), np.nan_to_num(pr_n)
    top50 = on_days(cl.universe(P.close, P.qvol, 50), False).astype(bool)
    top20 = on_days(cl.universe(P.close, P.qvol, 20), False).astype(bool)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mkt = np.nanmean(np.where(top50, rr_n, np.nan), axis=1)
        mkt_pr = np.nanmean(np.where(top50, pr_n, np.nan), axis=1)
    mkt, mkt_pr = np.nan_to_num(mkt), np.nan_to_num(mkt_pr)
    b_mkt = fill_beta(rolling_beta(rr_n, np.where(mkt != 0, mkt, np.nan)))
    jb = P.syms.index("BTCUSDT")
    btc, btc_pr = rr[:, jb], pr[:, jb]
    b_btc = fill_beta(rolling_beta(rr_n, np.where(btc != 0, btc, np.nan)))
    M = np.column_stack([fams[n]["ret"].to_numpy() for n in names])
    raw, w = pl.risk_parity(M)
    E1_all = sum(w[:, i:i + 1] * fams[n]["pos"] for i, n in enumerate(names))
    E1_xs = sum(w[:, i:i + 1] * fams[names[i]]["pos"] for i in xs_i)
    print(f"   built ({time.time() - t0:,.0f} s); the market = the 50 most traded, equal weight; median coin beta to it "
          f"{np.median(b_mkt[hol & (mkt != 0)][top50[hol & (mkt != 0)]]):.2f}", flush=True)
    H_bx, h_bx = hedge_raw(E1_xs, b_mkt, mkt, mkt_pr)
    H_ba, h_ba = hedge_raw(E1_all, b_mkt, mkt, mkt_pr)
    H_bb, h_bb = hedge_raw(E1_xs, b_btc, btc, btc_pr)
    hedges = {"beta hedge, basket (cross-sectional books)": (h_bx, H_bx),
              "beta hedge, basket (all books)": (h_ba, H_ba),
              "beta hedge, BTC (cross-sectional books)": (h_bb, H_bb)}
    named = [(d, int(np.flatnonzero(days == pd.Timestamp(d))[0])) for d in NAMED if pd.Timestamp(d) in days]

    out_rows = []
    for tau, kmax in SETS:
        for cfg in CONFIGS:
            hedge = h_bx if cfg.startswith("all three") else hedges.get(cfg, (None, None))[0]
            base = raw + (np.nan_to_num(hedge) if hedge is not None else 0.0)
            floor = cfg.startswith("vol floor") or cfg.startswith("all three")
            sc, k = scale_floor(base, tau, kmax) if floor else pl.scale_k(base, tau, kmax)
            r = sc
            if cfg.startswith("coin limit") or cfg.startswith("all three"):
                E = k[:, None] * E1_all
                delta, tc, _ = ko.cap_overlay(E, rr, pr, 0.10, only=~top20)
                r = sc + delta - tc
            row = {"setting": f"vol {tau:g}/{kmax:g}x", "brake": cfg}
            st = pl.period_stats(r[dev][:, None])
            row["dev %/yr"], row["dev sharpe"], row["dev maxDD%"] = st["%/yr"][0], st["sharpe"][0], st["maxDD%"][0]
            row["dev worst day%"] = 100 * r[dev].min()
            st = pl.period_stats(r[hol][:, None])
            row.update({"%/yr": st["%/yr"][0], "vol%": st["vol%"][0], "sharpe": st["sharpe"][0],
                        "maxDD%": st["maxDD%"][0], "worst day%": 100 * r[hol].min(),
                        "worst month%": pl.worst_month(pd.Series(r[hol], index=days[hol])),
                        "days < -10%": int((r[hol] < -0.10).sum()), "beta to market": beta_of(r[hol], mkt[hol]),
                        "k median": float(np.median(k[hol]))})
            for d, t in named:
                row[d] = 100 * r[t]
            p30, p50, _ = fl.boot_odds(r[hol])
            row["3y P(-30%) %"], row["3y P(-50%) %"] = p30, p50
            out_rows.append(row)
        print(f"   vol {tau:g} ({time.time() - t0:,.0f} s)", flush=True)
    T = pd.DataFrame(out_rows)
    cols1 = ["brake", "dev %/yr", "dev sharpe", "dev maxDD%", "dev worst day%", "%/yr", "vol%", "sharpe", "maxDD%",
             "worst day%", "worst month%", "days < -10%", "beta to market", "k median", "3y P(-30%) %", "3y P(-50%) %"]
    print("\n1. each brake alone and all three, held out unless marked dev (beta = the portfolio's realized beta to "
          "the top-50 basket, held out)")
    for s in T.setting.unique():
        print(f"\n   {s}")
        print(T[T.setting == s][cols1].to_string(index=False))
    print("\n2. the named bad days (% of capital that day)")
    for s in T.setting.unique():
        print(f"\n   {s}")
        print(T[T.setting == s][["brake"] + [d for d, _ in named]].to_string(index=False))
    print(f"\n   hedge size (per unit of the unscaled mix, held out): basket on cross-sectional books median "
          f"{np.median(H_bx[hol]):+.2f} (5-95%: {np.percentile(H_bx[hol], 5):+.2f}..{np.percentile(H_bx[hol], 95):+.2f}); "
          f"all books {np.median(H_ba[hol]):+.2f}; BTC {np.median(H_bb[hol]):+.2f}. Positive = the books were short beta "
          f"and the hedge buys the market.")
    print(f"\n   done in {time.time() - t0:,.0f} s")
    return 0


def cmd_selftest(a) -> int:
    oks = []
    rng = np.random.default_rng(2)
    n = 400
    x = rng.normal(0, 0.02, n)
    R = np.column_stack([2 * x + rng.normal(0, 0.005, n), -0.5 * x + rng.normal(0, 0.005, n), np.full(n, np.nan)])
    b = rolling_beta(R, x)
    oks.append((f"rolling beta: {np.nanmedian(b[100:, 0]):.2f} (2.00) and {np.nanmedian(b[100:, 1]):.2f} (-0.50), the "
                f"first row empty (today excluded)", abs(np.nanmedian(b[100:, 0]) - 2) < 0.05
                and abs(np.nanmedian(b[100:, 1]) + 0.5) < 0.05 and np.isnan(b[0]).all()))
    fb = fill_beta(b)
    oks.append((f"a coin with no beta takes the day's median ({fb[200, 2]:.2f}), all within {BETA_CLIP}",
                np.isfinite(fb[1:]).all() and fb.max() <= BETA_CLIP[1]))
    E1 = np.column_stack([np.full(n, -0.3), np.full(n, 0.0), np.zeros(n)])
    beta = np.column_stack([np.full(n, 2.0), np.full(n, 1.0), np.full(n, 1.0)])
    H, h = hedge_raw(E1, beta, x, x)
    port = (E1 * np.column_stack([2 * x, x, x])).sum(axis=1)
    oks.append((f"a short of 30% in a beta-2 coin is hedged by buying 60% of the market (H = {H[5]:+.2f}); hedged, "
                f"the market beta left is {beta_of(port + h, x):+.3f} (0)", abs(H[5] - 0.6) < 1e-12
                and abs(beta_of(port + h, x)) < 0.01))
    raw = np.r_[rng.normal(0, 0.05, 300), rng.normal(0, 0.005, 100)]
    _, k1 = pl.scale_k(raw, 0.5, 40)
    _, k2 = scale_floor(raw, 0.5, 40)
    oks.append((f"after a wild year and a quiet 100 days the plain scale is {k1[-1]:.1f}, the floored one "
                f"{k2[-1]:.1f} (lower)", k2[-1] < k1[-1] / 3))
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
    a = ap.parse_args()
    return cmds[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
