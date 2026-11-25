#!/usr/bin/env python3
"""
taillab.py -- the crater stands on a few coins: luck or structure? Tests that choose nothing with hindsight, on the
same four families as checklab (crowd top 50 / top 150, flow top 100 / top 200; every variant averaged, directions
fixed on dev).

  halves    the coins split at random into two halves, 10 times: each family on each half alone. If the edge is
            spread over many coins every half keeps about 0.7 of the full Sharpe (half the bets); if it lives in a few
            coins the halves split into jackpots and blanks
  tails     each coin's day capped at 2 / 1 / 0.5 / 0.25% of capital (the same cap for every coin and day, nothing
            picked): how much of the edge is the explosive days; and the concentration on dev against held out (was
            2022-23 as concentrated as 2024-26?)
  squeeze   the big moves themselves: every time a top-100 coin rose 30% / 50% or fell 30% within the next 7 days, where
            did each signal rank it the evening before? No skill = in the top fifth 20% of the time
  funding   the funding the books collect, capped at 0.3% and 0.1% a day per coin, and none at all: how much of the
            edge is funding from squeezed shorts

  python research/taillab.py all --data ~/projects/marketlab/binance-data --strategy research/crowd_strategy.py
  python research/taillab.py selftest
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
import checklab as ck  # noqa: E402
import crowdlab as cl  # noqa: E402
import flowlab as fl  # noqa: E402
import idealab as il  # noqa: E402

SPLITS = 10
CLIPS = (0.02, 0.01, 0.005, 0.0025)
FUND_CAPS = (0.003, 0.001, 0.0)
MOVES = ((0.3, "rose 30%+"), (0.5, "rose 50%+"), (-0.3, "fell 30%+"))
HORIZON = 7


# ── halves ──────────────────────────────────────────────────────────────────────────────────────────────────────
def random_halves(m: int, k: int, seed: int) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(k):
        h = np.zeros(m, dtype=bool)
        h[rng.permutation(m)[: m // 2]] = True
        out += [h, ~h]
    return out


def cmd_halves(a) -> int:
    cl._fmt()
    t0 = time.time()
    print(f"\nHALVES  the coins split at random into two halves, {SPLITS} times ({2 * SPLITS} halves); each family on "
          f"each half alone (its universe less the other half's coins; directions as the full family). Spread-out "
          f"edge: each half keeps about 0.71 of the full Sharpe.", flush=True)
    ctx = ck.get_ctx(a)
    P, start = ctx["P"], ctx["start"]
    H = random_halves(len(P.syms), SPLITS, a.seed)
    rows = []
    for f in ck.FAMS:
        full = ck.two_cols(ctx["base"][f]["net"], a)
        inu_f = ctx["inus"][int(f.split()[-1])]
        res = []
        for h in H:
            sp, _ = ck.specs_for(ctx, a, f, inu=inu_f & h[None, :], signs=ctx["signs"][f])
            res.append(ck.two_cols(ck.fam_run(sp, P, start)["net"], a))
        D = pd.DataFrame(res)
        sh, sd = D["sharpe held out"].to_numpy(), D["sharpe dev"].to_numpy()
        rows.append({"family": f, "full sharpe dev": full["sharpe dev"], "halves dev median": np.median(sd),
                     "halves dev min": sd.min(), "full sharpe held out": full["sharpe held out"],
                     "0.71 x full": 0.71 * full["sharpe held out"], "halves held median": np.median(sh),
                     "halves held min": sh.min(), "halves held max": sh.max(),
                     "halves held > 0 %": 100 * (sh > 0).mean(),
                     "halves held > 1 %": 100 * (sh > 1).mean()})
        print(f"   {f}: held-out Sharpe of the {len(H)} halves, pairs side by side: "
              + "  ".join(f"{sh[i]:.2f}|{sh[i + 1]:.2f}" for i in range(0, len(sh), 2))
              + f"  ({time.time() - t0:,.0f} s)", flush=True)
    print(pd.DataFrame(rows).to_string(index=False))
    return 0


# ── tails ───────────────────────────────────────────────────────────────────────────────────────────────────────
def clipped(R: dict, cap: float) -> pd.Series:
    """The family with each coin's daily result (after funding, before costs) held within +-cap of capital."""
    return pd.Series(np.clip(R["coin"], -cap, cap).sum(axis=1), index=R["net"].index) - R["cost"]


def concentration(coin: np.ndarray, msk: np.ndarray) -> dict:
    tot = coin[msk].sum(axis=0)
    g = tot.sum()
    srt = np.sort(tot)[::-1]
    cum = np.cumsum(srt)
    out = {"gain % of capital": 100 * g}
    out["top 5 share %"] = 100 * srt[:5].sum() / g if g > 0 else np.nan
    out["top 10 share %"] = 100 * srt[:10].sum() / g if g > 0 else np.nan
    out["coins to half the gain"] = int(np.argmax(cum >= 0.5 * g)) + 1 if g > 0 else np.nan
    out["coins traded"] = int((np.abs(coin[msk]).sum(axis=0) > 0).sum())
    return out


def cmd_tails(a) -> int:
    cl._fmt()
    print("\nTAILS  1. each coin's day held within a cap (the same for every coin and day; nothing picked), Sharpe; "
          "and the share of the gain (after funding, before costs) from coin-days beyond 1% / 2% of capital", flush=True)
    ctx = ck.get_ctx(a)
    P, start = ctx["P"], ctx["start"]
    dv, ho = il.periods(a)
    idx = pd.DatetimeIndex(P.dates[start:])
    rows = []
    for f in ck.FAMS:
        R = ctx["base"][f]
        for lab, pp in (("dev", dv), ("held out", ho)):
            msk = np.asarray((idx >= pp[0]) & (idx <= pp[1]))
            row = {"family": f, "period": lab, "as is": cl.stats(il.per(R["net"], pp)).get("sharpe")}
            for c in CLIPS:
                row[f"cap {100 * c:g}%"] = cl.stats(il.per(clipped(R, c), pp)).get("sharpe")
            cm = R["coin"][msk]
            g = cm.sum()
            for c in (0.01, 0.02):
                row[f"gain from days > {100 * c:g}% %"] = 100 * cm[np.abs(cm) > c].sum() / g if g > 0 else np.nan
            rows.append(row)
    print(pd.DataFrame(rows).to_string(index=False))
    print("\n   2. concentration, each period with its own winners (dev 2022-23 against held out 2024-26)")
    rows = []
    for f in ck.FAMS:
        R = ctx["base"][f]
        for lab, pp in (("dev", dv), ("held out", ho)):
            msk = np.asarray((idx >= pp[0]) & (idx <= pp[1]))
            c = concentration(R["coin"], msk)
            tot = R["coin"][msk].sum(axis=0)
            best = np.argsort(tot)[::-1][:5]
            rows.append({"family": f, "period": lab, **c,
                         "best 5": ", ".join(f"{P.syms[j].replace('USDT', '')} {100 * tot[j]:+.0f}" for j in best)})
    print(pd.DataFrame(rows).to_string(index=False))
    return 0


# ── squeeze ─────────────────────────────────────────────────────────────────────────────────────────────────────
def fwd_return(pr: np.ndarray, k: int) -> np.ndarray:
    """Row t: the compounded return of days t+1 .. t+k (what a position taken at the next trade earns over k days)."""
    lp = pd.DataFrame(np.log1p(np.where(np.isfinite(pr), pr, np.nan)))
    S = lp.rolling(k, min_periods=k).sum().to_numpy()
    out = np.full(pr.shape, np.nan)
    out[: len(pr) - k] = S[k:]
    return np.expm1(out)


def move_events(fwd: np.ndarray, inu: np.ndarray, thr: float, gap: int = HORIZON) -> np.ndarray:
    """Coin-days whose next `gap` days rose (thr > 0) or fell (thr < 0) by |thr|, the first day of each run only."""
    E = inu & np.isfinite(fwd) & ((fwd >= thr) if thr > 0 else (fwd <= thr))
    keep = E.copy()
    for j in np.flatnonzero(E.any(axis=0)):
        last = -10 ** 9
        for t in np.flatnonzero(E[:, j]):
            if t - last <= gap:
                keep[t, j] = False
            last = t
    return keep


def pct_rank(x: np.ndarray, inu: np.ndarray) -> np.ndarray:
    return pd.DataFrame(np.where(inu & np.isfinite(x), x, np.nan)).rank(axis=1, pct=True).to_numpy()


def cmd_squeeze(a) -> int:
    cl._fmt()
    print(f"\nSQUEEZE  every time a top-100 coin rose 30% / 50% or fell 30% over the next {HORIZON} days (from the next "
          f"01:00; one event per run), where each signal ranked it the evening before, among the top 100 (0 = bottom, "
          f"1 = top; signals in the direction the books trade them). No skill: mean 0.50, 20% in the top fifth, 20% "
          f"in the bottom. The books go long the top fifth and short the bottom: rises should sit on top, falls at "
          f"the bottom.", flush=True)
    ctx = ck.get_ctx(a)
    P = ctx["P"]
    dv, ho = il.periods(a)
    idx = pd.DatetimeIndex(P.dates)
    inu = ctx["inus"][100]
    sg = ctx["signs"]
    crowd = ck.crowd_signals(P, ctx["inus"][50])
    xc = ctx["S"]["imbalance + crowd"][1]
    sigs = {"crowd": sg["crowd top 50"]["crowd"] * crowd["crowd"],
            "crowd + smart": sg["crowd top 50"]["crowd + smart"] * crowd["crowd + smart"],
            "taker imbalance 3d": sg["flow top 100"][3] * ctx["S"]["taker imbalance 3d"][1],
            "taker imbalance 7d": sg["flow top 100"][7] * ctx["S"]["taker imbalance 7d"][1],
            "imbalance + crowd": fl.pick_sign(P, xc, ctx["start"], inu, dv) * xc,
            "funding 7d, faded (reference)": -cl.trailing_sum(P.funding, 7),
            "return 7d (reference)": P.close / np.vstack([np.full((7, P.close.shape[1]), np.nan), P.close[:-7]]) - 1}
    fwd = fwd_return(P.pr, HORIZON)
    ranks = {k: pct_rank(v, inu) for k, v in sigs.items()}
    rows = []
    for thr, lab in MOVES:
        E = move_events(fwd, inu, thr)
        for pname, pp in (("dev", dv), ("held out", ho)):
            pm = np.asarray((idx >= pp[0]) & (idx <= pp[1]))[:, None]
            Ep = E & pm
            base = 100 * Ep.sum() / max((inu & pm).sum(), 1)
            for k, Rk in ranks.items():
                v = Rk[Ep]
                v = v[np.isfinite(v)]
                rows.append({"move": lab, "period": pname, "events": len(v), "per 100 coin-days": base, "signal": k,
                             "mean rank": v.mean() if len(v) else np.nan,
                             "in top fifth %": 100 * (v > 0.8).mean() if len(v) else np.nan,
                             "in bottom fifth %": 100 * (v <= 0.2).mean() if len(v) else np.nan})
    T = pd.DataFrame(rows)
    for (mv, pn), g in T.groupby(["move", "period"], sort=False):
        print(f"\n   {mv}, {pn}: {int(g.events.iloc[0])} events ({g['per 100 coin-days'].iloc[0]:.2f} per 100 coin-days)")
        print(g[["signal", "events", "mean rank", "in top fifth %", "in bottom fifth %"]].to_string(index=False))
    return 0


# ── funding ─────────────────────────────────────────────────────────────────────────────────────────────────────
def cmd_funding(a) -> int:
    cl._fmt()
    print("\nFUNDING  the funding each coin pays or earns in a day held within a cap (0.3% a day = 0.1% per 8 hours; "
          "0.1% a day; none at all), prices unchanged; every family rerun", flush=True)
    ctx = ck.get_ctx(a)
    P, start = ctx["P"], ctx["start"]
    rows = []
    for f in ck.FAMS:
        row = {"family": f}
        b = ck.two_cols(ctx["base"][f]["net"], a)
        row["as is: sharpe dev"], row["as is: sharpe held"], row["as is: %/yr held"] = \
            b["sharpe dev"], b["sharpe held out"], b["%/yr held out"]
        for cap in FUND_CAPS:
            R = ck.fam_run(ctx["specs"][f], P, start, P.pr, np.clip(P.fund, -cap, cap))
            t = ck.two_cols(R["net"], a)
            lab = "no funding" if cap == 0 else f"cap {100 * cap:g}%/day"
            row[f"{lab}: sharpe dev"], row[f"{lab}: sharpe held"], row[f"{lab}: %/yr held"] = \
                t["sharpe dev"], t["sharpe held out"], t["%/yr held out"]
        rows.append(row)
    T = pd.DataFrame(rows).set_index("family").T
    print(T.to_string())
    fd = P.fund[start:]
    for c in FUND_CAPS[:2]:
        print(f"   coin-days in the panel with funding beyond {100 * c:g}% a day: "
              f"{100 * np.mean(np.abs(fd[np.isfinite(fd) & (fd != 0)]) > c):.2f}%")
    return 0


# ── all, selftest, main ─────────────────────────────────────────────────────────────────────────────────────────
def cmd_all(a) -> int:
    t0 = time.time()
    rc = 0
    for f in (cmd_squeeze, cmd_tails, cmd_funding, cmd_halves):
        rc |= f(a)
    print(f"\n   all done in {time.time() - t0:,.0f} s")
    return rc


def cmd_selftest(a) -> int:
    oks = []
    H = random_halves(11, 3, 1)
    oks.append(("random halves: each pair covers every coin once, sizes 5 and 6",
                all((H[i] ^ H[i + 1]).all() and H[i].sum() == 5 for i in range(0, 6, 2))))
    pr = np.full((12, 2), 0.1)
    pr[:, 1] = -0.05
    fw = fwd_return(pr, 3)
    oks.append((f"forward 3-day return of +10% days = {fw[0, 0]:.4f} (0.3310), starts the day after; last 3 rows "
                f"empty", abs(fw[0, 0] - 0.331) < 1e-9 and np.isnan(fw[-3:]).all() and np.isfinite(fw[-4]).all()))
    fwd = np.zeros((20, 1))
    fwd[[3, 4, 5, 14], 0] = 0.6
    E = move_events(fwd, np.ones((20, 1), bool), 0.5)
    oks.append((f"events: a run of three days counts once, a later one again: {np.flatnonzero(E[:, 0]).tolist()}",
                np.flatnonzero(E[:, 0]).tolist() == [3, 14]))
    R = {"coin": np.array([[0.05, -0.001], [0.002, 0.003]]), "cost": pd.Series([0.001, 0.001]),
         "net": pd.Series([0.0, 0.0])}
    c = clipped(R, 0.01)
    oks.append((f"cap 1%: day one 5% -> 1%, less the cost: {c.iloc[0]:.4f} (0.0080)", abs(c.iloc[0] - 0.008) < 1e-12))
    coin = np.zeros((4, 12))
    coin[:, 0] = 0.25
    coin[:, 1:] = 0.01
    cc = concentration(coin, np.ones(4, bool))
    oks.append((f"concentration: one coin with 1.00 of 1.44, the next four 0.04 each -> top 5 share "
                f"{cc['top 5 share %']:.1f}% (80.6), half the gain from {cc['coins to half the gain']} coin",
                abs(cc["top 5 share %"] - 100 * 1.16 / 1.44) < 0.01
                and cc["coins to half the gain"] == 1))
    x = np.tile(np.arange(10.0), (3, 1))
    r = pct_rank(x, np.ones((3, 10), bool))
    oks.append((f"percent ranks run 0.1 .. 1.0 ({r[0, 0]:.1f} .. {r[0, -1]:.1f})", abs(r[0, 0] - 0.1) < 1e-12
                and r[0, -1] == 1.0))
    for s_, ok in oks:
        print(f"  {'PASS' if ok else 'FAIL'}  {s_}")
    print("ALL PASS" if all(ok for _, ok in oks) else "SOME FAILED")
    return 0 if all(ok for _, ok in oks) else 1


def main() -> int:
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    cmds = {"halves": cmd_halves, "tails": cmd_tails, "squeeze": cmd_squeeze, "funding": cmd_funding,
            "all": cmd_all, "selftest": cmd_selftest}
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
        p.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    return cmds[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
