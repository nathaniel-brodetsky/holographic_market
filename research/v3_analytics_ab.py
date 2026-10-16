#!/usr/bin/env python3
"""
v3_analytics_ab.py -- does the HMA V3 analytics layer (Hawkes intensities,
W2 book-shape scores) improve the dislocation engine OUT OF SAMPLE?

Stage 1  Hawkes MLE per venue x aggressor side x day (cached). Printed as a
         microstructure table: baseline rate, branching ratio, half-life.
Stage 2  Every day is replayed through the console engine with a tagging
         gate (always passes, records the analytics features at the signal).
         Hawkes parameters for day d come from the OTHER days (leave-one-
         day-out), so no feature uses information from the day it scores.
Stage 3  For each feature and direction (keep trades with f >= x, or f <= x),
         the threshold x is chosen on the other days (max total net bps,
         must keep >= --min-keep of trades) and applied to the held-out
         day. Out-of-sample results are pooled over all held-out days.
         Each rule is scored by its SKILL: net bps beyond a random subset
         of the same size (on a losing baseline, trading less always
         "improves" the sum). A permutation test (features shuffled against
         outcomes, whole selection repeated) gives p_rule and p_family; the
         latter corrects for having tried ~24 rules.
Stage 4  The best rule per theta is re-run through the engine with the gate
         actually blocking (exact, includes knock-on effects on later
         signals), still leave-one-day-out.

Usage:
  python research/v3_analytics_ab.py                       # all days, thetas 5,8,10,15, 5 ms, BTS fees
  python research/v3_analytics_ab.py --thetas 3,5 --latency-ms 5 --fees retail
Needs quotes, trades and book_snapshot_5 for every day (infra/tardis_free_days.py).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from hma_console.analytics.features import AnalyticsDay, combine, fit_day   # noqa: E402
from hma_console.engine import Engine, Profile                              # noqa: E402
from hma_console.feeds.tardis import TardisDay                              # noqa: E402
from hma_console.profiles import SHORT, SYMBOL, VENUES, parse_fees          # noqa: E402

FEATURES = ["hk_endo_sellA", "hk_imbA", "hk_exciteA", "hk_imbB", "hk_exciteB",
            "w2_askA", "touchr_askA", "depth5_askA", "w2_bidB", "touchr_bidB", "depth5_bidB",
            "signal_dev"]


def available_days(root: Path) -> list[str]:
    sets = []
    for v in VENUES:
        for typ in ("quotes", "trades", "book_snapshot_5"):
            sets.append({p.name[:10] for p in (root / v / typ).glob(f"*_{SYMBOL[v]}.csv.gz")})
    return sorted(set.intersection(*sets)) if sets else []


def run_day(root, day, clock, params_for_day, thetas, profile, gate_rule=None, timeout_s=60.0):
    an = AnalyticsDay(root, VENUES, day, clock, params_for_day)

    def gate(t, a, b):
        f = an.features(t, a, b)
        if gate_rule is None:
            return True, f
        feat, op, x = gate_rule
        v = f.get(feat, np.nan)
        if feat == "signal_dev":
            return True, f                     # not available here; never used as exact gate
        if v is None or np.isnan(v):
            return True, f
        return ((v >= x) if op == ">=" else (v <= x)), f

    feed = TardisDay(root, VENUES, day, clock)
    eng = Engine(VENUES, SHORT, [profile], thetas, timeout_s=timeout_s, day=day, gate=gate)
    for t, ups in feed.rows():
        eng.on_row(t, ups)
    eng.finish()
    return eng.trades, eng.gated


def choose_threshold(train: pd.DataFrame, feat: str, op: str, min_keep: float):
    x = train[feat].to_numpy(float)
    net = train["net"].to_numpy(float)
    ok = ~np.isnan(x)
    if ok.sum() < 10:
        return None
    best = (net.sum(), None)                     # baseline: keep everything
    for q in np.arange(0.1, 0.91, 0.1):
        thr = float(np.quantile(x[ok], q))
        keep = np.where(np.isnan(x), True, (x >= thr) if op == ">=" else (x <= thr))
        if keep.sum() < max(5, min_keep * len(x)):
            continue
        s = net[keep].sum()
        if s > best[0]:
            best = (s, thr)
    return best[1]


def summarize(df: pd.DataFrame) -> dict:
    done = df[df.outcome != "missed"]
    return {"signals": len(df), "trades": len(done),
            "net_mean": done.net.mean() if len(done) else np.nan,
            "net_sum": df.net.sum(),
            "win%": 100 * (done.net > 0).mean() if len(done) else np.nan}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="~/hma_data/tardis")
    ap.add_argument("--days")
    ap.add_argument("--clock", choices=["local", "exchange"], default="local")
    ap.add_argument("--thetas", default="5,8,10,15")
    ap.add_argument("--latency-ms", type=float, default=5.0)
    ap.add_argument("--fees", default="bts")
    ap.add_argument("--min-keep", type=float, default=0.2, help="a rule must keep this share of train trades")
    ap.add_argument("--out", default="~/hma_data/results_v3_analytics")
    ap.add_argument("--skip-exact", action="store_true", help="skip stage 4")
    ap.add_argument("--permutations", type=int, default=200, help="shuffles for the null distribution")
    ap.add_argument("--exact", help="also run stage 4 for this rule, e.g. 'w2_askA<=' or 'depth5_askA>='")
    args = ap.parse_args()

    root = Path(args.data).expanduser()
    out = Path(args.out).expanduser(); out.mkdir(parents=True, exist_ok=True)
    cache = out / "cache"
    days = [d.strip() for d in args.days.split(",")] if args.days else available_days(root)
    if not days:
        sys.exit(f"no day has quotes+trades+book_snapshot_5 for all venues under {root}")
    thetas = [float(x) for x in args.thetas.split(",")]
    profile = Profile(f"{args.fees}@{args.latency_ms:g}ms", parse_fees(args.fees), args.latency_ms)
    print(f"days {days} | thetas {thetas} | {profile.name} | clock {args.clock}")
    if len(days) < 2:
        print("[WARN] one day only: Hawkes params and thresholds are IN-SAMPLE")

    # ── stage 1 ──
    print("\n== Stage 1: Hawkes MLE per venue / side / day ==", flush=True)
    fits, rows = {}, []
    for d in days:
        for v in VENUES:
            t0 = time.time()
            fits[(v, d)] = fit_day(root, v, d, args.clock, cache)
            for s, p in fits[(v, d)].items():
                rows.append({"day": d, "venue": SHORT[v], "side": s, "events": p.n_events,
                             "mu/s": p.mu, "branching n": p.branching, "half-life ms": p.half_life_ms})
            print(f"  {d} {SHORT[v]} fitted in {time.time() - t0:.0f}s", flush=True)
    hk = pd.DataFrame(rows)
    with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
        print(hk.to_string(index=False))
    hk.to_csv(out / "hawkes_fits.csv", index=False)

    def params_for(d):
        others = [x for x in days if x != d] or [d]
        return {v: {s: combine([fits[(v, o)][s] for o in others]) for s in ("buy", "sell")} for v in VENUES}

    # ── stage 2 ──
    print("\n== Stage 2: replay with feature tagging (leave-one-day-out Hawkes params) ==", flush=True)
    allt = []
    for d in days:
        t0 = time.time()
        tr, _ = run_day(root, d, args.clock, params_for(d), thetas, profile)
        allt += tr
        print(f"  {d}: {len(tr)} signals in {time.time() - t0:.0f}s", flush=True)
    df = pd.DataFrame(allt)
    if df.empty:
        sys.exit("no signals")
    df["f_signal_dev"] = df["signal_dev"]
    df.to_csv(out / "trades_with_features.csv", index=False)

    # ── stage 3 ──
    print("\n== Stage 3: out-of-sample filter evaluation (threshold chosen on other days) ==")

    def oos_keep(dth, col, op):
        """leave-one-day-out: boolean keep-mask over dth, plus the threshold used per day"""
        keep = np.ones(len(dth), bool)
        rule_by_day = {}
        dayv = dth.day.to_numpy()
        x_all = dth[col].to_numpy(float)
        for d in days:
            tr_m = (dayv != d) if len(days) > 1 else np.ones(len(dth), bool)
            te_m = dayv == d
            thr = choose_threshold(dth[tr_m], col, op, args.min_keep)
            rule_by_day[d] = thr
            if thr is not None:
                x = x_all[te_m]
                keep[te_m] = np.where(np.isnan(x), True, (x >= thr) if op == ">=" else (x <= thr))
        return keep, rule_by_day

    def skill(dth, keep, base_sum):
        return dth.net.to_numpy()[keep].sum() - keep.mean() * base_sum

    rng = np.random.default_rng(12345)
    res, best_rule, all_rbd = [], {}, {}
    for th in thetas:
        dth = df[df.theta == th].reset_index(drop=True)
        if dth.empty:
            continue
        base = summarize(dth)
        rules = [(f"f_{f}", op) for f in FEATURES if f"f_{f}" in dth for op in (">=", "<=")]
        obs = {}
        res.append({"theta": th, "rule": "BASELINE (no filter)", **base, "bad_removed": 0,
                    "good_lost": 0, "skill_bp": 0.0, "p_rule": np.nan, "p_family": np.nan})
        for col, op in rules:
            keep, rbd = oos_keep(dth, col, op)
            obs[(col, op)] = (keep, rbd, skill(dth, keep, base["net_sum"]))
        # permutation null: shuffle the feature rows against (day, net), redo the whole selection
        fcols = [c for c, _ in rules]
        null_rule = {k: [] for k in obs}
        null_max = []
        for _ in range(args.permutations):
            perm = dth.copy()
            perm[fcols] = dth[fcols].to_numpy()[rng.permutation(len(dth))]
            sk = {k: skill(perm, oos_keep(perm, k[0], k[1])[0], base["net_sum"]) for k in obs}
            for k, v in sk.items():
                null_rule[k].append(v)
            null_max.append(max(sk.values()))
        null_max = np.array(null_max)
        cands = []
        for (col, op), (keep, rbd, sk) in obs.items():
            kept, removed = dth[keep], dth[~keep]
            p_rule = (1 + np.sum(np.array(null_rule[(col, op)]) >= sk)) / (1 + args.permutations)
            p_fam = (1 + np.sum(null_max >= sk)) / (1 + args.permutations)
            res.append({"theta": th, "rule": f"{col[2:]} {op} x", **summarize(kept),
                        "bad_removed": int((removed.net < 0).sum()), "good_lost": int((removed.net > 0).sum()),
                        "skill_bp": sk, "p_rule": p_rule, "p_family": p_fam})
            cands.append((sk, p_fam, col[2:], op, rbd))
            all_rbd[(th, col[2:], op)] = rbd
        cands.sort(key=lambda c: -c[0])
        if cands and cands[0][0] > 0 and cands[0][1] <= 0.10:
            best_rule[th] = cands[0][2:]
    R = pd.DataFrame(res)
    with pd.option_context("display.width", 220, "display.max_rows", 500, "display.float_format", "{:.2f}".format):
        for th in thetas:
            sub = R[R.theta == th]
            if sub.empty:
                continue
            head, rest = sub.iloc[:1], sub.iloc[1:].sort_values("skill_bp", ascending=False)
            print(f"\n-- theta {th:g} bp (pooled out-of-sample over {len(days)} held-out day(s), "
                  f"{args.permutations} permutations) --")
            print(pd.concat([head, rest.head(8)]).drop(columns=["theta"]).to_string(index=False))
            if th not in best_rule:
                print("   → no rule beats shuffled features at p_family <= 0.10: no evidence the analytics add value here")
    R.to_csv(out / "filter_oos.csv", index=False)

    # ── stage 4 ──
    exact = {th: r for th, r in best_rule.items()}
    if args.exact:
        import re
        m = re.fullmatch(r"\s*(\w+)\s*(>=|<=)\s*", args.exact)
        if not m:
            sys.exit("--exact must look like 'w2_askA<='")
        for th in thetas:
            if (th, m.group(1), m.group(2)) in all_rbd:
                exact[th] = (m.group(1), m.group(2), all_rbd[(th, m.group(1), m.group(2))])
    best_rule = exact
    if not args.skip_exact and best_rule:
        print("\n== Stage 4: exact re-run with the best rule actually gating (leave-one-day-out) ==", flush=True)
        for th, (feat, op, rule_by_day) in best_rule.items():
            if feat == "signal_dev":
                print(f"  theta {th:g}: best rule is on signal_dev (= a higher theta) -- no gate re-run needed")
                continue
            tr_all, gated = [], 0
            for d in days:
                thr = rule_by_day[d]
                rule = None if thr is None else (feat, op, thr)
                tr, g = run_day(root, d, args.clock, params_for(d), [th], profile, gate_rule=rule)
                tr_all += tr; gated += g
            ex = summarize(pd.DataFrame(tr_all))
            base = summarize(df[df.theta == th])
            print(f"  theta {th:g}: rule {feat} {op} x (x per held-out day: "
                  f"{ {d: (None if v is None else round(v, 3)) for d, v in rule_by_day.items()} })")
            print(f"     baseline : {base['trades']} trades, mean {base['net_mean']:+.2f} bp, sum {base['net_sum']:+.1f} bp")
            print(f"     gated    : {ex['trades']} trades, mean {ex['net_mean']:+.2f} bp, sum {ex['net_sum']:+.1f} bp"
                  f"  ({gated} signals blocked)")
    print(f"\nfiles: {out}/hawkes_fits.csv, trades_with_features.csv, filter_oos.csv")
    print("skill_bp = out-of-sample net_sum minus what a random subset of the same size would earn.\n"
          "p_rule   = share of feature shuffles where this rule did at least as well.\n"
          "p_family = share of shuffles where the BEST of all rules did at least as well (corrects for\n"
          "           trying many rules). Only p_family <= 0.10 counts as evidence; confirm on more days.")


if __name__ == "__main__":
    main()
