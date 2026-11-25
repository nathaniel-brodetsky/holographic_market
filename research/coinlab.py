#!/usr/bin/env python3
"""
coinlab.py -- one coin's weight in the whole portfolio. The crowd and flow books go long the same hot coins, so their
positions add up; at a volatility target of 80-100% the mix is levered 7-10x. This rebuilds portfolio A (every family
on equal risk, nothing chosen; flowlab port) coin by coin and asks:

  1. the net position in each coin, all books together, as a share of capital: the largest on a typical day, the 95th
     percentile, the largest ever; how often the books add up rather than offset
  2. the worst day one coin gave the whole portfolio, and how many days one coin cost more than 2% / 5%
  3. the same portfolio with a limit on any one coin's net position (5 / 10 / 20% of capital), set in advance and
     applied every day (a risk rule, not a fit): yearly return, drawdown, the worst coin-day, three-year odds of
     losing a third / half; on dev and held out alike. Trimming back to the limit pays the same 9 bp round trip.

  python research/coinlab.py run --data ~/projects/marketlab/binance-data --strategy research/crowd_strategy.py
  python research/coinlab.py selftest
Nothing here sends orders.
"""
from __future__ import annotations

import argparse
import itertools
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import crowdlab as cl  # noqa: E402
import flowlab as fl  # noqa: E402
import idealab as il  # noqa: E402
import nightlab as nl  # noqa: E402
import portlab as pl  # noqa: E402

TAUS = (0.4, 0.5, 0.6, 0.8, 1.0)
CAPS = (None, 0.20, 0.10, 0.05)
CARRY_DAY = 1.12 ** (1 / 365) - 1


# ── the books, with their positions ─────────────────────────────────────────────────────────────────────────────
def build(a, days: pd.DatetimeIndex, d0: pd.Timestamp) -> tuple[dict, dict, dict]:
    """name -> {"ret": the family's daily return (its variants averaged), "pos": its net position in each coin held
    over each day, days x coins, as a share of the family's capital}; the flow context; portlab's own families (to
    check the rebuild against)."""
    t0 = time.time()
    ref = pl.wide_books(a, days, d0)
    ctx = fl.flow_ctx(a)
    P, start = ctx["P"], ctx["start"]
    m = len(P.syms)
    col = {s: j for j, s in enumerate(P.syms)}
    idx = pd.DatetimeIndex(P.dates[start:]).normalize()
    rows = idx.get_indexer(days)
    okr = rows >= 0

    def on_days(A: np.ndarray) -> np.ndarray:
        out = np.zeros((len(days), m))
        out[okr] = A[rows[okr]]
        return out

    fams = {}
    root_t = Path(a.trend_data).expanduser()
    have = sorted(p.name.split("_perp1h")[0] for p in root_t.glob("*_perp1h.csv.gz"))
    not_btc = set(pl.tl.MAJORS.split(",")) - {"BTC"}
    for fname, syms in (("trend majors", pl.tl.MAJORS.split(",")),
                        ("trend alts", [b for b in have if b not in not_btc])):
        if fname not in ref:
            continue
        D = pl.tl.load_daily(root_t, syms, min_days=365, kind="perp")
        rets, pos, lost = [], np.zeros((len(days), m)), set()
        for rb in (1, 3, 7):
            R = pl.tl.run_trend(D, [0], 0.20, "ls50", 5.0, 4.0, 0.5, fast=20, regime=True, rebal=rb,
                                ensemble=pl.TREND_SIG["brk+ema"], phase="all" if rb > 1 else "start")
            r = R["ret"].copy()
            r.index = pd.DatetimeIndex(r.index).normalize()
            rets.append(r.reindex(days))
            W = R["W"].shift(1)
            W.index = pd.DatetimeIndex(W.index).normalize()
            W = W.reindex(days).fillna(0.0)
            for b in W.columns:
                j = col.get(f"{b}USDT")
                if j is None:
                    lost.add(b)
                    continue
                pos[:, j] += W[b].to_numpy() / 3
        fams[fname] = {"ret": pd.concat(rets, axis=1, sort=True).mean(axis=1), "pos": pos,
                       "note": f"{D['P'].shape[1]} coins" + (f"; not in the panel: {', '.join(sorted(lost))}"
                                                            if lost else "")}

    un, uw = cl.universe(P.close, P.qvol, a.top), cl.universe(P.close, P.qvol, a.top_wide)
    inus = {"n": un, "w": uw, "m": uw & ~un}
    lst = cl.listing_dates(ctx["root"], P.syms)
    dd = np.array(P.dates, dtype="datetime64[D]")
    lt = np.array([np.datetime64(lst[x].date(), "D") if pd.notna(lst[x]) else np.datetime64("1990-01-01", "D")
                   for x in P.syms])
    ages = (dd[:, None] - lt[None, :]).astype(float)
    specs = [(f"crowd top {a.top}", "n", ("crowd", "crowd + smart")),
             (f"crowd top {a.top_wide}", "w", ("crowd", "crowd + smart")),
             (f"crowd {a.top + 1}-{a.top_wide}", "m", ("crowd", "crowd + smart")),
             (f"listing age, trimmed at {a.age_cap:g}x", "n", ("listing age",))]
    dev_m = (idx >= d0) & (idx <= pd.Timestamp(a.dev_to))
    sigs = {}
    for fname, tag, sl in specs:
        if fname not in ref:
            continue
        if tag not in sigs:
            S = nl.build_signals(P, inus[tag], ages)
            sigs[tag] = {k: S[k][1] for k in ("crowd", "crowd + smart", "listing age")}
        inu = inus[tag]
        kw = {"cap": a.age_cap} if fname.startswith("listing age") else {}
        rets, pos, k_ = [], 0.0, 0
        for sn in sl:
            x = sigs[tag][sn]
            b = cl.book_bh(P, x, start, inu, hold=7, q=0.2, cost_bp=9.0, **kw)["net"]
            if cl.stats(pd.Series(b.to_numpy()[dev_m], index=idx[dev_m])).get("sharpe", 0.0) < 0:
                x = -x
            for q, h in itertools.product((0.1, 0.2), (7, 14)):
                R = cl.book_bh(P, x, start, inu, hold=h, q=q, cost_bp=9.0, **kw)
                rets.append(pd.Series(R["net"].to_numpy(), index=idx).reindex(days))
                pos = pos + R["expo"][start:]
                k_ += 1
        fams[fname] = {"ret": pd.concat(rets, axis=1, sort=True).mean(axis=1), "pos": on_days(pos / k_), "note": ""}
        print(f"   {fname} ({time.time() - t0:,.0f} s)", flush=True)

    dv, _ = il.periods(a)
    for U in (100, 200):
        inu = ctx["inus"][U]
        rets, pos, k_ = [], 0.0, 0
        for L in fl.TI_LENGTHS:
            x = ctx["S"][f"taker imbalance {L}d"][1]
            sign = fl.pick_sign(P, x, start, inu, dv)
            for h, q in itertools.product(fl.HOLDS, fl.WIDTHS):
                R = cl.book_bh(P, sign * x, start, inu, hold=h, q=q, cost_bp=9.0)
                rets.append(pd.Series(R["net"].to_numpy(), index=idx).reindex(days))
                pos = pos + R["expo"][start:]
                k_ += 1
        fams[f"flow top {U}"] = {"ret": pd.concat(rets, axis=1, sort=True).mean(axis=1), "pos": on_days(pos / k_),
                                 "note": ""}
        print(f"   flow top {U} ({time.time() - t0:,.0f} s)", flush=True)
    return fams, ctx, ref


# ── exposure and the limit ──────────────────────────────────────────────────────────────────────────────────────
def exposure(k: np.ndarray, w: np.ndarray, pos: list[np.ndarray], sh: float) -> tuple[np.ndarray, np.ndarray]:
    """Net position per coin as a share of capital (days x coins), and the sum of the books' positions taken one by
    one (so gross_books / gross_net says how much they offset)."""
    E = np.zeros_like(pos[0])
    G = np.zeros(pos[0].shape[0])
    for i, p in enumerate(pos):
        part = (1 - sh) * k[:, None] * w[:, i:i + 1] * p
        E += part
        G += np.abs(part).sum(axis=1)
    return E, G


def cap_overlay(E: np.ndarray, rr: np.ndarray, pr: np.ndarray, cap: float, bp: float = 9.0,
                only: np.ndarray | None = None) -> tuple:
    """The portfolio with every coin's net position held within +-cap (only where `only` is True, if given): the
    change in daily P&L, and the change in trading (the capped book trades back to the limit as a position grows),
    charged at half the round-trip bp."""
    Ec = np.clip(E, -cap, cap) if only is None else np.where(only, np.clip(E, -cap, cap), E)
    delta = ((Ec - E) * rr).sum(axis=1)

    def traded(X):
        prev = np.vstack([np.zeros((1, X.shape[1])), X[:-1] * (1 + pr[:-1])])
        return np.abs(X - prev).sum(axis=1)
    tc = (traded(Ec) - traded(E)) * bp / 2 / 1e4
    return delta, tc, Ec


def pstats(r: np.ndarray, days: pd.DatetimeIndex, msk: np.ndarray) -> dict:
    st = pl.period_stats(r[msk][:, None])
    s = pd.Series(r[msk], index=days[msk])
    return {"%/yr": st["%/yr"][0], "vol%": st["vol%"][0], "sharpe": st["sharpe"][0], "maxDD%": st["maxDD%"][0],
            "worst month%": pl.worst_month(s)}


def cmd_run(a) -> int:
    cl._fmt()
    t0 = time.time()
    days = pd.date_range(a.dev_from, a.to, freq="D")
    d0 = pd.Timestamp(a.dev_from) + pd.Timedelta(days=a.warmup)
    dev = np.asarray((days >= d0) & (days <= pd.Timestamp(a.dev_to)))
    hol = np.asarray((days >= pd.Timestamp(a.hold_from)) & (days <= pd.Timestamp(a.to)))
    print(f"COIN  portfolio A coin by coin: every family on equal risk (1 / volatility over 120 days), scaled to the "
          f"volatility target on the last 60 days, at most {a.kmax:g}x, carry share {a.carry:g} at 12%/yr. Dev "
          f"{d0:%Y-%m-%d}..{a.dev_to}, held out {a.hold_from}..{a.to}. Building the books with their positions ...",
          flush=True)
    fams, ctx, ref = build(a, days, d0)
    P, start = ctx["P"], ctx["start"]
    names = list(ref) + ["flow top 100", "flow top 200"]
    names = [n for n in names if n in fams]
    print("\n   check: each rebuilt family against portlab's (largest daily gap; should be 0):")
    for n in names:
        if n in ref:
            g = (fams[n]["ret"] - ref[n]["ret"].mean(axis=1)).abs().max()
            print(f"   {n:<28} {g:.2e}  {fams[n]['note']}")
    idx = pd.DatetimeIndex(P.dates[start:]).normalize()
    rows = idx.get_indexer(days)
    okr = rows >= 0
    ok = np.isfinite(P.pr)
    rr_p = np.where(ok, P.pr - P.fund, 0.0)[start:]
    pr_p = np.where(ok, P.pr, 0.0)[start:]
    rr, pr = np.zeros((len(days), len(P.syms))), np.zeros((len(days), len(P.syms)))
    rr[okr], pr[okr] = rr_p[rows[okr]], pr_p[rows[okr]]
    top20 = np.zeros((len(days), len(P.syms)), dtype=bool)
    top20[okr] = cl.universe(P.close, P.qvol, 20)[start:][rows[okr]]
    M = np.column_stack([fams[n]["ret"].to_numpy() for n in names])
    raw, w = pl.risk_parity(M)
    pos = [fams[n]["pos"] for n in names]
    sh = a.carry
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    summary, capt, worst_rows, big = [], [], [], {}
    for tau in TAUS:
        sc, k = pl.scale_k(raw, tau, a.kmax)
        port = sh * CARRY_DAY + (1 - sh) * sc
        E, G = exposure(k, w, pos, sh)
        cp = E * rr
        net_g = np.abs(E).sum(axis=1)
        mx = np.abs(E).max(axis=1)
        h = hol & (net_g > 0)
        track = np.corrcoef(cp.sum(axis=1)[h], (1 - sh) * sc[h])[0, 1]
        summary.append({"vol target": tau, "largest coin: median day %": 100 * np.median(mx[h]),
                        "95th %": 100 * np.percentile(mx[h], 95), "max %": 100 * mx[h].max(),
                        "coins over 10%: median day": np.median((np.abs(E[h]) > 0.10).sum(axis=1)),
                        "long gross": np.median(np.clip(E[h], 0, None).sum(axis=1)),
                        "short gross": np.median(-np.clip(E[h], None, 0).sum(axis=1)),
                        "books' gross / net gross": np.median(G[h] / net_g[h]),
                        "worst coin-day %": 100 * cp[hol].min(),
                        "coin-days < -2%": int((cp[hol] < -0.02).sum()), "coin-days < -5%": int((cp[hol] < -0.05).sum()),
                        "coin-days > +5%": int((cp[hol] > 0.05).sum()), "rebuild tracks the mix": track})
        tops = np.argsort(np.abs(E[hol]).max(axis=0))[::-1][:8]
        big[tau] = ", ".join(f"{P.syms[j].replace('USDT', '')} {100 * np.abs(E[hol][:, j]).max():.0f}%" for j in tops)
        if tau in (0.5, 0.8, 1.0):
            flat = np.argsort(cp[hol], axis=None)[:6]
            hd = days[hol]
            for fi in flat:
                t, j = np.unravel_index(fi, cp[hol].shape)
                worst_rows.append({"vol target": tau, "day": f"{hd[t]:%Y-%m-%d}", "coin": P.syms[j],
                                   "position %": 100 * E[hol][t, j], "coin move %": 100 * pr[hol][t, j],
                                   "portfolio lost %": 100 * cp[hol][t, j]})
        for cap, scope in [(None, "")] + [(c, sc_) for c in CAPS if c for sc_ in ("every coin", "outside top 20")]:
            if cap is None:
                r, Ec = port, E
            else:
                delta, tc, Ec = cap_overlay(E, rr, pr, cap, only=None if scope == "every coin" else ~top20)
                r = port + delta - tc
            row = {"vol target": tau, "limit per coin": "none" if cap is None else f"{100 * cap:g}%, {scope}"}
            row["sharpe dev"] = pstats(r, days, dev)["sharpe"]
            row.update(pstats(r, days, hol))
            row["worst coin-day %"] = 100 * (Ec * rr)[hol].min()
            p30, p50, mdd = fl.boot_odds(r[hol])
            row.update({"3y P(-30%) %": p30, "3y P(-50%) %": p50, "3y median worst DD%": mdd})
            capt.append(row)
        pd.DataFrame({"largest coin %": 100 * mx, "net gross": net_g}, index=days).to_csv(out / f"coin_exposure_{tau:g}.csv")
        print(f"   vol {tau:g} ({time.time() - t0:,.0f} s)", flush=True)
    print(f"\n1-2. the net position in one coin, all books together, held out (share of capital; carry share {sh:g}); "
          f"books' gross / net gross: 1 = every book on the same side of each coin, higher = they offset")
    print(pd.DataFrame(summary).to_string(index=False))
    print("\n   the coins with the largest held-out position:")
    for tau, s in big.items():
        print(f"   vol {tau:g}: {s}")
    print("\n   the worst coin-days held out:")
    print(pd.DataFrame(worst_rows).to_string(index=False))
    print(f"\n3. a limit on any one coin's net position, set in advance, applied every day, to every coin or only to "
          f"those outside the 20 most traded that day (30-day volume; the majors left to the trend books); trims pay "
          f"9 bp a round trip; held out unless marked dev; odds from 2,000 three-year paths of held-out days in 20-day blocks")
    print(pd.DataFrame(capt).to_string(index=False))
    print(f"\n   done in {time.time() - t0:,.0f} s; the daily largest position per target in {out}")
    return 0


def cmd_selftest(a) -> int:
    oks = []
    k = np.array([2.0, 2.0])
    w = np.array([[0.5, 0.5], [0.5, 0.5]])
    p1 = np.array([[0.1, -0.1], [0.1, -0.1]])
    p2 = np.array([[0.1, 0.1], [0.1, 0.1]])
    E, G = exposure(k, w, [p1, p2], 0.5)
    oks.append((f"two books long coin 1 add up ({E[0, 0]:.2f}, 0.10), opposite on coin 2 cancel ({E[0, 1]:.2f}); "
                f"books' gross / net = {G[0] / np.abs(E[0]).sum():.1f} (2.0)",
                abs(E[0, 0] - 0.1) < 1e-12 and abs(E[0, 1]) < 1e-12 and abs(G[0] / np.abs(E[0]).sum() - 2) < 1e-12))
    E = np.array([[0.30, 0.02], [0.30, 0.02], [0.30, 0.02]])
    rr = np.array([[0.5, 0.1], [0.0, 0.0], [0.0, 0.0]])
    pr = rr.copy()
    d, tc, Ec = cap_overlay(E, rr, pr, 0.10)
    oks.append((f"a 30% position limited to 10% gives up 20% x a 50% jump = {d[0]:.2f} (-0.10); the small one untouched",
                abs(d[0] + 0.10) < 1e-12 and Ec[0, 1] == 0.02))
    d2, _, Ec2 = cap_overlay(E, rr, pr, 0.10, only=np.array([[False, True]] * 3))
    oks.append(("a limit that applies only outside the top 20 leaves a top-20 coin alone", d2[0] == 0 and Ec2[0, 0] == 0.30))
    oks.append((f"after the jump the uncapped book drifts to 45% and trades back to 30%, the capped one from 15% to 10%: "
                f"the trading difference on day 2 is {tc[1] * 1e4:.2f} bp (-0.45)", abs(tc[1] * 1e4 + 0.45) < 1e-9))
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
        p.add_argument("--kmax", type=float, default=10.0)
        p.add_argument("--carry", type=float, default=0.4, help="the carry share (the goal table's setting)")
        p.add_argument("--out", default="~/hma_data/check")
    a = ap.parse_args()
    return cmds[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
