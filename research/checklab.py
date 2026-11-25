#!/usr/bin/env python3
"""
checklab.py -- is the crater real? Stress tests of the books the portfolio is made of -- crowd top 50 and top 150,
taker-imbalance flow on the top 100 and top 200, each family with every variant averaged and its directions fixed on
dev exactly as in flowlab / portlab -- and of the portfolio itself.

  timing    the same books traded at 00, 01 (as everywhere so far), 02, 04, 08, 12 UTC and a full day late: how fast
            the edge fades once the day's data has closed
  costs     what each family pays: turnover a year, the round-trip cost that takes it to zero, Sharpe at 5-30 bp
  anatomy   where the money comes from: long vs short leg, price vs funding vs costs, how much the 10 best coins made
            and the books without them, flow by liquidity band (1-50, 51-100, 101-200), Sharpe by half-year
  response  how prices answer the signal day by day after it (rank correlation, and the top-minus-bottom gap 1 to 30
            days later): how long the information lasts and whether it turns back
  haircut   the portfolio (flowlab's saved series, both splits) if the books' true edge is 25 / 50 / 75% smaller than
            held out: yearly return, drawdown, three-year odds of losing a third / half, and how many times the
            growth-optimal (Kelly) size each setting is

  python research/checklab.py all --data ~/projects/marketlab/binance-data --strategy research/crowd_strategy.py
  python research/checklab.py selftest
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

HOUR, DAY = 3_600_000, 86_400_000
HOURS = (0, 1, 2, 4, 8, 12, 24)
COSTS = (5, 9, 15, 20, 30)
LAGS = (1, 2, 3, 5, 7, 10, 14, 21, 30)
HAIRCUTS = (0.0, 0.25, 0.5, 0.75)
SETTINGS = ((0.4, 0.4), (0.5, 0.4), (0.6, 0.4), (0.8, 0.4), (1.0, 0.4), (0.8, 0.0))
FAMS = ("crowd top 50", "crowd top 150", "flow top 100", "flow top 200")
CARRY_DAY = 1.12 ** (1 / 365) - 1
_CTX: dict = {}


# ── the books ───────────────────────────────────────────────────────────────────────────────────────────────────
def crowd_signals(P, inu: np.ndarray) -> dict[str, np.ndarray]:
    """nightlab's "crowd" and "crowd + smart" (portlab wide's crowd families)."""
    ratio = nl._log(P.metrics["count_long_short_ratio"])
    tpos = nl._log(P.metrics["sum_toptrader_long_short_ratio"])
    return {"crowd": -ratio, "crowd + smart": nl._xrank(-ratio, inu) + nl._xrank(tpos - ratio, inu)}


def specs_for(ctx: dict, a, fam: str, inu: np.ndarray | None = None, signs: dict | None = None) -> tuple:
    """[(variant, signal turned to its dev direction, universe, hold, width)] and the directions used. inu replaces the
    family's universe (directions stay those of the family's own universe); signs reuses directions."""
    P, start = ctx["P"], ctx["start"]
    dv, _ = il.periods(a)
    U = int(fam.split()[-1])
    inu_f = ctx["inus"][U]
    inu = inu_f if inu is None else inu
    out, used = [], {}
    if fam.startswith("flow"):
        for L in fl.TI_LENGTHS:
            x = ctx["S"][f"taker imbalance {L}d"][1]
            s = signs[L] if signs else fl.pick_sign(P, x, start, inu_f, dv)
            used[L] = s
            for h, q in itertools.product(fl.HOLDS, fl.WIDTHS):
                out.append((f"{L}d|{h}d|{q:g}", s * x, inu, h, q))
    else:
        for sn, x in crowd_signals(P, inu_f).items():
            if signs:
                s = signs[sn]
            else:
                b = cl.book_bh(P, x, start, inu_f, hold=7, q=0.2, cost_bp=9.0)["net"]
                s = -1.0 if cl.stats(il.per(b, dv)).get("sharpe", 0.0) < 0 else 1.0
            used[sn] = s
            for q, h in itertools.product((0.1, 0.2), (7, 14)):
                out.append((f"{sn}|{q:g}|{h}d", s * x, inu, h, q))
    return out, used


def fam_run(specs: list, P, start: int, pr: np.ndarray | None = None, fu: np.ndarray | None = None,
            cost_bp: float = 9.0) -> dict:
    """Every variant as traded, averaged: daily net, price, funding, cost; long and short legs (after funding, before
    costs); gross; traded gross (x capital a day); and each coin's contribution (days x coins)."""
    pr = P.pr if pr is None else pr
    fu = P.fund if fu is None else fu
    ok = np.isfinite(pr)
    prr, fuu = np.where(ok, pr, 0.0), np.where(ok, fu, 0.0)
    n, m = P.close.shape
    acc = {k: np.zeros(n) for k in ("net", "price", "funding", "cost", "long", "short", "gross")}
    coin = np.zeros((n, m))
    for _, x, inu, h, q in specs:
        R = cl.bh_core(x, inu, prr, fuu, start, hold=h, q=q, cost_bp=cost_bp)
        c = R["pc"] + R["fc"]
        for k in ("net", "price", "funding", "cost"):
            acc[k] += R[k]
        acc["long"] += np.where(R["expo"] > 0, c, 0.0).sum(axis=1)
        acc["short"] += np.where(R["expo"] < 0, c, 0.0).sum(axis=1)
        acc["gross"] += np.abs(R["expo"]).sum(axis=1)
        coin += c
    k_ = max(len(specs), 1)
    idx = pd.DatetimeIndex(P.dates[start:])
    out = {k: pd.Series(v[start:] / k_, index=idx) for k, v in acc.items()}
    out["turn"] = out["cost"] / (cost_bp / 2 / 1e4)
    out["coin"] = coin[start:] / k_
    return out


def at_cost(R: dict, bp: float) -> pd.Series:
    return R["price"] + R["funding"] - R["turn"] * bp / 2 / 1e4


def get_ctx(a) -> dict:
    if not _CTX:
        ctx = fl.flow_ctx(a)
        P = ctx["P"]
        ctx["inus"][150] = cl.universe(P.close, P.qvol, 150)
        ctx["specs"], ctx["signs"], ctx["base"] = {}, {}, {}
        t0 = time.time()
        for f in FAMS:
            ctx["specs"][f], ctx["signs"][f] = specs_for(ctx, a, f)
            ctx["base"][f] = fam_run(ctx["specs"][f], P, ctx["start"])
            print(f"   {f}: {len(ctx['specs'][f])} variants, directions {ctx['signs'][f]} ({time.time() - t0:,.0f} s)",
                  flush=True)
        _CTX.update(ctx)
    return _CTX


def two_cols(s: pd.Series, a) -> dict:
    t = il.two(s, a)
    return {"sharpe dev": t["sharpe dev"], "sharpe held out": t["sharpe held out"], "%/yr held out": t["%/yr held out"],
            "maxDD% held out": t["maxDD% held out"]}


# ── timing ──────────────────────────────────────────────────────────────────────────────────────────────────────
def read_funding(root: Path, s: str) -> tuple[np.ndarray, np.ndarray]:
    fr = root / "um" / "fundingRate" / s / f"{s}-fundingRate.csv"
    if not fr.exists():
        return np.zeros(0, dtype=np.int64), np.zeros(0)
    df = pd.read_csv(fr, usecols=["funding_time", "funding_rate"])
    return df["funding_time"].to_numpy(np.int64), df["funding_rate"].to_numpy(float)


def shift_parts(H: np.ndarray, h0: int, day0: int, n: int, hh: int, use: np.ndarray, m: int,
                funds: dict[int, tuple]) -> tuple[np.ndarray, np.ndarray]:
    """crowdlab.hour_parts at hour hh from hourly opens: the price return from hh on one day to hh on the next (row i
    = from day i at hh to day i+1 at hh), and the funding a long pays in that window."""
    rows = (day0 + 1 + np.arange(n)) * 24 + hh - h0
    price = np.full((n, m), np.nan)
    okr = (rows >= 0) & (rows < len(H))
    price[np.ix_(okr, use)] = H[rows[okr]]
    with np.errstate(all="ignore"):
        pr = price / np.vstack([np.full((1, m), np.nan), price[:-1]]) - 1
    fu = np.zeros((n, m))
    for j, (t, rate) in funds.items():
        i = (t - hh * HOUR) // DAY - day0
        k = (i >= 0) & (i < n)
        np.add.at(fu[:, j], i[k], rate[k])
    return pr, fu


def cmd_timing(a) -> int:
    cl._fmt()
    t0 = time.time()
    print(f"\nTIMING  the books traded at other hours of the next day (UTC; 01 is what every test so far used; 24 = a full "
          f"day late, 00:00 the day after). Directions and universes unchanged; 9 bp a round trip.", flush=True)
    ctx = get_ctx(a)
    P, start = ctx["P"], ctx["start"]
    n, m = P.close.shape
    use = np.array([j for j in range(m) if ctx["inus"][200][start:, j].any()])
    day0 = (pd.Timestamp(P.dates[0]) - pd.Timestamp("1970-01-01")).days
    h0, h1 = day0 * 24, (day0 + n + 2) * 24
    H, _ = il.hourly_opens(ctx["root"], [P.syms[j] for j in use], h0, h1, Path(a.cache).expanduser())
    funds = {j: read_funding(ctx["root"], P.syms[j]) for j in use}
    pr1, fu1 = shift_parts(H, h0, day0, n, 1, use, m, funds)
    a1, b1 = pr1[start:][:, use], P.pr[start:][:, use]
    both = np.isfinite(a1) & np.isfinite(b1)
    same = np.mean(np.abs(a1[both] - b1[both]) < 1e-9) if both.any() else np.nan
    print(f"   check: 01:00 rebuilt from the hourly opens equals the panel's return on {100 * same:.2f}% of "
          f"{both.sum():,} coin-days", flush=True)
    rows = []
    base_h = {}
    for hh in HOURS:
        pr, fu = (pr1, fu1) if hh == 1 else shift_parts(H, h0, day0, n, hh, use, m, funds)
        for f in FAMS:
            R = fam_run(ctx["specs"][f], P, start, pr, fu)
            r = two_cols(R["net"], a)
            if hh == 1:
                base_h[f] = r["sharpe held out"]
            rows.append({"family": f, "hour": hh, **r})
        print(f"   hour {hh:02d} ({time.time() - t0:,.0f} s)", flush=True)
    T = pd.DataFrame(rows)
    T["held-out Sharpe kept vs 01:00 %"] = [100 * s / base_h[f] if base_h[f] else np.nan
                                            for f, s in zip(T.family, T["sharpe held out"])]
    for f in FAMS:
        print(f"\n   {f}")
        print(T[T.family == f].drop(columns="family").to_string(index=False))
    return 0


# ── costs ───────────────────────────────────────────────────────────────────────────────────────────────────────
def cmd_costs(a) -> int:
    cl._fmt()
    print("\nCOSTS  what the families pay (every variant averaged). Turnover = gross traded a year, x capital. "
          "Break-even = the round-trip cost (bp) at which the held-out net return is zero.", flush=True)
    ctx = get_ctx(a)
    _, ho = il.periods(a)
    rows = []
    for f in FAMS:
        R = ctx["base"][f]
        g = il.per(R["price"] + R["funding"], ho)
        t = il.per(R["turn"], ho)
        row = {"family": f, "turnover x/yr": 365 * t.mean(), "gross median": il.per(R["gross"], ho).median(),
               "before costs %/yr arith": 36500 * g.mean(),
               "break-even bp": 2e4 * g.mean() / t.mean() if t.mean() > 0 else np.nan}
        for bp in COSTS:
            row[f"sharpe held out {bp}bp"] = cl.stats(il.per(at_cost(R, bp), ho)).get("sharpe")
        rows.append(row)
    print(pd.DataFrame(rows).to_string(index=False))
    return 0


# ── anatomy ─────────────────────────────────────────────────────────────────────────────────────────────────────
def half_years(s: pd.Series) -> dict:
    out = {}
    for (y, h), g in s.groupby([s.index.year, (s.index.month > 6).astype(int)]):
        st = cl.stats(g)
        out[f"{y}H{h + 1}"] = st.get("sharpe", np.nan)
    return out


def cmd_anatomy(a) -> int:
    cl._fmt()
    t0 = time.time()
    print("\nANATOMY  where the money comes from (every variant averaged, 9 bp a round trip)", flush=True)
    ctx = get_ctx(a)
    P, start = ctx["P"], ctx["start"]
    dv, ho = il.periods(a)
    idx = pd.DatetimeIndex(P.dates[start:])
    hm = np.asarray((idx >= ho[0]) & (idx <= ho[1]))
    rows = []
    for f in FAMS:
        R = ctx["base"][f]
        for lab, pp in (("dev", dv), ("held out", ho)):
            row = {"family": f, "period": lab}
            for k in ("long", "short", "price", "funding", "cost", "net"):
                row[f"{k} %/yr"] = 36500 * il.per(R[k], pp).mean() * (-1 if k == "cost" else 1)
            row["long sharpe"] = cl.stats(il.per(R["long"], pp)).get("sharpe")
            row["short sharpe"] = cl.stats(il.per(R["short"], pp)).get("sharpe")
            rows.append(row)
    print("\n1. legs (arithmetic %/yr; long and short after funding, before costs; cost shown as paid)")
    print(pd.DataFrame(rows).to_string(index=False))

    print("\n2. coins: the share of the held-out gain (after funding, before costs) from the 5 / 10 best coins, the 10 "
          "best and 5 worst, and the family rerun with the 10 best coins taken out of its universe for every day "
          "(a harsh test: that choice is made with hindsight)")
    rows = []
    for f in FAMS:
        R = ctx["base"][f]
        tot = R["coin"][hm].sum(axis=0)
        order = np.argsort(tot)[::-1]
        g = tot.sum()
        best, worst = order[:10], order[::-1][:5]
        mask = np.ones(len(P.syms), dtype=bool)
        mask[best] = False
        sp, _ = specs_for(ctx, a, f, inu=ctx["inus"][int(f.split()[-1])] & mask[None, :], signs=ctx["signs"][f])
        Rx = fam_run(sp, P, start)
        rows.append({"family": f, "top 5 share %": 100 * tot[order[:5]].sum() / g if g > 0 else np.nan,
                     "top 10 share %": 100 * tot[best].sum() / g if g > 0 else np.nan,
                     "sharpe held out": cl.stats(il.per(R["net"], ho)).get("sharpe"),
                     "without top 10: sharpe held out": cl.stats(il.per(Rx["net"], ho)).get("sharpe"),
                     "without top 10: %/yr held out": cl.stats(il.per(Rx["net"], ho)).get("%/yr")})
        print(f"   {f}: best " + ", ".join(f"{P.syms[j].replace('USDT', '')} {100 * tot[j]:+.1f}%" for j in best)
              + "; worst " + ", ".join(f"{P.syms[j].replace('USDT', '')} {100 * tot[j]:+.1f}%" for j in worst)
              + f"  (whole family: {100 * g:+.1f}% of capital, summed)", flush=True)
    print(pd.DataFrame(rows).to_string(index=False))

    print("\n3. flow by liquidity band (directions of the family it comes from)")
    I = ctx["inus"]
    bands = (("1-50", I[50], "flow top 100"), ("51-100", I[100] & ~I[50], "flow top 100"),
             ("101-200", I[200] & ~I[100], "flow top 200"))
    rows, bandret = [], {}
    for lab, inu, f in bands:
        sp, _ = specs_for(ctx, a, f, inu=inu, signs=ctx["signs"][f])
        Rb = fam_run(sp, P, start)
        bandret[lab] = Rb["net"]
        rows.append({"band": lab, **two_cols(Rb["net"], a),
                     "break-even bp": 2e4 * il.per(Rb["price"] + Rb["funding"], ho).mean()
                     / max(il.per(Rb["turn"], ho).mean(), 1e-12)})
    print(pd.DataFrame(rows).to_string(index=False))

    print("\n4. Sharpe by half-year (whole sample; the dev / held-out line is at "
          f"{pd.Timestamp(a.hold_from):%Y-%m-%d}); 'four together' = the four families on equal risk (1 / vol, 120 days)")
    M = np.column_stack([ctx["base"][f]["net"].to_numpy() for f in FAMS])
    mixed, _ = pl.risk_parity(M)
    cols = {f: half_years(ctx["base"][f]["net"]) for f in FAMS}
    cols["four together"] = half_years(pd.Series(mixed, index=idx))
    for lab, s in bandret.items():
        cols[f"flow {lab}"] = half_years(s)
    print(pd.DataFrame(cols).to_string())
    print(f"   ({time.time() - t0:,.0f} s)")
    return 0


# ── response ────────────────────────────────────────────────────────────────────────────────────────────────────
def response_curve(x: np.ndarray, inu: np.ndarray, rr: np.ndarray, lags, q: float = 0.2) -> dict:
    """For each lag k: per day, the rank correlation across coins between the signal on day t and the return of day
    t+k (k = 1 is the first day a book trading at the next 01:00 holds), and the mean return of the top q minus the
    bottom q. Returns {k: (ic per day, gap per day)}."""
    n, m = x.shape
    X = np.where(inu & np.isfinite(x), x, np.nan)
    out = {}
    for k in lags:
        F = np.full((n, m), np.nan)
        F[: n - k] = rr[k:]
        ok = np.isfinite(X) & np.isfinite(F)
        Xr = pd.DataFrame(np.where(ok, X, np.nan)).rank(axis=1, pct=True).to_numpy()
        Fr = pd.DataFrame(np.where(ok, F, np.nan)).rank(axis=1).to_numpy()
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            xa = Xr - np.nanmean(Xr, axis=1, keepdims=True)
            fa = Fr - np.nanmean(Fr, axis=1, keepdims=True)
            ic = np.nansum(xa * fa, axis=1) / np.sqrt(np.nansum(xa ** 2, axis=1) * np.nansum(fa ** 2, axis=1))
            gap = (np.nanmean(np.where(ok & (Xr > 1 - q), F, np.nan), axis=1)
                   - np.nanmean(np.where(ok & (Xr <= q), F, np.nan), axis=1))
        few = ok.sum(axis=1) < 20
        ic[few], gap[few] = np.nan, np.nan
        out[k] = (ic, gap)
    return out


def cmd_response(a) -> int:
    cl._fmt()
    print("\nRESPONSE  how prices answer the signal on the days after it (top 100 for flow, top 50 for the crowd; "
          "signals in their dev direction). IC = mean daily rank correlation x 100; gap = top 20% minus bottom 20%, "
          "bp a day (after funding); cum = the gaps added up from day 1. A gap that turns negative = the move "
          "comes back.", flush=True)
    ctx = get_ctx(a)
    P = ctx["P"]
    dv, ho = il.periods(a)
    idx = pd.DatetimeIndex(P.dates)
    rr = np.where(np.isfinite(P.pr), P.pr - P.fund, np.nan)
    sg = ctx["signs"]
    sigs = {f"taker imbalance {L}d": (sg["flow top 100"][L] * ctx["S"][f"taker imbalance {L}d"][1], ctx["inus"][100])
            for L in (1, 3, 7, 14)}
    for sn, x in crowd_signals(P, ctx["inus"][50]).items():
        sigs[sn] = (sg["crowd top 50"][sn] * x, ctx["inus"][50])
    lags = range(1, max(LAGS) + 1)
    for name, (x, inu) in sigs.items():
        cur = response_curve(x, inu, rr, lags)
        rows = []
        for lab, pp in (("dev", dv), ("held out", ho)):
            msk = np.asarray((idx >= pp[0]) & (idx <= pp[1]))
            row_ic, row_gap, row_cum = {"": f"IC {lab}"}, {"": f"gap {lab}"}, {"": f"cum {lab}"}
            cum = 0.0
            for k in lags:
                ic, gap = cur[k]
                g = np.nanmean(gap[msk]) * 1e4
                cum += g
                if k in LAGS:
                    row_ic[f"d{k}"] = 100 * np.nanmean(ic[msk])
                    row_gap[f"d{k}"] = g
                    row_cum[f"d{k}"] = cum
            rows += [row_ic, row_gap, row_cum]
        print(f"\n   {name}")
        print(pd.DataFrame(rows).to_string(index=False))
    return 0


# ── haircut ─────────────────────────────────────────────────────────────────────────────────────────────────────
def haircut_rows(r: pd.Series, sh: float, cuts=HAIRCUTS, paths: int = 2000) -> list[dict]:
    """The held-out series with its edge (mean return above the carry) cut by each share: same days, same swings, a
    lower drift."""
    ex = r.mean() - sh * CARRY_DAY
    rows = []
    for c in cuts:
        x = (r - c * ex).to_numpy()
        st = pl.period_stats(x[:, None])
        mu = (x.mean() - sh * CARRY_DAY) * 365
        var = x.var() * 365
        p30, p50, mdd = fl.boot_odds(x, paths=paths)
        rows.append({"edge cut %": 100 * c, "%/yr": st["%/yr"][0], "vol%": st["vol%"][0], "maxDD%": st["maxDD%"][0],
                     "sharpe": st["sharpe"][0], "x Kelly": var / mu if mu > 1e-6 else np.inf,
                     "3y P(-30%) %": p30, "3y P(-50%) %": p50, "3y median worst DD%": mdd})
    return rows


def cmd_haircut(a) -> int:
    cl._fmt()
    print("\nHAIRCUT  the portfolio if the true edge is smaller than held out. Same held-out days, same swings, the "
          "mean return above the carry cut by 25 / 50 / 75%. x Kelly = how many times the growth-optimal size the "
          "setting is (1 = optimal; above 2 the long-run growth of the risk part is below zero). Odds from 2,000 "
          "three-year paths of held-out days in 20-day blocks.", flush=True)
    for lab, path, hf in (("split 1", a.series1, a.hold_from), ("split 2", a.series2, a.hold_from2)):
        p = Path(path).expanduser()
        if not p.exists():
            print(f"\n   {lab}: {p} not found (run flowlab port first)")
            continue
        S = pd.read_csv(p, index_col=0, parse_dates=True)
        for port, (tau, sh) in itertools.product(("A", "A'"), SETTINGS):
            col = f"{port}|{tau:g}|{sh:g}"
            if col not in S:
                continue
            r = S[col]
            r = r[(r.index >= pd.Timestamp(hf)) & (r.index <= pd.Timestamp(a.to))].dropna()
            print(f"\n   {lab} (held out from {hf}), {port}, vol target {tau:g}, carry {sh:g}")
            print(pd.DataFrame(haircut_rows(r, sh)).to_string(index=False))
    return 0


# ── all, selftest, main ─────────────────────────────────────────────────────────────────────────────────────────
def cmd_all(a) -> int:
    t0 = time.time()
    rc = 0
    for f in (cmd_haircut, cmd_costs, cmd_anatomy, cmd_response, cmd_timing):
        rc |= f(a)
    print(f"\n   all done in {time.time() - t0:,.0f} s")
    return rc


def cmd_selftest(a) -> int:
    oks = []
    n, m, day0 = 6, 3, 100
    h0 = day0 * 24
    H = np.arange(1.0, (n + 3) * 24 + 1)[:, None] * np.array([1.0, 2.0])[None, :]
    use = np.array([0, 2])
    t = np.array([(day0 + 2) * DAY + 8 * HOUR, (day0 + 2) * DAY])
    pr, fu = shift_parts(H, h0, day0, n, 5, use, m, {0: (t, np.array([0.001, 0.002]))})
    want = ((day0 + 1 + 2) * 24 + 5 - h0 + 1) / ((day0 + 1 + 1) * 24 + 5 - h0 + 1) - 1
    oks.append((f"hour-shifted return: row 2 = from 05:00 of day 2 to 05:00 of day 3 ({pr[2, 0]:.6f} vs {want:.6f}); "
                f"coin 1 (not used) empty", abs(pr[2, 0] - want) < 1e-12 and np.isnan(pr[2, 1]).all()))
    oks.append((f"funding at 08:00 of day 2 falls in row 2 (05->05), the one at 00:00 in row 1: {fu[:, 0].tolist()}",
                abs(fu[2, 0] - 0.001) < 1e-15 and abs(fu[1, 0] - 0.002) < 1e-15))
    rng = np.random.default_rng(5)
    N, M = 400, 40
    x = rng.normal(size=(N, M))
    rr = np.full((N, M), np.nan)
    rr[1:] = 0.01 * x[:-1] + rng.normal(0, 0.01, (N - 1, M))
    cur = response_curve(x, np.ones((N, M), bool), rr, (1, 2))
    ic1, ic2 = np.nanmean(cur[1][0]), np.nanmean(cur[2][0])
    oks.append((f"a signal that moves the next day only: IC day 1 {ic1:.2f} (about 0.68), day 2 {ic2:.3f} (about 0)",
                0.6 < ic1 < 0.76 and abs(ic2) < 0.03))
    r = pd.Series(rng.normal(0.004, 0.02, 700))
    hr = haircut_rows(r, 0.4, cuts=(0.0, 0.5, 1.0), paths=50)
    oks.append((f"haircut: cutting the whole edge leaves only the carry: x Kelly {hr[2]['x Kelly']:.0f} (inf); half the "
                f"edge = twice the Kelly multiple ({hr[0]['x Kelly']:.3f} -> {hr[1]['x Kelly']:.3f})",
                np.isinf(hr[2]["x Kelly"]) and abs(hr[1]["x Kelly"] / hr[0]["x Kelly"] - 2) < 1e-6))

    class FP:
        pass
    P = FP()
    P.close = np.ones((30, 4))
    P.dates = [str(d.date()) for d in pd.date_range("2024-01-01", periods=30)]
    P.pr = np.full((30, 4), 0.01) * np.array([1, -1, 1, -1])[None, :]
    P.fund = np.zeros((30, 4))
    sig = np.tile(np.array([1.0, -1.0, 0.5, -0.5]), (30, 1))
    R1 = fam_run([("v", sig, np.ones((30, 4), bool), 1, 0.5)], P, 5, cost_bp=9.0)
    R2 = fam_run([("v", sig, np.ones((30, 4), bool), 1, 0.5)], P, 5, cost_bp=20.0)
    oks.append((f"costs rescale exactly: the book at 9 bp moved to 20 bp equals the book run at 20 bp "
                f"(max gap {np.abs(at_cost(R1, 20) - R2['net']).max():.1e}); long leg {36500 * R1['long'].mean():.0f}%/yr",
                np.abs(at_cost(R1, 20) - R2["net"]).max() < 1e-15 and R1["long"].iloc[2] > 0 > -R1["short"].iloc[2]))
    for s_, ok in oks:
        print(f"  {'PASS' if ok else 'FAIL'}  {s_}")
    print("ALL PASS" if all(ok for _, ok in oks) else "SOME FAILED")
    return 0 if all(ok for _, ok in oks) else 1


def main() -> int:
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    cmds = {"timing": cmd_timing, "costs": cmd_costs, "anatomy": cmd_anatomy, "response": cmd_response,
            "haircut": cmd_haircut, "all": cmd_all, "selftest": cmd_selftest}
    for name in cmds:
        p = sub.add_parser(name)
        p.add_argument("--strategy", default="research/crowd_strategy.py")
        p.add_argument("--data", default="~/projects/marketlab/binance-data")
        p.add_argument("--cache", default="~/hma_data/crowd")
        p.add_argument("--dev-from", default="2022-01-01")
        p.add_argument("--dev-to", default="2023-12-31")
        p.add_argument("--hold-from", default="2024-01-01")
        p.add_argument("--hold-from2", default="2024-07-01", help="haircut: the second split's held-out start")
        p.add_argument("--to", default="2026-10-31")
        p.add_argument("--warmup", type=int, default=60)
        p.add_argument("--trend-file", default="~/hma_data/report/t2_trend_majors/trend_returns_majors.csv")
        p.add_argument("--trend-vol", type=float, default=40.0)
        p.add_argument("--carry-file", default="")
        p.add_argument("--carry-col", default="")
        p.add_argument("--series1", default="~/hma_data/flow/split1/flow_series.csv")
        p.add_argument("--series2", default="~/hma_data/flow/split2/flow_series.csv")
    a = ap.parse_args()
    return cmds[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
