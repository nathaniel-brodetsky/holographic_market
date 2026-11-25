#!/usr/bin/env python3
"""
flowlab.py -- the order-flow vein dug wide, then put in the portfolio. Same honesty as before: direction and
settings fixed on dev, read held out, every variant counted, families read with every variant averaged (nothing
chosen), and everything twice (two dev / held-out splits, from the run script).

  flow   ~360 books: 15 order-flow signals x 3 universes (the 50 / 100 / 200 most traded perpetuals) x holds of 1, 3,
         7, 14 days x 10 or 20% a side; each signal's direction fixed on dev (3-day hold, 20% a side, per universe).
         Read: each signal family (its 8 variants averaged), the dev pick (deflated), the families' correlations
         with each other and with the crowd and trend books, and by market regime (the dev-fitted two-state model).
  port   the portfolio with the new books: trend majors and alts, crowd top 50 / top 150 / 51-150, listing age (as
         portlab wide builds them) and taker-imbalance flow on the top 100 and top 200 (every imbalance length,
         hold and width averaged); the crowd families also in a regime-cut form (size x (1 - yesterday's probability
         of the turbulent state)). Every subset on equal risk, volatility targets to 100%, at most --kmax x. The
         price of 100, 150, 200 and 300% a year held out: drawdown, worst month, gross, market impact at $0.25-10M,
         and the three-year odds of ever losing a third or half (held-out days resampled in 20-day blocks).

  python research/flowlab.py flow --data ~/projects/marketlab/binance-data --strategy research/crowd_strategy.py
  python research/flowlab.py port --data ~/projects/marketlab/binance-data --strategy research/crowd_strategy.py
  python research/flowlab.py selftest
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
import idealab2 as il2  # noqa: E402
import nightlab as nl  # noqa: E402
import portlab as pl  # noqa: E402

DAY = 86_400_000
UNIVERSES = (50, 100, 200)
HOLDS = (1, 3, 7, 14)
WIDTHS = (0.1, 0.2)
TI_LENGTHS = (1, 2, 3, 5, 7, 14)
TARGETS = (0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0)
SHARES = (0.0, 0.2, 0.4)
CAPS = (0.25e6, 1e6, 3e6, 10e6)
GOALS = (100, 150, 200, 300)


# ── data and signals ────────────────────────────────────────────────────────────────────────────────────────────
def daily_flow2(root: Path, syms: list[str], day0: int, ndays: int, cache: Path) -> dict[str, np.ndarray]:
    """Per coin-day sums from the 1h klines: quote volume, taker buy quote volume, trades; and the same two volumes
    over the day's last 8 hours (16-24 UTC). Cached."""
    cf = cache / f"flow2_{day0}_{ndays}_{len(syms)}.npz"
    keys = ("qv", "tbq", "cnt", "qv8", "tbq8")
    if cf.exists():
        z = np.load(cf, allow_pickle=False)
        if list(map(str, z["syms"])) == syms:
            return {k: z[k] for k in keys}
    out = {k: np.zeros((ndays, len(syms))) for k in keys}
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
                        q, tb = float(r[7]), float(r[10])
                        out["qv"][d, j] += q
                        out["tbq"][d, j] += tb
                        out["cnt"][d, j] += float(r[8])
                        if (t % DAY) // 3_600_000 >= 16:
                            out["qv8"][d, j] += q
                            out["tbq8"][d, j] += tb
                        seen[d, j] = True
        if (j + 1) % 100 == 0:
            print(f"   read the hourly klines' flow of {j + 1} of {len(syms)} coins", flush=True)
    for x in out.values():
        x[~seen] = np.nan
    cache.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cf, syms=np.array(syms), **out)
    return out


def flow_signals(F: dict, use: np.ndarray, P, mask: np.ndarray) -> dict[str, tuple[str, np.ndarray]]:
    m = len(P.syms)
    qv, tbq, qv8, tbq8 = (il2.to_panel(F[k], use, m) for k in ("qv", "tbq", "qv8", "tbq8"))
    S = {}
    for L in TI_LENGTHS:
        S[f"taker imbalance {L}d"] = (f"(taker buys - sells) / volume over {L} days", il2.taker_imbalance(qv, tbq, L))
    with np.errstate(all="ignore"):
        for L in (1, 3, 7):
            ti = il2.taker_imbalance(qv, tbq, L)
            mu = il.shift(il2.roll_mean(ti, 90, 60), 1)
            sd = il.shift(pd.DataFrame(ti).rolling(90, min_periods=60).std().to_numpy(), 1)
            S[f"imbalance z {L}d"] = (f"{L}-day imbalance against the coin's own last 90 days (z-score)", (ti - mu) / sd)
            adv = il.shift(il2.roll_mean(qv, 30), 1)
            S[f"flow intensity {L}d"] = (f"net taker buying over {L} days / the coin's average day's volume",
                                         il2.roll_sum(2 * tbq - qv, L) / adv)
        S["late-day imbalance"] = ("imbalance over the day's last 8 hours, 16-24 UTC", (2 * tbq8 - qv8) / qv8)
    ti3 = S["taker imbalance 3d"][1]
    S["imbalance beyond the price 3d"] = ("3-day imbalance less what the 3-day return explains, across coins",
                                          cl.residual_signal(ti3, [cl.past_return(P.close, 3)], mask))
    crowd = -nl._log(P.metrics["count_long_short_ratio"])
    S["imbalance + crowd"] = ("ranks of the 3-day imbalance and the crowd signal, averaged",
                              nl._xrank(ti3, mask) + nl._xrank(crowd, mask))
    return S


def regime(ctx: dict, a) -> pd.Series:
    """P(turbulent | up to day t) of the 50 most traded, equal weight; the two-state model fitted on dev only."""
    P, idx, inu = ctx["P"], ctx["idx"], ctx["inu50"]
    ok = np.isfinite(P.pr)
    with np.errstate(all="ignore"):
        mkt = pd.Series(np.nanmean(np.where(inu & ok, P.pr, np.nan), axis=1), index=idx)
    dv, _ = il.periods(a)
    m = il2.hmm_fit(il.per(mkt, dv).dropna().to_numpy())
    return pd.Series(il2.hmm_filter(mkt.to_numpy(), m), index=idx)


def flow_ctx(a) -> dict:
    ctx = il.ctx_panel(a)
    P, start = ctx["P"], ctx["start"]
    ctx["inu200"] = cl.universe(P.close, P.qvol, 200)
    use = np.array([j for j in range(len(P.syms)) if ctx["inu200"][start:, j].any()])
    syms = [P.syms[j] for j in use]
    day0 = (pd.Timestamp(P.dates[0]) - pd.Timestamp("1970-01-01")).days
    print(f"   the 1h klines' flow of the {len(syms)} coins ever among the 200 most traded ...", flush=True)
    F = daily_flow2(ctx["root"], syms, day0, len(P.dates), Path(a.cache).expanduser())
    ctx["S"] = flow_signals(F, use, P, ctx["inu200"])
    ctx["inus"] = {50: ctx["inu50"], 100: ctx["inu100"], 200: ctx["inu200"]}
    ti, cr = ctx["S"]["taker imbalance 1d"][1], P.metrics["count_long_short_ratio"]
    for U, inu in ctx["inus"].items():
        n_c = int(np.median(inu[start:].sum(axis=1)))
        n_t = int(np.median((inu & np.isfinite(ti))[start:].sum(axis=1)))
        n_r = int(np.median((inu & np.isfinite(cr))[start:].sum(axis=1)))
        print(f"   top {U}: on a median day {n_t} of its {n_c} coins have taker data, {n_r} a long/short reading"
              + (" -- LOW: books here trade only the covered coins, and which are covered may depend on later "
                 "volume" if n_t < 0.9 * n_c else ""), flush=True)
    return ctx


def pick_sign(P, x: np.ndarray, start: int, inu: np.ndarray, dv) -> float:
    """The signal's direction, fixed on dev: whichever of following and fading it had the higher dev Sharpe (3-day
    hold, 20% a side, as traded). Both are tried because costs make a book's two directions lose together."""
    sr = [cl.stats(il.per(cl.book_bh(P, sg * x, start, inu, hold=3, q=0.2, cost_bp=9.0)["net"], dv)).get("sharpe", -9)
          for sg in (1.0, -1.0)]
    return 1.0 if sr[0] >= sr[1] else -1.0


# ── flow ────────────────────────────────────────────────────────────────────────────────────────────────────────
def cmd_flow(a) -> int:
    cl._fmt()
    t0 = time.time()
    print(f"FLOW  order flow dug wide: {len(TI_LENGTHS) + 9} signals x universes {UNIVERSES} x holds {HOLDS} x widths "
          f"{WIDTHS}; as traded, 9 bp a round trip; direction fixed on dev per signal and universe.", flush=True)
    ctx = flow_ctx(a)
    P, start, S = ctx["P"], ctx["start"], ctx["S"]
    dv, ho = il.periods(a)
    rows, series, fams, gross, frows = [], {}, {}, {}, []
    for (name, (desc, x)), U in itertools.product(S.items(), UNIVERSES):
        inu = ctx["inus"][U]
        sign = pick_sign(P, x, start, inu, dv)
        tag = name + ("" if sign > 0 else " (faded)")
        vs, hs, gs = [], [], []
        for h, q in itertools.product(HOLDS, WIDTHS):
            R = cl.book_bh(P, sign * x, start, inu, hold=h, q=q, cost_bp=9.0)
            s = R["net"]
            gs.append(pd.Series(np.abs(R["expo"]).sum(axis=1)[start:], index=s.index))
            k = f"{tag}, top {U}, {q:.0%} a side, {h}d"
            series[k] = s
            r = {"variant": k, **il.two(s, a)}
            rows.append(r)
            vs.append(s)
            hs.append(r["sharpe held out"])
        ens = pd.concat(vs, axis=1, sort=True).mean(axis=1)
        fams[(tag, U)] = ens
        gross[(tag, U)] = pd.concat(gs, axis=1, sort=True).mean(axis=1)
        frows.append({"signal": tag, "top": U, **il.two(ens, a),
                      "variants positive held out %": 100 * np.mean(np.array(hs) > 0)})
        print(f"   {name}, top {U} ({time.time() - t0:,.0f} s)", flush=True)
    FR = pd.DataFrame(frows).sort_values("sharpe dev", ascending=False)
    print(f"\n1. each signal family (its {len(HOLDS) * len(WIDTHS)} variants averaged: nothing chosen), by dev Sharpe")
    print(FR.to_string(index=False))
    print("\n   what each signal is:")
    for name, (desc, _) in S.items():
        print(f"   {name:<30} {desc}")
    print(f"\n2. every variant ({len(rows)}), the best by dev Sharpe, read held out")
    Z = il.choose_and_read(rows, series, a, "flow books")
    if len(Z):
        il.next_to_books(series[Z.iloc[0]["variant"]], a, ctx, "the dev pick")

    E = pd.DataFrame({f"{n} | {U}": s for (n, U), s in fams.items() if U == 100}).sort_index()
    x = -nl._log(ctx["P"].metrics["count_long_short_ratio"])
    E["CROWD book"] = cl.book_bh(P, x, start, ctx["inu50"], hold=7, q=0.2, cost_bp=9.0)["net"]
    tr, _ = cl.our_books(a)
    if tr is not None:
        tr = tr.copy()
        tr.index = pd.DatetimeIndex(tr.index).normalize()
        E["TREND book"] = tr
    C = il.per(E.dropna(how="all"), ho).corr()
    print("\n3. held-out correlation of the top-100 families with the crowd and trend books (how much is new):")
    print(C[["CROWD book"] + (["TREND book"] if "TREND book" in C else [])].drop(
        index=[c for c in ("CROWD book", "TREND book") if c in C.index]).to_string())

    pt = regime(ctx, a)
    rows = []
    for (n, U), s in fams.items():
        if U != 100:
            continue
        J = pd.concat({"p": pt.shift(1), "b": s, "g": gross[(n, U)]}, axis=1, sort=True).dropna()
        row = {"family (top 100)": n}
        for pname, pp in (("dev", dv), ("held out", ho)):
            Jp = il.per(J, pp)
            for lab, mm in (("calm", Jp.p <= 0.5), ("turbulent", Jp.p > 0.5)):
                row[f"sharpe {lab} {pname}"] = cl.stats(Jp.b[mm]).get("sharpe") if mm.sum() > 30 else np.nan
        cut = (1 - J.p) * J.b - resize_cost((1 - J.p).to_numpy(), J.g)
        row["regime-cut sharpe held out"] = cl.stats(il.per(cut, ho)).get("sharpe")
        row["as is held out"] = cl.stats(il.per(J.b, ho)).get("sharpe")
        rows.append(row)
    print("\n4. the families by yesterday's market regime (two-state model fitted on dev), and cut by P(turbulent)")
    print(pd.DataFrame(rows).to_string(index=False))
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({f"{n}|{U}": s for (n, U), s in fams.items()}).to_csv(out / "flow_families.csv")
    print(f"\n   done in {time.time() - t0:,.0f} s; the families' daily returns in {out / 'flow_families.csv'}")
    return 0


# ── port ────────────────────────────────────────────────────────────────────────────────────────────────────────
def flow_family(ctx: dict, U: int, days: pd.DatetimeIndex, a) -> dict:
    """Taker imbalance over every length, hold and width on the top U, direction fixed on dev per length; as traded
    (returns, gross) and the fixed-weight trades' impact load."""
    P, start = ctx["P"], ctx["start"]
    inu = ctx["inus"][U]
    dv, _ = il.periods(a)
    idx = pd.DatetimeIndex(P.dates[start:]).normalize()
    lr = np.log(P.close / np.vstack([np.full((1, P.close.shape[1]), np.nan), P.close[:-1]]))
    sig = pd.DataFrame(lr).rolling(30, min_periods=20).std().to_numpy()
    vol = cl.trailing_mean(P.qvol, 30)
    sig_p, vol_p = il.shift(sig, 1), il.shift(vol, 1)
    rets, gros, As, faded = {}, {}, {}, []
    for L in TI_LENGTHS:
        x = ctx["S"][f"taker imbalance {L}d"][1]
        sign = pick_sign(P, x, start, inu, dv)
        if sign < 0:
            faded.append(f"{L}d")
        for h, q in itertools.product(HOLDS, WIDTHS):
            R = cl.book_bh(P, sign * x, start, inu, hold=h, q=q, cost_bp=9.0)
            k = f"{L}d|{h}d|{q:g}"
            rets[k] = pd.Series(R["net"].to_numpy(), index=idx).reindex(days)
            gros[k] = pd.Series(np.abs(R["expo"]).sum(axis=1)[start:], index=idx).reindex(days)
            held = cl.holdings(sign * x, inu, start, h, q)[0]
            As[k] = pd.Series(pl.impact_load(held, sig_p, vol_p)[start:], index=idx).reindex(days)
    return {"ret": pd.DataFrame(rets), "gross": pd.DataFrame(gros), "A": pd.DataFrame(As),
            "note": f"taker imbalance over {TI_LENGTHS} days x holds {HOLDS} x widths {WIDTHS}, top {U}"
                    + (f"; faded on dev: {', '.join(faded)}" if faded else "")}


def resize_cost(c, G: pd.Series, cost_bp: float = 9.0) -> pd.Series | float:
    """Resizing a book by a daily factor c trades |c_t - c_t-1| of its gross; half a round trip's cost on that."""
    if np.isscalar(c):
        return 0.0
    dc = np.abs(np.diff(np.asarray(c, float), prepend=float(np.asarray(c)[0])))
    return pd.Series(dc * np.nan_to_num(G.to_numpy()) * cost_bp / 2 / 1e4, index=G.index)


def overlay(Mp: np.ndarray, Mc: np.ndarray, mode: str, tau: float, kmax: float) -> tuple:
    """The sleeve: books on equal risk, scaled to the volatility target. Weights and scale always come from the books
    as they are; in the regime-cut mode the cut books' returns then replace theirs, so the cut only takes exposure
    off and is never levered back up (1 / volatility and the target would otherwise undo it).
    Returns (the scaled daily return, k, the weights)."""
    rawp, w = pl.risk_parity(Mp)
    sc, k = pl.scale_k(rawp, tau, kmax)
    if mode == "cut":
        rawc = (w * np.where(np.isfinite(Mc), Mc, 0.0)).sum(axis=1)
        sc = sc + k * (rawc - rawp)
    return sc, k, w


def boot_odds(r: np.ndarray, years: int = 3, paths: int = 2000, block: int = 20, seed: int = 11) -> tuple:
    """Held-out days resampled in blocks into `paths` paths of `years`: share ever at or below 0.7 and 0.5 of the
    start, and the median worst drawdown."""
    rng = np.random.default_rng(seed)
    n, L = len(r), 365 * years
    lows, mdds = np.empty(paths), np.empty(paths)
    for i in range(paths):
        st = rng.integers(0, n, int(np.ceil(L / block)))
        ix = ((st[:, None] + np.arange(block)[None, :]) % n).ravel()[:L]
        eq = np.cumprod(1 + r[ix])
        lows[i] = eq.min()
        mdds[i] = (eq / np.maximum.accumulate(eq) - 1).min()
    return 100 * (lows <= 0.7).mean(), 100 * (lows <= 0.5).mean(), 100 * np.median(mdds)


def cmd_port(a) -> int:
    cl._fmt()
    t0 = time.time()
    days = pd.date_range(a.dev_from, a.to, freq="D")
    d0 = pd.Timestamp(a.dev_from) + pd.Timedelta(days=a.warmup)
    dev = (days >= d0) & (days <= pd.Timestamp(a.dev_to))
    hol = (days >= pd.Timestamp(a.hold_from)) & (days <= pd.Timestamp(a.to))
    print(f"PORT  the portfolio with the flow books. Chosen on {d0:%Y-%m-%d}..{a.dev_to}, read on {a.hold_from}..{a.to}. "
          f"Families on equal risk (1 / volatility over 120 days), scaled to a volatility target on the last 60 days, "
          f"at most {a.kmax:g}x; carry 12%/yr on its share. Building ...", flush=True)
    fams = pl.wide_books(a, days, d0)
    ctx = flow_ctx(a)
    for U in (100, 200):
        fams[f"flow top {U}"] = flow_family(ctx, U, days, a)
        print(f"   flow top {U} ({time.time() - t0:,.0f} s)", flush=True)
    pt = regime(ctx, a).reindex(days)
    cutf = (1 - pt.shift(1)).fillna(1.0).to_numpy()
    names = list(fams)
    crowdish = [n for n in names if n.startswith("crowd")]
    FB, FG, FA = {"plain": {}, "cut": {}}, {"plain": {}, "cut": {}}, {"plain": {}, "cut": {}}
    for fn in names:
        R, G = fams[fn]["ret"].mean(axis=1), fams[fn]["gross"].mean(axis=1)
        A_ = fams[fn]["A"].mean(axis=1) if fams[fn]["A"] is not None else None
        for mode in ("plain", "cut"):
            c = cutf if (mode == "cut" and fn in crowdish) else 1.0
            FB[mode][fn] = R * c - resize_cost(c, G)
            FG[mode][fn] = G * c
            if A_ is not None:
                FA[mode][fn] = A_ * np.power(c, 1.5)
    rows = []
    for mode in ("plain", "cut"):
        for fn in names:
            if mode == "cut" and fn not in crowdish:
                continue
            r = np.nan_to_num(FB[mode][fn].to_numpy())
            d_, h_ = pl.period_stats(r[dev][:, None]), pl.period_stats(r[hol][:, None])
            rows.append({"family": fn + (" (regime-cut)" if mode == "cut" else ""), "sharpe dev": d_["sharpe"][0],
                         "sharpe held out": h_["sharpe"][0], "%/yr held out": h_["%/yr"][0],
                         "vol% held out": h_["vol%"][0], "maxDD% held out": h_["maxDD%"][0]})
    print(f"\n1. the families (every variant averaged), held out; and the crowd families cut by the regime")
    print(pd.DataFrame(rows).to_string(index=False))
    print("\n   held-out correlations:")
    print(il.per(pd.DataFrame(FB["plain"]), (pd.Timestamp(a.hold_from), pd.Timestamp(a.to))).corr().round(2).to_string())

    nf = len(names)
    subsets = [tuple(i for i in range(nf) if m_ >> i & 1) for m_ in range(1, 2 ** nf)]
    keys, cols = [], []
    Mp = np.column_stack([FB["plain"][fn].to_numpy() for fn in names])
    Mc = np.column_stack([FB["cut"][fn].to_numpy() for fn in names])
    for ss in subsets:
        modes = ("plain", "cut") if any(names[i] in crowdish for i in ss) else ("plain",)
        for mode in modes:
            for tau in TARGETS:
                keys.append((mode, ss, tau))
                cols.append(overlay(Mp[:, ss], Mc[:, ss], mode, tau, a.kmax)[0].astype(np.float32))
    S = np.column_stack(cols)
    del cols
    print(f"\n   {S.shape[1]:,} sleeves ({time.time() - t0:,.0f} s)", flush=True)
    cd = (1 + 12 / 100) ** (1 / 365) - 1
    parts = []
    for sh in SHARES:
        blk = {}
        for lab, msk in (("dev", dev), ("held out", hol)):
            st = pl.period_stats(sh * cd + (1 - sh) * S[msk].astype(np.float64))
            for k_, v in st.items():
                blk[f"{k_} {lab}"] = v
        df = pd.DataFrame(blk)
        df["carry"] = sh
        df["j"] = np.arange(S.shape[1])
        parts.append(df)
    W = pd.concat(parts, ignore_index=True)
    W["mode"] = [keys[j][0] for j in W.j]
    W["books"] = [" + ".join(names[i] for i in keys[j][1]) for j in W.j]
    W["n"] = [len(keys[j][1]) for j in W.j]
    W["vol target"] = [keys[j][2] for j in W.j]
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    W.to_csv(out / "flow_portfolios.csv.gz", index=False)
    base = W[(W["vol target"] == 0.4) & (W.carry == 0)]
    print(f"\n2. does each book add? Average over every subset with that many families (vol 40%, no carry):")
    print(base.groupby(["mode", "n"])[["sharpe dev", "sharpe held out", "%/yr held out", "maxDD% held out"]].mean()
          .to_string())

    full = len(subsets) - 1
    by_dev = base.sort_values("sharpe dev", ascending=False)
    bj = int(by_dev.iloc[0].j)
    choices = {"A  every family, nothing chosen": ("plain", subsets[full]),
               "A' every family, the crowd regime-cut": ("cut", subsets[full]),
               "B  the subset and mode with the best dev Sharpe": (keys[bj][0], keys[bj][1])}
    hs = pd.Timestamp(a.hold_from)
    qstarts = [hs] + [q for q in pd.date_range(hs, a.to, freq="QS") if q > hs]
    first_ok = int(np.argmax(days >= d0))
    series, reach = {}, []
    print(f"\n3. the portfolios held out at each volatility target and carry share (D = walk-forward: each quarter the 5 "
          f"subsets, either mode, with the best Sharpe over the previous two years, averaged)")
    for label in list(choices) + ["D  walk-forward over every subset and mode"]:
        rows = []
        for tau in TARGETS:
            if label.startswith("D"):
                jj = [j for j, kk in enumerate(keys) if kk[2] == tau]
                _, sl, _ = pl.walk_forward(S[:, jj].astype(np.float64), days, qstarts, first_ok, top=5)
                books = "changes each quarter"
            else:
                mode, ss = choices[label]
                sl = S[:, keys.index((mode, ss, tau))].astype(np.float64)
                books = f"{' + '.join(names[i] for i in ss)} ({mode})"
            for sh in SHARES:
                r = pd.Series(sh * cd + (1 - sh) * sl, index=days)
                h = r[hol]
                st = pl.period_stats(h.to_numpy()[:, None])
                row = {"vol target": tau, "carry": sh, "%/yr": st["%/yr"][0], "vol%": st["vol%"][0],
                       "sharpe": st["sharpe"][0], "maxDD%": st["maxDD%"][0], "worst month%": pl.worst_month(h)}
                row.update(pl.by_year(r[days >= d0]))
                rows.append(row)
                series[(label[:2].strip(), tau, sh)] = r
                reach.append({"portfolio": label[:2].strip(), "vol target": tau, "carry": sh, "%/yr": st["%/yr"][0],
                              "maxDD%": st["maxDD%"][0]})
        print(f"\n   {label}: {books}")
        print(pd.DataFrame(rows).to_string(index=False))
    pd.DataFrame({f"{k[0]}|{k[1]:g}|{k[2]:g}": v for k, v in series.items()}).to_csv(out / "flow_series.csv")
    RC = pd.DataFrame(reach)
    print("\n4. the price of each goal held out: the setting with the smallest drawdown that made it; with the three-"
          "year odds of ever losing a third / half (held-out days resampled in 20-day blocks, 2,000 paths). A price "
          "list read on the held-out years, not a choice; before market impact (section 5 has it). A and A' chose "
          "nothing; B chose its families on dev, D chooses every quarter on the two years before")
    rows = []
    for goal, pn in itertools.product(GOALS, ("A", "A'", "B", "D")):
        g = RC[(RC.portfolio == pn) & (RC["%/yr"] >= goal)].sort_values("maxDD%", ascending=False)
        if g.empty:
            rows.append({"goal %/yr": goal, "portfolio": pn, "setting": "not reached"})
            continue
        b = g.iloc[0]
        r = series[(pn, b["vol target"], b["carry"])][hol].to_numpy()
        p30, p50, mdd = boot_odds(r)
        rows.append({"goal %/yr": goal, "portfolio": pn, "setting": f"vol {b['vol target']:g}, carry {b['carry']:g}",
                     "%/yr": b["%/yr"], "maxDD%": b["maxDD%"], "3y P(-30%) %": p30, "3y P(-50%) %": p50,
                     "3y median worst DD%": mdd})
    print(pd.DataFrame(rows).to_string(index=False))

    print(f"\n5. leverage and capacity, held out, carry 20%: the mix's scale k, the gross of the risk books (x capital; "
          f"the carry legs on top) and the yearly return after market impact (Y 0.5) at each capital; impact on the "
          f"crowd-type and flow books (the trend books' not modelled)")
    for label in choices:
        mode, ss = choices[label]
        fsel = [names[i] for i in ss]
        Mp = np.column_stack([FB["plain"][fn].to_numpy() for fn in fsel])
        Mc = np.column_stack([FB[mode][fn].to_numpy() for fn in fsel])
        Gm = np.column_stack([np.nan_to_num(FG[mode][fn].to_numpy()) for fn in fsel])
        Am = np.column_stack([np.nan_to_num(FA[mode][fn].to_numpy()) if fn in FA[mode] else np.zeros(len(days))
                              for fn in fsel])
        rows = []
        sh = 0.2
        for tau in TARGETS:
            sc, k, w = overlay(Mp, Mc, mode, tau, a.kmax)
            port = sh * cd + (1 - sh) * sc
            share = (1 - sh) * k[:, None] * w
            gross = (share * Gm).sum(axis=1)[hol]
            row = {"vol target": tau, "k median": np.median(k[hol]), "at cap %": 100 * (k[hol] >= a.kmax - 1e-9).mean(),
                   "gross median": np.median(gross), "gross 95th": np.percentile(gross, 95), "gross max": gross.max(),
                   "%/yr no impact": pl.period_stats(port[hol][:, None])["%/yr"][0]}
            for cap in CAPS:
                imp = (share * Am * np.sqrt(np.maximum(share, 0) * cap)).sum(axis=1)
                row[f"%/yr ${cap / 1e6:g}M"] = pl.period_stats((port - imp)[hol][:, None])["%/yr"][0]
            rows.append(row)
        print(f"\n   {label}: {' + '.join(fsel)} ({mode})")
        print(pd.DataFrame(rows).to_string(index=False))
    print(f"\n   done in {time.time() - t0:,.0f} s; tables in {out}")
    return 0


# ── selftest, main ──────────────────────────────────────────────────────────────────────────────────────────────
def cmd_selftest(a) -> int:
    oks = []
    rng = np.random.default_rng(3)
    r = rng.normal(0.0, 0.0001, 400)
    p30, p50, mdd = boot_odds(r, years=1, paths=200)
    oks.append((f"block bootstrap of a calm series: no path loses a third ({p30:.1f}%), median worst drawdown "
                f"{mdd:.2f}%", p30 == 0 and p50 == 0 and mdd > -2))
    r2 = np.r_[np.zeros(399), -0.6]
    p30b, p50b, _ = boot_odds(r2, years=1, paths=500)
    oks.append((f"... and a series with one -60% day: most one-year paths hold it ({p30b:.0f}% lose a third, "
                f"{p50b:.0f}% lose half)", p30b > 50 and abs(p30b - p50b) < 1e-9))
    qv = np.full((10, 2), 100.0)
    tb = np.full((10, 2), 60.0)
    q8 = np.full((10, 2), 40.0)
    t8 = np.full((10, 2), 10.0)

    class FP:
        pass
    P = FP()
    P.syms = ["A", "B", "C"]
    P.close = np.cumprod(1 + rng.normal(0, 0.02, (10, 3)), axis=0)
    P.metrics = {"count_long_short_ratio": np.full((10, 3), 1.5)}
    S = flow_signals({"qv": qv, "tbq": tb, "qv8": q8, "tbq8": t8, "cnt": qv}, np.array([0, 2]), P,
                     np.ones((10, 3), dtype=bool))
    ti1, l8 = S["taker imbalance 1d"][1], S["late-day imbalance"][1]
    oks.append((f"signals land on the right coins: imbalance {ti1[-1, 0]:.2f} on A and C (0.20), NaN on B; late-day "
                f"{l8[-1, 2]:.2f} (-0.50)", abs(ti1[-1, 0] - 0.2) < 1e-12 and np.isnan(ti1[-1, 1])
                and abs(l8[-1, 2] + 0.5) < 1e-12))
    oks.append((f"{len(S)} signals", len(S) == len(TI_LENGTHS) + 9))
    G = pd.Series([2.0, 2.0, 2.0])
    rc = resize_cost(np.array([1.0, 0.5, 0.5]), G)
    oks.append((f"resizing from 1 to 0.5 of a 2x book costs {rc[1] * 1e4:.1f} bp that day (4.5), nothing on the others",
                abs(rc[1] - 4.5e-4) < 1e-12 and rc[0] == 0 and rc[2] == 0 and resize_cost(1.0, G) == 0.0))
    for s_, ok in oks:
        print(f"  {'PASS' if ok else 'FAIL'}  {s_}")
    print("ALL PASS" if all(ok for _, ok in oks) else "SOME FAILED")
    return 0 if all(ok for _, ok in oks) else 1


def main() -> int:
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    cmds = {"flow": cmd_flow, "port": cmd_port, "selftest": cmd_selftest}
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
        p.add_argument("--kmax", type=float, default=10.0, help="port: largest scale of the risk mix")
        p.add_argument("--out", default="~/hma_data/flow")
    a = ap.parse_args()
    return cmds[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
