#!/usr/bin/env python3
"""
trendlab.py -- trend following on Binance USDT perps, daily, on the files fundspread.py / carryrisk.py fetch
(~/hma_data/fundspread/binance/<BASE>_perp1h.csv.gz and _funding.csv.gz), and how it mixes with the carry book.

  backtest  time-series momentum per coin: each lookback's return over its own volatility, averaged; every coin
            sized to equal risk; the book scaled to a volatility target on its own past; long/short or long only;
            pays the perps' funding (a long pays positive funding) and a trading cost on every change of weight.
            A small grid; the setting with the best Sharpe on the first half is reported on the second half.
  blend     the chosen trend book next to the carry book (carryrisk margin --capital-musd saves its equity curves):
            correlation, and every split of capital between the two at each trend volatility target
  selftest  synthetic data with known answers

  python research/trendlab.py selftest
  python research/trendlab.py backtest                                   # every coin with a year of history
  python research/trendlab.py backtest --universe majors                 # BTC, ETH, SOL, ... only
  python research/trendlab.py blend --carry-file ~/hma_data/carryrisk/margin_curve_equity.csv

Units: returns on capital. Weights are notional / capital per coin (gross leverage = sum of |weights|).
The universe is the coins on disk today: coins that died or were delisted are missing, which flatters a long book
(survivorship). The majors universe is the cleaner test. Nothing here sends orders.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

MAJORS = "BTC,ETH,SOL,XRP,DOGE,BNB,ADA,LINK,AVAX,LTC,BCH,TRX,DOT"
PD_OPTS = {"display.width": 250, "display.max_columns": 40, "display.max_rows": 300}


def _fmt():
    for k, v in PD_OPTS.items():
        pd.set_option(k, v)
    pd.set_option("display.float_format", lambda x: f"{x:,.2f}")


# ── data ────────────────────────────────────────────────────────────────────────────────────────────────────────
def _read(path: Path, col: str) -> pd.Series:
    if not path.exists():
        return pd.Series(dtype=float)
    d = pd.read_csv(path)
    if col not in d.columns or "ts" not in d.columns or not len(d):
        return pd.Series(dtype=float)
    s = pd.Series(d[col].to_numpy(float), index=pd.to_datetime(d["ts"].to_numpy(np.int64), unit="ms"))
    return s[~s.index.duplicated()].sort_index().dropna()


def load_daily(root: Path, symbols: list[str], since: str = "", min_days: int = 365) -> dict:
    """Daily closes (the last hourly close of each UTC day) and the funding paid by a long that day (sum of the
    prints, fraction of notional), [days, coins]; coins with fewer than min_days of closes are left out."""
    px, fd = {}, {}
    for b in symbols:
        c = _read(root / f"{b}_perp1h.csv.gz", "close")
        if len(c) < 24 * min_days:
            continue
        d = c.groupby(c.index.floor("D")).last()
        f = _read(root / f"{b}_funding.csv.gz", "rate")
        px[b] = d
        fd[b] = f.groupby(f.index.floor("D")).sum() if len(f) else pd.Series(dtype=float)
    if not px:
        raise SystemExit(f"no coins with {min_days} days of hourly closes under {root}")
    P = pd.DataFrame(px).sort_index()
    if since:
        P = P[P.index >= pd.Timestamp(since)]
    F = pd.DataFrame(fd).reindex(P.index).reindex(columns=P.columns).fillna(0.0)
    return {"P": P, "F": F}


# ── the book ────────────────────────────────────────────────────────────────────────────────────────────────────
def signals(P: pd.DataFrame, lookbacks: list[int], vol_span: int = 60, min_hist: int = 90, fast: int = 0) -> tuple:
    """Per coin and day (using closes up to that day only): the average over lookbacks of the log return over L days
    divided by its expected size (daily volatility x sqrt L), clipped to +-2 and halved, so the signal is in [-1, 1];
    and the coin's annual volatility (EWMA of daily log returns). NaN until min_hist days of history."""
    lr = np.log(P / P.shift(1))
    sd = lr.ewm(span=vol_span, min_periods=30).std()
    if fast > 0:                                               # the larger of the slow and the fast estimate:
        sd = np.fmax(sd, lr.ewm(span=fast, min_periods=min(fast, 30)).std())   # cuts size as soon as a coin wakes up
    S = None
    for L in lookbacks:
        z = (np.log(P / P.shift(L)) / (sd * np.sqrt(L))).clip(-2, 2) / 2
        S = z if S is None else S + z
    S = S / len(lookbacks)
    hist = P.notna().cumsum()
    S = S.where(hist >= min_hist)
    return S, sd * np.sqrt(365)


MODES = {"ls": "long/short", "lo": "long only", "ls50": "shorts at half size (crypto drifts up)",
         "xs": "relative: each coin's signal minus that day's average over the coins (close to market neutral)",
         "fund": "long/short tilted by funding: a coin whose longs pay a lot is held less long / more short "
                 "(full tilt 0.5 at 30%/yr over the last 7 d)"}


def shape_signal(S: pd.DataFrame, F: pd.DataFrame, mode: str) -> pd.DataFrame:
    """The variants, all decided before looking at their results (see MODES). F: daily funding paid by a long."""
    if mode == "ls":
        return S
    if mode == "lo":
        return S.clip(lower=0)
    if mode == "ls50":
        return S.where(~(S < 0), S * 0.5)
    if mode == "xs":
        return S.sub(S.mean(axis=1, skipna=True), axis=0).clip(-1, 1)
    if mode == "fund":
        f7 = F.rolling(7, min_periods=3).sum() * 365 / 7       # funding a long paid over the last 7 days, a year
        tilt = (f7 / 0.30).clip(-1, 1) * 0.5
        return (S - tilt.where(S.notna())).clip(-1, 1)
    raise SystemExit(f"unknown mode {mode}: {', '.join(MODES)}")


def run_trend(D: dict, lookbacks: list[int], vol_target: float, mode: str = "ls", cost_bp: float = 5.0,
              max_gross: float = 4.0, max_w: float = 0.5, port_span: int = 60, fast: int = 0) -> dict:
    """Weights set at each day's close from data up to that close, held over the next day. Every coin gets the same
    risk (signal / its volatility), averaged over the coins that can trade; the book is scaled so that its own past
    volatility (std of its unscaled daily returns over the last port_span days) hits vol_target; gross and single-coin
    weights are capped. Daily P&L = sum w x (return - funding paid by a long) - cost x |change of weight|."""
    P, F = D["P"], D["F"]
    S, va = signals(P, lookbacks, fast=fast)
    S = shape_signal(S, F, mode)
    raw = (S / va).replace([np.inf, -np.inf], np.nan)
    n = raw.notna().sum(axis=1).replace(0, np.nan)
    raw = raw.div(n, axis=0).fillna(0.0)                       # equal risk, averaged over the coins that trade
    r = (P / P.shift(1) - 1).fillna(0.0)
    f = F.fillna(0.0)
    unscaled = (raw.shift(1) * (r - f)).sum(axis=1)            # yesterday's raw weights on today's move
    pv = unscaled.rolling(port_span, min_periods=30).std() * np.sqrt(365)
    if fast > 0:                                               # the book's own vol: the larger of slow and fast
        pv = np.fmax(pv, unscaled.rolling(fast, min_periods=min(fast, 10)).std() * np.sqrt(365))
    k = (vol_target / pv).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    W = raw.mul(k, axis=0).clip(-max_w, max_w)
    g = W.abs().sum(axis=1)
    W = W.mul(np.minimum(1.0, max_gross / g.replace(0, np.nan)).fillna(0.0), axis=0)
    Wl = W.shift(1).fillna(0.0)                                # what is held over each day
    gross_ret = (Wl * r).sum(axis=1)
    fund = -(Wl * f).sum(axis=1)
    trade = (W - Wl).abs().sum(axis=1) * cost_bp / 1e4         # trading at each day's close into tomorrow's weights
    ret = gross_ret + fund - trade
    first = int(np.argmax(g.to_numpy() > 0)) if (g > 0).any() else len(g)
    ret = ret.iloc[first + 1:]
    return {"ret": ret, "W": W.iloc[first:], "price": gross_ret.iloc[first + 1:], "fund": fund.iloc[first + 1:],
            "cost": trade.iloc[first + 1:], "gross": g.iloc[first:]}


def stats(ret: pd.Series) -> dict:
    """Daily returns on capital -> compounded growth a year, volatility, Sharpe (no risk-free rate taken off), max
    drawdown, worst day / 30 days, share of months up."""
    if len(ret) < 30:
        return {}
    eq = (1 + ret).cumprod()
    yrs = len(ret) / 365
    dd = eq / eq.cummax() - 1
    m = eq.groupby(eq.index.to_period("M")).last().pct_change().dropna()
    sd = ret.std()
    return {"%/yr": 100 * (eq.iloc[-1] ** (1 / yrs) - 1) if eq.iloc[-1] > 0 else -100.0,
            "vol%/yr": 100 * sd * np.sqrt(365), "sharpe": ret.mean() / sd * np.sqrt(365) if sd > 0 else np.nan,
            "maxDD%": 100 * dd.min(), "worst day%": 100 * ret.min(),
            "worst 30d%": 100 * ((1 + ret).rolling(30).apply(np.prod, raw=True) - 1).min(),
            "months up%": 100 * (m > 0).mean() if len(m) else np.nan}


def _universe(a, root: Path) -> list[str]:
    have = sorted(p.name.split("_perp1h")[0] for p in root.glob("*_perp1h.csv.gz"))
    drop = {x.strip().upper() for x in a.exclude.split(",") if x.strip()}
    if a.symbols:
        want = [x.strip() for x in a.symbols.split(",") if x.strip()]
    elif a.universe == "majors":
        want = MAJORS.split(",")
    else:
        want = have
    return [b for b in want if b in have and b.upper() not in drop]


def _lb_sets(s: str) -> list[list[int]]:
    return [[int(x) for x in part.split(",") if x.strip()] for part in s.split(";") if part.strip()]


def cmd_backtest(a) -> int:
    _fmt()
    root = Path(a.data).expanduser()
    syms = _universe(a, root)
    D = load_daily(root, syms, a.since, a.min_days)
    P = D["P"]
    print(f"TREND  {P.shape[1]} Binance perps ({a.universe if not a.symbols else 'given'}), {P.index[0]:%Y-%m-%d} .. "
          f"{P.index[-1]:%Y-%m-%d}; daily; signal = average over the lookbacks of the L-day return / its expected "
          f"size, clipped; equal risk per coin; book scaled to the vol target on its own past 60 d; gross <= "
          f"{a.max_gross:g}x, one coin <= {a.max_w:g}x; cost {a.cost_bp:g} bp per side; funding paid"
          f"{f'; volatility = the larger of 60 d and {a.fast_span} d' if a.fast_span else ''}.\n"
          f"   Returns on capital, no risk-free rate taken off. Coins: {', '.join(P.columns[:40])}"
          f"{' ...' if P.shape[1] > 40 else ''}")
    sets = _lb_sets(a.lookbacks)
    vts = [float(x) / 100 for x in a.vol_targets.split(",")]
    modes = [x.strip() for x in a.modes.split(",") if x.strip()]
    print("   modes: " + "; ".join(f"{m} = {MODES.get(m, '?')}" for m in modes) + f". {len(sets) * len(modes) * len(vts)} "
          f"settings tried: the best first-half Sharpe is flattered by the choice itself, the second half is not.")
    rows, keep = [], {}
    split = None
    for lbs in sets:
        for md in modes:
            for vt in vts:
                R = run_trend(D, lbs, vt, md, a.cost_bp, a.max_gross, a.max_w, fast=a.fast_span)
                ret = R["ret"]
                if split is None and len(ret):
                    split = ret.index[0] + (ret.index[-1] - ret.index[0]) / 2
                h1, h2 = stats(ret[ret.index < split]), stats(ret[ret.index >= split])
                yrs = len(ret) / 365
                key = (",".join(map(str, lbs)), md, vt)
                keep[key] = R
                rows.append({"lookbacks": key[0], "mode": md, "vol target%": 100 * vt, **stats(ret),
                             "sharpe 1st half": h1.get("sharpe", np.nan), "sharpe 2nd half": h2.get("sharpe", np.nan),
                             "%/yr 2nd half": h2.get("%/yr", np.nan), "gross avg": R["gross"].mean(),
                             "funding %/yr": 100 * R["fund"].sum() / yrs, "costs %/yr": 100 * R["cost"].sum() / yrs})
    Z = pd.DataFrame(rows)
    print(f"\n1. every setting (halves split at {split:%Y-%m-%d})")
    print(Z.to_string(index=False))
    best = Z.sort_values("sharpe 1st half", ascending=False).iloc[0]
    key = (best.lookbacks, best["mode"], best["vol target%"] / 100)
    print(f"\n2. chosen on the first half by Sharpe: lookbacks {best.lookbacks} d, {best['mode']}, vol target "
          f"{best['vol target%']:g}%: first half Sharpe {best['sharpe 1st half']:.2f}; second half (the honest number) "
          f"Sharpe {best['sharpe 2nd half']:.2f}, {best['%/yr 2nd half']:.1f}%/yr")
    R = keep[key]
    ret = R["ret"]
    yr = []
    for y, idx in ret.groupby(ret.index.year).groups.items():
        st = stats(ret.loc[idx])
        if st:
            yr.append({"year": y, "days": len(idx), **st, "gross avg": R["gross"].reindex(idx).mean()})
    print("\n3. the chosen book by year")
    print(pd.DataFrame(yr).set_index("year").to_string())
    w = R["W"].iloc[-1]
    w = w[w != 0].sort_values()
    print(f"\n4. the chosen book today ({R['W'].index[-1]:%Y-%m-%d}): gross {w.abs().sum():.2f}x, net {w.sum():+.2f}x; "
          f"largest weights")
    print(pd.concat([w.head(5), w.tail(5)]).to_frame("weight").T.to_string())
    if a.out:
        out = Path(a.out).expanduser()
        out.mkdir(parents=True, exist_ok=True)
        Z.to_csv(out / f"trend_grid_{a.universe}.csv", index=False)
        pd.DataFrame({f"{k[0]}|{k[1]}|{100 * k[2]:g}": v["ret"] for k, v in keep.items()}).to_csv(
            out / f"trend_returns_{a.universe}.csv")
    return 0


# ── blend with the carry book ───────────────────────────────────────────────────────────────────────────────────
def blend_table(rc: pd.Series, rt: pd.Series, shares: list[float]) -> pd.DataFrame:
    """Capital split: a share in the carry book, the rest in the trend book (each run on its own capital), rebalanced
    daily: r = s x carry + (1 - s) x trend, over the days both exist."""
    J = pd.concat([rc.rename("c"), rt.rename("t")], axis=1).dropna()
    rows = []
    for s in shares:
        st = stats(s * J.c + (1 - s) * J.t)
        rows.append({"carry share": s, **st})
    return pd.DataFrame(rows)


def cmd_blend(a) -> int:
    _fmt()
    root = Path(a.data).expanduser()
    D = load_daily(root, _universe(a, root), a.since, a.min_days)
    if a.carry_const is not None:                              # a stand-in carry book: a constant return every day
        days = D["P"].index
        rc = pd.Series((1 + a.carry_const / 100) ** (1 / 365) - 1, index=days[1:])
        col, cf = f"constant {a.carry_const:g}%/yr", Path("(none)")
    else:
        cf = Path(a.carry_file).expanduser()
        if not cf.exists():
            raise SystemExit(f"{cf} not found: run carryrisk margin --capital-musd ... first (it saves the frontier's "
                             f"equity), or pass --carry-const")
        E = pd.read_csv(cf, index_col=0, parse_dates=True)
        col = a.carry_col or E.columns[0]
        if col not in E.columns:
            raise SystemExit(f"no column {col} in {cf}: {', '.join(E.columns)}")
        ce = E[col].dropna()
        rc = ce.groupby(ce.index.floor("D")).last().pct_change().dropna()
    lbs = _lb_sets(a.lookbacks)[0]
    shares = [float(x) for x in a.shares.split(",")]
    print(f"BLEND  carry = {col} from {cf.name} ({rc.index[0]:%Y-%m-%d} .. {rc.index[-1]:%Y-%m-%d}); trend = lookbacks "
          f"{','.join(map(str, lbs))} d, {a.modes.split(',')[0]}, {D['P'].shape[1]} coins. Capital split between the two "
          f"books, each on its own capital, rebalanced daily. Over the days both exist; no risk-free rate taken off.")
    out_rows = []
    for vt in (float(x) / 100 for x in a.vol_targets.split(",")):
        rt = run_trend(D, lbs, vt, a.modes.split(",")[0], a.cost_bp, a.max_gross, a.max_w, fast=a.fast_span)["ret"]
        J = pd.concat([rc, rt], axis=1).dropna()
        corr = J.corr().iloc[0, 1] if len(J) > 30 and J.iloc[:, 0].std() > 0 else np.nan
        sw, sa = stats(J.iloc[:, 1]), stats(rt)
        print(f"\n   trend alone at {100 * vt:g}% vol: over the blend's days Sharpe {sw.get('sharpe', np.nan):.2f}, "
              f"{sw.get('%/yr', np.nan):.1f}%/yr, max DD {sw.get('maxDD%', np.nan):.1f}%; over its whole history "
              f"({rt.index[0]:%Y-%m-%d} ..) Sharpe {sa.get('sharpe', np.nan):.2f}, {sa.get('%/yr', np.nan):.1f}%/yr, max DD "
              f"{sa.get('maxDD%', np.nan):.1f}%")
        bad = J.iloc[:, 1] <= J.iloc[:, 1].quantile(0.05)
        T = blend_table(rc, rt, shares)
        T.insert(0, "trend vol%", 100 * vt)
        out_rows.append(T)
        print(f"   daily correlation with carry {corr:+.2f}; on the trend book's worst 5% of days the carry book made "
              f"{100 * J.iloc[:, 0][bad].mean():+.3f}% a day on average")
    B = pd.concat(out_rows, ignore_index=True)
    print("\n1. every split")
    print(B.to_string(index=False))
    for lim in (10, 20, 30):
        ok = B[B["maxDD%"] >= -lim]
        if len(ok):
            b = ok.loc[ok["%/yr"].idxmax()]
            print(f"   max drawdown within -{lim}%: best {b['%/yr']:.1f}%/yr at trend vol {b['trend vol%']:g}%, carry share "
                  f"{b['carry share']:g} (Sharpe {b.sharpe:.2f}, max DD {b['maxDD%']:.1f}%, worst 30 d "
                  f"{b['worst 30d%']:.1f}%)")
        else:
            print(f"   max drawdown within -{lim}%: no split")
    if a.out:
        out = Path(a.out).expanduser()
        out.mkdir(parents=True, exist_ok=True)
        B.to_csv(out / "trend_blend.csv", index=False)
    return 0


# ── selftest ────────────────────────────────────────────────────────────────────────────────────────────────────
def cmd_selftest(a) -> int:
    oks = []
    days = pd.date_range("2023-01-01", periods=900, freq="D")
    rng = np.random.default_rng(3)

    # 1) a coin that rises 0.3% a day with 2% noise: the long/short book is long nearly all the time and earns
    up = pd.DataFrame({"AAA": 100 * np.exp(np.cumsum(0.003 + rng.normal(0, 0.02, 900)))}, index=days)
    D1 = {"P": up, "F": pd.DataFrame(0.0, index=days, columns=["AAA"])}
    R1 = run_trend(D1, [20, 40, 80], 0.2, "ls", 0.0)
    long_share = float((R1["W"]["AAA"].iloc[100:] > 0).mean())
    st1 = stats(R1["ret"])
    oks.append((f"steady uptrend: long {100 * long_share:.0f}% of days, {st1['%/yr']:.1f}%/yr (expect > 90%, > 0)",
                long_share > 0.9 and st1["%/yr"] > 0))

    # 2) funding: flat-ish price drifting up, a long pays 0.01% every 8 h = 0.03% a day -> about 11% a year on 1x
    D2 = {"P": up, "F": pd.DataFrame(0.0003, index=days, columns=["AAA"])}
    R2 = run_trend(D2, [20, 40, 80], 0.2, "ls", 0.0)
    exp_f = -100 * (R2["W"]["AAA"].shift(1).fillna(0) * 0.0003).iloc[1:].sum() / (len(R2["ret"]) / 365)
    got_f = 100 * R2["fund"].sum() / (len(R2["ret"]) / 365)
    oks.append((f"funding paid by the long: {got_f:.2f}%/yr (expect {exp_f:.2f}, negative)", abs(got_f - exp_f) < 1e-6
                and got_f < 0))

    # 3) volatility target: 12 coins with persistent trends and noise; the book's realized vol lands near the target
    cols = [f"C{i:02d}" for i in range(12)]
    drift = rng.normal(0, 0.004, (900, 12)).cumsum(axis=0) / 30
    Pm = pd.DataFrame(100 * np.exp(np.cumsum(drift + rng.normal(0, 0.03, (900, 12)), axis=0)), index=days, columns=cols)
    D3 = {"P": Pm, "F": pd.DataFrame(0.0, index=days, columns=cols)}
    v3 = stats(run_trend(D3, [20, 40], 0.3, "ls", 0.0, max_gross=50, max_w=50)["ret"].iloc[120:])["vol%/yr"]
    oks.append((f"vol target 30%: realized {v3:.1f}% (expect 22-38)", 22 < v3 < 38))

    # 4) no look-ahead: changing prices after a day leaves that day's weights unchanged
    P4 = Pm.copy()
    P4.iloc[600:] *= 1.5
    Wa = run_trend(D3, [20, 40], 0.3)["W"]
    Wb = run_trend({"P": P4, "F": D3["F"]}, [20, 40], 0.3)["W"]
    cut = days[599]
    oks.append(("no look-ahead: weights up to day 599 identical after the prices from day 600 change",
                Wa.loc[:cut].shape == Wb.loc[:cut].shape and np.allclose(Wa.loc[:cut].to_numpy(), Wb.loc[:cut].to_numpy())
                and not np.allclose(Wa.loc[days[650]:].to_numpy(), Wb.loc[days[650]:].to_numpy())))

    # 5) costs: every change of weight pays cost x |change|
    R5 = run_trend(D3, [20, 40], 0.3, "ls", 10.0)
    dW = (R5["W"] - R5["W"].shift(1).fillna(0)).abs().sum(axis=1).iloc[1:]
    oks.append((f"trading cost: {1e4 * R5['cost'].sum():.2f} bp total (expect {10 * dW.sum():.2f})",
                abs(1e4 * R5["cost"].sum() - 10 * dW.sum()) < 1e-6))

    # 6) blend: carry +0.01% every day, trend alternating +-1%: half and half = +0.005% +- 0.5%
    rc = pd.Series(0.0001, index=days[:100])
    rt = pd.Series(np.where(np.arange(100) % 2 == 0, 0.01, -0.01), index=days[:100])
    T6 = blend_table(rc, rt, [0.0, 0.5, 1.0]).set_index("carry share")
    oks.append((f"blend: vol at shares 0 / 0.5 / 1: {T6.loc[0.0, 'vol%/yr']:.1f}, {T6.loc[0.5, 'vol%/yr']:.1f}, "
                f"{T6.loc[1.0, 'vol%/yr']:.2f} (expect 19.2, 9.6, 0.00)", abs(T6.loc[0.5, "vol%/yr"] * 2 -
                T6.loc[0.0, "vol%/yr"]) < 1e-6 and T6.loc[1.0, "vol%/yr"] < 1e-9))

    # 8) the variants: ls50 halves the shorts; xs leaves no average signal across the coins; fund lowers the signal of
    #    a coin whose longs paid 30%/yr (full tilt 0.5) and leaves a coin with no funding alone
    S8 = pd.DataFrame({"A": [0.6, -0.6], "B": [0.2, -0.2]}, index=days[:2])
    F8 = pd.DataFrame({"A": [0.30 / 365] * 2, "B": [0.0] * 2}, index=days[:2])
    h = shape_signal(S8, F8, "ls50")
    x = shape_signal(S8, F8, "xs")
    fu = shape_signal(pd.concat([S8] * 5).set_axis(days[:10]), pd.concat([F8] * 5).set_axis(days[:10]), "fund")
    ok8 = (abs(h.loc[days[1], "A"] + 0.3) < 1e-12 and h.loc[days[0], "A"] == 0.6 and abs(x.sum(axis=1)).max() < 1e-12
           and abs(fu.iloc[-1]["A"] + 1.0) < 1e-9 and abs(fu.iloc[-2]["A"] - 0.1) < 1e-9
           and abs(fu.iloc[-1]["B"] + 0.2) < 1e-12)
    oks.append((f"variants: ls50 short {h.loc[days[1], 'A']:+.2f} (expect -0.30); xs daily sum "
                f"{abs(x.sum(axis=1)).max():.0e}; fund A long {fu.iloc[-2]['A']:+.2f} (expect +0.10), short "
                f"{fu.iloc[-1]['A']:+.2f} (expect -1.00, clipped from -1.10)", ok8))

    # 7) a fast volatility estimate: after the noise triples, the book's weights shrink sooner with it than without
    Pv = Pm.copy()
    jump = rng.normal(0, 0.09, (100, 12))
    Pv.iloc[700:800] = (Pm.iloc[699].to_numpy() * np.exp(np.cumsum(jump, axis=0)))
    Pv.iloc[800:] = Pv.iloc[799].to_numpy() * (Pm.iloc[800:] / Pm.iloc[799]).to_numpy()
    Dv = {"P": Pv, "F": D3["F"]}
    g0 = run_trend(Dv, [20, 40], 0.3, max_gross=50, max_w=50)["gross"].loc[days[705]:days[715]].mean()
    g1 = run_trend(Dv, [20, 40], 0.3, max_gross=50, max_w=50, fast=5)["gross"].loc[days[705]:days[715]].mean()
    oks.append((f"fast volatility: gross in the 10 days after a volatility jump {g1:.2f}x with it, {g0:.2f}x without (expect "
                f"lower with it)", g1 < 0.8 * g0))

    for s, ok in oks:
        print(f"  {'PASS' if ok else 'FAIL'}  {s}")
    print("ALL PASS" if all(ok for _, ok in oks) else "SOME FAILED")
    return 0 if all(ok for _, ok in oks) else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("backtest", "blend", "selftest"):
        p = sub.add_parser(name)
        p.add_argument("--data", default="~/hma_data/fundspread/binance")
        p.add_argument("--universe", default="all", choices=["all", "majors"])
        p.add_argument("--symbols", default="", help="base assets (overrides --universe)")
        p.add_argument("--exclude", default="")
        p.add_argument("--since", default="")
        p.add_argument("--min-days", type=int, default=365, help="leave out coins with less history")
        p.add_argument("--lookbacks", default="10,20,40,80;20,40,80,160;40,80,160",
                       help="sets of lookbacks in days, ';' between sets (blend uses the first set)")
        p.add_argument("--vol-targets", default="20,30,40", help="annual volatility targets of the trend book, %%")
        p.add_argument("--modes", default="ls,lo", help="ls, lo, ls50, xs, fund (see the top of the output); blend "
                                                        "uses the first")
        p.add_argument("--cost-bp", type=float, default=5.0, help="trading cost per side, bp of the weight changed")
        p.add_argument("--max-gross", type=float, default=4.0)
        p.add_argument("--max-w", type=float, default=0.5, help="largest weight in one coin, x capital")
        p.add_argument("--fast-span", type=int, default=0, help="also a fast volatility estimate over this many days; "
                                                                "sizes use the larger of the two (0 = off), e.g. 10")
        p.add_argument("--carry-file", default="~/hma_data/carryrisk/margin_curve_equity.csv")
        p.add_argument("--carry-col", default="", help="blend: which carry run (default: the first column)")
        p.add_argument("--carry-const", type=float, default=None, help="blend: instead of the file, a carry book that "
                                                                       "earns this %% a year every day (to reach back "
                                                                       "before the carry history starts)")
        p.add_argument("--shares", default="0,0.25,0.5,0.6,0.7,0.8,0.9,1", help="blend: capital shares in carry")
        p.add_argument("--out", default="~/hma_data/trendlab")
    a = ap.parse_args()
    if a.out in ("", "none"):
        a.out = ""
    return {"backtest": cmd_backtest, "blend": cmd_blend, "selftest": cmd_selftest}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
