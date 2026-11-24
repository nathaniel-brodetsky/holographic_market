#!/usr/bin/env python3
"""
trendlab.py -- trend following on Binance USDT perps, daily, on the files fundspread.py / carryrisk.py fetch
(~/hma_data/fundspread/binance/<BASE>_perp1h.csv.gz and _funding.csv.gz), and how it mixes with the carry book.

  backtest  time-series momentum per coin: each lookback's return over its own volatility, averaged; every coin
            sized to equal risk; the book scaled to a volatility target on its own past; long/short or long only;
            pays the perps' funding (a long pays positive funding) and a trading cost on every change of weight.
            A small grid; the setting with the best Sharpe on the first half is reported on the second half.
  search    a fixed grid of about 300 variants (signal, lookbacks, short size, BTC regime, days between trades): the
            average Sharpe of each choice over all the others, the best ones, and how likely the best is more than
            luck once the number of tries is counted (deflated Sharpe)
  stress    the combined book under events its history does not contain: an exchange failing (with the trend book on
            the same exchange or another), a stablecoin losing its peg, funding running against the carry book
  compare   perp files against spot files for the same coins and days: the prices, then the book on each at every
            trading weekday and as tranches (how much the result rests on the day of the week it trades)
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


def load_daily(root: Path, symbols: list[str], since: str = "", min_days: int = 365, kind: str = "perp",
               until: str = "") -> dict:
    """Daily closes (the last hourly close of each UTC day) and the funding paid by a long that day (sum of the
    prints, fraction of notional), [days, coins]; coins with fewer than min_days of closes are left out."""
    px, fd = {}, {}
    for b in symbols:
        c = _read(root / f"{b}_{kind}1h.csv.gz", "close")
        if len(c) < 24 * min_days:
            continue
        d = c.groupby(c.index.floor("D")).last()
        f = _read(root / f"{b}_funding.csv.gz", "rate") if kind == "perp" else pd.Series(dtype=float)
        px[b] = d
        fd[b] = f.groupby(f.index.floor("D")).sum() if len(f) else pd.Series(dtype=float)
    if not px:
        raise SystemExit(f"no coins with {min_days} days of hourly closes under {root}")
    P = pd.DataFrame(px).sort_index()
    if since:
        P = P[P.index >= pd.Timestamp(since)]
    if until:
        P = P[P.index <= pd.Timestamp(until)]
    F = pd.DataFrame(fd).reindex(P.index).reindex(columns=P.columns).fillna(0.0)
    return {"P": P, "F": F}


# ── the book ────────────────────────────────────────────────────────────────────────────────────────────────────
SIGNALS = {"tsmom": "L-day return / its expected size (daily vol x sqrt L), clipped to +-2, halved",
           "sign": "the sign of the L-day return",
           "ema": "log price minus its L-day EMA, over daily vol x sqrt L, clipped to +-2, halved",
           "brk": "where the close sits in its L-day high-low range, -1 at the low, +1 at the high"}


def signals(P: pd.DataFrame, lookbacks: list[int], vol_span: int = 60, min_hist: int = 90, fast: int = 0,
            kind: str = "tsmom") -> tuple:
    """Per coin and day (using closes up to that day only): the average over lookbacks of one of SIGNALS, in [-1, 1];
    and the coin's annual volatility (EWMA of daily log returns). NaN until min_hist days of history."""
    lr = np.log(P / P.shift(1))
    sd = lr.ewm(span=vol_span, min_periods=30).std()
    if fast > 0:                                               # the larger of the slow and the fast estimate:
        sd = np.fmax(sd, lr.ewm(span=fast, min_periods=min(fast, 30)).std())   # cuts size as soon as a coin wakes up
    S = None
    lp = np.log(P)
    for L in lookbacks:
        if kind == "tsmom":
            z = (np.log(P / P.shift(L)) / (sd * np.sqrt(L))).clip(-2, 2) / 2
        elif kind == "sign":
            z = np.sign(np.log(P / P.shift(L)))
        elif kind == "ema":
            z = ((lp - lp.ewm(span=L, min_periods=L).mean()) / (sd * np.sqrt(L))).clip(-2, 2) / 2
        elif kind == "brk":
            hi, lo = P.rolling(L, min_periods=L).max(), P.rolling(L, min_periods=L).min()
            half = (hi - lo) / 2
            z = ((P - (hi + lo) / 2) / half.where(half > 0)).clip(-1, 1)
        else:
            raise SystemExit(f"unknown signal {kind}: {', '.join(SIGNALS)}")
        S = z if S is None else S + z
    S = S / len(lookbacks)
    hist = P.notna().cumsum()
    S = S.where(hist >= min_hist)
    return S, sd * np.sqrt(365)


MODES = {"ls": "long/short", "lo": "long only", "ls50": "shorts at half size (crypto drifts up)",
         "ls25": "shorts at a quarter size",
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
    if mode == "ls25":
        return S.where(~(S < 0), S * 0.25)
    if mode == "xs":
        return S.sub(S.mean(axis=1, skipna=True), axis=0).clip(-1, 1)
    if mode == "fund":
        f7 = F.rolling(7, min_periods=3).sum() * 365 / 7       # funding a long paid over the last 7 days, a year
        tilt = (f7 / 0.30).clip(-1, 1) * 0.5
        return (S - tilt.where(S.notna())).clip(-1, 1)
    raise SystemExit(f"unknown mode {mode}: {', '.join(MODES)}")


def run_trend(D: dict, lookbacks: list[int], vol_target: float, mode: str = "ls", cost_bp: float = 5.0,
              max_gross: float = 4.0, max_w: float = 0.5, port_span: int = 60, fast: int = 0, kind: str = "tsmom",
              regime: bool = False, rebal: int = 1, ensemble: list | None = None, phase="start") -> dict:
    """Weights set at each day's close from data up to that close, held over the next day. Every coin gets the same
    risk (signal / its volatility), averaged over the coins that can trade; the book is scaled so that its own past
    volatility (std of its unscaled daily returns over the last port_span days) hits vol_target; gross and single-coin
    weights are capped. Daily P&L = sum w x (return - funding paid by a long) - cost x |change of weight|.
    regime: a coin other than BTC is held long only while BTC's own signal is up, short only while it is down.
    rebal: weights are changed only every rebal days (held in between). phase picks the trading days:
      "start"  every rebal-th row counted from the first row of the data (the old rule: the weekday then depends on
               where the file starts, so two files of the same prices can trade on different days)
      0..N-1   calendar days: day number since 1970-01-01 modulo rebal == phase (with 7: 0 Thursday ... 4 Monday)
      "all"    tranches: rebal sub-books, one per phase, each on 1/rebal of the capital; the result does not depend
               on which weekday happens to be the trading day"""
    P, F = D["P"], D["F"]
    if ensemble:                                               # several signals averaged into one book
        parts = [signals(P, lb, fast=fast, kind=kd) for kd, lb in ensemble]
        S = sum(x[0] for x in parts) / len(parts)
        va = parts[0][1]
    else:
        S, va = signals(P, lookbacks, fast=fast, kind=kind)
    S = shape_signal(S, F, mode)
    if regime and "BTC" in S.columns and S.shape[1] > 1:
        b = S["BTC"]
        alts = [c for c in S.columns if c != "BTC"]
        A = S[alts]
        up, dn = (b > 0).to_numpy()[:, None], (b < 0).to_numpy()[:, None]
        A = A.where(~((A > 0).to_numpy() & ~up), 0.0).where(~((A < 0).to_numpy() & ~dn), 0.0)
        S = pd.concat([S[["BTC"]], A], axis=1)[S.columns]
    raw = (S / va).replace([np.inf, -np.inf], np.nan)
    n = raw.notna().sum(axis=1).replace(0, np.nan)
    raw = raw.div(n, axis=0).fillna(0.0)                       # equal risk, averaged over the coins that trade
    r = (P / P.shift(1) - 1).fillna(0.0)
    f = F.fillna(0.0)
    unscaled = (raw.shift(1) * (r - f)).sum(axis=1)            # yesterday's raw weights on today's move
    unscaled = unscaled.where(raw.shift(1).abs().sum(axis=1) > 0)   # only days the book held something: the empty
    pv = unscaled.rolling(port_span, min_periods=30).std() * np.sqrt(365)   # warm-up must not read as calm
    if fast > 0:                                               # the book's own vol: the larger of slow and fast
        pv = np.fmax(pv, unscaled.rolling(fast, min_periods=min(fast, 10)).std() * np.sqrt(365))
    k = (vol_target / pv).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    W = raw.mul(k, axis=0).clip(-max_w, max_w)
    g = W.abs().sum(axis=1)
    W = W.mul(np.minimum(1.0, max_gross / g.replace(0, np.nan)).fillna(0.0), axis=0)
    if rebal > 1:                                              # trade only every rebal days, hold in between
        W = _rebalance(W, rebal, phase)
        g = W.abs().sum(axis=1)
    Wl = W.shift(1).fillna(0.0)                                # what is held over each day
    gross_ret = (Wl * r).sum(axis=1)
    fund = -(Wl * f).sum(axis=1)
    trade = (W - Wl).abs().sum(axis=1) * cost_bp / 1e4         # trading at each day's close into tomorrow's weights
    ret = gross_ret + fund - trade
    first = int(np.argmax(g.to_numpy() > 0)) if (g > 0).any() else len(g)
    ret = ret.iloc[first + 1:]
    return {"ret": ret, "W": W.iloc[first:], "price": gross_ret.iloc[first + 1:], "fund": fund.iloc[first + 1:],
            "cost": trade.iloc[first + 1:], "gross": g.iloc[first:]}


def _daynum(idx: pd.DatetimeIndex) -> np.ndarray:
    return np.asarray((idx - pd.Timestamp("1970-01-01", tz=idx.tz)) // pd.Timedelta(days=1))   # 1970-01-01: Thursday


def _hold(W: pd.DataFrame, on: np.ndarray) -> pd.DataFrame:
    """Weights only on the days in `on`, held in between (flat before the first)."""
    return W.where(np.broadcast_to(on[:, None], W.shape)).ffill().fillna(0.0)


def _rebalance(W: pd.DataFrame, rebal: int, phase) -> pd.DataFrame:
    if phase == "start":
        return _hold(W, np.arange(len(W)) % rebal == 0)
    dn = _daynum(W.index)
    if phase == "all":
        return sum(_hold(W, dn % rebal == p) for p in range(rebal)) / rebal
    return _hold(W, dn % rebal == int(phase) % rebal)


def phase_name(p, rebal: int) -> str:
    if p in ("start", "all"):
        return {"start": "counted from the first row", "all": f"{rebal} tranches"}[p]
    if rebal == 7:
        return (pd.Timestamp("1970-01-01") + pd.Timedelta(days=int(p))).day_name()
    return f"day % {rebal} == {p}"


def _phase(a):
    s = str(getattr(a, "rebal_phase", "start")).strip().lower()
    return s if s in ("start", "all") else int(s)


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
    suf = f"_{getattr(a, 'file_kind', 'perp')}1h"
    have = sorted(p.name.split(suf)[0] for p in root.glob(f"*{suf}.csv.gz"))
    drop = {x.strip().upper() for x in a.exclude.split(",") if x.strip()}
    if a.symbols:
        want = [x.strip() for x in a.symbols.split(",") if x.strip()]
    elif a.universe == "majors":
        want = MAJORS.split(",")
    else:
        want = have
    return [b for b in want if b in have and b.upper() not in drop]


def _ensemble(a) -> list | None:
    """--ensemble "brk:5,10,20,40;ema:10,20,40,80" -> [("brk", [5, 10, 20, 40]), ("ema", [10, 20, 40, 80])]"""
    if not getattr(a, "ensemble", ""):
        return None
    out = []
    for part in a.ensemble.split(";"):
        kd, lb = part.split(":")
        if kd.strip() not in SIGNALS:
            raise SystemExit(f"unknown signal {kd} in --ensemble: {', '.join(SIGNALS)}")
        out.append((kd.strip(), [int(x) for x in lb.split(",") if x.strip()]))
    return out


def _lb_sets(s: str) -> list[list[int]]:
    return [[int(x) for x in part.split(",") if x.strip()] for part in s.split(";") if part.strip()]


def cmd_backtest(a) -> int:
    _fmt()
    root = Path(a.data).expanduser()
    syms = _universe(a, root)
    D = load_daily(root, syms, a.since, a.min_days, a.file_kind, a.until)
    P = D["P"]
    print(f"TREND  {P.shape[1]} Binance {a.file_kind} ({a.universe if not a.symbols else 'given'}), {P.index[0]:%Y-%m-%d} .. "
          f"{P.index[-1]:%Y-%m-%d}; daily; signal = average over the lookbacks of the L-day return / its expected "
          f"size, clipped; equal risk per coin; book scaled to the vol target on its own past 60 d; gross <= "
          f"{a.max_gross:g}x, one coin <= {a.max_w:g}x; cost {a.cost_bp:g} bp per side; funding paid"
          f"{f'; volatility = the larger of 60 d and {a.fast_span} d' if a.fast_span else ''}"
          f"{'; BTC regime' if a.regime else ''}"
          f"{f'; trades every {a.rebal_days} d ({phase_name(_phase(a), a.rebal_days)})' if a.rebal_days > 1 else ''}.\n"
          f"   Returns on capital, no risk-free rate taken off. Coins: {', '.join(P.columns[:40])}"
          f"{' ...' if P.shape[1] > 40 else ''}")
    sets = [[0]] if a.ensemble else _lb_sets(a.lookbacks)       # an ensemble carries its own lookbacks
    vts = [float(x) / 100 for x in a.vol_targets.split(",")]
    modes = [x.strip() for x in a.modes.split(",") if x.strip()]
    print("   modes: " + "; ".join(f"{m} = {MODES.get(m, '?')}" for m in modes) + f". {len(sets) * len(modes) * len(vts)} "
          f"settings tried: the best first-half Sharpe is flattered by the choice itself, the second half is not.")
    rows, keep = [], {}
    split = None
    for lbs in sets:
        for md in modes:
            for vt in vts:
                R = run_trend(D, lbs, vt, md, a.cost_bp, a.max_gross, a.max_w, fast=a.fast_span, kind=a.signal,
                              regime=a.regime, rebal=a.rebal_days, ensemble=_ensemble(a), phase=_phase(a))
                ret = R["ret"]
                if split is None and len(ret):
                    split = ret.index[0] + (ret.index[-1] - ret.index[0]) / 2
                h1, h2 = stats(ret[ret.index < split]), stats(ret[ret.index >= split])
                yrs = len(ret) / 365
                key = (a.ensemble if a.ensemble else ",".join(map(str, lbs)), md, vt)
                keep[key] = R
                rows.append({"lookbacks": key[0], "mode": md, "vol target%": 100 * vt, **stats(ret),
                             "sharpe 1st half": h1.get("sharpe", np.nan), "sharpe 2nd half": h2.get("sharpe", np.nan),
                             "sharpe since 2022": stats(ret[ret.index >= pd.Timestamp("2022-01-01")]).get("sharpe", np.nan),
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
    w = w.reindex(w.abs().sort_values(ascending=False).index[:10]).sort_values()
    print(w.to_frame("weight").T.to_string())
    if a.out:
        out = Path(a.out).expanduser()
        out.mkdir(parents=True, exist_ok=True)
        Z.to_csv(out / f"trend_grid_{a.universe}.csv", index=False)
        pd.DataFrame({f"{k[0]}|{k[1]}|{100 * k[2]:g}": v["ret"] for k, v in keep.items()}).to_csv(
            out / f"trend_returns_{a.universe}.csv")
    return 0


# ── search: a fixed grid of variants, judged by factor averages and with the number of trials counted ────────────────
SEARCH = {"signal": ["tsmom", "sign", "ema", "brk"],
          "lookbacks": ["5,10,20,40", "10,20,40,80", "20,40,80,160", "10,20,40,80,160"],
          "mode": ["ls", "ls50", "ls25"], "regime": [False, True], "rebal_d": [1, 3, 7]}


def deflated_sharpe(ret: pd.Series, n_trials: int, sr_var: float) -> tuple[float, float]:
    """Bailey and Lopez de Prado (2014): the probability that a Sharpe ratio this high is not just the best of n_trials
    tries with no skill, given the spread of the tries' Sharpe ratios (sr_var, daily units) and the series' skew and
    fat tails. Returns (probability, the Sharpe a no-skill best would show, annual)."""
    from statistics import NormalDist
    nd = NormalDist()
    r = ret.dropna()
    T = len(r)
    sr = r.mean() / r.std() if r.std() > 0 else 0.0
    emc = 0.5772156649
    if n_trials > 1 and sr_var > 0:
        sr0 = np.sqrt(sr_var) * ((1 - emc) * nd.inv_cdf(1 - 1 / n_trials) + emc * nd.inv_cdf(1 - 1 / (n_trials * np.e)))
    else:
        sr0 = 0.0
    g3, g4 = float(r.skew()), float(r.kurt()) + 3.0
    den = np.sqrt(max(1 - g3 * sr + (g4 - 1) / 4 * sr ** 2, 1e-12))
    return float(nd.cdf((sr - sr0) * np.sqrt(T - 1) / den)), float(sr0 * np.sqrt(365))


def cmd_search(a) -> int:
    _fmt()
    root = Path(a.data).expanduser()
    D = load_daily(root, _universe(a, root), a.since, a.min_days, a.file_kind, a.until)
    vt = float(a.vol_targets.split(",")[0]) / 100
    keys = list(SEARCH)
    combos = [dict(zip(keys, v)) for v in __import__("itertools").product(*SEARCH.values())]
    print(f"SEARCH  {len(combos)} variants fixed in advance ({'; '.join(f'{k}: {SEARCH[k]}' for k in keys)}), "
          f"{D['P'].shape[1]} coins, vol target {100 * vt:g}%, fast vol {a.fast_span} d, cost {a.cost_bp:g} bp.\n"
          "   signals: " + "; ".join(f"{k} = {v}" for k, v in SIGNALS.items()) + ".\n   regime = coins other than BTC "
          "only long while BTC's own signal is up, only short while it is down; rebal_d = days between trades "
          f"({'tranches: one sub-book per trading day' if _phase(a) == 'all' else phase_name(_phase(a), 7)}).", flush=True)
    rows, rets = [], {}
    split, since22 = None, pd.Timestamp("2022-01-01")
    for i, c in enumerate(combos):
        R = run_trend(D, [int(x) for x in c["lookbacks"].split(",")], vt, c["mode"], a.cost_bp, a.max_gross, a.max_w,
                      fast=a.fast_span, kind=c["signal"], regime=c["regime"], rebal=c["rebal_d"], phase=_phase(a))
        ret = R["ret"]
        if split is None and len(ret):
            split = ret.index[0] + (ret.index[-1] - ret.index[0]) / 2
        st = stats(ret)
        rows.append({**c, "sharpe": st.get("sharpe", np.nan), "%/yr": st.get("%/yr", np.nan),
                     "maxDD%": st.get("maxDD%", np.nan),
                     "sharpe 1st half": stats(ret[ret.index < split]).get("sharpe", np.nan),
                     "sharpe 2nd half": stats(ret[ret.index >= split]).get("sharpe", np.nan),
                     "sharpe since 2022": stats(ret[ret.index >= since22]).get("sharpe", np.nan),
                     "costs %/yr": 100 * R["cost"].sum() / max(len(ret) / 365, 1e-9),
                     "_sr_daily": ret.mean() / ret.std() if ret.std() > 0 else np.nan})
        rets[i] = ret
    Z = pd.DataFrame(rows)
    sc = ["sharpe", "sharpe 1st half", "sharpe 2nd half", "sharpe since 2022"]
    print(f"\n1. average Sharpe at each level of each factor, over every other setting (halves split at {split:%Y-%m-%d}); "
          f"a level that is better in every column is a real difference, one that wins only somewhere is noise")
    for k in keys:
        G = Z.groupby(k)[sc + ["costs %/yr"]].mean()
        G["n"] = Z.groupby(k).size()
        print(f"\n   {k}")
        print(G.to_string())
    out_cols = keys + ["sharpe", "%/yr", "maxDD%"] + sc[1:] + ["costs %/yr"]
    top = Z.sort_values("sharpe", ascending=False)
    print("\n2. the 15 best by whole-period Sharpe")
    print(top[out_cols].head(15).to_string(index=False))
    var = float(Z["_sr_daily"].var())
    bi = int(top.index[0])
    p_best, sr0 = deflated_sharpe(rets[bi], len(Z), var)
    print(f"\n3. counting the tries: {len(Z)} variants, Sharpe spread across them {np.sqrt(var * 365):.2f} a year. With no "
          f"skill at all, the best of {len(Z)} would show a Sharpe of about {sr0:.2f}. The best here, "
          f"{top.iloc[0].sharpe:.2f}, beats that with probability {100 * p_best:.0f}% (deflated Sharpe; 95% is the usual "
          f"bar).")
    base = Z[(Z.signal == "tsmom") & (Z.lookbacks == "10,20,40,80") & (Z["mode"] == "ls50") & (~Z.regime) & (Z.rebal_d == 1)]
    if len(base):
        r0 = int((Z.sharpe > base.sharpe.iloc[0]).sum()) + 1
        p0, _ = deflated_sharpe(rets[int(base.index[0])], len(Z), var)
        print(f"   our current book (tsmom, 10-80 d, ls50, no regime, daily) ranks {r0} of {len(Z)}, Sharpe "
              f"{base.sharpe.iloc[0]:.2f}; deflated probability {100 * p0:.0f}%")
    if a.out:
        out = Path(a.out).expanduser()
        out.mkdir(parents=True, exist_ok=True)
        Z.drop(columns=["_sr_daily"]).to_csv(out / f"trend_search_{a.universe}.csv", index=False)
    return 0


# ── blend with the carry book ───────────────────────────────────────────────────────────────────────────────────
def blend_table(rc: pd.Series, rt: pd.Series, shares: list[float]) -> pd.DataFrame:
    """Capital split: a share in the carry book, the rest in the trend book (each run on its own capital), rebalanced
    daily: r = s x carry + (1 - s) x trend, over the days both exist."""
    J = pd.concat([rc.rename("c"), rt.rename("t")], axis=1, sort=True).dropna()
    rows = []
    for s in shares:
        st = stats(s * J.c + (1 - s) * J.t)
        rows.append({"carry share": s, **st})
    return pd.DataFrame(rows)


def _const(pct: float, days: pd.DatetimeIndex) -> pd.Series:
    return pd.Series((1 + pct / 100) ** (1 / 365) - 1, index=days)


def carry_returns(a, days: pd.DatetimeIndex) -> tuple[pd.Series, str]:
    """Daily returns of the carry book. --carry-const: a constant only. Otherwise the equity files of --carry-file
    (comma-separated; columns from --carry-col, in the same order), stitched: a later file wins wherever it has data
    (e.g. HTX first, then Hyperliquid); --carry-fill: a constant on the days no file covers."""
    if a.carry_const is not None:
        return _const(a.carry_const, days[1:]), f"constant {a.carry_const:g}%/yr"
    files = [x.strip() for x in a.carry_file.split(",") if x.strip()]
    cols = [x.strip() for x in a.carry_col.split(",")] if a.carry_col else []
    rc, parts = None, []
    for i, f in enumerate(files):
        cf = Path(f).expanduser()
        if not cf.exists():
            raise SystemExit(f"{cf} not found: run carryrisk margin --capital-musd ... --out <dir> first (it saves "
                             f"margin_curve_equity.csv there), or pass --carry-const")
        E = pd.read_csv(cf, index_col=0, parse_dates=True)
        col = cols[i] if i < len(cols) and cols[i] else E.columns[0]
        if col not in E.columns:
            raise SystemExit(f"no column {col} in {cf}: {', '.join(E.columns)}")
        ce = E[col].dropna()
        r = ce.groupby(ce.index.floor("D")).last().pct_change().dropna()
        parts.append(f"{cf.parent.name}/{col} {r.index[0]:%Y-%m-%d}..{r.index[-1]:%Y-%m-%d}")
        rc = r if rc is None else r.combine_first(rc)
    if a.carry_fill is not None:
        fill = _const(a.carry_fill, days[1:])
        rc = fill if rc is None else rc.combine_first(fill)
        parts.append(f"constant {a.carry_fill:g}%/yr on the other days")
    if rc is None:
        raise SystemExit("no carry series: pass --carry-file or --carry-const")
    return rc.sort_index(), "; ".join(parts)


def cmd_blend(a) -> int:
    _fmt()
    root = Path(a.data).expanduser()
    D = load_daily(root, _universe(a, root), a.since, a.min_days, a.file_kind, a.until)
    rc, col = carry_returns(a, D["P"].index)
    lbs = _lb_sets(a.lookbacks)[0]
    shares = [float(x) for x in a.shares.split(",")]
    tdesc = f"ensemble {a.ensemble}" if a.ensemble else f"{a.signal}, lookbacks {','.join(map(str, lbs))} d"
    if a.rebal_days > 1:
        tdesc += f", trades every {a.rebal_days} d ({phase_name(_phase(a), a.rebal_days)})"
    print(f"BLEND  carry = {col} ({rc.index[0]:%Y-%m-%d} .. {rc.index[-1]:%Y-%m-%d}); trend = "
          f"{tdesc}, {a.modes.split(',')[0]}, {D['P'].shape[1]} coins. Capital split between the two "
          f"books, each on its own capital, rebalanced daily. Over the days both exist; no risk-free rate taken off.")
    out_rows, eqs = [], {}
    for vt in (float(x) / 100 for x in a.vol_targets.split(",")):
        rt = run_trend(D, lbs, vt, a.modes.split(",")[0], a.cost_bp, a.max_gross, a.max_w, fast=a.fast_span,
                       kind=a.signal, regime=a.regime, rebal=a.rebal_days, ensemble=_ensemble(a), phase=_phase(a))["ret"]
        J = pd.concat([rc, rt], axis=1, sort=True).dropna()
        corr = J.corr().iloc[0, 1] if len(J) > 30 and J.iloc[:, 0].std() > 0 else np.nan
        sw, sa = stats(J.iloc[:, 1]), stats(rt)
        print(f"\n   trend alone at {100 * vt:g}% vol: over the blend's days Sharpe {sw.get('sharpe', np.nan):.2f}, "
              f"{sw.get('%/yr', np.nan):.1f}%/yr, max DD {sw.get('maxDD%', np.nan):.1f}%; over its whole history "
              f"({rt.index[0]:%Y-%m-%d} ..) Sharpe {sa.get('sharpe', np.nan):.2f}, {sa.get('%/yr', np.nan):.1f}%/yr, max DD "
              f"{sa.get('maxDD%', np.nan):.1f}%")
        bad = J.iloc[:, 1] <= J.iloc[:, 1].quantile(0.05)
        T = blend_table(rc, rt, shares)
        T.insert(0, "trend vol%", 100 * vt)
        for sh in shares:
            eqs[f"tv{100 * vt:g}_cs{sh:g}"] = (1 + sh * J.iloc[:, 0] + (1 - sh) * J.iloc[:, 1]).cumprod()
        out_rows.append(T)
        print(f"   daily correlation with carry {corr:+.2f}; on the trend book's worst 5% of days the carry book made "
              f"{100 * J.iloc[:, 0][bad].mean():+.3f}% a day on average")
    B = pd.concat(out_rows, ignore_index=True)
    if "maxDD%" not in B.columns:
        raise SystemExit("the carry and trend series do not overlap by 30 days: nothing to blend")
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
        pd.DataFrame(eqs).to_csv(out / "blend_equity.csv")
    return 0


# ── stress: the combined book under events the history does not contain ───────────────────────────────────────────
def cmd_stress(a) -> int:
    _fmt()
    root = Path(a.data).expanduser()
    D = load_daily(root, _universe(a, root), a.since, a.min_days, a.file_kind, a.until)
    rc, desc = carry_returns(a, D["P"].index)
    vt = float(a.vol_targets.split(",")[0]) / 100
    rt = run_trend(D, _lb_sets(a.lookbacks)[0], vt, a.modes.split(",")[0], a.cost_bp, a.max_gross, a.max_w,
                   fast=a.fast_span, kind=a.signal, regime=a.regime, rebal=a.rebal_days, ensemble=_ensemble(a), phase=_phase(a))["ret"]
    J = pd.concat([rc.rename("c"), rt.rename("t")], axis=1, sort=True).dropna()
    hl, rec, nk = a.hl_share, a.recovery / 100, a.naked_move / 100
    L2 = a.carry_lev / 2                                       # carry notional per leg, x carry capital
    print(f"STRESS  the combined book: carry ({desc}) at {a.carry_lev:g}x with {100 * hl:g}% of its capital on "
          f"Hyperliquid and the rest on Binance; trend at {100 * vt:g}% vol ({a.ensemble or a.signal}), all its capital on "
          f"one exchange. % of total capital.\n   A failed exchange returns {a.recovery:g}% of what it held; the leg it "
          f"leaves unhedged moves {a.naked_move:g}% against us before it is closed; a stablecoin loses {a.depeg:g}%; "
          f"funding runs {a.funding_flip:g}%/yr against the carry book for 3 months. The last four columns are history "
          f"({J.index[0]:%Y-%m-%d} .. {J.index[-1]:%Y-%m-%d}).")
    rows = []
    for s_ in [float(x) for x in a.shares.split(",")]:
        b = s_ * J.c + (1 - s_) * J.t
        st = stats(b)
        yr = b.groupby(b.index.year).apply(lambda x: (1 + x).prod() - 1)
        rows.append({
            "carry share": s_,
            "HL fails": -100 * s_ * (hl * (1 - rec) + L2 * nk),
            "Binance fails, trend there": -100 * (s_ * ((1 - hl) * (1 - rec) + L2 * nk) + (1 - s_) * (1 - rec)),
            "Binance fails, trend elsewhere": -100 * s_ * ((1 - hl) * (1 - rec) + L2 * nk),
            f"USDT -{a.depeg:g}% (Binance side + trend)": -a.depeg * (s_ * (1 - hl) + (1 - s_)),
            "funding against 3 m": -100 * s_ * a.funding_flip / 100 * 0.25 * L2,
            "worst day": st.get("worst day%"), "worst 30 d": st.get("worst 30d%"),
            "worst calendar year": 100 * float(yr.min()), "max DD": st.get("maxDD%")})
    print(pd.DataFrame(rows).to_string(index=False))
    print("   read: an exchange failure costs what sits on it, so the trend book belongs on a different exchange from "
          "the carry book's Binance leg, and collateral off the exchange (a custodian that mirrors it) cuts the first "
          "columns to a fraction")
    if a.out:
        out = Path(a.out).expanduser()
        out.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(out / "stress_combined.csv", index=False)
    return 0


# ── compare: perp against spot, and how much the trading weekday matters ──────────────────────────────────────────
def cmd_compare(a) -> int:
    """The same coins over the same days from the perp files and from the spot files: first the prices themselves,
    then the book on each at every trading weekday and as tranches. Prices that agree and books that do not would
    mean the result rests on the trading day rather than on the prices."""
    _fmt()
    root = Path(a.data).expanduser()
    since = a.since or "2020-01-01"
    want = [x.strip() for x in a.symbols.split(",") if x.strip()] if a.symbols else MAJORS.split(",")
    have = lambda k: {p.name.split(f"_{k}1h")[0] for p in root.glob(f"*_{k}1h.csv.gz")}
    syms = [b for b in want if b in have("perp") and b in have("spot")]
    if not syms:
        raise SystemExit(f"no coin has both _perp1h and _spot1h files under {root}")
    Dp = load_daily(root, syms, since, a.min_days, "perp", a.until)
    Ds = load_daily(root, syms, since, a.min_days, "spot", a.until)
    cols = [c for c in Dp["P"].columns if c in Ds["P"].columns]
    days = Dp["P"].index.intersection(Ds["P"].index)
    Pp, Ps = Dp["P"].loc[days, cols], Ds["P"].loc[days, cols]
    Dp = {"P": Pp, "F": Dp["F"].loc[days, cols]}
    Ds = {"P": Ps, "F": pd.DataFrame(0.0, index=days, columns=cols)}
    n = a.rebal_days if a.rebal_days > 1 else 7
    vt = float(a.vol_targets.split(",")[0]) / 100
    md = a.modes.split(",")[0]
    print(f"COMPARE  {len(cols)} coins, {days[0]:%Y-%m-%d} .. {days[-1]:%Y-%m-%d}, perp files against spot files "
          f"(daily close = the last hourly close of the UTC day); the book: {a.ensemble or a.signal}, {md}, vol target "
          f"{100 * vt:g}%{', BTC regime' if a.regime else ''}, fast vol {a.fast_span} d, trades every {n} d.")

    rows = []
    for c in cols:
        x, y = Pp[c], Ps[c]
        ok = x.notna() & y.notna()
        gap = (x[ok] / y[ok] - 1) * 100
        rx, ry = np.log(x[ok]).diff(), np.log(y[ok]).diff()
        rows.append({"coin": c, "days": int(ok.sum()), "return corr": rx.corr(ry),
                     "median |gap|%": gap.abs().median(), "max |gap|%": gap.abs().max(),
                     "on": f"{gap.abs().idxmax():%Y-%m-%d}" if len(gap) else "",
                     "days |gap|>2%": int((gap.abs() > 2).sum()),
                     "perp %/yr": 100 * ((x[ok].iloc[-1] / x[ok].iloc[0]) ** (365 / max(ok.sum(), 1)) - 1),
                     "spot %/yr": 100 * ((y[ok].iloc[-1] / y[ok].iloc[0]) ** (365 / max(ok.sum(), 1)) - 1)})
    C = pd.DataFrame(rows)
    print("\n1. the prices: daily log returns perp vs spot, and the gap between the two closes")
    print(C.to_string(index=False))
    bad = C[(C["return corr"] < 0.99) | (C["max |gap|%"] > 5)]
    print("   every coin agrees (return corr >= 0.99, gap never above 5%)" if bad.empty else
          f"   CHECK: {', '.join(bad.coin)} disagree (corr below 0.99 or a gap above 5%): those files differ")

    lbs = [0] if a.ensemble else _lb_sets(a.lookbacks)[0]

    def book(D, ph):
        return run_trend(D, lbs, vt, md, a.cost_bp, a.max_gross, a.max_w, fast=a.fast_span, kind=a.signal,
                         regime=a.regime, rebal=n, ensemble=_ensemble(a), phase=ph)

    phases = list(range(n)) + ["all"]
    rp, rs, out = {}, {}, []
    for ph in phases:
        Rp, Rs = book(Dp, ph), book(Ds, ph)
        rp[ph], rs[ph] = Rp["ret"], Rs["ret"]
        J = pd.concat([Rp["ret"], Rs["ret"]], axis=1, sort=True).dropna()
        sp, ss = stats(Rp["ret"]), stats(Rs["ret"])
        out.append({"trades on": phase_name(ph, n), "perp sharpe": sp.get("sharpe"), "perp %/yr": sp.get("%/yr"),
                    "perp maxDD%": sp.get("maxDD%"), "spot sharpe": ss.get("sharpe"), "spot %/yr": ss.get("%/yr"),
                    "spot maxDD%": ss.get("maxDD%"), "perp vs spot corr": J.corr().iloc[0, 1],
                    "funding %/yr": 100 * Rp["fund"].sum() / max(len(Rp["ret"]) / 365, 1e-9)})
    O = pd.DataFrame(out)
    print(f"\n2. the book on each set of prices, at each trading weekday and as {n} tranches (perp vs spot corr = daily "
          f"returns of the two books on the same days)")
    print(O.to_string(index=False))

    R = pd.DataFrame({phase_name(p, n): rp[p] for p in phases}).dropna()
    one = [phase_name(p, n) for p in range(n)]
    cm = R[one].corr().to_numpy()
    off = cm[~np.eye(len(one), dtype=bool)]
    print(f"\n3. how much the weekday matters, on perps: daily return correlation between two weekdays: average "
          f"{off.mean():.2f}, lowest {off.min():.2f}; Sharpe from {O['perp sharpe'].iloc[:n].min():.2f} to "
          f"{O['perp sharpe'].iloc[:n].max():.2f}, tranches {O['perp sharpe'].iloc[n]:.2f}")
    Y = R.groupby(R.index.year).apply(lambda x: 100 * ((1 + x).prod() - 1))
    Y["spread"] = Y[one].max(axis=1) - Y[one].min(axis=1)
    print("   return by calendar year, %, at each weekday:")
    print(Y.to_string())
    if a.out:
        out_d = Path(a.out).expanduser()
        out_d.mkdir(parents=True, exist_ok=True)
        C.to_csv(out_d / "compare_prices.csv", index=False)
        O.to_csv(out_d / "compare_books.csv", index=False)
        R.to_csv(out_d / "compare_returns_perp.csv")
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

    # 9) every signal kind stays in [-1, 1] and points up on the steady uptrend
    kinds_ok = []
    for kd in SIGNALS:
        Sk, _ = signals(up, [10, 20, 40], kind=kd)
        v = Sk["AAA"].dropna()
        kinds_ok.append((kd, float(v.abs().max()), float(v.mean())))
    oks.append(("signals " + ", ".join(f"{k} max {m:.2f} mean {u:+.2f}" for k, m, u in kinds_ok) + " (expect <= 1, > 0)",
                all(m <= 1 + 1e-12 and u > 0 for _, m, u in kinds_ok)))

    # 10) trading every 7 days: the weights do not change between trading days
    W7 = run_trend(D3, [20, 40], 0.3, rebal=7)["W"]
    chg = (W7.diff().abs().sum(axis=1) > 1e-12).to_numpy()
    pos = np.arange(900)[900 - len(W7):]
    oks.append((f"every 7 days: weight changes only on trading days ({int(chg[1:].sum())} changes, all on day % 7 == 0)",
                bool(np.all(pos[1:][chg[1:]] % 7 == 0))))

    # 11) BTC regime: with BTC trending down, an alt that trends up is not held long
    Pr = pd.DataFrame({"BTC": 100 * np.exp(np.cumsum(-0.003 + rng.normal(0, 0.01, 900))), "ALT": up["AAA"].to_numpy()},
                      index=days)
    Dr = {"P": Pr, "F": pd.DataFrame(0.0, index=days, columns=["BTC", "ALT"])}
    Wr = run_trend(Dr, [20, 40], 0.3, regime=True)["W"]
    oks.append((f"BTC regime: ALT long on {int((Wr['ALT'].iloc[200:] > 0).sum())} days while BTC falls (expect few)",
                (Wr["ALT"].iloc[200:] > 0).mean() < 0.1))

    # 12) deflated Sharpe: the best of 200 coin flips is luck; a real edge over 3 years is not
    flips = {i: pd.Series(rng.normal(0, 0.01, 1000)) for i in range(200)}
    srs = pd.Series({i: f.mean() / f.std() for i, f in flips.items()})
    pb, s0 = deflated_sharpe(flips[int(srs.idxmax())], 200, float(srs.var()))
    good = pd.Series(rng.normal(0.003, 0.01, 1000))
    pg, _ = deflated_sharpe(good, 200, float(srs.var()))
    oks.append((f"deflated Sharpe: best of 200 noise series {100 * pb:.0f}% (expect < 95), a real edge {100 * pg:.0f}% "
                f"(expect > 99); no-skill best Sharpe {s0:.2f}", pb < 0.95 and pg > 0.99))

    # 13) warm-up: the book's own volatility is read only from days it held something, so it trades only after 30
    #     such days instead of taking the empty warm-up for a calm market
    R13 = run_trend(D3, [20, 40], 0.3)
    S13, va13 = signals(D3["P"], [20, 40])
    first_sig = int(np.argmax((S13.notna().sum(axis=1) > 0).to_numpy()))
    first_w = int(np.argmax((R13["gross"] > 0).to_numpy())) + (900 - len(R13["gross"]))
    oks.append((f"warm-up: first signal on day {first_sig}, first position on day {first_w} (expect at least 30 days later)",
                first_w - first_sig >= 30))

    # 14) ensemble: two copies of one signal give that signal's book; brk and ema together sit between the two
    Wa14 = run_trend(D3, [20, 40], 0.3)["W"]
    Wb14 = run_trend(D3, [20, 40], 0.3, ensemble=[("tsmom", [20, 40]), ("tsmom", [20, 40])])["W"]
    Se, _ = signals(D3["P"], [20, 40], kind="brk")
    Sm, _ = signals(D3["P"], [20, 40], kind="ema")
    Wc = run_trend(D3, [20, 40], 0.3, ensemble=[("brk", [20, 40]), ("ema", [20, 40])])
    oks.append(("ensemble: two copies of one signal = that signal's book; a two-signal book trades",
                np.allclose(Wa14.to_numpy(), Wb14.to_numpy()) and Wc["gross"].mean() > 0 and Se.notna().any().any()
                and Sm.notna().any().any()))

    # 15) stitched carry: file A (+1% a day) then file B (+2% a day) from its own start; a constant before A
    import tempfile
    tmp = Path(tempfile.mkdtemp(prefix="trendlab_"))
    eA = pd.Series(np.cumprod(np.full(10, 1.01)), index=days[10:20])
    eB = pd.Series(np.cumprod(np.full(10, 1.02)), index=days[15:25])
    eA.to_frame("x").to_csv(tmp / "a.csv")
    eB.to_frame("y").to_csv(tmp / "b.csv")
    ns = argparse.Namespace(carry_const=None, carry_file=f"{tmp / 'a.csv'},{tmp / 'b.csv'}", carry_col="x,y",
                            carry_fill=36.5)
    rc15, _ = carry_returns(ns, days[:30])
    ok15 = (abs(rc15.loc[days[12]] - 0.01) < 1e-12 and abs(rc15.loc[days[18]] - 0.02) < 1e-12
            and abs(rc15.loc[days[5]] - ((1.365) ** (1 / 365) - 1)) < 1e-12 and abs(rc15.loc[days[15]] - 0.01) < 1e-12)
    oks.append((f"stitched carry: day 12 {100 * rc15.loc[days[12]]:.1f}% (A), day 18 {100 * rc15.loc[days[18]]:.1f}% (B), "
                f"day 5 the 36.5%/yr fill", ok15))

    # 16) spot files: read like perps, with no funding
    pd.DataFrame({"ts": (pd.date_range("2018-01-01", periods=24 * 400, freq="h") - pd.Timestamp("1970-01-01"))
                  // pd.Timedelta(milliseconds=1), "close": 100.0, "vol": 1.0}).to_csv(tmp / "BTC_spot1h.csv.gz", index=False)
    D16 = load_daily(tmp, ["BTC"], kind="spot")
    oks.append((f"spot files: {D16['P'].shape[0]} days, funding total {float(D16['F'].abs().sum().sum()):.1f} (expect 400, 0)",
                D16["P"].shape[0] == 400 and float(D16["F"].abs().sum().sum()) == 0.0))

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

    # 17) trading days on the calendar: the same prices read from a file that starts 3 days later trade on the same
    #     days and end up with the same weights; counted from the first row (the old rule) they do not
    Dl = {"P": D3["P"].iloc[3:], "F": D3["F"].iloc[3:]}
    Wc0, Wc1 = (run_trend(D, [20, 40], 0.3, rebal=7, phase=2)["W"] for D in (D3, Dl))
    Ws0, Ws1 = (run_trend(D, [20, 40], 0.3, rebal=7)["W"] for D in (D3, Dl))
    tail = days[400:]
    dc = float((Wc0.loc[tail] - Wc1.loc[tail]).abs().max().max())
    ds = float((Ws0.loc[tail] - Ws1.loc[tail]).abs().max().max())
    chg17 = Wc0.index[(Wc0.diff().abs().sum(axis=1) > 1e-12).to_numpy()][1:]
    # what is left on the calendar is the volatility EWMA's memory of the 3 extra days, fading
    ok17 = dc < 1e-5 and ds > 1e-3 and bool(np.all(_daynum(chg17) % 7 == 2))
    oks.append((f"calendar trading days: a file 3 days shorter, largest weight difference {dc:.0e} on the calendar, "
                f"{ds:.2f} counted from the first row (expect ~0, > 0); trades only on {phase_name(2, 7)}s", ok17))

    # 18) tranches: the average of the 7 weekday books, so some of the book trades every day
    Wall = run_trend(D3, [20, 40], 0.3, rebal=7, phase="all")["W"]
    Wavg = sum(run_trend(D3, [20, 40], 0.3, rebal=7, phase=p)["W"].reindex(Wall.index).fillna(0.0) for p in range(7)) / 7
    traded = float((Wall.diff().abs().sum(axis=1).iloc[200:] > 1e-12).mean())
    ok18 = float((Wall - Wavg).abs().max().max()) < 1e-9 and traded > 0.95
    oks.append((f"tranches: the book = the average of the 7 weekday books (difference "
                f"{float((Wall - Wavg).abs().max().max()):.0e}); it trades on {100 * traded:.0f}% of days (expect ~100)", ok18))

    for s, ok in oks:
        print(f"  {'PASS' if ok else 'FAIL'}  {s}")
    print("ALL PASS" if all(ok for _, ok in oks) else "SOME FAILED")
    return 0 if all(ok for _, ok in oks) else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("backtest", "blend", "search", "stress", "compare", "selftest"):
        p = sub.add_parser(name)
        p.add_argument("--data", default="~/hma_data/fundspread/binance")
        p.add_argument("--universe", default="all", choices=["all", "majors"])
        p.add_argument("--symbols", default="", help="base assets (overrides --universe)")
        p.add_argument("--exclude", default="")
        p.add_argument("--since", default="")
        p.add_argument("--until", default="", help="last day used, e.g. 2019-12-31")
        p.add_argument("--min-days", type=int, default=365, help="leave out coins with less history")
        p.add_argument("--lookbacks", default="10,20,40,80;20,40,80,160;40,80,160",
                       help="sets of lookbacks in days, ';' between sets (blend uses the first set)")
        p.add_argument("--vol-targets", default="20,30,40", help="annual volatility targets of the trend book, %%")
        p.add_argument("--modes", default="ls,lo", help="ls, lo, ls50, xs, fund (see the top of the output); blend "
                                                        "uses the first")
        p.add_argument("--cost-bp", type=float, default=5.0, help="trading cost per side, bp of the weight changed")
        p.add_argument("--max-gross", type=float, default=4.0)
        p.add_argument("--max-w", type=float, default=0.5, help="largest weight in one coin, x capital")
        p.add_argument("--signal", default="tsmom", choices=list(SIGNALS), help="backtest/blend: the signal")
        p.add_argument("--regime", action="store_true", help="backtest/blend: other coins follow BTC's direction")
        p.add_argument("--ensemble", default="", help="backtest/blend: several signals averaged into one book, e.g. "
                                                      "\"brk:5,10,20,40;ema:10,20,40,80\" (overrides --signal, "
                                                      "--lookbacks)")
        p.add_argument("--rebal-days", type=int, default=1, help="backtest/blend: days between trades")
        p.add_argument("--rebal-phase", default="start", help="which days trade when --rebal-days > 1: start (every "
                                                             "N-th row from the first: the old rule), all (N tranches, "
                                                             "one per weekday), or 0..N-1 (calendar; with 7, 4 = Monday)")
        p.add_argument("--fast-span", type=int, default=0, help="also a fast volatility estimate over this many days; "
                                                                "sizes use the larger of the two (0 = off), e.g. 10")
        p.add_argument("--carry-file", default="~/hma_data/carryrisk/margin_curve_equity.csv")
        p.add_argument("--carry-col", default="", help="blend: which carry run (default: the first column)")
        p.add_argument("--file-kind", default="perp", choices=["perp", "spot"], help="perp files (with funding) or spot "
                                                                                     "files (no funding: before perps "
                                                                                     "existed)")
        p.add_argument("--carry-fill", type=float, default=None, help="blend/stress: %% a year on the days no carry file "
                                                                      "covers")
        p.add_argument("--hl-share", type=float, default=0.5, help="stress: share of the carry capital on Hyperliquid")
        p.add_argument("--carry-lev", type=float, default=5.0, help="stress: carry leverage per leg")
        p.add_argument("--recovery", type=float, default=0.0, help="stress: %% a failed exchange gives back")
        p.add_argument("--naked-move", type=float, default=5.0, help="stress: %% the unhedged leg moves before it is closed")
        p.add_argument("--depeg", type=float, default=10.0, help="stress: %% a stablecoin loses")
        p.add_argument("--funding-flip", type=float, default=10.0, help="stress: %%/yr funding against the carry book")
        p.add_argument("--carry-const", type=float, default=None, help="blend: instead of the file, a carry book that "
                                                                       "earns this %% a year every day (to reach back "
                                                                       "before the carry history starts)")
        p.add_argument("--shares", default="0,0.25,0.5,0.6,0.7,0.8,0.9,1", help="blend: capital shares in carry")
        p.add_argument("--out", default="~/hma_data/trendlab")
    a = ap.parse_args()
    if a.out in ("", "none"):
        a.out = ""
    return {"backtest": cmd_backtest, "blend": cmd_blend, "search": cmd_search, "stress": cmd_stress,
            "compare": cmd_compare, "selftest": cmd_selftest}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
