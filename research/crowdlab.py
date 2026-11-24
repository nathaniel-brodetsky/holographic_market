#!/usr/bin/env python3
"""
crowdlab.py -- independent checks of the crowd-fade book (crowd_strategy.py: long the coins whose all-accounts
long/short ratio on Binance is lowest, short the highest, among the 50 most traded USD-M perpetuals, held 7 days in
7 daily tranches, traded 1 h after the close). It reads the same binance-data folder with crowd_strategy's own
layout, rebuilds the book with the same rule (checked against crowd_strategy.backtest), then asks what the book is
made of and how it sits next to the carry and trend books.

  report    1. the book by period, split into price, funding and costs
            2. its two legs against the market, and its betas
            3. how much of it is momentum or funding carry: rank overlap, factor books, a regression with
               overlap-robust t-stats, and the book rebuilt on the part of the signal they do not explain
            4. the months that made it, and a block bootstrap of its Sharpe
            5. the worst squeezes on the short leg
            6. the neighbourhood of the rule (share, hold, universe, which ratio), counted as tries
            7. market impact by capital
            8. next to the carry and trend books: correlation and three-book blends
  checks    9. the book as traded: positions that drift inside the week instead of weights fixed every day
            10. where its money comes from, dev and held out: by coin, by the coin's age, by how extreme the
                funding was, with the market impact each slice pays
            11. risk limits that leave the picks alone (trim a drifted position, close a losing one), for reading
  selftest  synthetic data with known answers, and a small fake binance-data folder read by both loaders

  python research/crowdlab.py selftest --strategy research/crowd_strategy.py
  python research/crowdlab.py report --data ~/binance-data --strategy research/crowd_strategy.py
  python research/crowdlab.py checks --data ~/binance-data --strategy research/crowd_strategy.py

The rule is never changed on the held-out years: what runs there is the frozen rule, its parts and its neighbours,
read and not chosen from. Returns are on capital (gross 1x: half long, half short), no risk-free rate taken off.
Nothing here sends orders.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import importlib.util
import io
import warnings
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

FIELDS = ("count_long_short_ratio", "count_toptrader_long_short_ratio", "sum_toptrader_long_short_ratio",
          "sum_taker_long_short_vol_ratio", "sum_open_interest_value")
DAY, HOUR = 86_400_000, 3_600_000
PD_OPTS = {"display.width": 250, "display.max_columns": 40, "display.max_rows": 300}


def _fmt():
    for k, v in PD_OPTS.items():
        pd.set_option(k, v)
    pd.set_option("display.float_format", lambda x: f"{x:,.2f}")


def load_strategy(path):
    p = Path(path).expanduser()
    if not p.exists():
        raise SystemExit(f"{p} not found: pass --strategy <path to crowd_strategy.py>")
    spec = importlib.util.spec_from_file_location("crowd_strategy", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ── data: the same files and the same reading as crowd_strategy, every metrics field at once ─────────────────────
def last_readings(z: Path) -> dict:
    """The day's last 5-minute reading (by create_time) of every field, as crowd_strategy.last_reading does for one."""
    with zipfile.ZipFile(z) as f:
        text = f.read(next(x for x in f.namelist() if x.endswith(".csv"))).decode()
    rows = list(csv.reader(io.StringIO(text)))
    if not rows:
        return {k: np.nan for k in FIELDS}
    head = rows[0]
    col = {k: head.index(k) for k in FIELDS if k in head}
    tc = head.index("create_time") if "create_time" in head else None
    body = [r for r in rows[1:] if r]
    if tc is not None:
        body.sort(key=lambda r: r[tc] if tc < len(r) else "")
    out = {k: np.nan for k in FIELDS}
    for k, c in col.items():                      # the last non-empty value by time, as crowd_strategy reads one
        for r in reversed(body):
            if c < len(r) and r[c] != "":
                out[k] = float(r[c])
                break
    return out


def hour_parts(root: Path, dates: list[str], syms: list[str], hours: int) -> tuple[np.ndarray, np.ndarray]:
    """crowd_strategy.hour_returns split in two: the price return from `hours` after one close to `hours` after the
    next, and the funding a long paid in between (their difference is hour_returns)."""
    day0 = (dt.date.fromisoformat(dates[0]) - dt.date(1970, 1, 1)).days
    n, m = len(dates), len(syms)
    price, fund = np.full((n, m), np.nan), np.zeros((n, m))
    for j, s in enumerate(syms):
        opens = {}
        for z in sorted((root / "um" / "klines" / s / "1h").glob(f"{s}-1h-*.zip")):
            with zipfile.ZipFile(z) as f:
                text = f.read(next(x for x in f.namelist() if x.endswith(".csv"))).decode()
            for r in csv.reader(io.StringIO(text)):
                if r and r[0].isdigit():
                    t = int(r[0])
                    t = t // 1000 if t > 10**14 else t
                    opens[t // HOUR] = float(r[1])
        for i in range(n):
            price[i, j] = opens.get((day0 + 1 + i) * 24 + hours, np.nan)
        fr = root / "um" / "fundingRate" / s / f"{s}-fundingRate.csv"
        if fr.exists():
            with fr.open(newline="") as f:
                for r in csv.DictReader(f):
                    i = (int(r["funding_time"]) - hours * HOUR) // DAY - day0
                    if 0 <= i < n:
                        fund[i, j] += float(r["funding_rate"])
    before = np.vstack([np.full((1, m), np.nan), price[:-1]])
    return price / before - 1, fund


class Panel:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def load_panel(cs, root: Path, first: str, last: str, hours: int, cache: Path | None = None,
               refresh: bool = False) -> Panel:
    """Days x symbols from 40 days before `first`: daily closes, quote volume, funding a day, the last reading of
    every metrics field, and the hour-shifted price return and funding. Cached as one .npz (the metrics zips are slow
    to read)."""
    cf = cache / f"crowd_panel_{first}_{last}_h{hours}.npz" if cache else None
    if cf and cf.exists() and not refresh:
        z = np.load(cf, allow_pickle=False)
        return Panel(dates=[str(d) for d in z["dates"]], syms=[str(s) for s in z["syms"]], close=z["close"],
                     qvol=z["qvol"], funding=z["funding"], pr=z["pr"], fund=z["fund"],
                     metrics={k: z[k] for k in FIELDS}, hours=hours)
    start = (dt.date.fromisoformat(first) - dt.timedelta(days=40)).isoformat()
    dates, day0 = cs.day_index(start, last)
    syms = cs.coins(root)
    n, m = len(dates), len(syms)
    close, qvol, funding = np.full((n, m), np.nan), np.full((n, m), np.nan), np.full((n, m), np.nan)
    metrics = {k: np.full((n, m), np.nan) for k in FIELDS}
    row = {d: i for i, d in enumerate(dates)}
    for j, s in enumerate(syms):
        with (root / "um" / "klines1d" / f"{s}.csv").open(newline="") as f:
            for r in csv.DictReader(f):
                i = int(r["open_time"]) // DAY - day0
                if 0 <= i < n:
                    close[i, j], qvol[i, j] = float(r["close"]), float(r["quote_volume"])
        fr = root / "um" / "fundingRate" / s / f"{s}-fundingRate.csv"
        if fr.exists():
            funding[:, j] = 0.0
            with fr.open(newline="") as f:
                for r in csv.DictReader(f):
                    i = int(r["funding_time"]) // DAY - day0
                    if 0 <= i < n:
                        funding[i, j] += float(r["funding_rate"])
        folder = root / "um" / "metrics" / s
        if folder.is_dir():
            for d, i in row.items():
                z = folder / f"{s}-metrics-{d}.zip"
                if z.exists():
                    for k, v in last_readings(z).items():
                        metrics[k][i, j] = v
        if (j + 1) % 50 == 0:
            print(f"   read {j + 1} of {m} symbols", flush=True)
    pr, fund = hour_parts(root, dates, syms, hours) if hours else (
        close / np.vstack([np.full((1, m), np.nan), close[:-1]]) - 1, np.nan_to_num(funding))
    P = Panel(dates=dates, syms=syms, close=close, qvol=qvol, funding=funding, pr=pr, fund=fund, metrics=metrics,
              hours=hours)
    if cf:
        cf.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cf, dates=np.array(dates), syms=np.array(syms), close=close, qvol=qvol, funding=funding,
                            pr=pr, fund=fund, **metrics)
    return P


# ── the rule, with its numbers as arguments (crowd_strategy fixes TOP 50, Q 0.2, HOLD 7) ─────────────────────────
def trailing_mean(a: np.ndarray, k: int) -> np.ndarray:
    out = np.full(a.shape, np.nan)
    if len(a) >= k:
        last = len(a) - k + 1
        s = a[:last].astype(float)
        for t in range(1, k):
            s = s + a[t: t + last]
        out[k - 1:] = s / k
    return out


def universe(close: np.ndarray, qvol: np.ndarray, top: int = 50) -> np.ndarray:
    liq = trailing_mean(qvol, 30)
    before = np.vstack([np.full((30, close.shape[1]), np.nan), close[:-30]])
    ok = np.isfinite(close) & np.isfinite(before) & np.isfinite(liq)
    out = np.zeros(close.shape, dtype=bool)
    for i in range(len(close)):
        idx = np.flatnonzero(ok[i])
        if len(idx):
            out[i, idx[np.argsort(-liq[i, idx], kind="stable")[:top]]] = True
    return out


def pick(x: np.ndarray, inu: np.ndarray, q: float = 0.2) -> np.ndarray:
    w = np.zeros(len(x))
    idx = np.flatnonzero(inu & np.isfinite(x))
    if len(idx):
        v = x[idx]
        longs, shorts = idx[v > np.quantile(v, 1 - q)], idx[v < np.quantile(v, q)]
        if len(longs) and len(shorts):
            w[longs], w[shorts] = 0.5 / len(longs), -0.5 / len(shorts)
    return w


def holdings(x: np.ndarray, inu: np.ndarray, start: int, hold: int = 7, q: float = 0.2):
    n, m = x.shape
    held, traded = np.zeros((n, m)), np.zeros(n)
    for k in range(hold):
        w = np.zeros(m)
        for i in range(start + k, n - 1):
            if (i - start - k) % hold == 0:
                new = pick(x[i], inu[i], q)
                traded[i] += np.abs(new - w).sum() / hold
                w = new
            held[i + 1] += w / hold
    return held, traded


def run_book(P: Panel, x: np.ndarray, start: int, top: int = 50, q: float = 0.2, hold: int = 7,
             cost_bp: float = 9.0, inu: np.ndarray | None = None) -> dict:
    """The book on signal x (higher = held long), split: price + funding - costs = net (crowd_strategy's net)."""
    inu = universe(P.close, P.qvol, top) if inu is None else inu
    held, traded = holdings(x, inu, start, hold, q)
    ok = np.isfinite(P.pr)
    pr, fu = np.where(ok, P.pr, 0.0), np.where(ok, P.fund, 0.0)
    rr = pr - fu
    price, fundp = (held * pr).sum(axis=1), -(held * fu).sum(axis=1)
    cost = traded * cost_bp / 2 / 1e4
    s = slice(start, None)
    idx = pd.DatetimeIndex(P.dates[start:])
    ser = lambda a: pd.Series(a[s], index=idx)
    return {"net": ser(price + fundp - cost), "price": ser(price), "funding": ser(fundp), "cost": ser(cost),
            "long": ser((np.clip(held, 0, None) * rr).sum(axis=1)), "short": ser((np.clip(held, None, 0) * rr).sum(axis=1)),
            "held": held, "traded": traded, "inu": inu, "rr": rr}


# ── statistics ─────────────────────────────────────────────────────────────────────────────────────────────────
def stats(s: pd.Series) -> dict:
    s = s.dropna()
    if len(s) < 30:
        return {}
    if s.std() == 0:                                      # a constant (the constant-carry book): no risk to measure
        return {"%/yr": 100 * ((1 + s).prod() ** (365 / len(s)) - 1), "%/yr arith": 100 * s.mean() * 365,
                "vol%/yr": 0.0, "maxDD%": 0.0, "worst day%": 100 * s.min(), "days": len(s)}
    eq = (1 + s).cumprod()
    yrs = len(s) / 365
    dd = eq / eq.cummax() - 1
    msum = s.groupby(s.index.to_period("M")).sum()
    return {"%/yr": 100 * (eq.iloc[-1] ** (1 / yrs) - 1) if eq.iloc[-1] > 0 else -100.0,
            "%/yr arith": 100 * s.mean() * 365, "vol%/yr": 100 * s.std() * np.sqrt(365),
            "sharpe": s.mean() / s.std() * np.sqrt(365),
            "sharpe months": msum.mean() / msum.std(ddof=1) * np.sqrt(12) if len(msum) > 2 else np.nan,
            "maxDD%": 100 * dd.min(), "worst day%": 100 * s.min(), "days": len(s)}


def ols_nw(y: np.ndarray, X: np.ndarray, lags: int = 7) -> tuple[np.ndarray, np.ndarray]:
    """OLS coefficients and Newey-West t-stats (Bartlett weights): overlapping 7-day holdings make daily
    residuals autocorrelated, and plain t-stats would overstate."""
    ok = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    y, X = y[ok], X[ok]
    XtX_inv = np.linalg.inv(X.T @ X)
    b = XtX_inv @ X.T @ y
    u = y - X @ b
    Xu = X * u[:, None]
    S = Xu.T @ Xu
    for l in range(1, lags + 1):
        w = 1 - l / (lags + 1)
        G = Xu[l:].T @ Xu[:-l]
        S += w * (G + G.T)
    V = XtX_inv @ S @ XtX_inv
    return b, b / np.sqrt(np.diag(V))


def deflated_sharpe(ret: pd.Series, n_trials: int, sr_var: float) -> tuple[float, float]:
    """Bailey and Lopez de Prado (2014), as in trendlab: probability the Sharpe is more than the best of n_trials
    no-skill tries; and the annual Sharpe such a best would show."""
    from statistics import NormalDist
    nd = NormalDist()
    r = ret.dropna()
    T = len(r)
    sr = r.mean() / r.std() if r.std() > 0 else 0.0
    emc = 0.5772156649
    sr0 = np.sqrt(sr_var) * ((1 - emc) * nd.inv_cdf(1 - 1 / n_trials) + emc * nd.inv_cdf(1 - 1 / (n_trials * np.e))) \
        if n_trials > 1 and sr_var > 0 else 0.0
    g3, g4 = float(r.skew()), float(r.kurt()) + 3.0
    den = np.sqrt(max(1 - g3 * sr + (g4 - 1) / 4 * sr ** 2, 1e-12))
    return float(nd.cdf((sr - sr0) * np.sqrt(T - 1) / den)), float(sr0 * np.sqrt(365))


def block_bootstrap_sharpe(s: pd.Series, block: int = 20, reps: int = 2000, seed: int = 7) -> np.ndarray:
    """Annual Sharpe of `reps` circular block resamples (blocks of `block` days keep the overlap's autocorrelation)."""
    a = s.dropna().to_numpy()
    n = len(a)
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(n / block))
    out = np.empty(reps)
    for k in range(reps):
        st = rng.integers(0, n, nb)
        idx = ((st[:, None] + np.arange(block)[None, :]) % n).ravel()[:n]
        x = a[idx]
        out[k] = x.mean() / x.std() * np.sqrt(365) if x.std() > 0 else 0.0
    return out


def xs_rank_corr(a: np.ndarray, b: np.ndarray, mask: np.ndarray, min_n: int = 10) -> np.ndarray:
    """Each day's Spearman rank correlation between a and b over the coins in mask."""
    ok = mask & np.isfinite(a) & np.isfinite(b)
    A = pd.DataFrame(np.where(ok, a, np.nan)).rank(axis=1).to_numpy()
    B = pd.DataFrame(np.where(ok, b, np.nan)).rank(axis=1).to_numpy()
    with warnings.catch_warnings():                       # days with no coin: NaN, said once by the caller
        warnings.simplefilter("ignore", RuntimeWarning)
        A = A - np.nanmean(A, axis=1, keepdims=True)
        B = B - np.nanmean(B, axis=1, keepdims=True)
    num = np.nansum(A * B, axis=1)
    den = np.sqrt(np.nansum(A * A, axis=1) * np.nansum(B * B, axis=1))
    out = np.where((ok.sum(axis=1) >= min_n) & (den > 0), num / np.where(den > 0, den, 1), np.nan)
    return out


def residual_signal(x: np.ndarray, Z: list[np.ndarray], mask: np.ndarray, min_n: int = 10) -> np.ndarray:
    """Each day, x regressed across the coins in mask on a constant and the standardized Z: the residual is the part of
    the signal the Z do not explain."""
    n, m = x.shape
    out = np.full((n, m), np.nan)
    for i in range(n):
        cols = [x[i]] + [z[i] for z in Z]
        ok = mask[i] & np.all([np.isfinite(c) for c in cols], axis=0)
        if ok.sum() < max(min_n, len(Z) + 3):
            continue
        Xz = [np.ones(ok.sum())]
        for z in Z:
            v = z[i, ok]
            sd = v.std()
            Xz.append((v - v.mean()) / sd if sd > 0 else v * 0)
        X = np.column_stack(Xz)
        b, *_ = np.linalg.lstsq(X, x[i, ok], rcond=None)
        out[i, ok] = x[i, ok] - X @ b
    return out


def past_return(close: np.ndarray, L: int) -> np.ndarray:
    before = np.vstack([np.full((L, close.shape[1]), np.nan), close[:-L]])
    return close / before - 1


def trailing_sum(a: np.ndarray, L: int) -> np.ndarray:
    return trailing_mean(np.nan_to_num(a), L) * L


def impact_matrix(held: np.ndarray, sig: np.ndarray, vol: np.ndarray, capital: float, Y: float) -> np.ndarray:
    """Square-root impact, as carryrisk: each coin's net trade between days (all tranches netted) pays
    Y x its daily volatility x sqrt(trade $ / its daily traded value $), as a share of capital, on the day after;
    days x coins."""
    trade = np.abs(np.diff(held, axis=0, prepend=held[:1]))
    dollars = trade * capital
    with np.errstate(invalid="ignore", divide="ignore"):
        return Y * sig * np.sqrt(np.where(vol > 0, dollars / vol, np.nan)) * trade


def impact_cost(held: np.ndarray, sig: np.ndarray, vol: np.ndarray, capital: float, Y: float) -> np.ndarray:
    return np.nansum(impact_matrix(held, sig, vol, capital, Y), axis=1)


# ── next to our books ──────────────────────────────────────────────────────────────────────────────────────────
MIXES = [(1, 0, 0), (0, 1, 0), (0, 0, 1), (0.5, 0.5, 0), (0.5, 0.25, 0.25), (0.4, 0.3, 0.3), (0.34, 0.33, 0.33),
         (0.6, 0.2, 0.2), (0.3, 0.4, 0.3), (0, 0.5, 0.5)]


def our_books(a) -> tuple[pd.Series | None, pd.Series | None]:
    """The trend book's daily returns (trendlab's saved returns, the column at --trend-vol) and the carry book's
    (carryrisk's saved equity, --carry-col)."""
    tr = cr = None
    tf = Path(a.trend_file).expanduser() if a.trend_file else None
    if tf and tf.exists():
        T = pd.read_csv(tf, index_col=0, parse_dates=True)
        col = next((c for c in T.columns if c.endswith(f"|{a.trend_vol:g}")), T.columns[0])
        tr = T[col].dropna()
    cf = Path(a.carry_file).expanduser() if a.carry_file else None
    if cf and cf.exists():
        E = pd.read_csv(cf, index_col=0, parse_dates=True)
        ce = E[a.carry_col if a.carry_col in E.columns else E.columns[0]].dropna()
        cr = ce.groupby(ce.index.floor("D")).last().pct_change().dropna()
    return tr, cr


def next_to_books(net: pd.Series, tr, cr, a, out: Path, tag: str) -> None:
    if tr is None and cr is None:
        print("   no trend or carry files found: pass --trend-file and --carry-file")
        return
    J = pd.concat({"crowd": net, **({"trend": tr} if tr is not None else {}), **({"carry": cr} if cr is not None else {})},
                  axis=1, sort=True)
    print("   correlation over the days each pair shares:")
    print(J.corr(min_periods=60).to_string())
    if tr is not None:
        bad = net <= net.quantile(0.05)
        print(f"   on the crowd book's worst 5% of days the trend book made {100 * tr.reindex(net.index)[bad].mean():+.3f}% "
              f"a day on average; on the trend book's worst 5% the crowd book made "
              f"{100 * net.reindex(tr.index)[tr <= tr.quantile(0.05)].mean():+.3f}%")
    const = pd.Series((1 + a.carry_const / 100) ** (1 / 365) - 1, index=net.index)
    for label, carry in ((f"carry at a constant {a.carry_const:g}%/yr", const), ("the real carry replay", cr)):
        if carry is None or tr is None:
            continue
        K = pd.concat({"c": carry, "t": tr, "x": net}, axis=1, sort=True).dropna()
        if len(K) < 60:
            continue
        rows = []
        for c_, t_, x_ in MIXES:
            st = stats(c_ * K.c + t_ * K.t + x_ * K.x)
            rows.append({"carry": c_, f"trend ({a.trend_vol:g}% vol)": t_, "crowd": x_, **{k: st.get(k) for k in
                         ("%/yr", "vol%/yr", "sharpe", "maxDD%", "worst day%")}})
        print(f"\n   capital split, rebalanced daily, {label} ({K.index[0]:%Y-%m-%d} .. {K.index[-1]:%Y-%m-%d}):")
        print(pd.DataFrame(rows).to_string(index=False))
    J.to_csv(out / f"{tag}_vs_books.csv")


# ── the book as it would be traded: weights drift inside the week ───────────────────────────────────────────────
def bh_core(x: np.ndarray, inu: np.ndarray, pr: np.ndarray, fu: np.ndarray, start: int, hold: int = 7,
            q: float = 0.2, cost_bp: float = 9.0, cap: float = np.inf, stop: float = np.inf) -> dict:
    """The same picks, held as positions rather than as weights: each tranche buys its seventh at the trade and lets
    it ride with the price until its next rebalance, which trades back from where the positions drifted. Returns stay
    on a fixed capital (as crowd_strategy), so a short whose coin triples is three times its first size.
    Risk limits, both off by default and neither touching the picks: `cap` trims a position back to cap x its size at
    the trade once it drifts past that; `stop` closes a position for the rest of its week once it has lost that share
    of capital. Both trade at the next 01:00, with the day's other trades, and pay the same cost.
    pr and fu: price return and funding per day, 0 where there is no price."""
    n, m = x.shape
    c = cost_bp / 2 / 1e4
    price, fundp, cost = np.zeros(n), np.zeros(n), np.zeros(n)
    pc, fc, expo = np.zeros((n, m)), np.zeros((n, m)), np.zeros((n, m))
    trims = stops = 0
    for k in range(hold):
        v, entry, run = np.zeros(m), np.zeros(m), np.zeros(m)
        for i in range(start + k, n - 1):
            if (i - start - k) % hold == 0:
                new = pick(x[i], inu[i], q) / hold
                cost[i] += np.abs(new - v).sum() * c
                v, entry, run = new.copy(), new.copy(), np.zeros(m)
            r, f = pr[i + 1], fu[i + 1]
            dp, df = v * r, -v * f
            pc[i + 1] += dp
            fc[i + 1] += df
            expo[i + 1] += v
            price[i + 1] += dp.sum()
            fundp[i + 1] += df.sum()
            run += dp + df
            v = v * (1 + r)
            if np.isfinite(cap):
                big = np.abs(v) > cap * np.abs(entry)
                if big.any():
                    tgt = np.where(big, cap * entry, v)
                    cost[i + 1] += np.abs(v - tgt).sum() * c
                    trims += int(big.sum())
                    v = tgt
            if np.isfinite(stop):
                hit = (run < -stop) & (v != 0)
                if hit.any():
                    cost[i + 1] += np.abs(v[hit]).sum() * c
                    stops += int(hit.sum())
                    v = np.where(hit, 0.0, v)
                    entry = np.where(hit, 0.0, entry)
    return {"net": price + fundp - cost, "price": price, "funding": fundp, "cost": cost, "pc": pc, "fc": fc,
            "expo": expo, "trims": trims, "stops": stops}


def book_bh(P: Panel, x: np.ndarray, start: int, inu: np.ndarray, **kw) -> dict:
    ok = np.isfinite(P.pr)
    R = bh_core(x, inu, np.where(ok, P.pr, 0.0), np.where(ok, P.fund, 0.0), start, **kw)
    idx = pd.DatetimeIndex(P.dates[start:])
    for k in ("net", "price", "funding", "cost"):
        R[k] = pd.Series(R[k][start:], index=idx)
    pos, neg = np.clip(R["expo"], 0, None), np.clip(R["expo"], None, 0)
    rr = np.where(ok, P.pr - P.fund, 0.0)
    R["long"] = pd.Series((pos * rr).sum(axis=1)[start:], index=idx)
    R["short"] = pd.Series((neg * rr).sum(axis=1)[start:], index=idx)
    return R


def worst_coin_weeks(contrib: np.ndarray, short_mask: np.ndarray, P: Panel, start: int, k: int = 10) -> pd.DataFrame:
    """One short coin's loss summed over 7 days, % of capital, the k worst (one per coin and week)."""
    c = np.where(short_mask, contrib, 0.0)
    roll = pd.DataFrame(c).rolling(7, min_periods=1).sum().to_numpy()[start:]
    order = np.argsort(roll, axis=None)[:400]
    seen, rows = set(), []
    for flat in order:
        i, j = np.unravel_index(flat, roll.shape)
        if (j, i // 7) in seen:
            continue
        seen.add((j, i // 7))
        move = P.close[start + i, j] / P.close[max(start + i - 7, 0), j] - 1
        rows.append({"7 days to": P.dates[start + i], "coin": P.syms[j], "% of capital": 100 * roll[i, j],
                     "coin's move %": 100 * move})
        if len(rows) == k:
            break
    return pd.DataFrame(rows)


def listing_dates(root: Path, syms: list[str]) -> dict:
    """Each symbol's first daily kline (its first day trading as a USD-M perpetual in the folder)."""
    out = {}
    for s in syms:
        f = root / "um" / "klines1d" / f"{s}.csv"
        try:
            with f.open(newline="") as fh:
                r = next(csv.DictReader(fh))
            out[s] = pd.Timestamp(int(r["open_time"]), unit="ms")
        except (OSError, StopIteration, KeyError, ValueError):
            out[s] = pd.NaT
    return out


def cmd_checks(a) -> int:
    """9-11: the book as traded (positions that drift), where its funding comes from, and risk limits."""
    _fmt()
    cs = load_strategy(a.strategy)
    root = Path(a.data).expanduser()
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    print(f"loading {root} from {a.dev_from} to {a.to} (cached in {out}) ...", flush=True)
    P = load_panel(cs, root, a.dev_from, a.to, a.hours, out, a.refresh)
    start = P.dates.index(a.dev_from)
    x0 = -P.metrics["count_long_short_ratio"]
    inu = universe(P.close, P.qvol, 50)
    base = run_book(P, x0, start, cost_bp=a.cost_bp, inu=inu)
    bh = book_bh(P, x0, start, inu, cost_bp=a.cost_bp)
    periods = {"dev": (a.dev_from, a.dev_to), "held out": (a.hold_from, a.to), "all": (a.dev_from, a.to)}

    # 9. as traded
    print(f"\n9. the book as it would be traded: the rule's book keeps each tranche's weights fixed every day (a free "
          f"daily rebalance inside the week); traded, each tranche buys its positions and lets them drift with the "
          f"price until its next rebalance. Same picks, same {a.cost_bp:g} bp, funding on the drifted size.")
    rows = []
    for name, (p0, p1) in periods.items():
        for lab, B in (("fixed weights (the rule)", base), ("drifting positions", bh)):
            st = stats(_period(B["net"], p0, p1))
            yrs = max(len(_period(B["net"], p0, p1)) / 365, 1e-9)
            rows.append({"period": name, "book": lab, **{k: st.get(k) for k in ("%/yr", "vol%/yr", "sharpe", "maxDD%",
                         "worst day%")}, "price %/yr": 100 * _period(B["price"], p0, p1).sum() / yrs,
                         "funding %/yr": 100 * _period(B["funding"], p0, p1).sum() / yrs,
                         "costs %/yr": -100 * _period(B["cost"], p0, p1).sum() / yrs,
                         "long %/yr": 100 * _period(B["long"], p0, p1).sum() / yrs,
                         "short %/yr": 100 * _period(B["short"], p0, p1).sum() / yrs})
    print(pd.DataFrame(rows).to_string(index=False))
    g = np.abs(bh["expo"][start:]).sum(axis=1)
    print(f"   drifting book's gross: average {g.mean():.2f}x, 99th percentile {np.percentile(g, 99):.2f}x, "
          f"largest {g.max():.2f}x; daily correlation with the fixed-weight book "
          f"{pd.concat([base['net'], bh['net']], axis=1).corr().iloc[0, 1]:.3f}")
    print("   worst squeezes with drifting positions (one short coin, 7 days, % of capital):")
    print(worst_coin_weeks(bh["pc"] + bh["fc"], bh["expo"] < 0, P, start).to_string(index=False))

    # 10. where the money comes from, on both periods
    lst = listing_dates(root, P.syms)
    lr = np.log(P.close / np.vstack([np.full((1, P.close.shape[1]), np.nan), P.close[:-1]]))
    sig = pd.DataFrame(lr).rolling(30, min_periods=20).std().to_numpy()
    vol = trailing_mean(P.qvol, 30)
    sig_p = np.vstack([np.full((1, sig.shape[1]), np.nan), sig[:-1]])
    vol_p = np.vstack([np.full((1, vol.shape[1]), np.nan), vol[:-1]])
    imp = impact_matrix(base["held"], sig_p, vol_p, 10e6, 0.5)      # the fixed-weight book's trades, $10M, Y 0.5
    print("\n10. where the money comes from (drifting book): by coin, by the coin's age on the day (days since its "
          "first daily bar as a USD-M perpetual), and by how extreme that day's funding was. impact %/yr = what market "
          "impact at $10M (Y 0.5) costs that slice, on top of the 9 bp")
    per_all = []
    for pname, (p0, p1) in (("dev", (a.dev_from, a.dev_to)), ("held out", (a.hold_from, a.to))):
        i0, i1 = P.dates.index(p0), P.dates.index(p1) + 1
        yrs = (i1 - i0) / 365
        fc, pc, ex, im = bh["fc"][i0:i1], bh["pc"][i0:i1], bh["expo"][i0:i1], imp[i0:i1]
        per = pd.DataFrame({"coin": P.syms, "listed": [lst[s_] for s_ in P.syms],
                            "funding %/yr": 100 * fc.sum(axis=0) / yrs, "price %/yr": 100 * pc.sum(axis=0) / yrs,
                            "days held": (ex != 0).sum(axis=0),
                            "mostly": np.where(ex.sum(axis=0) > 0, "long", np.where(ex.sum(axis=0) < 0, "short", "")),
                            "mean |funding| bp/day when held": [1e4 * np.nanmean(np.abs(P.fund[i0:i1, j][ex[:, j] != 0]))
                                                               if (ex[:, j] != 0).any() else np.nan
                                                               for j in range(len(P.syms))]})
        per["total %/yr"] = per["funding %/yr"] + per["price %/yr"]
        per = per[per["days held"] > 0]
        tot = per["total %/yr"].sum()
        earned = per["funding %/yr"].clip(lower=0).sum()
        byf = per.sort_values("funding %/yr", ascending=False)
        byt = per.sort_values("total %/yr", ascending=False)
        print(f"\n   {pname} {p0} .. {p1}: price + funding {tot:.1f}%/yr (before costs) from {len(per)} coins. Funding "
              f"{per['funding %/yr'].sum():.1f}%/yr net, {earned:.1f} earned; the top 5 coins by funding brought "
              f"{100 * byf['funding %/yr'].head(5).sum() / earned:.0f}% of what was earned. The top coin by total "
              f"({byt['coin'].iloc[0]}) brought {byt['total %/yr'].iloc[0]:.1f}%/yr = "
              f"{100 * byt['total %/yr'].iloc[0] / tot:.0f}% of the total; the top 5 {100 * byt['total %/yr'].head(5).sum() / tot:.0f}%; "
              f"the worst 5 {byt['total %/yr'].tail(5).sum():.1f}%/yr")
        show = byt.head(10).copy()
        show["listed"] = [f"{t:%Y-%m-%d}" if pd.notna(t) else "?" for t in show["listed"]]
        print(show.to_string(index=False))
        days = pd.DatetimeIndex(P.dates[i0:i1])
        age = np.array([[(d - lst[s_]).days if pd.notna(lst[s_]) else 10_000 for s_ in P.syms] for d in days])
        fday = np.abs(P.fund[i0:i1])
        gx = np.abs(ex).sum()
        for title, groups in (("coins by age on the day", (("listed under 90 days", age < 90),
                                                           ("90 days to 1 year", (age >= 90) & (age < 365)),
                                                           ("over 1 year", age >= 365))),
                              ("coin-days by |funding|", (("under 5 bp a day", fday < 5e-4),
                                                          ("5-25 bp a day", (fday >= 5e-4) & (fday < 25e-4)),
                                                          ("over 25 bp a day", fday >= 25e-4)))):
            rows = []
            for lab, msk in groups:
                rows.append({title: lab, "share of gross exposure %": 100 * np.abs(ex[msk]).sum() / gx,
                             "funding %/yr": 100 * fc[msk].sum() / yrs, "price %/yr": 100 * pc[msk].sum() / yrs,
                             "total %/yr": 100 * (fc[msk].sum() + pc[msk].sum()) / yrs,
                             "impact %/yr at $10M": -100 * np.nansum(im[msk]) / yrs})
            print(pd.DataFrame(rows).to_string(index=False))
        per.insert(0, "period", pname)
        per_all.append(per)
    pd.concat(per_all).to_csv(out / "crowd_money_by_coin.csv", index=False)

    # 11. risk limits
    print("\n11. risk limits on the drifting book, the picks untouched: trim a position back to N x its size at the "
          "trade, or close it for the week once it has lost X% of capital. For reading: a limit is chosen on the dev "
          "years or on what we can stand to lose, not on the held-out column.")
    lrows = []
    for lab, kw in (("none", {}), ("trim at 3x", {"cap": 3.0}), ("trim at 2x", {"cap": 2.0}), ("trim at 1.5x", {"cap": 1.5}),
                    ("stop at 2% of capital", {"stop": 0.02}), ("stop at 1%", {"stop": 0.01}),
                    ("stop at 0.5%", {"stop": 0.005}), ("trim 2x + stop 1%", {"cap": 2.0, "stop": 0.01})):
        R = bh if not kw else book_bh(P, x0, start, inu, cost_bp=a.cost_bp, **kw)
        sd, sh, sa = (stats(_period(R["net"], p0_, p1_)) for p0_, p1_ in periods.values())
        w = worst_coin_weeks(R["pc"] + R["fc"], R["expo"] < 0, P, start, k=1)
        lrows.append({"limit": lab, "sharpe dev": sd.get("sharpe"), "sharpe held out": sh.get("sharpe"),
                      "%/yr all": sa.get("%/yr"), "maxDD% all": sa.get("maxDD%"),
                      "worst coin-week %": w["% of capital"].iloc[0] if len(w) else np.nan,
                      "costs %/yr": -100 * R["cost"].mean() * 365, "times it fired": R["trims"] + R["stops"]})
    print(pd.DataFrame(lrows).to_string(index=False))

    # the drifting book next to ours
    tr, cr = our_books(a)
    print("\n   the drifting book next to our books:")
    next_to_books(bh["net"], tr, cr, a, out, "crowd_drift")
    bh["net"].to_csv(out / "crowd_drift_net.csv", header=["net"])
    return 0


# ── report ─────────────────────────────────────────────────────────────────────────────────────────────────────
def _period(s: pd.Series, a, b) -> pd.Series:
    return s[(s.index >= pd.Timestamp(a)) & (s.index <= pd.Timestamp(b))]


def cmd_report(a) -> int:
    _fmt()
    cs = load_strategy(a.strategy)
    root = Path(a.data).expanduser()
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    print(f"loading {root} from {a.dev_from} to {a.to} (cached in {out}) ...", flush=True)
    P = load_panel(cs, root, a.dev_from, a.to, a.hours, out, a.refresh)
    start = P.dates.index(a.dev_from)
    x0 = -P.metrics["count_long_short_ratio"]
    base = run_book(P, x0, start, cost_bp=a.cost_bp)
    net = base["net"]
    inu = base["inu"]
    periods = {"dev": (a.dev_from, a.dev_to), "held out": (a.hold_from, a.to), "all": (a.dev_from, a.to)}
    print(f"CROWDLAB  {len(P.syms)} symbols in the folder, {P.dates[start]} .. {P.dates[-1]}; the rule as "
          f"crowd_strategy: top 50 by 30-day quote volume, all-accounts ratio at the day's last reading, 20% a side, "
          f"7 tranches, traded {a.hours} h after the close, {a.cost_bp:g} bp a round trip, funding as settled.")

    # 0. the same book as crowd_strategy?
    if a.check_days > 0:
        c_from = P.dates[max(start, len(P.dates) - a.check_days)]
        try:
            d2, n2, _, _ = cs.backtest(root, c_from, a.to, a.hours)   # its tranches start at c_from: so do ours
            Pc = load_panel(cs, root, c_from, a.to, a.hours)
            mine = run_book(Pc, -Pc.metrics["count_long_short_ratio"], Pc.dates.index(c_from), cost_bp=a.cost_bp)["net"]
            diff = float(np.max(np.abs(mine.to_numpy() - np.asarray(n2)))) if len(mine) == len(n2) else np.inf
            print(f"\n0. against crowd_strategy.backtest from {c_from}: {'the same' if diff < 1e-12 else 'NOT THE SAME'} "
                  f"({len(n2)} days, largest difference {diff:.1e})")
        except Exception as e:  # noqa: BLE001 -- the check is a courtesy; say why it did not run
            print(f"\n0. against crowd_strategy.backtest: not run ({type(e).__name__}: {e})")

    # 1. by period
    rows = []
    for name, (p0, p1) in periods.items():
        st = stats(_period(net, p0, p1))
        yrs = max(len(_period(net, p0, p1)) / 365, 1e-9)
        rows.append({"period": f"{name} {p0}..{p1}", **st,
                     "price %/yr": 100 * _period(base["price"], p0, p1).sum() / yrs,
                     "funding %/yr": 100 * _period(base["funding"], p0, p1).sum() / yrs,
                     "costs %/yr": -100 * _period(base["cost"], p0, p1).sum() / yrs})
    held = base["held"]
    nl = (held > 0).sum(axis=1)[start:]
    ns = (held < 0).sum(axis=1)[start:]
    print("\n1. the book (returns on capital; %/yr compounded, %/yr arith = crowd_strategy's mean x 365; sharpe "
          "from days, sharpe months = crowd_strategy's)")
    print(pd.DataFrame(rows).set_index("period").to_string())
    print(f"   coins held on average: {nl[nl > 0].mean():.1f} long, {ns[ns > 0].mean():.1f} short; gross "
          f"{np.abs(held[start:]).sum(axis=1).mean():.2f}x")

    # 2. legs and betas
    ok_r = np.isfinite(P.pr)
    pr0 = np.where(ok_r, P.pr, np.nan)
    inu_prev = np.vstack([np.zeros((1, inu.shape[1]), dtype=bool), inu[:-1]])
    with warnings.catch_warnings():                       # the first day has no universe yet
        warnings.simplefilter("ignore", RuntimeWarning)
        ew = pd.Series(np.nanmean(np.where(inu_prev, pr0, np.nan), axis=1)[start:], index=net.index)
    jb = P.syms.index("BTCUSDT") if "BTCUSDT" in P.syms else None
    btc = pd.Series(pr0[start:, jb], index=net.index) if jb is not None else ew * np.nan
    print("\n2. the two legs: each leg's return, and against half the capital in the universe's equal-weight average "
          "(the market it is set against); betas from daily OLS with Newey-West t-stats")
    lrows = []
    for name, (p0, p1) in periods.items():
        L, S, M = _period(base["long"], p0, p1), _period(base["short"], p0, p1), _period(ew, p0, p1)
        yrs = max(len(L) / 365, 1e-9)
        lrows.append({"period": name, "long leg %/yr": 100 * L.sum() / yrs, "short leg %/yr": 100 * S.sum() / yrs,
                      "market (EW) %/yr": 100 * M.sum() / yrs,
                      "long - market/2": 100 * (L - M / 2).sum() / yrs, "short + market/2": 100 * (S + M / 2).sum() / yrs})
    print(pd.DataFrame(lrows).set_index("period").to_string())
    brows = []
    for nm, y in (("book", net), ("long leg", base["long"]), ("short leg", base["short"])):
        for xn, xv in (("BTC", btc), ("EW market", ew)):
            J = pd.concat([y, xv], axis=1).dropna()
            if len(J) > 60:
                b, t = ols_nw(J.iloc[:, 0].to_numpy(), np.column_stack([np.ones(len(J)), J.iloc[:, 1].to_numpy()]))
                brows.append({"series": nm, "against": xn, "beta": b[1], "t": t[1], "corr": J.corr().iloc[0, 1]})
    print(pd.DataFrame(brows).to_string(index=False))

    # 3. momentum and funding carry
    mom = {L: past_return(P.close, L) for L in (1, 7, 30)}
    f7 = trailing_sum(P.funding, 7)
    print("\n3. is it momentum or carry in disguise? Each day's rank correlation across the universe between the "
          "signal (-ratio: higher = held long) and the coin's past return or funding (mean over days, t from days / 7)")
    crow = []
    for nm, z in (("return 1 d", mom[1]), ("return 7 d", mom[7]), ("return 30 d", mom[30]), ("-funding 7 d", -f7)):
        rc = xs_rank_corr(x0, z, inu)[start:]
        rc = rc[np.isfinite(rc)]
        crow.append({"against": nm, "mean rank corr": rc.mean(), "t": rc.mean() / (rc.std(ddof=1) / np.sqrt(len(rc) / 7)),
                     "days > 0 %": 100 * (rc > 0).mean()})
    print(pd.DataFrame(crow).to_string(index=False))
    fbooks = {"momentum 7 d": mom[7], "momentum 30 d": mom[30], "reversal 1 d": -mom[1], "carry (-funding 7 d)": -f7}
    fr = {k: run_book(P, v, start, cost_bp=a.cost_bp, inu=inu)["net"] for k, v in fbooks.items()}
    frow = []
    for k, s in fr.items():
        sd, sh = stats(_period(s, a.dev_from, a.dev_to)), stats(_period(s, a.hold_from, a.to))
        frow.append({"book, same rule": k, "sharpe dev": sd.get("sharpe"), "sharpe held out": sh.get("sharpe"),
                     "%/yr all": stats(s).get("%/yr"), "corr with crowd": pd.concat([net, s], axis=1).corr().iloc[0, 1]})
    print(pd.DataFrame(frow).to_string(index=False))
    names = list(fr) + ["EW market"]
    X = np.column_stack([np.ones(len(net))] + [fr[k].to_numpy() for k in fbooks] + [ew.to_numpy()])
    rrows = []
    for name, (p0, p1) in periods.items():
        sel = ((net.index >= pd.Timestamp(p0)) & (net.index <= pd.Timestamp(p1)))
        b, t = ols_nw(net.to_numpy()[sel], X[sel])
        rrows.append({"period": name, "alpha %/yr": 100 * b[0] * 365, "alpha t": t[0],
                      **{f"{k} beta": b[i + 1] for i, k in enumerate(names)},
                      **{f"{k} t": t[i + 1] for i, k in enumerate(names)}})
    print("   regression of the crowd book on those books and the market (Newey-West, 7 lags):")
    print(pd.DataFrame(rrows).set_index("period").T.to_string())
    xr = residual_signal(x0, [mom[7], mom[30], -f7], inu)
    rb = run_book(P, xr, start, cost_bp=a.cost_bp, inu=inu)["net"]
    rr_rows = []
    for name, (p0, p1) in periods.items():
        s0, s1 = stats(_period(net, p0, p1)), stats(_period(rb, p0, p1))
        rr_rows.append({"period": name, "crowd sharpe": s0.get("sharpe"), "crowd %/yr": s0.get("%/yr"),
                        "residual sharpe": s1.get("sharpe"), "residual %/yr": s1.get("%/yr")})
    print("   the book rebuilt on the part of the ratio that 7 d and 30 d returns and 7 d funding do not explain:")
    print(pd.DataFrame(rr_rows).set_index("period").to_string())

    # 4. months
    msum = net.groupby(net.index.to_period("M")).sum()
    top3 = msum.sort_values(ascending=False).head(3)
    ex = net[~net.index.to_period("M").isin(top3.index)]
    print(f"\n4. the months: total {100 * msum.sum():.1f}% (arith); best three {', '.join(f'{p} {100 * v:+.1f}%' for p, v in top3.items())} "
          f"= {100 * top3.sum() / msum.sum():.0f}% of it; worst three "
          f"{', '.join(f'{p} {100 * v:+.1f}%' for p, v in msum.sort_values().head(3).items())}")
    print(f"   without the best three months: Sharpe {stats(ex).get('sharpe', np.nan):.2f}, "
          f"{stats(ex).get('%/yr', np.nan):.1f}%/yr; months up {100 * (msum > 0).mean():.0f}%")
    yr = net.groupby(net.index.year).agg(lambda s: 100 * s.sum())
    print("   by year (arith %): " + ", ".join(f"{y} {v:+.1f}" for y, v in yr.items()))
    for name, (p0, p1) in periods.items():
        bs = block_bootstrap_sharpe(_period(net, p0, p1))
        print(f"   block bootstrap ({name}, 20-day blocks): Sharpe 5% {np.percentile(bs, 5):.2f}, median "
              f"{np.median(bs):.2f}, 95% {np.percentile(bs, 95):.2f}; share of resamples at or below 0: "
              f"{100 * (bs <= 0).mean():.1f}%")

    # 5. squeezes
    contrib = np.where(held < 0, held * base["rr"], 0.0)
    roll = pd.DataFrame(contrib).rolling(7, min_periods=1).sum().to_numpy()[start:]
    flat = [(roll[i, j], i, j) for i, j in zip(*np.unravel_index(np.argsort(roll, axis=None)[:200], roll.shape))]
    seen, worst = set(), []
    for v, i, j in flat:
        key = (j, i // 7)
        if key in seen:
            continue
        seen.add(key)
        move = P.close[start + i, j] / P.close[max(start + i - 7, 0), j] - 1
        worst.append({"7 days to": P.dates[start + i], "coin": P.syms[j], "% of capital": 100 * v,
                      "coin's move %": 100 * move})
        if len(worst) == 10:
            break
    print("\n5. the worst squeezes: one short coin's loss over 7 days, % of capital")
    print(pd.DataFrame(worst).to_string(index=False))

    # 6. neighbourhood
    if not a.no_grid:
        grid = [(q, h, tp, fld) for q in (0.1, 0.2, 0.3) for h in (3, 5, 7, 10, 14) for tp in (30, 50, 80)
                for fld in ("count_long_short_ratio", "count_toptrader_long_short_ratio", "sum_toptrader_long_short_ratio")]
        unis = {tp: universe(P.close, P.qvol, tp) for tp in (30, 50, 80)}
        g, rets = [], {}
        for k, (q, h, tp, fld) in enumerate(grid):
            s = run_book(P, -P.metrics[fld], start, tp, q, h, a.cost_bp, unis[tp])["net"]
            sd, sh = _period(s, a.dev_from, a.dev_to), _period(s, a.hold_from, a.to)
            g.append({"share": q, "hold d": h, "top": tp, "ratio": fld.replace("_long_short_ratio", ""),
                      "sharpe dev": stats(sd).get("sharpe", np.nan), "sharpe held out": stats(sh).get("sharpe", np.nan),
                      "_sr": sd.mean() / sd.std() if sd.std() > 0 else np.nan})
            rets[k] = sd
        G = pd.DataFrame(g)
        print(f"\n6. the neighbourhood: {len(G)} rules (share {{0.1, 0.2, 0.3}} x hold {{3, 5, 7, 10, 14}} d x top "
              "{30, 50, 80} x which ratio); average Sharpe at each level over all the others. The held-out column is "
              "for reading: nothing here is chosen on it.")
        for col in ("share", "hold d", "top", "ratio"):
            print(G.groupby(col)[["sharpe dev", "sharpe held out"]].mean().T.to_string())
        bi = int(G.index[(G.share == 0.2) & (G["hold d"] == 7) & (G.top == 50) & (G.ratio == "count")][0])
        var = float(G["_sr"].var())
        p, sr0 = deflated_sharpe(rets[bi], len(G), var)
        rank = int((G["sharpe dev"] > G.loc[bi, "sharpe dev"]).sum()) + 1
        print(f"   the rule ranks {rank} of {len(G)} on dev; {100 * (G['sharpe dev'] > 0).mean():.0f}% of the "
              f"neighbours are positive on dev, {100 * (G['sharpe held out'] > 0).mean():.0f}% held out. Counting "
              f"{len(G)} tries, a no-skill best would show Sharpe {sr0:.2f} on dev; the rule's deflated probability "
              f"{100 * p:.0f}% (the tries made before these are not counted).")
        G.drop(columns=["_sr"]).to_csv(out / "crowd_grid.csv", index=False)

    # 7. impact
    lr = np.log(P.close / np.vstack([np.full((1, P.close.shape[1]), np.nan), P.close[:-1]]))
    sig = pd.DataFrame(lr).rolling(30, min_periods=20).std().to_numpy()
    vol = trailing_mean(P.qvol, 30)
    sig_p = np.vstack([np.full((1, sig.shape[1]), np.nan), sig[:-1]])
    vol_p = np.vstack([np.full((1, vol.shape[1]), np.nan), vol[:-1]])
    hp = held > 0
    print(f"\n7. market impact by capital: each coin's net daily trade (tranches netted) pays Y x daily vol x "
          f"sqrt(trade / the coin's 30-day mean quote volume), on top of the {a.cost_bp:g} bp round trip. Y 0.5-0.7 "
          f"is the outright range measured on Hyperliquid flow; held coins' median daily volume "
          f"{np.nanmedian(np.where(held[start:] != 0, vol_p[start:], np.nan)) / 1e6:,.0f} $M, daily vol "
          f"{100 * np.nanmedian(np.where(held[start:] != 0, sig_p[start:], np.nan)):.1f}%.")
    irows = []
    for Y in (0.5, 0.7):
        for cap in (1, 5, 10, 25, 50, 100):
            ic = pd.Series(impact_cost(held, sig_p, vol_p, cap * 1e6, Y)[start:], index=net.index)
            s2 = net - ic
            sh = stats(_period(s2, a.hold_from, a.to))
            irows.append({"Y": Y, "capital $M": cap, "impact %/yr": 100 * ic.mean() * 365,
                          "%/yr all": stats(s2).get("%/yr"), "sharpe all": stats(s2).get("sharpe"),
                          "sharpe held out": sh.get("sharpe")})
    print(pd.DataFrame(irows).to_string(index=False))
    del hp

    # 8. next to carry and trend
    tr, cr = our_books(a)
    print("\n8. next to our books (daily returns; the crowd book's day runs from 01:00 UTC, the others' from 00:00)")
    next_to_books(net, tr, cr, a, out, "crowd")
    net.to_csv(out / "crowd_net.csv", header=["net"])
    return 0


# ── selftest ───────────────────────────────────────────────────────────────────────────────────────────────────
def _fake_folder(tmp: Path, days: int = 80, coins=("AAAUSDT", "BBBUSDT", "CCCUSDT", "DDDUSDT", "EEEUSDT", "FFFUSDT"),
                 seed: int = 1) -> list[str]:
    rng = np.random.default_rng(seed)
    um = tmp / "um"
    d0 = dt.date(2024, 1, 1)
    for k, s in enumerate(coins):
        hrs = days * 24 + 48
        px = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, hrs)))
        t0 = (d0 - dt.date(1970, 1, 1)).days * DAY
        (um / "klines1d").mkdir(parents=True, exist_ok=True)
        with (um / "klines1d" / f"{s}.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["open_time", "close", "quote_volume"])
            for i in range(days):
                w.writerow([t0 + i * DAY, px[i * 24 + 23], 1e6 * (k + 1) * (1 + 0.1 * rng.random())])
        kd = um / "klines" / s / "1h"
        kd.mkdir(parents=True, exist_ok=True)
        buf = io.StringIO()
        for h in range(hrs):
            buf.write(f"{t0 + h * HOUR},{px[h]},{px[h]},{px[h]},{px[h]},1\n")
        with zipfile.ZipFile(kd / f"{s}-1h-2024-01.zip", "w") as z:
            z.writestr(f"{s}-1h-2024-01.csv", buf.getvalue())
        fd = um / "fundingRate" / s
        fd.mkdir(parents=True, exist_ok=True)
        with (fd / f"{s}-fundingRate.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["funding_time", "funding_rate"])
            for h in range(0, hrs, 8):
                w.writerow([t0 + h * HOUR, 0.0001 * (k - 2)])
        md = um / "metrics" / s
        md.mkdir(parents=True, exist_ok=True)
        for i in range(days):
            day = (d0 + dt.timedelta(days=i)).isoformat()
            rows = ["create_time,symbol," + ",".join(FIELDS)]
            for mm in (0, 23 * 60 + 55, 12 * 60):         # out of order on purpose: the last by time is taken
                ts = f"{day} {mm // 60:02d}:{mm % 60:02d}:00"
                v = 1 + 0.5 * rng.random() + 0.1 * k
                rows.append(f"{ts},{s}," + ",".join(f"{v * (1 + 0.1 * q):.5f}" for q in range(len(FIELDS))))
            with zipfile.ZipFile(md / f"{s}-metrics-{day}.zip", "w") as z:
                z.writestr(f"{s}-metrics-{day}.csv", "\n".join(rows) + "\n")
    return list(coins)


def cmd_selftest(a) -> int:
    import tempfile
    oks = []
    rng = np.random.default_rng(5)

    # 1) the rule with its default numbers is crowd_strategy's rule, and the loader reads the folder as it does
    try:
        cs = load_strategy(a.strategy)
    except SystemExit as e:
        cs = None
        oks.append((f"crowd_strategy not loaded ({e}): pass --strategy", False))
    if cs is not None:
        tmp = Path(tempfile.mkdtemp(prefix="crowdlab_"))
        _fake_folder(tmp)
        cs.TOP = 4                                       # 6 fake coins: a universe of 4, as 50 of many
        first, last = "2024-02-15", "2024-03-15"
        d_cs, n_cs, held_cs, _ = cs.backtest(tmp, first, last, 1)
        P = load_panel(cs, tmp, first, last, 1)
        st = P.dates.index(first)
        mine = run_book(P, -P.metrics["count_long_short_ratio"], st, top=4)
        dmax = float(np.max(np.abs(mine["net"].to_numpy() - n_cs)))
        dheld = float(np.max(np.abs(mine["held"] - held_cs)))
        dsum = float((mine["price"] + mine["funding"] - mine["cost"] - mine["net"]).abs().max())
        oks.append((f"same book as crowd_strategy.backtest on a fake folder: largest difference in net {dmax:.0e}, in "
                    f"weights {dheld:.0e}; price + funding - costs = net to {dsum:.0e} (expect 0, 0, 0)",
                    dmax < 1e-12 and dheld < 1e-12 and dsum < 1e-12 and len(d_cs) == len(mine["net"])))
        r_cs = cs.hour_returns(tmp, P.dates, P.syms, 1)
        dr = float(np.nanmax(np.abs((P.pr - P.fund) - r_cs)))
        oks.append((f"hour returns split into price and funding add back to crowd_strategy's: {dr:.0e} (expect 0)",
                    dr < 1e-12))
        lr = cs.last_reading(next((tmp / "um" / "metrics" / "AAAUSDT").glob("*.zip")))
        lr2 = last_readings(next((tmp / "um" / "metrics" / "AAAUSDT").glob("*.zip")))["count_long_short_ratio"]
        oks.append((f"last reading of the day (rows out of order in the file): {lr:.5f} both ways", lr == lr2))
        cs.TOP = 50

    # 2) rank correlation: a signal that is the past 7-day return correlates 1 with it, its negative -1
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.03, (200, 30)), axis=0))
    m7 = past_return(close, 7)
    mask = np.ones(close.shape, dtype=bool)
    c1 = np.nanmean(xs_rank_corr(m7, m7, mask))
    c2 = np.nanmean(xs_rank_corr(-m7, m7, mask))
    oks.append((f"rank correlation: with itself {c1:.2f}, with its negative {c2:.2f} (expect 1, -1)",
                abs(c1 - 1) < 1e-9 and abs(c2 + 1) < 1e-9))

    # 3) residual signal: x = 2 x momentum + noise; the residual no longer ranks with momentum
    x = 2 * m7 + rng.normal(0, 0.01, m7.shape)
    xr = residual_signal(x, [m7], mask)
    before, after = np.nanmean(xs_rank_corr(x, m7, mask)), np.nanmean(xs_rank_corr(xr, m7, mask))
    oks.append((f"residual signal: rank corr with momentum {before:.2f} before, {after:.2f} after (expect high, ~0)",
                before > 0.8 and abs(after) < 0.1))

    # 4) Newey-West: on independent noise the t-stat of a known beta is close to OLS's; the beta is recovered
    xx = rng.normal(0, 1, 3000)
    yy = 0.7 * xx + rng.normal(0, 1, 3000)
    b, t = ols_nw(yy, np.column_stack([np.ones(3000), xx]))
    t_ols = b[1] / (np.std(yy - b[0] - b[1] * xx) / np.sqrt(np.sum((xx - xx.mean()) ** 2)))
    oks.append((f"OLS with Newey-West: beta {b[1]:.2f} (expect 0.70), t {t[1]:.1f} vs plain {t_ols:.1f} (close)",
                abs(b[1] - 0.7) < 0.05 and abs(t[1] / t_ols - 1) < 0.15))

    # 5) impact: one trade of 10% of capital into a coin trading 100x that, 4% daily vol, Y 0.5
    held = np.zeros((3, 1))
    held[1:, 0] = 0.1
    c = impact_cost(held, np.full((3, 1), 0.04), np.full((3, 1), 1e8), 1e7, 0.5)
    expect = 0.5 * 0.04 * np.sqrt(1e6 / 1e8) * 0.1
    oks.append((f"impact: {1e4 * c.sum():.2f} bp of capital for the trade (expect {1e4 * expect:.2f})",
                abs(c.sum() - expect) < 1e-15 and c[0] == 0 and c[2] == 0))

    # 6) block bootstrap: an edge of Sharpe ~2 sits inside the 5-95% band; noise straddles 0
    good = pd.Series(rng.normal(0.002, 0.02, 1500))
    bs = block_bootstrap_sharpe(good, reps=500)
    noise = block_bootstrap_sharpe(pd.Series(rng.normal(0, 0.02, 1500)), reps=500)
    sr = good.mean() / good.std() * np.sqrt(365)
    oks.append((f"block bootstrap: Sharpe {sr:.2f} inside [{np.percentile(bs, 5):.2f}, {np.percentile(bs, 95):.2f}]; "
                f"noise [{np.percentile(noise, 5):.2f}, {np.percentile(noise, 95):.2f}] straddles 0",
                np.percentile(bs, 5) < sr < np.percentile(bs, 95) and np.percentile(noise, 5) < 0 < np.percentile(noise, 95)))

    # 7) the parametrised rule: on a signal that does not move, the 7 tranches agree and the book is 1x gross; a
    #    wider share holds more coins
    x7 = np.tile(rng.normal(0, 1, 50), (60, 1))
    inu = np.ones((60, 50), dtype=bool)
    h1, tr1 = holdings(x7, inu, 0, 7, 0.2)
    h2, _ = holdings(x7, inu, 0, 7, 0.3)
    oks.append((f"rule: gross after the ramp {np.abs(h1[10]).sum():.2f} (expect 1.00), coins held at share 0.2 / 0.3: "
                f"{int((h1[30] != 0).sum())} / {int((h2[30] != 0).sum())} (more at 0.3)",
                abs(np.abs(h1[10]).sum() - 1) < 1e-12 and (h2[30] != 0).sum() > (h1[30] != 0).sum()))

    # 8) drifting positions: with no price moves they are the fixed-weight book, to the last bp of cost
    n8, m8 = 80, 20
    x8 = rng.normal(0, 1, (n8, m8))
    inu8 = np.ones((n8, m8), dtype=bool)
    fu8 = rng.normal(0, 1e-4, (n8, m8))
    held8, traded8 = holdings(x8, inu8, 0, 7, 0.2)
    fixed = -(held8 * fu8).sum(axis=1) - traded8 * 9 / 2 / 1e4
    R8 = bh_core(x8, inu8, np.zeros((n8, m8)), fu8, 0)
    d8 = float(np.max(np.abs(R8["net"] - fixed)))
    oks.append((f"drifting positions with no price moves = the fixed-weight book: largest difference {d8:.0e} (expect 0)",
                d8 < 1e-15))

    # 9) a long that rises 10% on days 1-3, held by the tranches that entered on days 0, 1 and 2: positions earn
    #    w x (0.331 + 0.21 + 0.1) = 0.641 w, fixed weights w x (0.3 + 0.2 + 0.1) = 0.6 w
    x9 = np.tile(np.arange(10, dtype=float), (12, 1))          # coins 8, 9 always long; 0, 1 always short
    inu9 = np.ones((12, 10), dtype=bool)
    pr9 = np.zeros((12, 10))
    pr9[1:4, 9] = 0.10
    R9 = bh_core(x9, inu9, pr9, np.zeros((12, 10)), 0, hold=7, q=0.2, cost_bp=0.0)
    w = 0.5 / 2 / 7                                              # a tranche's seventh of half the capital, 2 coins a side
    got = R9["pc"][1:4, 9].sum()
    oks.append((f"held long through +10% x 3: {got / w:.3f} x one tranche's size (expect 0.641; fixed weights 0.600)",
                abs(got / w - 0.641) < 1e-12))

    # 10) trim at 2x: a short whose coin doubles in a day is cut back to twice its first size, and pays for the cut
    pr10 = np.zeros((12, 10))
    pr10[1, 0] = 1.5                                             # coin 0 (short) +150%: 2.5x its first size
    R10 = bh_core(x9, inu9, pr10, np.zeros((12, 10)), 0, hold=7, q=0.2, cost_bp=10.0, cap=2.0)
    e = R10["expo"][2, 0]                                        # tranche 0 trimmed to 2w, plus tranche 1's fresh w
    want = (4 * w + 0.5 * w) * 10 / 2 / 1e4                      # tranche 1 opens 4 coins at w, tranche 0 cuts 0.5 w
    oks.append((f"trim at 2x: the short the day after +150% is {e / -w:.2f} w (expect 3.00 = 2 trimmed + 1 new), "
                f"{R10['trims']} trim(s), that day's cost {1e4 * R10['cost'][1]:.4f} bp (expect {1e4 * want:.4f})",
                abs(e / -w - 3.0) < 1e-12 and R10["trims"] == 1 and abs(R10["cost"][1] - want) < 1e-15))

    # 11) stop at 1%: the same short is closed after its loss passes 1% of capital, and earns nothing after
    pr11 = np.zeros((12, 10))
    pr11[1, 0], pr11[2, 0] = 1.0, 0.5
    R11 = bh_core(x9, inu9, pr11, np.zeros((12, 10)), 0, hold=7, q=0.2, cost_bp=0.0, stop=0.01)
    after = R11["pc"][2, 0]
    oks.append((f"stop at 1%: loss on the day {100 * R11['pc'][1, 0]:.2f}% of capital (expect {-100 * w:.2f}), then "
                f"{R11['expo'][2, 0] / -w:.2f} w short the next day (expect 1.00: only the tranche that opened since)",
                abs(R11["pc"][1, 0] + w) < 1e-12 and R11["stops"] >= 1 and abs(R11["expo"][2, 0] / -w - 1) < 1e-12
                and abs(after - R11["expo"][2, 0] * 0.5) < 1e-12))

    for s, ok in oks:
        print(f"  {'PASS' if ok else 'FAIL'}  {s}")
    print("ALL PASS" if all(ok for _, ok in oks) else "SOME FAILED")
    return 0 if all(ok for _, ok in oks) else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("report", "checks", "selftest"):
        p = sub.add_parser(name)
        p.add_argument("--strategy", default="research/crowd_strategy.py", help="path to crowd_strategy.py")
        p.add_argument("--data", default="~/binance-data", help="the binance-data folder crowd_strategy reads")
        p.add_argument("--dev-from", default="2022-01-01")
        p.add_argument("--dev-to", default="2023-12-31")
        p.add_argument("--hold-from", default="2024-01-01")
        p.add_argument("--to", default="2026-10-31", help="last day used")
        p.add_argument("--hours", type=int, default=1, help="hours after the close the book trades (1 as the rule)")
        p.add_argument("--cost-bp", type=float, default=9.0, help="round trip, as the rule")
        p.add_argument("--check-days", type=int, default=120, help="compare with crowd_strategy.backtest over the "
                                                                    "last N days (0 = skip)")
        p.add_argument("--no-grid", action="store_true", help="skip the neighbourhood of 135 rules")
        p.add_argument("--refresh", action="store_true", help="re-read the folder instead of the cached panel")
        p.add_argument("--trend-file", default="~/hma_data/report/t2_trend_majors/trend_returns_majors.csv")
        p.add_argument("--trend-vol", type=float, default=40.0, help="which trend column: its volatility target")
        p.add_argument("--carry-file", default="~/hma_data/report/carry_hl_small/margin_curve_equity.csv")
        p.add_argument("--carry-col", default="lev5_Y0.03_cap5")
        p.add_argument("--carry-const", type=float, default=12.0, help="%%/yr for the constant-carry blends")
        p.add_argument("--out", default="~/hma_data/crowd")
    a = ap.parse_args()
    return {"report": cmd_report, "checks": cmd_checks, "selftest": cmd_selftest}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
