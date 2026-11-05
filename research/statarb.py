#!/usr/bin/env python3
"""
statarb.py -- market-neutral statistical arbitrage across the largest USDT perps on Binance, hourly, on the data
fundspread.py already downloaded (perp 1h closes, volumes and funding since 2023).

  backtest  cross-sectional residual reversal (or momentum). Each hour: the market = equal-weighted return of the
            universe (the top N coins by 30-day traded value, re-ranked every rebalance); each coin's residual =
            its return minus beta x market (beta: trailing 30 days, known in advance). Signal = residual summed over
            the last K hours. Long the coins that fell behind and short the ones that ran ahead (reversal), or the
            opposite (momentum); weights dollar- and beta-neutral, gross exposure 1; rebalanced every H hours.
            P&L per hour: weights x returns, minus funding on each leg, minus fees on what was traded.
            The grid (K, H, sign) is chosen on the first half and judged on the second; fills one hour after the
            signal by default; stresses: two hours late, fees x2, top 10 only.
  selftest  synthetic markets with known answers (a planted one-hour reversal, a look-ahead check, funding signs)

  python research/statarb.py backtest
  python research/statarb.py backtest --top 25 --fee-bp 5 --lag 1

Survivorship: the coin list is today's (fundspread SYMBOLS); coins that collapsed or were delisted since 2023 are
not in it, which flatters a long-the-losers rule. Nothing here sends orders.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

SYMBOLS = ("BTC,ETH,SOL,XRP,DOGE,ADA,BNB,LINK,AVAX,LTC,DOT,TRX,SUI,TON,NEAR,APT,ARB,OP,INJ,TIA,SEI,ENA,ONDO,WLD,AAVE,"
           "UNI,FIL,ATOM,ETC,BCH,HBAR")


# ── data ───────────────────────────────────────────────────────────────────────
def _read(path: Path, col: str) -> pd.Series:
    if not path.exists():
        return pd.Series(dtype=float)
    df = pd.read_csv(path)
    if not len(df):
        return pd.Series(dtype=float)
    s = pd.Series(df[col].astype(float).to_numpy(), index=pd.to_datetime(df.ts.astype("int64"), unit="ms"))
    s = s[~s.index.duplicated(keep="last")].sort_index()
    return s.groupby(s.index.floor("h")).last() if col != "rate" else s


def load(root: Path, venue: str, symbols: list[str]):
    """Hourly log returns, traded value and funding paid (bp of notional, to a long) per symbol."""
    px, dv, fu = {}, {}, {}
    for b in symbols:
        c = _read(root / venue / f"{b}_perp1h.csv.gz", "close")
        v = _read(root / venue / f"{b}_perp1h.csv.gz", "vol")
        if len(c) < 24 * 60:
            continue
        px[b], dv[b] = c, c * v
        f = _read(root / venue / f"{b}_funding.csv.gz", "rate")
        fu[b] = f
    if not px:
        return None
    P = pd.DataFrame(px).sort_index()
    grid = pd.date_range(P.index.min(), P.index.max(), freq="h")
    P = P.reindex(grid)
    R = np.log(P).diff()
    R = R.where(P.notna() & P.shift(1).notna())                       # no return across a gap
    DV = pd.DataFrame(dv).reindex(grid).fillna(0.0)
    F = pd.DataFrame(0.0, index=grid, columns=P.columns)
    for b, f in fu.items():
        if len(f):
            h = (1e4 * f).groupby(f.index.floor("h")).sum()
            F[b] = h.reindex(grid).fillna(0.0)
    return R, DV, F


# ── signal and weights ─────────────────────────────────────────────────────────
def universe(R: pd.DataFrame, DV: pd.DataFrame, top: int, every: int) -> pd.DataFrame:
    """Top N by trailing 30-day traded value, re-ranked every `every` hours (known at the close of that hour)."""
    tv = DV.rolling(720, min_periods=24 * 30).sum()
    hist = R.notna().astype(float).rolling(720, min_periods=1).sum() >= 24 * 30
    tv = tv.where(hist)
    rb = np.arange(len(R)) % every == 0
    ranks = tv[rb].rank(axis=1, ascending=False)
    u = np.full(R.shape, np.nan)
    u[rb] = (ranks <= top).to_numpy().astype(float)
    u = pd.DataFrame(u, index=R.index, columns=R.columns).ffill().fillna(0.0).to_numpy() > 0.5
    return pd.DataFrame(u, index=R.index, columns=R.columns)


def residuals(R: pd.DataFrame, U: pd.DataFrame):
    m = R.where(U).mean(axis=1)                                         # equal-weighted universe return
    Rm = R.sub(0, axis=0)
    cov = (Rm.mul(m, axis=0)).rolling(720, min_periods=240).mean() - Rm.rolling(720, min_periods=240).mean().mul(
        m.rolling(720, min_periods=240).mean(), axis=0)
    var = m.rolling(720, min_periods=240).var(ddof=0)
    beta = cov.div(var, axis=0).shift(1)                               # known before the hour
    E = R - beta.mul(m, axis=0)
    return E, beta, m


def target_weights(S: pd.DataFrame, beta: pd.DataFrame, U: pd.DataFrame, sign: int, every: int) -> pd.DataFrame:
    """At every rebalance: w = -sign x (S - mean S), made beta-neutral, gross 1. Constant between rebalances."""
    W = np.full(S.shape, np.nan)
    Sv, Bv, Uv = S.to_numpy(), beta.to_numpy(), U.to_numpy()
    for t in range(0, len(S), every):
        ok = Uv[t] & np.isfinite(Sv[t]) & np.isfinite(Bv[t])
        if ok.sum() < 6:
            W[t] = 0.0
            continue
        w = np.zeros(S.shape[1])
        z = -sign * (Sv[t, ok] - Sv[t, ok].mean())
        X = np.c_[np.ones(ok.sum()), Bv[t, ok]]
        z = z - X @ np.linalg.lstsq(X, z, rcond=None)[0]               # dollar- and beta-neutral
        g = np.abs(z).sum()
        if g > 0:
            w[ok] = z / g
        W[t] = w
    return pd.DataFrame(W, index=S.index, columns=S.columns).ffill().fillna(0.0)


def simulate(R, F, W, fee_bp: float, lag: int):
    """Weights decided at the close of t are traded at the close of t + lag and earn from t + lag + 1."""
    We = W.shift(1 + lag).fillna(0.0)
    r = R.fillna(0.0)
    gross = (We * r).sum(axis=1)
    fund = -(We * F).sum(axis=1) / 1e4
    turn = (We - We.shift(1).fillna(0.0)).abs().sum(axis=1)
    cost = turn * fee_bp / 1e4
    pnl = gross + fund - cost
    return pnl, gross, fund, cost, turn


def stats(pnl: pd.Series, turn: pd.Series | None = None) -> dict:
    if not len(pnl) or pnl.std() == 0:
        return {}
    yrs = len(pnl) / 8760
    eq = pnl.cumsum()
    d = pnl.groupby(pnl.index.floor("D")).sum()
    out = {"ret_%/yr": 100 * pnl.sum() / yrs, "vol_%/yr": 100 * pnl.std() * np.sqrt(8760),
           "sharpe": pnl.mean() / pnl.std() * np.sqrt(8760), "max_dd_%": 100 * float((eq - eq.cummax()).min()),
           "pos_days_%": 100 * float((d > 0).mean())}
    if turn is not None:
        out["turnover_x/day"] = float(turn.sum() / (len(turn) / 24))
    return out


# ── commands ───────────────────────────────────────────────────────────────────
def cmd_backtest(a) -> int:
    root = Path(a.data).expanduser()
    D = load(root, a.venue, [x.strip() for x in a.symbols.split(",") if x.strip()])
    if D is None:
        print(f"no data under {root}/{a.venue}: run fundspread.py download first")
        return 1
    R, DV, F = D
    split = pd.Timestamp(a.split) if a.split else R.index[0] + (R.index[-1] - R.index[0]) / 2
    Ks = [int(x) for x in a.lookbacks.split(",")]
    Hs = [int(x) for x in a.holds.split(",")]
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 400)
    pd.set_option("display.float_format", lambda v: f"{v:,.2f}")
    print(f"STAT ARB  {a.venue} perps, {R.shape[1]} coins, {R.index[0]:%Y-%m-%d} .. {R.index[-1]:%Y-%m-%d}; "
          f"universe top {a.top} by 30-day traded value; fee {a.fee_bp:g} bp per unit traded; fills {a.lag} h after "
          f"the signal; split {split:%Y-%m-%d}")
    cache, grid = {}, []
    for H in Hs:
        U = universe(R, DV, a.top, H)
        E, beta, m = residuals(R, U)
        for K in Ks:
            S = E.rolling(K, min_periods=K).sum()
            for sign in (1, -1):
                W = target_weights(S, beta, U, sign, H)
                pnl, gross, fund, cost, turn = simulate(R, F, W, a.fee_bp, a.lag)
                cache[(K, H, sign)] = (W, U, beta, m)
                first, second = pnl[pnl.index < split], pnl[pnl.index >= split]
                s1, s2 = stats(first, turn[turn.index < split]), stats(second, turn[turn.index >= split])
                grid.append({"K_h": K, "H_h": H, "rule": "reversal" if sign == 1 else "momentum",
                             "sharpe_1st": s1.get("sharpe", np.nan), "ret_1st": s1.get("ret_%/yr", np.nan),
                             "sharpe_2nd": s2.get("sharpe", np.nan), "ret_2nd": s2.get("ret_%/yr", np.nan),
                             "maxdd_2nd": s2.get("max_dd_%", np.nan), "turn/day": s2.get("turnover_x/day", np.nan),
                             "gross_2nd_%/yr": 100 * gross[gross.index >= split].sum() / (len(second) / 8760),
                             "fund_2nd_%/yr": 100 * fund[fund.index >= split].sum() / (len(second) / 8760),
                             "cost_2nd_%/yr": -100 * cost[cost.index >= split].sum() / (len(second) / 8760)})
    G = pd.DataFrame(grid)
    print("\n1. every cell: Sharpe and %/yr on gross exposure 1, first half (choice) and second half (test); "
          "gross/fund/cost = where the second-half P&L came from")
    print(G.sort_values("sharpe_1st", ascending=False).to_string(index=False))
    best = G.sort_values("sharpe_1st", ascending=False).iloc[0]
    K, H, sign = int(best.K_h), int(best.H_h), 1 if best.rule == "reversal" else -1
    print(f"\n   chosen on the first half: K = {K} h, H = {H} h, {best.rule}. Second-half cells with Sharpe > 0: "
          f"{int((G.sharpe_2nd > 0).sum())} of {len(G)}")
    W, U, beta, m = cache[(K, H, sign)]
    rows = []
    for name, fee, lag, Wx in (("as chosen", a.fee_bp, a.lag, W), ("fills 2 h late", a.fee_bp, a.lag + 1, W),
                               ("fees x2", 2 * a.fee_bp, a.lag, W), ("no fees (signal only)", 0.0, a.lag, W),
                               ("fills at the signal close (look-ahead-free but optimistic)", a.fee_bp, 0, W)):
        pnl, gross, fund, cost, turn = simulate(R, F, Wx, fee, lag)
        rows.append({"variant": name, **stats(pnl[pnl.index >= split], turn[turn.index >= split])})
    U10 = universe(R, DV, 10, H)
    E10, b10, _ = residuals(R, U10)
    W10 = target_weights(E10.rolling(K, min_periods=K).sum(), b10, U10, sign, H)
    pnl, gross, fund, cost, turn = simulate(R, F, W10, a.fee_bp, a.lag)
    rows.append({"variant": "top 10 only", **stats(pnl[pnl.index >= split], turn[turn.index >= split])})
    print("\n2. the chosen cell, second half, under stress")
    print(pd.DataFrame(rows).to_string(index=False))
    pnl, gross, fund, cost, turn = simulate(R, F, W, a.fee_bp, a.lag)
    yr = pd.DataFrame({"pnl": pnl, "gross": gross, "fund": fund, "cost": -cost})
    by = yr.groupby(yr.index.year).sum() * 100 / (yr.groupby(yr.index.year).size().to_numpy()[:, None] / 8760)
    by["sharpe"] = pnl.groupby(pnl.index.year).apply(lambda x: x.mean() / x.std() * np.sqrt(8760) if x.std() > 0 else np.nan)
    print("\n3. the chosen cell by year (%/yr on gross exposure 1; the first half was used to choose it)")
    print(by.to_string())
    btc = R["BTC"].fillna(0.0) if "BTC" in R else None
    if btc is not None:
        dd = pd.DataFrame({"s": pnl, "b": btc}).groupby(pnl.index.floor("D")).sum()
        print(f"\n4. daily correlation with BTC: {dd.s.corr(dd.b):+.2f}; mean |net beta| of the book: "
              f"{float((W * beta.fillna(0)).sum(axis=1).abs().mean()):.3f}; coins held at a time: "
              f"{float((W.abs() > 0).sum(axis=1).mean()):.1f}")
    out = root / "statarb_grid.csv"
    G.to_csv(out, index=False)
    print(f"\nsaved {out}")
    return 0


def cmd_selftest(a) -> int:
    ok_all = []
    rng = np.random.default_rng(3)
    T, N = 24 * 400, 20
    idx = pd.date_range("2024-01-01", periods=T, freq="h")
    cols = [f"C{i}" for i in range(N)]
    m = rng.normal(0, 0.004, T)
    beta = rng.uniform(0.7, 1.3, N)

    def market(phi):
        e = np.zeros((T, N))
        z = rng.normal(0, 0.004, (T, N))
        for t in range(1, T):
            e[t] = phi * e[t - 1] + z[t]
        r = m[:, None] * beta[None, :] + np.diff(np.vstack([np.zeros(N), e]), axis=0)
        return pd.DataFrame(r, index=idx, columns=cols)
    R = market(0.0)                                   # residual = e_t - e_{t-1}: a one-hour reversal
    DV = pd.DataFrame(1e6, index=idx, columns=cols)
    F = pd.DataFrame(0.0, index=idx, columns=cols)
    U = universe(R, DV, N, 1)
    E, b, mm = residuals(R, U)
    W = target_weights(E.rolling(1).sum(), b, U, 1, 1)
    p0, *_ = simulate(R, F, W, 0.0, 0)
    p1, *_ = simulate(R, F, W, 0.0, 1)
    s0, s1 = stats(p0[24 * 60:]), stats(p1[24 * 60:])
    ok_all.append((f"planted one-hour reversal: Sharpe {s0['sharpe']:.1f} filled at the signal close, "
                   f"{s1['sharpe']:.1f} one hour late (the edge lives one hour only)",
                   s0["sharpe"] > 5 and abs(s1["sharpe"]) < 2))
    Wm = target_weights(E.rolling(1).sum(), b, U, -1, 1)
    pm, *_ = simulate(R, F, Wm, 0.0, 0)
    ok_all.append(("momentum on the same market loses", stats(pm[24 * 60:])["sharpe"] < -5))
    Rn = pd.DataFrame(rng.normal(0, 0.004, (T, N)), index=idx, columns=cols)
    Un = universe(Rn, DV, N, 1)
    En, bn, _ = residuals(Rn, Un)
    Wn = target_weights(En.rolling(1).sum(), bn, Un, 1, 1)
    pn, *_ = simulate(Rn, F, Wn, 0.0, 0)
    ok_all.append((f"pure noise: no edge (Sharpe {stats(pn[24 * 60:])['sharpe']:.2f})",
                   abs(stats(pn[24 * 60:])["sharpe"]) < 1.5))
    nz = W.iloc[24 * 60:]
    ok_all.append(("weights dollar-neutral and gross 1",
                   float(nz.sum(axis=1).abs().max()) < 1e-9 and float((nz.abs().sum(axis=1) - 1).abs().max()) < 1e-9))
    nb = (nz * b.iloc[24 * 60:].fillna(0)).sum(axis=1).abs().max()
    ok_all.append((f"weights beta-neutral (max |w.beta| {nb:.1e})", nb < 1e-9))
    Wl = pd.DataFrame(0.0, index=idx, columns=cols)
    Wl["C0"] = 1.0
    Fp = F.copy()
    Fp.loc[idx[100], "C0"] = 10.0                     # 10 bp funding print: a long pays it
    _, _, fund, *_ = simulate(R, Fp, Wl, 0.0, 0)
    ok_all.append(("a long pays positive funding", abs(fund.sum() + 10.0 / 1e4) < 1e-12))
    print()
    for name, ok in ok_all:
        print(f"   {'PASS' if ok else 'FAIL'}  {name}")
    good = all(ok for _, ok in ok_all)
    print(f"   VERDICT: {'ALL PASS' if good else 'SOMETHING FAILED'}")
    return 0 if good else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("backtest", "selftest"):
        p = sub.add_parser(name)
        p.add_argument("--data", default="~/hma_data/fundspread")
        p.add_argument("--venue", default="binance")
        p.add_argument("--symbols", default=SYMBOLS)
        p.add_argument("--top", type=int, default=25)
        p.add_argument("--lookbacks", default="1,4,24,72,168", help="K: hours of residual return in the signal")
        p.add_argument("--holds", default="1,4,24", help="H: hours between rebalances")
        p.add_argument("--fee-bp", type=float, default=5.0, help="cost per unit of notional traded, bp")
        p.add_argument("--lag", type=int, default=1, help="hours between the signal close and the fill")
        p.add_argument("--split", default="")
    a = ap.parse_args()
    return {"backtest": cmd_backtest, "selftest": cmd_selftest}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
