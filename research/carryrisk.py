#!/usr/bin/env python3
"""
carryrisk.py -- risk lab for the static funding carry: short the lagger perp (HTX), long the leader perp (Binance),
hourly, on the files fundspread.py downloads (~/hma_data/fundspread/<venue>/<BASE>_perp1h.csv.gz, _funding.csv.gz).

  book      what the book earns and how it loses: funding vs price gap, by year, worst windows, pairs on bad days,
            and how hard one venue's side of the book moves (every short sits on the lagger, every long on the leader)
  margin    each venue is its own cross-margin account: replay the book hour by hour at leverage L per leg, with
            equity moved between venues every R hours (arriving D hours later) and an optional emergency top-up;
            liquidations, the thinnest margin each account reached, drawdown and return on capital
  stress    scenario table: venue default, withdrawal freeze, forced close of one leg in a cascade (ADL), legging,
            funding flip, price-gap blowout, stablecoin depeg, single-venue spike; loss in % of capital at each L
  exits     stop rules per pair against holding: hard stop, de-lever, time stop; return, drawdown, stops, regret
  size      leverage per symbol from adverse-move tails at the top-up horizon; Kelly on the book, shrunk
  selftest  synthetic data with known answers

  python research/carryrisk.py selftest
  python research/carryrisk.py book
  python research/carryrisk.py margin                       # --lev 2,3,5,8 --rebalance-h 8,24,168 --delay-h 2,12
  python research/carryrisk.py margin --wick-pct 3          # same, with a 3% adverse wick inside every hour
  python research/carryrisk.py margin --naked-h 0           # the unhedged leg closed at the same hourly close
  python research/carryrisk.py stress --lev 2,3,5
  python research/carryrisk.py exits --cost-bp 3
  python research/carryrisk.py size --horizons-h 8,24,72
  every command: --lagger htx --leader binance --symbols BTC,ETH,... --since 2024-01-01 --mmr-pct 1 --out ''

Units: P&L is in % of notional per leg unless a column says "cap" (% of capital). Capital at leverage L per leg is
2/L per unit of notional (both venues hold margin), so return on capital = return on notional x L/2.
Hourly closes only: a wick inside the hour is not seen, so liquidation counts are a floor (`--wick-pct` adds one).
Nothing here sends orders.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from numba import njit
except ImportError:                                            # pragma: no cover
    def njit(*a, **k):
        return (lambda f: f) if not (a and callable(a[0])) else a[0]

HOUR = 3_600_000
PD_OPTS = {"display.width": 250, "display.max_columns": 40, "display.max_rows": 400}


# ── loading (same files and conventions as fundspread.py) ─────────────────────────────────────────────────────────
def _read(path: Path, col: str) -> pd.Series:
    if not path.exists():
        return pd.Series(dtype=float)
    df = pd.read_csv(path)
    if not len(df) or col not in df:
        return pd.Series(dtype=float)
    s = pd.Series(df[col].astype(float).to_numpy(), index=pd.to_datetime(df.ts.astype("int64"), unit="ms"))
    return s[~s.index.duplicated()].sort_index()


def _paid(f: pd.Series, grid: pd.DatetimeIndex) -> np.ndarray:
    """Funding paid in each hourly bar, bp of notional (positive rate: longs pay shorts)."""
    out = np.zeros(len(grid))
    if not len(f):
        return out
    pos = grid.searchsorted(f.index.floor("h"), side="left")
    ok = (pos < len(grid)) & (f.index.floor("h") >= grid[0])
    np.add.at(out, pos[ok], 1e4 * f.to_numpy()[ok])
    return out


def _bases(root: Path, lagger: str, leader: str, symbols: str) -> list[str]:
    if symbols:
        return [x.strip() for x in symbols.split(",") if x.strip()]
    have = lambda v: {p.name.split("_perp1h")[0] for p in (root / v).glob("*_perp1h.csv.gz")}   # noqa: E731
    return sorted(have(lagger) & have(leader))


def load_book(a) -> dict:
    """Arrays [hours, pairs]: closes on both venues (gaps up to 2 h filled), funding paid per bar (bp), and whether both
    legs have a real print in the bar."""
    root = Path(a.data).expanduser()
    bases = _bases(root, a.lagger, a.leader, a.symbols)
    raw = {}
    for b in bases:
        pG = _read(root / a.lagger / f"{b}_perp1h.csv.gz", "close")
        pL = _read(root / a.leader / f"{b}_perp1h.csv.gz", "close")
        if len(pG) < 24 * 30 or len(pL) < 24 * 30:
            continue
        pG = pG.groupby(pG.index.floor("h")).last()
        pL = pL.groupby(pL.index.floor("h")).last()
        raw[b] = (pG, pL, _read(root / a.lagger / f"{b}_funding.csv.gz", "rate"),
                  _read(root / a.leader / f"{b}_funding.csv.gz", "rate"))
    if not raw:
        raise SystemExit(f"no pairs {a.lagger}/{a.leader} under {root}: run fundspread.py download first")
    lo = min(max(v[0].index.min(), v[1].index.min()) for v in raw.values())
    hi = max(min(v[0].index.max(), v[1].index.max()) for v in raw.values())
    if a.since:
        lo = max(lo, pd.Timestamp(a.since))
    if a.until:
        hi = min(hi, pd.Timestamp(a.until))
    grid = pd.date_range(lo.floor("h"), hi.floor("h"), freq="h")
    T, n = len(grid), len(raw)
    PG, PL, payG, payL = (np.full((T, n), np.nan), np.full((T, n), np.nan), np.zeros((T, n)), np.zeros((T, n)))
    act = np.zeros((T, n), bool)
    names = list(raw)
    for i, b in enumerate(names):
        pG, pL, fG, fL = raw[b]
        g, l_ = pG.reindex(grid), pL.reindex(grid)
        act[:, i] = g.notna().to_numpy() & l_.notna().to_numpy()
        PG[:, i] = g.ffill(limit=2).to_numpy()
        PL[:, i] = l_.ffill(limit=2).to_numpy()
        payG[:, i] = _paid(fG, grid)
        payL[:, i] = _paid(fL, grid)
    act &= np.isfinite(PG) & np.isfinite(PL)
    return {"grid": grid, "names": names, "PG": PG, "PL": PL, "payG": payG, "payL": payL, "act": act,
            "lagger": a.lagger, "leader": a.leader}


def pair_returns(B: dict) -> dict:
    """Hourly P&L of one unit of notional per leg, short the lagger and long the leader: funding, price gap, net.
    A bar counts only when both legs printed in it and in the bar before."""
    PG, PL = B["PG"], B["PL"]
    a2 = B["act"].copy()
    a2[1:] &= B["act"][:-1]
    a2[0] = False
    with np.errstate(invalid="ignore", divide="ignore"):
        rG = np.zeros_like(PG)
        rL = np.zeros_like(PL)
        rG[1:] = PG[1:] / PG[:-1] - 1
        rL[1:] = PL[1:] / PL[:-1] - 1
    rG = np.where(a2, np.nan_to_num(rG), 0.0)
    rL = np.where(a2, np.nan_to_num(rL), 0.0)
    fund = np.where(a2, (B["payG"] - B["payL"]) * 1e-4, 0.0)
    gap = -rG + rL
    return {"a2": a2, "rG": rG, "rL": rL, "fund": fund, "gap": gap, "net": fund + gap}


def _book_hourly(x: np.ndarray, a2: np.ndarray) -> np.ndarray:
    k = a2.sum(axis=1)
    return np.where(k > 0, (x * a2).sum(axis=1) / np.maximum(k, 1), 0.0)


def _daily(x: np.ndarray, grid: pd.DatetimeIndex) -> pd.Series:
    s = pd.Series(x, index=grid)
    return s.groupby(s.index.floor("D")).sum()


def _stats(d: pd.Series) -> dict:
    """d: daily P&L, fraction of notional. Returns % figures."""
    if len(d) < 2:
        return {}
    c = d.cumsum()
    dd = c - c.cummax()
    under = (dd < 0).astype(int)
    runs = under.groupby((under != under.shift()).cumsum()).cumsum()
    sd = d.std(ddof=1)
    return {"%/yr": 100 * d.mean() * 365, "vol%/yr": 100 * sd * np.sqrt(365),
            "sharpe": d.mean() / sd * np.sqrt(365) if sd > 0 else np.nan,
            "worst_day%": 100 * d.min(), "worst_7d%": 100 * d.rolling(7).sum().min(),
            "worst_30d%": 100 * d.rolling(30).sum().min(), "maxDD%": 100 * dd.min(),
            "longest_under_d": int(runs.max()) if len(runs) else 0}


def _fmt():
    for k, v in PD_OPTS.items():
        pd.set_option(k, v)
    pd.set_option("display.float_format", lambda x: f"{x:,.2f}")


def _save(a, name: str, df: pd.DataFrame) -> None:
    if a.out:
        out = Path(a.out).expanduser()
        out.mkdir(parents=True, exist_ok=True)
        df.to_csv(out / f"{name}.csv", index=True)


# ── book ───────────────────────────────────────────────────────────────────────────────────────────────────────
def cmd_book(a) -> int:
    _fmt()
    B = load_book(a)
    R = pair_returns(B)
    g, names, a2 = B["grid"], B["names"], R["a2"]
    yrs_all = len(g) / 8760
    print(f"BOOK  short {B['lagger']} perp, long {B['leader']} perp, equal notional per active pair; {len(names)} pairs, "
          f"{g[0]:%Y-%m-%d} .. {g[-1]:%Y-%m-%d} ({yrs_all:.1f} years). % of notional per leg; x L/2 for capital.")
    first = [g[np.argmax(a2[:, i])] if a2[:, i].any() else pd.NaT for i in range(len(names))]
    fund_cov = [(B["payG"][:, i] != 0).sum() / max(a2[:, i].sum() / 8, 1) for i in range(len(names))]

    rows = []
    for i, b in enumerate(names):
        m = a2[:, i]
        if m.sum() < 24 * 30:
            continue
        d = _daily(R["net"][:, i], g)[_daily(m.astype(float), g) > 0]
        st = _stats(d)
        y = m.sum() / 8760
        rows.append({"pair": b, "from": f"{first[i]:%Y-%m}", "years": y,
                     "fund%/yr": 100 * R["fund"][:, i].sum() / y, "gap%/yr": 100 * R["gap"][:, i].sum() / y,
                     "net%/yr": 100 * R["net"][:, i].sum() / y, "maxDD%": st.get("maxDD%"),
                     "worst_7d%": st.get("worst_7d%"), "under_d": st.get("longest_under_d"),
                     "lag_prints/8h": fund_cov[i]})
    P = pd.DataFrame(rows).set_index("pair").sort_values("net%/yr")

    hb = {k: _book_hourly(R[k], a2) for k in ("fund", "gap", "net")}
    D = {k: _daily(v, g) for k, v in hb.items()}
    S = {k: _stats(v) for k, v in D.items()}
    print("\n1. the book (equal notional across the pairs trading at each hour)")
    print(pd.DataFrame(S).T.to_string())

    print("\n2. by year")
    yr = []
    for y, idx in D["net"].groupby(D["net"].index.year).groups.items():
        dn = D["net"].loc[idx]
        st = _stats(dn)
        yr.append({"year": y, "days": len(dn), "fund%/yr": 100 * D["fund"].loc[idx].mean() * 365,
                   "gap%/yr": 100 * D["gap"].loc[idx].mean() * 365, "net%/yr": st.get("%/yr"),
                   "vol%/yr": st.get("vol%/yr"), "worst_day%": st.get("worst_day%"),
                   "worst_30d%": st.get("worst_30d%"), "maxDD%": st.get("maxDD%"),
                   "pairs": float(np.mean(a2[g.year == y].sum(axis=1)))})
    Y = pd.DataFrame(yr).set_index("year")
    print(Y.to_string())

    print("\n3. by pair (worst net first). lag_prints/8h: funding prints per 8 h of trading on the lagger "
          "(1 = every 8 h; 0 = no funding file)")
    print(P.to_string())

    # bad days: do the pairs lose together?
    dn = pd.DataFrame({b: _daily(np.where(a2[:, i], R["net"][:, i], np.nan), g) for i, b in enumerate(names)})
    dn = dn.where(pd.DataFrame({b: _daily(a2[:, i].astype(float), g) for i, b in enumerate(names)}) > 0)
    bad = D["net"] <= D["net"].quantile(0.05)

    def avg_corr(x):
        c = x.corr(min_periods=20).to_numpy()
        iu = np.triu_indices_from(c, 1)
        return float(np.nanmean(c[iu]))
    print("\n4. do pairs lose together? average pairwise correlation of daily pair P&L")
    print(f"   all days {avg_corr(dn):.2f}; worst 5% of book days {avg_corr(dn[bad]):.2f}; "
          f"share of pairs losing on the worst 5% book days {100 * float((dn[bad] < 0).sum(axis=1).div(dn[bad].notna().sum(axis=1)).mean()):.0f}%")

    # each venue's side of the book: all shorts on the lagger, all longs on the leader
    bG = _book_hourly(R["rG"], a2)
    bL = _book_hourly(R["rL"], a2)
    dG, dL = _daily(bG, g), _daily(bL, g)
    rows = []
    for lab, s, sign in ((f"{B['lagger']} account (short every alt): basket rally", dG, 1),
                         (f"{B['leader']} account (long every alt): basket drop", dL, -1)):
        w = {f"worst_{k}d%": 100 * (sign * s).rolling(k).sum().max() for k in (1, 3, 7, 30)}
        rows.append({"venue side": lab, **w})
    print("\n5. one venue's side of the book moves as one: worst cumulative move against that account, "
          "% of its notional\n   (the hedge sits on the other venue: these losses need margin where they happen)")
    print(pd.DataFrame(rows).set_index("venue side").to_string())
    _save(a, "book_pairs", P)
    _save(a, "book_years", Y)
    return 0


# ── margin: venue-account replay ──────────────────────────────────────────────────────────────────────────────────
@njit(cache=True)
def _replay(PG, PL, payG, payL, act, lev, R, D, mmr, fee, cost, trig, wick, t0, reentry_h, naked_h, RZ, band, split,
            cross):
    """Hour-by-hour replay of the static book on two cross-margin accounts (lagger G: shorts, leader L: longs).
    Every R hours equity is moved so the lagger holds `split` of it and the leader the rest (no trading); a transfer leaves at once and arrives D hours
    later. Positions are reset to lev x equity/2 per venue, equal notional per trading pair, every RZ hours, or sooner
    when either venue's notional has drifted above lev x (1 + band) x equity/2. trig > 0: when an account's
    equity falls below trig x maintenance, the other venue sends half the difference at once (arrives after D).
    cross = 1: both legs sit in one margin account (a prime broker or a unified account margining both venues): no
    transfers, and the book is liquidated only when the pooled equity falls below maintenance on both legs.
    A liquidated account loses its positions and fee x notional (its equity cannot go below zero); the other venue's
    legs are closed naked_h hours later (0 = at the same close, 1 = at the next one). Then equity is evened out and the
    book reopens once the transfer has arrived and reentry_h hours have passed."""
    T, n = PG.shape
    uG = np.zeros(n)
    uL = np.zeros(n)
    lastG = np.full(n, np.nan)
    lastL = np.full(n, np.nan)
    EG = 0.5
    EL = 0.5
    pG = 0.0                                                  # money in transit to G / to L (sum of the queue)
    pL = 0.0
    qGt = np.zeros(T + 2, np.int64)                           # transfers in transit, first in first out
    qGa = np.zeros(T + 2)
    qLt = np.zeros(T + 2, np.int64)
    qLa = np.zeros(T + 2)
    hG = 0
    nG_ = 0
    hL = 0
    nL_ = 0
    eq = np.zeros(T)
    rG_min = 1e9
    rL_min = 1e9
    tG_min = 0
    tL_min = 0
    ev_t = np.zeros(T, np.int64)
    ev_v = np.zeros(T, np.int64)
    nev = 0
    paid = 0.0
    naked = 0
    naked_t = 0
    flat_t = -1
    dead = False
    for t in range(T):
        for i in range(n):                                   # mark to market and funding on held legs
            g = PG[t, i]
            l_ = PL[t, i]
            if uG[i] != 0.0 and g == g:
                if lastG[i] == lastG[i]:
                    EG += uG[i] * (g - lastG[i])
                EG += -uG[i] * g * payG[t, i] * 1e-4
            if uL[i] != 0.0 and l_ == l_:
                if lastL[i] == lastL[i]:
                    EL += uL[i] * (l_ - lastL[i])
                EL -= uL[i] * l_ * payL[t, i] * 1e-4
            if g == g:
                lastG[i] = g
            if l_ == l_:
                lastL[i] = l_
        while hG < nG_ and qGt[hG] <= t:                       # transfers that have landed
            EG += qGa[hG]
            pG -= qGa[hG]
            hG += 1
        if hG == nG_:
            pG = 0.0
        while hL < nL_ and qLt[hL] <= t:
            EL += qLa[hL]
            pL -= qLa[hL]
            hL += 1
        if hL == nL_:
            pL = 0.0
        if naked > 0 and t >= naked_t:                        # close the legs the liquidation left unhedged
            for i in range(n):
                if naked == 1 and uL[i] != 0.0:
                    c = cost * abs(uL[i]) * lastL[i]
                    EL -= c
                    paid += c
                    uL[i] = 0.0
                if naked == 2 and uG[i] != 0.0:
                    c = cost * abs(uG[i]) * lastG[i]
                    EG -= c
                    paid += c
                    uG[i] = 0.0
            naked = 0
            half = (EG + EL + pG + pL) * split                # move money to the liquidated venue at once
            x = EG + pG - half
            if x > 1e-12:
                y = min(x, EG)
                EG -= y
                pL += y
                qLt[nL_] = t + D
                qLa[nL_] = y
                nL_ += 1
            elif x < -1e-12:
                y = min(-x, EL)
                EL -= y
                pG += y
                qGt[nG_] = t + D
                qGa[nG_] = y
                nG_ += 1
            flat_t = t
        for i in range(n):                                    # a pair that stopped printing: close both legs
            if (uG[i] != 0.0 or uL[i] != 0.0) and not act[t, i]:
                c = cost * (abs(uG[i]) * lastG[i] + abs(uL[i]) * lastL[i])
                EG -= cost * abs(uG[i]) * lastG[i]
                EL -= cost * abs(uL[i]) * lastL[i]
                paid += c
                uG[i] = 0.0
                uL[i] = 0.0
        NG = 0.0
        NL = 0.0
        for i in range(n):
            if uG[i] != 0.0:
                NG += abs(uG[i]) * lastG[i]
            if uL[i] != 0.0:
                NL += abs(uL[i]) * lastL[i]
        liqG = False
        liqL = False
        if cross == 1 and NG + NL > 0.0:                     # one pooled account
            NN = NG + NL
            r = (EG + EL - wick * NN) / NN
            if r < rG_min:
                rG_min = r
                rL_min = r
                tG_min = t
                tL_min = t
            if EG + EL - wick * NN < mmr * NN:
                ev_t[nev] = t
                ev_v[nev] = 2
                nev += 1
                EG -= fee * NG
                EL -= fee * NL
                if EG + EL < 0.0:
                    EG = 0.0
                    EL = 0.0
                for i in range(n):
                    uG[i] = 0.0
                    uL[i] = 0.0
                flat_t = t
            NG = 0.0 if flat_t == t else NG
            NL = 0.0 if flat_t == t else NL
        if cross == 0 and NG > 0.0:
            r = (EG - wick * NG) / NG
            if r < rG_min:
                rG_min = r
                tG_min = t
            if EG - wick * NG < mmr * NG:
                liqG = True
        if cross == 0 and NL > 0.0:
            r = (EL - wick * NL) / NL
            if r < rL_min:
                rL_min = r
                tL_min = t
            if EL - wick * NL < mmr * NL:
                liqL = True
        if liqG:
            ev_t[nev] = t
            ev_v[nev] = 0
            nev += 1
            EG -= fee * NG
            if EG < 0.0:
                EG = 0.0
            for i in range(n):
                uG[i] = 0.0
            naked = 1
            naked_t = t + naked_h
            flat_t = t
        if liqL:
            ev_t[nev] = t
            ev_v[nev] = 1
            nev += 1
            EL -= fee * NL
            if EL < 0.0:
                EL = 0.0
            for i in range(n):
                uL[i] = 0.0
            naked = 0 if liqG else 2
            naked_t = t + naked_h
            flat_t = t
        if naked > 0 and naked_h == 0:                        # close the unhedged legs at this same close
            for i in range(n):
                if naked == 1 and uL[i] != 0.0:
                    c = cost * abs(uL[i]) * lastL[i]
                    EL -= c
                    paid += c
                    uL[i] = 0.0
                if naked == 2 and uG[i] != 0.0:
                    c = cost * abs(uG[i]) * lastG[i]
                    EG -= c
                    paid += c
                    uG[i] = 0.0
            naked = 0
            half = (EG + EL + pG + pL) * split
            x = EG + pG - half
            if x > 1e-12:
                y = min(x, EG)
                EG -= y
                pL += y
                qLt[nL_] = t + D
                qLa[nL_] = y
                nL_ += 1
            elif x < -1e-12:
                y = min(-x, EL)
                EL -= y
                pG += y
                qGt[nG_] = t + D
                qGa[nG_] = y
                nG_ += 1
        if trig > 0.0 and cross == 0 and not (liqG or liqL):  # emergency top-up
            if NG > 0.0 and EG + pG < trig * mmr * NG:
                amt = min((EG + EL + pG + pL) * split - EG - pG, EL - trig * mmr * NL)
                if amt > 0.0:
                    EL -= amt
                    pG += amt
                    qGt[nG_] = t + D
                    qGa[nG_] = amt
                    nG_ += 1
            if NL > 0.0 and EL + pL < trig * mmr * NL:
                amt = min((EG + EL + pG + pL) * (1.0 - split) - EL - pL, EG - trig * mmr * NG)
                if amt > 0.0:
                    EG -= amt
                    pL += amt
                    qLt[nL_] = t + D
                    qLa[nL_] = amt
                    nL_ += 1
        tot = EG + EL + pG + pL
        even = t >= t0 and (t - t0) % R == 0 and cross == 0
        resize = t >= t0 and (t - t0) % RZ == 0
        if flat_t >= 0:                                       # flat after a liquidation: wait for the money to land
            resize = t - flat_t >= reentry_h and hG == nG_ and hL == nL_
            even = False
        elif t >= t0 and not resize and (NG + NL) > 0.0:
            cap_n = lev * (1.0 + band) * tot / 2.0
            nG = 0.0
            nL = 0.0
            for i in range(n):
                if uG[i] != 0.0:
                    nG += abs(uG[i]) * lastG[i]
                if uL[i] != 0.0:
                    nL += abs(uL[i]) * lastL[i]
            if nG > cap_n or nL > cap_n:
                resize = True
        if tot <= 1e-9:
            dead = True
        if resize and naked == 0 and not dead:
            k = 0
            for i in range(n):
                if act[t, i]:
                    k += 1
            if k > 0:
                per = lev * tot / 2.0 / k
                for i in range(n):
                    tgtG = -per / lastG[i] if act[t, i] else 0.0
                    tgtL = per / lastL[i] if act[t, i] else 0.0
                    if act[t, i] or uG[i] != 0.0:
                        c = cost * abs(tgtG - uG[i]) * lastG[i]
                        EG -= c
                        paid += c
                        uG[i] = tgtG
                    if act[t, i] or uL[i] != 0.0:
                        c = cost * abs(tgtL - uL[i]) * lastL[i]
                        EL -= c
                        paid += c
                        uL[i] = tgtL
                flat_t = -1
                even = cross == 0
        if even and naked == 0 and not dead:
            half = (EG + EL + pG + pL) * split
            x = EG + pG - half
            if x > 1e-12:
                y = min(x, EG)
                EG -= y
                pL += y
                qLt[nL_] = t + D
                qLa[nL_] = y
                nL_ += 1
            elif x < -1e-12:
                y = min(-x, EL)
                EL -= y
                pG += y
                qGt[nG_] = t + D
                qGa[nG_] = y
                nG_ += 1
        eq[t] = EG + EL + pG + pL
    return eq, rG_min, rL_min, ev_t[:nev], ev_v[:nev], paid, tG_min, tL_min


def run_margin(B: dict, lev: float, R: int, D: int, mmr: float, fee: float, cost: float, trig: float, wick: float,
               reentry_h: int = 24, naked_h: int = 1, resize_h: int = 720, band: float = 0.25,
               split: float = 0.5, cross: bool = False) -> dict:
    act = B["act"]
    t0 = int(np.argmax(act.any(axis=1)))
    eq, rgm, rlm, et, ev, paid, tgm, tlm = _replay(B["PG"], B["PL"], B["payG"], B["payL"], act, float(lev), int(R),
                                                   int(D), mmr, fee, cost, trig, wick, t0, int(reentry_h),
                                                   int(naked_h), int(resize_h), float(band), float(split),
                                                   int(bool(cross)))
    e = pd.Series(eq[t0:], index=B["grid"][t0:])
    yrs = len(e) / 8760
    dd = e / e.cummax() - 1
    g_end = e.iloc[-1] / e.iloc[0] if e.iloc[0] > 0 else np.nan
    return {"liq_" + B["lagger"]: int((ev == 0).sum()), "liq_" + B["leader"]: int((ev == 1).sum()),
            "liq_pooled": int((ev == 2).sum()),
            "liq/yr": len(ev) / yrs, "min_margin_" + B["lagger"] + "%": 100 * rgm if rgm < 1e8 else np.nan,
            "min_margin_" + B["leader"] + "%": 100 * rlm if rlm < 1e8 else np.nan,
            "cap%/yr": 100 * (g_end ** (1 / yrs) - 1) if g_end > 0 else -100.0, "maxDD_cap%": 100 * dd.min(),
            "costs_cap%/yr": 100 * paid / yrs, "_events": [(B["grid"][t], "GLP"[v]) for t, v in zip(et, ev)],
            "_eq": e, "_thin": (B["grid"][tgm], B["grid"][tlm])}


def cmd_margin(a) -> int:
    _fmt()
    B = load_book(a)
    levs = [float(x) for x in a.lev.split(",")]
    Rs = [int(x) for x in a.rebalance_h.split(",")]
    Ds = [int(x) for x in a.delay_h.split(",")]
    trigs = [float(x) for x in a.trigger.split(",")]
    splits = [float(x) for x in a.split_lagger.split(",")]
    mmr, fee, cost, wick = a.mmr_pct / 100, a.liq_fee_pct / 100, a.cost_bp / 1e4, a.wick_pct / 100
    print(f"MARGIN  {len(B['names'])} pairs, {B['grid'][0]:%Y-%m-%d} .. {B['grid'][-1]:%Y-%m-%d}; maintenance "
          f"{a.mmr_pct:g}% of notional, liquidation fee {a.liq_fee_pct:g}%, trading cost {a.cost_bp:g} bp per side, "
          f"wick {a.wick_pct:g}%, unhedged leg closed after {a.naked_h} h;\n   positions reset every {a.resize_h} h or when notional drifts "
          f"{100 * a.band:g}% above target.\n   lev = notional / equity on each venue right after a rebalance; rebalance_h = how "
          f"often equity is evened out between venues; delay_h = transfer time;\n   trigger = emergency top-up when "
          f"an account falls below trigger x maintenance (0 = off). min_margin = lowest equity / notional seen.\n   split = "
          f"share of equity kept on {B['lagger']}: its own leverage is lev x 0.5 / split, and it is what a {B['lagger']} "
          f"default takes." + ("\n   CROSS: both legs in one margin account (prime broker / unified account): "
                               "rebalance, delay, trigger and split do not apply." if a.cross else ""))
    rows, keep = [], {}
    for sp in splits:
        for L in levs:
            for R in Rs:
                for D in Ds:
                    for tr in trigs:
                        r = run_margin(B, L, R, D, mmr, fee, cost, tr, wick, a.reentry_h, a.naked_h, a.resize_h,
                                       a.band, sp, a.cross)
                        keep[(sp, L, R, D, tr)] = r
                        rows.append({"split": sp, "lev": L, "rebalance_h": R, "delay_h": D, "trigger": tr,
                                     **{k: v for k, v in r.items() if not k.startswith("_")}})
    M = pd.DataFrame(rows)
    print(M.to_string(index=False))
    _save(a, "margin_grid", M.set_index(["split", "lev", "rebalance_h", "delay_h", "trigger"]))
    # the safest setting per leverage
    mg, ml = f"min_margin_{B['lagger']}%", f"min_margin_{B['leader']}%"
    print(f"\n2. per leverage: the least demanding setting with no liquidation in the whole history and a thinnest "
          f"margin of at least 2 x maintenance ({2 * a.mmr_pct:g}% of notional)")
    for sp in splits:
        for L in levs:
            s = M[(M.split == sp) & (M.lev == L) & (M["liq/yr"] == 0) & (M[[mg, ml]].min(axis=1) >= 2 * a.mmr_pct)]
            tag = f"split {sp:g}, {L:g}x"
            if len(s):
                best = s.sort_values(["rebalance_h", "delay_h", "trigger"], ascending=[False, False, True]).iloc[0]
                print(f"   {tag}: even out every {int(best.rebalance_h)} h, transfers arriving in {int(best.delay_h)} h, "
                      f"trigger {best.trigger:g}: {best['cap%/yr']:.1f}%/yr on capital, max DD "
                      f"{best['maxDD_cap%']:.1f}%, thinnest margin {min(best[mg], best[ml]):.1f}% of notional")
            else:
                print(f"   {tag}: no tested setting passes")
    for sp in splits:
        focus = (sp, a.focus_lev, a.focus_rebalance_h, a.focus_delay_h, a.focus_trigger)
        if focus not in keep:
            continue
        k = keep[focus]
        ev = k["_events"]
        print(f"\n3. split {sp:g}, {focus[1]:g}x, even out every {focus[2]} h, delay {focus[3]} h, trigger "
              f"{focus[4]:g}: thinnest margin on {B['lagger']} at {k['_thin'][0]:%Y-%m-%d %H:%M}, on {B['leader']} at "
              f"{k['_thin'][1]:%Y-%m-%d %H:%M}; liquidations {len(ev)}")
        for t, v in ev[:25]:
            print(f"   {t:%Y-%m-%d %H:%M}  {(B['lagger'] if v == 'G' else B['leader'] if v == 'L' else 'pooled')}")
    return 0


# ── stress ──────────────────────────────────────────────────────────────────────────────────────────────────────
def _fwd_extreme(p: np.ndarray, h: int, up: bool) -> np.ndarray:
    """For each start hour, the largest move over the next h hours (fraction): up = max rally, else max drop."""
    s = pd.Series(p)
    w = s[::-1].rolling(h, min_periods=1)
    ext = (w.max() if up else w.min())[::-1].shift(-1)
    return ((ext / s - 1) if up else (1 - ext / s)).to_numpy()


def _basket_path(r: np.ndarray, a2: np.ndarray) -> np.ndarray:
    return np.cumsum(_book_hourly(r, a2))


def _fwd_extreme_cum(c: np.ndarray, h: int, up: bool) -> np.ndarray:
    s = pd.Series(c)
    w = s[::-1].rolling(h, min_periods=1)
    ext = (w.max() if up else w.min())[::-1].shift(-1)
    return ((ext - s) if up else (s - ext)).to_numpy()


def adl_losses(P: np.ndarray, q: float, hs: list[int]) -> dict:
    """Cascade hours: |1 h move| above the q quantile. The profitable leg is closed by the venue; the other leg is
    naked for h hours. Loss = continuation of the move against the naked leg (fraction of that leg's notional)."""
    r1 = np.full_like(P, np.nan)
    r1[1:] = P[1:] / P[:-1] - 1
    thr = np.nanquantile(np.abs(r1), q)
    idx = np.where(np.abs(r1) >= thr)[0]
    out = {}
    for h in hs:
        L = []
        for t in idx:
            if t + h < len(P) and np.isfinite(P[t + h]) and np.isfinite(P[t]):
                cont = P[t + h] / P[t] - 1
                L.append(max(0.0, -cont) if r1[t] < 0 else max(0.0, cont))   # drop: long left naked; rally: short
        out[h] = np.array(L)
    return out


def cmd_stress(a) -> int:
    _fmt()
    B = load_book(a)
    R = pair_returns(B)
    g, a2 = B["grid"], R["a2"]
    levs = [float(x) for x in a.lev.split(",")]
    mmr, fee = a.mmr_pct / 100, a.liq_fee_pct / 100
    yrs = len(g) / 8760
    cap = lambda x, L: 100 * x * L / 2                       # noqa: E731  fraction of notional -> % of capital
    rows = []

    def add(name, assumption, per_L, history=""):
        rows.append({"scenario": name, "assumption": assumption, **{f"{L:g}x cap%": v for L, v in zip(levs, per_L)},
                     "history": history})

    # S1 venue default
    add(f"{B['lagger']} defaults", "collateral there is lost; the other leg is closed",
        [-50.0 for _ in levs], "equal margin on both venues")
    add(f"   same, {B['lagger']} leg at 2x the leverage", "less collateral parked at the lagger",
        [-100 * (1 / (2 * L)) / (1 / (2 * L) + 1 / L) for L in levs], "doubles that leg's liquidation risk (see margin)")
    # S2 withdrawal freeze: no top-up on one venue for N days
    cG = _basket_path(R["rG"], a2)
    cL = _basket_path(R["rL"], a2)
    for N in (1, 3, 7):
        h = 24 * N
        upG = _fwd_extreme_cum(cG, h, up=True)
        dnL = _fwd_extreme_cum(cL, h, up=False)
        ok = np.isfinite(upG) & (a2.sum(axis=1) > 0)
        per_L, hist = [], []
        for L in levs:
            room = 1 / L - mmr
            pG_ = float(np.mean(upG[ok] >= room)) if ok.any() else np.nan
            pL_ = float(np.mean(dnL[ok] >= room)) if ok.any() else np.nan
            per_L.append(-cap(mmr + fee, L))
            hist.append(f"{100 * pG_:.1f}/{100 * pL_:.1f}%")
        add(f"withdrawals frozen {N} d", "no top-up on one venue; if it is liquidated, maintenance + fee are lost "
            "and the other leg is closed", per_L, "chance it happens, lagger/leader: " +
            ", ".join(f"{L:g}x {s}" for L, s in zip(levs, hist)))
    # S3 forced close of the profitable leg in a cascade (ADL)
    q = a.cascade_q
    for h in (1, 4, 24):
        losses = []
        for i in range(len(B["names"])):
            for P in (B["PG"][:, i], B["PL"][:, i]):
                losses.append(adl_losses(P, q, [h])[h])
        Lh = np.concatenate([x for x in losses if len(x)]) if losses else np.array([])
        if len(Lh):
            p99, mx = np.quantile(Lh, 0.99), Lh.max()
            add(f"ADL in a cascade, re-hedged in {h} h", f"one pair's profitable leg closed in a top-{100 * (1 - q):g}% "
                "hour; 99th pct, in % of the book's capital", [-cap(p99, L) / len(B['names']) for L in levs],
                f"per pair: median {100 * np.median(Lh):.2f}%, 99th {100 * p99:.2f}%, max {100 * mx:.2f}% of its "
                f"notional; whole book at once: {-cap(p99, levs[-1]):.1f}% cap at {levs[-1]:g}x")
    # S4 legging
    for h in (1, 4):
        mv = []
        for i in range(len(B["names"])):
            for P in (B["PG"][:, i], B["PL"][:, i]):
                with np.errstate(invalid="ignore", divide="ignore"):
                    x = np.abs(P[h:] / P[:-h] - 1)
                mv.append(x[np.isfinite(x)])
        mv = np.concatenate(mv)
        p999 = np.quantile(mv, 0.999)
        add(f"legging: one leg unfilled {h} h", "the whole book opened on one venue while the other is down; "
            "99.9th pct move",
            [-cap(p999, L) for L in levs], f"99th {100 * np.quantile(mv, 0.99):.2f}%, 99.9th {100 * p999:.2f}%, "
            f"max {100 * mv.max():.2f}% of notional")
    # S5 funding flip
    fb = _daily(_book_hourly(R["fund"], a2), g)
    for N in (7, 30, 90):
        w = fb.rolling(N).sum().dropna()
        add(f"funding flips for {N} d", "worst rolling window of the book's funding",
            [cap(w.min(), L) for L in levs], f"{100 * (w < 0).mean():.0f}% of {N}-day windows lost money on funding")
    # S6 price-gap blowout
    gb = _daily(_book_hourly(R["gap"], a2), g).cumsum()
    gdd = (gb - gb.cummax()).min()
    worst_pair = []
    for i in range(len(B["names"])):
        c = np.cumsum(R["gap"][:, i])
        dd_ = c - np.maximum.accumulate(c)
        k = int(np.argmin(dd_))
        k0 = int(np.argmax(c[:k + 1])) if k > 0 else 0
        worst_pair.append((dd_[k], B["names"][i], g[k0], g[k]))
    wp = min(worst_pair)
    add("price gap blows out", "worst drawdown of the book's price-gap P&L", [cap(gdd, L) for L in levs],
        f"worst single pair {wp[1]} {100 * wp[0]:.2f}% of its notional, {wp[2]:%Y-%m-%d} .. {wp[3]:%Y-%m-%d}")
    # S7 stablecoin
    for dp in (2, 5, 10):
        add(f"USDT depegs {dp}%", "both legs margined in USDT: collateral loses value in USD",
            [-float(dp) for _ in levs], "")
    add("   legs margined in different stablecoins, 5% depeg", "acts on the hedge: a 5% price-gap shock",
        [-cap(0.05, L) for L in levs], "")
    # S8 single-venue spike: the hedge does not move with it, so the venue's whole collateral is at stake
    jumps, top = [], (0.0, "", g[0])
    for i in range(len(B["names"])):
        with np.errstate(invalid="ignore", divide="ignore"):
            sg = np.log(B["PG"][:, i] / B["PL"][:, i])
        dj = np.abs(np.diff(sg))
        ok_ = np.isfinite(dj)
        jumps.append(dj[ok_])
        if ok_.any():
            k = int(np.argmax(np.where(ok_, dj, -1.0)))
            if dj[k] > top[0]:
                top = (float(dj[k]), B["names"][i], g[k + 1])
    jumps = np.concatenate(jumps) if jumps else np.array([0.0])
    add(f"spike on {B['lagger']} only", "a print there beyond 1/L - maintenance liquidates the shorts; the longs "
        "do not move, so that venue's collateral is lost", [-50.0 for _ in levs],
        "spike needed: " + ", ".join(f"{L:g}x {100 * (1 / L - mmr):.1f}%" for L in levs) +
        f"; largest 1-hour move of the price gap in history {100 * (np.exp(jumps.max()) - 1):.1f}% "
        f"({top[1]}, {top[2]:%Y-%m-%d %H:%M}) "
        f"(99.99th pct {100 * (np.exp(np.quantile(jumps, 0.9999)) - 1):.2f}%), hourly closes only")
    S = pd.DataFrame(rows)
    print(f"STRESS  {len(B['names'])} pairs, {g[0]:%Y-%m-%d} .. {g[-1]:%Y-%m-%d} ({yrs:.1f} y). Loss in % of capital "
          f"if it happens (capital = 2/L per unit of notional), maintenance {a.mmr_pct:g}%, liquidation fee "
          f"{a.liq_fee_pct:g}%.")
    print(S.drop(columns=["assumption", "history"]).to_string(index=False))
    print("\nwhat each row assumes, and what history says")
    for r in rows:
        print(f"  - {r['scenario'].strip()}: {r['assumption']}." + (f" {r['history']}." if r["history"] else ""))
    _save(a, "stress", S.set_index("scenario"))
    return 0


# ── exits ──────────────────────────────────────────────────────────────────────────────────────────────────────
@njit(cache=True)
def _exit_rule(fund, gap, act, zdev, stop, dlv, tstop, cool, maxcool, cost, trail):
    """One pair. Full position = 1 unit of notional per leg. stop: close when P&L since entry <= -stop (0 = off);
    dlv: halve at -stop/2, back to full when P&L since entry is >= 0 again; tstop: close after that many hours under
    water (0 = off). After an exit wait `cool` hours, then re-enter when the price gap is no longer stretched against
    the position (zdev <= 0) or after `maxcool` hours. cost per side per leg; a pair round trip pays 4 x cost.
    trail: the stop is measured from the best P&L since entry instead of from entry."""
    T = fund.shape[0]
    pnl = np.zeros(T)
    st_t = np.zeros(T, np.int64)
    st_c = np.zeros(T)
    ns = 0
    size = 0.0
    cum = 0.0
    peak = 0.0
    under = 0
    out_t = -1
    for t in range(T):
        if size > 0.0:
            if not act[t]:
                pnl[t] -= 2 * cost * size
                size = 0.0
                out_t = -1
                continue
            x = size * (fund[t] + gap[t])
            pnl[t] += x
            cum += x
            if cum > peak:
                peak = cum
            if stop > 0.0 and ((not trail and cum <= -stop) or (trail and cum - peak <= -stop)):
                pnl[t] -= 2 * cost * size
                st_t[ns] = t
                st_c[ns] = cum
                ns += 1
                size = 0.0
                out_t = t
                continue
            if dlv and stop > 0.0 and not trail:
                if size == 1.0 and cum <= -stop / 2:
                    pnl[t] -= 2 * cost * 0.5
                    cum -= 2 * cost * 0.5
                    size = 0.5
                elif size == 0.5 and cum >= 0.0:
                    pnl[t] -= 2 * cost * 0.5
                    cum -= 2 * cost * 0.5
                    size = 1.0
            if tstop > 0:
                under = under + 1 if cum < 0.0 else 0
                if under >= tstop:
                    pnl[t] -= 2 * cost * size
                    st_t[ns] = t
                    st_c[ns] = cum
                    ns += 1
                    size = 0.0
                    out_t = t
                    continue
        elif act[t]:
            if out_t < 0 or (t - out_t >= cool and (zdev[t] <= 0.0 or t - out_t >= maxcool)):
                size = 1.0
                pnl[t] -= 2 * cost
                cum = -2 * cost
                peak = cum
                under = 0
    return pnl, st_t[:ns], st_c[:ns]


def _zdev(B: dict, i: int) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        s = pd.Series(np.log(B["PG"][:, i] / B["PL"][:, i]))
    z = (s - s.rolling(72, min_periods=24).median()).to_numpy()
    return np.nan_to_num(z)


def run_exits(B: dict, R: dict, rule: dict, cost: float, regret_h: int) -> dict:
    g, a2 = B["grid"], R["a2"]
    n = len(B["names"])
    pnl = np.zeros_like(R["net"])
    stops, regret = [], []
    full = R["net"]
    for i in range(n):
        p, st, sc = _exit_rule(R["fund"][:, i], R["gap"][:, i], a2[:, i], _zdev(B, i), rule["stop"], rule["dlv"],
                               rule["tstop"], rule["cool"], rule["maxcool"], cost, rule.get("trail", False))
        pnl[:, i] = p
        for t, c in zip(st, sc):
            stops.append(c)
            regret.append(full[t + 1:t + 1 + regret_h, i].sum())
    hb = _book_hourly(pnl, a2)
    d = _daily(hb, g)
    st = _stats(d)
    pair_years = a2.sum() / 8760
    rg = np.array(regret)
    return {"%/yr": st.get("%/yr"), "maxDD%": st.get("maxDD%"), "worst_30d%": st.get("worst_30d%"),
            "stops/pair-yr": len(stops) / pair_years if pair_years else np.nan,
            "loss_at_stop%": 100 * float(np.mean(stops)) if stops else np.nan,
            "regret%": 100 * float(rg.mean()) if len(rg) else np.nan,
            "stops_regretted%": 100 * float((rg > 0).mean()) if len(rg) else np.nan, "_daily": d}


def cmd_exits(a) -> int:
    _fmt()
    B = load_book(a)
    R = pair_returns(B)
    cost = a.cost_bp / 1e4
    H = 24
    rules = [("hold (static)", {"stop": 0.0, "dlv": False, "tstop": 0})]
    for x in (float(v) for v in a.stops.split(",")):
        rules.append((f"hard stop at -{x:g}% of notional", {"stop": x / 100, "dlv": False, "tstop": 0}))
        rules.append((f"de-lever at -{x / 2:g}%, close at -{x:g}%", {"stop": x / 100, "dlv": True, "tstop": 0}))
    for x in (float(v) for v in a.trails.split(",") if v):
        rules.append((f"breaker: -{x:g}% from the pair's peak", {"stop": x / 100, "dlv": False, "tstop": 0, "trail": True}))
    for dd in (int(v) for v in a.time_stops.split(",")):
        rules.append((f"time stop: {dd} d under water", {"stop": 0.0, "dlv": False, "tstop": dd * H}))
    split = pd.Timestamp(a.split) if a.split else B["grid"][0] + (B["grid"][-1] - B["grid"][0]) / 2
    print(f"EXITS  {len(B['names'])} pairs; cost {a.cost_bp:g} bp per side per leg; after an exit wait {a.cool_d} d, "
          f"re-enter when the gap is back at its 72 h median or after {a.max_cool_d} d.\n   % of notional per leg "
          f"(x L/2 for capital). regret = what the position would have made in the {a.regret_d} d after a stop "
          f"(positive = the stop cost money). halves split at {split:%Y-%m-%d}.")
    rows = []
    for name, r in rules:
        rr = dict(r, cool=a.cool_d * H, maxcool=a.max_cool_d * H)
        res = run_exits(B, R, rr, cost, a.regret_d * H)
        d = res.pop("_daily")
        h1, h2 = _stats(d[d.index < split]), _stats(d[d.index >= split])
        rows.append({"rule": name, **res, "1st half %/yr": h1.get("%/yr"), "2nd half %/yr": h2.get("%/yr"),
                     "2nd half maxDD%": h2.get("maxDD%")})
    E = pd.DataFrame(rows).set_index("rule")
    print(E.to_string())
    _save(a, "exits", E)
    return 0


# ── size ───────────────────────────────────────────────────────────────────────────────────────────────────────
def cmd_size(a) -> int:
    _fmt()
    B = load_book(a)
    R = pair_returns(B)
    mmr = a.mmr_pct / 100
    hs = [int(x) for x in a.horizons_h.split(",")]
    rows = []
    for i, b in enumerate(B["names"]):
        row = {"pair": b}
        for h in hs:
            up = _fwd_extreme(B["PG"][:, i], h, up=True)          # rally hurts the short on the lagger
            dn = _fwd_extreme(B["PL"][:, i], h, up=False)         # drop hurts the long on the leader
            x = np.concatenate([up[np.isfinite(up)], dn[np.isfinite(dn)]])
            if not len(x):
                continue
            q = np.quantile(x, a.tail_q)
            row[f"{h}h q{100 * a.tail_q:g}%"] = 100 * q
            row[f"{h}h max%"] = 100 * x.max()
            row[f"Lmax@{h}h"] = np.floor(10 / (q + mmr)) / 10
        rows.append(row)
    Z = pd.DataFrame(rows).set_index("pair")
    print(f"SIZE  single-leg adverse moves over the time it takes to top up a venue (h): the lagger's short against a "
          f"rally, the leader's long against a drop.\n   Lmax = leverage per leg whose collateral survives the "
          f"q{100 * a.tail_q:g} move with maintenance {a.mmr_pct:g}% (no top-up inside the horizon).")
    print(Z.sort_values(f"Lmax@{hs[-1]}h").to_string())
    d = _daily(_book_hourly(R["net"], R["a2"]), B["grid"])
    mu, sd, n = d.mean(), d.std(ddof=1), len(d)
    ac = [d.autocorr(k) for k in range(1, 6)]
    infl = np.sqrt(max(1.0, 1 + 2 * sum(x for x in ac if np.isfinite(x))))
    se = sd / np.sqrt(n) * infl
    mu_lb = mu - 1.96 * se
    kel = lambda m: 2 * m / sd ** 2 if sd > 0 else np.nan     # noqa: E731  growth-optimal leverage per leg
    print(f"\nKelly on the book (daily P&L on notional; capital = 2/L): mean {1e4 * mu:.2f} bp/day, sd "
          f"{1e4 * sd:.2f} bp/day, n {n} days, autocorrelation inflation x{infl:.2f}")
    if mu_lb > 0:
        print(f"   growth-optimal leverage per leg {kel(mu):.0f}x; with the mean at its 95% lower bound "
              f"({1e4 * mu_lb:.2f} bp/day) {kel(mu_lb):.0f}x; half of that {kel(mu_lb) / 2:.0f}x")
    else:
        print(f"   the mean is not distinguishable from zero at 95% (lower bound {1e4 * mu_lb:.2f} bp/day): the P&L alone "
              f"justifies no leverage")
    print("   compare with Lmax above: when Kelly is far higher, leverage is limited by the venues and the tails, "
          "not by the volatility of the P&L.")
    _save(a, "size", Z)
    return 0


# ── selftest ───────────────────────────────────────────────────────────────────────────────────────────────────
def _write_synth(root: Path, base: str, ven: str, grid: pd.DatetimeIndex, px: np.ndarray, rate_8h: float) -> None:
    d = root / ven
    d.mkdir(parents=True, exist_ok=True)
    ts = (grid - pd.Timestamp("1970-01-01")) // pd.Timedelta(milliseconds=1)
    pd.DataFrame({"ts": ts, "close": px, "vol": 1e6}).to_csv(d / f"{base}_perp1h.csv.gz", index=False)
    fgrid = grid[::8]
    fts = (fgrid - pd.Timestamp("1970-01-01")) // pd.Timedelta(milliseconds=1)
    pd.DataFrame({"ts": fts, "rate": rate_8h}).to_csv(d / f"{base}_funding.csv.gz", index=False)


def cmd_selftest(a) -> int:
    import tempfile
    oks = []
    T = 24 * 120
    grid = pd.date_range("2025-01-01", periods=T, freq="h")
    ns = argparse.Namespace(lagger="lag", leader="lead", symbols="", since="", until="")

    # 1) funding only: lagger pays shorts 1 bp per 8 h, prices flat -> 3 bp a day, 10.95% a year on notional
    root = Path(tempfile.mkdtemp(prefix="carryrisk_"))
    flat = np.full(T, 100.0)
    for b in ("AAA", "BBB"):
        _write_synth(root, b, "lag", grid, flat, 1e-4)
        _write_synth(root, b, "lead", grid, flat, 0.0)
    ns.data = str(root)
    B = load_book(ns)
    R = pair_returns(B)
    d = _daily(_book_hourly(R["net"], R["a2"]), B["grid"])
    ann = 100 * d.iloc[1:-1].mean() * 365
    oks.append((f"funding only: 1 bp per 8 h -> {ann:.2f}%/yr on notional (expect 10.95)", abs(ann - 10.95) < 1e-6))

    # 2) a 25% spike that reverts the next hour liquidates the lagger's short account at 5x (room 19%) but not at 2x
    #    (room 49%); at 5x the long left naked gives the spike back: the book loses the lagger's collateral, half the
    #    capital. Closed at the spike's own close instead, the long keeps the spike and the book ends up ahead.
    root2 = Path(tempfile.mkdtemp(prefix="carryrisk_"))
    jump = np.where(np.arange(T) == 500, 125.0, 100.0)
    _write_synth(root2, "AAA", "lag", grid, jump, 0.0)
    _write_synth(root2, "AAA", "lead", grid, jump, 0.0)
    ns.data = str(root2)
    B2 = load_book(ns)
    r5 = run_margin(B2, 5, 24, 2, 0.01, 0.01, 0.0, 0.0, 0.0)
    r2 = run_margin(B2, 2, 24, 2, 0.01, 0.01, 0.0, 0.0, 0.0)
    r0 = run_margin(B2, 5, 24, 2, 0.01, 0.01, 0.0, 0.0, 0.0, naked_h=0)
    rc = run_margin(B2, 5, 24, 2, 0.01, 0.01, 0.0, 0.0, 0.0, cross=True)
    rc8 = run_margin(B2, 8, 24, 2, 0.01, 0.01, 0.0, 0.0, 0.0, cross=True)
    oks.append((f"same spike on both venues, one pooled account: liquidations at 5x {rc['liq_pooled']}, at 8x "
                f"{rc8['liq_pooled']} (expect 0, 0: the legs offset)", rc["liq_pooled"] == 0 and rc8["liq_pooled"] == 0))
    oks.append((f"25% one-hour spike: liquidations at 5x {r5['liq_lag']}, at 2x {r2['liq_lag']} (expect 1, 0)",
                r5["liq_lag"] == 1 and r2["liq_lag"] == 0 and r5["liq_lead"] == 0))
    e5, e2, e0 = (100 * (r["_eq"].iloc[-1] / r["_eq"].iloc[0] - 1) for r in (r5, r2, r0))
    oks.append((f"   book after the spike: 5x, long closed an hour later {e5:+.1f}%; 2x {e2:+.1f}%; 5x, long closed "
                f"at the spike {e0:+.1f}% (expect -50, 0, +12.5)", abs(e5 + 50) < 1e-6 and abs(e2) < 1e-6
                and abs(e0 - 12.5) < 1e-6))

    # 3) a 25% rally spread over 72 h: no rebalancing -> liquidated; daily rebalancing with 2 h transfers -> survives
    root3 = Path(tempfile.mkdtemp(prefix="carryrisk_"))
    ramp = np.where(np.arange(T) < 500, 100.0, np.where(np.arange(T) < 572, 100 * 1.25 ** ((np.arange(T) - 500) / 72),
                                                       125.0))
    _write_synth(root3, "AAA", "lag", grid, ramp, 0.0)
    _write_synth(root3, "AAA", "lead", grid, ramp, 0.0)
    ns.data = str(root3)
    B3 = load_book(ns)
    never = run_margin(B3, 5, 10 ** 9, 2, 0.01, 0.01, 0.0, 0.0, 0.0, reentry_h=10 ** 9)
    daily = run_margin(B3, 5, 24, 2, 0.01, 0.01, 0.0, 0.0, 0.0)
    trig = run_margin(B3, 5, 10 ** 9, 2, 0.01, 0.01, 0.0, 3.0, 0.0, reentry_h=10 ** 9)
    oks.append((f"slow 25% rally at 5x: liquidations with no rebalancing {never['liq_lag']}, daily rebalancing "
                f"{daily['liq_lag']}, emergency top-up only {trig['liq_lag']} (expect 1, 0, 0)",
                never["liq_lag"] == 1 and daily["liq_lag"] == 0 and trig["liq_lag"] == 0))

    # 4) a 3% gap shock against the position that fully reverses 10 days later: holding loses nothing,
    #    a 2% stop locks in the loss and the regret shows it
    root4 = Path(tempfile.mkdtemp(prefix="carryrisk_"))
    t = np.arange(T)
    pg = np.where((t >= 1000) & (t < 1240), 103.0, 100.0)
    _write_synth(root4, "AAA", "lag", grid, pg, 0.0)
    _write_synth(root4, "AAA", "lead", grid, flat, 0.0)
    ns.data = str(root4)
    B4 = load_book(ns)
    R4 = pair_returns(B4)
    rule = {"stop": 0.0, "dlv": False, "tstop": 0, "cool": 24 * 14, "maxcool": 24 * 30}
    hold = run_exits(B4, R4, rule, 0.0, 24 * 14)
    stp = run_exits(B4, R4, dict(rule, stop=0.02), 0.0, 24 * 14)
    hold_tot = 100 * hold["_daily"].sum()
    stop_tot = 100 * stp["_daily"].sum()
    oks.append((f"gap shock -3% that reverses: hold {hold_tot:+.2f}%, stop at 2% {stop_tot:+.2f}%, regret "
                f"{stp['regret%']:+.2f}% (expect about -0.1, -3.0, +2.9)",
                abs(hold_tot) < 0.15 and stop_tot < -2.9 and stp["regret%"] > 2.8))
    re7 = run_exits(B4, R4, dict(rule, stop=0.02, cool=24 * 7), 0.0, 24 * 14)
    oks.append((f"   with a 7-day wait it re-enters before the gap closes and wins it back: {100 * re7['_daily'].sum():+.2f}%",
                abs(100 * re7["_daily"].sum() - hold_tot) < 0.05))

    # 4b) a pair that has earned 5% in funding, then loses 3% on its gap: a 2% stop from entry stays silent, a 2%
    #     breaker from the pair's peak fires
    root5 = Path(tempfile.mkdtemp(prefix="carryrisk_"))
    pg5 = np.where(t >= 2000, 103.0, 100.0)
    _write_synth(root5, "AAA", "lag", grid, pg5, 2e-3)
    _write_synth(root5, "AAA", "lead", grid, flat, 0.0)
    ns.data = str(root5)
    B5 = load_book(ns)
    R5 = pair_returns(B5)
    fe = run_exits(B5, R5, dict(rule, stop=0.02), 0.0, 24 * 14)
    fp = run_exits(B5, R5, dict(rule, stop=0.02, trail=True), 0.0, 24 * 14)
    n_fe = round(fe["stops/pair-yr"] * R5["a2"][:, 0].sum() / 8760)
    n_fp = round(fp["stops/pair-yr"] * R5["a2"][:, 0].sum() / 8760)
    oks.append((f"after +5% of funding, a 3% gap loss: stops from entry {n_fe}, breaker from peak {n_fp} (expect 0, 1)",
                n_fe == 0 and n_fp == 1))

    # 5) ADL: a -10% hour followed by another -5% hour -> the naked long loses 5% over the next hour
    P = np.full(200, 100.0)
    P[100:] = 90.0
    P[101:] = 85.5
    L = adl_losses(P, 0.99, [1])[1]
    oks.append((f"ADL continuation: max loss over 1 h after the cascade {100 * L.max():.2f}% (expect 5.00)",
                abs(L.max() - 0.05) < 1e-9))

    # 6) forward extremes: a rally of 20% within the next 3 hours is seen from the hour before it starts
    p6 = np.array([100, 100, 110, 120, 105, 100], float)
    fx = _fwd_extreme(p6, 3, up=True)
    oks.append((f"forward max over 3 h from hour 1: {100 * fx[1]:.1f}% (expect 20.0)", abs(fx[1] - 0.2) < 1e-12))

    for s, ok in oks:
        print(f"  {'PASS' if ok else 'FAIL'}  {s}")
    print("ALL PASS" if all(ok for _, ok in oks) else "SOME FAILED")
    return 0 if all(ok for _, ok in oks) else 1


# ── cli ────────────────────────────────────────────────────────────────────────────────────────────────────────
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("book", "margin", "stress", "exits", "size", "selftest"):
        p = sub.add_parser(name)
        p.add_argument("--data", default="~/hma_data/fundspread")
        p.add_argument("--lagger", default="htx", help="venue holding the shorts")
        p.add_argument("--leader", default="binance", help="venue holding the longs")
        p.add_argument("--symbols", default="", help="base assets; default: every one with files on both venues")
        p.add_argument("--since", default="")
        p.add_argument("--until", default="")
        p.add_argument("--out", default="~/hma_data/carryrisk", help="where the tables are saved as csv ('' = no)")
        p.add_argument("--mmr-pct", type=float, default=1.0, help="maintenance margin, %% of notional")
        p.add_argument("--liq-fee-pct", type=float, default=1.0, help="liquidation fee, %% of liquidated notional")
        p.add_argument("--cost-bp", type=float, default=3.0, help="trading cost per side per leg, bp")
        p.add_argument("--lev", default="2,3,5,8", help="leverage per leg")
        p.add_argument("--rebalance-h", default="8,24,168", help="margin: hours between evening out the venues' "
                                                                  "equity (a transfer, no trading)")
        p.add_argument("--resize-h", type=int, default=720, help="margin: hours between resetting positions to target")
        p.add_argument("--cross", action="store_true", help="margin: both legs in one pooled margin account")
        p.add_argument("--split-lagger", default="0.5", help="margin: share(s) of equity kept on the lagger, e.g. 0.5,0.33")
        p.add_argument("--band", type=float, default=0.25, help="margin: resize sooner when notional drifts this far "
                                                                "above target")
        p.add_argument("--delay-h", default="2,12", help="margin: hours a transfer takes to arrive")
        p.add_argument("--trigger", default="0,3", help="margin: emergency top-up below this x maintenance (0 = off)")
        p.add_argument("--wick-pct", type=float, default=0.0, help="margin: extra adverse move inside every hour, %%")
        p.add_argument("--reentry-h", type=int, default=24, help="margin: hours after a liquidation before re-entry")
        p.add_argument("--naked-h", type=int, default=1, help="margin: hours until the leg a liquidation leaves unhedged "
                                                              "is closed (0 = same hourly close, 1 = next)")
        p.add_argument("--focus-lev", type=float, default=5.0)
        p.add_argument("--focus-rebalance-h", type=int, default=24)
        p.add_argument("--focus-delay-h", type=int, default=12)
        p.add_argument("--focus-trigger", type=float, default=0.0)
        p.add_argument("--cascade-q", type=float, default=0.999, help="stress: a cascade hour is above this quantile")
        p.add_argument("--stops", default="1,2,4", help="exits: stop levels, %% of notional")
        p.add_argument("--time-stops", default="30,60", help="exits: days under water")
        p.add_argument("--trails", default="4,6,8,10", help="exits: breaker on drawdown from the pair's own peak, %% of "
                                                           "notional ('' = off)")
        p.add_argument("--cool-d", type=int, default=7)
        p.add_argument("--max-cool-d", type=int, default=30)
        p.add_argument("--regret-d", type=int, default=14)
        p.add_argument("--split", default="", help="exits: date splitting the halves (default: middle)")
        p.add_argument("--horizons-h", default="8,24,72", help="size: top-up horizons, hours")
        p.add_argument("--tail-q", type=float, default=0.999, help="size: quantile of the adverse move")
    a = ap.parse_args()
    if a.out in ("", "none"):
        a.out = ""
    return {"book": cmd_book, "margin": cmd_margin, "stress": cmd_stress, "exits": cmd_exits, "size": cmd_size,
            "selftest": cmd_selftest}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
