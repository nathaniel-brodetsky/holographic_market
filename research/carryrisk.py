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
  capacity  the book in dollars: each pair's own rate times the position it can hold (a share of the lagger's daily
            traded value, or of its open interest once `universe` has run); capital needed at 3x and 10x pooled
  universe  (network) every USDT perp listed on both HTX and Binance right now: 24 h turnover, open interest, HTX book
            depth, current rates, which are missing from your data (with the download line); and every Binance USDC
            perp with a USDT twin (open interest, rates)
  fetch     (network) Binance USDT and USDC perps: hourly closes and funding into <data>/binance and
            <data>/binanceusdc, so `--lagger binanceusdc --leader binance` runs the same lab on one venue;
            --venue hyperliquid: Hyperliquid funding (from 2025) and the latest 5,000 hourly closes, plus the Binance
            USDT twins, for `--lagger hyperliquid --leader binance`
  spread    funding alone, short the lagger / long the leader, over the whole funding history: by pair and year
            (needs no prices, so it reaches further back than `book` where a venue keeps few candles)
  book/margin --rotate 90,7,0.25: the same rotation inside the price book (gap, costs, margin, liquidations)
  margin --capital-musd 0.5,1,5,20: the book at each dollar size, every trade paying a square-root impact on its own
            venue (--impact Y); --weights fill fills the pairs best first up to a share of their traded value
            (--fill-days), so a small book holds only the best pairs and a big one goes down the ranking
  rotate    funding only, out of sample: every few days hold just the pairs with the best recent spread; gain over
            holding every pair, after switching costs, chosen on the first half and reported on the second;
            --lagger htx,hyperliquid ranks the pairs of both venues together
  proxy     Hyperliquid hourly closes before its 1 h candles start, rebuilt from the leader's hourly closes and the
            basis in Hyperliquid's 4 h candles, into <data>/hlx (with a check against the real 1 h closes), so
            `--lagger hlx` replays margin and stress through 2025
  selftest  synthetic data with known answers

  python research/carryrisk.py selftest
  python research/carryrisk.py book
  python research/carryrisk.py margin                       # --lev 2,3,5,8 --rebalance-h 8,24,168 --delay-h 2,12
  python research/carryrisk.py margin --wick-pct 3          # same, with a 3% adverse wick inside every hour
  python research/carryrisk.py margin --naked-h 0           # the unhedged leg closed at the same hourly close
  python research/carryrisk.py margin --lagger hlx --rotate 30,14,1 --weights fill --capital-musd 0.5,2,10,50
  python research/carryrisk.py stress --lev 2,3,5
  python research/carryrisk.py exits --cost-bp 3
  python research/carryrisk.py size --horizons-h 8,24,72
  python research/carryrisk.py universe                     # needs the exchanges' public APIs; writes universe.csv
  python research/carryrisk.py capacity --hold-days 0.1,0.25,0.5,1 --oi-share 0.05,0.1,0.2
  python research/carryrisk.py fetch --symbols TIA,ENA      # default: every Binance USDC perp with a USDT twin
  python research/carryrisk.py book --lagger binanceusdc --leader binance
  python research/carryrisk.py fetch --venue hyperliquid    # top 30 by open interest (--hl-top), or --symbols
  python research/carryrisk.py spread --lagger hyperliquid --leader binance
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


def _bases(root: Path, lagger: str, leader: str, symbols: str, exclude: str = "") -> list[str]:
    drop = {x.strip().upper() for x in exclude.split(",") if x.strip()}
    if symbols:
        return [x.strip() for x in symbols.split(",") if x.strip() and x.strip().upper() not in drop]
    have = lambda v: {p.name.split("_perp1h")[0] for p in (root / v).glob("*_perp1h.csv.gz")}   # noqa: E731
    return sorted((have(lagger) & have(leader)) - drop)


def load_book(a) -> dict:
    """Arrays [hours, pairs]: closes on both venues (gaps up to 2 h filled), funding paid per bar (bp), and whether both
    legs have a real print in the bar."""
    root = Path(a.data).expanduser()
    bases = _bases(root, a.lagger, a.leader, a.symbols, getattr(a, "exclude", ""))
    raw = {}
    for b in bases:
        pG = _read(root / a.lagger / f"{b}_perp1h.csv.gz", "close")
        pL = _read(root / a.leader / f"{b}_perp1h.csv.gz", "close")
        if len(pG) < 24 * 30 or len(pL) < 24 * 30:
            continue
        pG = pG.groupby(pG.index.floor("h")).last()
        pL = pL.groupby(pL.index.floor("h")).last()
        vG = _read(root / a.lagger / f"{b}_perp1h.csv.gz", "vol")
        vG = (vG.groupby(vG.index.floor("h")).sum() * pG).dropna() if len(vG) else pd.Series(dtype=float)
        vL = _read(root / a.leader / f"{b}_perp1h.csv.gz", "vol")
        vL = (vL.groupby(vL.index.floor("h")).sum() * pL).dropna() if len(vL) else pd.Series(dtype=float)
        raw[b] = (pG, pL, _read(root / a.lagger / f"{b}_funding.csv.gz", "rate"),
                  _read(root / a.leader / f"{b}_funding.csv.gz", "rate"), vG, vL)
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
    VG = np.zeros((T, n))
    VL = np.zeros((T, n))
    act = np.zeros((T, n), bool)
    names = list(raw)
    for i, b in enumerate(names):
        pG, pL, fG, fL, vG, vL = raw[b]
        VG[:, i] = vG.reindex(grid).fillna(0.0).to_numpy() if len(vG) else 0.0
        VL[:, i] = vL.reindex(grid).fillna(0.0).to_numpy() if len(vL) else 0.0
        g, l_ = pG.reindex(grid), pL.reindex(grid)
        act[:, i] = g.notna().to_numpy() & l_.notna().to_numpy()
        PG[:, i] = g.ffill(limit=2).to_numpy()
        PL[:, i] = l_.ffill(limit=2).to_numpy()
        payG[:, i] = _paid(fG, grid)
        payL[:, i] = _paid(fL, grid)
    act &= np.isfinite(PG) & np.isfinite(PL)
    return {"grid": grid, "names": names, "PG": PG, "PL": PL, "payG": payG, "payL": payL, "act": act, "VG": VG,
            "VL": VL, "lagger": a.lagger, "leader": a.leader}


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


# ── rotation inside the price book: hold the pairs with the best recent funding spread ───────────────────────────
def pick_with_buffer(ranked: list, score: dict, k: int, k_keep: int, prev: set) -> list:
    """The best k by score (positive only); a pair already held stays while it ranks within the best k_keep, so a pair
    that slips a few places is not swapped out (fewer trades). ranked: best first."""
    keepers = [c for c in ranked[:max(k_keep, k)] if c in prev and score[c] > 0]
    out = list(keepers)
    for c in ranked:
        if len(out) >= max(k, len(keepers)):
            break
        if c not in out and score[c] > 0:
            out.append(c)
    return out


def rotation_mask(B: dict, R: dict, lookback_d: int, hold_d: int, top: float, min_cover: float = 0.8,
                  keep: float = 0.0):
    """Every hold_d days rank the pairs by their funding spread over the previous lookback_d days (past hours only;
    a pair needs both venues trading in min_cover of them and at the ranking hour) and hold the best `top` share with a
    positive spread until the next ranking. Returns the mask [hours, pairs], the first hour held, pairs held per
    ranking."""
    T, n = B["act"].shape
    LB, HD = 24 * lookback_d, 24 * hold_d
    cf = np.vstack([np.zeros((1, n)), np.cumsum(R["fund"], axis=0)])
    ca = np.vstack([np.zeros((1, n)), np.cumsum(R["a2"].astype(float), axis=0)])
    mask = np.zeros((T, n), bool)
    held, first, t, prev = [], T, LB, set()
    while t < T:
        sc = cf[t] - cf[t - LB]
        ok = np.where(((ca[t] - ca[t - LB]) / LB >= min_cover) & B["act"][t])[0]
        if len(ok):
            k = max(1, int(round(top * len(ok))))
            ranked = [int(i) for i in ok[np.argsort(-sc[ok], kind="stable")]]
            pick = pick_with_buffer(ranked, {i: sc[i] for i in ranked}, k, int(round(keep * len(ok))), prev)
            prev = set(pick)
            mask[t:t + HD, pick] = True
            held.append(len(pick))
            if len(pick) and first == T:
                first = t
        t += HD
    return mask, first, held


def rotation_scores(B: dict, R: dict, lookback_d: int, hold_d: int) -> np.ndarray:
    """Each pair's funding spread over the previous lookback_d days, read at every ranking hour (the schedule of
    rotation_mask) and kept until the next ranking: the order in which `--weights fill` fills the book. -inf before the
    first ranking."""
    T, n = B["act"].shape
    LB, HD = 24 * lookback_d, 24 * hold_d
    cf = np.vstack([np.zeros((1, n)), np.cumsum(R["fund"], axis=0)])
    SC = np.full((T, n), -np.inf)
    for t in range(LB, T, HD):
        SC[t:t + HD] = cf[t] - cf[t - LB]
    return SC


def size_inputs(B: dict, cap_days: float, win_h: int = 720) -> dict:
    """Past-only inputs for trading at a dollar size, [hours, pairs]: daily volatility of the pair (std of the lagger's
    hourly returns over the previous win_h hours x sqrt 24; where unknown, that hour's median over the pairs), the
    average daily traded value on each venue over the previous win_h hours ($), and the capacity of a pair: cap_days
    of the thinner venue's daily traded value ($ of notional per leg; 0 = no volume data, not held by the fill)."""
    T, n = B["act"].shape
    R = pair_returns(B)
    rG = pd.DataFrame(np.where(R["a2"], R["rG"], np.nan))
    sig = (rG.rolling(win_h, min_periods=win_h // 3).std().shift(1) * np.sqrt(24)).to_numpy()
    med = pd.DataFrame(sig).median(axis=1, skipna=True)            # NaN where no pair has a value yet
    med = med.ffill().fillna(0.04).to_numpy()
    sig = np.where(np.isfinite(sig), sig, med[:, None])

    def daily(V):
        cs = np.vstack([np.zeros((1, n)), np.cumsum(np.nan_to_num(V), axis=0)])
        idx = np.arange(T)
        span = np.minimum(idx, win_h)
        out = (cs[idx] - cs[idx - span]) / np.maximum(span, 1)[:, None] * 24
        out[span < 24] = 0.0
        return out
    VGd, VLd = daily(B["VG"]), daily(B.get("VL", np.zeros((T, n))))
    thin = np.where(VLd > 0, np.minimum(VGd, VLd), VGd)
    return {"SIG": sig, "VGd": VGd, "VLd": VLd, "THIN": thin, "CAP": cap_days * thin}


def _apply_rotate(a, B: dict):
    """--rotate LOOKBACK_D,HOLD_D,TOP: the rotated book and the every-pair book over the same hours (or None)."""
    if not getattr(a, "rotate", ""):
        return B, None, None
    v = a.rotate.split(",")
    lb, hd, tp = int(v[0]), int(v[1]), float(v[2])
    kp = float(v[3]) if len(v) > 3 else 0.0
    R0 = pair_returns(B)
    mask, first, held = rotation_mask(B, R0, lb, hd, tp, keep=kp)
    if first >= len(B["grid"]):
        raise SystemExit("rotate: not enough history for the lookback")
    B = dict(B, SC=rotation_scores(B, R0, lb, hd))
    cut = {k: (v[first:] if isinstance(v, np.ndarray) else v) for k, v in B.items()}
    cut["grid"] = B["grid"][first:]
    rot = dict(cut, act=cut["act"] & mask[first:])
    info = {"lb": lb, "hd": hd, "top": tp, "held": float(np.mean(held)) if held else 0.0, "from": B["grid"][first]}
    print(f"ROTATED  every {hd} d hold the best {tp:g} of the pairs by funding spread over the last {lb} d (past data "
          f"only){f'; a held pair stays while in the best {kp:g}' if kp > tp else ''}; {info['held']:.1f} of "
          f"{len(B['names'])} pairs held on average; from {info['from']:%Y-%m-%d}. A pair that leaves is closed at that "
          f"hour, one that enters opens at the same hour.")
    return rot, cut, info


# ── book ───────────────────────────────────────────────────────────────────────────────────────────────────────
def cmd_book(a) -> int:
    _fmt()
    B, every, info = _apply_rotate(a, load_book(a))
    R = pair_returns(B)
    if info is not None:
        Re = pair_returns(every)
        ev = _stats(_daily(_book_hourly(Re["net"], Re["a2"]), every["grid"]))
        rt = _stats(_daily(_book_hourly(R["net"], R["a2"]), B["grid"]))
        print(f"   same hours, net % a year on notional: rotated {rt.get('%/yr', np.nan):.2f}, every pair "
              f"{ev.get('%/yr', np.nan):.2f} (before trading costs; `margin --rotate` charges them)")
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
        v = c[np.triu_indices_from(c, 1)]
        v = v[np.isfinite(v)]
        return float(v.mean()) if len(v) else np.nan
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
def _tcost(cost, Y, K, sig, vol, x):
    """One trade of x (notional, in units of the starting capital): the fixed cost per side plus the square-root
    impact Y x daily volatility x sqrt(trade $ / daily traded value $) of a book of K dollars (K = 0: no impact).
    Returns (cost, of which impact), in units of the starting capital."""
    if x <= 0.0:
        return 0.0, 0.0
    imp = 0.0
    if Y > 0.0 and K > 0.0 and vol > 0.0 and sig == sig:
        imp = Y * sig * np.sqrt(K * x / vol)
    return (cost + imp) * x, imp * x


@njit(cache=True)
def _replay(PG, PL, payG, payL, act, lev, R, D, mmr, fee, cost, trig, wick, t0, reentry_h, naked_h, RZ, band, split,
            cross, W, wcap, LEV, K, Y, SIG, VGd, VLd, CAP, SC, fill, yG, yL, cG, cL):
    """Hour-by-hour replay of the static book on two cross-margin accounts (lagger G: shorts, leader L: longs).
    Every R hours equity is moved so the lagger holds `split` of it and the leader the rest (no trading); a transfer leaves at once and arrives D hours
    later. Positions are reset to lev x equity/2 per venue, equal notional per trading pair, every RZ hours, or sooner
    when either venue's notional has drifted above lev x (1 + band) x equity/2. trig > 0: when an account's
    equity falls below trig x maintenance, the other venue sends half the difference at once (arrives after D).
    LEV [hours]: the leverage applied at a reset in that hour (constant, or scaled by recent volatility).
    W [hours, pairs]: raw weight of each pair at a reset (notional split in proportion among the trading pairs); wcap > 0
    caps one pair's share of the book (what a capped pair cannot take is spread over the others, or left uninvested).
    cross = 1: both legs sit in one margin account (a prime broker or a unified account margining both venues): no
    transfers, and the book is liquidated only when the pooled equity falls below maintenance on both legs.
    K: the starting capital in dollars; with Y > 0 every trade also pays the square-root impact on its own venue
    (SIG daily volatility, VGd / VLd daily traded value in $). fill = 1: at a reset the pairs are filled best first by
    SC, each up to wcap of the target notional and CAP dollars, until the target is used (what no pair can take stays
    in cash). yG, yL: the collateral's own yield a year on each venue (paid hourly on that account's positive equity;
    money in transit earns nothing; pooled: on the pooled equity at split x yG + (1 - split) x yL); cG, cL: its
    collateral value ratio there (margin counts cG x equity).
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
    fsum = 0.0                                                # funding, price P&L and trading costs, each over the
    psum = 0.0                                                # equity at the start of the hour, summed over hours
    csum = 0.0
    isum = 0.0                                                # of which square-root impact
    ysum = 0.0                                                # the collateral's own yield
    inv_acc = 0.0                                             # notional / target, and pairs held, summed over hours
    np_acc = 0.0
    nh = 0
    naked = 0
    naked_t = 0
    flat_t = -1
    dead = False
    for t in range(T):
        e0 = EG + EL + pG + pL
        inv0 = 1.0 / e0 if e0 > 1e-12 else 0.0
        fc = 0.0
        pc = 0.0
        for i in range(n):                                   # mark to market and funding on held legs
            g = PG[t, i]
            l_ = PL[t, i]
            if uG[i] != 0.0 and g == g:
                if lastG[i] == lastG[i]:
                    pc += uG[i] * (g - lastG[i])
                    EG += uG[i] * (g - lastG[i])
                fc += -uG[i] * g * payG[t, i] * 1e-4
                EG += -uG[i] * g * payG[t, i] * 1e-4
            if uL[i] != 0.0 and l_ == l_:
                if lastL[i] == lastL[i]:
                    pc += uL[i] * (l_ - lastL[i])
                    EL += uL[i] * (l_ - lastL[i])
                fc -= uL[i] * l_ * payL[t, i] * 1e-4
                EL -= uL[i] * l_ * payL[t, i] * 1e-4
            if g == g:
                lastG[i] = g
            if l_ == l_:
                lastL[i] = l_
        fsum += fc * inv0
        psum += pc * inv0
        if t >= t0 and (yG != 0.0 or yL != 0.0):              # the collateral earns its own yield
            if cross == 1:                                    # one pooled account: one equity, blended rate
                yc = max(EG + EL, 0.0) * (yG * split + yL * (1.0 - split)) / 8760.0
                EG += yc * split
                EL += yc * (1.0 - split)
            else:
                yc = max(EG, 0.0) * yG / 8760.0 + max(EL, 0.0) * yL / 8760.0
                EG += max(EG, 0.0) * yG / 8760.0
                EL += max(EL, 0.0) * yL / 8760.0
            ysum += yc * inv0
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
                    c, ci = _tcost(cost, Y, K, SIG[t, i], VLd[t, i], abs(uL[i]) * lastL[i])
                    EL -= c
                    paid += c
                    csum += c * inv0
                    isum += ci * inv0
                    uL[i] = 0.0
                if naked == 2 and uG[i] != 0.0:
                    c, ci = _tcost(cost, Y, K, SIG[t, i], VGd[t, i], abs(uG[i]) * lastG[i])
                    EG -= c
                    paid += c
                    csum += c * inv0
                    isum += ci * inv0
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
                cg, cig = _tcost(cost, Y, K, SIG[t, i], VGd[t, i], abs(uG[i]) * lastG[i])
                cl, cil = _tcost(cost, Y, K, SIG[t, i], VLd[t, i], abs(uL[i]) * lastL[i])
                EG -= cg
                EL -= cl
                paid += cg + cl
                csum += (cg + cl) * inv0
                isum += (cig + cil) * inv0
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
            r = (cG * EG + cL * EL - wick * NN) / NN
            if r < rG_min:
                rG_min = r
                rL_min = r
                tG_min = t
                tL_min = t
            if cG * EG + cL * EL - wick * NN < mmr * NN:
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
            r = (cG * EG - wick * NG) / NG
            if r < rG_min:
                rG_min = r
                tG_min = t
            if cG * EG - wick * NG < mmr * NG:
                liqG = True
        if cross == 0 and NL > 0.0:
            r = (cL * EL - wick * NL) / NL
            if r < rL_min:
                rL_min = r
                tL_min = t
            if cL * EL - wick * NL < mmr * NL:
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
                    c, ci = _tcost(cost, Y, K, SIG[t, i], VLd[t, i], abs(uL[i]) * lastL[i])
                    EL -= c
                    paid += c
                    csum += c * inv0
                    isum += ci * inv0
                    uL[i] = 0.0
                if naked == 2 and uG[i] != 0.0:
                    c, ci = _tcost(cost, Y, K, SIG[t, i], VGd[t, i], abs(uG[i]) * lastG[i])
                    EG -= c
                    paid += c
                    csum += c * inv0
                    isum += ci * inv0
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
            cap_n = LEV[t] * (1.0 + band) * tot / 2.0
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
            sw = 0.0
            for i in range(n):
                if act[t, i] and W[t, i] > 0.0 and (fill == 0 or SC[t, i] > 0.0):
                    k += 1
                    sw += W[t, i]
            wn = np.zeros(n)
            if k > 0 and fill == 1:                           # best first, each up to wcap and its capacity
                nusd = K * LEV[t] * tot / 2.0
                rem = 1.0
                order = np.argsort(-SC[t])
                for j in range(n):
                    i = order[j]
                    if rem <= 1e-12:
                        break
                    if not (act[t, i] and W[t, i] > 0.0 and SC[t, i] > 0.0):
                        continue
                    s = rem
                    if wcap > 0.0 and s > wcap:
                        s = wcap
                    if nusd > 0.0:
                        s = min(s, max(CAP[t, i], 0.0) / nusd)
                    wn[i] = s
                    rem -= s
                k = 0
                for i in range(n):
                    if wn[i] > 0.0:
                        k += 1
            elif k > 0:
                for i in range(n):
                    if act[t, i] and W[t, i] > 0.0:
                        wn[i] = W[t, i] / sw
            if k > 0:
                if wcap > 0.0 and fill == 0:
                    for _ in range(60):
                        exc = 0.0
                        free = 0.0
                        for i in range(n):
                            if wn[i] > wcap:
                                exc += wn[i] - wcap
                                wn[i] = wcap
                            elif 0.0 < wn[i] < wcap:
                                free += wn[i]
                        if exc <= 1e-12 or free <= 0.0:
                            break
                        for i in range(n):
                            if 0.0 < wn[i] < wcap:
                                wn[i] += exc * wn[i] / free
                for i in range(n):
                    tgtG = -LEV[t] * tot / 2.0 * wn[i] / lastG[i] if wn[i] > 0.0 else 0.0
                    tgtL = LEV[t] * tot / 2.0 * wn[i] / lastL[i] if wn[i] > 0.0 else 0.0
                    if act[t, i] or uG[i] != 0.0:
                        c, ci = _tcost(cost, Y, K, SIG[t, i], VGd[t, i], abs(tgtG - uG[i]) * lastG[i])
                        EG -= c
                        paid += c
                        csum += c * inv0
                        isum += ci * inv0
                        uG[i] = tgtG
                    if act[t, i] or uL[i] != 0.0:
                        c, ci = _tcost(cost, Y, K, SIG[t, i], VLd[t, i], abs(tgtL - uL[i]) * lastL[i])
                        EL -= c
                        paid += c
                        csum += c * inv0
                        isum += ci * inv0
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
        if t >= t0 and eq[t] > 1e-12:
            ng = 0.0
            npos = 0
            for i in range(n):
                if uG[i] != 0.0:
                    ng += abs(uG[i]) * lastG[i]
                    npos += 1
            inv_acc += ng / (LEV[t] * eq[t] / 2.0)
            np_acc += npos
            nh += 1
    nh = max(nh, 1)
    return (eq, rG_min, rL_min, ev_t[:nev], ev_v[:nev], paid, tG_min, tL_min, fsum, psum, csum, isum, inv_acc / nh,
            np_acc / nh, ysum)


def run_margin(B: dict, lev: float, R: int, D: int, mmr: float, fee: float, cost: float, trig: float, wick: float,
               reentry_h: int = 24, naked_h: int = 1, resize_h: int = 720, band: float = 0.25,
               split: float = 0.5, cross: bool = False, W: np.ndarray | None = None, wcap: float = 0.0,
               LEV: np.ndarray | None = None, K: float = 0.0, Y: float = 0.0, fill: bool = False,
               cyield: tuple = (0.0, 0.0), cratio: tuple = (1.0, 1.0)) -> dict:
    """K: the starting capital in dollars (0 = scale-free, no impact); Y: the square-root impact coefficient; fill: fill
    the pairs best first (by B["SC"]) up to wcap and B["CAP"]. The size inputs come from size_inputs() stored in B."""
    act = B["act"]
    T, n = act.shape
    t0 = int(np.argmax(act.any(axis=1)))
    if W is None:
        W = np.ones(act.shape)
    if LEV is None:
        LEV = np.full(act.shape[0], float(lev))
    if (Y > 0 or fill) and "SIG" not in B:
        raise SystemExit("run_margin: impact or fill needs size_inputs() in the book")
    z = np.zeros((T, n))
    f64 = lambda x: np.ascontiguousarray(x, dtype=np.float64)    # noqa: E731
    SC = B.get("SC", z)
    if fill and "SC" not in B:
        raise SystemExit("--weights fill ranks the pairs by the rotation's score: add --rotate L,H,1")
    out = _replay(B["PG"], B["PL"], B["payG"], B["payL"], act, float(lev), int(R), int(D), mmr, fee, cost, trig, wick,
                  t0, int(reentry_h), int(naked_h), int(resize_h), float(band), float(split), int(bool(cross)), f64(W),
                  float(wcap), f64(LEV), float(K), float(Y), f64(B.get("SIG", z)), f64(B.get("VGd", z)),
                  f64(B.get("VLd", z)), f64(B.get("CAP", z)), f64(np.where(np.isfinite(SC), SC, -1e300)),
                  int(bool(fill)), float(cyield[0]), float(cyield[1]), float(cratio[0]), float(cratio[1]))
    eq, rgm, rlm, et, ev, paid, tgm, tlm, fs, ps, cs, isum, invf, npair, ys = out
    e = pd.Series(eq[t0:], index=B["grid"][t0:])
    yrs = len(e) / 8760
    dd = e / e.cummax() - 1
    g_end = e.iloc[-1] / 1.0                                  # from the starting capital, before the entry costs
    return {"lev_mean": float(np.mean(LEV[t0:])), "liq_" + B["lagger"]: int((ev == 0).sum()),
            "liq_" + B["leader"]: int((ev == 1).sum()),
            "liq_pooled": int((ev == 2).sum()),
            "liq/yr": len(ev) / yrs, "min_margin_" + B["lagger"] + "%": 100 * rgm if rgm < 1e8 else np.nan,
            "min_margin_" + B["leader"] + "%": 100 * rlm if rlm < 1e8 else np.nan,
            "cap%/yr": 100 * (g_end ** (1 / yrs) - 1) if g_end > 0 else -100.0, "maxDD_cap%": 100 * dd.min(),
            "fund_cap%/yr": 100 * fs / yrs, "price_cap%/yr": 100 * ps / yrs,
            "costs_cap%/yr": 100 * cs / yrs, "impact_cap%/yr": 100 * isum / yrs, "yield_cap%/yr": 100 * ys / yrs,
            "invested%": 100 * invf,
            "pairs_held": npair, "_events": [(B["grid"][t], "GLP"[v]) for t, v in zip(et, ev)],
            "_eq": e, "_thin": (B["grid"][tgm], B["grid"][tlm])}


def cap_weights(w: np.ndarray, cap: float) -> np.ndarray:
    """The replay's cap on one pair's share, in plain numpy: the excess goes to the uncapped pairs in proportion."""
    w = w.astype(float).copy()
    if cap <= 0:
        return w
    for _ in range(60):
        over = w > cap
        exc = float((w[over] - cap).sum())
        w[over] = cap
        free = (w > 0) & (w < cap)
        if exc <= 1e-12 or w[free].sum() <= 0:
            break
        w[free] += exc * w[free] / w[free].sum()
    return w


def investable(B: dict, W: np.ndarray | None, wcap: float, resize_h: int, cap_days: float) -> np.ndarray:
    """At every scheduled reset: the largest notional per leg the book can carry while each held pair stays within
    cap_days of its traded value on the lagger (trailing 30 days), given the weights. $M per reset."""
    act = B["act"]
    T, n = act.shape
    t0 = int(np.argmax(act.any(axis=1)))
    cs = np.vstack([np.zeros((1, n)), np.cumsum(np.nan_to_num(B["VG"]), axis=0)])
    out = []
    for t in range(t0, T, max(resize_h, 1)):
        live = act[t] & ((W[t] > 0) if W is not None else True)
        if not live.any():
            continue
        w = np.where(live, W[t] if W is not None else 1.0, 0.0)
        w = cap_weights(w / w.sum(), wcap)
        span = min(t, 720)
        if span < 24:
            continue
        cap = cap_days * (cs[t] - cs[t - span]) / (span / 24)
        ok = (w > 0) & (cap > 0)
        if ok.any():
            out.append(float(np.min(cap[ok] / w[ok])) / 1e6)
    return np.array(out)


def dyn_leverage(bG: np.ndarray, bL: np.ndarray, lev: float, lmin: float, lmax: float, win_h: int = 72,
                 warm_h: int = 720) -> np.ndarray:
    """Leverage per hour = lev x (typical volatility / recent volatility), clipped to [lmin, lmax]. Recent = std of the
    hourly basket return over the previous win_h hours, the worse of the two venues' sides; typical = the median of that
    over all earlier hours (past only). Before warm_h hours of history: lev."""
    T = len(bG)
    sG = pd.Series(bG).rolling(win_h, min_periods=win_h // 2).std().shift(1)
    sL = pd.Series(bL).rolling(win_h, min_periods=win_h // 2).std().shift(1)
    sig = np.fmax(sG.to_numpy(), sL.to_numpy())
    med = pd.Series(sig).expanding(min_periods=warm_h).median().shift(1).to_numpy()
    out = np.full(T, float(lev))
    ok = np.isfinite(sig) & np.isfinite(med) & (sig > 0)
    out[ok] = np.clip(lev * med[ok] / sig[ok], lmin, lmax)
    return out


def margin_weights(a, B: dict) -> np.ndarray | None:
    """--weights equal | volume | sqrtvol: each pair's share at a reset, from its traded value on the lagger over the
    previous 30 days (past data only). fill: no raw weights (the replay fills best first)."""
    if a.weights in ("equal", "fill"):
        return None
    T = len(B["grid"])
    cs = np.vstack([np.zeros((1, B["VG"].shape[1])), np.cumsum(np.nan_to_num(B["VG"]), axis=0)])
    idx = np.arange(T)
    W = cs[idx] - cs[np.maximum(idx - 720, 0)]
    return np.sqrt(np.maximum(W, 0.0)) if a.weights == "sqrtvol" else np.maximum(W, 0.0)


def _collateral(a) -> tuple[tuple, tuple]:
    """--collateral-yield G,L (%% a year) and --collateral-ratio G,L: the lagger's and the leader's collateral."""
    yv = [float(x) / 100 for x in (getattr(a, "collateral_yield", "") or "0,0").split(",")]
    cv = [float(x) for x in (getattr(a, "collateral_ratio", "") or "1,1").split(",")]
    yv, cv = (yv * 2)[:2], (cv * 2)[:2]
    return (yv[0], yv[1]), (cv[0], cv[1])


def _coll_desc(a) -> str:
    (yg, yl), (cg, cl) = _collateral(a)
    if yg == yl == 0 and cg == cl == 1:
        return ""
    return (f"; collateral earns {100 * yg:g}% / {100 * yl:g}% a year and counts {cg:g} / {cl:g} as margin on the "
            f"lagger / leader")


def cap_stats(e: pd.Series) -> dict:
    """Risk of the equity curve on capital, from daily closes: volatility a year, Sharpe (mean / std x sqrt 365, no
    risk-free rate taken off), worst day, worst 30 days and the share of calendar months that ended up."""
    d = e.groupby(e.index.floor("D")).last()
    r = d.pct_change().dropna()
    if len(r) < 30 or r.std() <= 0:
        return {"vol%/yr": np.nan, "sharpe": np.nan, "worst day%": np.nan, "worst 30d%": np.nan, "months up%": np.nan}
    m = d.groupby(d.index.to_period("M")).last()
    mr = m.pct_change().dropna()
    return {"vol%/yr": 100 * r.std() * np.sqrt(365), "sharpe": r.mean() / r.std() * np.sqrt(365),
            "worst day%": 100 * r.min(), "worst 30d%": 100 * (d / d.shift(30) - 1).min(),
            "months up%": 100 * (mr > 0).mean() if len(mr) else np.nan}


def fill_snapshot(B: dict, t: int, K: float, lev: float, wcap: float, cap: np.ndarray) -> pd.DataFrame:
    """The fill at hour t for a book of K dollars at lev (the replay's rule, at the starting capital; cap = each pair's
    limit in $ at that hour): each pair's notional per leg ($), share of the book, and size in days of the thinner
    venue's traded value."""
    nusd = K * lev / 2.0
    sc, act, thin = B["SC"][t], B["act"][t], B["THIN"][t]
    rem, rows = 1.0, []
    for i in np.argsort(-np.where(np.isfinite(sc), sc, -np.inf), kind="stable"):
        if rem <= 1e-12:
            break
        if not (act[i] and np.isfinite(sc[i]) and sc[i] > 0):
            continue
        s = min(rem, wcap if wcap > 0 else 1.0, max(cap[i], 0.0) / nusd if nusd > 0 else 1.0)
        if s <= 0:
            continue
        rem -= s
        rows.append({"pair": B["names"][i], "$M/leg": s * nusd / 1e6, "% of book": 100 * s,
                     "days of volume": s * nusd / thin[i] if thin[i] > 0 else np.nan, "_score": float(sc[i])})
    return pd.DataFrame(rows)


def margin_curve(a, B: dict, W: np.ndarray | None, caps: list[float], info: dict | None = None) -> int:
    """margin --capital-musd: the same book at several dollar sizes, with the square-root impact on every trade."""
    Ys = [float(x) for x in a.impact.split(",") if x.strip()]
    levs = [float(x) for x in a.lev.split(",")]
    sp = float(a.split_lagger.split(",")[0])
    mmr, fee, cost, wick = a.mmr_pct / 100, a.liq_fee_pct / 100, a.cost_bp / 1e4, a.wick_pct / 100
    fill = a.weights == "fill"
    fds = [float(x) for x in a.fill_days.split(",") if x.strip()] if fill else [np.nan]
    held = B["act"]
    S, VGd, VLd = B["SIG"], B["VGd"], B["VLd"]
    mg_, ml_ = held & (VGd > 0), held & (VLd > 0)
    print(f"CURVE  the book at each starting capital: lev {','.join(f'{x:g}' for x in levs)}, even out every "
          f"{a.focus_rebalance_h} h, delay {a.focus_delay_h} h, trigger {a.focus_trigger:g}, split {sp:g}, cost "
          f"{a.cost_bp:g} bp per side, wick {a.wick_pct:g}%{_coll_desc(a)}.\n   Every trade also pays the square-root impact on its "
          f"own venue: Y x the pair's daily volatility x sqrt(trade $ / that venue's daily traded value $), both over "
          f"the previous 30 d.\n   Y = 0: no impact (the scale-free result); 0.5-1 is the range usually measured on "
          f"stocks and futures for orders worked through the day. A model, not a measurement.\n   "
          + (f"FILL: at each ranking the pairs are filled best first by their spread over the lookback, each up to "
             f"{100 * a.max_weight:g}% of the target and `fill days` of the thinner venue's daily traded value; what no "
             f"pair can take stays in cash."
             if fill else f"weights {a.weights}: every held pair gets its share whatever the size (no capacity limit, "
                          f"the impact is the only brake)."))
    if mg_.any():
        print(f"   held pairs, median over the held hours: daily volatility {100 * np.median(S[held]):.1f}%, traded "
              f"{np.median(VGd[mg_]) / 1e6:,.1f} $M a day on {B['lagger']}"
              + (f", {np.median(VLd[ml_]) / 1e6:,.1f} $M on {B['leader']}" if ml_.any() else
                 f"; no volume on {B['leader']} (its leg is costed as if it had the {B['lagger']} volume)"))
    if not ml_.any():
        B = dict(B, VLd=B["VGd"])
    mgk, mlk = f"min_margin_{B['lagger']}%", f"min_margin_{B['leader']}%"
    oip = None
    if fill and a.max_oi > 0:
        up = _universe_path(a, B["lagger"])
        pre = UNIVERSE_FILES.get(B["lagger"], ("", ""))[1]
        if up is None:
            raise SystemExit("--max-oi needs the open interest snapshot: run `universe` first")
        U = pd.read_csv(up).drop_duplicates("base").set_index("base")
        oi_now = U[f"{pre}_oi_musd"] * 1e6
        vnow = B["VGd"][-1]
        r = np.array([oi_now.get(nm, np.nan) / vnow[i] if vnow[i] > 0 else np.nan for i, nm in enumerate(B["names"])],
                     float)                                       # open interest now / traded value now (30-day mean)
        med = float(np.nanmedian(r[r > 0])) if (r > 0).any() else 1.0
        r = np.where(np.isfinite(r) & (r > 0), r, med)
        oip = r[None, :] * B["VGd"]
        print(f"   MAX-OI: each pair also at most {100 * a.max_oi:g}% of its open interest, estimated hour by hour as its "
              f"30-day traded value on {B['lagger']} x (its open interest in {up.name} / that traded value at the last "
              f"hour) (median {med:.2f} days; the median stands in for pairs not in it)")

    def capf(fd):
        c = fd * B["THIN"]
        return np.minimum(c, a.max_oi * oip) if oip is not None else c
    rows, eqs = [], {}
    for fd in fds:
        Bf = dict(B, CAP=capf(fd)) if fill else B
        for L in levs:
            for Y in Ys:
                for K in caps:
                    r = run_margin(Bf, L, a.focus_rebalance_h, a.focus_delay_h, mmr, fee, cost, a.focus_trigger, wick,
                                   a.reentry_h, a.naked_h, a.resize_h, a.band, sp, a.cross, W, a.max_weight, None,
                                   K * 1e6, Y, fill, *_collateral(a))
                    eqs[(L, Y, K, fd if fill else np.nan)] = r["_eq"]
                    rows.append({"lev": L, "impact Y": Y, "capital $M": K, "fill days": fd, "cap%/yr": r["cap%/yr"],
                                 "$M/yr": K * r["cap%/yr"] / 100, **cap_stats(r["_eq"]), "maxDD_cap%": r["maxDD_cap%"],
                                 "min_margin%": np.nanmin([r[mgk], r[mlk]]), "liq": len(r["_events"]),
                                 "invested%": r["invested%"], "pairs held": r["pairs_held"],
                                 "fund_cap%/yr": r["fund_cap%/yr"], "yield_cap%/yr": r["yield_cap%/yr"],
                                 "costs_cap%/yr": r["costs_cap%/yr"], "of which impact": r["impact_cap%/yr"]})
    C = pd.DataFrame(rows).sort_values(["lev", "impact Y", "capital $M", "fill days"])
    if not fill:
        C = C.drop(columns=["fill days"])
    print("\n1. every run (invested% = average notional / target; pairs held = average over the hours; vol, Sharpe and "
          "the worst windows from daily equity on capital, no risk-free rate taken off: cash earns only --collateral-yield)")
    print(C.to_string(index=False))
    keys = ["lev", "impact Y", "capital $M"]
    ok = C[C.liq == 0]
    F = ok.loc[ok.groupby(keys)["cap%/yr"].idxmax()] if len(ok) else ok
    print("\n2. the frontier: at each capital the best run with no liquidation" + (" (the fill limit that earns the "
          "most)" if fill else ""))
    print(F.to_string(index=False) if len(F) else "   every run liquidated")
    print("\n3. how big at each return (largest tested capital still at or above it), and the capital that earns the "
          "most dollars")
    for (L, Y), g in F.groupby(["lev", "impact Y"]):
        parts = []
        for th in (20, 15, 10):
            s = g[g["cap%/yr"] >= th]
            parts.append(f"{th}%+ up to {s['capital $M'].max():,.2f} $M" if len(s) else f"{th}%+ nowhere")
        best = g.loc[g["$M/yr"].idxmax()]
        print(f"   {L:g}x, Y {Y:g}: " + ", ".join(parts) + f"; most dollars {best['$M/yr']:,.2f} $M a year at "
              f"{best['capital $M']:,.2f} $M ({best['cap%/yr']:.1f}%)")
    _save(a, "margin_curve", C.set_index(keys))
    if a.out and len(F):                                       # daily equity of the frontier, for trendlab blend
        cols = {}
        for _, row in F.iterrows():
            L_, Y_, K_ = float(row["lev"]), float(row["impact Y"]), float(row["capital $M"])
            e = eqs.get((L_, Y_, K_, float(row["fill days"]) if fill else np.nan))
            if e is None and not fill:
                e = next((v for (l2, y2, k2, _f), v in eqs.items() if (l2, y2, k2) == (L_, Y_, K_)), None)
            if e is not None:
                cols[f"lev{L_:g}_Y{Y_:g}_cap{K_:g}"] = e.groupby(e.index.floor("D")).last()
        if cols:
            out = Path(a.out).expanduser()
            out.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(cols).to_csv(out / "margin_curve_equity.csv")
            print(f"\n   daily equity of the frontier saved: {out / 'margin_curve_equity.csv'} (columns "
                  f"{', '.join(cols)})")
    if fill and len(F):
        up = _universe_path(a, B["lagger"])
        U = pd.read_csv(up).drop_duplicates("base").set_index("base") if up is not None else None
        pre = UNIVERSE_FILES.get(B["lagger"], ("", ""))[1]
        oi = U[f"{pre}_oi_musd"] if U is not None and f"{pre}_oi_musd" in U.columns else None
        T = len(B["grid"])
        HD = 24 * (info["hd"] if info else 30)
        lb = info["lb"] if info else 30
        rk = list(range(0, T, HD))                                # the ranking hours
        L0, Y0 = F.lev.iloc[0], F["impact Y"].iloc[0]
        print(f"\n4. what the book holds at the latest ranking ({B['grid'][rk[-1]]:%Y-%m-%d}), at {L0:g}x with the "
              f"frontier's fill limit at Y {Y0:g}; open interest = the {B['lagger']} snapshot in "
              f"{up.name if up is not None else '(none: run universe first)'}. A pair above 10% of its open interest "
              f"would push the funding it is paid.")
        prev = None
        for K in caps:
            fr = F[(F.lev == L0) & (F["impact Y"] == Y0) & (F["capital $M"] == K)]
            if not len(fr):
                continue
            fd = float(fr["fill days"].iloc[0])
            S = fill_snapshot(B, rk[-1], K * 1e6, L0, a.max_weight, capf(fd)[rk[-1]])
            if not len(S):
                print(f"   {K:,.2f} $M: nothing held at that hour")
                continue
            S["spread %/yr"] = 100 * S.pop("_score") * 365 / lb
            if oi is not None:
                S["OI $M"] = S.pair.map(oi)
                S["% of OI"] = 100 * S["$M/leg"] / S["OI $M"]
            S = S.sort_values("$M/leg", ascending=False)
            over = int((S["% of OI"].round(1) > 10.0).sum()) if "% of OI" in S else 0
            big = f"; largest {S['% of OI'].max():.1f}% of OI ({S.loc[S['% of OI'].idxmax(), 'pair']}), {over} pairs " \
                  f"above 10%" if "% of OI" in S and S["% of OI"].notna().any() else ""
            print(f"\n   {K:,.2f} $M of capital, fill {fd:g} day: {len(S)} pairs, {S['$M/leg'].sum():,.1f} $M per leg = "
                  f"{S['% of book'].sum():.0f}% invested{big}")
            key = tuple(S.pair) + tuple(S["$M/leg"].round(3))
            print("   (the same holdings as the size above: every pair is at its limit)" if key == prev else
                  S.head(10).to_string(index=False))
            prev = key
        fdm = max(fds)
        cap_all = capf(fdm)
        rows = []
        for t in rk:
            el = B["act"][t] & np.isfinite(B["SC"][t]) & (B["SC"][t] > 0)
            if not el.any():
                rows.append({"ranking": f"{B['grid'][t]:%Y-%m-%d}", "pairs": 0, "capacity $M/leg": 0.0})
                continue
            c = np.where(el, cap_all[t], 0.0)
            spr = 100 * B["SC"][t] * 365 / lb
            top = np.argsort(-c)[:3]
            rows.append({"ranking": f"{B['grid'][t]:%Y-%m-%d}", "pairs": int(el.sum()),
                         "capacity $M/leg": c.sum() / 1e6, f"capital at {L0:g}x $M": c.sum() / 1e6 * 2 / L0,
                         "spread %/yr (by capacity)": float((spr[el] * c[el]).sum() / c[el].sum()) if c.sum() > 0
                         else np.nan, "median spread %/yr": float(np.median(spr[el])),
                         "top 3 by capacity": ", ".join(f"{B['names'][i]} {100 * c[i] / c.sum():.0f}%" for i in top
                                                        if c[i] > 0)})
        R5 = pd.DataFrame(rows)
        print(f"\n5. how much room there was at each ranking: every pair with a positive spread filled to {fdm:g} day of the "
              f"thinner venue's traded value{' and the open interest cap' if oip is not None else ''} (no 15%/5% "
              f"cap); capital = notional per leg x 2 / leverage")
        print(R5.to_string(index=False))
        Kb = max(caps)
        fr = F[(F.lev == L0) & (F["impact Y"] == Y0) & (F["capital $M"] == Kb)]
        if len(fr):
            fd = float(fr["fill days"].iloc[0])
            cp = capf(fd)
            acc = {}
            for t in rk:
                S = fill_snapshot(B, t, Kb * 1e6, L0, a.max_weight, cp[t])
                for pr, usd in zip(S.get("pair", []), S.get("$M/leg", [])):
                    acc.setdefault(pr, []).append(usd)
            A = pd.DataFrame([{"pair": k, "avg $M/leg": sum(v) / len(rk), "held % of rankings": 100 * len(v) / len(rk),
                               "OI $M now": oi.get(k, np.nan) if oi is not None else np.nan} for k, v in acc.items()])
            if len(A):
                A["share of the book's $"] = 100 * A["avg $M/leg"] / A["avg $M/leg"].sum()
                print(f"\n6. who carried the {Kb:,.2f} $M book over the history: average notional per leg over every "
                      f"ranking (0 when not held), the 12 largest")
                print(A.sort_values("avg $M/leg", ascending=False).head(12).to_string(index=False))
    return 0


def cmd_margin(a) -> int:
    _fmt()
    caps = [float(x) for x in a.capital_musd.split(",") if x.strip()] if a.capital_musd else []
    B0 = load_book(a)
    if caps or a.weights == "fill":
        B0.update(size_inputs(B0, a.cap_days))                # trailing, so taken before the rotation cuts the start
    B, every, info = _apply_rotate(a, B0)
    if a.weights == "fill":
        if info is None:
            raise SystemExit("--weights fill ranks the pairs by the rotation's score: add --rotate L,H,1 (1 = every "
                             "pair with a positive spread may be filled)")
        if not caps:
            raise SystemExit("--weights fill needs dollars: add --capital-musd, e.g. 0.5,1,2,5,10,20,50")
        if a.max_weight <= 0:
            a.max_weight = 0.05
            print("FILL  one pair at most 5% of the book (set --max-weight to change)")
    W = margin_weights(a, B)
    if a.weights not in ("equal", "fill") or a.max_weight > 0:
        desc = ("equal" if a.weights == "equal" else "fill best first" if a.weights == "fill" else
                f"{a.weights} of the traded value on {B['lagger']} over the previous 30 d")
        print(f"WEIGHTS  {desc}" + (f"; one pair at most {100 * a.max_weight:g}% of the book" if a.max_weight > 0 else ""))
    if info is not None:
        a.resize_h = 24 * info["hd"]                           # positions are reset at every re-ranking
    if caps:
        return margin_curve(a, B, W, caps, info)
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
          f"default takes.\n   fund / price / costs = each hour's funding, price P&L and trading costs over that hour's "
          f"equity, per year (they add up to the log growth, before liquidation fees){_coll_desc(a)}." + ("\n   CROSS: both legs in one margin account (prime broker / unified account): "
                               "rebalance, delay, trigger and split do not apply." if a.cross else ""))
    dyn = [float(x) for x in a.lev_dyn.split(",")] if a.lev_dyn else None
    if dyn:
        Rr = pair_returns(B)
        bG, bL = _book_hourly(Rr["rG"], Rr["a2"]), _book_hourly(Rr["rL"], Rr["a2"])
        print(f"DYNAMIC LEVERAGE  at each reset: lev x (typical / last-72-h volatility of each venue's side of the book), "
              f"between {dyn[0]:g}x and {dyn[1]:g}x; lev_mean = the average applied")
    rows, keep = [], {}
    for sp in splits:
        for L in levs:
            for R in Rs:
                for D in Ds:
                    for tr in trigs:
                        r = run_margin(B, L, R, D, mmr, fee, cost, tr, wick, a.reentry_h, a.naked_h, a.resize_h,
                                       a.band, sp, a.cross, W, a.max_weight,
                                       dyn_leverage(bG, bL, L, dyn[0], dyn[1]) if dyn else None,
                                       cyield=_collateral(a)[0], cratio=_collateral(a)[1])
                        keep[(sp, L, R, D, tr)] = r
                        rows.append({"split": sp, "lev": L, "rebalance_h": R, "delay_h": D, "trigger": tr,
                                     **{k: v for k, v in r.items() if not k.startswith("_")}})
    M = pd.DataFrame(rows)
    print(M.to_string(index=False))
    if info is not None:
        ref = run_margin(every, a.focus_lev, a.focus_rebalance_h, a.focus_delay_h, mmr, fee, cost, a.focus_trigger, wick,
                         a.reentry_h, a.naked_h, 720, a.band, splits[0], a.cross, margin_weights(a, every), a.max_weight,
                         cyield=_collateral(a)[0], cratio=_collateral(a)[1])
        print(f"   every pair over the same hours, {a.focus_lev:g}x, even out every {a.focus_rebalance_h} h, delay "
              f"{a.focus_delay_h} h, split {splits[0]:g}: {ref['cap%/yr']:.2f}%/yr on capital, max DD "
              f"{ref['maxDD_cap%']:.2f}%, liquidations {len(ref['_events'])}")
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
    inv = investable(B, W, a.max_weight, a.resize_h, a.cap_days)
    fk = (splits[0], a.focus_lev, a.focus_rebalance_h, a.focus_delay_h, a.focus_trigger)
    if len(inv) and fk in keep:
        med = float(np.median(inv))
        rc = keep[fk]["cap%/yr"]
        print(f"\n   how big: with these weights, every held pair within {a.cap_days:g} day of its traded value on "
              f"{B['lagger']} (last 30 d): median {med:,.1f} $M of notional per leg over the resets (10th pct "
              f"{np.percentile(inv, 10):,.1f}, latest {inv[-1]:,.1f}); at {a.focus_lev:g}x that is {2 * med / a.focus_lev:,.1f} "
              f"$M of capital and, at {rc:.1f}%/yr, about {rc / 100 * 2 * med / a.focus_lev:,.2f} $M a year")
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


# ── capacity: how many dollars the edge holds ───────────────────────────────────────────────────────────────
def turnover_musd(path: Path, days: int) -> float:
    """Median daily traded value over the last `days` days, $M: candle volume x close (as fundspread.py)."""
    k, v = _read(path, "close"), _read(path, "vol")
    if not len(k) or not len(v):
        return np.nan
    u = (k * v).dropna()
    d = u.groupby(u.index.floor("D")).sum()
    d = d[d.index >= d.index.max() - pd.Timedelta(days=days)]
    return float(d.median()) / 1e6 if len(d) else np.nan


def capacity_curve(rate_pct: pd.Series, size_musd: pd.Series, keep_negative: bool = False) -> dict:
    """rate_pct: expected net % a year on notional per pair; size_musd: notional per leg each pair can hold, $M.
    A pair with no rate, or (unless keep_negative) a rate at or below zero, is not held."""
    r = rate_pct.reindex(size_musd.index)
    held = r.notna() & ((r > 0) | keep_negative) & size_musd.notna() & (size_musd > 0)
    n = size_musd.where(held, 0.0)
    usd = n * r.where(held, 0.0) / 100
    tn, tu = float(n.sum()), float(usd.sum())
    return {"pairs held": int(held.sum()), "notional/leg $M": tn, "$M/yr": tu,
            "rate%/yr": 100 * tu / tn if tn > 0 else np.nan,
            "top3 share%": 100 * float(usd.nlargest(3).sum()) / tu if tu > 0 else np.nan, "_usd": usd, "_n": n}


UNIVERSE_FILES = {"htx": ("universe.csv", "htx"), "binanceusdc": ("universe_usdc.csv", "usdc"),
                  "hyperliquid": ("universe_hl.csv", "hl"), "hlx": ("universe_hl.csv", "hl")}   # lagger -> file, prefix


def _universe_path(a, lag: str) -> Path | None:
    if a.universe == "none" or lag not in UNIVERSE_FILES:
        return None
    name = UNIVERSE_FILES[lag][0]
    p = Path(a.universe).expanduser() if a.universe else (Path(a.out).expanduser() / name if a.out else None)
    return p if p is not None and p.exists() else None


def cmd_capacity(a) -> int:
    _fmt()
    B, _, info = _apply_rotate(a, load_book(a))
    R = pair_returns(B)
    root = Path(a.data).expanduser()
    g, names, a2 = B["grid"], B["names"], R["a2"]
    lag, lead = B["lagger"], B["leader"]
    recent = np.asarray(g >= g[-1] - pd.Timedelta(days=365))
    rows = []
    for i, b in enumerate(names):
        m = a2[:, i]
        y, yr = m.sum() / 8760, (m & recent).sum() / 8760
        if y < 30 / 365:
            continue
        rows.append({"pair": b, "held %": 100 * m.mean(), "net%/yr": 100 * R["net"][:, i].sum() / y,
                     "last365d%/yr": 100 * R["net"][recent, i].sum() / yr if yr > 0.1 else np.nan,
                     f"{lag} $M/day": turnover_musd(root / lag / f"{b}_perp1h.csv.gz", a.vol_days),
                     f"{lead} $M/day": turnover_musd(root / lead / f"{b}_perp1h.csv.gz", a.vol_days)})
    P = pd.DataFrame(rows).set_index("pair")
    rate_col = "net%/yr" if a.rate == "whole" else "last365d%/yr"
    V = P[f"{lag} $M/day"]
    share = P["held %"] / 100 if info is not None else pd.Series(1.0, index=P.index)
    sizes = {f"{k:g} day of {lag} volume": (f"{k:g}d vol", k * V) for k in (float(x) for x in a.hold_days.split(","))}
    up = _universe_path(a, lag) if lead == "binance" else None
    if up is not None:
        pre = UNIVERSE_FILES[lag][1]
        U = pd.read_csv(up).drop_duplicates("base").set_index("base")
        P[f"{lag} OI $M"] = U[f"{pre}_oi_musd"].reindex(P.index)
        P[f"{lag} 24h $M (snapshot)"] = U[f"{pre}_turnover_musd"].reindex(P.index)
        for c in [c for c in U.columns if c.startswith(f"{pre}_bid") and c.endswith("_kusd")][-1:]:
            P[f"{lag} {c[len(pre) + 1:]}"] = U[c].reindex(P.index)
        for f in (float(x) for x in a.oi_share.split(",")):
            sizes[f"{f:.0%} of {lag} open interest"] = (f"{f:.0%} OI", f * P[f"{lag} OI $M"])
        sizes["the smaller of 10% of OI and 0.25 day of volume"] = (
            "min", pd.concat([0.1 * P[f"{lag} OI $M"], 0.25 * V], axis=1).min(axis=1, skipna=False))
    print(f"CAPACITY  {len(P)} pairs {lag}/{lead}, {g[0]:%Y-%m-%d} .. {g[-1]:%Y-%m-%d}. The rate is each pair's own "
          f"static net % a year on notional ({'whole history' if a.rate == 'whole' else 'last 365 days'}); a pair with "
          f"a rate <= 0 is not held (chosen with hindsight).\n   Traded value = median day of the last {a.vol_days} (candle volume x close). "
          f"Dollars are before trading costs and market impact; the {lead} leg is never the limit (see the volumes).")
    if up is None and lag in UNIVERSE_FILES:
        print(f"   no {UNIVERSE_FILES[lag][0]}: run `universe` first to add open interest"
              f"{' and book depth' if lag == 'htx' else ''}")
    rows, per = [], {}
    if info is not None:
        print("   ROTATED: every pair the rotation held counts, losers included; a pair holds its position only for its `held %` of "
              "the hours, so notional/leg is the average deployed (peaks are higher) and the dollars count held hours "
              "only.")
    for lab, (short, s) in sizes.items():
        c = capacity_curve(P[rate_col], s * share, keep_negative=info is not None)
        per[short] = c.pop("_usd")
        n = c.pop("_n")
        days = (n / (0.1 * V)).where(n > 0)
        rows.append({"position per pair": lab, **c, "capital 3x $M": 2 * c["notional/leg $M"] / 3,
                     "capital 10x pooled $M": 2 * c["notional/leg $M"] / 10,
                     "days to unwind at 10% of volume (median)": float(days.median()) if days.notna().any() else np.nan})
    C = pd.DataFrame(rows).set_index("position per pair")
    print(f"\n1. per pair (rate, volumes{', open interest' if up is not None else ''}) and $k a year at each position size")
    Q = P.copy()
    for short, u in per.items():
        Q[f"$k/yr @{short}"] = 1e3 * u
    print(Q.sort_values(f"{lag} $M/day").to_string())
    ew = P[rate_col].mean()
    big = [x for x in ("BTC", "ETH") if x in P.index]
    print(f"\n2. the book in dollars: total over pairs at each position size (simple average of the pair rates "
          f"{ew:.2f}%/yr)")
    print(C.to_string())
    if big:
        first = next(iter(per))
        share = 100 * per[first].reindex(big).sum() / per[first].sum() if per[first].sum() > 0 else np.nan
        ex = P.drop(index=big)
        print(f"   {'+'.join(big)}: {V.reindex(big).sum():,.0f} of {V.sum():,.0f} $M/day of {lag} volume, rate "
              f"{', '.join(f'{x} {P.loc[x, rate_col]:.2f}%' for x in big)}; their share of the dollars "
              f"(@{first}) {share:.0f}%.\n   Without them: {len(ex)} pairs, {ex[f'{lag} $M/day'].sum():,.1f} $M/day of "
              f"{lag} volume in total.")
    _save(a, "capacity_pairs", Q)
    _save(a, "capacity", C)
    return 0


# ── universe: every perp both venues list, as of now (network) ────────────────────────────────────────────────────
H_API, B_API = "https://api.hbdm.com", "https://fapi.binance.com"


def _f(x) -> float:
    try:
        v = float(x)
        return v if np.isfinite(v) else np.nan
    except (TypeError, ValueError):
        return np.nan


def _norm_base(s: str) -> str:
    """1000PEPE -> PEPE, 1MBABYDOGE -> BABYDOGE (both venues; the file names fundspread writes use the plain base)."""
    import re
    m = re.match(r"^(1000000|100000|10000|1000|1M)([A-Z].*)$", str(s).upper())
    return m.group(2) if m else str(s).upper()


def _get(url: str, fatal: bool = True, tries: int = 3):
    import json
    import time
    import urllib.request
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "carryrisk/1.0"})
            with urllib.request.urlopen(req, timeout=20) as r:
                return json.loads(r.read().decode())
        except Exception as err:                               # noqa: BLE001
            if k == tries - 1:
                if fatal:
                    raise SystemExit(f"GET {url} failed: {type(err).__name__}: {err}")
                return None
            time.sleep(2 * (k + 1))
    return None


def parse_htx(info: dict, ticks: dict, oi: dict, fund: dict) -> pd.DataFrame:
    """HTX USDT-margined perpetual swaps that are trading: 24 h turnover, open interest (both $), current rate (bp)."""
    rows = {}
    for c in (info or {}).get("data", []) or []:
        code = str(c.get("contract_code", ""))
        if not code.endswith("-USDT") or str(c.get("contract_status", "1")) != "1" \
                or str(c.get("contract_type", "swap")) != "swap" or str(c.get("business_type", "swap")) != "swap":
            continue
        rows[code] = {"base": _norm_base(c.get("symbol") or code.split("-")[0]), "htx_code": code,
                      "htx_csize": _f(c.get("contract_size"))}
    T = {t.get("contract_code"): t for t in (ticks or {}).get("ticks", []) or []}
    O = {o.get("contract_code"): o for o in (oi or {}).get("data", []) or []}
    F = {x.get("contract_code"): x for x in (fund or {}).get("data", []) or []}
    for code, r in rows.items():
        t, o, x = T.get(code, {}), O.get(code, {}), F.get(code, {})
        px = _f(t.get("close"))
        tt, amt = _f(t.get("trade_turnover")), _f(t.get("amount"))
        r["htx_px"] = px
        r["htx_turnover_musd"] = (tt if np.isfinite(tt) else amt * px) / 1e6
        r["htx_turnover_check"] = tt / (amt * px) if amt and px else np.nan
        oa, ov = _f(o.get("amount")), _f(o.get("value"))
        r["htx_oi_musd"] = (oa * px if np.isfinite(oa) else ov) / 1e6
        r["htx_oi_check"] = ov / (oa * px) if oa and px else np.nan
        r["htx_rate_bp"] = 1e4 * _f(x.get("funding_rate"))
    return pd.DataFrame(list(rows.values()))


def parse_binance(exinfo: dict, ticks: list, prem: list, finfo: list) -> pd.DataFrame:
    """Binance USDT- and USDC-margined perpetuals that are trading: 24 h turnover ($), last rate (bp) and interval."""
    T = {t.get("symbol"): t for t in ticks or []}
    P = {p.get("symbol"): p for p in prem or []}
    I = {x.get("symbol"): x for x in finfo or []}                 # noqa: E741  only symbols with a non-default interval
    rows = []
    for s in (exinfo or {}).get("symbols", []) or []:
        if s.get("contractType") != "PERPETUAL" or s.get("status") != "TRADING" or s.get("quoteAsset") not in ("USDT",
                                                                                                                "USDC"):
            continue
        sym = s.get("symbol")
        t, p = T.get(sym, {}), P.get(sym, {})
        ih = _f(I.get(sym, {}).get("fundingIntervalHours"))
        px = _f(p.get("markPrice"))
        rows.append({"base": _norm_base(s.get("baseAsset", "")), "bnb_symbol": sym, "quote": s.get("quoteAsset"),
                     "bnb_px": px if np.isfinite(px) else _f(t.get("lastPrice")),
                     "bnb_turnover_musd": _f(t.get("quoteVolume")) / 1e6,
                     "bnb_rate_bp": 1e4 * _f(p.get("lastFundingRate")),
                     "bnb_interval_h": ih if np.isfinite(ih) and ih > 0 else 8.0})
    return pd.DataFrame(rows)


def depth_usd(book: dict, csize: float, bands_bp: list[float], pre: str = "htx") -> dict:
    """Dollars resting within each band of the mid, per side. book: {'bids': [[price, contracts], ...], 'asks': ...}."""
    try:
        bids = [(float(x[0]), float(x[1])) for x in book.get("bids", [])]
        asks = [(float(x[0]), float(x[1])) for x in book.get("asks", [])]
    except (TypeError, ValueError, IndexError, AttributeError):
        return {}
    if not bids or not asks or not np.isfinite(csize):
        return {}
    bb, ba = max(p for p, _ in bids), min(p for p, _ in asks)
    mid = (bb + ba) / 2
    out = {f"{pre}_spread_bp": 1e4 * (ba - bb) / mid}
    for b in bands_bp:
        out[f"{pre}_bid{b:g}_kusd"] = sum(p * v * csize for p, v in bids if p >= mid * (1 - b / 1e4)) / 1e3
        out[f"{pre}_ask{b:g}_kusd"] = sum(p * v * csize for p, v in asks if p <= mid * (1 + b / 1e4)) / 1e3
    return out


def cmd_universe(a) -> int:
    import json
    import time
    _fmt()
    root = Path(a.data).expanduser()
    raw = {"htx_info": _get(f"{H_API}/linear-swap-api/v1/swap_contract_info?business_type=swap"),
           "htx_ticks": _get(f"{H_API}/linear-swap-ex/market/detail/batch_merged?business_type=swap"),
           "htx_oi": _get(f"{H_API}/linear-swap-api/v1/swap_open_interest?business_type=swap"),
           "htx_fund": _get(f"{H_API}/linear-swap-api/v1/swap_batch_funding_rate"),
           "bnb_info": _get(f"{B_API}/fapi/v1/exchangeInfo"),
           "bnb_ticks": _get(f"{B_API}/fapi/v1/ticker/24hr"),
           "bnb_prem": _get(f"{B_API}/fapi/v1/premiumIndex"),
           "bnb_finfo": _get(f"{B_API}/fapi/v1/fundingInfo", fatal=False) or []}
    for k in ("htx_info", "htx_ticks", "htx_oi", "htx_fund"):
        if str((raw[k] or {}).get("status", "ok")) != "ok":
            raise SystemExit(f"HTX {k}: {str(raw[k])[:300]}")
    H = parse_htx(raw["htx_info"], raw["htx_ticks"], raw["htx_oi"], raw["htx_fund"])
    Bn = parse_binance(raw["bnb_info"], raw["bnb_ticks"], raw["bnb_prem"], raw["bnb_finfo"])
    if not len(H) or not len(Bn):
        raise SystemExit(f"empty listing: HTX {len(H)}, Binance {len(Bn)}; first HTX record "
                         f"{str((raw['htx_info'] or {}).get('data', [{}])[:1])[:300]}")
    BT = Bn[Bn.quote == "USDT"].sort_values("bnb_turnover_musd").drop_duplicates("base", keep="last")
    BC = Bn[Bn.quote == "USDC"].sort_values("bnb_turnover_musd").drop_duplicates("base", keep="last")
    H = H.sort_values("htx_turnover_musd").drop_duplicates("base", keep="last")
    U = H.merge(BT, on="base", how="inner")
    U = U.merge(BC[["base", "bnb_symbol", "bnb_turnover_musd", "bnb_rate_bp", "bnb_interval_h"]]
                .rename(columns=lambda c: c if c == "base" else c.replace("bnb_", "usdc_")), on="base", how="left")
    have = lambda v: {p.name.split("_perp1h")[0] for p in (root / v).glob("*_perp1h.csv.gz")}   # noqa: E731
    U["in_data"] = U.base.isin(have("htx") & have("binance"))
    U["bnb_rate_bp8h"] = U.bnb_rate_bp * 8 / U.bnb_interval_h
    U["usdc_rate_bp8h"] = U.usdc_rate_bp * 8 / U.usdc_interval_h

    print(f"UNIVERSE  snapshot {pd.Timestamp.now(tz="UTC"):%Y-%m-%d %H:%M} UTC. HTX USDT swaps trading {len(H)}, Binance "
          f"USDT perps {len(BT)}, USDC perps {len(BC)}; listed on both HTX and Binance (USDT): {len(U)}, of which in "
          f"your data {int(U.in_data.sum())}")
    n_oi = len(U) if a.oi_top <= 0 else min(a.oi_top, len(U))
    order = U.sort_values("htx_turnover_musd", ascending=False).index[:n_oi]
    print(f"   Binance open interest for {n_oi} symbols and HTX order books"
          f"{'' if a.depth_bp else ' (off)'}: one request each ...", flush=True)
    bands = [float(x) for x in a.depth_bp.split(",") if x]
    for i in order:
        o = _get(f"{B_API}/fapi/v1/openInterest?symbol={U.at[i, 'bnb_symbol']}", fatal=False) or {}
        U.at[i, "bnb_oi_musd"] = _f(o.get("openInterest")) * U.at[i, "bnb_px"] / 1e6
        if bands:
            d = _get(f"{H_API}/linear-swap-ex/market/depth?contract_code={U.at[i, 'htx_code']}&type=step0",
                     fatal=False) or {}
            for k, v in depth_usd((d or {}).get("tick") or {}, U.at[i, "htx_csize"], bands).items():
                U.at[i, k] = v
        time.sleep(0.12)
    if a.dump:
        dd = Path(a.dump).expanduser()
        dd.mkdir(parents=True, exist_ok=True)
        for k, v in raw.items():
            (dd / f"{k}.json").write_text(json.dumps(v)[:20_000_000])
        print(f"   raw responses saved under {dd}")

    print("\n1. units check (each should be close to 1; a factor like 0.001 or 1000 means a field is in contracts):")
    print(f"   HTX turnover field / (coin amount x close): median {U.htx_turnover_check.median():.3f}; HTX open "
          f"interest value field / (coin amount x close): median {U.htx_oi_check.median():.3f}")
    vv = []
    for b in [x for x in ("BTC", "ETH", "SOL", "DOGE") if x in set(U.base)]:
        c = turnover_musd(root / "htx" / f"{b}_perp1h.csv.gz", 30)
        if np.isfinite(c):
            vv.append(f"{b} {U.loc[U.base == b, 'htx_turnover_musd'].iloc[0] / c:.2f}")
    if vv:
        print(f"   HTX 24 h turnover now / median day of your candle files (last 30 days): {', '.join(vv)}")
    bt = U[U.base == "BTC"]
    if len(bt) and bands:
        print(f"   HTX BTC-USDT book within {bands[0]:g} bp: bid ${bt[f'htx_bid{bands[0]:g}_kusd'].iloc[0]:,.1f}k, ask "
              f"${bt[f'htx_ask{bands[0]:g}_kusd'].iloc[0]:,.1f}k; spread {bt['htx_spread_bp'].iloc[0]:.2f} bp")

    big = U.base.isin(["BTC", "ETH"])
    print("\n2. how much there is: HTX, symbols listed on both venues")
    tab = []
    for lab, m in (("all", U.index == U.index), ("without BTC, ETH", ~big), ("in your data, without BTC, ETH",
                                                                               ~big & U.in_data),
                   ("not in your data", ~U.in_data)):
        s = U[m]
        tab.append({"set": lab, "symbols": len(s), "HTX 24h $M": s.htx_turnover_musd.sum(),
                    "HTX OI $M": s.htx_oi_musd.sum(), "Binance 24h $M": s.bnb_turnover_musd.sum(),
                    "Binance OI $M": s.get("bnb_oi_musd", pd.Series(dtype=float)).sum(),
                    "HTX/Binance volume": s.htx_turnover_musd.sum() / s.bnb_turnover_musd.sum()})
    print(pd.DataFrame(tab).set_index("set").to_string())

    cols = ["base", "in_data", "htx_turnover_musd", "htx_oi_musd", "bnb_turnover_musd", "bnb_oi_musd",
            "htx_rate_bp", "bnb_rate_bp8h"] + [c for c in U.columns if c.startswith("htx_bid") or c == "htx_spread_bp"]
    cols = [c for c in cols if c in U]
    new = U[~U.in_data & ((U.htx_oi_musd >= a.min_oi_musd) | (U.htx_turnover_musd >= a.min_turnover_musd))]
    new = new.sort_values("htx_oi_musd", ascending=False)
    print(f"\n3. not in your data, HTX open interest >= ${a.min_oi_musd:g}M or 24 h turnover >= "
          f"${a.min_turnover_musd:g}M: {len(new)} symbols (rates are one print each: indicative only; htx_rate_bp is "
          f"per HTX print)")
    print(new[cols].head(60).to_string(index=False))
    if len(new):
        print(f"\n   fetch their history:\n   python -u research/fundspread.py download --venues htx,binance "
              f"--symbols {','.join(new.base)} --skip-existing")

    print("\n4. the same symbols already in your data (for comparison)")
    print(U[U.in_data].sort_values("htx_oi_musd", ascending=False)[cols].to_string(index=False))

    C = BT.merge(BC[["base", "bnb_symbol", "bnb_px", "bnb_turnover_musd", "bnb_rate_bp", "bnb_interval_h"]]
                 .rename(columns=lambda c: c if c == "base" else c.replace("bnb_", "usdc_")), on="base", how="inner")
    if len(C):
        print(f"   open interest for the {len(C)} Binance USDC perps and their USDT twins ...", flush=True)
        known = U.set_index("base").get("bnb_oi_musd", pd.Series(dtype=float))
        for i in C.index:
            for q, col, px in (("usdc", "usdc_symbol", "usdc_px"), ("bnb", "bnb_symbol", "bnb_px")):
                if q == "bnb" and np.isfinite(_f(known.get(C.at[i, "base"]))):
                    C.at[i, "bnb_oi_musd"] = known.get(C.at[i, "base"])
                    continue
                o = _get(f"{B_API}/fapi/v1/openInterest?symbol={C.at[i, col]}", fatal=False) or {}
                C.at[i, f"{q}_oi_musd"] = _f(o.get("openInterest")) * C.at[i, px] / 1e6
                time.sleep(0.12)
        C["bnb_rate_bp8h"] = C.bnb_rate_bp * 8 / C.bnb_interval_h
        C["usdc_rate_bp8h"] = C.usdc_rate_bp * 8 / C.usdc_interval_h
        C["usdc-usdt bp8h"] = C.usdc_rate_bp8h - C.bnb_rate_bp8h
        C["in_data"] = C.base.isin(have("binanceusdc") & have("binance"))
        C = C.sort_values("usdc_oi_musd", ascending=False)
        print(f"\n5. Binance USDC-margined perps with a USDT twin ({len(C)}): both legs on one venue, one margin account."
              f" Rates are one print each: a first look, not a result.\n   usdc-usdt = what a short USDC / long USDT "
              f"pair collects per 8 h now; median {C['usdc-usdt bp8h'].median():+.2f} bp, positive in "
              f"{int((C['usdc-usdt bp8h'] > 0).sum())} of {len(C)}")
        print(C[["base", "in_data", "usdc_turnover_musd", "usdc_oi_musd", "bnb_turnover_musd", "bnb_oi_musd",
                 "usdc_rate_bp8h", "bnb_rate_bp8h", "usdc-usdt bp8h"]].to_string(index=False))
        print(f"\n   fetch their history (Binance only, both quotes; existing files are kept):\n   python research/"
              f"carryrisk.py fetch --symbols {','.join(C.base)}")
    # 6. Hyperliquid: a separate venue (its own USDC collateral), funding every hour, the same 1 bp per 8 h base rate
    Hl = parse_hl(_post(HL_API, {"type": "metaAndAssetCtxs"}, fatal=False))
    X = pd.DataFrame()
    if len(Hl):
        X = Hl.merge(BT[["base", "bnb_symbol", "bnb_px", "bnb_turnover_musd", "bnb_rate_bp", "bnb_interval_h"]],
                     on="base", how="inner")
        known = pd.concat([U.set_index("base").get("bnb_oi_musd", pd.Series(dtype=float)),
                           C.set_index("base").get("bnb_oi_musd", pd.Series(dtype=float)) if len(C) else
                           pd.Series(dtype=float)]).groupby(level=0).first()
        print(f"   Hyperliquid: {len(Hl)} perps, {len(X)} with a Binance USDT twin; Binance open interest for the rest "
              f"...", flush=True)
        for i in X.index:
            k = _f(known.get(X.at[i, "base"]))
            if not np.isfinite(k):
                o = _get(f"{B_API}/fapi/v1/openInterest?symbol={X.at[i, 'bnb_symbol']}", fatal=False) or {}
                k = _f(o.get("openInterest")) * X.at[i, "bnb_px"] / 1e6
                time.sleep(0.12)
            X.at[i, "bnb_oi_musd"] = k
        X["bnb_rate_bp8h"] = X.bnb_rate_bp * 8 / X.bnb_interval_h
        X["hl-bnb bp8h"] = X.hl_rate_bp8h - X.bnb_rate_bp8h
        X["in_data"] = X.base.isin(have("hyperliquid") & have("binance"))
        if bands:
            print(f"   Hyperliquid order books for {len(X)} coins ...", flush=True)
            for i in X.index:                                 # 20 levels a side: full precision, then 4 significant
                for body in ({"type": "l2Book", "coin": X.at[i, "hl_coin"]},          # figures (1-10 bp a level) to
                             {"type": "l2Book", "coin": X.at[i, "hl_coin"], "nSigFigs": 4}):   # reach 50 bp
                    lv = (_post(HL_API, body, fatal=False) or {}).get("levels")
                    if isinstance(lv, list) and len(lv) == 2:
                        bk = {"bids": [[x.get("px"), x.get("sz")] for x in lv[0]],
                              "asks": [[x.get("px"), x.get("sz")] for x in lv[1]]}
                        for k, v in depth_usd(bk, 1.0, bands, "hl").items():
                            old = X.at[i, k] if k in X.columns else np.nan
                            X.at[i, k] = v if k == "hl_spread_bp" and "nSigFigs" not in body else (
                                np.nanmax([old, v]) if k != "hl_spread_bp" else old)
                    time.sleep(0.1)
        X = X.sort_values("hl_oi_musd", ascending=False)
        hb = X.base.isin(["BTC", "ETH"])
        hx = U[~U.base.isin(["BTC", "ETH"])]
        print(f"\n6. Hyperliquid perps with a Binance USDT twin ({len(X)}): separate venue and collateral, like HTX. "
              f"Rates are one print each.\n   hl-bnb = what a short Hyperliquid / long Binance pair collects per 8 h "
              f"now; median {X['hl-bnb bp8h'].median():+.2f} bp, positive in {int((X['hl-bnb bp8h'] > 0).sum())} of "
              f"{len(X)}.\n   Without BTC, ETH: Hyperliquid open interest ${X[~hb].hl_oi_musd.sum():,.0f}M, 24 h "
              f"${X[~hb].hl_turnover_musd.sum():,.0f}M; HTX (same filter, its {len(hx)} coins) open interest "
              f"${hx.htx_oi_musd.sum():,.0f}M, 24 h ${hx.htx_turnover_musd.sum():,.0f}M")
        if "BTC" in set(X.base):
            print(f"   check: BTC open interest on Hyperliquid ${X.loc[X.base == 'BTC', 'hl_oi_musd'].iloc[0]:,.0f}M "
                  f"(open interest x mark; billions expected)")
        print(X[["base", "in_data", "hl_oi_musd", "hl_turnover_musd", "bnb_oi_musd", "bnb_turnover_musd",
                 "hl_rate_bp8h", "bnb_rate_bp8h", "hl-bnb bp8h"] + [c for c in X.columns if c.startswith("hl_bid")
                                                                    or c == "hl_spread_bp"]].head(50).to_string(index=False))
        print(f"\n   fetch their history (Hyperliquid funding since 2025-01-01 and the latest 5,000 hours of prices; "
              f"the top {a.hl_top} by open interest):\n   python research/carryrisk.py fetch --venue hyperliquid")
    if a.out:
        out = Path(a.out).expanduser()
        out.mkdir(parents=True, exist_ok=True)
        U.to_csv(out / "universe.csv", index=False)
        if len(C):
            C.to_csv(out / "universe_usdc.csv", index=False)
        if len(X):
            X.to_csv(out / "universe_hl.csv", index=False)
        print(f"\nsaved universe.csv, universe_usdc.csv, universe_hl.csv under {out} (`capacity` reads them)")
    return 0


# ── fetch: Binance USDT- and USDC-margined perps, hourly closes and funding (network) ─────────────────────────────
QUOTE_DIR = {"USDT": "binance", "USDC": "binanceusdc"}


def bnb_symbols(exinfo: dict, quote: str) -> dict:
    """base -> (symbol, units per contract): 1000PEPEUSDC -> ('1000PEPEUSDC', 1000)."""
    import re
    out = {}
    for s in (exinfo or {}).get("symbols", []) or []:
        if s.get("contractType") != "PERPETUAL" or s.get("status") != "TRADING" or s.get("quoteAsset") != quote:
            continue
        raw = str(s.get("baseAsset", "")).upper()
        m = re.match(r"^(1000000|100000|10000|1000|1M)([A-Z].*)$", raw)
        mult = (1e6 if m.group(1) == "1M" else float(m.group(1))) if m else 1.0
        out[_norm_base(raw)] = (s["symbol"], mult)
    return out


def kline_frame(rows: list, mult: float = 1.0) -> pd.DataFrame:
    """Binance klines -> ts (open time, ms), close, vol, in units of one coin (as fundspread.py writes them)."""
    if not rows:
        return pd.DataFrame(columns=["ts", "close", "vol"])
    df = pd.DataFrame([(int(r[0]), float(r[4]) / mult, float(r[5]) * mult) for r in rows], columns=["ts", "close", "vol"])
    return df.drop_duplicates("ts").sort_values("ts")


def funding_frame(rows: list) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=["ts", "rate"])
    df = pd.DataFrame([(int(r["fundingTime"]), float(r["fundingRate"])) for r in rows if r.get("fundingRate") not in
                       (None, "")], columns=["ts", "rate"])
    return df.drop_duplicates("ts").sort_values("ts")


def cmd_fetch(a) -> int:
    import time
    root = Path(a.data).expanduser()
    now = int(pd.Timestamp.now(tz="UTC").value // 1_000_000)
    info = _get(f"{B_API}/fapi/v1/exchangeInfo")
    maps = {q: bnb_symbols(info, q) for q in QUOTE_DIR}
    asked = [x.strip().upper() for x in a.symbols.split(",") if x.strip()]

    def binance_one(b: str, q: str, since: int) -> None:
        d = root / QUOTE_DIR[q]
        fp, ff = d / f"{b}_perp1h.csv.gz", d / f"{b}_funding.csv.gz"
        if b not in maps[q]:
            print(f"   {b:<8} binance {q}: not listed")
            return
        if fp.exists() and ff.exists() and not a.overwrite:
            print(f"   {b:<8} binance {q}: on disk, kept")
            return
        sym, mult = maps[q][b]
        rows, t = [], since
        while t < now:
            r = _get(f"{B_API}/fapi/v1/klines?symbol={sym}&interval=1h&startTime={t}&limit=1000", fatal=False)
            time.sleep(0.25)
            if not r:
                break
            rows += r
            t = int(r[-1][0]) + HOUR
            if len(r) < 1000:
                break
        fr, t = [], since
        while t < now:
            r = _get(f"{B_API}/fapi/v1/fundingRate?symbol={sym}&startTime={t}&limit=1000", fatal=False)
            time.sleep(0.7)                                       # this endpoint allows 500 requests per 5 minutes
            if not r:
                break
            fr += r
            t = int(r[-1]["fundingTime"]) + 1
            if len(r) < 1000:
                break
        _write_pair(fp, ff, kline_frame(rows, mult), funding_frame(fr), f"{b:<8} binance {q}: {sym}")

    if a.venue == "binance":
        since = int(pd.Timestamp(a.since or "2023-01-01").value // 1_000_000)
        quotes = list(QUOTE_DIR) if a.quote == "both" else [a.quote]
        bases = asked or sorted(set(maps["USDC"]) & set(maps["USDT"]))
        print(f"FETCH  Binance {'/'.join(quotes)} perps, hourly closes and funding since "
              f"{pd.Timestamp(since, unit='ms'):%Y-%m-%d}, {len(bases)} coins -> {root}/"
              f"{{{','.join(QUOTE_DIR[q] for q in quotes)}}}; existing files are {'replaced' if a.overwrite else 'kept'}",
              flush=True)
        for b in bases:
            for q in quotes:
                binance_one(b, q, since)
        return 0

    # Hyperliquid: funding is paid every hour; its API keeps only the latest 5,000 candles per interval
    since = int(pd.Timestamp(a.since or "2025-01-01").value // 1_000_000)
    H = parse_hl(_post(HL_API, {"type": "metaAndAssetCtxs"}))
    H = H[H.base.isin(set(maps["USDT"]))].sort_values("hl_oi_musd", ascending=False)
    bases = asked or list(H.base.head(a.hl_top))
    hl = H.set_index("base")
    d = root / "hyperliquid"
    todo = [b for b in bases if a.overwrite or not ((d / f"{b}_perp1h.csv.gz").exists() and
                                                   (d / f"{b}_funding.csv.gz").exists())]
    print(f"FETCH  Hyperliquid perps: funding since {pd.Timestamp(since, unit='ms'):%Y-%m-%d}, the latest 5,000 hourly "
          f"and 4 h candles; {len(bases)} coins ({len(todo)} not on disk) -> {d}, Binance USDT twins -> "
          f"{root / 'binance'} (from 2023-01-01). About {(len(todo) * (2.5 * (now - since) / HOUR / 500 + 6) + 6 * len(bases)) / 60:.0f}"
          f" min at the API's request budget.", flush=True)
    for b in bases:
        if b not in hl.index:
            print(f"   {b:<8} hyperliquid: not listed with a Binance USDT twin")
            continue
        coin, mult = hl.at[b, "hl_coin"], float(hl.at[b, "hl_mult"])
        fp, ff = d / f"{b}_perp1h.csv.gz", d / f"{b}_funding.csv.gz"
        if fp.exists() and ff.exists() and not a.overwrite:
            print(f"   {b:<8} hyperliquid: on disk, kept")
        else:
            c = _post(HL_API, {"type": "candleSnapshot", "req": {"coin": coin, "interval": "1h",
                                                                 "startTime": now - 5000 * HOUR, "endTime": now}},
                      fatal=False) or []
            time.sleep(5.5)                                       # weight 20 + 1 per 60 candles, 1,200 a minute
            fr, t = [], since
            while t < now:
                r = _post(HL_API, {"type": "fundingHistory", "coin": coin, "startTime": t}, fatal=False)
                time.sleep(2.5)                                   # weight 20 + 1 per 20 prints
                if not r:
                    break
                fr += r
                last = int(r[-1]["time"])
                if last + 1 <= t or last >= now - HOUR:
                    break
                t = last + 1
            F = pd.DataFrame([(int(x["time"]), float(x["fundingRate"])) for x in fr], columns=["ts", "rate"])
            _write_pair(fp, ff, hl_kline_frame(c, mult), F.drop_duplicates("ts").sort_values("ts"),
                        f"{b:<8} hyperliquid: {coin}")
        f4 = d / f"{b}_perp4h.csv.gz"
        if not f4.exists() or a.overwrite:
            c4 = _post(HL_API, {"type": "candleSnapshot", "req": {"coin": coin, "interval": "4h",
                                                                  "startTime": now - 5000 * 4 * HOUR, "endTime": now}},
                       fatal=False) or []
            time.sleep(5.5)
            K4 = hl_kline_frame(c4, mult)
            if len(K4):
                K4.to_csv(f4, index=False)
                print(f"   {b:<8} hyperliquid 4h: {len(K4):,} candles from "
                      f"{pd.Timestamp(int(K4.ts.iloc[0]), unit='ms'):%Y-%m-%d}", flush=True)
        binance_one(b, "USDT", int(pd.Timestamp("2023-01-01").value // 1_000_000))
    return 0


# ── proxy: Hyperliquid hourly prices before its 1 h candles start ───────────────────────────────────────────────
def proxy_prices(b1: pd.Series, h4: pd.Series) -> pd.Series:
    """b1: leader hourly closes indexed by candle open hour; h4: Hyperliquid 4 h closes indexed by candle open time.
    Returns Hyperliquid hourly closes rebuilt as b1 x (Hyperliquid / leader) basis, the basis read at every 4 h close
    and interpolated in time in between (a 4 h candle opened at t closes with the 1 h candle opened at t + 3 h)."""
    at = h4.index + pd.Timedelta(hours=3)
    ratio = pd.Series(h4.to_numpy(), index=at) / b1.reindex(at).to_numpy()
    ratio = ratio[np.isfinite(ratio) & (ratio > 0)]
    if len(ratio) < 2:
        return pd.Series(dtype=float)
    idx = b1.index[(b1.index >= ratio.index[0]) & (b1.index <= ratio.index[-1])]
    r = ratio.reindex(ratio.index.union(idx)).interpolate(method="time").reindex(idx)
    return (b1.reindex(idx) * r).dropna()


def cmd_proxy(a) -> int:
    _fmt()
    root = Path(a.data).expanduser()
    src, lead, out = root / "hyperliquid", root / a.leader, root / "hlx"
    drop = {x.strip().upper() for x in a.exclude.split(",") if x.strip()}
    bases = [x.strip() for x in a.symbols.split(",") if x.strip()] or sorted(
        p.name.split("_perp4h")[0] for p in src.glob("*_perp4h.csv.gz"))
    out.mkdir(parents=True, exist_ok=True)
    print(f"PROXY  Hyperliquid hourly closes before its 1 h candles start = {a.leader} hourly close x the Hyperliquid/"
          f"{a.leader} basis from 4 h candles (interpolated); real 1 h closes from their start. -> {out}\n   check on the "
          f"months with real 1 h closes: the same rebuild from 4 h candles only, against the real close (bp): the "
          f"basis moves inside 4 h that a replay before that date cannot see")
    rows = []
    for b in bases:
        if b.upper() in drop:
            continue
        h1, h4 = _read(src / f"{b}_perp1h.csv.gz", "close"), _read(src / f"{b}_perp4h.csv.gz", "close")
        v4 = _read(src / f"{b}_perp4h.csv.gz", "vol")
        b1 = _read(lead / f"{b}_perp1h.csv.gz", "close")
        if not len(h4) or not len(b1):
            continue
        b1 = b1.groupby(b1.index.floor("h")).last()
        px = proxy_prices(b1, h4)
        if not len(px):
            continue
        err = pd.Series(dtype=float)
        if len(h1):
            ov = px.index.intersection(h1.index)
            err = 1e4 * (px.reindex(ov) / h1.reindex(ov) - 1)
            px = pd.concat([px[px.index < h1.index[0]], h1])
        vol = (v4.reindex(px.index, method="ffill") / 4).fillna(0.0) if len(v4) else pd.Series(0.0, index=px.index)
        if len(h1):
            v1 = _read(src / f"{b}_perp1h.csv.gz", "vol")
            vol.loc[v1.index.intersection(vol.index)] = v1.reindex(v1.index.intersection(vol.index))
        ts = (px.index - pd.Timestamp("1970-01-01")) // pd.Timedelta(milliseconds=1)
        pd.DataFrame({"ts": ts, "close": px.to_numpy(), "vol": vol.reindex(px.index).to_numpy()}).to_csv(
            out / f"{b}_perp1h.csv.gz", index=False)
        fsrc = src / f"{b}_funding.csv.gz"
        if fsrc.exists():
            (out / f"{b}_funding.csv.gz").write_bytes(fsrc.read_bytes())
        rows.append({"coin": b, "rebuilt from": f"{px.index[0]:%Y-%m-%d}",
                     "real 1h from": f"{h1.index[0]:%Y-%m-%d}" if len(h1) else "-",
                     "check: median |error| bp": err.abs().median() if len(err) else np.nan,
                     "p99 |error| bp": err.abs().quantile(0.99) if len(err) else np.nan,
                     "max |error| bp": err.abs().max() if len(err) else np.nan})
    R = pd.DataFrame(rows).set_index("coin") if rows else pd.DataFrame()
    print(R.to_string() if len(R) else "   nothing to rebuild: run `fetch --venue hyperliquid` first")
    print(f"\n   run the lab on it: --lagger hlx --leader {a.leader}")
    return 0


def _write_pair(fp: Path, ff: Path, K: pd.DataFrame, F: pd.DataFrame, tag: str) -> None:
    if not len(K):
        print(f"   {tag}: no candles")
        return
    now = int(pd.Timestamp.now(tz="UTC").value // 1_000_000)
    for what, X in (("candles", K), ("funding", F)):
        if len(X) and int(X.ts.iloc[-1]) < now - 13 * HOUR:
            print(f"   {tag}: {what} stop at {pd.Timestamp(int(X.ts.iloc[-1]), unit='ms'):%Y-%m-%d %H:%M} (delisted, or the "
                  f"API refused; rerun this coin with --overwrite)")
    fp.parent.mkdir(parents=True, exist_ok=True)
    K.to_csv(fp, index=False)
    F.to_csv(ff, index=False)
    iv = float(np.median(np.diff(F.ts.to_numpy()))) / HOUR if len(F) > 2 else np.nan
    f0 = f"from {pd.Timestamp(int(F.ts.iloc[0]), unit='ms'):%Y-%m-%d}" if len(F) else "none"
    print(f"   {tag}, {len(K):,} hours from {pd.Timestamp(int(K.ts.iloc[0]), unit='ms'):%Y-%m-%d}, {len(F):,} funding "
          f"prints {f0}, every {iv:.3g} h", flush=True)


# ── Hyperliquid (network) ─────────────────────────────────────────────────────────────────────────────────────
HL_API = "https://api.hyperliquid.xyz/info"


def _post(url: str, body: dict, fatal: bool = True, tries: int = 3):
    import json
    import time
    import urllib.request
    for k in range(tries):
        try:
            req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                         headers={"Content-Type": "application/json", "User-Agent": "carryrisk/1.0"})
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.loads(r.read().decode())
        except Exception as err:                               # noqa: BLE001
            if k == tries - 1:
                if fatal:
                    raise SystemExit(f"POST {url} {body.get('type')} failed: {type(err).__name__}: {err}")
                return None
            time.sleep(5 * (k + 1))
    return None


def _hl_base(name: str) -> tuple[str, float]:
    """kPEPE -> (PEPE, 1000): Hyperliquid quotes some coins per 1,000 units."""
    import re
    m = re.match(r"^k([A-Z0-9].*)$", str(name))
    return (m.group(1).upper(), 1000.0) if m else (str(name).upper(), 1.0)


def parse_hl(mc) -> pd.DataFrame:
    """metaAndAssetCtxs -> every listed perp: open interest and 24 h volume ($), current rate per 8 h (bp)."""
    if not isinstance(mc, list) or len(mc) < 2:
        return pd.DataFrame(columns=["base", "hl_coin", "hl_mult", "hl_px", "hl_oi_musd", "hl_turnover_musd",
                                     "hl_rate_bp8h"])
    rows = []
    for u, c in zip(mc[0].get("universe", []), mc[1]):
        if u.get("isDelisted"):
            continue
        base, mult = _hl_base(u.get("name", ""))
        px = _f(c.get("markPx"))
        rows.append({"base": base, "hl_coin": u.get("name"), "hl_mult": mult, "hl_px": px,
                     "hl_oi_musd": _f(c.get("openInterest")) * px / 1e6, "hl_turnover_musd": _f(c.get("dayNtlVlm")) / 1e6,
                     "hl_rate_bp8h": 8 * 1e4 * _f(c.get("funding"))})
    return pd.DataFrame(rows)


def hl_kline_frame(rows: list, mult: float = 1.0) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=["ts", "close", "vol"])
    df = pd.DataFrame([(int(r["t"]), float(r["c"]) / mult, float(r["v"]) * mult) for r in rows],
                      columns=["ts", "close", "vol"])
    return df.drop_duplicates("ts").sort_values("ts")


# ── spread: funding alone, over the whole funding history (no prices needed) ──────────────────────────────────
def spread_table(root: Path, lag: str, lead: str, bases: list[str], since: str = "") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per pair: what a short on `lag` / long on `lead` collects in funding, % a year of notional; and the daily
    series per pair (fraction of notional)."""
    rows, cols = [], {}
    for b in bases:
        fG, fL = _read(root / lag / f"{b}_funding.csv.gz", "rate"), _read(root / lead / f"{b}_funding.csv.gz", "rate")
        if since:
            fG, fL = fG[fG.index >= pd.Timestamp(since)], fL[fL.index >= pd.Timestamp(since)]
        if len(fG) < 10 or len(fL) < 10:
            continue
        lo = max(fG.index.min(), fL.index.min()).floor("h")
        hi = min(fG.index.max(), fL.index.max()).floor("h")
        if hi - lo < pd.Timedelta(days=30):
            continue
        grid = pd.date_range(lo, hi, freq="h")
        pg, pl = _paid(fG, grid) * 1e-4, _paid(fL, grid) * 1e-4
        x = pd.Series(pg - pl, index=grid)
        d = x.groupby(x.index.floor("D")).sum()
        cols[b] = d
        yrs = len(grid) / 8760
        rec = x.index >= hi - pd.Timedelta(days=365)
        r30 = d.rolling(30).sum().dropna()
        rows.append({"pair": b, "from": f"{lo:%Y-%m}", "years": yrs, f"{lag} pays a short %/yr": 100 * pg.sum() / yrs,
                     f"{lead} costs a long %/yr": 100 * pl.sum() / yrs, "spread%/yr": 100 * x.sum() / yrs,
                     "last365d%/yr": 100 * x[rec].sum() / (rec.sum() / 8760) if rec.sum() > 24 * 90 else np.nan,
                     "worst_30d%": 100 * r30.min() if len(r30) else np.nan,
                     "30d windows > 0 %": 100 * float((r30 > 0).mean()) if len(r30) else np.nan})
    P = pd.DataFrame(rows).set_index("pair") if rows else pd.DataFrame()
    return P, pd.DataFrame(cols)


def cmd_spread(a) -> int:
    _fmt()
    root = Path(a.data).expanduser()
    have = lambda v: {p.name.split("_funding")[0] for p in (root / v).glob("*_funding.csv.gz")}   # noqa: E731
    drop = {x.strip().upper() for x in a.exclude.split(",") if x.strip()}
    bases = [x.strip() for x in a.symbols.split(",") if x.strip()] or sorted(have(a.lagger) & have(a.leader))
    bases = [b for b in bases if b.upper() not in drop]
    P, D = spread_table(root, a.lagger, a.leader, bases, a.since)
    if not len(P):
        raise SystemExit(f"no funding files on both {a.lagger} and {a.leader} under {root}")
    book = D.mean(axis=1, skipna=True)
    print(f"SPREAD  funding only: short {a.lagger}, long {a.leader}, {len(P)} pairs, {D.index[0]:%Y-%m-%d} .. "
          f"{D.index[-1]:%Y-%m-%d}; % of notional per leg; no price gap and no costs (`book` and `margin` add them "
          f"where both venues have hourly prices).")
    print("\n1. the book (equal notional across the pairs with funding on both venues that day)")
    print(pd.DataFrame({"funding spread": _stats(book)}).T.to_string())
    print("\n2. by year")
    print(pd.DataFrame({"%/yr": 100 * book.groupby(book.index.year).mean() * 365,
                        "pairs": D.notna().sum(axis=1).groupby(D.index.year).mean()}).to_string())
    print("\n3. by pair (lowest spread first)")
    print(P.sort_values("spread%/yr").to_string())
    _save(a, f"spread_{a.lagger}_{a.leader}", P)
    return 0


# ── rotate: hold only the pairs whose funding spread has been best lately (funding only, out of sample) ─────────
def rotate_backtest(D: pd.DataFrame, lookback: int, hold: int, top: float, cost: float, min_cover: float = 0.8,
                    keep: float = 0.0) -> dict:
    """D: daily funding spread per pair (fraction of notional; NaN when the pair is not on both venues). Every `hold`
    days rank the pairs by their spread over the previous `lookback` days and hold the best `top` share of them (only
    those with a positive past spread), equal notional, for the next `hold` days. A pair that enters or leaves costs
    two trades (one per leg) at `cost` on its notional. Returns daily P&L of the selection, of every pair, and of the
    worst `top` share; turnover; and how well the past ranking predicts the next period (rank correlation)."""
    n = len(D)
    sel_d, all_d, bot_d = np.zeros(n), np.zeros(n), np.zeros(n)
    prev: set = set()
    turns, ics, held = [], [], []
    t = lookback
    while t < n:
        past, nxt = D.iloc[t - lookback:t], D.iloc[t:t + hold]
        score = past.sum()[past.notna().mean() >= min_cover]
        score = score[[c for c in score.index if nxt[c].notna().any()]]
        if not len(score):
            t += hold
            continue
        k = max(1, int(round(top * len(score))))
        rk = score.sort_values(ascending=False)
        sel = pick_with_buffer(list(rk.index), rk.to_dict(), k, int(round(keep * len(score))), prev)
        bot = list(rk.index[-k:])
        m = len(nxt)
        if sel:
            sel_d[t:t + m] = nxt[sel].mean(axis=1).fillna(0.0).to_numpy()
        all_d[t:t + m] = nxt[list(score.index)].mean(axis=1).fillna(0.0).to_numpy()
        bot_d[t:t + m] = nxt[bot].mean(axis=1).fillna(0.0).to_numpy()
        changed = len(set(sel) ^ prev)
        sel_d[t] -= changed * 2 * cost / max(len(sel), 1)
        turns.append(changed / max(len(sel), 1))
        held.append(len(sel))
        if len(score) >= 5:
            ics.append(score.rank().corr(nxt[list(score.index)].sum().rank()))
        prev = set(sel)
        t += hold
    idx = D.index[lookback:]
    return {"sel": pd.Series(sel_d[lookback:], idx), "all": pd.Series(all_d[lookback:], idx),
            "bot": pd.Series(bot_d[lookback:], idx), "turnover": float(np.mean(turns)) if turns else np.nan,
            "ic": float(np.nanmean(ics)) if ics else np.nan, "held": float(np.mean(held)) if held else np.nan}


def cmd_rotate(a) -> int:
    _fmt()
    root = Path(a.data).expanduser()
    drop = {x.strip().upper() for x in a.exclude.split(",") if x.strip()}
    lags = [x.strip() for x in a.lagger.split(",") if x.strip()]
    have = lambda v: {p.name.split("_funding")[0] for p in (root / v).glob("*_funding.csv.gz")}   # noqa: E731
    parts = []
    for lag in lags:
        bases = [x.strip() for x in a.symbols.split(",") if x.strip()] or sorted(have(lag) & have(a.leader))
        _, D = spread_table(root, lag, a.leader, [b for b in bases if b.upper() not in drop], a.since)
        parts.append(D.rename(columns=lambda c: f"{lag}:{c}") if len(lags) > 1 else D)
    D = pd.concat(parts, axis=1).sort_index()
    if not D.shape[1]:
        raise SystemExit("no pairs with funding on both venues")
    cost = a.cost_bp / 1e4
    split = pd.Timestamp(a.split) if a.split else D.index[0] + (D.index[-1] - D.index[0]) / 2
    rows = []
    for lb in (int(x) for x in a.lookbacks_d.split(",")):
        for hd in (int(x) for x in a.holds_d.split(",")):
            for tp, kp in ((float(x), float(y)) for x in a.tops.split(",") for y in a.keeps.split(",")):
                if 0 < kp <= tp:
                    continue
                r = rotate_backtest(D, lb, hd, tp, cost, keep=kp)
                s, al, bt = r["sel"], r["all"], r["bot"]
                h1, h2 = s.index < split, s.index >= split
                ann = lambda x: 100 * x.mean() * 365 if len(x) else np.nan   # noqa: E731
                rows.append({"lookback_d": lb, "hold_d": hd, "top": tp, "keep": kp, "pairs held": r["held"],
                             "selected %/yr": ann(s), "all %/yr": ann(al), "worst share %/yr": ann(bt),
                             "gain %/yr": ann(s) - ann(al), "gain 1st half": ann(s[h1]) - ann(al[h1]),
                             "gain 2nd half": ann(s[h2]) - ann(al[h2]), "turnover/rebalance": r["turnover"],
                             "rank corr": r["ic"], "selected worst_30d%": 100 * s.rolling(30).sum().min()})
    Z = pd.DataFrame(rows)
    print(f"ROTATE  funding only: short {'/'.join(lags)}, long {a.leader}; {D.shape[1]} pairs, {D.index[0]:%Y-%m-%d} .. "
          f"{D.index[-1]:%Y-%m-%d}. Every hold_d days hold the best `top` share of the pairs by their spread over the "
          f"last lookback_d days\n   (past data only), equal notional; switching costs {a.cost_bp:g} bp per side per "
          f"leg. all = every pair over the same days; worst share = the lowest-ranked `top` share (should be worse).\n"
          f"   rank corr = how well the past ranking orders the next period (0 = no information). Halves split at "
          f"{split:%Y-%m-%d}. % of notional per leg; no price gap.")
    print(Z.to_string(index=False))
    best = Z.sort_values("gain 1st half", ascending=False).iloc[0]
    print(f"\n   chosen on the first half: lookback {int(best.lookback_d)} d, hold {int(best.hold_d)} d, top "
          f"{best.top:g}, keep {best.keep:g}: gain {best['gain 1st half']:+.2f}%/yr in the first half, {best['gain 2nd half']:+.2f}%/yr in "
          f"the second (the honest number), {best['pairs held']:.0f} pairs held of {D.shape[1]}")
    _save(a, f"rotate_{'_'.join(lags)}_{a.leader}", Z.set_index(["lookback_d", "hold_d", "top", "keep"]))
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

    # 7) capacity: the synthetic candles trade 1e6 units an hour at 100 -> $2,400M a day; a pair earning 10.95% a year
    #    held at a tenth of a day's volume ($240M) makes $26.28M a year; a pair with a negative rate is not held
    tv = turnover_musd(root / "lag" / "AAA_perp1h.csv.gz", 90)
    cc = capacity_curve(pd.Series({"AAA": 10.95, "BBB": -1.0}), pd.Series({"AAA": 0.1 * tv, "BBB": 0.1 * tv}))
    oks.append((f"capacity: traded value ${tv:,.0f}M/day (expect 2,400); held {cc['pairs held']} pair, "
                f"${cc['$M/yr']:.2f}M a year (expect 1, 26.28)", abs(tv - 2400) < 1e-6 and cc["pairs held"] == 1
                and abs(cc["$M/yr"] - 26.28) < 1e-9))

    # 8) universe parsing: contracts are converted with the contract size, 1000-unit names map to the plain base
    dp = depth_usd({"bids": [[99.9, 10], [99.0, 5]], "asks": [[100.1, 10], [101.0, 5]]}, 0.1, [50])
    hx = parse_htx({"data": [{"contract_code": "PEPE-USDT", "symbol": "PEPE", "contract_size": 1000,
                              "contract_status": 1, "contract_type": "swap", "business_type": "swap"},
                             {"contract_code": "OLD-USDT", "symbol": "OLD", "contract_size": 1, "contract_status": 5}]},
                   {"ticks": [{"contract_code": "PEPE-USDT", "close": "0.00001", "amount": "2e11",
                               "trade_turnover": "2000000"}]},
                   {"data": [{"contract_code": "PEPE-USDT", "amount": "5e11", "value": "5000000"}]},
                   {"data": [{"contract_code": "PEPE-USDT", "funding_rate": "0.0001"}]})
    bx = parse_binance({"symbols": [{"symbol": "1000PEPEUSDT", "contractType": "PERPETUAL", "status": "TRADING",
                                     "baseAsset": "1000PEPE", "quoteAsset": "USDT"}]},
                       [{"symbol": "1000PEPEUSDT", "quoteVolume": "3e8", "lastPrice": "0.01"}],
                       [{"symbol": "1000PEPEUSDT", "markPrice": "0.01", "lastFundingRate": "-0.00005"}],
                       [{"symbol": "1000PEPEUSDT", "fundingIntervalHours": 4}])
    ok8 = (len(hx) == 1 and hx.base.iloc[0] == "PEPE" and abs(hx.htx_turnover_musd.iloc[0] - 2) < 1e-9
           and abs(hx.htx_oi_musd.iloc[0] - 5) < 1e-9 and abs(hx.htx_rate_bp.iloc[0] - 1) < 1e-9
           and abs(hx.htx_oi_check.iloc[0] - 1) < 1e-9 and len(bx) == 1 and bx.base.iloc[0] == "PEPE"
           and bx.bnb_interval_h.iloc[0] == 4 and abs(bx.bnb_rate_bp.iloc[0] + 0.5) < 1e-9
           and abs(dp["htx_bid50_kusd"] - 0.0999) < 1e-12 and abs(dp["htx_ask50_kusd"] - 0.1001) < 1e-12
           and abs(dp["htx_spread_bp"] - 20) < 1e-9 and _norm_base("1INCH") == "1INCH"
           and _norm_base("1MBABYDOGE") == "BABYDOGE")
    oks.append((f"universe parsing: HTX PEPE turnover ${hx.htx_turnover_musd.iloc[0]:.1f}M, OI ${hx.htx_oi_musd.iloc[0]:.1f}M, "
                f"rate {hx.htx_rate_bp.iloc[0]:.1f} bp; Binance 1000PEPE -> {bx.base.iloc[0]}, every "
                f"{bx.bnb_interval_h.iloc[0]:g} h; book within 50 bp bid ${1e3 * dp['htx_bid50_kusd']:.1f} "
                f"(expect 2.0, 5.0, 1.0; PEPE, 4; 99.9)", ok8))

    # 9) fetch parsing: a 1000-unit contract is written per coin (price / 1000, volume x 1000, same dollars)
    mp = bnb_symbols({"symbols": [{"symbol": "1000PEPEUSDC", "contractType": "PERPETUAL", "status": "TRADING",
                                   "baseAsset": "1000PEPE", "quoteAsset": "USDC"},
                                  {"symbol": "TIAUSDC", "contractType": "PERPETUAL", "status": "TRADING",
                                   "baseAsset": "TIA", "quoteAsset": "USDC"}]}, "USDC")
    kf = kline_frame([[1700000000000, "0", "0", "0", "0.012", "5000", 0, "60"],
                      [1700000000000, "0", "0", "0", "0.012", "5000", 0, "60"]], mp["PEPE"][1])
    ff = funding_frame([{"fundingTime": 1700006400000, "fundingRate": "0.0001"}, {"fundingTime": 1700006400000,
                                                                                  "fundingRate": "0.0001"}])
    ok9 = (mp == {"PEPE": ("1000PEPEUSDC", 1000.0), "TIA": ("TIAUSDC", 1.0)} and len(kf) == 1
           and abs(kf.close.iloc[0] * kf.vol.iloc[0] - 60) < 1e-9 and abs(kf.close.iloc[0] - 1.2e-5) < 1e-15
           and len(ff) == 1 and ff.rate.iloc[0] == 1e-4)
    oks.append((f"fetch parsing: 1000PEPEUSDC -> PEPE x{mp['PEPE'][1]:g}, close {kf.close.iloc[0]:.1e}, traded "
                f"${kf.close.iloc[0] * kf.vol.iloc[0]:.0f} (expect 1.2e-05, 60); duplicates dropped", ok9))

    # 10) Hyperliquid parsing and the funding-only spread: kPEPE is 1,000 PEPE; 1 bp per 8 h against 0 = 10.95%/yr
    hp = parse_hl([{"universe": [{"name": "kPEPE"}, {"name": "OLD", "isDelisted": True}]},
                   [{"funding": "0.0000125", "openInterest": "1e9", "markPx": "0.01", "dayNtlVlm": "2e7"},
                    {"funding": "0", "openInterest": "0", "markPx": "1", "dayNtlVlm": "0"}]])
    hk = hl_kline_frame([{"t": 1700000000000, "c": "12", "v": "5"}], hp.hl_mult.iloc[0] if len(hp) else 1.0)
    sp, _ = spread_table(root, "lag", "lead", ["AAA", "BBB"])
    ok10 = (len(hp) == 1 and hp.base.iloc[0] == "PEPE" and abs(hp.hl_oi_musd.iloc[0] - 10) < 1e-9
            and abs(hp.hl_rate_bp8h.iloc[0] - 1) < 1e-9 and abs(hk.close.iloc[0] - 0.012) < 1e-12
            and abs(hk.close.iloc[0] * hk.vol.iloc[0] - 60) < 1e-9 and abs(sp["spread%/yr"].iloc[0] - 10.95) < 0.05)
    oks.append((f"Hyperliquid kPEPE -> {hp.base.iloc[0]}, OI ${hp.hl_oi_musd.iloc[0]:.0f}M, rate "
                f"{hp.hl_rate_bp8h.iloc[0]:.2f} bp/8h; funding-only spread {sp['spread%/yr'].iloc[0]:.2f}%/yr "
                f"(expect PEPE, 10, 1.00; 10.95)", ok10))

    # 11) the replay splits its growth into funding, price and costs: flat prices, 1 bp per 8 h, 2x pooled
    ns.data = str(root)
    rf = run_margin(load_book(ns), 2, 24, 2, 0.01, 0.01, 3e-4, 0.0, 0.0, cross=True)
    lg = 100 * np.log(1 + rf["cap%/yr"] / 100)
    sm = rf["fund_cap%/yr"] + rf["price_cap%/yr"] - rf["costs_cap%/yr"] + rf["yield_cap%/yr"]
    oks.append((f"replay attribution: funding {rf['fund_cap%/yr']:.2f} + price {rf['price_cap%/yr']:.2f} - costs "
                f"{rf['costs_cap%/yr']:.2f} = {sm:.2f}%/yr vs log growth {lg:.2f} (expect equal; funding near 10.9)",
                abs(sm - lg) < 0.05 and abs(rf["price_cap%/yr"]) < 1e-9 and 10.0 < rf["fund_cap%/yr"] < 11.0))

    # 12) proxy: Hyperliquid = leader x a basis that moves from 1.000 to 1.004 over 4 h; rebuilt halfway = 1.002
    g12 = pd.date_range("2025-01-01", periods=48, freq="h")
    b1 = pd.Series(100.0, index=g12)
    h4 = pd.Series([100.0, 100.4], index=pd.DatetimeIndex(["2025-01-01 00:00", "2025-01-01 04:00"]))
    pr = proxy_prices(b1, h4)
    ok12 = (abs(pr.loc["2025-01-01 03:00"] - 100.0) < 1e-9 and abs(pr.loc["2025-01-01 05:00"] - 100.2) < 1e-9
            and abs(pr.loc["2025-01-01 07:00"] - 100.4) < 1e-9 and pr.index[-1] == pd.Timestamp("2025-01-01 07:00"))
    oks.append((f"proxy: basis read at each 4 h close, {pr.loc['2025-01-01 05:00']:.2f} halfway (expect 100.20)", ok12))

    # 13) rotate: one pair pays 10% a year, the other nothing, both for a year: ranking on the past holds the first
    g13 = pd.date_range("2025-01-01", periods=365, freq="D")
    D13 = pd.DataFrame({"A": 0.10 / 365, "B": 0.0}, index=g13)
    r13 = rotate_backtest(D13, 30, 30, 0.5, 0.0)
    a13, s13 = 100 * r13["all"].mean() * 365, 100 * r13["sel"].mean() * 365
    oks.append((f"rotate: selected {s13:.2f}%/yr, all {a13:.2f}% (expect 10.00, 5.00)", abs(s13 - 10) < 1e-9
                and abs(a13 - 5) < 1e-9))

    # 14) rotation in the price book: AAA pays 1 bp per 8 h, BBB nothing; the best half is AAA from the first ranking
    root14 = Path(tempfile.mkdtemp(prefix="carryrisk_"))
    for b, rr in (("AAA", 1e-4), ("BBB", 0.0)):
        _write_synth(root14, b, "lag", grid, flat, rr)
        _write_synth(root14, b, "lead", grid, flat, 0.0)
    ns14 = argparse.Namespace(lagger="lag", leader="lead", symbols="", since="", until="", data=str(root14),
                              rotate="30,7,0.5")
    B14, E14, I14 = _apply_rotate(ns14, load_book(ns14))
    R14 = pair_returns(B14)
    ann14 = 100 * _daily(_book_hourly(R14["net"], R14["a2"]), B14["grid"]).iloc[1:-1].mean() * 365
    i_a, i_b = B14["names"].index("AAA"), B14["names"].index("BBB")
    ok14 = (B14["act"][:, i_a].all() and not B14["act"][:, i_b].any() and abs(ann14 - 10.95) < 1e-6
            and I14["from"] == grid[24 * 30])
    oks.append((f"rotate in the price book: holds AAA only from day 30, {ann14:.2f}%/yr (expect 10.95)", ok14))

    # 15) buffer: held {A, B}, top 2 of 4; B slips to third: without a buffer it is swapped for C, with keep 3 it stays
    sc15 = {"A": 4.0, "C": 3.0, "B": 2.0, "D": 1.0}
    rk15 = ["A", "C", "B", "D"]
    p0, p1 = pick_with_buffer(rk15, sc15, 2, 0, {"A", "B"}), pick_with_buffer(rk15, sc15, 2, 3, {"A", "B"})
    oks.append((f"rotation buffer: without {sorted(p0)}, with keep 3 {sorted(p1)} (expect [A, C], [A, B])",
                sorted(p0) == ["A", "C"] and sorted(p1) == ["A", "B"]))

    # 16) weights: AAA earns 1 bp per 8 h, BBB nothing; AAA weighted 3:1 holds 75% of the book, capped at 60% holds 60%
    ns16 = argparse.Namespace(lagger="lag", leader="lead", symbols="", since="", until="", data=str(root14))
    B16 = load_book(ns16)
    W16 = np.ones(B16["act"].shape)
    W16[:, B16["names"].index("AAA")] = 3.0
    w75 = run_margin(B16, 2, 24, 2, 0.01, 0.01, 0.0, 0.0, 0.0, cross=True, W=W16)["fund_cap%/yr"]
    w60 = run_margin(B16, 2, 24, 2, 0.01, 0.01, 0.0, 0.0, 0.0, cross=True, W=W16, wcap=0.6)["fund_cap%/yr"]
    weq = run_margin(B16, 2, 24, 2, 0.01, 0.01, 0.0, 0.0, 0.0, cross=True)["fund_cap%/yr"]
    oks.append((f"weights: funding on capital at 2x, equal {weq:.2f}, 3:1 {w75:.2f}, 3:1 capped at 60% {w60:.2f} (expect "
                f"ratios 0.5 : 0.75 : 0.6)", abs(w75 / weq - 1.5) < 0.02 and abs(w60 / weq - 1.2) < 0.02))

    # 17) size estimate: two pairs, equal weights, each trades $2,400M a day: within a quarter day each holds $600M, so
    #     the book carries $1,200M per leg
    inv17 = investable(B16, None, 0.0, 720, 0.25)
    oks.append((f"size estimate: {inv17[-1]:,.0f} $M per leg (expect 1,200)", len(inv17) > 0 and abs(inv17[-1] - 1200) < 1e-6))

    # 18) dynamic leverage: 2,000 calm hours (+-1%), then 300 at +-2%: by the end the recent volatility is twice the
    #     typical, so 4x becomes 2x
    rr = np.where(np.arange(2300) % 2 == 0, 1.0, -1.0) * np.where(np.arange(2300) < 2000, 0.01, 0.02)
    lv = dyn_leverage(rr, rr * 0.5, 4.0, 1.0, 8.0)
    oks.append((f"dynamic leverage: calm {lv[1900]:.2f}x, after the volatility doubles {lv[2290]:.2f}x (expect 4, 2)",
                abs(lv[1900] - 4) < 0.05 and abs(lv[2290] - 2) < 0.1))

    # 19) impact: one flat pair, 2x pooled, so $K of notional per leg; daily volatility 4%, $1M traded a day on each
    #     venue, Y 0.5. $10k is 1% of a day: 0.5 x 4% x 0.1 = 20 bp per leg, 0.4% of capital to open; $40k: 0.8%
    T19 = 24 * 20
    one = lambda v: np.full((T19, 1), float(v))                   # noqa: E731
    B19 = {"grid": pd.date_range("2025-01-01", periods=T19, freq="h"), "names": ["AAA"], "PG": one(100), "PL": one(100),
           "payG": one(0), "payL": one(0), "act": np.ones((T19, 1), bool), "VG": one(0), "VL": one(0), "lagger": "lag",
           "leader": "lead", "SIG": one(0.04), "VGd": one(1e6), "VLd": one(1e6), "CAP": one(1e12)}
    e19 = [run_margin(B19, 2, 24, 2, 0.01, 0.01, 0.0, 0.0, 0.0, cross=True, K=k, Y=0.5)["_eq"].iloc[-1]
           for k in (1e4, 4e4)]
    oks.append((f"square-root impact: equity after opening $10k {e19[0]:.4f}, $40k {e19[1]:.4f} (expect 0.9960, 0.9920)",
                abs(e19[0] - 0.996) < 1e-9 and abs(e19[1] - 0.992) < 1e-9))

    # 20) fill: A, B, C rank 3, 2, 1, D has a negative spread; capacity A $1M, B $1M, C $10M, D $100M; at most 50% a
    #     pair; 2x, so the target per leg equals the capital. $0.4M: A and B half each. $4M: A 25%, B 25%, C 50%.
    #     $40M: A 2.5%, B 2.5%, C 25%, D never: 30% invested
    n20 = 4
    many = lambda v: np.tile(np.asarray(v, float), (T19, 1))      # noqa: E731
    B20 = {"grid": B19["grid"], "names": ["A", "B", "C", "D"], "PG": many([100] * n20), "PL": many([100] * n20),
           "payG": many([0] * n20), "payL": many([0] * n20), "act": np.ones((T19, n20), bool), "VG": many([0] * n20),
           "VL": many([0] * n20), "lagger": "lag", "leader": "lead", "SIG": many([0.04] * n20),
           "VGd": many([1e9] * n20), "VLd": many([1e9] * n20), "CAP": many([1e6, 1e6, 1e7, 1e8]),
           "SC": many([3, 2, 1, -1])}
    f20 = [run_margin(B20, 2, 24, 2, 0.01, 0.01, 0.0, 0.0, 0.0, cross=True, wcap=0.5, K=k, fill=True)
           for k in (4e5, 4e6, 4e7)]
    got = [(round(r["invested%"], 6), round(r["pairs_held"], 6)) for r in f20]
    oks.append((f"fill best first: (invested %, pairs) at $0.4M {got[0]}, $4M {got[1]}, $40M {got[2]} (expect (100, 2), "
                f"(100, 3), (30, 3))", got == [(100.0, 2.0), (100.0, 3.0), (30.0, 3.0)]))

    # 21) size inputs: closes alternate 100 / 101 (about +-1% an hour), 1M coins an hour: daily volatility about
    #     1% x sqrt 24 = 4.9%; about $2,412M traded a day; capacity a quarter of that
    root21 = Path(tempfile.mkdtemp(prefix="carryrisk_"))
    zig = np.where(np.arange(T) % 2 == 0, 100.0, 101.0)
    _write_synth(root21, "AAA", "lag", grid, zig, 0.0)
    _write_synth(root21, "AAA", "lead", grid, zig, 0.0)
    S21 = size_inputs(load_book(argparse.Namespace(lagger="lag", leader="lead", symbols="", since="", until="",
                                                   data=str(root21))), 0.25)
    s21, v21, c21 = S21["SIG"][-1, 0], S21["VGd"][-1, 0] / 1e6, S21["CAP"][-1, 0] / 1e6
    oks.append((f"size inputs: daily volatility {100 * s21:.2f}%, traded {v21:,.0f} $M a day, capacity {c21:,.0f} $M "
                f"(expect 4.87, 2,412, 603)", abs(s21 - 0.0487) < 0.001 and abs(v21 - 2412) < 1 and abs(c21 - 603) < 0.5))

    # 23) risk on capital: days alternate +0.2% and -0.1% (about 0.05% a day, std 0.15%): Sharpe = mean / std x sqrt 365
    g23 = pd.date_range("2025-01-01", periods=24 * 400, freq="h")
    dr = np.where(np.arange(400) % 2 == 0, 0.002, -0.001)
    e23 = pd.Series(np.repeat(np.cumprod(1 + dr), 24), index=g23)
    c23 = cap_stats(e23)
    sh = dr[1:].mean() / np.std(dr[1:], ddof=1) * np.sqrt(365)    # the first day has no return
    oks.append((f"risk on capital: Sharpe {c23['sharpe']:.2f}, worst day {c23['worst day%']:.2f}% (expect {sh:.2f}, -0.10)",
                abs(c23["sharpe"] - sh) < 1e-6 and abs(c23["worst day%"] + 0.1) < 1e-9))

    # 24) collateral yield: one flat pair, no funding, no costs; the lagger's half of the capital earns 4% a year, the
    #     leader's nothing -> about 2% a year on capital
    r24 = run_margin(B19, 2, 24, 2, 0.01, 0.01, 0.0, 0.0, 0.0, cross=True, cyield=(0.04, 0.0))
    oks.append((f"collateral yield: {r24['yield_cap%/yr']:.2f}%/yr on capital, growth {r24['cap%/yr']:.2f}% (expect about 2.00, "
                f"2.02)", abs(r24["yield_cap%/yr"] - 2.0) < 0.02 and abs(r24["cap%/yr"] - 2.02) < 0.03))

    # 26) pooled account: prices triple, so the short leg's own equity goes deeply negative and the long leg's grows;
    #     the pooled equity stays 1 and earns the blended 0.5 x 0% + 0.5 x 4% = 2% a year, not 4% on the long leg alone
    T26 = 24 * 200
    up = np.linspace(100.0, 300.0, T26)[:, None]
    B26 = dict(B19, grid=pd.date_range("2025-01-01", periods=T26, freq="h"), PG=up.copy(), PL=up.copy(),
               payG=np.zeros((T26, 1)), payL=np.zeros((T26, 1)), act=np.ones((T26, 1), bool), VG=np.zeros((T26, 1)),
               VL=np.zeros((T26, 1)), SIG=np.full((T26, 1), 0.04), VGd=np.full((T26, 1), 1e6),
               VLd=np.full((T26, 1), 1e6), CAP=np.full((T26, 1), 1e12))
    r26 = run_margin(B26, 2, 24, 2, 0.01, 0.01, 0.0, 0.0, 0.0, cross=True, cyield=(0.0, 0.04))
    oks.append((f"pooled collateral yield while one leg's equity is negative: {r26['yield_cap%/yr']:.2f}%/yr (expect 2.00)",
                abs(r26["yield_cap%/yr"] - 2.0) < 0.05))

    # 25) collateral value ratio: the 25% spike at 3x leaves the lagger 0.125 against 1.875 of notional (6.7%): no
    #     liquidation; if its collateral counts only 10%, 0.7% is below the 1% maintenance -> liquidated
    r25a = run_margin(B2, 3, 24, 2, 0.01, 0.01, 0.0, 0.0, 0.0)
    r25b = run_margin(B2, 3, 24, 2, 0.01, 0.01, 0.0, 0.0, 0.0, cratio=(0.1, 1.0))
    oks.append((f"collateral value ratio: 25% spike at 3x, liquidations with full value {r25a['liq_lag']}, counted at 10% "
                f"{r25b['liq_lag']} (expect 0, 1)", r25a["liq_lag"] == 0 and r25b["liq_lag"] == 1))

    # 22) the fill snapshot repeats the replay's rule: $4M at 2x, capacity A $1M, B $1M, C $10M -> 1, 1, 2 $M per leg
    S22 = fill_snapshot(dict(B20, THIN=B20["CAP"]), 0, 4e6, 2.0, 0.5, B20["CAP"][0])
    got22 = dict(zip(S22.pair, S22["$M/leg"].round(6)))
    oks.append((f"fill snapshot: {got22} $M per leg (expect A 1, B 1, C 2; D never)",
                got22 == {"A": 1.0, "B": 1.0, "C": 2.0}))

    for s, ok in oks:
        print(f"  {'PASS' if ok else 'FAIL'}  {s}")
    print("ALL PASS" if all(ok for _, ok in oks) else "SOME FAILED")
    return 0 if all(ok for _, ok in oks) else 1


# ── cli ────────────────────────────────────────────────────────────────────────────────────────────────────────
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("book", "margin", "stress", "exits", "size", "capacity", "universe", "fetch", "spread", "proxy",
                 "rotate", "selftest"):
        p = sub.add_parser(name)
        p.add_argument("--data", default="~/hma_data/fundspread")
        p.add_argument("--lagger", default="htx", help="venue holding the shorts")
        p.add_argument("--leader", default="binance", help="venue holding the longs")
        p.add_argument("--symbols", default="", help="base assets; default: every one with files on both venues")
        p.add_argument("--exclude", default="", help="base assets to leave out, e.g. HYPE,BTC")
        p.add_argument("--weights", default="equal", choices=["equal", "volume", "sqrtvol", "fill"],
                       help="margin: notional per pair at a reset: equal, or by the lagger's traded value over the "
                            "previous 30 days (or its square root); fill = best spread first, each pair up to "
                            "--max-weight and --cap-days of volume (needs --rotate and --capital-musd)")
        p.add_argument("--capital-musd", default="", help="margin: starting capital(s) in $M, e.g. 0.5,1,2,5,10,20,50: "
                                                          "the book at each size with the impact of its trades")
        p.add_argument("--impact", default="0,0.25,0.5", help="margin --capital-musd: square-root impact coefficient(s) Y")
        p.add_argument("--collateral-yield", default="0,0", help="margin: yield of the collateral itself, %% a year, on "
                                                                 "the lagger and the leader, e.g. 2,4 (USDC lent on "
                                                                 "Hyperliquid, a Treasury fund on Binance)")
        p.add_argument("--collateral-ratio", default="1,1", help="margin: how much of that collateral counts as margin "
                                                                 "on each venue, e.g. 1,0.95")
        p.add_argument("--max-oi", type=float, default=0.0, help="margin --weights fill: a pair's largest position as a "
                                                                  "share of its open interest, e.g. 0.1 (needs `universe`; "
                                                                  "0 = off)")
        p.add_argument("--fill-days", default="0.01,0.03,0.1,0.25", help="margin --weights fill: a pair's largest "
                                                                         "position, in days of the thinner venue's "
                                                                         "traded value (each is tried)")
        p.add_argument("--lev-dyn", default="", help="margin: LMIN,LMAX: leverage scaled down when the book's recent "
                                                     "volatility is above its past median and up when below")
        p.add_argument("--cap-days", type=float, default=0.25, help="margin: a pair's position stays within this many "
                                                                    "days of its traded value (for the size estimate)")
        p.add_argument("--max-weight", type=float, default=0.0, help="margin: one pair's largest share of the book, "
                                                                     "e.g. 0.15 (0 = no cap)")
        p.add_argument("--rotate", default="", help="book/margin/capacity: LOOKBACK_D,HOLD_D,TOP[,KEEP], e.g. 30,7,0.5,"
                                                    "0.75: hold the best TOP share by recent funding spread; a held "
                                                    "pair stays while in the best KEEP share")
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
        p.add_argument("--hold-days", default="0.1,0.25,0.5,1", help="capacity: position per pair, in days of the "
                                                                     "lagger's traded value")
        p.add_argument("--oi-share", default="0.05,0.1,0.2", help="capacity: position per pair, share of the lagger's "
                                                                  "open interest (needs universe.csv)")
        p.add_argument("--vol-days", type=int, default=90, help="capacity: days for the median traded value")
        p.add_argument("--rate", default="whole", choices=["whole", "recent"], help="capacity: each pair's rate over "
                                                                                    "its whole history or the last 365 d")
        p.add_argument("--universe", default="", help="capacity: universe.csv (default: the one under --out; "
                                                      "'none' = ignore)")
        p.add_argument("--min-oi-musd", type=float, default=1.0, help="universe: list missing symbols from this HTX "
                                                                      "open interest, $M")
        p.add_argument("--min-turnover-musd", type=float, default=0.5, help="universe: ... or this HTX 24 h turnover")
        p.add_argument("--depth-bp", default="10,50", help="universe: HTX book depth bands, bp from mid ('' = skip)")
        p.add_argument("--oi-top", type=int, default=0, help="universe: per-symbol requests for the top N by HTX "
                                                             "turnover (0 = all)")
        p.add_argument("--dump", default="", help="universe: folder for the raw API responses")
        p.add_argument("--quote", default="both", choices=["both", "USDT", "USDC"], help="fetch: which Binance perps")
        p.add_argument("--lookbacks-d", default="30,90,180", help="rotate: days of past spread used to rank")
        p.add_argument("--holds-d", default="7,30", help="rotate: days between re-rankings")
        p.add_argument("--tops", default="0.25,0.5", help="rotate: share of the pairs held")
        p.add_argument("--keeps", default="0", help="rotate: a held pair stays while it ranks within this share "
                                                    "(0 = no buffer), e.g. 0,0.75")
        p.add_argument("--venue", default="binance", choices=["binance", "hyperliquid"], help="fetch: which venue")
        p.add_argument("--hl-top", type=int, default=30, help="universe/fetch: Hyperliquid coins by open interest")
        p.add_argument("--overwrite", action="store_true", help="fetch: replace files already on disk")
    a = ap.parse_args()
    if a.out in ("", "none"):
        a.out = ""
    return {"book": cmd_book, "margin": cmd_margin, "stress": cmd_stress, "exits": cmd_exits, "size": cmd_size,
            "capacity": cmd_capacity, "universe": cmd_universe, "fetch": cmd_fetch, "spread": cmd_spread, "proxy": cmd_proxy, "rotate": cmd_rotate,
            "selftest": cmd_selftest}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
