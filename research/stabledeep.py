#!/usr/bin/env python3
"""
stabledeep.py -- wider and deeper on stablecoins: looking for a book that earns, tested so it cannot be fitted.

Every rule is chosen on 2021-2023 (UST's collapse, USDC's March 2023 break, the BUSD and TUSD years) and only then run
on 2024-2026, James's window, untouched. The whole grid is printed for both periods, with the rank correlation between
them: if what worked in 2021-2023 is not what worked later, the choice carried no information.

  spot ladders  the side set by a rule instead of a matrix: never hold the coin trading at a discount (its 30-day mean
                below 1 by more than a band; the other coin when above; both sides inside the band). Ladders scaled to
                each pair's usual spread (first level and steps in multiples of the hourly spread of its deviations
                over the past 7 days) next to James's fixed 4 bp / 1 bp; no stop, or a stop 50 / 100 bp out on the
                minute's close. Two choices on 2021-2023: with UST, and without it (an algorithmic coin, unlike
                everything in James's list). Then, on each: equal sizes, an hour-of-week correction to the mean (USDC
                mints and redeems on US banking days), 3x / 5x / 10x.
  deep buyer    unlevered limit orders far from the peg (0.5%, 1%, 2%, 4%, 8%), each filled only when a minute closes
                through it; out when a minute closes within 10 bp of the peg, after 60 days, or at a hard stop. Both
                ways: buying the coin cheap, or selling it rich (buying the quote coin cheap). UST is the case that
                never came back.
  perp spread   the same coin's USDC-margined and USDT-margined perpetuals on Binance (James's Spreads sheet): long
                one, short the other, the USDC/USDT exposure hedged with spot. It earns the funding difference and
                the gap between the perpetuals' implied USDC/USDT and spot. Thresholds chosen up to 2024, run on 2025-.

Shared with stablelab: fills only when the price trades a tick through a level, one side a minute; maker fee 0;
interest on what is borrowed; liquidation at equity < 0.05 x the position. Portfolios: equal capital in the liquid
pairs trading that day, rebalanced daily; the grid uses a bound on the intraday drawdown (the average of the pairs'
own intraday lows, never better than the truth); the final books are marked minute by minute.

  python research/stablelab.py fetch --only <the 2021-2023 pairs> --since 2020-12-01   (runs script)
  python research/stabledeep.py fetch-perps
  python research/stabledeep.py run
  python research/stabledeep.py selftest
Nothing here sends orders.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import hashlib
import io
import itertools
import sys
import time
import warnings
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

import stablelab as sl
import stablevar as sv

DEV_PAIRS = ["USDCUSDT", "BUSDUSDT", "TUSDUSDT", "USDPUSDT", "PAXUSDT", "USDCBUSD", "TUSDBUSD", "USDPBUSD", "PAXBUSD",
             "USTUSDT", "USTBUSD", "DAIUSDT", "DAIBUSD", "USDTDAI", "BUSDDAI", "FDUSDUSDT", "FDUSDBUSD"]
TEST_PAIRS = list(sv.LIQ)
JAMES = sv.JAMES
COINS = ["BTC", "ETH", "SOL", "BNB", "XRP", "DOGE"]
SHAPES = [("James 4 bp / 1 bp", "fixed", 4.0, 1.0),
          ("spread x0.5, steps x0.25", "vol", 0.5, 0.25),
          ("spread x1, steps x0.25", "vol", 1.0, 0.25),
          ("spread x1, steps x0.5", "vol", 1.0, 0.5),
          ("spread x1.5, steps x0.5", "vol", 1.5, 0.5),
          ("spread x2, steps x0.5", "vol", 2.0, 0.5),
          ("spread x2, steps x1", "vol", 2.0, 1.0)]
SIDES = [("discount rule, 1 bp band", 1.0), ("discount rule, 3 bp band", 3.0), ("both sides", None)]
GRID_LEVS = (3.0, 5.0)
GRID_STOPS = (None, 50.0, 100.0)


def grid_name(shp, sd, st) -> str:
    return f"{shp[0]} | {sd[0]} | {'no stop' if st is None else f'stop {st:g} bp'}"


GRID = {grid_name(shp, sd, st): (shp, sd, st) for shp in SHAPES for sd in SIDES for st in GRID_STOPS}
DEEP_LEVELS = (50, 100, 200, 400, 800)
YEAR_MIN = sl.YEAR_MIN


# ── the spot book ──────────────────────────────────────────────────────────────────────────────────────────────
def sim3(o, h, l, c, mean, tick: float, offs_u, unit, w, allow_long=None, allow_short=None, pess: bool = True,
         stop: float | None = None, cool: int = 0, slip_bp: float = 5.0) -> dict:
    """stablelab.simulate with sides that may change minute by minute and levels at mean +- offs_u x unit, where the
    unit may change too (a pair's spread). A position on a side that is switched off is closed at that minute's close
    less slip_bp. Stop: a minute closing stop or further against the position closes it there less slip_bp, and the
    pair rests `cool` minutes. With both sides always on (or one always on) and no stop it is stablelab.simulate."""
    n = len(c)
    offs_u = np.asarray(offs_u, dtype=float)
    D = len(offs_u)
    U = np.broadcast_to(np.asarray(unit, dtype=float), (n,))
    AL = np.ones(n, dtype=bool) if allow_long is None else np.asarray(allow_long, dtype=bool)
    AS = np.ones(n, dtype=bool) if allow_short is None else np.asarray(allow_short, dtype=bool)
    thr = tick if pess else 0.0
    with np.errstate(invalid="ignore", divide="ignore"):
        fin = np.isfinite(mean) & np.isfinite(U) & (U > 0)
        du = np.where(fin, (h - thr - mean) / np.where(fin, U, 1.0) + 1e-6, -np.inf)
        dd = np.where(fin, (mean - (l + thr)) / np.where(fin, U, 1.0) + 1e-6, -np.inf)
        nu = np.searchsorted(offs_u, du, side="right")
        nd = np.searchsorted(offs_u, dd, side="right")
        if stop is not None:
            st_up = fin & (c - mean >= stop - 1e-12)
            st_dn = fin & (mean - c >= stop - 1e-12)
        else:
            st_up = st_dn = np.zeros(n, dtype=bool)
    off = np.r_[False, (AL[1:] < AL[:-1]) | (AS[1:] < AS[:-1])]
    act = np.flatnonzero((nu >= 1) | (nd >= 1) | st_up | st_dn | off)
    sl_ = slip_bp / 1e4
    q = cash = filled = 0.0
    ns = nl = 0
    rev = stops = flats = 0
    until = -1
    ev_i, ev_q, ev_cash, ev_f, bounds = [], [], [], [], []
    for i in act:
        changed = False
        if (q > 0 and not AL[i]) or (q < 0 and not AS[i]):
            cash += q * c[i] * ((1 - sl_) if q > 0 else (1 + sl_))
            q, ns, nl = 0.0, 0, 0
            flats += 1
            changed = True
        if i >= until and fin[i]:
            u, m_ = U[i], mean[i]
            order = ("dn", "up") if c[i] >= o[i] else ("up", "dn")
            for side in order:
                if pess and changed:
                    break
                if side == "up" and (nu[i] >= 1 or st_up[i]):
                    if q > 0 and nu[i] >= 1:
                        p = round((m_ + offs_u[0] * u) / tick) * tick
                        cash += q * p
                        filled += q * p
                        q, nl, changed = 0.0, 0, True
                        rev += 1
                    if AS[i] and nu[i] >= 1 and q <= 0:
                        top = min(int(nu[i]), D)
                        if ns < top and q == 0.0:
                            bounds.append((i, cash, filled))
                        while ns < top:
                            p = round((m_ + offs_u[ns] * u) / tick) * tick
                            q -= w[ns] / p
                            cash += w[ns]
                            filled += w[ns]
                            ns += 1
                            changed = True
                    if q < 0 and st_up[i]:
                        cash += q * c[i] * (1 + sl_)
                        q, ns, changed = 0.0, 0, True
                        stops += 1
                        until = i + cool
                        break
                elif side == "dn" and (nd[i] >= 1 or st_dn[i]):
                    if q < 0 and nd[i] >= 1:
                        p = round((m_ - offs_u[0] * u) / tick) * tick
                        cash += q * p
                        filled += -q * p
                        q, ns, changed = 0.0, 0, True
                        rev += 1
                    if AL[i] and nd[i] >= 1 and q >= 0:
                        top = min(int(nd[i]), D)
                        if nl < top and q == 0.0:
                            bounds.append((i, cash, filled))
                        while nl < top:
                            p = round((m_ - offs_u[nl] * u) / tick) * tick
                            q += w[nl] / p
                            cash -= w[nl]
                            filled += w[nl]
                            nl += 1
                            changed = True
                    if q > 0 and st_dn[i]:
                        cash += q * c[i] * (1 - sl_)
                        q, nl, changed = 0.0, 0, True
                        stops += 1
                        until = i + cool
                        break
        if changed:
            ev_i.append(i)
            ev_q.append(q)
            ev_cash.append(cash)
            ev_f.append(filled)
    Q, CA, F = np.zeros(n), np.zeros(n), np.zeros(n)
    if ev_i:
        ix = np.searchsorted(np.array(ev_i), np.arange(n), side="right") - 1
        has = ix >= 0
        Q[has] = np.array(ev_q)[ix[has]]
        CA[has] = np.array(ev_cash)[ix[has]]
        F[has] = np.array(ev_f)[ix[has]]
    return {"q": Q, "cash": CA, "filled": F, "reversals": rev, "bounds": bounds, "stops": stops, "side flats": flats}


def discount_sides(c: pd.Series, band_bp: float | None, days: float = 30.0) -> tuple[np.ndarray, np.ndarray]:
    """(allow long, allow short) per minute, set at each day's start from the past `days` mean: never hold the coin
    at a discount. Mean below 1 - band: the base coin is the cheap one, short only; above 1 + band: long only (never
    hold the quote coin); inside: both. band None: both always."""
    n = len(c)
    if band_bp is None:
        return np.ones(n, dtype=bool), np.ones(n, dtype=bool)
    m = sl.rolling_mean(c, days)
    md = pd.Series(m, index=c.index).groupby(c.index.floor("D")).transform("first").to_numpy()
    d = band_bp * 1e-4
    ok = np.isfinite(md)
    disc = ok & (md < 1 - d)
    prem = ok & (md > 1 + d)
    band = ok & ~disc & ~prem
    return prem | band, disc | band


def james_sides(sym: str, n: int, flip: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
    s = (flip or {}).get(sym, JAMES.get(sym, "both"))
    return np.full(n, s in ("LONG", "both", "EITHER")), np.full(n, s in ("SHORT", "both", "EITHER"))


def spread_unit(c: pd.Series, mean_full: np.ndarray, tick: float, days: int = 7) -> np.ndarray:
    """The pair's usual spread: the standard deviation of its hourly deviation from the mean over the past `days`
    (past hours only), in price; never below a tick."""
    dev = pd.Series(c.to_numpy() - mean_full, index=c.index).resample("1h").last()
    sd = dev.rolling(days * 24, min_periods=days * 12).std().shift(1)
    u = sd.reindex(c.index.floor("h")).to_numpy()
    return np.where(np.isfinite(u), np.maximum(u, tick), np.nan)


def how_offset(c: pd.Series, mean_full: np.ndarray, weeks: int = 4) -> np.ndarray:
    """Hour-of-week correction to the mean: the pair's average deviation in the same hour of the week over the past
    `weeks` weeks (past weeks only), in price."""
    dev = pd.Series(c.to_numpy() - mean_full, index=c.index).resample("1h").mean()
    key = dev.index.dayofweek * 24 + dev.index.hour
    off = dev.groupby(key).transform(lambda x: x.rolling(weeks, min_periods=2).mean().shift(1))
    return off.reindex(c.index.floor("h")).fillna(0.0).to_numpy()


def ladder_for(shape: tuple, tick: float, unit_vol: np.ndarray) -> tuple[np.ndarray, object]:
    _, kind, a, b = shape
    if kind == "fixed":
        step = max(b * 1e-4, tick)
        return a * 1e-4 / step + np.arange(10.0), step
    return a + b * np.arange(10.0), unit_vol


def day_marks(eq: np.ndarray, idx: pd.DatetimeIndex, liq_t=None) -> pd.DataFrame:
    s = pd.Series(eq, index=idx)
    g = s.groupby(idx.floor("D"))
    m = pd.DataFrame({"close": g.last(), "low": g.min()})
    if liq_t is not None:
        m = m[m.index <= liq_t.floor("D")]
    return m


def port_lite(marks: list[pd.DataFrame]) -> dict:
    """Equal capital in the pairs with marks that day, rebalanced daily. The intraday drawdown uses the average of the
    pairs' own intraday lows (their lows need not come at the same minute, so the truth is never worse)."""
    marks = [m for m in marks if len(m)]
    if not marks:
        return {}
    R, L = {}, {}
    for k, m in enumerate(marks):
        prev = m["close"].shift(1).fillna(1.0)
        R[k] = m["close"] / prev - 1
        L[k] = m["low"] / prev - 1
    R = pd.DataFrame(R).sort_index()
    L = pd.DataFrame(L).reindex(R.index)
    r = R.mean(axis=1).fillna(0.0)
    lo = L.mean(axis=1).fillna(0.0)
    eq = (1 + r).cumprod()
    prev = eq.shift(1).fillna(1.0)
    low_eq = (prev * (1 + lo)).to_numpy()
    peak = np.maximum.accumulate(np.r_[1.0, eq.to_numpy()])[:-1]
    st = sl.stats_eq(pd.concat([pd.Series([1.0], index=[eq.index[0] - pd.Timedelta(days=1)]), eq]))
    dd = 100 * min((low_eq / peak - 1).min(), (eq.to_numpy() / np.maximum.accumulate(eq.to_numpy()) - 1).min())
    yr = st.get("%/yr", np.nan)
    return {"%/yr": yr, "DD% bound": dd, "sharpe": st.get("sharpe", np.nan),
            "calmar": yr / max(abs(dd), 0.5) if np.isfinite(yr) else np.nan,
            "pairs": float(R.notna().sum(axis=1).median())}


# ── the deep buyer ─────────────────────────────────────────────────────────────────────────────────────────────
def deep_book(c: np.ndarray, levels_bp=DEEP_LEVELS, side: str = "buy", exit_bp: float = 10.0,
              max_min: int = 60 * 1440, stop_bp: float | None = None, slip_bp: float = 5.0,
              rate: float = 5.0) -> tuple[np.ndarray, list]:
    """Unlevered orders around the peg 1.0000. side "buy": buy the coin at 1 - L for each level L, each filled only
    when a minute closes at or below it (at the level's price: the orders rest before the price gets there); "sell": sell it at 1 + L,
    borrowing it (interest on the short). Out at the first close within exit_bp of the peg (at that price), after
    max_min minutes or at the first close beyond stop_bp (at the close less slip_bp); after a stop or the time limit,
    nothing until the price is back inside the first level (and nothing at the start until it is inside). Each episode stakes the equity at its start, equal parts
    per level. Returns the equity per minute and the episodes."""
    n = len(c)
    sg = 1.0 if side == "buy" else -1.0
    P = 1 - sg * np.asarray(levels_bp, dtype=float) * 1e-4
    nL = len(P)
    ex_px = 1 - sg * exit_bp * 1e-4
    st_px = None if stop_bp is None else 1 - sg * stop_bp * 1e-4
    trig = np.flatnonzero((sg * (P[0] - c) >= -1e-12) & np.isfinite(c))
    eq = np.ones(n)
    E = 1.0
    eps = []
    armed = np.flatnonzero(sg * (c - P[0]) > 0)
    i = int(armed[0]) if len(armed) else n
    while True:
        k = np.searchsorted(trig, i)
        if k >= len(trig):
            break
        t0 = int(trig[k])
        eq[i:t0] = E
        end_lim = min(n, t0 + max_min + 1)
        seg = c[t0:end_lim]
        back = np.flatnonzero(sg * (seg - ex_px) >= -1e-12)
        back = back[back >= 1]
        stp = np.flatnonzero(sg * (st_px - seg) >= -1e-12) if st_px is not None else np.array([], dtype=int)
        cands = [(int(back[0]), "back to peg")] if len(back) else []
        if len(stp):
            cands.append((int(stp[0]), "hard stop"))
        if t0 + max_min < n:
            cands.append((max_min, "60 days"))
        if cands:
            j_end, why = min(cands)
        else:
            j_end, why = len(seg) - 1, "open at the end"
        L = j_end + 1
        qv, sv_ = np.zeros(L), np.zeros(L)
        spent = 0.0
        nfill = 0
        for lv in range(nL):
            hit = np.flatnonzero(sg * (P[lv] - seg[:L]) >= -1e-12)
            if len(hit):                                 # resting before the price crossed it: its own price
                qv[hit[0]] += (E / nL) / P[lv]
                sv_[hit[0]] += E / nL
                spent += E / nL
                nfill += 1
        qcum = np.cumsum(qv)
        cumspent = np.cumsum(sv_)
        if sg > 0:
            path = E - cumspent + qcum * seg[:L]
        else:                                            # short: proceeds in cash, buy back at the price, interest
            interest = np.cumsum(qcum * seg[:L]) * rate / 100 / YEAR_MIN
            path = E + cumspent - qcum * seg[:L] - interest
        if why == "back to peg":
            px = ex_px
        elif why == "open at the end":
            px = seg[j_end]
        else:
            px = seg[j_end] * (1 - sg * slip_bp / 1e4)
        if sg > 0:
            E_new = E - spent + qcum[-1] * px
        else:
            E_new = E + spent - qcum[-1] * px - (interest[-1] if L else 0.0)
        path[-1] = E_new
        eq[t0:t0 + L] = np.maximum(path, 0.0)
        eps.append({"start": t0, "end": t0 + j_end, "why": why, "levels": nfill,
                    "worst close": float(seg[:L].min() if sg > 0 else seg[:L].max()),
                    "pnl %": 100 * (E_new / E - 1), "days": j_end / 1440})
        E = max(E_new, 0.0)
        i = t0 + L
        if E <= 0:
            break
        if why in ("hard stop", "60 days"):               # re-armed only once the price is back inside the first level
            good = np.flatnonzero(sg * (c[i:] - P[0]) > 0)
            if not len(good):
                break
            eq[i:i + good[0]] = E
            i += int(good[0])
    eq[i:] = E
    return eq, eps


# ── the perpetual spread ───────────────────────────────────────────────────────────────────────────────────────
def fetch_k(sym: str, interval: str, stamp: str, root: Path, base: str, timeout: float, tries: int) -> str:
    name = f"{sym}-{interval}-{stamp}.zip"
    dest = root / sym / name
    if dest.exists():
        return "have"
    url = f"{base}/monthly/klines/{sym}/{interval}/{name}"
    body = sl._get(url, timeout, tries)
    if body is None:
        return "missing"
    chk = sl._get(url + ".CHECKSUM", timeout, tries)
    if chk is not None and hashlib.sha256(body).hexdigest() != chk.decode().split()[0].strip().lower():
        raise RuntimeError(f"{name}: checksum mismatch")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    tmp.write_bytes(body)
    tmp.replace(dest)
    return "ok"


def load_k(root: Path, sym: str, interval: str, cache: Path) -> pd.DataFrame | None:
    files = sorted((root / sym).glob(f"{sym}-{interval}-*.zip"))
    if not files:
        return None
    cf_ = cache / f"{sym}_{interval}_{len(files)}.npz"
    if cf_.exists():
        z = np.load(cf_)
        return pd.DataFrame({"c": z["c"], "qv": z["qv"]}, index=pd.to_datetime(z["t"], unit="ms"))
    T, C, Q = [], [], []
    for f in files:
        try:
            with zipfile.ZipFile(f) as z:
                text = z.read(next(x for x in z.namelist() if x.endswith(".csv"))).decode()
        except (zipfile.BadZipFile, StopIteration, OSError):
            continue
        for r in csv.reader(io.StringIO(text)):
            if not r or not r[0].isdigit():
                continue
            t = int(r[0])
            T.append(t // 1000 if t > 10**14 else t)
            C.append(float(r[4]))
            Q.append(float(r[7]))
    t = np.array(T, dtype=np.int64)
    o = np.argsort(t, kind="stable")
    keep = np.r_[True, np.diff(t[o]) > 0]
    o = o[keep]
    cache.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cf_, t=t[o], c=np.array(C)[o], qv=np.array(Q)[o])
    return pd.DataFrame({"c": np.array(C)[o], "qv": np.array(Q)[o]}, index=pd.to_datetime(t[o], unit="ms"))


def perp_frame(A: pd.DataFrame, B: pd.DataFrame, s: pd.Series, fa: tuple, fb: tuple) -> pd.DataFrame:
    """Bars where both perpetuals and spot USDC/USDT closed. For a book long the USDC perpetual and short the USDT
    perpetual, one unit of notional (USDT), rebalanced each bar: the bar's P&L without and with a spot USDC/USDT hedge,
    the funding it receives (USDT perp's prints minus USDC perp's, in the bar they fall in), and the gap between the
    perpetuals' implied USDC/USDT (A / B) and spot, bp."""
    j = pd.concat({"A": A["c"], "B": B["c"], "s": s, "qvA": A["qv"], "qvB": B["qv"]}, axis=1, join="inner").dropna()
    a, b, sp = (j[k].to_numpy() for k in ("A", "B", "s"))
    pair = np.r_[0.0, (b[1:] - b[:-1]) * sp[1:] / a[:-1] - (a[1:] / a[:-1] - 1)]
    hedge = np.r_[0.0, sp[1:] / sp[:-1] - 1]
    t = j.index.as_unit("ms").asi8

    def per_bar(ft, fr):
        out = np.zeros(len(t))
        if len(ft):
            k = np.searchsorted(t, ft, side="right") - 1
            ok = (k >= 0) & (ft <= t[-1] + 5 * 60_000)
            np.add.at(out, k[ok], fr[ok])
        return out
    j["pair"] = pair
    j["hedged"] = pair + hedge
    j["fund"] = per_bar(*fa) - per_bar(*fb)
    j["fA"], j["fB"] = per_bar(*fa), per_bar(*fb)
    j["gap"] = (a / (b * sp) - 1) * 1e4
    # trailing 7-day funding difference, bp a day, from prints before the bar starts
    ft_all = np.r_[fa[0], fb[0]]
    fr_all = np.r_[fa[1], -fb[1]]
    o = np.argsort(ft_all)
    ft_all, cs = ft_all[o], np.r_[0.0, np.cumsum(fr_all[o])]
    hi = np.searchsorted(ft_all, t, side="left")
    lo = np.searchsorted(ft_all, t - 7 * 86_400_000, side="left")
    j["fsig"] = (cs[hi] - cs[lo]) / 7 * 1e4
    return j


def perp_positions(j: pd.DataFrame, mode: str, par: float) -> np.ndarray:
    """+1 = long the USDC perpetual and short the USDT one (receives USDT funding minus USDC funding, gains when the
    gap closes from above); -1 the reverse. Decided at a bar's close for the next bar."""
    n = len(j)
    if mode == "long USDC perp":
        return np.ones(n)
    if mode == "long USDT perp":
        return -np.ones(n)
    if mode == "funding":
        f = j["fsig"].to_numpy()
        return np.where(f > par, 1.0, np.where(f < -par, -1.0, 0.0))
    if mode == "gap":
        g = j["gap"].to_numpy()
        x = np.zeros(n)
        cur = 0.0
        for i in range(n):
            gi = g[i]
            if cur == 0:
                cur = 1.0 if gi > par else (-1.0 if gi < -par else 0.0)
            elif cur > 0:
                cur = -1.0 if gi < -par else (0.0 if gi < par / 2 else 1.0)
            else:
                cur = 1.0 if gi > par else (0.0 if gi > -par / 2 else -1.0)
            x[i] = cur
        return x
    raise ValueError(mode)


def perp_pnl(j: pd.DataFrame, x: np.ndarray, hedged: bool, cost_bp: float) -> pd.Series:
    """P&L per bar on one unit of notional: yesterday's position times the bar's move and funding, less cost_bp a
    leg on each change (two perpetuals, and spot when hedged)."""
    xp = np.r_[0.0, x[:-1]]
    legs = 3 if hedged else 2
    move = j["hedged" if hedged else "pair"].to_numpy()
    pnl = xp * (move + j["fund"].to_numpy()) - np.abs(np.diff(np.r_[0.0, x])) * legs * cost_bp / 1e4
    return pd.Series(pnl, index=j.index)


def daily_stats(p: pd.Series, lev: float = 1.0) -> dict:
    d = p.groupby(p.index.floor("D")).sum()
    if len(d) < 30:
        return {}
    eq = (1 + lev * d).cumprod()
    st = sl.stats_eq(pd.concat([pd.Series([1.0], index=[d.index[0] - pd.Timedelta(days=1)]), eq]))
    return {"%/yr": st.get("%/yr", np.nan), "maxDD%": st.get("maxDD%", np.nan), "sharpe": st.get("sharpe", np.nan),
            "days": len(d)}


# ── commands ───────────────────────────────────────────────────────────────────────────────────────────────────
def cmd_fetch_perps(a) -> int:
    root = Path(a.root).expanduser()
    syms = [f"{x}USDT" for x in COINS] + [f"{x}USDC" for x in COINS]
    months, d = [], pd.Timestamp(a.perp_since).to_period("M")
    while d <= pd.Timestamp(a.to).to_period("M"):
        months.append(str(d))
        d += 1
    print(f"FETCH  {len(syms)} perpetuals x {len(months)} months: 5-minute klines and funding from Binance Vision",
          flush=True)
    jobs, status, failed, have = {}, {}, [], {s: 0 for s in syms}
    with cf.ThreadPoolExecutor(max_workers=a.jobs) as pool:
        for s in syms:
            for m in months:
                jobs[pool.submit(fetch_k, s, "5m", m, root / "perp5m", a.fut_url, a.timeout, a.tries)] = (s, m, "k")
                jobs[pool.submit(sl.fetch_fund, s, m, root / "perpfund", a.timeout, a.tries, a.fut_url)] = (s, m, "f")
        for n_, f in enumerate(cf.as_completed(jobs), 1):
            s, m, kind = jobs[f]
            try:
                st = f.result()
            except (RuntimeError, OSError) as e:
                st = "failed"
                failed.append(f"{s} {m} {kind}: {e}")
            status[st] = status.get(st, 0) + 1
            if kind == "k" and st in ("ok", "have"):
                have[s] += 1
            if n_ % 200 == 0 or n_ == len(jobs):
                print(f"  {n_}/{len(jobs)}: {dict(sorted(status.items()))}", flush=True)
    for s in syms:
        print(f"  {s:<9} {have[s]:>3} months of klines")
    if failed:
        print("FAILED: " + "; ".join(failed[:10]), file=sys.stderr)
    return 1 if failed else 0


def load_spot(a, sym: str) -> pd.DataFrame | None:
    root = Path(a.root).expanduser()
    return sl.load_pair(root / "spot1m", sym, root / "cache")


def run_period(a, pairs: list[str], start: pd.Timestamp, end: pd.Timestamp, label: str, store: dict,
               exact: sv.Port | None = None, extra: list | None = None) -> None:
    """The whole grid of shapes x sides on one period's pairs; day marks into store[(config, lev)]; the extra books
    (stage 2, James, the FDUSD flip) too, and into the minute-marked portfolio if given."""
    for sym in pairs:
        df = load_spot(a, sym)
        if df is None:
            print(f"   {label} {sym}: no data")
            continue
        df = df[(df.index >= start - pd.Timedelta(days=40)) & (df.index <= end + pd.Timedelta(days=1))]
        live = np.asarray((df.index >= start) & (df.index < end + pd.Timedelta(days=1)))
        if live.sum() < 30 * 1440:
            print(f"   {label} {sym}: under 30 days")
            continue
        idx = df.index
        o, h, l, c = (df[k].to_numpy() for k in ("o", "h", "l", "c"))
        tick = sl.tick_size(c[live])
        m7 = sl.rolling_mean(df["c"], 7.0)
        mean = np.where(live, m7, np.nan)
        uvol = spread_unit(df["c"], m7, tick)
        dvol = df["qv"][live].groupby(idx[live].floor("D")).sum().median()
        thin = 5e6 > 0.2 * dvol
        t0 = time.time()
        sides_cache = {b: discount_sides(df["c"], b) for _, b in SIDES}
        on_days = pd.Series(sides_cache[1.0][0] & ~sides_cache[1.0][1], index=idx)[live]
        sh_days = pd.Series(sides_cache[1.0][1] & ~sides_cache[1.0][0], index=idx)[live]
        print(f"   {label} {sym}: {idx[live][0]:%Y-%m-%d} .. {idx[live][-1]:%Y-%m-%d}, tick {tick:g}, median spread "
              f"{1e4 * np.nanmedian(uvol[live]):.2f} bp, daily volume ${dvol / 1e6:,.1f}M{' THIN (left out)' if thin else ''}; "
              f"discount rule (1 bp): long only {100 * on_days.mean():.0f}% of the time, short only "
              f"{100 * sh_days.mean():.0f}%", flush=True)
        rows = []
        books = list(extra) if extra else [(shp, sd, {"name": nm, "stop": st}) for nm, (shp, sd, st) in GRID.items()]
        for shp, sd, opt in books:
            opt = opt or {}
            offs, unit = ladder_for(shp, tick, uvol)
            if "james" in opt:
                al, as_ = james_sides(sym, len(c), opt.get("flip"))
            else:
                al, as_ = sides_cache[sd[1]] if sd[1] in sides_cache else discount_sides(df["c"], sd[1])
            mn = mean + how_offset(df["c"], m7) if opt.get("how") else mean
            w = sl.ladder_weights(10, "flat" if opt.get("flat") else "ratchet")
            stop = opt.get("stop")
            sim = sim3(o, h, l, c, mn, tick, offs, unit, w, al, as_, True, None if stop is None else stop * 1e-4,
                       int(a.cool_hours * 60), a.slip_bp)
            name = opt.get("name") or f"{shp[0]} | {sd[0]}"
            yrs = max(live.sum() / YEAR_MIN, 1e-9)
            row = {"book": name, "reversals/yr": sim["reversals"] / yrs}
            for L in opt.get("levs", GRID_LEVS):
                eq, liq = sl.equity(sim, c, L, a.fee, a.rate, a.maint)
                liq_t = idx[liq] if liq >= 0 and live[liq] else None
                if not thin:
                    store.setdefault((name, L), []).append((sym, day_marks(eq[live], idx[live], liq_t)))
                    if exact is not None and opt.get("exact"):
                        exact.add((name, L), idx[live], eq[live], liq_t)
                st = sl.stats_eq(sl.daily(eq[live], idx[live]))
                row[f"{L:g}x %/yr"] = st.get("%/yr", np.nan)
                row[f"{L:g}x DD%"] = sl.minute_dd(eq[live])
                row[f"{L:g}x liq"] = f"{liq_t:%y-%m-%d}" if liq_t is not None else ""
            rows.append(row)
        if a.verbose:
            print(pd.DataFrame(rows).to_string(index=False))
        print(f"      ({time.time() - t0:,.0f} s)", flush=True)


def cmd_run(a) -> int:
    pd.set_option("display.width", 260)
    pd.set_option("display.max_columns", 40)
    pd.set_option("display.max_colwidth", 60)
    pd.set_option("display.float_format", lambda x: f"{x:,.2f}")
    t_0 = time.time()
    dev0, dev1 = pd.Timestamp(a.dev_start), pd.Timestamp(a.dev_end)
    te0, te1 = pd.Timestamp(a.test_start), pd.Timestamp(a.to)
    dev_pairs = [s.strip() for s in a.dev_pairs.split(",") if s.strip()]
    test_pairs = [s.strip() for s in a.test_pairs.split(",") if s.strip()]
    print(f"STABLEDEEP  choose on {a.dev_start} .. {a.dev_end}, test on {a.test_start} .. {a.to}. Pessimistic fills; "
          f"maker fee {a.fee:g} bp; interest {a.rate:g}%/yr on what is borrowed; liquidation at equity < {a.maint:g} x "
          f"the position; exits on a switched-off side or a stop pay {a.slip_bp:g} bp. ({time.strftime('%H:%M:%S')})",
          flush=True)

    # 1. the grid on both periods
    print("\n1. SPOT LADDERS: every shape x side rule x stop on both periods (pairs too thin for $1M at 5x are left out "
          "of the portfolios)")
    dev_store, test_store = {}, {}
    run_period(a, dev_pairs, dev0, dev1, "dev ", dev_store)
    run_period(a, test_pairs, te0, te1, "test", test_store)

    def ms(lst, ust=True):
        return [m for sym_, m in lst if ust or not sym_.startswith("UST")]
    rows = []
    for (name, L) in sorted(dev_store):
        d = port_lite(ms(dev_store[(name, L)]))
        x = port_lite(ms(dev_store[(name, L)], ust=False))
        t = port_lite(ms(test_store.get((name, L), [])))
        shp_, sd_, st_ = GRID[name]
        rows.append({"book": name, "lev": f"{L:g}x", "side": sd_[0], "stop": "none" if st_ is None else f"{st_:g} bp",
                     "dev %/yr": d.get("%/yr"), "dev DD%": d.get("DD% bound"), "dev calmar": d.get("calmar"),
                     "dev ex-UST %/yr": x.get("%/yr"), "ex-UST DD%": x.get("DD% bound"),
                     "ex-UST calmar": x.get("calmar"), "test %/yr": t.get("%/yr"), "test DD%": t.get("DD% bound"),
                     "test sharpe": t.get("sharpe"), "test calmar": t.get("calmar")})
    G = pd.DataFrame(rows)
    if G.empty:
        print("   no portfolio (no liquid pairs)")
        summary, picks = [], []
    else:
        cols = ["book", "lev", "dev %/yr", "dev DD%", "dev calmar", "dev ex-UST %/yr", "ex-UST DD%", "ex-UST calmar",
                "test %/yr", "test DD%", "test sharpe", "test calmar"]
        print(f"\n   {len(G)} books. Portfolios: equal capital in the liquid pairs; DD% = bound on the intraday drawdown; "
              f"calmar = %/yr over |DD|. ex-UST: 2021-2023 without UST/USDT and UST/BUSD (an algorithmic coin, unlike "
              f"everything in James's list)")
        print("\n   the 20 best on 2021-2023 with UST:")
        print(G.sort_values("dev calmar", ascending=False)[cols].head(20).to_string(index=False))
        print("\n   the 20 best on 2021-2023 without UST:")
        print(G.sort_values("ex-UST calmar", ascending=False)[cols].head(20).to_string(index=False))
        print("\n   by side rule and stop, 5x: the median over the 7 ladder shapes (patterns, not single winners)")
        g5 = G[G["lev"] == "5x"].groupby(["side", "stop"])[["dev %/yr", "dev DD%", "dev ex-UST %/yr", "ex-UST DD%",
                                                             "test %/yr", "test DD%", "test sharpe"]].median()
        print(g5.to_string())
        for lab, col in (("with UST", "dev calmar"), ("without UST", "ex-UST calmar")):
            ok = G.dropna(subset=[col, "test calmar"])
            if len(ok) > 3:
                rc = ok[col].rank().corr(ok["test calmar"].rank())
                print(f"   rank correlation of calmar, 2021-2023 {lab} against 2024-2026, over {len(ok)} books: {rc:.2f} "
                      f"(near 0 or below: what worked first said nothing about later)")
        picks = []
        for tag, col, ust in (("A", "dev calmar", True), ("B", "ex-UST calmar", False)):
            b = G.sort_values(col, ascending=False).head(1)
            if len(b) and np.isfinite(b.iloc[0][col]):
                picks.append((tag, b.iloc[0]["book"], float(b.iloc[0]["lev"][:-1]), col, ust))
                print(f"   choice {tag} (best on 2021-2023 {'with' if ust else 'without'} UST): {b.iloc[0]['book']}, "
                      f"{b.iloc[0]['lev']}{'' if b.iloc[0]['dev %/yr' if ust else 'dev ex-UST %/yr'] > 0 else '  -- it still lost money then'}")

        # 2. variants of each choice, still chosen on 2021-2023
        print("\n2. VARIANTS OF EACH CHOICE (equal sizes, hour-of-week mean), 3x / 5x / 10x, chosen on 2021-2023 by the "
              "same yardstick")
        finals = []
        for tag, name, lev, col, ust in picks:
            shp, sd, st = GRID[name]
            var = [(shp, sd, {"name": f"{tag}", "stop": st, "levs": (3.0, 5.0, 10.0)}),
                   (shp, sd, {"name": f"{tag}, equal sizes", "stop": st, "flat": True, "levs": (3.0, 5.0, 10.0)}),
                   (shp, sd, {"name": f"{tag}, hour-of-week mean", "stop": st, "how": True, "levs": (3.0, 5.0, 10.0)})]
            d2 = {}
            run_period(a, dev_pairs, dev0, dev1, "dev ", d2, None, var)
            vr = []
            for (vn, L), lst in sorted(d2.items()):
                d = port_lite(ms(lst, ust))
                vr.append({"book": vn, "lev": f"{L:g}x", "%/yr": d.get("%/yr"), "DD%": d.get("DD% bound"),
                           "sharpe": d.get("sharpe"), "calmar": d.get("calmar")})
            V = pd.DataFrame(vr).sort_values("calmar", ascending=False)
            print(f"   choice {tag}: {name}; 2021-2023 {'with' if ust else 'without'} UST")
            print(V.to_string(index=False))
            vname, vlev = V.iloc[0]["book"], float(V.iloc[0]["lev"][:-1])
            vopt = next(v[2] for v in var if v[2]["name"] == vname)
            finals.append((tag, name, vname, vlev, vopt, shp, sd, V.iloc[0].to_dict()))
            print(f"   final {tag}: {name}; {vname}, {vlev:g}x")

        # 3. the final choices on 2024-2026, minute by minute, against James's book and the FDUSD flip
        print("\n3. 2024-2026, UNTOUCHED: the final choices against James's book as written and with FDUSD/USDT short, "
              "portfolios marked minute by minute (equal capital in his six liquid pairs, rebalanced daily)")
        exact = sv.Port(te0.floor("D"), te1 + pd.Timedelta(days=1))
        fin = [(shp, sd, {**vopt, "name": f"final {tag}", "levs": (vlev,), "exact": True})
               for tag, name, vname, vlev, vopt, shp, sd, _ in finals]
        fin += [(SHAPES[0], SIDES[2], {"name": "James as written", "james": True, "levs": (5.0, 10.0), "exact": True}),
                (SHAPES[0], SIDES[2], {"name": "James, FDUSD/USDT short", "james": True,
                                       "flip": {"FDUSDUSDT": "SHORT"}, "levs": (5.0, 10.0), "exact": True})]
        run_period(a, test_pairs, te0, te1, "test", {}, exact, fin)
        rows = [{"book": k[0], "lev": f"{k[1]:g}x", **exact.report(k)} for k in exact.S]
        if rows:
            print(pd.DataFrame(rows).to_string(index=False))
        summary = []
        for tag, name, vname, vlev, vopt, shp, sd, dv in finals:
            if (f"final {tag}", vlev) in exact.S:
                tv = exact.report((f"final {tag}", vlev))
                summary.append({"family": f"spot ladder {tag}: {name}; {vname}, {vlev:g}x", "dev %/yr": dv.get("%/yr"),
                                "dev DD%": dv.get("DD%"), "dev sharpe": dv.get("sharpe"), "test %/yr": tv.get("%/yr"),
                                "test DD%": tv.get("maxDD% minute"), "test sharpe": tv.get("sharpe (daily)")})
        for key in (("James as written", 5.0), ("James, FDUSD/USDT short", 5.0), ("James, FDUSD/USDT short", 10.0)):
            if key in exact.S:
                tv = exact.report(key)
                summary.append({"family": f"{key[0]}, {key[1]:g}x (no 2021-2023 version)", "test %/yr": tv.get("%/yr"),
                                "test DD%": tv.get("maxDD% minute"), "test sharpe": tv.get("sharpe (daily)")})

    # 4. the deep buyer
    print(f"\n4. DEEP BUYER: unlevered orders {', '.join(f'{x / 100:g}%' for x in DEEP_LEVELS)} from the peg, filled only "
          f"on a minute's close through them; out within 10 bp of the peg, after 60 days or at a hard stop; each pair "
          f"and side on its own capital")
    ev_rows, deep_marks = [], {}
    for sym in sorted(set(dev_pairs) | set(test_pairs)):
        df = load_spot(a, sym)
        if df is None:
            continue
        for lab, p0, p1 in (("dev", dev0, dev1), ("test", te0, te1)):
            d_ = df[(df.index >= p0) & (df.index < p1 + pd.Timedelta(days=1))]
            if len(d_) < 30 * 1440:
                continue
            c = d_["c"].to_numpy()
            for side, stop in itertools.product(("buy", "sell"), (None, 3000.0)):
                eq, eps = deep_book(c, DEEP_LEVELS, side, 10.0, 60 * 1440, stop, a.slip_bp, a.rate)
                key = (lab, side, stop)
                deep_marks.setdefault(key, []).append(day_marks(eq, d_.index))
                if stop is None:
                    for e in eps:
                        ev_rows.append({"period": lab, "pair": sym, "side": side,
                                        "from": f"{d_.index[e['start']]:%Y-%m-%d %H:%M}", "days": e["days"],
                                        "levels filled": e["levels"], "worst close": e["worst close"],
                                        "out": e["why"], "pnl %": e["pnl %"]})
    if ev_rows:
        E = pd.DataFrame(ev_rows)
        E["far bp"] = (E["worst close"] - 1).abs() * 1e4
        print("   every episode that reached 0.5% from the peg (no hard stop), the deepest first:")
        print(E.sort_values("far bp", ascending=False).drop(columns=["far bp"]).head(40).to_string(index=False))
        print(f"   ({len(E)} episodes; {int((E['pnl %'] < 0).sum())} lost money)")
    drow = []
    for (lab, side, stop), m in sorted(deep_marks.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2] or 0)):
        d = port_lite(m)
        drow.append({"period": lab, "side": side, "hard stop": "30%" if stop else "none", "%/yr": d.get("%/yr"),
                     "DD% bound": d.get("DD% bound"), "sharpe": d.get("sharpe"), "pairs": d.get("pairs")})
    if drow:
        print("   portfolios: equal capital in every pair trading that day (all pairs: deep fills come in crises, when "
              "even thin pairs trade); the capital sits idle between episodes")
        print(pd.DataFrame(drow).to_string(index=False))
        for side in ("buy",):
            d_ = port_lite(deep_marks.get(("dev", side, 3000.0), []))
            t_ = port_lite(deep_marks.get(("test", side, 3000.0), []))
            summary.append({"family": "deep buyer, buy side, 30% stop, unlevered", "dev %/yr": d_.get("%/yr"),
                            "dev DD%": d_.get("DD% bound"), "dev sharpe": d_.get("sharpe"),
                            "test %/yr": t_.get("%/yr"), "test DD%": t_.get("DD% bound"),
                            "test sharpe": t_.get("sharpe")})

    # 5. the perpetual spread
    print(f"\n5. PERP SPREAD: {', '.join(COINS)}: USDC-margined against USDT-margined perpetuals on Binance, 5-minute "
          f"closes; spot USDC/USDT hedge; choose on .. {a.perp_split}, test after. Cost {a.perp_cost_bp:g} bp a leg on "
          f"each change ({a.perp_cost_hi_bp:g} bp in the last column)")
    root = Path(a.root).expanduser()
    s1 = load_spot(a, "USDCUSDT")
    frames = {}
    if s1 is not None:
        s5 = s1["c"].resample("5min").last().dropna()
        for x in COINS:
            A = load_k(root / "perp5m", f"{x}USDT", "5m", root / "cache")
            B = load_k(root / "perp5m", f"{x}USDC", "5m", root / "cache")
            if A is None or B is None:
                print(f"   {x}: no data (fetch-perps)")
                continue
            fa = sl.load_funding(root / "perpfund", f"{x}USDT")
            fb = sl.load_funding(root / "perpfund", f"{x}USDC")
            j = perp_frame(A, B, s5, fa, fb)
            j = j[j.index <= te1 + pd.Timedelta(days=1)]
            if len(j) < 30 * 288:
                print(f"   {x}: under 30 days together")
                continue
            frames[x] = j
            dfund = j[["fA", "fB", "fund"]].groupby(j.index.floor("D")).sum() * 1e4
            vB = j["qvB"].groupby(j.index.floor("D")).sum().median()
            print(f"   {x}: {j.index[0]:%Y-%m-%d} .. {j.index[-1]:%Y-%m-%d}; funding bp a day: USDT perp median "
                  f"{dfund['fA'].median():.2f}, USDC perp {dfund['fB'].median():.2f}, difference mean {dfund['fund'].mean():.2f} "
                  f"(positive on {100 * (dfund['fund'] > 0).mean():.0f}% of days, day-to-day autocorrelation "
                  f"{dfund['fund'].autocorr():.2f}); gap to spot median {j['gap'].median():.2f} bp, |gap| 90th "
                  f"{j['gap'].abs().quantile(0.9):.1f}, 99th {j['gap'].abs().quantile(0.99):.1f}; USDC perp volume "
                  f"${vB / 1e6:,.0f}M a day", flush=True)
    if frames:
        split = pd.Timestamp(a.perp_split)
        books = ([("long USDC perp", 0.0), ("long USDT perp", 0.0)] + [("funding", th) for th in (0.0, 0.5, 1.0, 2.0)]
                 + [("gap", k) for k in (3.0, 5.0, 10.0, 20.0)])
        prow = []
        for (mode, par), hedged in itertools.product(books, (True, False)):
            per_dev, per_test, per_test_hi = [], [], []
            for x, j in frames.items():
                pos = perp_positions(j, mode, par)
                p = perp_pnl(j, pos, hedged, a.perp_cost_bp)
                phi = perp_pnl(j, pos, hedged, a.perp_cost_hi_bp)
                per_dev.append(p[p.index <= split])
                per_test.append(p[p.index > split])
                per_test_hi.append(phi[phi.index > split])

            def pool(ps):
                ds = [q.groupby(q.index.floor("D")).sum() for q in ps if len(q)]
                return pd.concat(ds, axis=1).mean(axis=1) if ds else pd.Series(dtype=float)
            dd, tt, th_ = pool(per_dev), pool(per_test), pool(per_test_hi)
            sd_, st_, sh_ = (daily_stats(pd.Series(z.to_numpy(), index=z.index)) if len(z) else {} for z in (dd, tt, th_))
            prow.append({"book": f"{mode}{'' if mode.startswith('long') else f' {par:g}'}", "hedged": hedged,
                         "dev %/yr": sd_.get("%/yr"), "dev DD%": sd_.get("maxDD%"), "dev sharpe": sd_.get("sharpe"),
                         "test %/yr": st_.get("%/yr"), "test DD%": st_.get("maxDD%"), "test sharpe": st_.get("sharpe"),
                         f"test %/yr at {a.perp_cost_hi_bp:g} bp": sh_.get("%/yr")})
        P = pd.DataFrame(prow).sort_values("dev sharpe", ascending=False)
        print("   equal notional in each coin's spread, unlevered (% of one leg's notional a year; daily closes):")
        print(P.to_string(index=False))
        bp_ = P[P["dev %/yr"] > 0].head(1)
        if len(bp_):
            r = bp_.iloc[0]
            print(f"   chosen up to {a.perp_split}: {r['book']} ({'hedged' if r['hedged'] else 'unhedged'}); after: "
                  f"{r['test %/yr']:.2f}%/yr, DD {r['test DD%']:.2f}%, Sharpe {r['test sharpe']:.2f} on the notional")
            summary.append({"family": f"perp spread, chosen ({r['book']}, {'hedged' if r['hedged'] else 'unhedged'}), "
                                      f"unlevered", "dev %/yr": r["dev %/yr"], "dev DD%": r["dev DD%"],
                            "dev sharpe": r["dev sharpe"], "test %/yr": r["test %/yr"],
                            "test DD%": r["test DD%"], "test sharpe": r["test sharpe"]})

    print("\nSUMMARY  each family's choice on the first period, run on the second. DD%: spot ladder 2021-2023 and deep "
          "buyer: bound on the intraday drawdown; spot ladder 2024-2026 and James: marked by the minute; perp spread: "
          "daily closes, on the notional")
    if summary:
        print(pd.DataFrame(summary).to_string(index=False))
    print(f"\ndone in {time.time() - t_0:,.0f} s")
    return 0


# ── selftest ───────────────────────────────────────────────────────────────────────────────────────────────────
def cmd_selftest(a) -> int:
    oks = []
    rng = np.random.default_rng(3)
    n = 20_000
    x = np.zeros(n)
    for i in range(1, n):
        x[i] = 0.97 * x[i - 1] + rng.normal(0, 1.2e-4)
    c = np.round((1 + x) / 1e-4) * 1e-4
    o = np.r_[c[0], c[:-1]]
    h = np.maximum(o, c) + np.round(np.abs(rng.normal(0, 1e-4, n)) / 1e-4) * 1e-4
    l = np.minimum(o, c) - np.round(np.abs(rng.normal(0, 1e-4, n)) / 1e-4) * 1e-4
    mean = np.r_[np.full(500, np.nan), np.full(n - 500, 1.0)]
    w = sl.ladder_weights(10, "ratchet")
    same = True
    for sides, pess in (("both", True), ("both", False), ("LONG", True), ("SHORT", True)):
        A = sl.simulate(o, h, l, c, mean, 1e-4, 4, 10, w, sides, pess, 1e-4)
        al = np.full(n, sides in ("both", "LONG"))
        as_ = np.full(n, sides in ("both", "SHORT"))
        B = sim3(o, h, l, c, mean, 1e-4, 4.0 + np.arange(10), 1e-4, w, al, as_, pess)
        same &= (np.allclose(A["q"], B["q"], atol=1e-12) and np.allclose(A["cash"], B["cash"], atol=1e-12)
                 and A["reversals"] == B["reversals"] and len(A["bounds"]) == len(B["bounds"]))
    oks.append(("with fixed sides and steps it is stablelab's book exactly (4 cases)", same))
    # a side switched off while holding: closed at that close less 5 bp
    m = 60
    cc, hh, ll = np.full(m, 1.0), np.full(m, 1.0), np.full(m, 1.0)
    ll[5] = 0.9994
    al = np.ones(m, dtype=bool)
    al[20:] = False
    s3 = sim3(cc, hh, ll, cc, np.full(m, 1.0), 1e-4, np.array([4.0, 5.0]), 1e-4, np.array([0.5, 0.5]), al,
              np.zeros(m, dtype=bool), False, slip_bp=5.0)
    q0 = 0.5 / 0.9996 + 0.5 / 0.9995
    oks.append((f"the long side switched off at minute 20: long before ({s3['q'][10]:.4f}), flat after, sold at the close "
                f"less 5 bp (cash {s3['cash'][25]:.6f}, expected {-1 + q0 * (1 - 5e-4):.6f})",
                abs(s3["q"][10] - q0) < 1e-12 and s3["q"][25] == 0 and abs(s3["cash"][25] - (-1 + q0 * (1 - 5e-4))) < 1e-12))
    # a unit that changes: the same book on half the unit with doubled offsets is identical
    B1 = sim3(o, h, l, c, mean, 1e-4, 4.0 + np.arange(10), 1e-4, w)
    B2 = sim3(o, h, l, c, mean, 1e-4, 8.0 + 2 * np.arange(10), np.full(n, 0.5e-4), w)
    oks.append(("levels in units of a per-minute spread: half the unit and twice the offsets give the same book",
                np.allclose(B1["q"], B2["q"]) and np.allclose(B1["cash"], B2["cash"])))
    # discount rule
    idx = pd.date_range("2024-01-01", periods=40 * 1440, freq="min")
    cd = pd.Series(np.r_[np.full(20 * 1440, 1.0), np.full(20 * 1440, 0.9990)], index=idx)
    al, as_ = discount_sides(cd, 3.0, days=10)
    oks.append((f"discount rule: at par both sides (day 15: long {al[15 * 1440]}, short {as_[15 * 1440]}); 10 bp under "
                f"for 10 days: short only (day 35: long {al[35 * 1440]}, short {as_[35 * 1440]})",
                al[15 * 1440] and as_[15 * 1440] and (not al[35 * 1440]) and as_[35 * 1440]))
    # spread unit
    noise = pd.Series(1 + rng.normal(0, 2e-4, 20 * 1440), index=pd.date_range("2024-01-01", periods=20 * 1440, freq="min"))
    u = spread_unit(noise, np.full(len(noise), 1.0), 1e-5)
    oks.append((f"spread unit: noise of 2 bp gives {1e4 * np.nanmedian(u[10 * 1440:]):.2f} bp", abs(1e4 * np.nanmedian(u[10 * 1440:]) - 2) < 0.2))
    # deep buyer: falls to 0.985 (fills the 0.5% and 1% levels), comes back to 0.9995
    cdp = np.r_[np.full(100, 1.0), np.full(50, 0.9950), np.full(50, 0.9850), np.full(50, 0.9995), np.full(50, 1.0)]
    eq, eps = deep_book(cdp, (50, 100, 200), "buy", 10.0, 10_000, None, 5.0, 5.0)
    exp = 1 + (1 / 3) / 0.9950 * (0.9990 - 0.9950) + (1 / 3) / 0.9900 * (0.9990 - 0.9900)
    oks.append((f"deep buyer: two levels filled on closes, out at 0.9990: equity {eq[-1]:.6f} (expected {exp:.6f}), "
                f"{len(eps)} episode, {eps[0]['levels'] if eps else 0} levels", abs(eq[-1] - exp) < 1e-9 and len(eps) == 1
                and eps[0]["levels"] == 2))
    cw = np.r_[np.full(100, 1.0), np.full(1, 0.9990), np.full(100, 1.0)]
    eq_w, eps_w = deep_book(cw, (50, 100), "buy")
    cst = np.r_[np.full(100, 1.0), np.full(50, 0.9900), np.full(50, 0.6000)]
    eq_s, eps_s = deep_book(cst, (50, 100), "buy", 10.0, 10_000, 3000.0, 5.0)
    exp_s = 0.5 / 0.995 * 0.6 * (1 - 5e-4) + 0.5 / 0.99 * 0.6 * (1 - 5e-4)
    oks.append((f"deep buyer: a 10 bp dip does nothing ({len(eps_w)} episodes); a fall to 0.60 hits the 30% stop: equity "
                f"{eq_s[-1]:.4f} (expected {exp_s:.4f})", len(eps_w) == 0 and abs(eq_s[-1] - exp_s) < 1e-9
                and eps_s[0]["why"] == "hard stop"))
    # the sell side: the coin goes 60 bp rich, comes back; and a time stop
    csl = np.r_[np.full(100, 1.0), np.full(50, 1.0060), np.full(50, 1.0005)]
    eq_l, eps_l = deep_book(csl, (50, 100), "sell", 10.0, 10_000, None, 5.0, 5.0)
    qs = 0.5 / 1.005
    exp_l = 1 + 0.5 - qs * 1.001 - qs * 1.0060 * 50 * 0.05 / YEAR_MIN - qs * 1.0005 * 0 * 0.05 / YEAR_MIN
    ct = np.r_[np.full(100, 1.0), np.full(300, 0.9900)]
    eq_t, eps_t = deep_book(ct, (50, 100), "buy", 10.0, 120, None, 5.0)
    exp_t = (0.5 / 0.995 + 0.5 / 0.99) * 0.99 * (1 - 5e-4)
    oks.append((f"deep seller: sold 60 bp rich, bought back at 1.0010: equity {eq_l[-1]:.6f} (expected {exp_l:.6f}); "
                f"time limit: out after 120 minutes at the close less 5 bp, {eq_t[-1]:.6f} (expected {exp_t:.6f}), "
                f"then waits ({len(eps_t)} episode)", abs(eq_l[-1] - exp_l) < 2e-6 and abs(eq_t[-1] - exp_t) < 1e-9
                and len(eps_t) == 1 and eps_t[0]["why"] == "60 days"))
    # perp spread: no gap -> hedged P&L is only funding
    ti = pd.date_range("2025-01-01", periods=6, freq="5min")
    sp = pd.Series([1.0, 0.999, 0.998, 0.999, 1.0, 1.0], index=ti)
    Bp = pd.DataFrame({"c": [100.0, 101, 99, 102, 100, 100], "qv": 1.0}, index=ti)
    Ap = pd.DataFrame({"c": Bp["c"] * sp, "qv": 1.0})
    t_ms = ti.as_unit("ms").asi8
    jf = perp_frame(Ap, Bp, sp, (np.array([t_ms[3] + 1000]), np.array([3e-4])), (np.array([t_ms[3] + 2000]), np.array([1e-4])))
    hp = jf["hedged"].to_numpy()
    oks.append((f"perp spread with no gap: the hedged pair moves {np.abs(hp).max() * 1e4:.2f} bp at most (second-order "
                f"terms only); funding lands in bar 3: {jf['fund'].to_numpy()[3] * 1e4:.1f} bp (3 - 1)",
                np.abs(hp).max() < 2e-5 and abs(jf["fund"].to_numpy()[3] - 2e-4) < 1e-12))
    ga = pd.DataFrame({"c": [100.10, 100.0], "qv": 1.0}, index=ti[:2])
    gb = pd.DataFrame({"c": [100.0, 100.0], "qv": 1.0}, index=ti[:2])
    jg = perp_frame(ga, gb, pd.Series([1.0, 1.0], index=ti[:2]), (np.array([], dtype=np.int64), np.array([])),
                    (np.array([], dtype=np.int64), np.array([])))
    oks.append((f"perp spread: a 10 bp gap closing pays the long-USDC-perp book {jg['hedged'].iloc[1] * 1e4:.2f} bp",
                abs(jg["hedged"].iloc[1] * 1e4 - 9.99) < 0.02))
    jj = pd.DataFrame({"gap": [0, 12, 8, 4, 0, -11, -6, -4]}, index=pd.date_range("2025-01-01", periods=8, freq="5min"))
    xg = perp_positions(jj, "gap", 10.0)
    oks.append((f"gap book at 10 bp: positions {[int(v) for v in xg]} (in at 12, out under 5, short at -11, out over -5)",
                list(xg.astype(int)) == [0, 1, 1, 0, 0, -1, -1, 0]))
    # port_lite: one pair -50% for part of a day, the other flat -> bound -25%
    i2 = pd.date_range("2024-01-01", periods=40 * 1440, freq="min")
    e1 = np.ones(len(i2))
    e1[2000:2060] = 0.5
    pl = port_lite([day_marks(e1, i2), day_marks(np.ones(len(i2)), i2)])
    oks.append((f"portfolio bound: a pair at -50% for an hour shows {pl['DD% bound']:.1f}%", abs(pl["DD% bound"] + 25) < 0.01))
    for s_, ok in oks:
        print(f"  {'PASS' if ok else 'FAIL'}  {s_}")
    print("ALL PASS" if all(ok for _, ok in oks) else "SOME FAILED")
    return 0 if all(ok for _, ok in oks) else 1


def main() -> int:
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    cmds = {"fetch-perps": cmd_fetch_perps, "run": cmd_run, "selftest": cmd_selftest}
    for name in cmds:
        p = sub.add_parser(name)
        p.add_argument("--root", default="~/hma_data/stable")
        p.add_argument("--dev-start", default="2021-01-01")
        p.add_argument("--dev-end", default="2023-12-31")
        p.add_argument("--test-start", default="2024-01-01")
        p.add_argument("--to", default="2026-10-31")
        p.add_argument("--dev-pairs", default=",".join(DEV_PAIRS))
        p.add_argument("--test-pairs", default=",".join(TEST_PAIRS))
        p.add_argument("--fee", type=float, default=0.0)
        p.add_argument("--rate", type=float, default=5.0)
        p.add_argument("--maint", type=float, default=0.05)
        p.add_argument("--slip-bp", type=float, default=5.0)
        p.add_argument("--cool-hours", type=float, default=24.0)
        p.add_argument("--perp-since", default="2022-06-01")
        p.add_argument("--perp-split", default="2024-12-31")
        p.add_argument("--perp-cost-bp", type=float, default=2.0)
        p.add_argument("--perp-cost-hi-bp", type=float, default=5.0)
        p.add_argument("--verbose", action="store_true", help="run: each pair's table")
        p.add_argument("--fut-url", default=sl.FUT, help=argparse.SUPPRESS)
        p.add_argument("--jobs", type=int, default=8)
        p.add_argument("--tries", type=int, default=5)
        p.add_argument("--timeout", type=float, default=60.0)
    a = ap.parse_args()
    return cmds[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
