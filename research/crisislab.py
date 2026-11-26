#!/usr/bin/env python3
"""
crisislab.py -- the stablecoin crises up close: could the money from redemption really be taken, where was the
dislocation, which coins came back, and does a redemption floor make James's book safe.

  1. trades     Binance's every trade (aggTrades) in the big episodes: how much volume traded at prices worth
                redeeming, at what average edge, how much of it came from sellers hitting bids (what a resting bid
                could have bought), against redeemlab's minute-close estimate.
  2. venues     the same windows on Bybit, OKX, Coinbase and Kraken (1-minute closes, or trades for Kraken): was the
                dislocation everywhere, or on Binance alone? If alone, the trade is between exchanges, in minutes,
                with no issuer and no credit risk.
  3. credit     every depeg in the minute data 2021-2026 (a coin a percent or more off for 15 minutes or longer): how
                deep, how long until it came back, what backs the coin, whether an issuer redeems it. The ground for
                a rule on whom to buy in a panic.
  4. floor      James's book (his matrix, his ladder) with a redemption floor: a long in a coin its issuer redeems
                is closed at par less the fees when the price falls through, a short in a coin its issuer mints at
                par plus the fees; minute-marked portfolios 2024-2026 at 5x / 10x / 20x, and 2021-2023 on the
                redeemable pairs, both sides. The cash needed to repay the margin loan before the coins can be
                withdrawn is reported: a floor only works with that cash ready.

  python research/crisislab.py fetch-trades    (Binance Vision daily aggTrades for the episode days, checksummed)
  python research/crisislab.py fetch-venues    (public APIs: Bybit, OKX, Coinbase, Kraken)
  python research/crisislab.py run
  python research/crisislab.py selftest
Nothing here sends orders.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import io
import json
import time
import urllib.error
import urllib.parse
import urllib.request
import warnings
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

import redeemlab as rl
import stablelab as sl
import stablevar as sv

EPISODES = [
    {"name": "USDT cheap, Terra collapse", "from": "2022-05-09", "to": "2022-05-14",
     "binance": ["USDCUSDT", "BUSDUSDT", "USDCBUSD", "USDTDAI"], "bybit": ["USDCUSDT"], "okx": ["USDC-USDT"],
     "coinbase": ["USDT-USD", "DAI-USD"], "kraken": ["USDTZUSD", "USDCUSD"]},
    {"name": "USDC, Silicon Valley Bank", "from": "2023-03-10", "to": "2023-03-14",
     "binance": ["USDCUSDT", "BUSDUSDT", "USDTDAI"], "bybit": ["USDCUSDT"], "okx": ["USDC-USDT"],
     "coinbase": ["USDT-USD", "DAI-USD"], "kraken": ["USDCUSD", "USDTZUSD"]},
    {"name": "FDUSD, March 2024", "from": "2024-03-04", "to": "2024-03-06",
     "binance": ["FDUSDUSDT"], "bybit": ["FDUSDUSDT"], "okx": ["FDUSD-USDT"], "coinbase": ["USDT-USD"],
     "kraken": ["USDTZUSD"]},
    {"name": "FDUSD, solvency claims", "from": "2025-04-01", "to": "2025-04-05",
     "binance": ["FDUSDUSDT", "FDUSDUSDC", "USDCUSDT"], "bybit": ["FDUSDUSDT"], "okx": ["FDUSD-USDT"],
     "coinbase": ["USDT-USD"], "kraken": ["USDCUSD", "USDTZUSD"]},
    {"name": "USDe, 10 October crash", "from": "2025-10-10", "to": "2025-10-12",
     "binance": ["USDEUSDT", "USDEUSDC", "USDCUSDT"], "bybit": ["USDEUSDT"], "okx": ["USDE-USDT"],
     "coinbase": ["USDT-USD"], "kraken": ["USDCUSD", "USDTZUSD", "USDEUSD"]},
]
# coin, pair that prices it, what backs it (public descriptions, not re-checked against each issuer today)
COINS = [("USDC", "USDCUSDT", "Circle", "cash and short Treasuries"),
         ("FDUSD", "FDUSDUSDT", "First Digital", "cash and short Treasuries"),
         ("BUSD", "BUSDUSDT", "Paxos", "cash and short Treasuries; minting stopped Feb 2023"),
         ("USDP", "USDPUSDT", "Paxos", "cash and short Treasuries"),
         ("PAX", "PAXUSDT", "Paxos (USDP's old ticker)", "cash and short Treasuries"),
         ("TUSD", "TUSDUSDT", "Techteryx", "fiat reserves, part of them in a dispute in 2025"),
         ("UST", "USTUSDT", "Terra", "algorithmic: minted and burned against LUNA, no dollar reserves"),
         ("USDE", "USDEUSDT", "Ethena", "synthetic: crypto collateral hedged with short perpetuals"),
         ("USD1", "USD1USDT", "World Liberty Financial (BitGo custody)", "cash and short Treasuries"),
         ("RLUSD", "RLUSDUSDT", "Ripple", "cash and short Treasuries"),
         ("FRAX", "FRAXUSDT", "Frax", "partly algorithmic until 2023, collateralized since"),
         ("USDT", "USDTDAI", "Tether", "Treasuries, cash and other assets (priced here in DAI: a DAI depeg, as in "
                                        "March 2023, shows as USDT above par)")]
UA = {"User-Agent": "Mozilla/5.0 (research; stablecoin history)", "Accept": "application/json"}
PAUSE = 1.0                      # scales the pauses between API calls (selftests against a local server use 0)


def episodes_of(a) -> list[dict]:
    f = getattr(a, "episode", "") or ""
    return [e for e in EPISODES if f.lower() in e["name"].lower()]


# ── fetching ───────────────────────────────────────────────────────────────────────────────────────────────────
def days_of(ep: dict) -> list[str]:
    d0, d1 = dt.date.fromisoformat(ep["from"]), dt.date.fromisoformat(ep["to"])
    return [str(d0 + dt.timedelta(days=k)) for k in range((d1 - d0).days + 1)]


def fetch_trade_day(sym: str, day: str, root: Path, base: str, timeout: float, tries: int) -> str:
    name = f"{sym}-aggTrades-{day}.zip"
    dest = root / sym / name
    if dest.exists():
        return "have"
    url = f"{base}/daily/aggTrades/{sym}/{name}"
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


def cmd_fetch_trades(a) -> int:
    root = Path(a.root).expanduser() / "aggtrades"
    jobs = [(s, d) for ep in episodes_of(a) for s in ep["binance"] for d in days_of(ep)]
    print(f"FETCH TRADES  {len(jobs)} pair-days of Binance aggTrades -> {root}", flush=True)
    bad = 0
    for s, d in jobs:
        try:
            st = fetch_trade_day(s, d, root, a.base_url, a.timeout, a.tries)
        except (RuntimeError, OSError) as e:
            st, bad = f"failed: {e}", bad + 1
        f = root / s / f"{s}-aggTrades-{d}.zip"
        print(f"  {s:<9} {d}  {st}" + (f"  {f.stat().st_size / 1e6:,.1f} MB" if f.exists() else ""), flush=True)
    return 1 if bad else 0


def get_json(url: str, timeout: float, tries: int, pause: float = 0.0):
    err = None
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                out = json.loads(r.read().decode())
            if pause and PAUSE:
                time.sleep(pause * PAUSE)
            return out
        except urllib.error.HTTPError as e:
            if e.code in (400, 404):
                return None
            err = e
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as e:
            err = e
        time.sleep(min(20, 2 ** k))
    raise RuntimeError(f"{url}: {err}")


def ms(day: str) -> int:
    return int(pd.Timestamp(day).value // 10**6)


def bybit_1m(sym: str, t0: int, t1: int, a) -> list:
    out, s = [], t0
    while s < t1:
        e = min(s + 1000 * 60_000 - 1, t1)
        q = urllib.parse.urlencode({"category": "spot", "symbol": sym, "interval": "1", "start": s, "end": e,
                                    "limit": 1000})
        j = get_json(f"{a.bybit_url}/v5/market/kline?{q}", a.timeout, a.tries, 0.2)
        if not j or j.get("retCode") != 0:
            return out
        for r in j["result"]["list"]:
            out.append((int(r[0]), float(r[4]), float(r[6])))
        s = e + 1
    return out


def okx_1m(inst: str, t0: int, t1: int, a) -> list:
    out, after = [], t1 + 1
    for _ in range(2000):
        q = urllib.parse.urlencode({"instId": inst, "bar": "1m", "after": after, "limit": 100})
        j = get_json(f"{a.okx_url}/api/v5/market/history-candles?{q}", a.timeout, a.tries, 0.12)
        if not j or j.get("code") != "0" or not j.get("data"):
            break
        rows = j["data"]
        for r in rows:
            t = int(r[0])
            if t0 <= t <= t1:
                out.append((t, float(r[4]), float(r[7]) if len(r) > 7 else float(r[6])))
        oldest = min(int(r[0]) for r in rows)
        if oldest <= t0:
            break
        after = oldest
    return out


def coinbase_1m(prod: str, t0: int, t1: int, a) -> list:
    out, s = [], t0
    while s < t1:
        e = min(s + 300 * 60_000, t1)
        q = urllib.parse.urlencode({"granularity": 60, "start": pd.Timestamp(s, unit="ms").isoformat() + "Z",
                                    "end": pd.Timestamp(e, unit="ms").isoformat() + "Z"})
        j = get_json(f"{a.coinbase_url}/products/{prod}/candles?{q}", a.timeout, a.tries, 0.35)
        if j is None or isinstance(j, dict):
            return out
        for r in j:                                      # [time s, low, high, open, close, volume]
            t = int(r[0]) * 1000
            if t0 <= t <= t1:
                out.append((t, float(r[4]), float(r[5]) * float(r[4])))
        s = e
    return out


def kraken_1m(pair: str, t0: int, t1: int, a) -> list:
    """Kraken's public trades from t0 to t1, as 1-minute last prices and quote volume."""
    since, P, V, T = int(t0) * 1_000_000, [], [], []
    for _ in range(a.kraken_max_calls):
        j = get_json(f"{a.kraken_url}/0/public/Trades?pair={pair}&since={since}", a.timeout, a.tries, 1.1)
        if not j or j.get("error"):
            break
        res = j.get("result", {})
        key = next((k for k in res if k != "last"), None)
        if key is None or not res[key]:
            break
        for r in res[key]:
            t = float(r[2]) * 1000
            if t > t1:
                break
            T.append(t)
            P.append(float(r[0]))
            V.append(float(r[0]) * float(r[1]))
        nxt = int(res.get("last", since))
        if nxt <= since or (T and T[-1] > t1) or float(res[key][-1][2]) * 1000 > t1:
            break
        since = nxt
    if not T:
        return []
    s = pd.DataFrame({"p": P, "v": V}, index=pd.to_datetime(np.array(T), unit="ms")).sort_index()
    g = s.groupby(s.index.floor("min"))
    m = pd.DataFrame({"c": g["p"].last(), "v": g["v"].sum()})
    return [(int(k.value // 10**6), float(r.c), float(r.v)) for k, r in m.iterrows()]


VENUES = {"bybit": bybit_1m, "okx": okx_1m, "coinbase": coinbase_1m, "kraken": kraken_1m}


def cmd_fetch_venues(a) -> int:
    root = Path(a.root).expanduser() / "venues"
    print(f"FETCH VENUES  Bybit, OKX, Coinbase, Kraken around {len(episodes_of(a))} episodes -> {root}", flush=True)
    bad = 0
    for ep in episodes_of(a):
        t0, t1 = ms(ep["from"]), ms(ep["to"]) + 86_400_000 - 60_000
        for venue, fn in VENUES.items():
            for sym in ep.get(venue, []):
                f = root / venue / f"{sym}_{ep['from']}_{ep['to']}.csv"
                if f.exists():
                    print(f"  {venue:<8} {sym:<10} {ep['from']}  have", flush=True)
                    continue
                try:
                    rows = fn(sym, t0, t1, a)
                except RuntimeError as e:
                    print(f"  {venue:<8} {sym:<10} {ep['from']}  failed: {e}", flush=True)
                    bad += 1
                    continue
                if not rows:
                    print(f"  {venue:<8} {sym:<10} {ep['from']}  nothing (not listed then?)", flush=True)
                    continue
                f.parent.mkdir(parents=True, exist_ok=True)
                pd.DataFrame(sorted(set(rows)), columns=["t", "c", "qv"]).to_csv(f, index=False)
                print(f"  {venue:<8} {sym:<10} {ep['from']}  {len(rows):,} minutes", flush=True)
    return 1 if bad else 0


# ── loading ────────────────────────────────────────────────────────────────────────────────────────────────────
def load_trades(root: Path, sym: str, days: list[str]) -> pd.DataFrame | None:
    """Binance aggTrades: price, quantity, time (ms), buyer was the maker (= a seller hit a bid)."""
    parts = []
    for d in days:
        f = root / "aggtrades" / sym / f"{sym}-aggTrades-{d}.zip"
        cache = root / "cache" / "aggtrades" / f"{sym}_{d}.npz"
        if cache.exists():
            z = np.load(cache)
            parts.append(pd.DataFrame({k: z[k] for k in ("p", "q", "t", "bm")}))
            continue
        if not f.exists():
            continue
        try:
            with zipfile.ZipFile(f) as z:
                text = z.read(next(x for x in z.namelist() if x.endswith(".csv"))).decode()
        except (zipfile.BadZipFile, StopIteration, OSError):
            continue
        P, Q, T, B = [], [], [], []
        for r in csv.reader(io.StringIO(text)):
            if not r or not r[0].isdigit():
                continue
            t = int(r[5])
            P.append(float(r[1]))
            Q.append(float(r[2]))
            T.append(t // 1000 if t > 10**14 else t)
            B.append(r[6].strip().lower() in ("true", "1"))
        df = pd.DataFrame({"p": np.array(P), "q": np.array(Q), "t": np.array(T, dtype=np.int64), "bm": np.array(B)})
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, **{k: df[k].to_numpy() for k in df})
        parts.append(df)
    if not parts:
        return None
    return pd.concat(parts, ignore_index=True).sort_values("t", kind="stable").reset_index(drop=True)


def load_venue(root: Path, venue: str, sym: str, ep: dict) -> pd.Series | None:
    f = root / "venues" / venue / f"{sym}_{ep['from']}_{ep['to']}.csv"
    if not f.exists():
        return None
    d = pd.read_csv(f)
    if d.empty:
        return None
    s = pd.Series(d["c"].to_numpy(), index=pd.to_datetime(d["t"], unit="ms"))
    return s[~s.index.duplicated()].sort_index()


def quote_of(sym: str) -> tuple[str, str]:
    for q in ("USDT", "USDC", "BUSD", "DAI"):
        if sym.endswith(q) and len(sym) > len(q):
            return sym[: -len(q)], q
    return sym, ""


# ── 1. trades ──────────────────────────────────────────────────────────────────────────────────────────────────
def trade_edges(df: pd.DataFrame, base: str, quote: str, taker_bp: float) -> tuple[np.ndarray, np.ndarray]:
    t = pd.to_datetime(df["t"].to_numpy(), unit="ms")
    return rl.edges(df["p"].to_numpy(), t, base, quote, rl.TERMS, taker_bp)


def trade_stats(df: pd.DataFrame, base: str, quote: str, hurdle: float, stress: float, take: float,
                taker_bp: float) -> list[dict]:
    """Per side: volume at prices worth the full loop, its volume-weighted edge, the part a resting order could
    have met (sellers hitting bids below par, buyers lifting offers above), and the profit taking `take` of that."""
    below, above = trade_edges(df, base, quote, taker_bp)
    v = df["p"].to_numpy() * df["q"].to_numpy()
    bm = df["bm"].to_numpy()
    out = []
    for side, e, passive in (("below par", below, bm), ("above par", above, ~bm)):
        ok = np.nan_to_num(e, nan=-9) >= hurdle / 1e4
        big = np.nan_to_num(e, nan=-9) >= stress / 1e4
        if not ok.any():
            continue
        vp = v * passive
        first_big = df["t"].to_numpy()[big][0] if big.any() else None
        hour1 = big & (df["t"].to_numpy() < (first_big or 0) + 3_600_000) if big.any() else big
        out.append({"side": side, "trades": int(ok.sum()), "volume at the edge $M": v[ok].sum() / 1e6,
                    f"of it >= {stress:g} bp $M": v[big].sum() / 1e6,
                    "volume-weighted edge %": 100 * float(np.sum(v[ok] * e[ok]) / max(v[ok].sum(), 1e-9)),
                    "best trade edge %": 100 * float(np.nanmax(e)),
                    "met by a resting order $M": vp[ok].sum() / 1e6,
                    f"profit, {100 * take:g}% of that $k": float(np.sum(take * vp[ok] * e[ok])) / 1e3,
                    f"share of the {stress:g} bp volume in its first hour %":
                        100 * v[hour1].sum() / max(v[big].sum(), 1e-9) if big.any() else np.nan})
    return out


# ── 3. credit ──────────────────────────────────────────────────────────────────────────────────────────────────
def depeg_events(s: pd.Series, off: float = 0.01, min_minutes: int = 15, join_h: float = 6.0,
                 back: float = 0.002, hold_h: float = 24.0, horizon_d: float = 180.0) -> list[dict]:
    """Runs of closes `off` or more from 1 (either way) lasting min_minutes or longer, joined across gaps up to
    join_h; for each, the extreme, and when the coin was back within `back` of 1 and stayed within 2.5 x back for
    hold_h (looked for up to horizon_d days)."""
    c = s.to_numpy()
    t = s.index.as_unit("ms").asi8
    out = []
    for sign in (-1, 1):
        m = (sign * (c - 1) >= off)
        ix = np.flatnonzero(m)
        if not len(ix):
            continue
        br = np.flatnonzero(np.diff(t[ix]) > join_h * 3_600_000)
        for st_, en_ in zip(np.r_[0, br + 1], np.r_[br, len(ix) - 1]):
            i0, i1 = ix[st_], ix[en_]
            if m[i0:i1 + 1].sum() < min_minutes:
                continue
            seg = c[i0:i1 + 1]
            k = int(np.argmin(seg) if sign < 0 else np.argmax(seg)) + i0
            lim = np.searchsorted(t, t[k] + horizon_d * 86_400_000)
            rec = None
            good = np.abs(c[k:lim] - 1) <= back
            for j in np.flatnonzero(good):
                jj = k + j
                end = np.searchsorted(t, t[jj] + hold_h * 3_600_000)
                if end >= len(c) and t[-1] - t[jj] < hold_h * 3_600_000:
                    break
                if np.all(np.abs(c[jj:end] - 1) <= 2.5 * back):
                    rec = jj
                    break
            out.append({"from": s.index[i0], "extreme": float(c[k]), "at": s.index[k],
                        "hours off": float(m[i0:i1 + 1].sum()) / 60,
                        "back after, days": (t[rec] - t[k]) / 86_400_000 if rec is not None else np.nan,
                        "came back": "yes" if rec is not None else
                        ("not within the data" if t[-1] - t[k] < horizon_d * 86_400_000 else "no")})
    return out


# ── 4. floor ───────────────────────────────────────────────────────────────────────────────────────────────────
def sim_floor(o, h, l, c, mean, tick, offs_u, unit, w, allow_long, allow_short, floor=None, cap=None,
              trig: float = 0.001, cool: int = 0, pess: bool = True) -> dict:
    """stabledeep.sim3 (no stop) with an issuer floor and cap. A long in a coin its issuer redeems is closed at
    floor[i] (par less the loop's fees) once a minute closes trig or more below it; a short in a coin its issuer
    mints at cap[i] once a minute closes trig or more above, also when the ladder filled in that same minute (a
    gap through every level). That assumes cash ready to repay the margin loan at once, so the coins can leave for
    the issuer before the exchange marks the account; without that cash, the book is the one with no floor. Then
    the pair rests `cool` minutes. NaN floor or cap: no issuer path. Also returns, at each floor or cap exit, the
    position (in ladders) that had to be paid for."""
    n = len(c)
    offs_u = np.asarray(offs_u, dtype=float)
    D = len(offs_u)
    U = np.broadcast_to(np.asarray(unit, dtype=float), (n,))
    AL = np.ones(n, dtype=bool) if allow_long is None else np.asarray(allow_long, dtype=bool)
    AS = np.ones(n, dtype=bool) if allow_short is None else np.asarray(allow_short, dtype=bool)
    F = np.full(n, np.nan) if floor is None else np.broadcast_to(np.asarray(floor, dtype=float), (n,))
    C = np.full(n, np.nan) if cap is None else np.broadcast_to(np.asarray(cap, dtype=float), (n,))
    thr = tick if pess else 0.0
    with np.errstate(invalid="ignore", divide="ignore"):
        fin = np.isfinite(mean) & np.isfinite(U) & (U > 0)
        du = np.where(fin, (h - thr - mean) / np.where(fin, U, 1.0) + 1e-6, -np.inf)
        dd = np.where(fin, (mean - (l + thr)) / np.where(fin, U, 1.0) + 1e-6, -np.inf)
        nu = np.searchsorted(offs_u, du, side="right")
        nd = np.searchsorted(offs_u, dd, side="right")
        fl = np.isfinite(F) & (c <= F - trig)
        cp = np.isfinite(C) & (c >= C + trig)
    act = np.flatnonzero((nu >= 1) | (nd >= 1) | fl | cp)
    q = cash = filled = 0.0
    ns = nl = 0
    rev = exits = 0
    until = -1
    paid = []
    ev_i, ev_q, ev_cash, ev_f, bounds = [], [], [], [], []
    for i in act:
        changed = False
        if q > 0 and fl[i]:
            paid.append(q * c[i])
            cash += q * F[i]
            q, nl, changed = 0.0, 0, True
            exits += 1
            until = i + cool
        elif q < 0 and cp[i]:
            paid.append(-q * C[i])
            cash += q * C[i]
            q, ns, changed = 0.0, 0, True
            exits += 1
            until = i + cool
        if not changed and i >= until and fin[i]:
            u, m_ = U[i], mean[i]
            order = ("dn", "up") if c[i] >= o[i] else ("up", "dn")
            for side in order:
                if pess and changed:
                    break
                if side == "up" and nu[i] >= 1:
                    if q > 0:
                        p = round((m_ + offs_u[0] * u) / tick) * tick
                        cash += q * p
                        filled += q * p
                        q, nl, changed = 0.0, 0, True
                        rev += 1
                    if AS[i] and q <= 0:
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
                    if q < 0 and cp[i]:                    # filled and through the cap in the same minute
                        paid.append(-q * C[i])
                        cash += q * C[i]
                        q, ns = 0.0, 0
                        exits += 1
                        until = i + cool
                        break
                elif side == "dn" and nd[i] >= 1:
                    if q < 0:
                        p = round((m_ - offs_u[0] * u) / tick) * tick
                        cash += q * p
                        filled += -q * p
                        q, ns, changed = 0.0, 0, True
                        rev += 1
                    if AL[i] and q >= 0:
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
                    if q > 0 and fl[i]:                    # filled and through the floor in the same minute
                        paid.append(q * c[i])
                        cash += q * F[i]
                        q, nl = 0.0, 0
                        exits += 1
                        until = i + cool
                        break
        if changed:
            ev_i.append(i)
            ev_q.append(q)
            ev_cash.append(cash)
            ev_f.append(filled)
    Q, CA, FL = np.zeros(n), np.zeros(n), np.zeros(n)
    if ev_i:
        ix = np.searchsorted(np.array(ev_i), np.arange(n), side="right") - 1
        has = ix >= 0
        Q[has] = np.array(ev_q)[ix[has]]
        CA[has] = np.array(ev_cash)[ix[has]]
        FL[has] = np.array(ev_f)[ix[has]]
    return {"q": Q, "cash": CA, "filled": FL, "reversals": rev, "bounds": bounds, "issuer exits": exits,
            "paid": paid}


def floor_cap(sym: str, idx: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray]:
    base, quote = quote_of(sym)
    r_b, m_q = rl.term(base, "redeem", idx, rl.TERMS), rl.term(quote, "mint", idx, rl.TERMS)
    m_b, r_q = rl.term(base, "mint", idx, rl.TERMS), rl.term(quote, "redeem", idx, rl.TERMS)
    return (1 - r_b) * (1 - m_q), (1 + m_b) / (1 - r_q)


def run_floor(a, pairs: list[str], p0: str, p1: str, sides_of, levs, port: sv.Port | None, label: str) -> list:
    rows = []
    root = Path(a.root).expanduser()
    for sym in pairs:
        df = sl.load_pair(root / "spot1m", sym, root / "cache")
        if df is None:
            continue
        start, end = pd.Timestamp(p0), pd.Timestamp(p1) + pd.Timedelta(days=1)
        df = df[(df.index >= start - pd.Timedelta(days=40)) & (df.index < end)]
        live = np.asarray(df.index >= start)
        if live.sum() < 30 * 1440:
            continue
        idx = df.index
        o, h, l, c = (df[k].to_numpy() for k in ("o", "h", "l", "c"))
        tick = sl.tick_size(c[live])
        mean = np.where(live, sl.rolling_mean(df["c"], 7.0), np.nan)
        step = max(1e-4, tick)
        offs = 4e-4 / step + np.arange(10.0)
        w = sl.ladder_weights(10, "ratchet")
        al, as_ = sides_of(sym, len(c))
        fl, cp = floor_cap(sym, idx)
        dvol = df["qv"][live].groupby(idx[live].floor("D")).sum().median()
        thin = 5e6 > 0.2 * dvol
        for tag, F, C in (("no floor", None, None), ("issuer floor", fl, cp)):
            sim = sim_floor(o, h, l, c, mean, tick, offs, step, w, al, as_, F, C, a.floor_trig / 1e4,
                            int(a.cool_hours * 60))
            for L in levs:
                eq, liq = sl.equity(sim, c, L, a.fee, a.rate, a.maint)
                liq_t = idx[liq] if liq >= 0 and live[liq] else None
                st = sl.stats_eq(sl.daily(eq[live], idx[live]))
                rows.append({"period": label, "pair": sym, "book": tag, "lev": f"{L:g}x", "%/yr": st.get("%/yr"),
                             "minute DD%": sl.minute_dd(eq[live]), "liquidated": f"{liq_t:%Y-%m-%d}" if liq_t else "",
                             "issuer exits": sim["issuer exits"],
                             "cash to have ready, x equity": L * max(sim["paid"]) if sim["paid"] else 0.0,
                             "thin": "yes" if thin else ""})
                if port is not None and not thin:
                    port.add((tag, L), idx[live], eq[live], liq_t)
    return rows


def cmd_run(a) -> int:
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.max_colwidth", 70)
    pd.set_option("display.float_format", lambda x: f"{x:,.2f}")
    t0 = time.time()
    root = Path(a.root).expanduser()
    print(f"CRISISLAB  full loop in dollars as in redeemlab (issuer terms there); hurdle {a.hurdle:g} bp, stress "
          f"{a.stress:g} bp, taker {a.taker_bp:g} bp, taking {100 * a.take:g}%. ({time.strftime('%H:%M:%S')})")

    print("\n1. TRADES: Binance's every trade in the big episodes, against redeemlab's minute-close estimate (same "
          "hurdle and share)")
    rows = []
    for ep in episodes_of(a):
        for sym in ep["binance"]:
            base, quote = quote_of(sym)
            tr = load_trades(root, sym, days_of(ep))
            if tr is None or tr.empty:
                rows.append({"episode": ep["name"], "pair": sym, "side": "(no trades fetched)"})
                continue
            mdf = sl.load_pair(root / "spot1m", sym, root / "cache")
            est = {}
            if mdf is not None:
                w0, w1 = pd.Timestamp(ep["from"]), pd.Timestamp(ep["to"]) + pd.Timedelta(days=1)
                md = mdf[(mdf.index >= w0) & (mdf.index < w1)]
                if len(md):
                    b_, a_ = rl.edges(md["c"].to_numpy(), md.index, base, quote, rl.TERMS, a.taker_bp)
                    for side, e in (("below par", b_), ("above par", a_)):
                        ok = np.nan_to_num(e, nan=-9) >= a.hurdle / 1e4
                        est[side] = float(np.sum(a.take * md["qv"].to_numpy()[ok] * e[ok])) / 1e3
            for r in trade_stats(tr, base, quote, a.hurdle, a.stress, a.take, a.taker_bp):
                r_ = {"episode": ep["name"], "pair": sym, **r, "minute-close estimate $k": est.get(r["side"], np.nan)}
                rows.append(r_)
    if rows:
        print(pd.DataFrame(rows).to_string(index=False))

    print("\n2. VENUES: the same windows elsewhere. Minute closes; Coinbase and Kraken price against the real dollar. "
          "'gap to Binance' = the other venue's close over Binance's for the same pair, bp")
    vrows = []
    for ep in episodes_of(a):
        bin_ = {}
        for sym in ep["binance"]:
            mdf = sl.load_pair(root / "spot1m", sym, root / "cache")
            if mdf is None:
                continue
            w0, w1 = pd.Timestamp(ep["from"]), pd.Timestamp(ep["to"]) + pd.Timedelta(days=1)
            s = mdf["c"][(mdf.index >= w0) & (mdf.index < w1)]
            if len(s):
                bin_[sym] = s
                vrows.append(series_row(ep, "binance", sym, s, None))
        for venue in VENUES:
            for sym in ep.get(venue, []):
                s = load_venue(root, venue, sym, ep)
                if s is None:
                    vrows.append({"episode": ep["name"], "venue": venue, "pair": sym, "note": "no data"})
                    continue
                key = sym.replace("-", "")
                ref = bin_.get(key)
                vrows.append(series_row(ep, venue, sym, s, ref))
    if vrows:
        print(pd.DataFrame(vrows).to_string(index=False))

    print("\n3. CREDIT: every depeg in the minute data, 2021-2026 (closes 1% or more off for 15 minutes or longer, "
          "joined across 6 h); 'came back' = within 0.2% and staying within 0.5% for a day")
    crow = []
    for coin, sym, issuer, backing in COINS:
        mdf = sl.load_pair(root / "spot1m", sym, root / "cache")
        if mdf is None:
            continue
        s = mdf["c"][mdf.index >= pd.Timestamp("2021-01-01")]
        path = "yes" if np.isfinite(rl.term(coin, "redeem", s.index[-1:], rl.TERMS)).any() else "no"
        for e in depeg_events(s):
            crow.append({"coin": coin, "issuer": issuer, "backing": backing, "issuer redeems (here)": path,
                         "from": f"{e['from']:%Y-%m-%d %H:%M}", "extreme": e["extreme"], "hours off": e["hours off"],
                         "came back": e["came back"], "after, days": e["back after, days"]})
    C = pd.DataFrame(crow)
    if not C.empty:
        C["depth %"] = 100 * (C["extreme"] - 1).abs()
        print(C.sort_values("depth %", ascending=False).drop(columns=["depth %"]).to_string(index=False))
        print("\n   by backing: events, deepest, how many never came back")
        C["never"] = C["came back"].eq("no")
        print(C.groupby("backing").agg(events=("coin", "size"), coins=("coin", lambda x: ", ".join(sorted(set(x)))),
                                       deepest_pct=("depth %", "max"), never_back=("never", "sum"),
                                       median_days_back=("after, days", "median")).to_string())

    print(f"\n4. FLOOR: James's book (his matrix and ladder) with and without the issuer floor/cap; exit {a.floor_trig:g} bp "
          f"through it, then {a.cool_hours:g} h rest. 'cash to have ready' = the largest position, in multiples of the "
          f"book's equity, that had to be paid off before its coins could go to the issuer (the floor assumes that cash is "
          f"there at once; without it the exchange liquidates as in 'no floor')")
    exact = sv.Port(pd.Timestamp("2024-01-01"), pd.Timestamp(a.to) + pd.Timedelta(days=1))
    frows = run_floor(a, list(sv.LIQ), "2024-01-01", a.to, lambda s, n: james_sides(s, n), (5.0, 10.0), exact,
                      "2024-2026, his matrix")
    frows += run_floor(a, ["USDCUSDT", "BUSDUSDT", "USDCBUSD", "USDPUSDT", "FDUSDUSDT"], "2021-01-01", "2023-12-31",
                       lambda s, n: (np.ones(n, dtype=bool), np.ones(n, dtype=bool)), (5.0, 10.0), None,
                       "2021-2023, redeemable pairs, both sides")
    if frows:
        print(pd.DataFrame(frows).to_string(index=False))
    print("\n   2024-2026 portfolio of his six liquid pairs, marked minute by minute")
    prow = [{"book": k[0], "lev": f"{k[1]:g}x", **exact.report(k)} for k in exact.S]
    if prow:
        print(pd.DataFrame(prow).to_string(index=False))
    print(f"\ndone in {time.time() - t0:,.0f} s")
    return 0


def james_sides(sym: str, n: int) -> tuple[np.ndarray, np.ndarray]:
    s = sv.JAMES.get(sym, "both")
    return np.full(n, s in ("LONG", "both", "EITHER")), np.full(n, s in ("SHORT", "both", "EITHER"))


def series_row(ep: dict, venue: str, sym: str, s: pd.Series, ref: pd.Series | None) -> dict:
    lo, hi = float(s.min()), float(s.max())
    r = {"episode": ep["name"], "venue": venue, "pair": sym, "minutes": len(s), "low": lo, "low at": f"{s.idxmin():%m-%d %H:%M}",
         "high": hi, "minutes < 0.99": int((s < 0.99).sum()), "minutes > 1.01": int((s > 1.01).sum())}
    if ref is not None:
        j = pd.concat([s, ref], axis=1, join="inner").dropna()
        if len(j):
            g = (j.iloc[:, 0] / j.iloc[:, 1] - 1) * 1e4
            r.update({"gap to Binance, median bp": float(g.median()), "largest |gap| bp": float(g.abs().max()),
                      "minutes |gap| > 50 bp": int((g.abs() > 50).sum())})
    return r


# ── selftest ───────────────────────────────────────────────────────────────────────────────────────────────────
def cmd_selftest(a) -> int:
    import stabledeep as sd
    oks = []
    rng = np.random.default_rng(5)
    n = 20_000
    x = np.zeros(n)
    for i in range(1, n):
        x[i] = 0.97 * x[i - 1] + rng.normal(0, 1.2e-4)
    c = np.round((1 + x) / 1e-4) * 1e-4
    o = np.r_[c[0], c[:-1]]
    h = np.maximum(o, c) + 1e-4
    l = np.minimum(o, c) - 1e-4
    mean = np.r_[np.full(500, np.nan), np.full(n - 500, 1.0)]
    w = sl.ladder_weights(10, "ratchet")
    same = True
    for al_, as_ in ((True, True), (True, False), (False, True)):
        AL, AS = np.full(n, al_), np.full(n, as_)
        A = sd.sim3(o, h, l, c, mean, 1e-4, 4.0 + np.arange(10), 1e-4, w, AL, AS)
        B = sim_floor(o, h, l, c, mean, 1e-4, 4.0 + np.arange(10), 1e-4, w, AL, AS)
        same &= np.allclose(A["q"], B["q"]) and np.allclose(A["cash"], B["cash"]) and A["reversals"] == B["reversals"]
    oks.append(("with no floor and no cap it is stabledeep's book exactly (3 cases)", same))
    m = 60
    cc, hh, ll = np.full(m, 1.0), np.full(m, 1.0), np.full(m, 1.0)
    ll[5] = 0.9994
    cc[20:40], hh[20:40], ll[20:40] = 0.88, 0.88, 0.88
    sf = sim_floor(cc, hh, ll, cc, np.full(m, 1.0), 1e-4, np.array([4.0, 5.0]), 1e-4, np.array([0.5, 0.5]),
                   np.ones(m, dtype=bool), np.zeros(m, dtype=bool), np.full(m, 0.999), None, 0.001, 30, False)
    q0 = 0.5 / 0.9996 + 0.5 / 0.9995
    oks.append((f"a long ladder in a redeemable coin when the price falls to 0.88: closed at the floor 0.999 (cash "
                f"{sf['cash'][25]:.6f}, expected {-1 + q0 * 0.999:.6f}), not at 0.88; paid off {sf['paid'][0]:.3f} ladders",
                sf["q"][25] == 0 and abs(sf["cash"][25] - (-1 + q0 * 0.999)) < 1e-12 and sf["issuer exits"] == 1))
    cg, og, hg, lg = np.full(m, 1.0), np.full(m, 1.0), np.full(m, 1.0), np.full(m, 1.0)
    cg[20:40], lg[20:40] = 0.92, 0.92
    og[20] = 1.0
    sg_ = sim_floor(og, hg, lg, cg, np.full(m, 1.0), 1e-4, np.array([4.0, 5.0]), 1e-4, np.array([0.5, 0.5]),
                    np.ones(m, dtype=bool), np.zeros(m, dtype=bool), np.full(m, 0.999), None, 0.001, 30, False)
    oks.append((f"a gap from 1.00 to 0.92 inside one minute: the ladder fills and goes to the issuer in that minute "
                f"(position after {sg_['q'][20]:.3f}, cash {sg_['cash'][20]:.6f}, expected {-1 + q0 * 0.999:.6f})",
                sg_["q"][20] == 0 and abs(sg_["cash"][20] - (-1 + q0 * 0.999)) < 1e-12))
    cu = np.full(m, 1.0)
    hu = cu.copy()
    hu[5] = 1.0006
    cu[20:40] = 1.11
    hu[20:40] = 1.11
    sc = sim_floor(cu, hu, cu.copy(), cu, np.full(m, 1.0), 1e-4, np.array([4.0, 5.0]), 1e-4, np.array([0.5, 0.5]),
                   np.zeros(m, dtype=bool), np.ones(m, dtype=bool), None, np.full(m, 1.001), 0.001, 30, False)
    qs = 0.5 / 1.0004 + 0.5 / 1.0005
    oks.append((f"a short ladder when the price jumps to 1.11: bought back at the cap 1.001 (cash {sc['cash'][25]:.6f}, "
                f"expected {1 - qs * 1.001:.6f})", sc["q"][25] == 0 and abs(sc["cash"][25] - (1 - qs * 1.001)) < 1e-12))
    fl_, cp_ = floor_cap("FDUSDUSDT", pd.DatetimeIndex(["2025-04-02"]))
    oks.append((f"FDUSD/USDT floor {fl_[0]:.4f} (redeem FDUSD free, mint USDT 0.1%) and cap {cp_[0]:.6f} (mint FDUSD "
                f"free, redeem USDT 0.1%)", abs(fl_[0] - 0.999) < 1e-12 and abs(cp_[0] - 1 / 0.999) < 1e-12))
    fu, _ = floor_cap("USTUSDT", pd.DatetimeIndex(["2022-05-10"]))
    oks.append((f"UST has no floor: {fu[0]}", np.isnan(fu[0])))
    ti = pd.date_range("2025-01-01", periods=5 * 1440, freq="min")
    p = np.full(len(ti), 1.0)
    p[1000:1200] = 0.95
    p[1200:] = 0.9999
    ev = depeg_events(pd.Series(p, index=ti))
    oks.append((f"a depeg to 0.95 for 200 minutes that comes back: {len(ev)} event, extreme {ev[0]['extreme'] if ev else '-'}, "
                f"{ev[0]['hours off'] if ev else 0:.2f} h off, back after {ev[0]['back after, days'] if ev else '-'} days",
                len(ev) == 1 and ev[0]["extreme"] == 0.95 and abs(ev[0]["hours off"] - 200 / 60) < 1e-9
                and ev[0]["came back"] == "yes"))
    p2 = np.full(len(ti), 1.0)
    p2[1000:] = 0.5
    ev2 = depeg_events(pd.Series(p2, index=ti), horizon_d=2)
    oks.append((f"one that never comes back: '{ev2[0]['came back'] if ev2 else '-'}'", len(ev2) == 1 and ev2[0]["came back"] == "no"))
    tr = pd.DataFrame({"p": [0.90, 0.95, 0.999, 1.02], "q": [100.0, 100.0, 100.0, 100.0],
                       "t": np.array([0, 60_000, 120_000, 180_000]) + pd.Timestamp("2025-04-02").value // 10**6,
                       "bm": [True, False, True, False]})
    st = trade_stats(tr, "FDUSD", "USDT", 10.0, 50.0, 0.1, 0.0)
    b = next(r for r in st if r["side"] == "below par")
    eb1 = 0.999 / 0.90 - 1
    oks.append((f"trades: below par, two trades worth it ({b['trades']}); a resting bid met only the seller at 0.90: "
                f"profit {b['profit, 10% of that $k'] * 1e3:.4f} (0.1 x 90 x {eb1:.5f} = {0.1 * 90 * eb1:.4f})",
                b["trades"] == 2 and abs(b["profit, 10% of that $k"] * 1e3 - 0.1 * 90 * eb1) < 1e-9))
    for s_, ok in oks:
        print(f"  {'PASS' if ok else 'FAIL'}  {s_}")
    print("ALL PASS" if all(ok for _, ok in oks) else "SOME FAILED")
    return 0 if all(ok for _, ok in oks) else 1


def main() -> int:
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    cmds = {"fetch-trades": cmd_fetch_trades, "fetch-venues": cmd_fetch_venues, "run": cmd_run, "selftest": cmd_selftest}
    for name in cmds:
        p = sub.add_parser(name)
        p.add_argument("--root", default="~/hma_data/stable")
        p.add_argument("--to", default="2026-10-31")
        p.add_argument("--hurdle", type=float, default=10.0)
        p.add_argument("--stress", type=float, default=50.0)
        p.add_argument("--take", type=float, default=0.10)
        p.add_argument("--taker-bp", type=float, default=1.0)
        p.add_argument("--fee", type=float, default=0.0)
        p.add_argument("--rate", type=float, default=5.0)
        p.add_argument("--maint", type=float, default=0.05)
        p.add_argument("--floor-trig", type=float, default=10.0, help="bp through the floor or cap before the exit")
        p.add_argument("--cool-hours", type=float, default=24.0)
        p.add_argument("--base-url", default=sl.BASE, help=argparse.SUPPRESS)
        p.add_argument("--bybit-url", default="https://api.bybit.com", help=argparse.SUPPRESS)
        p.add_argument("--okx-url", default="https://www.okx.com", help=argparse.SUPPRESS)
        p.add_argument("--coinbase-url", default="https://api.exchange.coinbase.com", help=argparse.SUPPRESS)
        p.add_argument("--kraken-url", default="https://api.kraken.com", help=argparse.SUPPRESS)
        p.add_argument("--kraken-max-calls", type=int, default=400)
        p.add_argument("--timeout", type=float, default=30.0)
        p.add_argument("--tries", type=int, default=4)
        p.add_argument("--episode", default="", help="only episodes whose name contains this")
        p.add_argument("--pause-scale", type=float, default=1.0, help=argparse.SUPPRESS)
    a = ap.parse_args()
    global PAUSE
    PAUSE = a.pause_scale
    return cmds[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
