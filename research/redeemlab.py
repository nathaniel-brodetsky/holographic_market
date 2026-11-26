#!/usr/bin/env python3
"""
redeemlab.py -- being the arbitrageur instead of betting on one. Buy a stablecoin below the dollar on Binance and
redeem it with its issuer at $1, or mint it at $1 and sell it above, on Binance spot 1-minute data, 2021-2026.

Issuer terms, as published (checked 26 Nov 2026); "assumed" where an issuer publishes nothing:
  USDT  Tether        redeem the greater of 0.1% or $1,000; mint 0.1%; minimum $100,000; $150 verification;
                      "several days" (taken as 3 business days); not for US persons
  USDC  Circle Mint   standard redemption free, up to 2 business days (faster paths cost 3-10 bp above $2M a day
                      from 2024 until Oct 2026); USD payouts in US banking hours; institutions only
  FDUSD First Digital "zero fee minting and redemption, as long as you mint more than you redeem"; institutions only;
                      settlement not published (assumed 2 business days). A pure redeemer pays a fee it does not
                      publish: run with 0 and with --fdusd-net-bp (FDUSD/USDC's steady 16 bp discount suggests the
                      marginal redeemer's cost is about that)
  RLUSD Ripple Mint   no mint or redeem fees; runs "24/7, 365 days a year"; settlement not published (assumed 1 day)
  USD1  BitGo Mint    institutional minting and redemption from 2 Apr 2026 (counted only from then); fees and
                      settlement not published (assumed 5 bp, 2 business days)
  USDP, BUSD  Paxos   no fee, T+1; BUSD minting stopped on 21 Feb 2023 (redemption continued)
  USDe  Ethena        whitelisted addresses after KYC/AML, non-US; fees and settlement not published (assumed 0, 1 day)
  DAI                 counted as a dollar when it is the quote coin (its Peg Stability Module swaps it 1:1 for USDC)
  not redeemable here: UST (no redemption at $1), TUSD, U, BFUSD, XUSD, FRAX, USDS (no terms found); their gaps are
  shown for reference only.

Each minute whose close leaves an edge of at least --hurdle bp after both issuers' fees and a taker fee, on the
full loop in dollars (it holds whichever of the two coins is the one off its peg):
  below par   dollars -> mint the quote coin -> buy the coin at the close -> redeem it at $1
              edge = (1 - redeem fee of the coin) x (1 - mint fee of the quote) / p - 1
  above par   dollars -> mint the coin -> sell it at the close -> redeem the quote coin at $1
              edge = p x (1 - redeem fee of the quote) / (1 + mint fee of the coin) - 1
So a pair needs both issuers (DAI counts through its Peg Stability Module). Fills: a share --take of the minute's
whole volume, at the close (never the minute's low or high). The money is locked from the trade until the issuer pays: a withdrawal
delay, then the settlement days (business days for banking-hours issuers: a Saturday request starts on Monday).
Results with unlimited money, and with one shared pool of $1M / $10M / $50M across every coin, either first come
first served or keeping --reserve of it for stress edges; profit by year, the share earned while US banks were shut
(weekends, or outside 13:00-21:00 UTC), and how much of the pool was in use.
The issuer is assumed to pay. That is the whole risk: what the reserve reports and attestations are for.

  python research/redeemlab.py run
  python research/redeemlab.py selftest
Nothing here sends orders.
"""
from __future__ import annotations

import argparse
import heapq
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import stablelab as sl

TERMS = {
    "USDT": {"redeem": 10.0, "mint": 10.0, "days": 3, "biz": True},
    "USDC": {"redeem": 0.0, "mint": 0.0, "days": 2, "biz": True},
    "FDUSD": {"redeem": 0.0, "mint": 0.0, "days": 2, "biz": True},
    "RLUSD": {"redeem": 0.0, "mint": 0.0, "days": 1, "biz": False},
    "USD1": {"redeem": 5.0, "mint": 5.0, "days": 2, "biz": True, "from": "2026-04-02"},
    "USDP": {"redeem": 0.0, "mint": 0.0, "days": 1, "biz": True},
    "PAX": {"redeem": 0.0, "mint": 0.0, "days": 1, "biz": True},
    "BUSD": {"redeem": 0.0, "mint": 0.0, "days": 1, "biz": True, "mint_until": "2023-02-21"},
    "USDE": {"redeem": 0.0, "mint": 0.0, "days": 1, "biz": False},
    "DAI": {"redeem": 0.0, "mint": 0.0, "days": 0, "biz": False},
}
PAIRS = [("USDCUSDT", "USDC", "USDT"), ("FDUSDUSDT", "FDUSD", "USDT"), ("FDUSDUSDC", "FDUSD", "USDC"),
         ("RLUSDUSDT", "RLUSD", "USDT"), ("USD1USDT", "USD1", "USDT"), ("USD1USDC", "USD1", "USDC"),
         ("USDPUSDT", "USDP", "USDT"), ("PAXUSDT", "PAX", "USDT"), ("BUSDUSDT", "BUSD", "USDT"),
         ("USDCBUSD", "USDC", "BUSD"), ("USDPBUSD", "USDP", "BUSD"), ("PAXBUSD", "PAX", "BUSD"),
         ("FDUSDBUSD", "FDUSD", "BUSD"), ("USDEUSDT", "USDE", "USDT"), ("USDEUSDC", "USDE", "USDC"),
         ("USDTDAI", "USDT", "DAI"), ("BUSDDAI", "BUSD", "DAI"),
         ("TUSDUSDT", "TUSD", "USDT"), ("TUSDBUSD", "TUSD", "BUSD"), ("USTUSDT", "UST", "USDT"),
         ("USTBUSD", "UST", "BUSD"), ("UUSDT", "U", "USDT"), ("UUSDC", "U", "USDC"), ("BFUSDUSDT", "BFUSD", "USDT"),
         ("BFUSDUSDC", "BFUSD", "USDC"), ("USDSUSDT", "USDS", "USDT"), ("XUSDUSDT", "XUSD", "USDT"),
         ("FRAXUSDT", "FRAX", "USDT")]
PERIODS = [("2021-2023", "2021-01-01", "2023-12-31"), ("2024-2026", "2024-01-01", None)]


# ── the arithmetic ─────────────────────────────────────────────────────────────────────────────────────────────
def term(coin: str, kind: str, t: pd.DatetimeIndex, terms: dict, extra_bp: float = 0.0) -> np.ndarray:
    """The coin's fee (fraction) for `kind` ("redeem" or "mint") at each time; NaN where it is not available."""
    T = terms.get(coin)
    n = len(t)
    if T is None:
        return np.full(n, np.nan)
    f = np.full(n, (T[kind] + extra_bp) / 1e4)
    if "from" in T:
        f[t < pd.Timestamp(T["from"])] = np.nan
    if kind == "mint" and "mint_until" in T:
        f[t >= pd.Timestamp(T["mint_until"])] = np.nan
    return f


def edges(c: np.ndarray, t: pd.DatetimeIndex, base: str, quote: str, terms: dict, taker_bp: float,
          extra_bp: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """(edge below par, edge above par) per minute on the full loop in dollars, as fractions; NaN where one of the
    two issuers is not open to us."""
    tk = taker_bp / 1e4
    with np.errstate(invalid="ignore", divide="ignore"):
        below = ((1 - term(base, "redeem", t, terms, extra_bp)) * (1 - term(quote, "mint", t, terms, extra_bp))
                 / (c * (1 + tk)) - 1)
        above = (c * (1 - tk) * (1 - term(quote, "redeem", t, terms, extra_bp))
                 / (1 + term(base, "mint", t, terms, extra_bp)) - 1)
    return below, above


def release_ms(t_ms: np.ndarray, days: float, biz: bool, delay_h: float) -> np.ndarray:
    """When the issuer pays for a trade at t: a withdrawal delay, then `days` (business days, paid at 21:00 UTC,
    for banking-hours issuers: a request after 20:00 UTC or on a weekend starts the next business day)."""
    req = t_ms + int(delay_h * 3_600_000)
    if not biz:
        return req + int(days * 86_400_000)
    d = (req // 86_400_000).astype("datetime64[D]")
    late = (req % 86_400_000) >= 20 * 3_600_000
    start = np.busday_offset(d + late.astype("timedelta64[D]"), 0, roll="forward")
    pay = np.busday_offset(start, int(round(days)), roll="forward")
    return pay.astype("datetime64[ms]").astype(np.int64) + 21 * 3_600_000


def episodes(mask: np.ndarray, t_ms: np.ndarray, gap_min: int = 60) -> list[tuple[int, int]]:
    """Runs of opportunity minutes, joined across gaps up to gap_min minutes: (first, last) indices."""
    ix = np.flatnonzero(mask)
    if not len(ix):
        return []
    br = np.flatnonzero(np.diff(t_ms[ix]) > gap_min * 60_000)
    starts = np.r_[0, br + 1]
    ends = np.r_[br, len(ix) - 1]
    return [(int(ix[s]), int(ix[e])) for s, e in zip(starts, ends)]


def pool(events: list, capital: float, reserve: float = 0.0, stress: float = np.inf, t_end: int | None = None) -> dict:
    """One shared pool. events: (t_ms, edge, wanted $, release_ms, coin, year, banks closed) sorted by time. Each takes
    what is free, locks it until the issuer pays, and gets it back with the edge. Calm trades (edge below `stress`)
    may not dip into the last `reserve` share of the pool: that part waits for stress. Also returns the profit by
    year and by coin, the part earned while US banks were closed, and the time-weighted share of the pool in use."""
    free, locked, prof, used, n = capital, [], 0.0, 0.0, 0
    by_year, by_coin, closed = {}, {}, 0.0
    lp, util, cur, t_first = 0.0, 0.0, None, None
    for ev in events:
        t, e, want, rel, coin, yr, shut = ev
        if cur is None:
            cur = t_first = t
        while locked and locked[0][0] <= t:
            r_t, back, principal = heapq.heappop(locked)
            util += lp * (r_t - cur)
            cur = r_t
            lp -= principal
            free += back
        util += lp * (t - cur)
        cur = t
        room = free if e >= stress else max(free - reserve * capital, 0.0)
        x = min(want, room)
        if x <= 0:
            continue
        free -= x
        lp += x
        heapq.heappush(locked, (rel, x * (1 + e), x))
        g = x * e
        prof += g
        used += x
        n += 1
        by_year[yr] = by_year.get(yr, 0.0) + g
        by_coin[coin] = by_coin.get(coin, 0.0) + g
        if shut:
            closed += g
    while locked:
        r_t, back, principal = heapq.heappop(locked)
        util += lp * (r_t - cur)
        cur = r_t
        lp -= principal
    span = max((t_end or cur or 0) - (t_first or 0), 1)
    return {"profit": prof, "traded": used, "trades": n, "by year": by_year, "by coin": by_coin,
            "banks closed": closed, "in use": util / (capital * span) if t_first is not None else 0.0}


# ── run ────────────────────────────────────────────────────────────────────────────────────────────────────────
def cmd_run(a) -> int:
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.float_format", lambda x: f"{x:,.2f}")
    t0 = time.time()
    root = Path(a.root).expanduser()
    print(f"REDEEMLAB  buy below par and redeem at $1 / mint at $1 and sell above par, Binance spot 1-minute closes. "
          f"Edge needed: {a.hurdle:g} bp after fees and a {a.taker_bp:g} bp taker fee; we take {100 * a.take:g}% of "
          f"each minute's volume; money locked {a.delay_h:g} h for the withdrawal plus the issuer's settlement. "
          f"({time.strftime('%H:%M:%S')})")
    print("   terms used (fees in bp; days = settlement; biz = business days only):")
    print(pd.DataFrame([{"coin": k, **{kk: str(vv) for kk, vv in v.items()}} for k, v in TERMS.items()]).to_string(index=False))
    rows, eps_rows, data = [], [], []
    for sym, base, quote in PAIRS:
        df = sl.load_pair(root / "spot1m", sym, root / "cache")
        if df is None:
            continue
        for plab, p0, p1 in PERIODS:
            end = pd.Timestamp(p1 or a.to) + pd.Timedelta(days=1)
            d = df[(df.index >= pd.Timestamp(p0)) & (df.index < end)]
            if len(d) < 1440:
                continue
            t = d.index
            t_ms = t.as_unit("ms").asi8
            c, qv = d["c"].to_numpy(), d["qv"].to_numpy()
            data.append((plab, sym, base, quote, t, t_ms, c, qv))
            yrs = max(len(d) / sl.YEAR_MIN, 1 / 365)
            buy, above = edges(c, t, base, quote, TERMS, a.taker_bp)
            gap_lo = (1 / c - 1) * 1e4
            gap_hi = (c - 1) * 1e4
            take = a.take * qv
            for side, e in (("below par", buy), ("above par", above)):
                ok = np.nan_to_num(e, nan=-9) >= a.hurdle / 1e4
                big = np.nan_to_num(e, nan=-9) >= a.stress / 1e4
                ref = (gap_lo if side == "below par" else gap_hi) >= a.hurdle
                redeemable = np.isfinite(e).any()
                rows.append({"period": plab, "pair": sym, "side": side,
                             "loop": (f"mint {quote}, redeem {base}") if side == "below par" else
                             (f"mint {base}, redeem {quote}"),
                             "issuer path": "yes" if redeemable else "none",
                             "minutes/yr": (ok if redeemable else ref).sum() / yrs,
                             f"of them >= {a.stress:g} bp": big.sum() / yrs if redeemable else np.nan,
                             "best edge %": 100 * float(np.nanmax(e)) if redeemable else
                             (np.max(gap_lo if side == "below par" else gap_hi) / 100 if ref.any() else np.nan),
                             "volume then $M": float(qv[ok if redeemable else ref].sum()) / 1e6,
                             "profit $k/yr, calm": float(np.sum((take * e)[ok & ~big])) / yrs / 1e3 if redeemable else np.nan,
                             "profit $k/yr, stress": float(np.sum((take * e)[big])) / yrs / 1e3 if redeemable else np.nan})
                if not redeemable:
                    continue
                for j0, j1 in episodes(ok, t_ms):
                    seg = slice(j0, j1 + 1)
                    okk = ok[seg]
                    eps_rows.append({"period": plab, "pair": sym, "side": side, "from": f"{t[j0]:%Y-%m-%d %H:%M}",
                                     "hours": (t_ms[j1] - t_ms[j0]) / 3.6e6 + 1 / 60, "minutes in": int(okk.sum()),
                                     "best price": float(np.min(c[seg]) if side == "below par" else np.max(c[seg])),
                                     "best edge %": 100 * float(np.nanmax(e[seg])),
                                     "volume $M": float(qv[seg][okk].sum()) / 1e6,
                                     "profit $k": float(np.sum(take[seg][okk] * e[seg][okk])) / 1e3})
    R = pd.DataFrame(rows)
    print(f"\n1. EVERY PAIR: minutes a year with an edge of at least {a.hurdle:g} bp, how many of them {a.stress:g} bp or "
          f"more (stress), the best edge, the volume in those minutes, and the profit taking {100 * a.take:g}% of it with "
          f"unlimited money, calm and stress apart (pairs with no issuer path: the gaps, for reference)")
    if not R.empty:
        R = R[(R["minutes/yr"] > 0) | (R["issuer path"] == "yes")]
        print(R.sort_values(["period", "profit $k/yr, stress"], ascending=[True, False],
                            na_position="last").to_string(index=False))
    E = pd.DataFrame(eps_rows)
    print("\n2. THE EPISODES THAT PAID MOST (unlimited money), each period")
    if not E.empty:
        for plab, _, _ in PERIODS:
            Ei = E[E["period"] == plab].sort_values("profit $k", ascending=False).head(15)
            print(f"   {plab}: {int((E['period'] == plab).sum())} episodes")
            print(Ei.drop(columns=["period"]).to_string(index=False))

    def collect(terms: dict, extra_days: float, extra_bp: float, min_bp: float) -> dict:
        ev = {}
        for plab, sym, base, quote, t, t_ms, c, qv in data:
            b_, a_ = edges(c, t, base, quote, terms, a.taker_bp, extra_bp)
            for side, e in (("below par", b_), ("above par", a_)):
                sel = np.flatnonzero(np.nan_to_num(e, nan=-9) >= min_bp / 1e4)
                if not len(sel):
                    continue
                cn = base if side == "below par" else quote
                T = terms[cn]
                rel = release_ms(t_ms[sel], T["days"] + extra_days, T["biz"], a.delay_h)
                ts = t[sel]
                shut = (ts.dayofweek >= 5) | (ts.hour < 13) | (ts.hour >= 21)
                ev.setdefault(plab, []).extend(zip(t_ms[sel], e[sel], a.take * qv[sel], rel, [cn] * len(sel),
                                                   ts.year, shut))
        return ev
    fd = {k: dict(v) for k, v in TERMS.items()}
    fd["FDUSD"]["redeem"] = a.fdusd_net_bp
    scen = [("as published (FDUSD free)", TERMS, 0, 0.0, a.hurdle),
            (f"FDUSD redemption {a.fdusd_net_bp:g} bp (a net redeemer)", fd, 0, 0.0, a.hurdle),
            ("all fees +10 bp, settlement +2 days", TERMS, 2, 10.0, a.hurdle),
            (f"stress only (edges >= {a.stress:g} bp)", TERMS, 0, 0.0, a.stress),
            (f"stress only, FDUSD {a.fdusd_net_bp:g} bp, +2 days", fd, 2, 0.0, a.stress)]
    print("\n3. ONE SHARED POOL: money waits locked until each issuer pays; the next opportunity takes what is free. "
          "Calm-time edges hang on exact fees nobody publishes in full; stress edges do not")
    prow, yrow = [], []
    for name, terms, xd, xb, mb in scen:
        ev = collect(terms, xd, xb, mb)
        for plab, p0, p1 in PERIODS:
            yrs = ((pd.Timestamp(p1 or a.to) - pd.Timestamp(p0)).days + 1) / 365
            t_end = (pd.Timestamp(p1 or a.to) + pd.Timedelta(days=1)).value // 10**6
            evs = sorted(ev.get(plab, []))
            for K in (1e6, 1e7, 5e7):
                for res in (0.0, a.reserve):
                    if res and mb >= a.stress:
                        continue
                    r = pool(evs, K, res, a.stress / 1e4, t_end)
                    top = max(r["by coin"], key=r["by coin"].get) if r["by coin"] else ""
                    prow.append({"terms": name, "period": plab, "pool $M": K / 1e6,
                                 "kept for stress": f"{100 * res:.0f}%", "profit $k/yr": r["profit"] / yrs / 1e3,
                                 "% a year": 100 * r["profit"] / yrs / K, "in use, % of the start": 100 * r["in use"],
                                 "earned with US banks shut %": 100 * r["banks closed"] / r["profit"] if r["profit"] > 0 else np.nan,
                                 "top coin": f"{top} {100 * r['by coin'].get(top, 0) / r['profit']:.0f}%" if r["profit"] > 0 else "",
                                 "trades/yr": r["trades"] / yrs})
                    if K == 1e7 and (res or mb >= a.stress) and name in (scen[0][0], scen[3][0]):
                        for y_, g in sorted(r["by year"].items()):
                            yrow.append({"terms": name, "kept for stress": f"{100 * res:.0f}%", "year": int(y_),
                                         "profit $k": g / 1e3, "% of the $10M pool": 100 * g / K})
    print(pd.DataFrame(prow).to_string(index=False))
    print(f"\n4. YEAR BY YEAR, $10M pool: lumpy, as crises are ('kept for stress' = calm trades never use the last "
          f"{100 * a.reserve:.0f}% of the pool)")
    if yrow:
        print(pd.DataFrame(yrow).to_string(index=False))
    print(f"\n   (the pool sits idle between episodes: what it earns there, in a money-market fund or a reward account, "
          f"comes on top.) done in {time.time() - t0:,.0f} s")
    return 0


# ── selftest ───────────────────────────────────────────────────────────────────────────────────────────────────
def cmd_selftest(a) -> int:
    oks = []
    t = pd.DatetimeIndex(["2025-04-02 15:00", "2025-04-02 15:01", "2025-04-02 15:02"])
    b, ab = edges(np.array([0.90, 1.00, 1.02]), t, "FDUSD", "USDT", TERMS, 1.0)
    eb = 1.0 * 0.999 / (0.9 * 1.0001) - 1
    oks.append((f"FDUSD/USDT at 0.90: mint USDT (0.1%), buy FDUSD, redeem it free: edge {100 * b[0]:.3f}% "
                f"(expected {100 * eb:.3f}%)", abs(b[0] - eb) < 1e-12))
    ea = 1.02 * 0.9999 * 0.999 / 1.0 - 1
    oks.append((f"FDUSD/USDT at 1.02: mint FDUSD free, sell, redeem USDT (0.1%): edge {100 * ab[2]:.3f}% "
                f"(expected {100 * ea:.3f}%)", abs(ab[2] - ea) < 1e-12))
    t2 = pd.DatetimeIndex(["2022-05-12 10:00"])
    b2, a2 = edges(np.array([1.05]), t2, "USDC", "USDT", TERMS, 0.0)
    oks.append((f"USDC/USDT at 1.05 (USDT the cheap one): mint USDC, sell for USDT, redeem USDT: {100 * a2[0]:.3f}% "
                f"(1.05 x 0.999 - 1 = {100 * (1.05 * 0.999 - 1):.3f}%): right whichever coin is off its peg",
                abs(a2[0] - (1.05 * 0.999 - 1)) < 1e-12))
    t3 = pd.DatetimeIndex(["2026-03-01", "2026-05-01"])
    b3, _ = edges(np.array([0.95, 0.95]), t3, "USD1", "USDT", TERMS, 0.0)
    eu = 0.9995 * 0.999 / 0.95 - 1
    oks.append((f"USD1 counts only from BitGo Mint (2 Apr 2026): before {b3[0]}, after {100 * b3[1]:.2f}% "
                f"(expected {100 * eu:.2f}%)", np.isnan(b3[0]) and abs(b3[1] - eu) < 1e-12))
    _, a4 = edges(np.array([1.02]), pd.DatetimeIndex(["2024-01-01"]), "UST", "USDT", TERMS, 0.0)
    oks.append((f"UST has no issuer path: {a4[0]}", np.isnan(a4[0])))
    sat = np.array([pd.Timestamp("2023-03-11 14:00").value // 10**6])
    r_ = release_ms(sat, 2, True, 2.0)
    oks.append((f"a Saturday request, 2 business days: paid {pd.Timestamp(int(r_[0]), unit='ms')} (Wednesday 21:00)",
                pd.Timestamp(int(r_[0]), unit="ms") == pd.Timestamp("2023-03-15 21:00")))
    r24 = release_ms(sat, 1, False, 2.0)
    oks.append((f"24/7 issuer, 1 day: paid {pd.Timestamp(int(r24[0]), unit='ms')} (Sunday 16:00)",
                pd.Timestamp(int(r24[0]), unit="ms") == pd.Timestamp("2023-03-12 16:00")))
    ev = [(0, 0.10, 80.0, 100, "A", 2023, False), (1, 0.10, 80.0, 100, "A", 2023, True),
          (200, 0.05, 200.0, 300, "B", 2024, False)]
    r = pool(ev, 100.0, 0.0, np.inf, 300)
    oks.append((f"pool of 100: takes 80 then 20 at once; after they pay (110 back) takes 110 at 5%: profit "
                f"{r['profit']:.2f} (8 + 2 + 5.5); by year {r['by year']}; with banks shut {r['banks closed']:.1f}; "
                f"in use {100 * r['in use']:.1f}% (80 for 1, 100 for 99, 110 for 100, of 100 x 300)",
                abs(r["profit"] - 15.5) < 1e-9 and r["trades"] == 3 and abs(r["by year"][2023] - 10) < 1e-9
                and abs(r["banks closed"] - 2) < 1e-9 and abs(r["in use"] - (80 * 1 + 100 * 99 + 110 * 100) / (100 * 300)) < 1e-9))
    ev2 = [(0, 0.001, 100.0, 50, "A", 2023, False), (10, 0.05, 100.0, 60, "B", 2023, False)]
    r2 = pool(ev2, 100.0, 0.5, 0.005, 60)
    oks.append((f"keeping half for stress: the 10 bp trade takes only 50, the 5% one then gets the other 50: profit "
                f"{r2['profit']:.3f} (0.05 + 2.5)", abs(r2["profit"] - 2.55) < 1e-9))
    m = np.zeros(300, dtype=bool)
    m[[10, 11, 12, 50, 200]] = True
    tm = np.arange(300) * 60_000
    oks.append((f"episodes joined across gaps up to 60 minutes: {episodes(m, tm)} ([(10, 50), (200, 200)])",
                episodes(m, tm) == [(10, 50), (200, 200)]))
    for s_, ok in oks:
        print(f"  {'PASS' if ok else 'FAIL'}  {s_}")
    print("ALL PASS" if all(ok for _, ok in oks) else "SOME FAILED")
    return 0 if all(ok for _, ok in oks) else 1


def main() -> int:
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    cmds = {"run": cmd_run, "selftest": cmd_selftest}
    for name in cmds:
        p = sub.add_parser(name)
        p.add_argument("--root", default="~/hma_data/stable")
        p.add_argument("--to", default="2026-10-31")
        p.add_argument("--hurdle", type=float, default=10.0, help="edge needed after fees, bp")
        p.add_argument("--taker-bp", type=float, default=1.0)
        p.add_argument("--take", type=float, default=0.10, help="share of each minute's volume we can take")
        p.add_argument("--delay-h", type=float, default=2.0, help="hours to withdraw from the exchange")
        p.add_argument("--stress", type=float, default=50.0, help="edges this large (bp) count as stress")
        p.add_argument("--reserve", type=float, default=0.5, help="share of the pool calm trades may not use")
        p.add_argument("--fdusd-net-bp", type=float, default=20.0,
                       help="FDUSD redemption fee for a net redeemer (First Digital: free only while you mint more)")
    a = ap.parse_args()
    return cmds[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
