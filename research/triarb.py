#!/usr/bin/env python3
"""
triarb.py -- triangular arbitrage on one spot venue, measured on real top-of-book data from Tardis.dev (the first
day of every month is free, no API key).

A triangle is a quote currency Q (USDT), a cross C (BTC or ETH) and a coin X, with the three pairs X/Q, X/C and C/Q.
Two ways round, both at the touch (taker on every leg):
    Q -> C -> X -> Q :  buy C/Q at the ask, buy X/C at the ask, sell X/Q at the bid
    Q -> X -> C -> Q :  buy X/Q at the ask, sell X/C at the bid, sell C/Q at the bid
For every moment the product of the three prices beats 1 after fees, the scan records how long it lasted, how much
size was on all three touches (in Q), and whether it was still there after a reaction time L (the realistic test:
you see it at t, your orders land at t + L).

  download  quotes for every pair of every triangle, first day of the last N months (calls infra/tardis_free_days.py)
  scan      the measurement above, per triangle, direction, fee level and reaction time
  selftest  synthetic quotes with one planted opportunity

  python research/triarb.py download --exchange binance --months 3
  python research/triarb.py scan --exchange binance --fees 10,7.5,5,2,1,0 --latency-ms 0,5,20,50,200

Binance spot: the default data type is book_ticker (the exchange's own best bid/offer stream, every change);
elsewhere 'quotes' (Tardis top of book rebuilt from the order-book stream). Profit at top-of-book size is an upper
bound: anyone faster takes it first. Nothing here sends orders.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASES = ("XRP,BNB,SOL,DOGE,ADA,TRX,LINK,AVAX,SUI,XLM,TON,HBAR,BCH,LTC,DOT,UNI,NEAR,APT,AAVE,ETC,ICP,FIL,ATOM,ARB,OP")
FMT = {"binance": "{B}{Q}", "okex": "{B}-{Q}", "kucoin": "{B}-{Q}", "gate-io": "{B}_{Q}", "huobi": "{B}{Q}",
       "bybit-spot": "{B}{Q}", "bitget": "{B}{Q}", "bitfinex": "{B}{Q}", "crypto-com": "{B}_{Q}", "mexc": "{B}{Q}"}
COLS = ["local_timestamp", "ask_amount", "ask_price", "bid_price", "bid_amount"]


def _dtype(a) -> str:
    return a.dtype or ("book_ticker" if a.exchange == "binance" else "quotes")


def _sym(a, b: str, q: str) -> str:
    return (a.fmt or FMT.get(a.exchange, "{B}{Q}")).format(B=b, Q=q)


def _bases(a):
    return [x.strip().upper() for x in a.bases.split(",") if x.strip()]


def _crosses(a):
    return [x.strip().upper() for x in a.crosses.split(",") if x.strip()]


def _listed(exchange: str) -> set[str] | None:
    """Symbols Tardis has for the exchange (upper case), or None when the list cannot be fetched."""
    try:
        import json
        import urllib.request
        with urllib.request.urlopen(f"https://api.tardis.dev/v1/exchanges/{exchange}", timeout=30) as r:
            js = json.load(r)
        return {str(x["id"]).upper().replace("/", "-").replace(":", "-") for x in js.get("availableSymbols", [])}
    except Exception as err:                                   # noqa: BLE001
        print(f"  (could not fetch the Tardis symbol list: {type(err).__name__}; trying every pair)", flush=True)
        return None


def cmd_download(a) -> int:
    script = Path(__file__).resolve().parents[1] / "infra" / "tardis_free_days.py"
    q, cr = a.quote.upper(), _crosses(a)
    coins = list(dict.fromkeys(_bases(a) + cr))
    want = [_sym(a, x, y) for x in coins for y in [q] + cr if x != y]
    listed = _listed(a.exchange)
    have = [s for s in want if listed is None or s.upper() in listed]
    if listed is not None:
        print(f"  {len(have)} of {len(want)} pairs are listed on Tardis for {a.exchange}; skipped: "
              f"{', '.join(s for s in want if s not in have) or '-'}", flush=True)
    cmd = [sys.executable, str(script), "--venues", "", "--instruments", ",".join(f"{a.exchange}:{s}" for s in have),
           "--symbols", "X", "--types", _dtype(a), "--out", a.data]
    cmd += ["--dates", a.dates] if a.dates else ["--months", str(a.months)]
    print(" ".join(cmd[:4]) + " ... " + " ".join(cmd[-6:]), flush=True)
    return subprocess.call(cmd)


def _load(path: Path, step_us: int) -> dict | None:
    """Top of book, one row per time bucket (the last quote in it), cached next to the file."""
    cache = path.with_name(path.name + f".b{step_us}.npz")
    if cache.exists():
        z = np.load(cache)
        return {k: z[k] for k in z.files}
    if not path.exists():
        return None
    parts = []
    for ch in pd.read_csv(path, usecols=COLS, chunksize=5_000_000,
                          dtype={"local_timestamp": np.int64, "ask_amount": np.float64, "ask_price": np.float64,
                                 "bid_price": np.float64, "bid_amount": np.float64}):
        ch = ch.dropna()
        ch = ch[(ch.bid_price > 0) & (ch.ask_price > ch.bid_price) & (ch.ask_amount > 0) & (ch.bid_amount > 0)]
        if not len(ch):
            continue
        ch = ch.sort_values("local_timestamp", kind="stable")
        b = ch.local_timestamp.to_numpy() // step_us
        keep = np.r_[b[1:] != b[:-1], True]
        sub = ch[keep]
        parts.append(pd.DataFrame({"idx": b[keep], "ask": sub.ask_price.to_numpy(), "ask_amt": sub.ask_amount.to_numpy(),
                                   "bid": sub.bid_price.to_numpy(), "bid_amt": sub.bid_amount.to_numpy()}))
    if not parts:
        return None
    d = pd.concat(parts).drop_duplicates("idx", keep="last").sort_values("idx")
    out = {k: d[k].to_numpy() for k in ("idx", "ask", "ask_amt", "bid", "bid_amt")}
    np.savez(cache, **out)
    return out


def _state(S: dict, U: np.ndarray):
    p = np.searchsorted(S["idx"], U, side="right") - 1
    ok = p >= 0
    p = np.maximum(p, 0)
    return {k: S[k][p] for k in ("ask", "ask_amt", "bid", "bid_amt")}, ok


def _cycles(xq: dict, xc: dict, cq: dict):
    """Gross return and size on all three touches (in the quote currency) of both directions."""
    g1 = xq["bid"] / (cq["ask"] * xc["ask"]) - 1                       # Q -> C -> X -> Q
    s1 = np.minimum.reduce([cq["ask_amt"] * cq["ask"], xc["ask_amt"] * xc["ask"] * cq["ask"], xq["bid_amt"] * xq["bid"]])
    g2 = xc["bid"] * cq["bid"] / xq["ask"] - 1                         # Q -> X -> C -> Q
    s2 = np.minimum.reduce([xq["ask_amt"] * xq["ask"], xc["bid_amt"] * xc["bid"] * cq["bid"], cq["bid_amt"] * cq["bid"]])
    return (g1, s1), (g2, s2)


def _runs(mask: np.ndarray):
    if not mask.any():
        return np.empty(0, np.int64), np.empty(0, np.int64)
    d = np.diff(mask.astype(np.int8), prepend=0, append=0)
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


def scan_triangle(XQ: dict, XC: dict, CQ: dict, fees, lats_ms, step_us: int, cap: float = 0.05) -> list[dict]:
    U = np.union1d(np.union1d(XQ["idx"], XC["idx"]), CQ["idx"])
    sx, o1 = _state(XQ, U)
    sc, o2 = _state(XC, U)
    sq, o3 = _state(CQ, U)
    ok = o1 & o2 & o3
    U, sx, sc, sq = U[ok], {k: v[ok] for k, v in sx.items()}, {k: v[ok] for k, v in sc.items()}, \
        {k: v[ok] for k, v in sq.items()}
    if len(U) < 10:
        return []
    out = []
    step_ms = step_us / 1000
    for d, (g, size) in enumerate(_cycles(sx, sc, sq)):
        gbp = 1e4 * g
        base = {"dir": "Q>C>X>Q" if d == 0 else "Q>X>C>Q", "points": len(U),
                "gross_p50_bp": float(np.median(gbp)), "gross_p99_bp": float(np.percentile(gbp, 99)),
                "gross_max_bp": float(np.max(np.where(g < cap, gbp, -np.inf)))}
        for f in fees:
            net = (1 + g) * (1 - f / 1e4) ** 3 - 1
            s, e = _runs((net > 0) & (g < cap))
            dur = (U[np.minimum(e, len(U) - 1)] - U[s]) * step_ms
            for L in lats_ms:
                if len(s):
                    tl = U[s] + int(round(L * 1000 / step_us))
                    a1, _ = _state(XQ, tl)
                    a2, _ = _state(XC, tl)
                    a3, _ = _state(CQ, tl)
                    (h1, z1), (h2, z2) = _cycles(a1, a2, a3)
                    gl, zl = (h1, z1) if d == 0 else (h2, z2)
                    netl = (1 + gl) * (1 - f / 1e4) ** 3 - 1
                    got = (netl > 0) & (gl < cap)
                    prof = float((netl[got] * zl[got]).sum())
                    edge_l = float(np.median(1e4 * netl[got])) if got.any() else np.nan
                    size_l = float(np.median(zl[got])) if got.any() else np.nan
                else:
                    got, prof, edge_l, size_l = np.zeros(0, bool), 0.0, np.nan, np.nan
                out.append({**base, "fee_bp": f, "latency_ms": L, "runs": int(len(s)), "caught": int(got.sum()),
                            "profit_q": prof, "net_edge_p50_bp": edge_l, "size_p50_q": size_l,
                            "dur_p50_ms": float(np.median(dur)) if len(s) else np.nan})
    return out


def cmd_scan(a) -> int:
    root = Path(a.data).expanduser() / a.exchange / _dtype(a)
    if not root.exists():
        print(f"no data under {root}: run download")
        return 1
    step_us = int(a.step_ms * 1000)
    fees = [float(x) for x in a.fees.split(",")]
    lats = [float(x) for x in a.latency_ms.split(",")]
    q = a.quote.upper()
    days = sorted({p.name.split("_", 1)[0] for p in root.glob("*.csv.gz")})
    if a.dates:
        days = [d for d in days if d in a.dates.split(",")]
    rows = []
    for day in days:
        f = lambda b, qq: root / f"{day}_{_sym(a, b, qq)}.csv.gz"          # noqa: E731
        for c in _crosses(a):
            CQ = _load(f(c, q), step_us)
            if CQ is None:
                continue
            xs = [x for x in dict.fromkeys(_bases(a) + _crosses(a)) if x not in (c, q)]
            for x in xs:
                XQ, XC = _load(f(x, q), step_us), _load(f(x, c), step_us)
                if XQ is None or XC is None:
                    continue
                for r in scan_triangle(XQ, XC, CQ, fees, lats, step_us):
                    rows.append({"day": day, "triangle": f"{q}/{c}/{x}", **r})
                print(f"  {day} {q}/{c}/{x}: {len(XQ['idx']):,}/{len(XC['idx']):,}/{len(CQ['idx']):,} updates",
                      flush=True)
    if not rows:
        print("nothing scanned: are all three pairs of a triangle downloaded?")
        return 1
    R = pd.DataFrame(rows)
    out = Path(a.data).expanduser() / f"triarb_{a.exchange}.csv"
    R.to_csv(out, index=False)
    nd = R.day.nunique()
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 400)
    pd.set_option("display.float_format", lambda v: f"{v:,.2f}")
    print(f"\nTRIANGULAR ARBITRAGE  {a.exchange} ({_dtype(a)}), {nd} day(s), {R.triangle.nunique()} triangles, "
          f"time buckets of {a.step_ms:g} ms. Fee = taker fee per leg, bp (three legs).\n"
          f"runs = moments the triangle paid after fees; caught = still paying after the reaction time; profit = edge x "
          f"the smallest of the three touches, in {q}, per day (an upper bound: the fastest player takes it first)")
    print("\n1. all triangles together, per day")
    g = (R.groupby(["fee_bp", "latency_ms"]).agg(runs=("runs", "sum"), caught=("caught", "sum"),
                                                 profit=("profit_q", "sum")) / nd)
    print(g.unstack("latency_ms").round(1).to_string())
    print("\n2. how big the dislocations are before fees (bp; median over days)")
    gg = R[(R.fee_bp == fees[0]) & (R.latency_ms == lats[0])].groupby(["triangle", "dir"])[
        ["gross_p50_bp", "gross_p99_bp", "gross_max_bp"]].median()
    print(gg.sort_values("gross_p99_bp", ascending=False).head(30).to_string())
    for f in [x for x in sorted(set(fees)) if x > 0][:3]:
        sub = R[R.fee_bp == f]
        if not len(sub) or sub.runs.sum() == 0:
            continue
        prof = sub.pivot_table(index=["triangle", "dir"], columns="latency_ms", values="profit_q", aggfunc="sum") / nd
        prof.columns = [f"{q}/day @{c:g}ms" for c in prof.columns]
        z = sub[sub.latency_ms == lats[0]].groupby(["triangle", "dir"]).agg(
            runs=("runs", "sum"), dur_ms=("dur_p50_ms", "median"), size=("size_p50_q", "median"))
        z["runs"] /= nd
        t = z.join(prof)
        t = t[t.runs > 0].sort_values(prof.columns[0], ascending=False)
        print(f"\n3. fee {f:g} bp per leg: the triangles that paid, per day (profit by reaction time)")
        print(t.head(15).to_string() if len(t) else "   none")
    print(f"\nsaved {out}")
    return 0


def cmd_selftest(a) -> int:
    ok_all = []
    step = 1000                                                           # 1 ms buckets
    n = 10_000
    idx = np.arange(n, dtype=np.int64)
    one = np.ones(n)

    def S(ask, bid, amt=1e6):
        return {"idx": idx, "ask": ask * one, "ask_amt": amt * one, "bid": bid * one, "bid_amt": amt * one}
    # consistent prices: BTC/USDT 100,000; X/USDT 10; X/BTC 1e-4; spreads 1 bp
    CQ = S(100_010.0, 99_990.0, 10.0)
    XC = S(1.0001e-4, 0.9999e-4, 1e6)
    XQ = S(10.001, 9.999, 1e5)
    # plant: X/USDT bid jumps to 10.03 for 30 ms at t = 5000 -> Q>C>X>Q pays ~ +26 bp gross
    XQ["bid"][5000:5030] = 10.03
    r = pd.DataFrame(scan_triangle(XQ, XC, CQ, [5.0, 10.0], [0, 10, 50], step))
    d1 = r[r.dir == "Q>C>X>Q"].set_index(["fee_bp", "latency_ms"])
    ok_all.append(("planted 30 ms opportunity found once at 5 bp/leg", d1.loc[(5.0, 0), "runs"] == 1))
    ok_all.append(("gone after 10 bp/leg fees (26 bp gross < 30 bp)", d1.loc[(10.0, 0), "runs"] == 0))
    ok_all.append(("caught with a 10 ms reaction, missed with 50 ms",
                   d1.loc[(5.0, 10), "caught"] == 1 and d1.loc[(5.0, 50), "caught"] == 0))
    exp = ((10.03 / (100_010 * 1.0001e-4) - 1 + 1) * (1 - 5e-4) ** 3 - 1) * min(10 * 100_010, 1e6 * 1.0001e-4 * 100_010,
                                                                                   1e5 * 10.03)
    ok_all.append((f"profit = net edge x smallest touch ({d1.loc[(5.0, 0), 'profit_q']:.2f} vs {exp:.2f})",
                   abs(d1.loc[(5.0, 0), "profit_q"] - exp) < 1e-6))
    d2 = r[r.dir == "Q>X>C>Q"]
    ok_all.append(("the other direction pays nothing", d2.runs.sum() == 0))
    print()
    for name, ok in ok_all:
        print(f"   {'PASS' if ok else 'FAIL'}  {name}")
    good = all(ok for _, ok in ok_all)
    print(f"   VERDICT: {'ALL PASS' if good else 'SOMETHING FAILED'}")
    return 0 if good else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("download", "scan", "selftest"):
        p = sub.add_parser(name)
        p.add_argument("--data", default="~/hma_data/tardis")
        p.add_argument("--exchange", default="binance", help="Tardis spot exchange id (binance, okex, kucoin, gate-io, "
                                                             "huobi, bybit-spot, ...)")
        p.add_argument("--dtype", default="", help="quotes or book_ticker (default: book_ticker on binance)")
        p.add_argument("--fmt", default="", help="symbol format, e.g. '{B}-{Q}' (default per exchange)")
        p.add_argument("--quote", default="USDT")
        p.add_argument("--crosses", default="BTC,ETH")
        p.add_argument("--bases", default=BASES)
        p.add_argument("--months", type=int, default=3)
        p.add_argument("--dates", default="", help="YYYY-MM-DD list (only the 1st of a month is free)")
        p.add_argument("--fees", default="10,7.5,5,2,1,0", help="taker fee per leg, bp")
        p.add_argument("--latency-ms", default="0,5,20,50,200")
        p.add_argument("--step-ms", type=float, default=10.0, help="time bucket, ms")
    a = ap.parse_args()
    return {"download": cmd_download, "scan": cmd_scan, "selftest": cmd_selftest}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
