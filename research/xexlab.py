#!/usr/bin/env python3
"""
xexlab.py -- James's cross-exchange idea, first look (Nov 2026): "if we can predict when the crowd is about to get
longs liquidated on exchange A, go short on A and long on X where that is not happening."

What free history allows: funding and daily prices on Binance (Vision, already here), Bybit and Hyperliquid (their
public APIs, no keys). Liquidation prints per exchange are not freely kept, and the price gap between venues during a
cascade lives for seconds; neither is testable from daily data. So this asks the slower questions:

  fetch   Bybit linear USDT perpetuals (funding history, daily klines) and Hyperliquid (hourly funding, daily candles)
          for the coins ever among Binance's 100 most traded; incremental (a rerun fetches only what is new)
  run     1. how tightly the venues are tied: daily return gaps (Binance - Bybit, Binance - Hyperliquid)
          2. funding divergence: the daily funding spread between venues, how persistent it is, and a plain carry
             book -- long the venue with the lower 3-day funding, short the higher, when the gap is wide; after the
             price gap between venues and 10 bp a change of position
          3. James's direction: does Binance's crowd (the all-accounts long/short ratio) predict tomorrow's
             Binance-minus-Bybit funding and price gap? (rank correlation across coins, each day)

  python research/xexlab.py fetch
  python research/xexlab.py run --data ~/projects/marketlab/binance-data --strategy research/crowd_strategy.py
Nothing here sends orders.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import crowdlab as cl  # noqa: E402
import idealab as il  # noqa: E402
import nightlab as nl  # noqa: E402

BYBIT = "https://api.bybit.com"
HL = "https://api.hyperliquid.xyz/info"
DAY = 86_400_000
THRESH_BP = (2.0, 5.0, 10.0)


# ── fetch ───────────────────────────────────────────────────────────────────────────────────────────────────────
def _json(url: str, body: dict | None = None, tries: int = 5, timeout: float = 30.0):
    for k in range(tries):
        try:
            req = urllib.request.Request(url, data=json.dumps(body).encode() if body is not None else None,
                                         headers={"Content-Type": "application/json", "User-Agent": "research"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            if e.code in (400, 404):
                return None
            time.sleep(min(30, 2 ** k))
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError):
            time.sleep(min(30, 2 ** k))
    return None


def bybit_symbols() -> set[str]:
    out, cursor = set(), ""
    while True:
        q = {"category": "linear", "limit": 1000}
        if cursor:
            q["cursor"] = cursor
        j = _json(f"{BYBIT}/v5/market/instruments-info?{urllib.parse.urlencode(q)}")
        if not j or j.get("retCode") != 0:
            break
        for it in j["result"]["list"]:
            if it.get("quoteCoin") == "USDT" and it.get("contractType", "LinearPerpetual") == "LinearPerpetual":
                out.add(it["symbol"])
        cursor = j["result"].get("nextPageCursor") or ""
        if not cursor:
            break
    return out


def save_merge(f: Path, new: pd.DataFrame, key: str) -> pd.DataFrame:
    if f.exists():
        new = pd.concat([pd.read_csv(f), new], ignore_index=True)
    new = new.drop_duplicates(key).sort_values(key)
    f.parent.mkdir(parents=True, exist_ok=True)
    new.to_csv(f, index=False)
    return new


def fetch_bybit(sym: str, root: Path, since_ms: int, pause: float) -> tuple[int, int]:
    ff = root / "bybit_funding" / f"{sym}.csv"
    have = pd.read_csv(ff) if ff.exists() else pd.DataFrame(columns=["t", "rate"])
    newest = int(have["t"].max()) if len(have) else since_ms
    rows, end = [], int(time.time() * 1000)
    while end > newest:
        q = urllib.parse.urlencode({"category": "linear", "symbol": sym, "endTime": end, "limit": 200})
        j = _json(f"{BYBIT}/v5/market/funding/history?{q}")
        time.sleep(pause)
        if not j or j.get("retCode") != 0 or not j["result"]["list"]:
            break
        L = j["result"]["list"]
        rows += [(int(x["fundingRateTimestamp"]), float(x["fundingRate"])) for x in L]
        oldest = min(int(x["fundingRateTimestamp"]) for x in L)
        if oldest >= end or len(L) < 200:
            break
        end = oldest - 1
    n_f = len(rows)
    if rows:
        save_merge(ff, pd.DataFrame(rows, columns=["t", "rate"]).query("t >= @since_ms"), "t")
    fk = root / "bybit_kline" / f"{sym}.csv"
    havek = pd.read_csv(fk) if fk.exists() else pd.DataFrame(columns=["t", "close"])
    start = int(havek["t"].max()) if len(havek) else since_ms
    rows = []
    while True:
        q = urllib.parse.urlencode({"category": "linear", "symbol": sym, "interval": "D", "start": start, "limit": 1000})
        j = _json(f"{BYBIT}/v5/market/kline?{q}")
        time.sleep(pause)
        if not j or j.get("retCode") != 0 or not j["result"]["list"]:
            break
        L = j["result"]["list"]
        rows += [(int(x[0]), float(x[4]), float(x[6])) for x in L]
        newest_k = max(int(x[0]) for x in L)
        if len(L) < 1000 or newest_k <= start:
            break
        start = newest_k + 1
    if rows:
        save_merge(fk, pd.DataFrame(rows, columns=["t", "close", "turnover"]), "t")
    return n_f, len(rows)


def fetch_hl(coin: str, root: Path, since_ms: int, pause: float) -> tuple[int, int]:
    ff = root / "hl_funding" / f"{coin}.csv"
    have = pd.read_csv(ff) if ff.exists() else pd.DataFrame(columns=["t", "rate"])
    start = int(have["t"].max()) + 1 if len(have) else since_ms
    now = int(time.time() * 1000)
    rows = []
    while start < now:
        j = _json(HL, {"type": "fundingHistory", "coin": coin, "startTime": start})
        time.sleep(pause)
        if not j:
            break
        rows += [(int(x["time"]), float(x["fundingRate"])) for x in j]
        last = max(int(x["time"]) for x in j)
        if len(j) < 450 or last < start:
            break
        start = last + 1
    if rows:
        save_merge(ff, pd.DataFrame(rows, columns=["t", "rate"]), "t")
    fk = root / "hl_candle" / f"{coin}.csv"
    j = _json(HL, {"type": "candleSnapshot", "req": {"coin": coin, "interval": "1d", "startTime": since_ms,
                                                       "endTime": now}})
    time.sleep(pause)
    nk = 0
    if j:
        save_merge(fk, pd.DataFrame([(int(x["t"]), float(x["c"]), float(x["v"]) * float(x["c"])) for x in j],
                                    columns=["t", "close", "turnover"]), "t")
        nk = len(j)
    return len(rows), nk


def cmd_fetch(a) -> int:
    root = Path(a.out).expanduser()
    ctx = il.ctx_panel(a)
    P, start = ctx["P"], ctx["start"]
    inu = ctx["inu100"]
    vol = np.nanmean(np.where(inu[start:], P.qvol[start:], np.nan), axis=0)
    order = [j for j in np.argsort(-np.nan_to_num(vol)) if inu[start:, j].any()]
    syms = [P.syms[j] for j in order]
    since = int(pd.Timestamp(a.dev_from).value // 10**6)
    by = bybit_symbols()
    print(f"FETCH  {len(syms)} coins ever among Binance's 100 most traded; {len(by)} Bybit USDT perpetuals listed now",
          flush=True)
    if not by:
        print("   Bybit instruments call failed; check the connection to api.bybit.com")
    for k, s in enumerate(syms):
        if s in by:
            nf, nk = fetch_bybit(s, root, since, a.pause)
            if (k + 1) % 20 == 0 or k < 3:
                print(f"   bybit {k + 1}/{len(syms)} {s}: +{nf} funding, +{nk} days", flush=True)
    meta = _json(HL, {"type": "meta"})
    hl_names = {u["name"] for u in (meta or {}).get("universe", []) if not u.get("isDelisted")}
    hl_coins = [s[:-4] for s in syms if s.endswith("USDT") and s[:-4] in hl_names][: a.hl_top]
    print(f"   Hyperliquid: {len(hl_names)} perpetuals listed; fetching the {len(hl_coins)} most traded on Binance "
          f"(the API allows about one funding call a second)", flush=True)
    for k, c in enumerate(hl_coins):
        nf, nk = fetch_hl(c, root, since, a.hl_pause)
        if (k + 1) % 5 == 0 or k < 3:
            print(f"   hyperliquid {k + 1}/{len(hl_coins)} {c}: +{nf} funding, {nk} days", flush=True)
    print("done")
    return 0


# ── run ─────────────────────────────────────────────────────────────────────────────────────────────────────────
def venue_daily(root: Path, sub: str, name: str, days: pd.DatetimeIndex) -> tuple[pd.Series, pd.Series] | None:
    """(daily funding sum by UTC day, daily close) for one coin on Bybit or Hyperliquid."""
    pre = "bybit" if sub == "bybit" else "hl"
    ff, fk = root / f"{pre}_funding" / f"{name}.csv", root / f"{pre}_kline" / f"{name}.csv"
    if pre == "hl":
        fk = root / "hl_candle" / f"{name}.csv"
    if not ff.exists() or not fk.exists():
        return None
    F = pd.read_csv(ff)
    K = pd.read_csv(fk)
    f = F.groupby(pd.to_datetime(F["t"] // DAY * DAY, unit="ms"))["rate"].sum().reindex(days)
    c = pd.Series(K["close"].to_numpy(), index=pd.to_datetime(K["t"] // DAY * DAY, unit="ms")).groupby(level=0).last()
    return f, c.reindex(days)


def carry_book(fa: pd.DataFrame, fb: pd.DataFrame, ra: pd.DataFrame, rb: pd.DataFrame, thr: float,
               cost: float = 10e-4) -> pd.Series:
    """Per coin: when venue B's 3-day funding exceeds A's by more than thr (a day), long A short B for the next day
    (and the reverse); daily P&L = f_B - f_A + r_A - r_B per unit, less cost x |change of position|; averaged over the
    coins holding a position that day."""
    s = (fb - fa).rolling(3, min_periods=3).mean()
    pos = np.sign(s).where(s.abs() > thr, 0.0).shift(1).fillna(0.0)
    pnl = pos * (fb - fa) + pos * (ra - rb) - cost * pos.diff().abs().fillna(pos.abs())
    act = pos.abs() > 0
    return pnl.where(act | (pos.diff().abs() > 0)).mean(axis=1).fillna(0.0)


def cmd_run(a) -> int:
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.float_format", lambda x: f"{x:,.2f}")
    root = Path(a.out).expanduser()
    ctx = il.ctx_panel(a)
    P = ctx["P"]
    days = pd.DatetimeIndex(pd.to_datetime(P.dates)).normalize()
    dv, ho = il.periods(a)
    print("XEX  Binance vs Bybit vs Hyperliquid, daily (UTC). Funding = the sum of the day's prints; prices = daily "
          "closes; coins ever among Binance's 100 most traded.", flush=True)
    bin_f = pd.DataFrame(P.funding, index=days, columns=P.syms)
    bin_c = pd.DataFrame(P.close, index=days, columns=P.syms)
    crowd = pd.DataFrame(-nl._log(P.metrics["count_long_short_ratio"]), index=days, columns=P.syms)
    inu = pd.DataFrame(ctx["inu100"], index=days, columns=P.syms)
    V = {}
    for venue in ("bybit", "hl"):
        F, C = {}, {}
        for s in P.syms:
            name = s if venue == "bybit" else s[:-4]
            got = venue_daily(root, venue, name, days)
            if got is not None:
                F[s], C[s] = got
        V[venue] = (pd.DataFrame(F), pd.DataFrame(C))
        print(f"   {venue}: {len(F)} coins with data", flush=True)
    rows, gaps = [], []
    for venue, (Fv, Cv) in V.items():
        if Fv.empty:
            continue
        cols = [c for c in Fv.columns if c in bin_f.columns]
        fa, fb = bin_f[cols], Fv[cols]
        ra, rb = bin_c[cols].pct_change(), Cv[cols].pct_change()
        m = inu[cols].shift(1).fillna(False).astype(bool) & fa.notna() & fb.notna() & ra.notna() & rb.notna()
        fa, fb, ra, rb = fa.where(m), fb.where(m), ra.where(m), rb.where(m)
        g = (ra - rb).abs().stack() * 1e4
        sp = (fb - fa).stack() * 1e4
        ac = pd.Series({c: (fb[c] - fa[c]).autocorr(1) for c in cols if (fb[c] - fa[c]).notna().sum() > 60}).median()
        gaps.append({"Binance vs": venue, "coin-days": len(g), "|return gap| median bp": g.median(),
                     "90th bp": g.quantile(0.9), "99th bp": g.quantile(0.99),
                     "funding spread median bp/day": sp.median(), "|spread| 90th bp/day": sp.abs().quantile(0.9),
                     "spread day-to-day autocorr (median coin)": ac})
        for thr in THRESH_BP:
            b = carry_book(fa, fb, ra, rb, thr / 1e4)
            for lab, pp in (("dev", dv), ("held out", ho)):
                st = cl.stats(il.per(b, pp))
                rows.append({"Binance vs": venue, "threshold bp/day": thr, "period": lab, "%/yr": st.get("%/yr"),
                             "sharpe": st.get("sharpe"), "maxDD%": st.get("maxDD%")})
        # James's direction: does Binance's crowd predict tomorrow's gap?
        ic_f, ic_r = [], []
        X = crowd[cols].where(m)
        for t in range(1, len(days) - 1):
            x = X.iloc[t]
            yf = (fa.iloc[t + 1] - fb.iloc[t + 1])
            yr = (ra.iloc[t + 1] - rb.iloc[t + 1])
            ok = x.notna() & yf.notna() & yr.notna()
            if ok.sum() >= 15:
                ic_f.append((days[t], x[ok].rank().corr(yf[ok].rank())))
                ic_r.append((days[t], x[ok].rank().corr(yr[ok].rank())))
        for lab, ic in (("Binance - other funding", ic_f), ("Binance - other return", ic_r)):
            s_ = pd.Series(dict(ic)).dropna()
            for plab, pp in (("dev", dv), ("held out", ho)):
                v = il.per(s_, pp)
                rows.append({"Binance vs": venue, "threshold bp/day": np.nan, "period": plab,
                             "crowd -> tomorrow": lab, "IC x100": 100 * v.mean() if len(v) else np.nan,
                             "t": v.mean() / v.std() * np.sqrt(len(v)) if len(v) > 30 and v.std() > 0 else np.nan,
                             "days": len(v)})
    print("\n1. how tightly the venues are tied (coins in Binance's top 100 that day)")
    print(pd.DataFrame(gaps).to_string(index=False))
    R = pd.DataFrame(rows)
    print("\n2. the carry book: long the venue with lower 3-day funding, short the higher, when the gap is wider than "
          "the threshold; after the price gap and 10 bp a change (unlevered, % of the gross on one side)")
    print(R[R["threshold bp/day"].notna()][["Binance vs", "threshold bp/day", "period", "%/yr", "sharpe", "maxDD%"]]
          .to_string(index=False))
    print("\n3. does Binance's crowd (the all-accounts long/short ratio, faded: high = crowd short) predict tomorrow's "
          "Binance-minus-other gap? Mean daily rank correlation across coins x 100, with its t")
    if "crowd -> tomorrow" in R:
        print(R[R["crowd -> tomorrow"].notna()][["Binance vs", "crowd -> tomorrow", "period", "IC x100", "t", "days"]]
              .to_string(index=False))
    return 0


def cmd_selftest(a) -> int:
    oks = []
    days = pd.date_range("2024-01-01", periods=10)
    fa = pd.DataFrame({"X": [0.0] * 10}, index=days)
    fb = pd.DataFrame({"X": [0.002] * 10}, index=days)
    r0 = pd.DataFrame({"X": [0.0] * 10}, index=days)
    b = carry_book(fa, fb, r0, r0, 0.0005, cost=0.0)
    oks.append((f"B pays 20 bp a day more: from day 4 on long A short B earns 20 bp a day ({1e4 * b.iloc[5]:.1f}), "
                f"nothing before ({1e4 * b.iloc[2]:.1f})", abs(b.iloc[5] - 0.002) < 1e-12 and b.iloc[2] == 0))
    b2 = carry_book(fa, fb, r0, r0, 0.0005, cost=0.001)
    oks.append((f"... and the entry pays 10 bp once ({1e4 * b2.iloc[3]:.1f} on day 4)", abs(b2.iloc[3] - 0.001) < 1e-12))
    for s_, ok in oks:
        print(f"  {'PASS' if ok else 'FAIL'}  {s_}")
    print("ALL PASS" if all(ok for _, ok in oks) else "SOME FAILED")
    return 0 if all(ok for _, ok in oks) else 1


def main() -> int:
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    cmds = {"fetch": cmd_fetch, "run": cmd_run, "selftest": cmd_selftest}
    for name in cmds:
        p = sub.add_parser(name)
        p.add_argument("--strategy", default="research/crowd_strategy.py")
        p.add_argument("--data", default="~/projects/marketlab/binance-data")
        p.add_argument("--cache", default="~/hma_data/crowd")
        p.add_argument("--out", default="~/hma_data/xex")
        p.add_argument("--dev-from", default="2022-01-01")
        p.add_argument("--dev-to", default="2023-12-31")
        p.add_argument("--hold-from", default="2024-01-01")
        p.add_argument("--to", default="2026-10-31")
        p.add_argument("--warmup", type=int, default=60)
        p.add_argument("--pause", type=float, default=0.12, help="fetch: seconds between Bybit calls")
        p.add_argument("--hl-pause", type=float, default=1.1, help="fetch: seconds between Hyperliquid calls")
        p.add_argument("--hl-top", type=int, default=25, help="fetch: Hyperliquid coins (most traded on Binance first)")
    a = ap.parse_args()
    return cmds[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
