#!/usr/bin/env python3
"""
btcdom_study.py -- test the BTCDOM stat-arb ideas on Binance public 1-minute data.

Two trades are tested:

  A. two legs: BTCDOMUSDT perpetual vs ETHBTC ("buy/buy, sell/sell")
       spread s = ln BTCDOM - beta * ln(1/ETHBTC)      beta fitted on the training part only
       entry when the causal z-score of s exceeds k, exit when it crosses its rolling mean;
       acts on the NEXT minute's close; funding on the BTCDOM leg is charged when a trade
       spans a funding time; costs per round trip are set by fees and half-spreads below.

  B. the real peg: BTCDOMUSDT perpetual vs its own index (Binance index price klines)
       basis b = 1e4 * ln(perp / index): how often and how long it exceeds the cost of
       replicating the index (perp + BTC + up to 20 alt legs).

Data (no API key; public endpoints):
  fapi /fapi/v1/klines             BTCDOMUSDT perp 1m
  fapi /fapi/v1/indexPriceKlines   BTCDOMUSDT index 1m
  fapi /fapi/v1/fundingRate        BTCDOMUSDT funding
  api  /api/v3/klines              ETHBTC spot 1m

  python research/btcdom_study.py download --days 90            # -> ~/hma_data/btcdom/*.csv
  python research/btcdom_study.py analyze                        # both tests, train 60 % / test 40 %
  python research/btcdom_study.py analyze --fee-dom 1.76 --fee-ethbtc 7.5 --hs-dom 1.0

Nothing here sends orders.
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

FAPI = "https://fapi.binance.com"
SAPI = "https://api.binance.com"


# ── download ──────────────────────────────────────────────────────────────────
def _get(url: str):
    for k in range(5):
        try:
            with urllib.request.urlopen(url, timeout=20) as r:
                return json.loads(r.read())
        except Exception as e:                                  # noqa: BLE001
            if k == 4:
                raise
            print(f"    retry {k + 1}: {e}")
            time.sleep(2 * (k + 1))


def _klines(base: str, path: str, key: str, sym: str, start_ms: int, end_ms: int, limit: int) -> pd.DataFrame:
    out, t = [], start_ms
    while t < end_ms:
        rows = _get(f"{base}{path}?{key}={sym}&interval=1m&startTime={t}&endTime={end_ms}&limit={limit}")
        if not rows:
            break
        out += rows
        t = int(rows[-1][0]) + 60_000
        time.sleep(0.25)
    df = pd.DataFrame(out).iloc[:, :6]
    df.columns = ["ts", "open", "high", "low", "close", "volume"]
    df["ts"] = pd.to_datetime(df.ts.astype("int64"), unit="ms", utc=True)
    for c in ["open", "high", "low", "close", "volume"]:
        df[c] = df[c].astype(float)
    return df.drop_duplicates("ts").set_index("ts")


def _funding(sym: str, start_ms: int, end_ms: int) -> pd.DataFrame:
    out, t = [], start_ms
    while t < end_ms:
        rows = _get(f"{FAPI}/fapi/v1/fundingRate?symbol={sym}&startTime={t}&endTime={end_ms}&limit=1000")
        if not rows:
            break
        out += rows
        t = int(rows[-1]["fundingTime"]) + 1
        time.sleep(0.25)
    df = pd.DataFrame(out)
    df["ts"] = pd.to_datetime(df.fundingTime.astype("int64"), unit="ms", utc=True)
    df["rate"] = df.fundingRate.astype(float)
    return df[["ts", "rate"]].drop_duplicates("ts").set_index("ts")


def cmd_download(a) -> int:
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    end = int(time.time() // 60 * 60 * 1000)
    start = end - a.days * 86_400_000
    jobs = [("perp", lambda: _klines(FAPI, "/fapi/v1/klines", "symbol", "BTCDOMUSDT", start, end, 1500)),
            ("index", lambda: _klines(FAPI, "/fapi/v1/indexPriceKlines", "pair", "BTCDOMUSDT", start, end, 1500)),
            ("ethbtc", lambda: _klines(SAPI, "/api/v3/klines", "symbol", "ETHBTC", start, end, 1000)),
            ("funding", lambda: _funding("BTCDOMUSDT", start, end))]
    for name, fn in jobs:
        print(f"downloading {name} ...", flush=True)
        df = fn()
        df.to_csv(out / f"{name}.csv")
        print(f"  {name}: {len(df):,} rows  {df.index.min()} .. {df.index.max()}")
    return 0


# ── analysis ──────────────────────────────────────────────────────────────────
def _read(path: Path) -> pd.DataFrame:
    """CSV written by `download`; timestamps can mix formats (funding times carry milliseconds)."""
    df = pd.read_csv(path, index_col=0)
    df.index = pd.to_datetime(df.index, utc=True, format="ISO8601").floor("min")
    return df[~df.index.duplicated()].sort_index()


def half_life(s: np.ndarray, step: int) -> tuple[float, float]:
    v = s[::step]
    ds, lag = np.diff(v), v[:-1]
    X = np.column_stack([np.ones_like(lag), lag])
    coef, *_ = np.linalg.lstsq(X, ds, rcond=None)
    e = ds - X @ coef
    se = np.sqrt(e.var(ddof=2) / ((lag - lag.mean()) ** 2).sum())
    b = coef[1]
    if b >= 0:
        hl = np.inf
    elif b <= -1:
        hl = 0.0                                 # reverts within one step
    else:
        hl = -np.log(2) / np.log(1 + b) * step
    return hl, b / se


def zscore_trades(s, fund_bps, lo, hi, W, k, timeout):
    """Causal z-score mean reversion on spread s (bps). fund_bps[i] = funding paid by a LONG
    BTCDOM position at minute i (0 elsewhere). Returns rows (gross_bps, funding_bps, hold_min)."""
    ser = pd.Series(s)
    m = ser.rolling(W, min_periods=W).mean().shift(1).to_numpy()
    sd = ser.rolling(W, min_periods=W).std().shift(1).to_numpy()
    z = (s - m) / sd
    cum_f = np.cumsum(fund_bps)
    res, i = [], lo
    while i < hi - 2:
        if np.isfinite(z[i]) and abs(z[i]) >= k:
            d = -np.sign(z[i])                     # +1 = long spread = long BTCDOM, long 1/ETHBTC (short ETHBTC)
            e = i + 1
            j = e
            while j < hi - 2 and j - e < timeout:
                j += 1
                if np.isfinite(z[j]) and np.sign(z[j]) != np.sign(z[i]):
                    break
            x = j + 1
            fund = d * (cum_f[x] - cum_f[e])       # long BTCDOM pays positive funding
            res.append((d * (s[x] - s[e]), -fund, x - e))
            i = x
        else:
            i += 1
    return np.array(res) if res else np.zeros((0, 3))


def tstat(x):
    return x.mean() / (x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 2 else np.nan


def cmd_analyze(a) -> int:
    d = Path(a.data).expanduser()
    perp = _read(d / "perp.csv").close.rename("dom")
    eth = _read(d / "ethbtc.csv").close.rename("ethbtc")
    df = pd.concat([perp, eth], axis=1, join="inner").dropna()
    n = len(df)
    cut = int(n * a.train)
    print(f"A. BTCDOMUSDT perp vs ETHBTC: {n:,} minutes  {df.index[0]} .. {df.index[-1]}   "
          f"train {df.index[0].date()}..{df.index[cut].date()}  test ..{df.index[-1].date()}")

    x = np.log(df.dom.to_numpy())
    y = np.log(1 / df.ethbtc.to_numpy())
    rx, ry = np.diff(x[:cut][::15]), np.diff(y[:cut][::15])
    beta = np.cov(rx, ry)[0, 1] / ry.var()
    for h in (1, 15, 60, 240):
        ax, ay = np.diff(x[::h]), np.diff(y[::h])
        b = np.cov(ax, ay)[0, 1] / ay.var()
        r2 = np.corrcoef(ax, ay)[0, 1] ** 2
        print(f"   {h:4d}m returns: beta {b:4.2f}  R2 {r2:4.2f}")
    s = (x - beta * y) * 1e4
    s -= s[:cut].mean()
    print(f"   hedge ratio (train, 15m): beta = {beta:.3f}  -> ETHBTC notional = {beta:.2f} x BTCDOM notional")
    for k in (60, 240, 1440, 4320):
        if k < n:
            print(f"   spread move over {k:5d} min: sd {np.std(s[k:] - s[:-k]):6.1f} bp")
    for step in (1, 15, 60):
        hl_tr, t_tr = half_life(s[:cut], step)
        hl_te, t_te = half_life(s[cut:], step)
        print(f"   half-life @{step:3d}m sampling: train {hl_tr:8.0f} min (DF t {t_tr:5.2f})   "
              f"test {hl_te:8.0f} min (DF t {t_te:5.2f})   [unit root rejected at 5 % if t < -2.86]")

    tick_eth = a.tick_ethbtc / df.ethbtc.mean() * 1e4
    hs_eth = a.hs_ethbtc if a.hs_ethbtc is not None else tick_eth / 2
    cost = 2 * (a.fee_dom + a.hs_dom) + 2 * beta * (a.fee_ethbtc + hs_eth)
    print(f"   round-trip cost: 2x(BTCDOM fee {a.fee_dom} + half-spread {a.hs_dom}) + "
          f"2x{beta:.2f}x(ETHBTC fee {a.fee_ethbtc} + half-spread {hs_eth:.2f}; tick = {tick_eth:.2f} bp) "
          f"= {cost:.1f} bp of BTCDOM notional")

    fund_bps = np.zeros(n)
    fpath = d / "funding.csv"
    if fpath.exists():
        f = _read(fpath).rate
        pos = np.searchsorted(df.index.asi8, f.index.asi8)
        ok = pos < n
        fund_bps[pos[ok]] = f.to_numpy()[ok] * 1e4
        print(f"   funding BTCDOMUSDT: mean {f.mean() * 1e4:+.2f} bp per period, "
              f"|mean| {f.abs().mean() * 1e4:.2f} bp, max {f.abs().max() * 1e4:.1f} bp")

    rows = []
    for W in (60, 240, 720, 1440):
        for k in (1.5, 2.0, 2.5, 3.0):
            r = {"W_min": W, "k": k}
            for part, (lo, hi) in (("tr", (W, cut)), ("te", (cut, n))):
                t = zscore_trades(s, fund_bps, lo, hi, W, k, a.timeout_min)
                net = t[:, 0] + t[:, 1] - cost if len(t) else np.array([])
                r.update({f"{part}_n": len(t),
                          f"{part}_gross": t[:, 0].mean() if len(t) else np.nan,
                          f"{part}_fund": t[:, 1].mean() if len(t) else np.nan,
                          f"{part}_net": net.mean() if len(t) else np.nan,
                          f"{part}_t": tstat(net) if len(t) else np.nan,
                          f"{part}_hold_med": np.median(t[:, 2]) if len(t) else np.nan})
            rows.append(r)
    R = pd.DataFrame(rows)
    pd.set_option("display.width", 220)
    pd.set_option("display.float_format", lambda v: f"{v:8.2f}")
    print("\n   z-score mean reversion, bps per round trip of BTCDOM notional "
          "(gross, funding, net after costs), hold in minutes:")
    print(R.to_string(index=False))
    cand = R[R.tr_n >= 20]
    best = (cand if len(cand) else R).sort_values("tr_net", ascending=False).iloc[0]
    print("\n   (choice restricted to cells with >= 20 training trades)")
    print(f"   RULE: pick on train, judge on test -> W {best.W_min:.0f}, k {best.k}: "
          f"train net {best.tr_net:+.2f} bp (n {best.tr_n:.0f}); "
          f"TEST net {best.te_net:+.2f} bp, t {best.te_t:+.2f}, n {best.te_n:.0f}, "
          f"median hold {best.te_hold_med:.0f} min  ->  "
          f"{'PASSES' if (best.te_net > 0 and best.te_t >= 2 and best.te_n >= 30) else 'does NOT pass'} "
          f"(needs test net > 0, t >= 2, n >= 30)")

    ipath = d / "index.csv"
    if ipath.exists():
        idx = _read(ipath).close.rename("index")
        b = pd.concat([perp, idx], axis=1, join="inner").dropna()
        bb = 1e4 * np.log(b.dom / b["index"]).to_numpy()
        print(f"\nB. BTCDOMUSDT perp vs its index: {len(bb):,} minutes")
        print(f"   basis (bp): mean {bb.mean():+.2f}  sd {bb.std():.2f}  "
              + "  ".join(f"p{q} {np.percentile(bb, q):+.1f}" for q in (1, 5, 50, 95, 99)))
        hl, tdf = half_life(bb, 1)
        print(f"   half-life {hl:.0f} min (DF t {tdf:.2f})")
        rep = 2 * (a.fee_dom + a.hs_dom) + 2 * 2 * (a.fee_basket + a.hs_basket)
        for thr in (rep / 2, rep, 2 * rep):
            frac = (np.abs(bb - np.median(bb)) > thr).mean() * 100
            print(f"   |basis - median| > {thr:5.1f} bp: {frac:6.3f} % of minutes")
        print(f"   (replication round trip ~ {rep:.1f} bp: perp 2 fills + BTC leg + alt basket, 2 fills each; "
              f"set --fee-basket / --hs-basket)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("download")
    d.add_argument("--days", type=int, default=90)
    d.add_argument("--out", default="~/hma_data/btcdom")
    z = sub.add_parser("analyze")
    z.add_argument("--data", default="~/hma_data/btcdom")
    z.add_argument("--train", type=float, default=0.6, help="fraction of minutes used to choose parameters")
    z.add_argument("--fee-dom", type=float, default=1.76, help="BTCDOM perp taker fee, bps")
    z.add_argument("--hs-dom", type=float, default=1.0, help="BTCDOM perp half-spread, bps")
    z.add_argument("--fee-ethbtc", type=float, default=7.5, help="ETHBTC spot taker fee, bps")
    z.add_argument("--hs-ethbtc", type=float, default=None, help="ETHBTC half-spread, bps (default: half a tick)")
    z.add_argument("--tick-ethbtc", type=float, default=1e-5)
    z.add_argument("--fee-basket", type=float, default=1.76, help="perp taker fee for BTC/alt legs (test B)")
    z.add_argument("--hs-basket", type=float, default=1.0, help="half-spread for BTC/alt legs (test B)")
    z.add_argument("--timeout-min", type=int, default=2880)
    a = ap.parse_args()
    return cmd_download(a) if a.cmd == "download" else cmd_analyze(a)


if __name__ == "__main__":
    raise SystemExit(main())
