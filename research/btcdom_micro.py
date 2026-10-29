#!/usr/bin/env python3
"""
btcdom_micro.py -- how much size the BTCDOMUSDT perpetual can actually take (Tardis tick data).

Per day and overall:
  spread      time-weighted quoted spread (bp) and share of time at one tick
  touch       USD resting at the best bid / ask (time-weighted median)
  depth       USD within the visible levels (5 or 25)
  impact      taker cost vs mid (bp) to buy / sell $1k .. $100k through those levels, and how often
              they are not enough
  trades      count, traded value, trade-size distribution, value per hour

Data (free first-of-month days):
  python infra/tardis_free_days.py --months 12 --symbols BTC --venues '' \
      --instruments 'binance-futures:BTCDOMUSDT' --types quotes,trades,book_snapshot_5
  python research/btcdom_micro.py

Nothing here sends orders.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

SIZES = (1_000, 5_000, 10_000, 25_000, 50_000, 100_000)


def walk(px: np.ndarray, sz_usd: np.ndarray, usd: float) -> tuple[np.ndarray, np.ndarray]:
    """VWAP of sweeping `usd` through the levels (rows = snapshots). Returns (vwap, short flag)."""
    cum = np.cumsum(sz_usd, axis=1)
    take = np.clip(usd - (cum - sz_usd), 0, sz_usd)
    rem = np.maximum(usd - cum[:, -1], 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        vw = ((take / px).sum(1) + rem / px[:, -1])                # base units bought
        vwap = usd / vw
    return vwap, rem > 0


def day_stats(root: Path, sym: str, day: str, levels: int = 5):
    q = root / "binance-futures" / "quotes" / f"{day}_{sym}.csv.gz"
    b = root / "binance-futures" / f"book_snapshot_{levels}" / f"{day}_{sym}.csv.gz"
    t = root / "binance-futures" / "trades" / f"{day}_{sym}.csv.gz"
    if not (q.exists() and b.exists() and t.exists()):
        return None
    Q = pd.read_csv(q, usecols=["timestamp", "bid_price", "bid_amount", "ask_price", "ask_amount"])
    Q = Q[(Q.bid_price > 0) & (Q.ask_price > Q.bid_price)].sort_values("timestamp")
    dt = np.diff(Q.timestamp.to_numpy(), append=Q.timestamp.to_numpy()[-1]).astype(float)
    dt = np.minimum(dt, 60e6)                                   # cap gaps at 60 s
    mid = (Q.bid_price + Q.ask_price) / 2
    spr = ((Q.ask_price - Q.bid_price) / mid * 1e4).to_numpy()
    tick = np.min(np.diff(np.unique(np.round(Q.bid_price.to_numpy(), 6)))[:1000]) if len(Q) > 10 else 0.1
    one_tick = (Q.ask_price - Q.bid_price).to_numpy() <= tick * 1.5
    touch_usd = np.minimum(Q.bid_amount * Q.bid_price, Q.ask_amount * Q.ask_price).to_numpy()

    def wq(x, p):                                               # time-weighted quantile
        o = np.argsort(x)
        c = np.cumsum(dt[o]) / dt.sum()
        return x[o][np.searchsorted(c, p)]

    row = {"day": day, "quotes": len(Q), "spread_bp_med": wq(spr, 0.5), "spread_bp_p90": wq(spr, 0.9),
           "one_tick_%": (dt * one_tick).sum() / dt.sum() * 100, "touch_usd_med": wq(touch_usd, 0.5)}

    B = pd.read_csv(b)
    B = B.sort_values("timestamp")
    B["sec"] = B.timestamp // 1_000_000
    B = B.groupby("sec").last()                                  # one snapshot per second
    ap = B[[f"asks[{i}].price" for i in range(levels)]].to_numpy(float)
    aa = B[[f"asks[{i}].amount" for i in range(levels)]].to_numpy(float)
    bp = B[[f"bids[{i}].price" for i in range(levels)]].to_numpy(float)
    ba = B[[f"bids[{i}].amount" for i in range(levels)]].to_numpy(float)
    ok = np.isfinite(ap).all(1) & np.isfinite(bp).all(1) & (ap[:, 0] > bp[:, 0])
    ap, aa, bp, ba = ap[ok], aa[ok], bp[ok], ba[ok]
    m = (ap[:, 0] + bp[:, 0]) / 2
    row["depthN_usd_med"] = float(np.median(np.minimum((ap * aa).sum(1), (bp * ba).sum(1))))
    for usd in SIZES:
        vb, sb = walk(ap, ap * aa, usd)
        vs, ss = walk(bp, bp * ba, usd)
        cost = 0.5 * (np.log(vb / m) + np.log(m / vs)) * 1e4      # average of buy and sell, bp vs mid
        row[f"cost_{usd // 1000}k_bp"] = float(np.median(cost))
        row[f"short_{usd // 1000}k_%"] = float(((sb | ss).mean()) * 100)

    T = pd.read_csv(t, usecols=["timestamp", "price", "amount"])
    usd_t = (T.price * T.amount).to_numpy()
    row.update({"trades": len(T), "value_usd": usd_t.sum(), "trade_med_usd": float(np.median(usd_t)) if len(T) else 0,
                "trade_p99_usd": float(np.percentile(usd_t, 99)) if len(T) else 0,
                "max_hour_usd": float(pd.Series(usd_t, index=pd.to_datetime(T.timestamp, unit="us"))
                                      .resample("1h").sum().max()) if len(T) else 0})
    return row


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="~/hma_data/tardis")
    ap.add_argument("--symbol", default="BTCDOMUSDT")
    ap.add_argument("--levels", type=int, default=5, choices=[5, 25], help="book_snapshot_5 or book_snapshot_25")
    a = ap.parse_args()
    root = Path(a.data).expanduser()
    days = sorted({p.name[:10] for p in (root / "binance-futures" / "quotes").glob(f"*_{a.symbol}.csv.gz")})
    if not days:
        raise SystemExit("no data: see the download command in the header of this file")
    rows = []
    for d in days:
        r = day_stats(root, a.symbol, d, a.levels)
        if r:
            rows.append(r)
            print(f"  {d}: spread {r['spread_bp_med']:.2f} bp, touch ${r['touch_usd_med']:,.0f}, "
                  f"{a.levels} levels ${r['depthN_usd_med']:,.0f}, traded ${r['value_usd'] / 1e6:.2f}m", flush=True)
    R = pd.DataFrame(rows).set_index("day")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    pd.set_option("display.float_format", lambda v: f"{v:,.2f}")
    print(f"\n{a.symbol} microstructure, {len(R)} days")
    print("\nbook (time-weighted medians):")
    print(R[["quotes", "spread_bp_med", "spread_bp_p90", "one_tick_%", "touch_usd_med", "depthN_usd_med"]].to_string())
    print(f"\ntaker cost vs mid through {a.levels} levels (median, bp; average of buy and sell) and % of seconds the levels are short (then cost is a LOWER bound):")
    print(R[[c for c in R.columns if c.startswith(("cost_", "short_"))]].to_string())
    print("\ntrades:")
    print(R[["trades", "value_usd", "trade_med_usd", "trade_p99_usd", "max_hour_usd"]].to_string())
    print("\nmedian over days:")
    print(R.median(numeric_only=True).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
