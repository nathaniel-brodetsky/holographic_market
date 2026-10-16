#!/usr/bin/env python3
"""
xvenue_capacity.py -- how much money was actually available in each
cross-venue dislocation event found by research/xvenue_arb.py.

For every trade that filled both legs in xvenue_trades.csv (filtered by
--min-theta / --latency-ms), this replays the same entry and exit instants
against Tardis book_snapshot_5 data and sweeps the top 5 levels:

  entry : buy clip Q on A's asks, sell Q on B's bids   (book at entry time)
  exit  : sell Q on A's bids,  buy Q on B's asks        (book at exit time)
  net   = VWAP-based gross - 2*(fee_A + fee_B)            [bps]
  $     = net * Q * price / 1e4

for a ladder of clip sizes. Trades within --event-gap-s of each other
form one event; per event the best (pair, clip) is reported so the same
dislocation is never counted twice.

Simplification: both legs are assumed to fill by sweeping at the entry
snapshot (the one-leg risk is already priced in xvenue_arb.py results);
5 levels cap the visible depth, so very large clips show as "beyond depth".

Amounts: Binance/Bybit book sizes are in BTC; OKX BTC-USDT-SWAP sizes are
contracts of 0.01 BTC (converted here; --okx-ct-val to override).

Usage:
  python research/xvenue_capacity.py --trades ~/hma_data/results_tail/xvenue_trades.csv
  python research/xvenue_capacity.py --trades ... --min-theta 15 --latency-ms 5 --clock local
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

VENUE_BY_SHORT = {"BIN": "binance-futures", "BYB": "bybit", "OKX": "okex-swap"}
SYMBOL = {"binance-futures": "BTCUSDT", "bybit": "BTCUSDT", "okex-swap": "BTC-USDT-SWAP"}
TAKER_BPS = {"binance-futures": 1.76, "bybit": 2.40, "okex-swap": 1.50}
CLIPS_BTC = [0.1, 0.25, 0.5, 1, 2, 5, 10, 25]


class Snapshots:
    def __init__(self, path: Path, clock: str, size_mult: float):
        col = "local_timestamp" if clock == "local" else "timestamp"
        lv = range(5)
        cols = [col] + [f"{s}[{i}].{f}" for i in lv for s in ("asks", "bids") for f in ("price", "amount")]
        df = pd.read_csv(path, usecols=cols).sort_values(col, kind="stable")
        self.t = df[col].to_numpy(np.int64)
        self.ap = np.stack([df[f"asks[{i}].price"].to_numpy(float) for i in lv], 1)
        self.aq = np.stack([df[f"asks[{i}].amount"].to_numpy(float) for i in lv], 1) * size_mult
        self.bp = np.stack([df[f"bids[{i}].price"].to_numpy(float) for i in lv], 1)
        self.bq = np.stack([df[f"bids[{i}].amount"].to_numpy(float) for i in lv], 1) * size_mult
        for a in (self.aq, self.bq):
            np.nan_to_num(a, copy=False)

    def at(self, ts: int) -> int:
        return int(np.searchsorted(self.t, ts, side="right") - 1)


def sweep(prices: np.ndarray, qty: np.ndarray, q: float):
    """VWAP for q units through the given levels; None if depth < q."""
    left, cost = q, 0.0
    for p, a in zip(prices, qty):
        if not np.isfinite(p) or a <= 0:
            continue
        take = min(a, left)
        cost += take * p
        left -= take
        if left <= 1e-12:
            return cost / q
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trades", required=True)
    ap.add_argument("--data", default="~/hma_data/tardis")
    ap.add_argument("--min-theta", type=float, default=15)
    ap.add_argument("--latency-ms", type=float, default=5)
    ap.add_argument("--clock", choices=["local", "exchange"], default="local",
                    help="must match the clock used to produce --trades")
    ap.add_argument("--event-gap-s", type=float, default=5.0)
    ap.add_argument("--okx-ct-val", type=float, default=0.01)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    root = Path(args.data).expanduser()
    tr = pd.read_csv(Path(args.trades).expanduser())
    tr = tr[(tr.theta >= args.min_theta) & (tr.latency_ms == args.latency_ms)
            & tr.outcome.isin(["target", "timeout"])].copy()
    # one row per distinct trade (the same trade appears under several thetas)
    tr = tr.sort_values("theta").drop_duplicates(["day", "pair", "signal_ts"], keep="first")
    if tr.empty:
        sys.exit("no filled trades match the filters")
    tr = tr.sort_values("signal_ts").reset_index(drop=True)
    gap = int(args.event_gap_s * 1e6)
    tr["event"] = (tr.signal_ts.diff().fillna(gap + 1) > gap).cumsum()

    books: dict[tuple, Snapshots] = {}

    def book(venue, day):
        key = (venue, day)
        if key not in books:
            f = root / venue / "book_snapshot_5" / f"{day}_{SYMBOL[venue]}.csv.gz"
            if not f.exists():
                sys.exit(f"missing {f} -- download with: python infra/tardis_free_days.py "
                         f"--types book_snapshot_5 --dates {day}")
            mult = args.okx_ct_val if venue == "okex-swap" else 1.0
            print(f"  loading {f.name} ({venue}) ...", flush=True)
            books[key] = Snapshots(f, args.clock, mult)
        return books[key]

    rows = []
    lat_us = int(args.latency_ms * 1000)
    exact = {"entry_ts", "exit_ts"} <= set(tr.columns)
    if not exact:
        print("  [WARN] trades file has no entry_ts/exit_ts (made by an older xvenue_arb.py):\n"
              "         entry/exit instants are approximated and can land a few ms before the\n"
              "         simulated fill/exit tick -- rerun xvenue_arb.py for exact alignment.")
    for _, r in tr.iterrows():
        a_s, b_s = r.pair.split(">")
        A, B = VENUE_BY_SHORT[a_s], VENUE_BY_SHORT[b_s]
        bA, bB = book(A, r.day), book(B, r.day)
        if exact:
            t_in, t_out = int(r.entry_ts), int(r.exit_ts)     # same instants the simulator used
        else:
            t_in = int(r.signal_ts) + lat_us
            t_out = t_in + int(r.hold_ms * 1000)
        ia, ib = bA.at(t_in), bB.at(t_in)
        xa, xb = bA.at(t_out), bB.at(t_out)
        if min(ia, ib, xa, xb) < 0:
            continue
        rt_fees = 2 * (TAKER_BPS[A] + TAKER_BPS[B])
        mid = (bA.ap[ia, 0] + bA.bp[ia, 0]) / 2
        depth_in = min(bA.aq[ia].sum(), bB.bq[ib].sum())
        depth_out = min(bA.bq[xa].sum(), bB.aq[xb].sum())
        rec = {"event": int(r.event), "day": r.day,
               "utc": pd.to_datetime(r.signal_ts, unit="us").strftime("%m-%d %H:%M:%S"),
               "pair": r.pair, "theta": r.theta, "sim_net_bps": r.net, "hold_s": r.hold_ms / 1000,
               "top_depth_in_btc": min(bA.aq[ia, 0], bB.bq[ib, 0]),
               "5lvl_depth_in_btc": depth_in, "5lvl_depth_out_btc": depth_out, "price": mid}
        best_usd, best_q, max_pos_q = 0.0, 0.0, 0.0
        for q in CLIPS_BTC:
            buy_a = sweep(bA.ap[ia], bA.aq[ia], q)
            sell_b = sweep(bB.bp[ib], bB.bq[ib], q)
            sell_a = sweep(bA.bp[xa], bA.bq[xa], q)
            buy_b = sweep(bB.ap[xb], bB.aq[xb], q)
            if None in (buy_a, sell_b, sell_a, buy_b):
                rec[f"net_{q}"] = np.nan
                continue
            gross = (np.log(sell_a / buy_a) + np.log(sell_b / buy_b)) * 1e4
            net = gross - rt_fees
            usd = net * q * mid / 1e4
            rec[f"net_{q}"] = net
            if net > 0:
                max_pos_q = q
            if usd > best_usd:
                best_usd, best_q = usd, q
        rec.update({"best_clip_btc": best_q, "best_usd": best_usd, "max_profitable_clip_btc": max_pos_q})
        rows.append(rec)

    df = pd.DataFrame(rows)
    if df.empty:
        sys.exit("no trades could be matched to book snapshots")
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    print("\n" + "═" * 110)
    print(" PER TRADE — net bps after taker fees by clip size (BTC), VWAP over 5 levels at entry and exit")
    print("═" * 110)
    netcols = [f"net_{q}" for q in CLIPS_BTC]
    show = ["event", "utc", "pair", "sim_net_bps", "hold_s", "top_depth_in_btc", "5lvl_depth_in_btc",
            "5lvl_depth_out_btc"] + netcols + ["best_clip_btc", "best_usd"]
    print(df[show].round(2).to_string(index=False))

    ev = (df.sort_values("best_usd", ascending=False).groupby("event").first()
            [["day", "utc", "pair", "best_clip_btc", "best_usd", "max_profitable_clip_btc", "price"]])
    print("\n" + "═" * 110)
    print(" PER EVENT — best single (pair, clip); same dislocation counted once")
    print("═" * 110)
    print(ev.round(2).to_string())
    days = tr.day.nunique()
    print(f"\n  events: {len(ev)} over {days} day(s);  total best-case $: {ev.best_usd.sum():,.0f};"
          f"  per day: {ev.best_usd.sum() / days:,.0f}")
    print("  (upper bound: assumes both legs fill and nobody else takes the same liquidity)")
    out = Path(args.out).expanduser() if args.out else Path(args.trades).expanduser().parent
    df.to_csv(out / "xvenue_capacity_trades.csv", index=False)
    ev.to_csv(out / "xvenue_capacity_events.csv")
    print(f"  saved: {out / 'xvenue_capacity_trades.csv'}\n         {out / 'xvenue_capacity_events.csv'}")


if __name__ == "__main__":
    main()
