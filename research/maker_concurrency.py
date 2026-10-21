"""How much capital the maker strategy ties up: peak open notional per venue from maker_trips.csv.

Every round trip holds two legs from its fill to its exit (fill_ts .. fill_ts + hold_ms): one on the quote
venue and one on the hedge venue, each worth qty_base * px. We sweep those intervals and report, per asset,
clip and venue, the peak and the 99th percentile of open notional, plus the margin that peak needs at a
given leverage (default 5:1). Positions in the same asset on the same venue are netted if --net is set
(a long from one pair and a short from another cancel); otherwise gross.

    python research/maker_concurrency.py ~/hma_data/results_size/maker_trips.csv --leverage 5
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd


def sweep(df: pd.DataFrame, signed: bool) -> tuple[float, float, int]:
    """Peak / p99 (over event times) of open notional and the peak number of open legs."""
    start = df.fill_ts.to_numpy(np.int64)
    end = start + (df.hold_ms.to_numpy(np.float64) * 1000).astype(np.int64)
    val = (df.notional * (df.side if signed else 1)).to_numpy(np.float64)
    t = np.concatenate([start, end])
    v = np.concatenate([val, -val])
    c = np.concatenate([np.ones(len(start)), -np.ones(len(start))])
    o = np.lexsort((-np.sign(c), t))        # at equal times close before open
    run = np.cumsum(v[o])
    cnt = np.cumsum(c[o])
    a = np.abs(run)
    return float(a.max()), float(np.percentile(a, 99)), int(cnt.max())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("trips")
    ap.add_argument("--leverage", type=float, default=5.0)
    ap.add_argument("--net", action="store_true", help="net longs against shorts per asset+venue")
    a = ap.parse_args()
    df = pd.read_csv(a.trips)
    df["notional"] = df.qty_base * df.px
    legs = []
    for venue_col, sign in (("quote", 1), ("hedge", -1)):
        x = df[["day", "asset", "clip", "fill_ts", "hold_ms", "notional", "dir"]].copy()
        x["venue"] = df[venue_col]
        x["side"] = sign * df["dir"]                 # quote leg in the trade direction, hedge leg opposite
        legs.append(x)
    L = pd.concat(legs, ignore_index=True)
    out = []
    for (asset, clip, venue), g in L.groupby(["asset", "clip", "venue"]):
        per_day = [sweep(gd, a.net) for _, gd in g.groupby("day")]
        peak = max(p[0] for p in per_day)
        p99 = float(np.median([p[1] for p in per_day]))
        nmax = max(p[2] for p in per_day)
        out.append({"asset": asset, "clip": clip, "venue": venue, "legs_peak": nmax,
                    "open_peak_usd": peak, "open_p99_usd(median day)": p99,
                    f"margin_at_{a.leverage:g}x_usd": peak / a.leverage})
    R = pd.DataFrame(out)
    pd.set_option("display.width", 200)
    pd.set_option("display.float_format", lambda v: f"{v:,.0f}")
    print(f"open notional per venue ({'net' if a.net else 'gross'}), peak over all days\n")
    print(R.to_string(index=False))
    tot = R.groupby(["clip"])[f"margin_at_{a.leverage:g}x_usd"].sum()
    print(f"\nmargin if every venue hits its own peak at once (upper bound), by clip, at {a.leverage:g}:1:")
    print(tot.to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
