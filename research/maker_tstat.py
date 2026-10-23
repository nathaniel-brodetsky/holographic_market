"""Event-level t-statistics for maker_trips.csv (trips of one market event are not independent).

Trips of the same asset/day whose fills are within --gap-s of each other (any pair, any direction) form one
event; the event's P&L is the sum of its trips' net bps. t = mean / (sd / sqrt(n_events)), per
asset x theta x latency x hedge x clip, overall and split into in-sample / out-of-sample days.

    python research/maker_tstat.py ~/hma_data/results_volfill/maker_trips.csv
    python research/maker_tstat.py trips.csv --oos-from 2025-11-01 --oos-to 2026-06-30
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

KEYS = ["asset", "theta", "latency_ms", "hedge_ms", "clip"]


def events(g: pd.DataFrame, gap_us: int) -> np.ndarray:
    out = []
    for _, d in g.groupby("day"):
        d = d.sort_values("fill_ts")
        t = d.fill_ts.to_numpy(np.int64)
        eid = np.concatenate([[0], np.cumsum(np.diff(t) > gap_us)])
        out.append(d.net.groupby(eid).sum().to_numpy())
    return np.concatenate(out) if out else np.array([])


def tstat(x: np.ndarray) -> tuple[int, float, float]:
    n = len(x)
    if n < 2:
        return n, float(x.mean()) if n else float("nan"), float("nan")
    return n, float(x.mean()), float(x.mean() / (x.std(ddof=1) / np.sqrt(n)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("trips")
    ap.add_argument("--gap-s", type=float, default=2.0)
    ap.add_argument("--oos-from", default="2025-11-01")
    ap.add_argument("--oos-to", default="2026-06-30")
    a = ap.parse_args()
    df = pd.read_csv(a.trips)
    keys = [k for k in KEYS if k in df.columns]
    if "grid" in df.columns and df.grid.nunique() > 1:
        keys = ["grid"] + keys
    oos = (df.day >= a.oos_from) & (df.day <= a.oos_to)
    rows = []
    for k, g in df.groupby(keys):
        r = dict(zip(keys, k if isinstance(k, tuple) else (k,)))
        r["trips"] = len(g)
        for name, sub in (("all", g), ("in", g[~oos.loc[g.index]]), ("oos", g[oos.loc[g.index]])):
            n, m, t = tstat(events(sub, int(a.gap_s * 1e6)))
            r[f"{name}_events"], r[f"{name}_bps/event"], r[f"{name}_t"] = n, m, t
        rows.append(r)
    pd.set_option("display.width", 220)
    pd.set_option("display.float_format", lambda v: f"{v:,.2f}")
    print(f"events = trips within {a.gap_s:g} s (same asset/day); out of sample = {a.oos_from} .. {a.oos_to}")
    print("trust a row only if all_t >= 2 and oos_t >= 2\n")
    print(pd.DataFrame(rows).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
