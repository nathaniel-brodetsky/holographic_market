"""
Order-book shape distances (2-Wasserstein) from Tardis book_snapshot_5.

For one side of one venue's book, liquidity is a distribution over
distance from mid (bps), weighted by size at each of the 5 levels. In 1-D
the 2-Wasserstein distance has the closed form

    W2(P, Q) = ( integral_0^1 |F_P^-1(q) - F_Q^-1(q)|^2 dq )^(1/2)

so we represent each shape by its quantile function on a fixed q-grid.

BookDay gives, causally at any time t (snapshots at or before t):
  * w2_vs_base  -- W2 between the current shape and the venue's own recent
                   baseline (EWMA of quantile functions, sampled on a 1 s
                   grid, i.e. strictly earlier than t). Large = the book has
                   just been reshaped (pulled, swept, thinned).
  * touch_ratio -- log(size at touch now / baseline size at touch).
  * depth5      -- total size over the 5 levels (BTC).
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

Q_GRID = np.linspace(0.05, 0.95, 19)


def _quantiles(dist: np.ndarray, size: np.ndarray) -> np.ndarray:
    """dist, size: (N, 5). Returns (N, len(Q_GRID)) step quantile functions."""
    size = np.where(np.isfinite(size) & (size > 0), size, 0.0)
    cw = np.cumsum(size, axis=1)
    tot = cw[:, -1:]
    tot = np.where(tot > 0, tot, 1.0)
    cwn = cw / tot
    out = np.empty((dist.shape[0], len(Q_GRID)))
    for j, q in enumerate(Q_GRID):
        k = (cwn < q).sum(axis=1)                  # first level whose cum share >= q
        k = np.minimum(k, dist.shape[1] - 1)
        out[:, j] = dist[np.arange(dist.shape[0]), k]
    return out


class BookDay:
    def __init__(self, df: pd.DataFrame, ts_col: str, size_mult: float = 1.0,
                 halflife_s: float = 60.0, grid_s: float = 1.0):
        lv = range(5)
        t = df[ts_col].to_numpy(np.int64)
        ap = np.stack([df[f"asks[{i}].price"].to_numpy(float) for i in lv], 1)
        aq = np.stack([df[f"asks[{i}].amount"].to_numpy(float) for i in lv], 1) * size_mult
        bp = np.stack([df[f"bids[{i}].price"].to_numpy(float) for i in lv], 1)
        bq = np.stack([df[f"bids[{i}].amount"].to_numpy(float) for i in lv], 1) * size_mult
        ok = np.isfinite(ap[:, 0]) & np.isfinite(bp[:, 0]) & (ap[:, 0] > bp[:, 0])
        t, ap, aq, bp, bq = t[ok], ap[ok], aq[ok], bp[ok], bq[ok]
        mid = (ap[:, 0] + bp[:, 0]) / 2
        self.t = t
        self.q = {"ask": _quantiles(np.nan_to_num((ap - mid[:, None]) / mid[:, None] * 1e4, nan=1e3), aq),
                  "bid": _quantiles(np.nan_to_num((mid[:, None] - bp) / mid[:, None] * 1e4, nan=1e3), bq)}
        self.touch = {"ask": aq[:, 0], "bid": bq[:, 0]}
        self.depth5 = {"ask": np.nansum(aq, 1), "bid": np.nansum(bq, 1)}
        # baselines on a regular grid: EWMA of the state at each grid point
        if len(t) == 0:
            self.g = np.empty(0, np.int64)
            return
        g = np.arange(t[0], t[-1] + 1, int(grid_s * 1e6), dtype=np.int64)
        idx = np.searchsorted(t, g, side="right") - 1
        span = halflife_s / grid_s
        self.g = g
        self.base_q, self.base_touch = {}, {}
        for side in ("ask", "bid"):
            qs = self.q[side][idx]
            self.base_q[side] = pd.DataFrame(qs).ewm(halflife=span, adjust=False).mean().to_numpy()
            tc = np.log(np.maximum(self.touch[side][idx], 1e-9))
            self.base_touch[side] = pd.Series(tc).ewm(halflife=span, adjust=False).mean().to_numpy()

    def at(self, t_us: int, side: str) -> dict:
        k = int(np.searchsorted(self.t, t_us, side="right") - 1)
        # baseline from the last grid point strictly before t (never includes "now")
        gk = int(np.searchsorted(self.g, t_us, side="left") - 1)
        if k < 0 or gk < 0:
            return {"w2": math.nan, "touch_ratio": math.nan, "depth5": math.nan}
        diff = self.q[side][k] - self.base_q[side][gk]
        return {"w2": float(np.sqrt(np.mean(diff * diff))),
                "touch_ratio": float(math.log(max(self.touch[side][k], 1e-9)) - self.base_touch[side][gk]),
                "depth5": float(self.depth5[side][k])}
