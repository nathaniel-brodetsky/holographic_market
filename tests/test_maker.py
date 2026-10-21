#!/usr/bin/env python3
"""Unit checks of the passive-fill model in research/xvenue_maker.py (queue, latency, side)."""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research"))
from xvenue_maker import NCOL, run_maker  # noqa: E402

n = 1000
t = np.arange(n, dtype=np.int64) * 1000                    # 1 ms rows
qb, qa = np.full(n, 100.0), np.full(n, 100.1)
qbs, qas = np.full(n, 1.0), np.full(n, 1.0)
hb = np.full(n, 100.0 * math.exp(2.05e-4))                 # desired bid floors to 100.0 = join the touch
ha = hb + 0.1
mu, ok = np.zeros(n), np.ones(n, bool)


def run(tt, tp, tsz, side, lat_ms=5, vol=False):
    out = np.zeros((100, NCOL))
    r = run_maker(t, qb, qa, qbs, qas, hb, ha, mu, ok, np.array(tt, np.int64), np.array(tp, float),
                  np.array(tsz, float), np.array(side, np.int8), 1, 2.0, lat_ms * 1000, 0, 0.1, 0.01, 0.5,
                  int(0.5e6), 0.0, 5.6, -0.2, 3.0, 3.0, out, vol)
    return r, out


fails = 0
def check(cond, msg):
    global fails
    print(("  ok    " if cond else "  FAIL  ") + msg)
    fails += not cond


r, o = run([10000, 11000, 12000, 13000], [100.0] * 4, [0.6, 0.4, 0.005, 0.005], [-1] * 4)
check(r[2] == 1 and o[0, 0] == 13000, "joined the touch: fills only after the visible queue (1.0) and our clip (0.01)")
r, o = run([3000], [99.9], [1.0], [-1])
check(r[2] == 0, "a trade before the order reaches the venue (latency 5 ms) does not fill it")
r, o = run([20000], [99.9], [0.001], [-1])
check(r[2] >= 1 and o[0, 0] == 20000, "a trade through our price fills at once")
r, o = run([20000], [100.0], [5.0], [1])
check(r[2] == 0, "a buy aggressor never fills our bid")
r, o = run([20000], [99.9], [0.001], [-1], vol=True)
check(r[2] == 0, "volume fills: a 0.001 trade through our price does not fill a 0.01 clip queued behind 1.0")
r, o = run([20000, 21000], [99.9, 99.8], [0.6, 0.5], [-1, -1], vol=True)
check(r[2] >= 1 and o[0, 0] == 21000, "volume fills: the clip fills once the sweep volume passes queue (1.0) + clip")
print("\nMAKER OK" if not fails else f"\nMAKER FAILED ({fails})")
sys.exit(1 if fails else 0)
