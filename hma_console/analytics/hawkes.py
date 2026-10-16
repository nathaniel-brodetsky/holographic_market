"""
Univariate Hawkes process with exponential kernel, one per venue and
aggressor side (buy / sell market orders):

    lambda(t) = mu + alpha * sum_{t_i < t} exp(-beta (t - t_i)),   n = alpha / beta < 1

n is the branching ratio: the share of trades that are triggered by earlier
trades rather than arriving on their own. At any instant the *endogenous
share*  alpha*S(t) / lambda(t)  says how much of the current activity is
self-excitation -- high values mean a cascade (e.g. stop-outs, liquidations)
is running.

fit():      maximum likelihood over one or more days (O(n) recursion, numba).
HawkesDay:  causal look-up of lambda(t) and the endogenous share at any t,
            using only trades at or before t.

Exchange feeds deliver trades in packets: one taker order sweeping several
makers, or several orders batched into one WebSocket message, arrive with
timestamps microseconds apart. Fitted naively, the kernel learns that
packaging (half-lives of ~2 us). Trades are therefore aggregated into
market events on a 1 ms grid (EVENT_BUCKET_US), and the fitted half-life
is bounded below by MIN_HALF_LIFE_MS.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numba import njit
from scipy.optimize import minimize


@dataclass
class HawkesParams:
    mu: float       # baseline intensity, events / s
    alpha: float    # jump in intensity per event, 1 / s
    beta: float     # decay rate, 1 / s
    n_events: int = 0
    loglik: float = float("nan")

    @property
    def branching(self) -> float:
        return self.alpha / self.beta

    @property
    def half_life_ms(self) -> float:
        return math.log(2) / self.beta * 1e3


@njit(cache=True)
def _negll(times, T, mu, alpha, beta):
    """negative log-likelihood of one window [0, T]; times sorted, in seconds"""
    ll = 0.0
    A = 0.0
    prev = 0.0
    for i in range(times.shape[0]):
        t = times[i]
        if i > 0:
            A = math.exp(-beta * (t - prev)) * (1.0 + A)
        lam = mu + alpha * A
        if lam <= 0.0:
            return 1e300
        ll += math.log(lam)
        prev = t
    comp = mu * T
    for i in range(times.shape[0]):
        comp += (alpha / beta) * (1.0 - math.exp(-beta * (T - times[i])))
    return -(ll - comp)


@njit(cache=True)
def _post_event_state(times, beta):
    """S_i = sum_{j<=i} exp(-beta (t_i - t_j)): excitation right after event i"""
    out = np.empty(times.shape[0])
    A = 0.0
    prev = 0.0
    for i in range(times.shape[0]):
        t = times[i]
        if i > 0:
            A = math.exp(-beta * (t - prev)) * (1.0 + A)
        out[i] = A + 1.0
        prev = t
    return out


EVENT_BUCKET_US = 1_000
MIN_HALF_LIFE_MS = 2.0


def event_times(ts_us: np.ndarray, bucket_us: int = EVENT_BUCKET_US) -> np.ndarray:
    """one market event per side per bucket (first trade time in the bucket), sorted, us"""
    ts = np.sort(np.asarray(ts_us, dtype=np.int64))
    if len(ts) == 0:
        return ts
    b = ts // bucket_us
    first = np.r_[True, b[1:] != b[:-1]]
    return ts[first]


def fit(windows: list[tuple[np.ndarray, int, int]]) -> HawkesParams:
    """windows: list of (event_ts_us, window_start_us, window_end_us)."""
    data = []
    n = 0
    for ts, t0, t1 in windows:
        x = (np.asarray(ts, dtype=np.int64) - t0) / 1e6
        data.append((np.ascontiguousarray(x, dtype=np.float64), (t1 - t0) / 1e6))
        n += len(x)
    if n < 100:
        raise ValueError("too few events to fit a Hawkes process")
    T_total = sum(T for _, T in data)
    rate = n / T_total

    beta_max = math.log(2) / (MIN_HALF_LIFE_MS / 1e3)

    def unpack(p):
        mu = math.exp(p[0])
        beta = beta_max / (1.0 + math.exp(-p[1]))        # (0, beta_max): half-life >= floor
        br = 1.0 / (1.0 + math.exp(-p[2]))          # branching in (0, 1)
        return mu, br * beta, beta

    def obj(p):
        mu, a, b = unpack(p)
        return sum(_negll(x, T, mu, a, b) for x, T in data) / n

    best = None
    for beta0 in (1.0, 10.0, 100.0):                # 693 ms, 69 ms, 7 ms half-lives
        for br0 in (0.5, 0.8):
            p0 = np.array([math.log(rate * (1 - br0)), -math.log(beta_max / beta0 - 1.0),
                           math.log(br0 / (1 - br0))])
            r = minimize(obj, p0, method="Nelder-Mead",
                         options={"maxiter": 2000, "xatol": 1e-4, "fatol": 1e-9})
            if best is None or r.fun < best.fun:
                best = r
    mu, a, b = unpack(best.x)
    return HawkesParams(mu=mu, alpha=a, beta=b, n_events=n, loglik=-best.fun * n)


class HawkesDay:
    """Causal intensity look-up for one venue/side over one day."""

    def __init__(self, event_ts_us: np.ndarray, params: HawkesParams):
        self.p = params
        self.t = np.asarray(event_ts_us, dtype=np.int64)
        x = (self.t - (self.t[0] if len(self.t) else 0)) / 1e6
        self.S = _post_event_state(np.ascontiguousarray(x), params.beta) if len(self.t) else np.empty(0)

    def at(self, t_us: int) -> tuple[float, float]:
        """(lambda(t), endogenous share) using events at or before t."""
        k = int(np.searchsorted(self.t, t_us, side="right") - 1)
        if k < 0:
            return self.p.mu, 0.0
        S = self.S[k] * math.exp(-self.p.beta * (t_us - self.t[k]) / 1e6)
        exc = self.p.alpha * S
        lam = self.p.mu + exc
        return lam, exc / lam
