"""
Streaming HMA V3 dislocation engine.

Event-driven re-implementation of research/xvenue_arb.py PART 2 (causal
basis-reversion, IOC entry at signal-time prices after a latency, one-leg
unwind, take-profit after round-trip fees or timeout). It consumes market
data row by row, so the same code runs on a historical replay and on a
live feed. tests/test_parity.py checks that a replayed day produces the
same trades as the vectorised research script.

Row semantics (identical to the research "union grid"): every distinct
timestamp at which any venue updates is one row; each venue's state is its
last quote at or before that timestamp. Rows before every venue has quoted
are not evaluated.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from itertools import permutations

import numpy as np


@dataclass(frozen=True)
class Profile:
    """One simulated execution set-up: fees (bps per fill, per venue) and latency."""
    name: str
    fees: dict            # venue -> bps per fill
    latency_ms: float


@dataclass
class Event:
    kind: str             # DETECT | ORDER | FILL | ONE_LEG | MISSED | EXIT
    t: int                # replay clock, us
    pair: str             # e.g. "BIN>OKX"
    profile: str
    theta: float
    data: dict = field(default_factory=dict)


class _Ewma:
    """Bit-exact streaming twin of pandas .ewm(halflife=h, adjust=False).mean()."""

    def __init__(self, halflife_steps: float):
        decay = 1 - np.exp(np.log(0.5) / halflife_steps)
        com = 1 / decay - 1
        alpha = 1.0 / (1.0 + float(com))
        self.old = 1.0 - alpha
        self.new = alpha
        self.w = None

    def update(self, x: float) -> float:
        if self.w is None:
            self.w = x
        elif self.w != x:
            self.w = self.old * self.w + self.new * x
            self.w /= (self.old + self.new)
        return self.w


class _Sim:
    """State machine for one (pair, theta, profile)."""
    __slots__ = ("a", "b", "pair", "theta", "prof", "lat_us", "rt_fees", "state",
                 "cursor", "sig", "pa", "pb", "entry_t", "deadline", "last_mark", "last_t")

    def __init__(self, a, b, pair, theta, prof: Profile):
        self.a, self.b, self.pair, self.theta, self.prof = a, b, pair, theta, prof
        self.lat_us = int(prof.latency_ms * 1000)
        self.rt_fees = None          # set by engine (needs venue names)
        self.state = "idle"          # idle | pending | open
        self.cursor = -1
        self.sig = None


class Engine:
    def __init__(self, venues: list[str], short: dict, profiles: list[Profile],
                 thetas: list[float], timeout_s: float = 60.0, halflife_s: float = 300.0,
                 warmup_s: float = 1800.0, min_profit: float = 0.0, grid_ms: int = 100,
                 day: str = "", gate=None, stale_ms: float | None = None):
        """gate: optional callable(t, buy_idx, sell_idx) -> (passed: bool, features: dict).
        Called once per (row, pair) when a signal fires; a rejected signal is logged as
        GATED and the simulator stays idle. gate=None reproduces research exactly."""
        self.venues = venues
        self.n = len(venues)
        self.short = short
        self.bid = [math.nan] * self.n
        self.ask = [math.nan] * self.n
        self.bq = [math.nan] * self.n
        self.aq = [math.nan] * self.n
        self.have = [False] * self.n
        self.t0 = None
        self.t_last = None
        self.timeout_us = int(timeout_s * 1e6)
        self.warmup_us = int(warmup_s * 1e6)
        self.min_profit = min_profit
        self.grid_us = grid_ms * 1000
        self.next_g = None
        self.day = day
        self.pairs = list(permutations(range(self.n), 2))
        span = halflife_s * 1000.0 / grid_ms
        self.ewma = {p: _Ewma(span) for p in self.pairs}
        self.mu = {p: math.nan for p in self.pairs}
        self.sims: list[_Sim] = []
        for (a, b) in self.pairs:
            name = f"{short[venues[a]]}>{short[venues[b]]}"
            for th in thetas:
                for pr in profiles:
                    s = _Sim(a, b, name, th, pr)
                    s.rt_fees = 2.0 * (pr.fees[venues[a]] + pr.fees[venues[b]])
                    self.sims.append(s)
        self.trades: list[dict] = []
        self.rows = 0
        self._edges = None
        self.gate = gate
        self._gate_cache: dict = {}
        self.gated = 0
        # live safety: no NEW signals while any venue's last quote is older than this
        # (a frozen feed would otherwise look like a dislocation). None = off (replay parity).
        self.stale_us = None if stale_ms is None else int(stale_ms * 1000)
        self.last_upd = [0] * self.n
        self.stale_v = [False] * self.n       # per venue
        self.stale = False                    # any venue stale (for display)
        self.active = 0                       # sims not idle
        self.min_theta = min(thetas)

    # ── market data ───────────────────────────────────────────────────────────
    def _grid_update(self):
        g = self.next_g
        for (a, b), e in self.ewma.items():
            mid_a = (self.bid[a] + self.ask[a]) / 2
            mid_b = (self.bid[b] + self.ask[b]) / 2
            self.mu[(a, b)] = e.update(float(np.log(mid_b / mid_a) * 1e4))
        self.next_g = g + self.grid_us

    def on_row(self, t: int, updates) -> list[Event]:
        """updates: iterable of (venue_idx, bid, ask, bid_size, ask_size), all at time t,
        in arrival order (the last one per venue wins)."""
        ev: list[Event] = []
        if self.t0 is not None:
            while self.next_g < t:            # grid points strictly before this row
                self._grid_update()
        for v, b, a, bq, aq in updates:
            self.bid[v], self.ask[v], self.bq[v], self.aq[v] = b, a, bq, aq
            self.have[v] = True
            self.last_upd[v] = t
        if self.t0 is None:
            if not all(self.have):
                return ev
            self.t0 = t
            self.next_g = t
        while self.next_g <= t:               # grid point at exactly this row
            self._grid_update()
        self.t_last = t
        self.rows += 1
        self._edges = None                    # computed lazily, once per row
        self._gate_cache = {}
        if self.stale_us is not None:
            self.stale_v = [t - lu > self.stale_us for lu in self.last_upd]
            self.stale = any(self.stale_v)
        if self.active == 0:
            # fast path: nothing pending/open -- only a new signal could change state
            if t < self.t0 + self.warmup_us:
                return ev
            e = self.edges()
            if all(e[p] - self.mu[p] < self.min_theta or self.stale_v[p[0]] or self.stale_v[p[1]]
                   for p in self.pairs):
                return ev
        for s in self.sims:
            self._step(s, t, ev)
        return ev

    def edges(self) -> dict:
        """ln(bid_b / ask_a) in bps for every ordered pair at the current row."""
        if self._edges is None:
            bb = np.array([self.bid[b] for _, b in self.pairs])
            aa = np.array([self.ask[a] for a, _ in self.pairs])
            vals = (np.log(bb / aa) * 1e4).tolist()
            self._edges = dict(zip(self.pairs, vals))
        return self._edges

    def consensus_dev(self) -> list[float]:
        """Each venue's mid vs the mean mid of the others, bps (for display)."""
        mids = [(self.bid[i] + self.ask[i]) / 2 for i in range(self.n)]
        out = []
        for i in range(self.n):
            others = [mids[j] for j in range(self.n) if j != i]
            out.append(math.log(mids[i] / (sum(others) / len(others))) * 1e4)
        return out

    def finish(self) -> list[Event]:
        """End of data: pending entries are dropped (as in research); open positions
        exit at the last row (timeout)."""
        ev: list[Event] = []
        for s in self.sims:
            if s.state == "open":
                self._exit(s, s.last_t, s.last_mark, "timeout", ev)
            s.state = "idle"
        self.active = 0
        return ev

    # ── per-sim logic ─────────────────────────────────────────────────────────
    def _edge(self, a, b):
        return self.edges()[(a, b)]

    def _mark(self, s):
        return float((np.log(self.bid[s.a] / s.pa) + np.log(s.pb / self.ask[s.b])) * 1e4)

    def _step(self, s: _Sim, t: int, ev: list):
        if s.state == "pending":
            if t >= s.sig["t"] + s.lat_us:
                self._arrive(s, t, ev)
            else:
                return
        if s.state == "open":
            if t <= s.deadline:
                m = self._mark(s)
                if m >= s.rt_fees + self.min_profit:
                    self._exit(s, t, m, "target", ev)
                else:
                    s.last_mark, s.last_t = m, t
                    return
            else:
                self._exit(s, s.last_t, s.last_mark, "timeout", ev)
        if (s.state == "idle" and not (self.stale_v[s.a] or self.stale_v[s.b])
                and t > s.cursor and t >= self.t0 + self.warmup_us):
            edge = self._edge(s.a, s.b)
            mu = self.mu[(s.a, s.b)]
            if (edge - mu) >= s.theta:
                feats = None
                if self.gate is not None:
                    key = (s.a, s.b)
                    if key not in self._gate_cache:
                        self._gate_cache[key] = self.gate(t, s.a, s.b)
                    passed, feats = self._gate_cache[key]
                    if not passed:
                        self.gated += 1
                        s.cursor = t
                        ev.append(Event("GATED", t, s.pair, s.prof.name, s.theta,
                                        {"edge": edge, "dev": edge - mu, "features": feats}))
                        return
                s.sig = {"t": t, "edge": edge, "dev": edge - mu,
                         "pa": self.ask[s.a], "pb": self.bid[s.b],
                         "qa": self.aq[s.a], "qb": self.bq[s.b], "features": feats}
                s.state = "pending"
                self.active += 1
                ev.append(Event("DETECT", t, s.pair, s.prof.name, s.theta,
                                {"edge": edge, "dev": edge - mu, "pa": s.sig["pa"], "pb": s.sig["pb"],
                                 "size_a": s.sig["qa"], "size_b": s.sig["qb"],
                                 "latency_ms": s.prof.latency_ms, "features": feats}))

    def _base(self, s):
        return {"day": self.day, "pair": s.pair, "theta": s.theta, "latency_ms": s.prof.latency_ms,
                "profile": s.prof.name, "signal_ts": int(s.sig["t"]), "signal_edge": s.sig["edge"],
                "signal_dev": s.sig["dev"],
                **{f"f_{k}": v for k, v in (s.sig.get("features") or {}).items()}}

    def _arrive(self, s: _Sim, t: int, ev: list):
        pa, pb = s.sig["pa"], s.sig["pb"]
        fill_a = self.ask[s.a] <= pa
        fill_b = self.bid[s.b] >= pb
        ev.append(Event("ORDER", t, s.pair, s.prof.name, s.theta,
                        {"buy": self.venues[s.a], "buy_px": pa, "sell": self.venues[s.b], "sell_px": pb,
                         "latency_ms": s.prof.latency_ms}))
        if not fill_a and not fill_b:
            self.trades.append({**self._base(s), "outcome": "missed", "gross": 0.0, "net": 0.0,
                                "hold_ms": 0.0, "entry_ts": t, "exit_ts": t})
            ev.append(Event("MISSED", t, s.pair, s.prof.name, s.theta, {"net": 0.0}))
            s.cursor, s.state = t, "idle"
            self.active -= 1
            return
        if fill_a != fill_b:
            fa, fb = s.prof.fees[self.venues[s.a]], s.prof.fees[self.venues[s.b]]
            if fill_a:
                g = math.log(self.bid[s.a] / pa) * 1e4
                net = g - 2 * fa
            else:
                g = math.log(pb / self.ask[s.b]) * 1e4
                net = g - 2 * fb
            self.trades.append({**self._base(s), "outcome": "one_leg", "gross": g, "net": net,
                                "hold_ms": 0.0, "entry_ts": t, "exit_ts": t})
            ev.append(Event("ONE_LEG", t, s.pair, s.prof.name, s.theta,
                            {"filled": self.venues[s.a] if fill_a else self.venues[s.b],
                             "gross": g, "net": net}))
            s.cursor, s.state = t, "idle"
            self.active -= 1
            return
        s.pa, s.pb = pa, pb
        s.entry_t = t
        s.deadline = t + self.timeout_us
        s.state = "open"
        s.last_mark, s.last_t = self._mark(s), t
        ev.append(Event("FILL", t, s.pair, s.prof.name, s.theta, {"buy_px": pa, "sell_px": pb}))
        if s.last_mark >= s.rt_fees + self.min_profit:      # target already reachable on the fill row
            self._exit(s, t, s.last_mark, "target", ev)

    def _exit(self, s: _Sim, t: int, mark: float, outcome: str, ev: list):
        net = mark - s.rt_fees
        self.trades.append({**self._base(s), "outcome": outcome, "gross": mark, "net": net,
                            "hold_ms": (t - s.entry_t) / 1000.0, "entry_ts": s.entry_t, "exit_ts": t})
        ev.append(Event("EXIT", t, s.pair, s.prof.name, s.theta,
                        {"outcome": outcome, "gross": mark, "fees": s.rt_fees, "net": net,
                         "hold_ms": (t - s.entry_t) / 1000.0, "notional_px": s.pa}))
        s.cursor, s.state = t, "idle"
        self.active -= 1
