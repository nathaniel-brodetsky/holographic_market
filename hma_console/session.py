"""Session state shared by every front-end (TUI, headless log).

Turns raw engine events into: a human event log (primary fee/latency
profile), per-incident outcomes across latency profiles, and running
session statistics per profile. Everything is also appended to a JSONL
audit log.
"""
from __future__ import annotations

import json
import re
import time
from collections import deque
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from .engine import Engine, Event, Profile

SIZE_MULT = {"okex-swap": 0.01}     # Tardis/OKX swap sizes are 0.01-BTC contracts
INCIDENT_GAP_US = 5_000_000


def hms(t_us: int, ms: bool = True) -> str:
    d = datetime.fromtimestamp(t_us / 1e6, tz=timezone.utc)
    return d.strftime("%H:%M:%S") + (f".{d.microsecond // 1000:03d}" if ms else "")


class ProfileStats:
    __slots__ = ("signals", "filled", "one_leg", "missed", "net_bps", "usd", "wins")

    def __init__(self):
        self.signals = self.filled = self.one_leg = self.missed = self.wins = 0
        self.net_bps = self.usd = 0.0


class Session:
    def __init__(self, engine: Engine, profiles: list[Profile], fee_names: list[str],
                 latencies: list[float], theta: float, clip_btc: float, mode: str, source: str,
                 out_dir: str | Path | None, log_lines: int = 200, bridge=None):
        self.engine = engine
        self.profiles = profiles
        self.fee_names = fee_names
        self.latencies = latencies
        self.theta = theta
        self.clip = clip_btc
        self.mode = mode
        self.source = source
        self.fee_i = 0
        self.lat_i = 0
        self.log: deque = deque(maxlen=log_lines)     # (t, kind, text, style)
        self.n_narrated = 0
        self._last_gated: dict = {}
        self.bridge = bridge                  # hma_console.bridge.Bridge or None
        self._published: set = set()
        self.stats = {p.name: ProfileStats() for p in profiles}
        self.incident = None          # {"id","t","pair","by_profile":{name: outcome dict}}
        self.incidents = 0
        self.last_t = 0
        self.wall_start = time.time()
        self.jsonl = None
        if out_dir:
            out = Path(out_dir).expanduser()
            out.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            slug = re.sub(r"[^A-Za-z0-9-]+", "_", source).strip("_")
            self.out_base = out / f"{mode}_{slug}_{stamp}"
            self.jsonl = open(self.out_base.with_suffix(".jsonl"), "a", buffering=1)
        else:
            self.out_base = None

    # ── primary profile (what the log narrates) ────────────────────────────────
    @property
    def primary(self) -> str:
        return f"{self.fee_names[self.fee_i]}@{int(self.latencies[self.lat_i])}ms"

    def cycle_fees(self):
        self.fee_i = (self.fee_i + 1) % len(self.fee_names)

    def cycle_latency(self):
        self.lat_i = (self.lat_i + 1) % len(self.latencies)

    def venue_name(self, v: str) -> str:
        return self.engine.short[v]

    # ── event intake ───────────────────────────────────────────────────────────
    def on_events(self, events: list[Event]) -> bool:
        """Returns True if a DETECT for the primary profile happened (UI may slow down)."""
        detected = False
        if self.bridge is not None:
            self._bridge_reports(self.bridge.tick())
        for e in events:
            if self.jsonl:
                self.jsonl.write(json.dumps(asdict(e), default=float) + "\n")
            st = self.stats[e.profile]
            if e.kind == "DETECT":
                st.signals += 1
                if self.incident is None or e.t - self.incident["t_last"] > INCIDENT_GAP_US:
                    self.incidents += 1
                    self.incident = {"id": self.incidents, "t": e.t, "t_last": e.t, "pair": e.pair,
                                     "edge": e.data["edge"], "by_profile": {}}
                self.incident["t_last"] = e.t
                if e.pair == self.incident["pair"]:
                    rec = self.incident["by_profile"].setdefault(
                        e.profile, {"net": 0.0, "attempts": 0, "status": ""})
                    rec["attempts"] += 1
                    rec["status"] = "detected"
            elif e.kind in ("FILL", "ONE_LEG", "MISSED", "EXIT") and self.incident \
                    and e.pair == self.incident["pair"] and e.profile in self.incident["by_profile"]:
                rec = self.incident["by_profile"][e.profile]
                if e.kind == "FILL":
                    rec["status"] = "open"
                elif e.kind == "ONE_LEG":
                    rec["status"] = "one leg"
                    rec["net"] += e.data["net"]
                elif e.kind == "MISSED":
                    rec["status"] = "missed"
                elif e.kind == "EXIT":
                    rec["status"] = e.data["outcome"]
                    rec["net"] += e.data["net"]
            if e.kind == "ONE_LEG":
                st.one_leg += 1
                self._book(st, e.data["net"], self.engine_px())
            elif e.kind == "MISSED":
                st.missed += 1
            elif e.kind == "EXIT":
                st.filled += 1
                self._book(st, e.data["net"], e.data["notional_px"])
            if e.profile == self.primary:
                self._narrate(e)
                detected |= e.kind == "DETECT"
        if self.bridge is not None:
            for e in events:
                if e.kind == "DETECT":
                    self._bridge_publish(e)
        return detected

    # ── SPARK bridge ───────────────────────────────────────────────────────────
    def _venue_of(self, short: str) -> str:
        return next(v for v, s in self.engine.short.items() if s == short)

    def _bridge_publish(self, e: Event):
        key = (e.t, e.pair)                   # one signal per pair per row, whatever the profiles
        if key in self._published:
            return
        self._published.add(key)
        if len(self._published) > 10000:
            self._published = {key}
        d = e.data
        buy, sell = e.pair.split(">")
        vb, vs = self._venue_of(buy), self._venue_of(sell)
        qty = min(d["size_a"] * SIZE_MULT.get(vb, 1.0), d["size_b"] * SIZE_MULT.get(vs, 1.0))
        fees = next(p for p in self.profiles if p.name == self.primary).fees
        sid = self.bridge.pub.publish(
            t_market_ns=e.t * 1000, ttl_ns=self.bridge.ttl_ns, buy_venue=vb, sell_venue=vs,
            buy_px=d["pa"], sell_px=d["pb"], max_qty_btc=qty, edge_bps=d["edge"], dev_bps=d["dev"],
            theta_bps=e.theta, norm_bps=d["edge"] - d["dev"], fee_rt_bps=2 * (fees[vb] + fees[vs]),
            features=d.get("features"), replay=self.bridge.replay, gate_passed=bool(d.get("features")))
        self.bridge.sent[sid] = (e.t, e.pair)
        self.bridge.published += 1
        self.log.append((e.t, "BRIDGE", f"{e.pair:8s} SIGNAL  #{sid} → SPARK   max {qty:.2f} BTC   ttl "
                                        f"{self.bridge.ttl_ns / 1e6:.0f} ms", "blue"))
        self.n_narrated += 1

    def _bridge_reports(self, reports: list[dict]):
        for r in reports:
            t, pair = self.bridge.sent.get(r["signal_id"], (self.engine.t_last or 0, "?"))
            ok = r["decision"] in ("ACCEPT_SHADOW", "SENT_LIVE")
            extra = f"qty {r['qty_btc']:.3f} BTC" if ok else f"reason {r['reason_code']}"
            self.log.append((t, "SPARK", f"{pair:8s} SPARK   #{r['signal_id']} {r['decision']}   {extra}",
                             "bold blue" if ok else "magenta"))
            self.n_narrated += 1
            if self.jsonl:
                self.jsonl.write(json.dumps({"kind": "SPARK_REPORT", **r}) + "\n")

    def engine_px(self) -> float:
        b, a = self.engine.bid[0], self.engine.ask[0]
        return (b + a) / 2

    def _book(self, st: ProfileStats, net_bps: float, px: float):
        st.net_bps += net_bps
        st.usd += net_bps * self.clip * px / 1e4
        st.wins += net_bps > 0

    def _narrate(self, e: Event):
        d = e.data
        buy, sell = e.pair.split(">")
        if e.kind == "DETECT":
            if self.log and e.t - self.log[-1][0] > INCIDENT_GAP_US:
                self.log.append((e.t, "SEP", "─" * 60, "dim"))
            sa = d["size_a"] * SIZE_MULT.get(self._venue(buy), 1.0)
            sb = d["size_b"] * SIZE_MULT.get(self._venue(sell), 1.0)
            txt = (f"DETECT  {buy} cheap vs {sell}   edge {d['edge']:+6.1f} bp   "
                   f"vs norm {d['dev']:+6.1f} bp   size@touch {min(sa, sb):.2f} BTC")
            style = "bold yellow"
            f = d.get("features")
            if f:
                self.log.append((e.t, "DETECT", f"{e.pair:8s} {txt}", style))
                self.n_narrated += 1
                txt = ("ANALYT  Hawkes {b}: sell-cascade {es:.2f}  imbalance {im:+.2f}  activity {ex:.1f}×   "
                       "W₂ {b} asks {w2:.2f} bp  touch {tr:+.2f}  depth5 {d5:.2f} BTC").format(
                    b=buy, es=f["hk_endo_sellA"], im=f["hk_imbA"], ex=f["hk_exciteA"],
                    w2=f["w2_askA"], tr=f["touchr_askA"], d5=f["depth5_askA"])
                style = "magenta"
        elif e.kind == "GATED":
            last = self._last_gated.get(e.pair, 0)
            self._last_gated[e.pair] = e.t
            if e.t - last < 1_000_000:          # one line per gated episode
                return
            txt = f"GATED   blocked by analytics rule   edge {d['edge']:+.1f} bp"
            style = "dim magenta"
        elif e.kind == "ORDER":
            txt = (f"ORDER   IOC BUY {self.clip:g} {buy} @{d['buy_px']:,.1f}  |  IOC SELL {self.clip:g} "
                   f"{sell} @{d['sell_px']:,.1f}   (+{d['latency_ms']:g} ms)")
            style = "cyan"
        elif e.kind == "FILL":
            txt = "FILL    ✓ both legs"
            style = "green"
        elif e.kind == "ONE_LEG":
            txt = f"ONE-LEG only {self.engine.short.get(d['filled'], d['filled'])} filled → unwound   NET {d['net']:+.1f} bp"
            style = "red"
        elif e.kind == "MISSED":
            txt = "MISSED  prices gone before orders arrived"
            style = "dim"
        else:  # EXIT
            usd = d["net"] * self.clip * d["notional_px"] / 1e4
            txt = (f"EXIT    {d['outcome']} after {d['hold_ms'] / 1000:.2f}s   gross {d['gross']:+.1f}  "
                   f"fees −{d['fees']:.1f}   NET {d['net']:+.1f} bp   (${usd:+,.0f} on {self.clip:g} BTC)")
            style = "bold green" if d["net"] > 0 else "bold red"
        self.log.append((e.t, e.kind, f"{e.pair:8s} {txt}", style))
        self.n_narrated += 1

    def _venue(self, short: str) -> str:
        for v, s in self.engine.short.items():
            if s == short:
                return v
        return short

    # ── wrap-up ────────────────────────────────────────────────────────────────
    def summary_markdown(self) -> str:
        lines = [f"# HMA V3 console session — {self.mode} {self.source}", "",
                 f"θ = {self.theta} bps, clip = {self.clip} BTC, incidents = {self.incidents}", "",
                 "| profile | signals | filled | one-leg | missed | win % | net bps (sum) | $ (sum) |",
                 "|---|---|---|---|---|---|---|---|"]
        for name, s in self.stats.items():
            done = s.filled + s.one_leg
            wr = 100 * s.wins / done if done else 0
            lines.append(f"| {name} | {s.signals} | {s.filled} | {s.one_leg} | {s.missed} | {wr:.0f} | "
                         f"{s.net_bps:+.1f} | {s.usd:+,.0f} |")
        if self.bridge is not None:
            lines += ["", f"SPARK bridge: {self.bridge.published} signals published; answers: "
                          + (", ".join(f"{k} {v}" for k, v in sorted(self.bridge.counts.items())) or "none")]
        lines += ["", "Simulated fills on recorded/live quotes; no orders were sent. "
                      "Top-of-book prices; size beyond the touch not modelled."]
        return "\n".join(lines)

    def close(self):
        if self.bridge is not None:
            self._bridge_reports(self.bridge.rep.poll())
            self.bridge.close()
        if self.jsonl:
            self.jsonl.close()
            md = self.out_base.with_suffix(".md")
            md.write_text(self.summary_markdown())
            return md
        return None
