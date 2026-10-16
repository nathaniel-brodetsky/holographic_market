"""Replay driver: feeds a historical day through the engine with pacing,
auto slow-motion around events, keyboard control and the TUI (or a plain
headless log)."""
from __future__ import annotations

import math
import shutil
import sys
import time
from datetime import datetime, timezone

from .engine import Engine
from .feeds.tardis import TardisDay
from .profiles import SHORT, VENUES, make_profiles
from .session import Session, hms


def _bridge(args, mode):
    if not getattr(args, "publish", False):
        return None
    from .bridge import Bridge
    b = Bridge(args.bridge_dir, mode=mode, ttl_ms=args.ttl_ms)
    print(f"[bridge] publishing signals to {b.pub.path} (reports from {b.rep.path})", file=sys.stderr)
    return b

FRAME_S = 1 / 15
SLOWMO_MARKET_S = 3.0


def day_start_us(day: str) -> int:
    return int(datetime.strptime(day, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp() * 1e6)


def parse_at(day: str, at: str | None) -> int | None:
    if not at:
        return None
    parts = [float(x) for x in at.split(":")]
    while len(parts) < 3:
        parts.append(0.0)
    return day_start_us(day) + int((parts[0] * 3600 + parts[1] * 60 + parts[2]) * 1e6)


def run_replay(args, console=None, hold_end_s: float | None = None) -> int:
    """hold_end_s: (demo) keep the final frame this long, then return without waiting for 'q'."""
    fee_names = [f.strip() for f in args.fees.split(",")]
    lats = [float(x) for x in args.latencies.split(",")]
    print(f"loading {args.day} from {args.data} …", file=sys.stderr, flush=True)
    bt = {v.strip() for v in getattr(args, "book_ticker", "").split(",") if v.strip()}
    at_us = parse_at(args.day, args.at)
    window = None
    if at_us and getattr(args, "fast_start", False):
        # short replay: load only warm-up + the segment (+ exits), not the whole day
        lo = at_us - int((args.warmup_s + 660) * 1e6)
        hi = (at_us + int((args.duration_s + args.timeout_s + 60) * 1e6)) if getattr(args, "duration_s", None) else None
        window = (lo, hi if hi is not None else 2**62)
    feed = TardisDay(args.data, VENUES, args.day, args.clock, book_ticker=bt, window=window)
    if feed.n_rows == 0:
        raise SystemExit(f"no quotes for {args.day} around {args.at} UTC in {args.data}")
    start_row, src_note = 0, ""
    if at_us and getattr(args, "fast_start", False):
        # warm-start: begin warmup + 10 min before --at instead of at midnight (EWMA half-life
        # 5 min -> start-up effect < 1%; trades can differ marginally from a full-day replay)
        start_row = feed.row_at(at_us - int((args.warmup_s + 600) * 1e6))
        src_note = ", warm start"
    if getattr(args, "stale_ms", None):
        src_note += f", stale>{args.stale_ms:g}ms paused"
    if bt:
        src_note += ", book_ticker"
    profiles = make_profiles(fee_names, lats)
    gate = _make_gate(args) if (args.analytics or args.gate) else None
    eng = Engine(VENUES, SHORT, profiles, [args.theta], timeout_s=args.timeout_s,
                 halflife_s=args.halflife_s, warmup_s=args.warmup_s, day=args.day, gate=gate,
                 stale_ms=getattr(args, "stale_ms", None))
    sess = Session(eng, profiles, fee_names, lats, args.theta, args.clip_btc, "replay",
                   f"{args.day} ({args.clock} clock{src_note})", args.out,
                   bridge=_bridge(args, "replay"))
    base_speed = math.inf if (args.events_only or args.speed == "max") else float(args.speed)
    until_us = (at_us + int(args.duration_s * 1e6)) if (at_us and getattr(args, "duration_s", None)) else None

    if args.no_ui:
        return _headless(feed, eng, sess, start_row, until_us)
    return _tui(feed, eng, sess, base_speed, at_us, args, start_row, until_us, console, hold_end_s)


def _make_gate(args):
    """Analytics layer for replay: Hawkes params fitted on the OTHER downloaded days
    (cached), features at every signal, optional blocking rule like 'w2_askA>=0.4'."""
    from pathlib import Path

    from .analytics.features import AnalyticsDay, combine, fit_day

    root = Path(args.data).expanduser()
    cache = Path(args.out).expanduser() / "analytics_cache"
    days = sorted({p.name[:10] for p in (root / VENUES[0] / "trades").glob("*.csv.gz")})
    others = [d for d in days if d != args.day] or [args.day]
    if others == [args.day]:
        print("[analytics] only this day has trades: Hawkes params are in-sample", file=sys.stderr)
    print(f"[analytics] Hawkes params from {others}", file=sys.stderr, flush=True)
    params = {v: {s: combine([fit_day(root, v, d, args.clock, cache)[s] for d in others])
                  for s in ("buy", "sell")} for v in VENUES}
    an = AnalyticsDay(root, VENUES, args.day, args.clock, params)
    rule = None
    if args.gate:
        import re
        m = re.fullmatch(r"\s*(\w+)\s*(>=|<=)\s*([-+0-9.eE]+)\s*", args.gate)
        if not m:
            raise SystemExit(f"--gate must look like 'w2_askA>=0.4', got {args.gate!r}")
        rule = (m.group(1), m.group(2), float(m.group(3)))

    def gate(t, a, b):
        f = an.features(t, a, b)
        if rule is None:
            return True, f
        v = f.get(rule[0])
        if v is None or v != v:
            return True, f
        return (v >= rule[2]) if rule[1] == ">=" else (v <= rule[2]), f
    return gate


def _headless(feed, eng, sess, start_row=0, until_us=None) -> int:
    printed = 0

    def flush():
        nonlocal printed
        new = sess.n_narrated - printed
        if new > 0:
            for t_, kind, msg, style in list(sess.log)[-min(new, len(sess.log)):]:
                print(f"{hms(t_)}  {msg}", flush=True)
            printed = sess.n_narrated

    for t, ups in feed.rows(start_row):
        if until_us and t > until_us:
            break
        sess.on_events(eng.on_row(t, ups))
        flush()
    sess.on_events(eng.finish())
    flush()
    print("\n" + sess.summary_markdown())
    md = sess.close()
    if md:
        print(f"\nsaved {md} and {md.with_suffix('.jsonl')}")
    return 0


def _tui(feed, eng, sess, base_speed, at_us, args, start_row=0, until_us=None,
         console=None, hold_end_s=None) -> int:
    from rich.console import Console
    from rich.live import Live

    from .ui.tui import KeyReader, render

    console = console or Console()
    nv = len(eng.venues)
    state = {"paused": False, "speed": math.inf if at_us else base_speed, "slowmo": False,
             "age_ms": [None] * nv, "rate": [0.0] * nv}
    last_upd = [0] * nv
    cnt = [0] * nv
    rate_mark = None
    slowmo_until = 0
    skip_to_event = False
    anchor_wall, anchor_mkt = time.time(), None
    last_frame = 0.0
    rows = feed.rows(start_row)
    done = False
    done_at = None

    def set_speed(sp):
        nonlocal anchor_wall, anchor_mkt
        state["speed"] = sp
        anchor_wall, anchor_mkt = time.time(), eng.t_last

    def draw(live):
        h = shutil.get_terminal_size((160, 48)).lines
        live.update(render(sess, state, h))

    with KeyReader() as keys, Live(console=console, screen=True, auto_refresh=False) as live:
        draw(live); live.refresh()
        while True:
            k = keys.poll()
            if k == "q":
                break
            elif k == "space":
                state["paused"] = not state["paused"]
                set_speed(state["speed"])
            elif k == "right":
                set_speed(math.inf if state["speed"] >= 64 else state["speed"] * 2)
            elif k == "left":
                set_speed(1.0 if state["speed"] == math.inf else max(state["speed"] / 2, 1 / 16))
            elif k == "n":
                skip_to_event = True
                set_speed(math.inf)
            elif k == "f":
                sess.cycle_fees()
            elif k == "l":
                sess.cycle_latency()

            now = time.time()
            if done and hold_end_s is not None and done_at and now - done_at >= hold_end_s:
                break
            if state["paused"] or done:
                if now - last_frame >= FRAME_S:
                    draw(live); live.refresh(); last_frame = now
                time.sleep(0.02)
                continue

            # process rows until we are ahead of the wall clock or a frame is due
            budget_end = now + FRAME_S
            while time.time() < budget_end:
                try:
                    t, ups = next(rows)
                    if until_us and t > until_us:
                        raise StopIteration
                except StopIteration:
                    sess.on_events(eng.finish())
                    done = True
                    done_at = time.time()
                    break
                for v, *_ in ups:
                    last_upd[v] = t
                    cnt[v] += 1
                detected = sess.on_events(eng.on_row(t, ups))
                if anchor_mkt is None:
                    anchor_mkt = t
                if rate_mark is None:
                    rate_mark = t
                if t - rate_mark >= 1_000_000:
                    secs = (t - rate_mark) / 1e6
                    state["rate"] = [c / secs for c in cnt]
                    cnt = [0] * nv
                    rate_mark = t
                state["age_ms"] = [(t - lu) / 1000 if lu else None for lu in last_upd]
                # leave fast-forward when the --at time is reached
                if at_us and t >= at_us and state["speed"] == math.inf and not skip_to_event:
                    at_us = None
                    set_speed(base_speed)
                if detected and not (at_us and t < at_us):
                    slowmo_until = t + int(SLOWMO_MARKET_S * 1e6)
                    if skip_to_event:
                        skip_to_event = False
                    state["slowmo"] = True
                    set_speed(min(base_speed, 0.25) if base_speed != math.inf else 0.25)
                elif state["slowmo"] and t > slowmo_until:
                    state["slowmo"] = False
                    set_speed(base_speed if not skip_to_event else math.inf)
                sp = state["speed"]
                if sp != math.inf:
                    target = anchor_wall + (t - anchor_mkt) / 1e6 / sp
                    lag = target - time.time()
                    if lag > 0:
                        time.sleep(min(lag, max(budget_end - time.time(), 0)))
                        if time.time() < target:
                            break
            draw(live); live.refresh(); last_frame = time.time()
    md = sess.close()
    if hold_end_s is None:
        console.print(sess.summary_markdown())
        if md:
            console.print(f"\nsaved {md} and {md.with_suffix('.jsonl')}")
    return 0
