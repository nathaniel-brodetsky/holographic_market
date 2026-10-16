"""Live shadow mode: the engine runs on live exchange quotes; no orders are sent.

  python -m hma_console shadow                 # screen
  python -m hma_console shadow --headless      # log only (for running all weekend)

Quotes are also recorded in Tardis format (default ~/hma_data/shadow), so any
hour of the session can be replayed afterwards:
  python -m hma_console replay <YYYY-MM-DD> --data ~/hma_data/shadow
"""
from __future__ import annotations

import asyncio
import math
import shutil
import signal
import sys
import time
from datetime import datetime, timezone

from .engine import Engine
from .feeds.live import FeedStats, QuoteWriter, now_us, run_feed
from .profiles import SHORT, SYMBOL, VENUES, make_profiles
from .session import Session, hms


def _bridge(args, mode):
    if not getattr(args, "publish", False):
        return None
    from .bridge import Bridge
    b = Bridge(args.bridge_dir, mode=mode, ttl_ms=args.ttl_ms)
    print(f"[bridge] publishing signals to {b.pub.path} (reports from {b.rep.path})", file=sys.stderr)
    return b


def run_shadow(args) -> int:
    try:
        import websockets  # noqa: F401
    except ImportError:
        print("missing dependency: conda install -c conda-forge websockets", file=sys.stderr)
        return 2
    return asyncio.run(_main(args))


async def _main(args) -> int:
    fee_names = [f.strip() for f in args.fees.split(",")]
    lats = [float(x) for x in args.latencies.split(",")]
    profiles = make_profiles(fee_names, lats)
    day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    eng = Engine(VENUES, SHORT, profiles, [args.theta], timeout_s=args.timeout_s,
                 halflife_s=args.halflife_s, warmup_s=args.warmup_s, day=day, stale_ms=args.stale_ms)
    sess = Session(eng, profiles, fee_names, lats, args.theta, args.clip_btc, "shadow",
                   "live BIN·BYB·OKX", args.out,
                   bridge=_bridge(args, "shadow"))
    writer = None if args.no_record else QuoteWriter(args.record_dir, VENUES, SYMBOL)
    stats = FeedStats(len(VENUES))
    queue: asyncio.Queue = asyncio.Queue()
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stop.set)
    urls = getattr(args, "ws_urls", None) or {}
    feeds = [asyncio.create_task(run_feed(i, v, queue, stats, stop, urls.get(v)))
             for i, v in enumerate(VENUES)]

    rate = [0.0] * len(VENUES)
    last_msgs = [0] * len(VENUES)
    last_rate_t = time.monotonic()
    last_t = 0

    async def consume():
        nonlocal last_t
        while not stop.is_set():
            try:
                i, t, te, b, a, bq, aq = await asyncio.wait_for(queue.get(), timeout=0.5)
            except asyncio.TimeoutError:
                continue
            t = max(t, last_t)                       # arrival order across sockets -> monotone clock
            last_t = t
            if writer:
                writer.write(i, t, te, b, a, bq, aq)
            sess.on_events(eng.on_row(t, [(i, b, a, bq, aq)]))

    def update_rates():
        nonlocal last_rate_t, last_msgs, rate
        now = time.monotonic()
        dt = now - last_rate_t
        if dt >= 1.0:
            rate = [(m - lm) / dt for m, lm in zip(stats.msgs, last_msgs)]
            last_msgs = list(stats.msgs)
            last_rate_t = now

    def state(paused=False):
        t = now_us()
        return {"paused": paused, "speed": 1.0, "slowmo": False,
                "age_ms": [((t - lu) / 1000 if lu else None) for lu in eng.last_upd], "rate": rate}

    consumer = asyncio.create_task(consume())
    try:
        if args.no_ui:
            await _headless(sess, eng, stats, stop, update_rates, lambda: rate)
        else:
            await _tui(sess, eng, stats, stop, update_rates, state)
    finally:
        stop.set()
        for tsk in feeds + [consumer]:
            tsk.cancel()
        await asyncio.gather(*feeds, consumer, return_exceptions=True)
        sess.on_events(eng.finish())
        if writer:
            writer.close()
        md = sess.close()
        print(sess.summary_markdown())
        if md:
            print(f"\nsaved {md} and {md.with_suffix('.jsonl')}")
        if writer:
            print(f"quotes recorded under {writer.root} -- replay with: "
                  f"python -m hma_console replay <YYYY-MM-DD> --data {writer.root}")
    return 0


async def _headless(sess, eng, stats, stop, update_rates, get_rate):
    printed = 0
    last_status = 0.0
    print(f"shadow mode: θ {sess.theta:g} bp, profiles {[p.name for p in sess.profiles]}, "
          f"warm-up {eng.warmup_us / 60e6:.0f} min. Ctrl+C to stop. NO ORDERS ARE SENT.", flush=True)
    while not stop.is_set():
        await asyncio.sleep(0.5)
        update_rates()
        new = sess.n_narrated - printed
        if new > 0:
            for t_, kind, msg, style in list(sess.log)[-min(new, len(sess.log)):]:
                print(f"{hms(t_)}  {msg}", flush=True)
            printed = sess.n_narrated
        if time.monotonic() - last_status >= 60:
            last_status = time.monotonic()
            st = sess.stats[sess.primary]
            feeds = " | ".join(f"{SHORT[v]} {'up' if stats.connected[i] else 'DOWN'} {get_rate()[i]:.0f}/s"
                               f" (reconn {stats.reconnects[i]})" for i, v in enumerate(VENUES))
            warm = ""
            if eng.t0 and eng.t_last and eng.t_last < eng.t0 + eng.warmup_us:
                warm = f" | warm-up {(eng.t0 + eng.warmup_us - eng.t_last) / 60e6:.0f} min left"
            stale = (" | STALE FEED " + "/".join(SHORT[v] for i, v in enumerate(VENUES) if eng.stale_v[i])
                     + ": its pairs paused") if eng.stale else ""
            usd = " ".join(f"{fn}@{int(sess.latencies[sess.lat_i])}ms ${sess.stats[f'{fn}@{int(sess.latencies[sess.lat_i])}ms'].usd:+,.0f}"
                           for fn in sess.fee_names)
            print(f"[{datetime.now(timezone.utc):%H:%M:%S}Z] {feeds} | incidents {sess.incidents} "
                  f"| {sess.primary}: signals {st.signals} filled {st.filled} one-leg {st.one_leg} | {usd}"
                  f"{warm}{stale}", flush=True)


async def _tui(sess, eng, stats, stop, update_rates, state):
    from rich.console import Console
    from rich.live import Live

    from .ui.tui import KeyReader, render

    console = Console()
    paused = False
    with KeyReader() as keys, Live(console=console, screen=True, auto_refresh=False) as live:
        while not stop.is_set():
            k = keys.poll()
            if k == "q":
                break
            if k == "space":
                paused = not paused
            elif k == "f":
                sess.cycle_fees()
            elif k == "l":
                sess.cycle_latency()
            update_rates()
            if not paused:
                h = shutil.get_terminal_size((160, 48)).lines
                st = state(paused)
                lay = render(sess, st, h)
                live.update(lay)
                live.refresh()
            await asyncio.sleep(0.1)
