"""Guided demo: title card → replay of a recorded event → … → closing card.

  python -m hma_console demo                      # default script (hma_console/demo_events.json)
  python -m hma_console demo --script my.json     # your own selection of events
  asciinema rec hma_demo.cast -c "python -m hma_console demo"     # record it

Keys on a card: space/enter = continue, q = quit. During a replay: the usual keys.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from rich import box
from rich.align import Align
from rich.console import Console, Group
from rich.panel import Panel
from rich.text import Text

from .replay import run_replay
from .ui.tui import KeyReader

DEFAULT_SCRIPT = Path(__file__).with_name("demo_events.json")


def card(console: Console, title: str, lines: list[str], footer: str, wait_s: float) -> bool:
    """Show a full-screen card; return False if the viewer pressed q."""
    body = Group(*[Text(l, style="white") for l in lines])
    panel = Panel(Align.left(body), title=f"[bold cyan]{title}[/]", box=box.HEAVY,
                  subtitle=f"[dim]{footer}[/]", padding=(1, 3), width=min(console.width, 140))
    console.clear()
    console.print("\n" * 3)
    console.print(Align.center(panel))
    t0 = time.time()
    with KeyReader() as keys:
        while wait_s <= 0 or time.time() - t0 < wait_s:
            k = keys.poll()
            if k == "q":
                return False
            if k in ("space", "\n", "\r"):
                return True
            time.sleep(0.05)
    return True


def run_demo(args) -> int:
    script = json.loads(Path(args.script).expanduser().read_text()) if args.script \
        else json.loads(DEFAULT_SCRIPT.read_text())
    console = Console()
    root = Path(args.data).expanduser()
    have_trades = any((root / "binance-futures" / "trades").glob("*.csv.gz"))
    analytics = args.analytics if args.analytics is not None else have_trades
    hint = "space: continue · q: quit" + ("" if args.card_s <= 0 else f" · auto in {args.card_s:g}s")

    intro = script.get("intro")
    if intro and not card(console, intro["title"], intro["lines"], hint, args.card_s):
        return 0
    for i, seg in enumerate(script["segments"], 1):
        src = ("Binance native book_ticker" if seg.get("book_ticker") else "quotes rebuilt from L2") + \
              (f", quotes older than {seg['stale_ms']:g} ms ignored" if seg.get("stale_ms") else ", no staleness filter")
        lines = seg["lines"] + ["", f"Replay: {seg['day']} from {seg['at']} UTC for {seg['duration_s']} s of market time"
                                    + (" · analytics on" if analytics else ""), f"Data: {src}"]
        if not card(console, f"{i}/{len(script['segments'])}  {seg['title']}", lines, hint, args.card_s):
            return 0
        ns = argparse.Namespace(
            day=seg["day"], data=args.data, clock=args.clock, at=seg["at"], speed=str(args.speed),
            events_only=False, analytics=analytics, gate=None, duration_s=seg["duration_s"], fast_start=True,
            theta=args.theta, latencies=args.latencies, fees=args.fees, clip_btc=args.clip_btc,
            timeout_s=args.timeout_s, halflife_s=args.halflife_s, warmup_s=args.warmup_s,
            out=args.out, no_ui=False,
            # a segment may set its own data source: raw L2-rebuilt quotes vs native book_ticker + stale filter
            stale_ms=seg.get("stale_ms", getattr(args, "stale_ms", None)),
            book_ticker=seg.get("book_ticker", ""))
        console.clear()
        run_replay(ns, console=console, hold_end_s=args.hold_s)
    closing = script.get("closing")
    if closing:
        card(console, closing["title"], closing["lines"], "space/q: finish", 0)
    console.clear()
    return 0
