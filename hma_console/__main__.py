"""
HMA V3 console.

  python -m hma_console replay 2026-09-01 --at 13:06:40          # jump to an event, 1x
  python -m hma_console replay 2026-07-01 --events-only          # fast-forward, slow-mo on events
  python -m hma_console replay 2026-09-01 --no-ui                # plain log, no screen
  python -m hma_console demo                                     # guided demo for investors
  python -m hma_console shadow --headless                        # live shadow mode, no orders
  python -m hma_console parity --day 2026-09-01                  # engine == research, trade for trade
"""
from __future__ import annotations

import argparse
import runpy
import sys
from pathlib import Path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="hma_console", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--theta", type=float, default=15.0, help="signal threshold, bps vs norm (default 15)")
        p.add_argument("--latencies", default="5,50,150", help="simulated latency profiles, ms")
        p.add_argument("--fees", default="bts,retail", help="fee profiles: bts, retail, or venue=bps lists")
        p.add_argument("--clip-btc", type=float, default=1.0, help="clip size used for $ figures")
        p.add_argument("--timeout-s", type=float, default=60.0)
        p.add_argument("--halflife-s", type=float, default=300.0)
        p.add_argument("--warmup-s", type=float, default=1800.0)
        p.add_argument("--out", default="~/hma_data/console", help="session logs (JSONL + summary)")
        p.add_argument("--no-ui", action="store_true", help="plain log instead of the screen")
        p.add_argument("--publish", action="store_true",
                       help="publish signals to SPARK over the shared-memory contract (bridge/SPEC.md)")
        p.add_argument("--bridge-dir", default="/dev/shm", help="where the signal/report rings live")
        p.add_argument("--ttl-ms", type=float, default=50.0, help="signal time-to-live for SPARK")

    r = sub.add_parser("replay", help="replay a recorded day")
    r.add_argument("day", help="YYYY-MM-DD")
    r.add_argument("--data", default="~/hma_data/tardis")
    r.add_argument("--clock", choices=["local", "exchange"], default="local")
    r.add_argument("--at", help="HH:MM[:SS] UTC -- fast-forward to this time, then play")
    r.add_argument("--speed", default="1", help="playback speed (e.g. 1, 4, 0.25, max)")
    r.add_argument("--events-only", action="store_true", help="fast-forward between events, slow-mo on events")
    r.add_argument("--analytics", action="store_true",
                   help="V3 analytics layer: Hawkes + W2 features at every signal (needs trades + book_snapshot_5)")
    r.add_argument("--gate", help="block signals unless a feature rule holds, e.g. 'w2_askA>=0.4' (implies --analytics)")
    r.add_argument("--duration-s", type=float, help="with --at: stop this many market seconds after --at")
    r.add_argument("--stale-ms", type=float,
                   help="pause a venue's pairs while its quote is older than this (frozen-feed guard; off by default)")
    r.add_argument("--book-ticker", default="",
                   help="venues to read from the native book_ticker channel, e.g. binance-futures")
    r.add_argument("--fast-start", action="store_true",
                   help="with --at: start warm-up shortly before --at instead of at midnight (faster)")
    common(r)

    d = sub.add_parser("demo", help="guided demo: title cards + replays of selected events")
    d.add_argument("--script", help="JSON with intro/segments/closing (default: hma_console/demo_events.json)")
    d.add_argument("--data", default="~/hma_data/tardis")
    d.add_argument("--clock", choices=["local", "exchange"], default="local")
    d.add_argument("--speed", default="1")
    d.add_argument("--card-s", type=float, default=12.0, help="auto-advance cards after N s (0 = wait for key)")
    d.add_argument("--hold-s", type=float, default=4.0, help="keep the last frame of each replay N s")
    d.add_argument("--analytics", dest="analytics", action="store_true", default=None)
    d.add_argument("--no-analytics", dest="analytics", action="store_false")
    common(d)

    s = sub.add_parser("shadow", help="live shadow mode on exchange websockets (no orders)")
    common(s)
    s.add_argument("--headless", dest="no_ui", action="store_true", help="same as --no-ui")
    s.add_argument("--record-dir", default="~/hma_data/shadow",
                   help="where live quotes are recorded in Tardis format (replayable)")
    s.add_argument("--no-record", action="store_true")
    s.add_argument("--stale-ms", type=float, default=2000.0,
                   help="pause new signals while any venue has not quoted for this long")

    sub.add_parser("parity", help="check engine == research/xvenue_arb.py on a day "
                                  "(all further options go to tests/test_parity.py)")

    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["parity"]:
        test = Path(__file__).resolve().parents[1] / "tests" / "test_parity.py"
        sys.argv = [str(test)] + argv[1:]
        runpy.run_path(str(test), run_name="__main__")
        return 0
    args = ap.parse_args(argv)
    if args.cmd == "demo":
        from .demo import run_demo
        return run_demo(args)
    if args.cmd == "replay":
        from .replay import run_replay
        return run_replay(args)
    if args.cmd == "shadow":
        import os
        from .shadow import run_shadow
        # test hook: HMA_WS_<VENUE> overrides a websocket URL
        args.ws_urls = {v: os.environ[k] for v, k in (("binance-futures", "HMA_WS_BINANCE"),
                        ("bybit", "HMA_WS_BYBIT"), ("okex-swap", "HMA_WS_OKX")) if k in os.environ}
        return run_shadow(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
