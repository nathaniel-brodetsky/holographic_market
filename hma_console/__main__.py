"""
HMA V3 console.

  python -m hma_console replay 2026-09-01 --at 13:06:40          # jump to an event, 1x
  python -m hma_console replay 2026-07-01 --events-only          # fast-forward, slow-mo on events
  python -m hma_console replay 2026-09-01 --no-ui                # plain log, no screen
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
    common(r)

    s = sub.add_parser("shadow", help="live shadow mode on exchange websockets (no orders)")
    common(s)

    sub.add_parser("parity", help="check engine == research/xvenue_arb.py on a day "
                                  "(all further options go to tests/test_parity.py)")

    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["parity"]:
        test = Path(__file__).resolve().parents[1] / "tests" / "test_parity.py"
        sys.argv = [str(test)] + argv[1:]
        runpy.run_path(str(test), run_name="__main__")
        return 0
    args = ap.parse_args(argv)
    if args.cmd == "replay":
        from .replay import run_replay
        return run_replay(args)
    if args.cmd == "shadow":
        try:
            from .shadow import run_shadow
        except ImportError:
            print("shadow mode arrives in milestone M3", file=sys.stderr)
            return 2
        return run_shadow(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
