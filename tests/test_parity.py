#!/usr/bin/env python3
"""
Parity test: the streaming console engine must reproduce research/xvenue_arb.py
trade for trade on the same day, thetas, latencies and fees.

  python tests/test_parity.py --day 2026-09-01
  python tests/test_parity.py --day 2026-07-01 --thetas 3,15 --latencies-ms 5,50 --fees retail
  python tests/test_parity.py --data /path/to/tardis --day 2026-10-01      # any Tardis root

Exit code 0 = identical (discrete fields exact, prices within 1e-6 bps).
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from hma_console.engine import Engine, Profile          # noqa: E402
from hma_console.feeds.tardis import TardisDay           # noqa: E402
from hma_console.profiles import SHORT, VENUES, parse_fees  # noqa: E402


def load_research():
    spec = importlib.util.spec_from_file_location("xvenue_arb", REPO / "research" / "xvenue_arb.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="~/hma_data/tardis")
    ap.add_argument("--day", required=True)
    ap.add_argument("--clock", choices=["local", "exchange"], default="local")
    ap.add_argument("--thetas", default="5,15")
    ap.add_argument("--latencies-ms", default="5,50")
    ap.add_argument("--fees", default="bts")
    ap.add_argument("--timeout-s", type=float, default=60.0)
    ap.add_argument("--halflife-s", type=float, default=300.0)
    ap.add_argument("--warmup-s", type=float, default=1800.0)
    ap.add_argument("--stale-ms", type=float, help="quote-age filter (research --max-age-ms == engine stale_ms)")
    args = ap.parse_args()

    thetas = [float(x) for x in args.thetas.split(",")]
    lats = [float(x) for x in args.latencies_ms.split(",")]
    fees = parse_fees(args.fees)
    root = Path(args.data).expanduser()

    # ── research (vectorised) ────────────────────────────────────────────────
    t0 = time.time()
    R = load_research()
    quotes = {v: R.load_quotes(root, v, args.day, args.clock) for v in VENUES}
    book = R.Book(quotes)
    mids = {v: (book.bid[v] + book.ask[v]) / 2 for v in VENUES}
    ref = []
    import numpy as np
    for a, b in __import__("itertools").permutations(VENUES, 2):
        mu = R.ewma_causal(book.t, np.log(mids[b] / mids[a]) * 1e4, args.halflife_s)
        for th in thetas:
            for L in lats:
                ref += R.simulate_pair(book, a, b, fees, th, L, args.timeout_s, 0.0, mu,
                                       args.warmup_s, args.day,
                                       None if args.stale_ms is None else int(args.stale_ms * 1000))
    t_ref = time.time() - t0

    # ── console engine (streaming) ───────────────────────────────────────────
    t0 = time.time()
    feed = TardisDay(root, VENUES, args.day, args.clock)
    profiles = [Profile(f"p{int(L)}", fees, L) for L in lats]
    eng = Engine(VENUES, SHORT, profiles, thetas, timeout_s=args.timeout_s,
                 halflife_s=args.halflife_s, warmup_s=args.warmup_s, day=args.day, stale_ms=args.stale_ms)
    for t, ups in feed.rows():
        eng.on_row(t, ups)
    eng.finish()
    got = eng.trades
    t_eng = time.time() - t0

    key = lambda r: (r["pair"], float(r["theta"]), float(r["latency_ms"]), int(r["signal_ts"]))
    R_ = {key(r): r for r in ref}
    G_ = {key(r): r for r in got}
    only_ref = sorted(set(R_) - set(G_))
    only_got = sorted(set(G_) - set(R_))
    diff = []
    for k in set(R_) & set(G_):
        a, b = R_[k], G_[k]
        if (a["outcome"] != b["outcome"] or int(a["entry_ts"]) != int(b["entry_ts"])
                or int(a["exit_ts"]) != int(b["exit_ts"])
                or abs(a["gross"] - b["gross"]) > 1e-6 or abs(a["net"] - b["net"]) > 1e-6):
            diff.append((k, a, b))
    print(f"day {args.day}  rows {book.t.size:,} (engine {eng.rows:,})  thetas {thetas}  latencies {lats}  fees {args.fees}")
    print(f"research trades {len(ref):,} in {t_ref:.1f}s   |   engine trades {len(got):,} in {t_eng:.1f}s")
    print(f"only in research: {len(only_ref)}   only in engine: {len(only_got)}   field mismatches: {len(diff)}")
    for k in only_ref[:5]:
        print("  research-only", k, R_[k]["outcome"])
    for k in only_got[:5]:
        print("  engine-only  ", k, G_[k]["outcome"])
    for k, a, b in diff[:5]:
        print("  mismatch", k, {f: (a[f], b[f]) for f in ("outcome", "entry_ts", "exit_ts", "gross", "net")})
    ok = not (only_ref or only_got or diff) and eng.rows == book.t.size
    print("PARITY OK" if ok else "PARITY FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
