#!/usr/bin/env bash
# stable_runs.sh -- James's stablecoin outrights (ABANX_ARB_Matrix 1.02) on Binance spot 1-minute klines:
#   s0 selftest; s1 fetch the klines from Binance Vision (checksummed; ~1-2 GB the first time, nothing twice);
#   s2 the books: his rule (mean, ladder from the edges, ride extreme to extreme), ratchet or flat, both sides or only
#      his direction, optimistic or pessimistic fills, 5x and 10x, maker fee and margin interest, depegs
# Logs in ~/hma_data/stable/log_<step>.txt, all of it in ~/hma_data/stable/stable_all.txt. Nothing sends orders.
#
#   systemd-inhibit --what=sleep:idle --why="stable runs" bash research/stable_runs.sh
set -u
R="$HOME/hma_data/stable"
mkdir -p "$R"
cd "$(dirname "$0")/.." || exit 1

run() {
  local name="$1"; shift
  echo "== $name: $*" | cut -c1-200
  local t0; t0=$(date +%s)
  "$@" > "$R/log_$name.txt" 2>&1
  echo "   exit $?, $(wc -l < "$R/log_$name.txt") lines, $(( $(date +%s) - t0 )) s"
}

run s0_selftest python research/stablelab.py selftest
run s1_fetch python research/stablelab.py fetch
tail -15 "$R/log_s1_fetch.txt"
run s2_run python research/stablelab.py run

{
  echo "STABLE RUNS  $(date -u '+%Y-%m-%d %H:%M UTC')  git $(git rev-parse --short HEAD 2>/dev/null)"
  for f in "$R"/log_s*.txt; do
    [ -f "$f" ] || continue
    echo; echo "################ $(basename "$f" .txt)"; cat "$f"
  done
} > "$R/stable_all.txt"
echo "done: $R/stable_all.txt ($(wc -c < "$R/stable_all.txt") bytes)"
