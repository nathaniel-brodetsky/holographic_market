#!/usr/bin/env bash
# deep2_runs.sh -- stabledeep again: stops in the grid, a choice with and without UST, every section runs. Data already on disk.
#   d0  selftest
#   d3  run: spot ladders (side rule, spread-scaled ladders), deep buyer, perp spread
# Log in ~/hma_data/stable/deep2_all.txt, copied to ~/Downloads. Nothing sends orders.
#
#   bash research/deep2_runs.sh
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

run d0_selftest python research/stabledeep.py selftest
run d3_run python research/stabledeep.py run

{
  echo "DEEP2 RUNS  $(date -u '+%Y-%m-%d %H:%M UTC')  git $(git rev-parse --short HEAD 2>/dev/null)"
  for f in "$R"/log_d0_selftest.txt "$R"/log_d3_run.txt; do
    [ -f "$f" ] || continue
    echo; echo "################ $(basename "$f" .txt)"; cat "$f"
  done
} > "$R/deep2_all.txt"
cp "$R/deep2_all.txt" "$HOME/Downloads/" && echo "done: deep2_all.txt is in ~/Downloads ($(wc -c < "$R/deep2_all.txt") bytes)"
