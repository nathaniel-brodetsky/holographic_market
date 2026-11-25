#!/usr/bin/env bash
# tail_runs.sh -- the crater stands on a few coins: luck or structure? (taillab.py) Nothing chosen with hindsight:
#   t0  selftest
#   t1  all: squeeze (where the signals ranked the coins the evening before each 30% / 50% rise or 30% fall),
#       tails (each coin's day capped at 2 / 1 / 0.5 / 0.25% of capital; concentration on dev against held out),
#       funding (funding capped at 0.3% / 0.1% a day, and none), halves (the coins split at random 10 times, each
#       family on each half alone)
# Log in ~/hma_data/check/tail_all.txt, copied to ~/Downloads. Nothing sends orders.
#
#   systemd-inhibit --what=sleep:idle --why="tail runs" bash research/tail_runs.sh
set -u
R="$HOME/hma_data/check"
mkdir -p "$R"
cd "$(dirname "$0")/.." || exit 1

run() {
  local name="$1"; shift
  echo "== $name: $*" | cut -c1-200
  local t0; t0=$(date +%s)
  "$@" > "$R/log_$name.txt" 2>&1
  echo "   exit $?, $(wc -l < "$R/log_$name.txt") lines, $(( $(date +%s) - t0 )) s"
}

run t0_selftest python research/taillab.py selftest
run t1_all python research/taillab.py all --data "$HOME/projects/marketlab/binance-data" \
    --strategy research/crowd_strategy.py

{
  echo "TAIL RUNS  $(date -u '+%Y-%m-%d %H:%M UTC')  git $(git rev-parse --short HEAD 2>/dev/null)"
  for f in "$R"/log_t*.txt; do
    [ -f "$f" ] || continue
    echo; echo "################ $(basename "$f" .txt)"; cat "$f"
  done
} > "$R/tail_all.txt"
cp "$R/tail_all.txt" "$HOME/Downloads/" && echo "done: tail_all.txt is in ~/Downloads ($(wc -c < "$R/tail_all.txt") bytes)"
