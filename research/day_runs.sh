#!/usr/bin/env bash
# day_runs.sh -- the worst days of portfolio A taken apart (daylab.py): the 15 worst days at vol 120% / 20x and the
# same days at 60% / 10x, the market that day, which books and coins lost, the account inside the day from the hourly
# klines (worst mark and the all-wicks bound), and how often days below -10 / -20 / -30% came:
#   d0  selftest;  d1  dev 2022-23, held out 2024-26
# Log in ~/hma_data/check/day_all.txt, copied to ~/Downloads. Nothing sends orders.
#
#   systemd-inhibit --what=sleep:idle --why="day runs" bash research/day_runs.sh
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

run d0_selftest python research/daylab.py selftest
run d1_days python research/daylab.py run --data "$HOME/projects/marketlab/binance-data" --strategy research/crowd_strategy.py

{
  echo "DAY RUNS  $(date -u '+%Y-%m-%d %H:%M UTC')  git $(git rev-parse --short HEAD 2>/dev/null)"
  for f in "$R"/log_d*.txt; do
    [ -f "$f" ] || continue
    echo; echo "################ $(basename "$f" .txt)"; cat "$f"
  done
} > "$R/day_all.txt"
cp "$R/day_all.txt" "$HOME/Downloads/" && echo "done: day_all.txt is in ~/Downloads ($(wc -c < "$R/day_all.txt") bytes)"
