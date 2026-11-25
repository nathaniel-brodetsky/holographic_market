#!/usr/bin/env bash
# check_runs.sh -- is the crater real? (checklab.py) Stress tests of the books the portfolio is made of and of the
# portfolio itself:
#   c0  selftest
#   c1  all: haircut (the portfolio if the true edge is 25-75% smaller; both splits, from flowlab's saved series),
#       costs (turnover, break-even cost), anatomy (long vs short, price vs funding, the 10 best coins, liquidity
#       bands, Sharpe by half-year), response (how prices answer the signal 1-30 days later), timing (the same books
#       traded at 00-12 UTC and a day late; reads the hourly opens of ~300 coins once, then cached)
# Log in ~/hma_data/check/check_all.txt, copied to ~/Downloads. Nothing sends orders.
#
#   systemd-inhibit --what=sleep:idle --why="check runs" bash research/check_runs.sh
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

run c0_selftest python research/checklab.py selftest
run c1_all python research/checklab.py all --data "$HOME/projects/marketlab/binance-data" \
    --strategy research/crowd_strategy.py

{
  echo "CHECK RUNS  $(date -u '+%Y-%m-%d %H:%M UTC')  git $(git rev-parse --short HEAD 2>/dev/null)"
  for f in "$R"/log_c*.txt; do
    [ -f "$f" ] || continue
    echo; echo "################ $(basename "$f" .txt)"; cat "$f"
  done
} > "$R/check_all.txt"
cp "$R/check_all.txt" "$HOME/Downloads/" && echo "done: check_all.txt is in ~/Downloads ($(wc -c < "$R/check_all.txt") bytes)"
