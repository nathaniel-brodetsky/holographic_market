#!/usr/bin/env bash
# brake_runs.sh -- three brakes for portfolio A's worst days (brakelab.py): a market-beta hedge (top-50 basket or
# BTC), a 10% limit per coin outside the top 20, a volatility floor for the scale; each alone and all three, at vol
# 60% / 10x, 100% / 20x, 120% / 20x, on dev and held out, both splits:
#   b0  selftest;  b1  dev 2022-23, held out 2024-26;  b2  dev to 2024-06, held out from 2024-07
# Log in ~/hma_data/check/brake_all.txt, copied to ~/Downloads. Nothing sends orders.
#
#   systemd-inhibit --what=sleep:idle --why="brake runs" bash research/brake_runs.sh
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

A=(--data "$HOME/projects/marketlab/binance-data" --strategy research/crowd_strategy.py)
run b0_selftest python research/brakelab.py selftest
run b1_split1 python research/brakelab.py run "${A[@]}"
run b2_split2 python research/brakelab.py run "${A[@]}" --dev-to 2024-06-30 --hold-from 2024-07-01

{
  echo "BRAKE RUNS  $(date -u '+%Y-%m-%d %H:%M UTC')  git $(git rev-parse --short HEAD 2>/dev/null)"
  for f in "$R"/log_b*.txt; do
    [ -f "$f" ] || continue
    echo; echo "################ $(basename "$f" .txt)"; cat "$f"
  done
} > "$R/brake_all.txt"
cp "$R/brake_all.txt" "$HOME/Downloads/" && echo "done: brake_all.txt is in ~/Downloads ($(wc -c < "$R/brake_all.txt") bytes)"
