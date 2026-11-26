#!/usr/bin/env bash
# xex_runs.sh -- James's cross-exchange idea, first look (xexlab.py): Binance vs Bybit vs Hyperliquid, daily:
#   x0  selftest
#   x1  fetch Bybit funding + daily klines and Hyperliquid funding + daily candles from their public APIs (no keys;
#       incremental; the first run takes a while: Hyperliquid allows about one funding call a second)
#   x2  run: how tightly the venues are tied, a cross-venue funding carry book, and whether Binance's crowd predicts
#       tomorrow's Binance-minus-other funding and price gap
# Log in ~/hma_data/xex/xex_all.txt, copied to ~/Downloads. Nothing sends orders.
#
#   systemd-inhibit --what=sleep:idle --why="xex runs" bash research/xex_runs.sh
set -u
R="$HOME/hma_data/xex"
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
run x0_selftest python research/xexlab.py selftest
run x1_fetch python research/xexlab.py fetch "${A[@]}"
run x2_run python research/xexlab.py run "${A[@]}"

{
  echo "XEX RUNS  $(date -u '+%Y-%m-%d %H:%M UTC')  git $(git rev-parse --short HEAD 2>/dev/null)"
  for f in "$R"/log_x*.txt; do
    [ -f "$f" ] || continue
    echo; echo "################ $(basename "$f" .txt)"; cat "$f"
  done
} > "$R/xex_all.txt"
cp "$R/xex_all.txt" "$HOME/Downloads/" && echo "done: xex_all.txt is in ~/Downloads ($(wc -c < "$R/xex_all.txt") bytes)"
