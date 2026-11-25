#!/usr/bin/env bash
# flow_runs.sh -- the order-flow vein dug wide (flowlab.py), each step on its own:
#   f0  selftest
#   f1  flow: 15 order-flow signals x top 50 / 100 / 200 x 4 holds x 2 widths (360 books); chosen on 2022-23, read on
#       2024-26 (the first run reads the 1h klines' flow columns of ~300 coins once, then it is cached)
#   f2  port: the portfolio with flow top 100 and top 200 added to the six wide families, plain and with the crowd
#       regime-cut; the price of 100 / 150 / 200 / 300% a year; leverage, gross, market impact at $0.25-10M
#   f3  port with the split moved: chosen on 2022-01 .. 2024-06, read on 2024-07 .. 2026-10
#   f4  flow with the split moved
# Logs in ~/hma_data/flow/log_<step>.txt, all of it in ~/hma_data/flow/flow_all.txt, copied to ~/Downloads.
# Nothing sends orders.
#
#   systemd-inhibit --what=sleep:idle --why="flow runs" bash research/flow_runs.sh
set -u
R="$HOME/hma_data/flow"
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
S2=(--dev-to 2024-06-30 --hold-from 2024-07-01)

run f0_selftest python research/flowlab.py selftest
run f1_flow python research/flowlab.py flow "${A[@]}" --out "$R/split1"
run f2_port python research/flowlab.py port "${A[@]}" --out "$R/split1"
run f3_port_split2 python research/flowlab.py port "${A[@]}" "${S2[@]}" --out "$R/split2"
run f4_flow_split2 python research/flowlab.py flow "${A[@]}" "${S2[@]}" --out "$R/split2"

{
  echo "FLOW RUNS  $(date -u '+%Y-%m-%d %H:%M UTC')  git $(git rev-parse --short HEAD 2>/dev/null)"
  for f in "$R"/log_f*.txt; do
    [ -f "$f" ] || continue
    echo; echo "################ $(basename "$f" .txt)"; cat "$f"
  done
} > "$R/flow_all.txt"
cp "$R/flow_all.txt" "$HOME/Downloads/" && echo "done: flow_all.txt is in ~/Downloads ($(wc -c < "$R/flow_all.txt") bytes)"
