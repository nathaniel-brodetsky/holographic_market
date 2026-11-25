#!/usr/bin/env bash
# coin_runs.sh -- one coin's weight in the whole portfolio (coinlab.py): portfolio A rebuilt coin by coin; the net
# position per coin with every book together, the worst coin-days, and limits per coin (5 / 10 / 20% of capital, on
# every coin or only outside the 20 most traded), both splits:
#   k0  selftest
#   k1  dev 2022-23, held out 2024-26
#   k2  dev to 2024-06, held out from 2024-07
# Log in ~/hma_data/check/coin_all.txt, copied to ~/Downloads. Nothing sends orders.
#
#   systemd-inhibit --what=sleep:idle --why="coin runs" bash research/coin_runs.sh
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
run k0_selftest python research/coinlab.py selftest
run k1_split1 python research/coinlab.py run "${A[@]}" --out "$R/coin_split1"
run k2_split2 python research/coinlab.py run "${A[@]}" --dev-to 2024-06-30 --hold-from 2024-07-01 --out "$R/coin_split2"

{
  echo "COIN RUNS  $(date -u '+%Y-%m-%d %H:%M UTC')  git $(git rev-parse --short HEAD 2>/dev/null)"
  for f in "$R"/log_k*.txt; do
    [ -f "$f" ] || continue
    echo; echo "################ $(basename "$f" .txt)"; cat "$f"
  done
} > "$R/coin_all.txt"
cp "$R/coin_all.txt" "$HOME/Downloads/" && echo "done: coin_all.txt is in ~/Downloads ($(wc -c < "$R/coin_all.txt") bytes)"
