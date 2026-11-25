#!/usr/bin/env bash
# ideas2_runs.sh -- the second round of ideas (idealab2.py), each step on its own:
#   j0 selftest; j1 hmm (hidden regimes, a dynamic Kelly cut); j2 gauge (USDC/USDT and FDUSD/USDT as a pressure
#   gauge); j3 flow (taker imbalance, trade size; reads the 1h klines' flow columns once, then cached); j4 hours
#   (hour-of-day and weekday); j5 lag (BTC -> alts, hourly)
# Result: ~/hma_data/ideas/ideas2.txt, copied to ~/Downloads. Nothing sends orders.
#
#   systemd-inhibit --what=sleep:idle --why="ideas2" bash research/ideas2_runs.sh
set -u
cd "$(dirname "$0")/.." || exit 1
I="$HOME/hma_data/ideas"
mkdir -p "$I"
A=(--data "$HOME/projects/marketlab/binance-data" --strategy research/crowd_strategy.py)

run() {
  local name="$1"; shift
  echo "== $name: $*" | cut -c1-160
  local t0; t0=$(date +%s)
  "$@" > "$I/log_$name.txt" 2>&1
  echo "   exit $?, $(wc -l < "$I/log_$name.txt") lines, $(( $(date +%s) - t0 )) s"
}

run j0_selftest python research/idealab2.py selftest
run j1_hmm python research/idealab2.py hmm "${A[@]}"
run j2_gauge python research/idealab2.py gauge "${A[@]}"
run j3_flow python research/idealab2.py flow "${A[@]}"
run j4_hours python research/idealab2.py hours "${A[@]}"
run j5_lag python research/idealab2.py lag "${A[@]}"
for f in "$I"/log_j*.txt; do echo; echo "################ $(basename "$f" .txt)"; cat "$f"; done > "$I/ideas2.txt"
cp "$I/ideas2.txt" "$HOME/Downloads/" && echo "done: ideas2.txt is in ~/Downloads"
