#!/usr/bin/env bash
# clock3_runs.sh -- the funding lead minute by minute: downloads the 1-minute klines of the coin-days around every
# print with deeply negative funding (Binance Vision, checksummed, ~1-2 GB the first time, nothing twice; into
# ~/hma_data/clock1m), then measures the jump at the print and the trade with real exits and market impact.
# Result: ~/hma_data/ideas/clock3.txt, copied to ~/Downloads. Nothing sends orders.
#
#   systemd-inhibit --what=sleep:idle --why="clock3" bash research/clock3_runs.sh
set -u
cd "$(dirname "$0")/.." || exit 1
I="$HOME/hma_data/ideas"
mkdir -p "$I"
python research/idealab.py selftest > "$I/log_i0_selftest.txt" 2>&1; echo "selftest exit $?"
python research/idealab.py clock3 --data "$HOME/projects/marketlab/binance-data" --strategy research/crowd_strategy.py \
    2>&1 | tee "$I/log_i9_clock3.txt" | grep -E "^ +[0-9]+/|1c\.|read the|FAILED"
cat "$I/log_i0_selftest.txt" "$I/log_i9_clock3.txt" > "$I/clock3.txt"
cp "$I/clock3.txt" "$HOME/Downloads/" && echo "done: clock3.txt is in ~/Downloads"
