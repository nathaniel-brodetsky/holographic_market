#!/usr/bin/env bash
# leads_runs.sh -- the two leads of the idea runs on their own, and James's stablecoin books again with the fixes:
#   i7 clock2  coins with deeply negative funding into the settlement (selected on the previous print), hedged
#   i8 flush2  following a short squeeze that flushed open interest, 3-14 days
#   s3 stable  ladder steps of 1 bp (James's 0.0001) on every pair, each new ladder sized to the equity at its start,
#              pessimistic fills one side a minute, the thin pairs flagged (no new download)
# Results: ~/hma_data/ideas/leads.txt and ~/hma_data/stable/stable_all.txt. Nothing sends orders.
#
#   systemd-inhibit --what=sleep:idle --why="lead runs" bash research/leads_runs.sh
set -u
cd "$(dirname "$0")/.." || exit 1
I="$HOME/hma_data/ideas"
S="$HOME/hma_data/stable"
mkdir -p "$I" "$S"
A=(--data "$HOME/projects/marketlab/binance-data" --strategy research/crowd_strategy.py)

run() {
  local log="$1"; shift
  echo "== $(basename "$log" .txt): $*" | cut -c1-160
  local t0; t0=$(date +%s)
  "$@" > "$log" 2>&1
  echo "   exit $?, $(wc -l < "$log") lines, $(( $(date +%s) - t0 )) s"
}

run "$I/log_i0_selftest.txt" python research/idealab.py selftest
run "$I/log_i7_clock2.txt" python research/idealab.py clock2 "${A[@]}"
run "$I/log_i8_flush2.txt" python research/idealab.py flush2 "${A[@]}"
cat "$I/log_i0_selftest.txt" "$I/log_i7_clock2.txt" "$I/log_i8_flush2.txt" > "$I/leads.txt"

run "$S/log_s0_selftest.txt" python research/stablelab.py selftest
run "$S/log_s2_run.txt" python research/stablelab.py run
cat "$S/log_s0_selftest.txt" "$S/log_s2_run.txt" > "$S/stable_all.txt"

cp "$I/leads.txt" "$S/stable_all.txt" "$HOME/Downloads/" && echo "done: leads.txt and stable_all.txt are in ~/Downloads"
