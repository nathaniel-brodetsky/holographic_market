#!/usr/bin/env bash
# stable2_runs.sh -- James's stablecoin outrights again, his way (Nov 2026): trading from January 2024 on; only his
# initial direction per pair (ARB Matrix 1.02), never reversed -- flat at the other extreme, then the ladder starts
# again; spot and, where Binance lists them, USD-M perpetuals (funding paid or received; maker fee 2 bp / 0 bp):
#   s0  selftest
#   s1  fetch the perpetuals' 1-minute klines and funding from Binance Vision (the spot data is already there)
#   s2  run spot and perps from 2024-01-01
# Log in ~/hma_data/stable/stable2_all.txt, copied to ~/Downloads. Nothing sends orders.
#
#   systemd-inhibit --what=sleep:idle --why="stable runs" bash research/stable2_runs.sh
set -u
R="$HOME/hma_data/stable"
mkdir -p "$R"
cd "$(dirname "$0")/.." || exit 1

run() {
  local name="$1"; shift
  echo "== $name: $*" | cut -c1-200
  local t0; t0=$(date +%s)
  "$@" > "$R/log_$name.txt" 2>&1
  echo "   exit $?, $(wc -l < "$R/log_$name.txt") lines, $(( $(date +%s) - t0 )) s"
}

run s0_selftest python research/stablelab.py selftest
run s1_fetch_perps python research/stablelab.py fetch --market perp --since 2023-11-01
run s2_run python research/stablelab.py run --market both --start 2024-01-01

{
  echo "STABLE RUNS 2  $(date -u '+%Y-%m-%d %H:%M UTC')  git $(git rev-parse --short HEAD 2>/dev/null)"
  for f in "$R"/log_s0_selftest.txt "$R"/log_s1_fetch_perps.txt "$R"/log_s2_run.txt; do
    [ -f "$f" ] || continue
    echo; echo "################ $(basename "$f" .txt)"; cat "$f"
  done
} > "$R/stable2_all.txt"
cp "$R/stable2_all.txt" "$HOME/Downloads/" && echo "done: stable2_all.txt is in ~/Downloads ($(wc -c < "$R/stable2_all.txt") bytes)"
