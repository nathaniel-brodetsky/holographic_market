#!/usr/bin/env bash
# reserve_runs.sh -- do stablecoin pairs move when reserve reports come out? (reservelab.py)
#   r0  selftest
#   r1  fetch-usd1: BitGo's monthly USD1 attestation PDFs and when each appeared (server time and PDF time)
#   r2  run: publication days against ordinary days on the Binance spot pairs (needs stablelab's data), from 2024
# Log in ~/hma_data/stable/reserve_all.txt, copied to ~/Downloads. Nothing sends orders.
#
#   bash research/reserve_runs.sh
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

run r0_selftest python research/reservelab.py selftest
run r1_fetch_usd1 python research/reservelab.py fetch-usd1
run r2_run python research/reservelab.py run

{
  echo "RESERVE RUNS  $(date -u '+%Y-%m-%d %H:%M UTC')  git $(git rev-parse --short HEAD 2>/dev/null)"
  for f in "$R"/log_r0_selftest.txt "$R"/log_r1_fetch_usd1.txt "$R"/log_r2_run.txt; do
    [ -f "$f" ] || continue
    echo; echo "################ $(basename "$f" .txt)"; cat "$f"
  done
} > "$R/reserve_all.txt"
cp "$R/reserve_all.txt" "$HOME/Downloads/" && echo "done: reserve_all.txt is in ~/Downloads ($(wc -c < "$R/reserve_all.txt") bytes)"
