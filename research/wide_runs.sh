#!/usr/bin/env bash
# wide_runs.sh -- the aim is 60-90% a year: more books, more coins, more risk, still chosen without hindsight:
#   w0  selftest
#   w1  six families (trend majors, trend alts, crowd top 50, crowd top 150, crowd 51-150, listing age), every subset
#       on equal risk, volatility 20-80%; chosen on 2022-23, read on 2024-26; leverage, gross and market impact by
#       capital ($0.25M-$10M)
#   w2  the same with the split moved: chosen on 2022-01 .. 2024-06, read on 2024-07 .. 2026-10
# Logs in ~/hma_data/port/log_<step>.txt, all of it in ~/hma_data/port/wide_all.txt. Nothing sends orders.
#
#   systemd-inhibit --what=sleep:idle --why="wide runs" bash research/wide_runs.sh
set -u
R="$HOME/hma_data/port"
mkdir -p "$R"
cd "$(dirname "$0")/.." || exit 1

run() {
  local name="$1"; shift
  echo "== $name: $*" | cut -c1-200
  local t0; t0=$(date +%s)
  "$@" > "$R/log_$name.txt" 2>&1
  echo "   exit $?, $(wc -l < "$R/log_$name.txt") lines, $(( $(date +%s) - t0 )) s"
}

D="$HOME/projects/marketlab/binance-data"
S="research/crowd_strategy.py"

run w0_selftest python research/portlab.py selftest
run w1_wide python research/portlab.py wide --data "$D" --strategy "$S" --out "$R/wide_2024"
run w2_wide_split2 python research/portlab.py wide --data "$D" --strategy "$S" --dev-to 2024-06-30 \
    --hold-from 2024-07-01 --out "$R/wide_2024h2"

{
  echo "WIDE RUNS  $(date -u '+%Y-%m-%d %H:%M UTC')  git $(git rev-parse --short HEAD 2>/dev/null)"
  for f in "$R"/log_w*.txt; do
    [ -f "$f" ] || continue
    echo; echo "################ $(basename "$f" .txt)"; cat "$f"
  done
} > "$R/wide_all.txt"
echo "done: $R/wide_all.txt ($(wc -c < "$R/wide_all.txt") bytes)"
