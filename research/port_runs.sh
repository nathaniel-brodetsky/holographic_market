#!/usr/bin/env bash
# port_runs.sh -- the three books together (carry + trend + crowd), many settings, chosen without hindsight:
#   p0  selftest
#   p1  27 trend x 27 crowd x 6 mixes x 6 volatility targets x carry share and rate (~420k portfolios), chosen on
#       2022-23, read on 2024-26; walk-forward re-choice each quarter; bootstrap, real carry, double costs
#   p2  the same with the split moved: chosen on 2022-01 .. 2024-06, read on 2024-07 .. 2026-10
# Logs in ~/hma_data/port/log_<step>.txt, all of it in ~/hma_data/port/port_all.txt. Nothing sends orders.
#
#   systemd-inhibit --what=sleep:idle --why="port runs" bash research/port_runs.sh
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

run p0_selftest python research/portlab.py selftest
run p1_port python research/portlab.py run --data "$D" --strategy "$S" --out "$R/split_2024"
run p2_port_split2 python research/portlab.py run --data "$D" --strategy "$S" --dev-to 2024-06-30 \
    --hold-from 2024-07-01 --out "$R/split_2024h2"

{
  echo "PORT RUNS  $(date -u '+%Y-%m-%d %H:%M UTC')  git $(git rev-parse --short HEAD 2>/dev/null)"
  for f in "$R"/log_p*.txt; do
    [ -f "$f" ] || continue
    echo; echo "################ $(basename "$f" .txt)"; cat "$f"
  done
} > "$R/port_all.txt"
echo "done: $R/port_all.txt ($(wc -c < "$R/port_all.txt") bytes)"
