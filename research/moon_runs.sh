#!/usr/bin/env bash
# moon_runs.sh -- what 1000% a year would take (moonlab.py): portfolio A at volatility targets to 300% and scale
# limits 10 / 20 / 40x, no carry; impact with the capital growing from $0.1M / $1M / $10M; the growth hill; the odds
# of losing half / 80%; both splits:
#   m0  selftest;  m1  dev 2022-23, held out 2024-26;  m2  dev to 2024-06, held out from 2024-07
# Log in ~/hma_data/check/moon_all.txt, copied to ~/Downloads. Nothing sends orders.
#
#   systemd-inhibit --what=sleep:idle --why="moon runs" bash research/moon_runs.sh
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
run m0_selftest python research/moonlab.py selftest
run m1_split1 python research/moonlab.py run "${A[@]}" --out "$R/moon_split1"
run m2_split2 python research/moonlab.py run "${A[@]}" --dev-to 2024-06-30 --hold-from 2024-07-01 --out "$R/moon_split2"

{
  echo "MOON RUNS  $(date -u '+%Y-%m-%d %H:%M UTC')  git $(git rev-parse --short HEAD 2>/dev/null)"
  for f in "$R"/log_m*.txt; do
    [ -f "$f" ] || continue
    echo; echo "################ $(basename "$f" .txt)"; cat "$f"
  done
} > "$R/moon_all.txt"
cp "$R/moon_all.txt" "$HOME/Downloads/" && echo "done: moon_all.txt is in ~/Downloads ($(wc -c < "$R/moon_all.txt") bytes)"
