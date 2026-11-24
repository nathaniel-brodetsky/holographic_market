#!/usr/bin/env bash
# night_runs.sh -- many hypotheses in one run, each step on its own (one failing does not stop the rest):
#   n1  ~30 cross-sectional signals on Binance perps through the crowd book's rule, direction fixed on 2022-23,
#       read on 2024-26, each in a 3 x 3 neighbourhood; survivors' correlations; up/down and funding regimes
#   n2  the trend book trading every 3 days in tranches (the search's pick) next to the weekly one
#   n3  long a staking token, short its coin (WBETH, BNSOL, JitoSOL ... wherever listed), with perp funding
#   n4  one coin in several stablecoins on Binance spot (James's matrix, the first cut)
# Logs in ~/hma_data/night/log_<step>.txt, all of it in ~/hma_data/night/night_all.txt. Nothing sends orders.
#
#   systemd-inhibit --what=sleep:idle --why="night runs" bash research/night_runs.sh
set -u
R="$HOME/hma_data/night"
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

run n0_selftest_crowd python research/crowdlab.py selftest --strategy "$S"
run n0_selftest_night python research/nightlab.py selftest
run n1_factors python research/nightlab.py factors --data "$D" --strategy "$S" --to 2026-10-31
run n2_trend_3day python research/trendlab.py backtest --data "$HOME/hma_data/trend/binance" --fast-span 20 \
    --modes ls50 --regime --rebal-days 3 --rebal-phase all --ensemble "brk:5,10,20,40;ema:10,20,40,80" \
    --universe majors --vol-targets 20,30,40 --out "$R/trend_3day"
run n3_lst python research/nightlab.py lst
run n4_stables python research/nightlab.py stables --days 30

{
  echo "NIGHT RUNS  $(date -u '+%Y-%m-%d %H:%M UTC')  git $(git rev-parse --short HEAD 2>/dev/null)"
  for f in "$R"/log_n*.txt; do
    [ -f "$f" ] || continue
    echo; echo "################ $(basename "$f" .txt)"; cat "$f"
  done
} > "$R/night_all.txt"
echo "done: $R/night_all.txt ($(wc -c < "$R/night_all.txt") bytes)"
