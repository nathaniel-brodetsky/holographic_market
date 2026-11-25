#!/usr/bin/env bash
# widedata_runs.sh -- download the long/short metrics the wide crowd books need, then rerun the wide runs:
#   m1  the (coin, day) pairs of the 150 most traded coins each day (30-day volume to that day: no look ahead)
#       that the folder does not have yet
#   m2  marketlab's fetch_metrics.py downloads them (checksummed; running it again fetches nothing twice)
#   m3  the crowd panel cache is set aside (kept as .top50) so the next run reads the new files into it
#   then wide_runs.sh: crowd top 150 and crowd 51-150 come back in once the data covers them
# Logs in ~/hma_data/port/log_m*.txt; the result in ~/hma_data/port/wide_all.txt. Nothing sends orders.
#
#   systemd-inhibit --what=sleep:idle --why="metrics download" bash research/widedata_runs.sh
set -u
R="$HOME/hma_data/port"
mkdir -p "$R"
cd "$(dirname "$0")/.." || exit 1
D="$HOME/projects/marketlab/binance-data"
S="research/crowd_strategy.py"
F="$HOME/projects/marketlab/scripts/fetch_metrics.py"
C="$HOME/hma_data/crowd/crowd_panel_2022-01-01_2026-10-31_h1.npz"

echo "== m1 days file"
python research/portlab.py metrics-days --data "$D" --strategy "$S" --out-file "$R/metrics_days_top150.csv" \
    2>&1 | tee "$R/log_m1_days.txt"

echo "== m2 download (progress every 2000 files)"
t0=$(date +%s)
python "$F" --days-file "$R/metrics_days_top150.csv" --out "$D" --jobs 16 2>&1 | tee "$R/log_m2_fetch.txt"
echo "   $(( $(date +%s) - t0 )) s"

echo "== m3 panel cache set aside"
[ -f "$C" ] && mv "$C" "$C.top50" && echo "   $C -> .top50"

bash research/wide_runs.sh
