#!/usr/bin/env bash
# deep_runs.sh -- stablecoins wider and deeper (stabledeep.py): rules chosen on 2021-2023, run untouched on 2024-2026.
#   d0  selftest
#   d1  fetch the 2021-2023 stablecoin pairs (BUSD, TUSD, USDP/PAX, UST, DAI, FDUSD ...), Binance spot 1-minute
#   d2  fetch USDC- and USDT-margined perpetuals (BTC ETH SOL BNB XRP DOGE), 5-minute klines and funding
#   d3  run: spot ladders (side rule, spread-scaled ladders), deep buyer, perp spread
# Log in ~/hma_data/stable/deep_all.txt, copied to ~/Downloads. Nothing sends orders.
#
#   systemd-inhibit --what=sleep:idle --why="stable runs" bash research/deep_runs.sh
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

run d0_selftest python research/stabledeep.py selftest
run d1_fetch_spot python research/stablelab.py fetch --only "USDCUSDT,BUSDUSDT,TUSDUSDT,USDPUSDT,PAXUSDT,USDCBUSD,TUSDBUSD,USDPBUSD,PAXBUSD,USTUSDT,USTBUSD,DAIUSDT,DAIBUSD,USDTDAI,BUSDDAI,FDUSDUSDT,FDUSDBUSD" --since 2020-12-01 --to 2023-12-31
run d2_fetch_perps python research/stabledeep.py fetch-perps
run d3_run python research/stabledeep.py run

{
  echo "DEEP RUNS  $(date -u '+%Y-%m-%d %H:%M UTC')  git $(git rev-parse --short HEAD 2>/dev/null)"
  for f in "$R"/log_d0_selftest.txt "$R"/log_d1_fetch_spot.txt "$R"/log_d2_fetch_perps.txt "$R"/log_d3_run.txt; do
    [ -f "$f" ] || continue
    echo; echo "################ $(basename "$f" .txt)"; cat "$f"
  done
} > "$R/deep_all.txt"
cp "$R/deep_all.txt" "$HOME/Downloads/" && echo "done: deep_all.txt is in ~/Downloads ($(wc -c < "$R/deep_all.txt") bytes)"
