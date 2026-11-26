#!/usr/bin/env bash
# crisis_runs.sh -- the stablecoin crises up close (crisislab.py) and redemption economics again (redeemlab.py v2):
#   k0  selftests (crisislab, redeemlab)
#   k1  fetch Binance aggTrades for the episode days (Binance Vision, checksummed; a few hundred MB)
#   k2  fetch the same windows from Bybit, OKX, Coinbase, Kraken (public APIs; Kraken is slow: about 1 call a second)
#   k3  crisislab run: trades, venues, credit table, James's book with an issuer floor
#   k4  redeemlab run: pool keeping a reserve for stress, year by year, banks-shut share
# Log in ~/hma_data/stable/crisis_all.txt, copied to ~/Downloads. Nothing sends orders.
#
#   systemd-inhibit --what=sleep:idle --why="crisis runs" bash research/crisis_runs.sh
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

run k0_selftest_crisis python research/crisislab.py selftest
run k0_selftest_redeem python research/redeemlab.py selftest
run k1_fetch_trades python research/crisislab.py fetch-trades
run k2_fetch_venues python research/crisislab.py fetch-venues
run k3_crisis python research/crisislab.py run
run k4_redeem python research/redeemlab.py run

{
  echo "CRISIS RUNS  $(date -u '+%Y-%m-%d %H:%M UTC')  git $(git rev-parse --short HEAD 2>/dev/null)"
  for f in "$R"/log_k0_selftest_crisis.txt "$R"/log_k0_selftest_redeem.txt "$R"/log_k1_fetch_trades.txt \
           "$R"/log_k2_fetch_venues.txt "$R"/log_k3_crisis.txt "$R"/log_k4_redeem.txt; do
    [ -f "$f" ] || continue
    echo; echo "################ $(basename "$f" .txt)"; cat "$f"
  done
} > "$R/crisis_all.txt"
cp "$R/crisis_all.txt" "$HOME/Downloads/" && echo "done: crisis_all.txt is in ~/Downloads ($(wc -c < "$R/crisis_all.txt") bytes)"
