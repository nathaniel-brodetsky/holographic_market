#!/usr/bin/env bash
# var_runs.sh -- James's stablecoin book, other ways to run it (stablevar.py): stops, a BTC pause, ladder shapes,
# anchors, both sides; the portfolio marked minute by minute; his matrix against a monthly pick; borrow break-even;
# capacity; three-way gaps; every other stablecoin pair Binance lists.
#   v0  selftest
#   v1  discover: which stablecoin-stablecoin pairs Binance Vision has (a minute or two of HEAD requests)
#   v2  fetch BTCUSDT and the new pairs, 1-minute klines from 2023-11 (stablelab's fetch, checksummed)
#   v3  run from 2024-01-01
# Log in ~/hma_data/stable/var_all.txt, copied to ~/Downloads. Nothing sends orders.
#
#   systemd-inhibit --what=sleep:idle --why="stable runs" bash research/var_runs.sh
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

run v0_selftest python research/stablevar.py selftest
run v1_discover python research/stablevar.py discover
NEW=$(cat "$R/discovered.txt" 2>/dev/null | tr -d '[:space:]')
run v2_fetch python research/stablelab.py fetch --only "BTCUSDT${NEW:+,$NEW}" --since 2023-11-01
run v3_run python research/stablevar.py run --start 2024-01-01

{
  echo "VAR RUNS  $(date -u '+%Y-%m-%d %H:%M UTC')  git $(git rev-parse --short HEAD 2>/dev/null)"
  for f in "$R"/log_v0_selftest.txt "$R"/log_v1_discover.txt "$R"/log_v2_fetch.txt "$R"/log_v3_run.txt; do
    [ -f "$f" ] || continue
    echo; echo "################ $(basename "$f" .txt)"; cat "$f"
  done
} > "$R/var_all.txt"
cp "$R/var_all.txt" "$HOME/Downloads/" && echo "done: var_all.txt is in ~/Downloads ($(wc -c < "$R/var_all.txt") bytes)"
