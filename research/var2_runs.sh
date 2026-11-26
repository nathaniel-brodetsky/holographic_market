#!/usr/bin/env bash
# var2_runs.sh -- stablevar again with stops on the minute's close (one book keeps the stop on any print, to show
# the one-minute spikes it sells into) and James's book with FDUSD/USDT short. The data is already on disk.
#   w0  selftest
#   w1  run from 2024-01-01
# Log in ~/hma_data/stable/var2_all.txt, copied to ~/Downloads. Nothing sends orders.
#
#   bash research/var2_runs.sh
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

run w0_selftest python research/stablevar.py selftest
run w1_run python research/stablevar.py run --start 2024-01-01

{
  echo "VAR2 RUNS  $(date -u '+%Y-%m-%d %H:%M UTC')  git $(git rev-parse --short HEAD 2>/dev/null)"
  for f in "$R"/log_w0_selftest.txt "$R"/log_w1_run.txt; do
    [ -f "$f" ] || continue
    echo; echo "################ $(basename "$f" .txt)"; cat "$f"
  done
} > "$R/var2_all.txt"
cp "$R/var2_all.txt" "$HOME/Downloads/" && echo "done: var2_all.txt is in ~/Downloads ($(wc -c < "$R/var2_all.txt") bytes)"
