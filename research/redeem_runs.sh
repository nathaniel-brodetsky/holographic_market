#!/usr/bin/env bash
# redeem_runs.sh -- redeemlab: buy below par and redeem with the issuer at $1, or mint at $1 and sell above par,
# on the stablecoin minute data already on disk (2021-2026).
#   q0  selftest
#   q1  run (hurdle 10 bp, 10% of each minute's volume)
#   q2  run, stricter: hurdle 25 bp, 5% of each minute's volume, 6 h to withdraw
# Log in ~/hma_data/stable/redeem_all.txt, copied to ~/Downloads. Nothing sends orders.
#
#   bash research/redeem_runs.sh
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

run q0_selftest python research/redeemlab.py selftest
run q1_run python research/redeemlab.py run
run q2_strict python research/redeemlab.py run --hurdle 25 --take 0.05 --delay-h 6

{
  echo "REDEEM RUNS  $(date -u '+%Y-%m-%d %H:%M UTC')  git $(git rev-parse --short HEAD 2>/dev/null)"
  for f in "$R"/log_q0_selftest.txt "$R"/log_q1_run.txt "$R"/log_q2_strict.txt; do
    [ -f "$f" ] || continue
    echo; echo "################ $(basename "$f" .txt)"; cat "$f"
  done
} > "$R/redeem_all.txt"
cp "$R/redeem_all.txt" "$HOME/Downloads/" && echo "done: redeem_all.txt is in ~/Downloads ($(wc -c < "$R/redeem_all.txt") bytes)"
