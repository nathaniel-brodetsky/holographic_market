#!/usr/bin/env bash
# usd1_fix.sh -- reservelab with BitGo's date format fixed: fetch the USD1 reports, rerun the reserve test
set -u
cd ~/holographic_market
OUT=~/Downloads/usd1_all.txt
{
  echo "USD1 FIX  $(date -u '+%Y-%m-%d %H:%M UTC')  git $(git rev-parse --short HEAD)"
  for step in "u0_selftest:python research/reservelab.py selftest" \
              "u1_fetch_usd1:python research/reservelab.py fetch-usd1" \
              "u2_run:python research/reservelab.py run"; do
    name=${step%%:*}; cmd=${step#*:}
    echo; echo "################ log_$name"
    t0=$(date +%s); $cmd 2>&1; rc=$?
    echo "   [$name exit $rc, $(( $(date +%s) - t0 )) s]"
    echo "== $name: exit $rc" >&2
  done
} > "$OUT"
echo "done: usd1_all.txt is in ~/Downloads ($(wc -c < "$OUT") bytes)"
