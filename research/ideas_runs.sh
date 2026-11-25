#!/usr/bin/env bash
# ideas_runs.sh -- five ideas from physics and mathematics (idealab.py), each step on its own:
#   i0 selftest; i1 csd (critical slowing down before squeezes); i2 flush (liquidation cascades); i3 diffusion
#   (variance ratio); i4 rmt (random matrices, Avellaneda-Lee; market coupling); i5 kelly (growth and ruin odds, with
#   portlab wide's series); i6 clock (funding settlement hours; reads the hourly klines of ~300 coins once, then cached)
# Logs in ~/hma_data/ideas/log_<step>.txt, all of it in ~/hma_data/ideas/ideas_all.txt. Nothing sends orders.
#
#   systemd-inhibit --what=sleep:idle --why="idea runs" bash research/ideas_runs.sh
set -u
R="$HOME/hma_data/ideas"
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
run i0_selftest python research/idealab.py selftest
run i1_csd python research/idealab.py csd "${A[@]}"
run i2_flush python research/idealab.py flush "${A[@]}"
run i3_diffusion python research/idealab.py diffusion "${A[@]}"
run i4_rmt python research/idealab.py rmt "${A[@]}"
run i5_kelly python research/idealab.py kelly "${A[@]}"
run i6_clock python research/idealab.py clock "${A[@]}"

{
  echo "IDEA RUNS  $(date -u '+%Y-%m-%d %H:%M UTC')  git $(git rev-parse --short HEAD 2>/dev/null)"
  for f in "$R"/log_i*.txt; do
    [ -f "$f" ] || continue
    echo; echo "################ $(basename "$f" .txt)"; cat "$f"
  done
} > "$R/ideas_all.txt"
echo "done: $R/ideas_all.txt ($(wc -c < "$R/ideas_all.txt") bytes)"
