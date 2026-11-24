#!/usr/bin/env bash
# report_trend.sh -- the trend half of the report again, with the trading weekday taken out of the result.
# Weekly trading used to count "every 7th day" from the first row of the data, so the perp book (data from 2020-01-01)
# and the spot book (from 2017-08-17) traded on different weekdays. This run: (1) compares perp and spot prices coin by
# coin and the book on each at every weekday; (2) reruns every trend result as 7 tranches (one sub-book per weekday,
# each on 1/7 of the capital), which does not depend on the weekday; (3) the blends, including a constant carry.
# Logs to ~/hma_data/report/log_<step>.txt, all of it to ~/hma_data/report/report_trend.txt. Nothing here sends orders.
#
#   bash research/report_trend.sh          (needs report_runs.sh to have run: it uses the carry equity files)
set -u
R="$HOME/hma_data/report"
mkdir -p "$R"
cd "$(dirname "$0")/.." || exit 1

run() {
  local name="$1"; shift
  echo "== $name: $*" | cut -c1-200
  "$@" > "$R/log_$name.txt" 2>&1
  echo "   exit $?, $(wc -l < "$R/log_$name.txt") lines"
}

MAJ="BTC,ETH,SOL,XRP,DOGE,BNB,ADA,LINK,AVAX,LTC,BCH,TRX,DOT"
NOT_BTC_MAJ="ETH,SOL,XRP,DOGE,BNB,ADA,LINK,AVAX,LTC,BCH,TRX,DOT"
E="brk:5,10,20,40;ema:10,20,40,80"
D="$HOME/hma_data/trend/binance"
T="--data $D --fast-span 20 --modes ls50 --regime --rebal-days 7 --rebal-phase all"

run t2_selftest python research/trendlab.py selftest

# 1. same coins, same days: perp prices against spot prices, and the book at every weekday (2020 on)
run t2_compare python research/trendlab.py compare --data "$D" --fast-span 20 --modes ls50 --regime --rebal-days 7 \
    --ensemble "$E" --symbols "$MAJ" --since 2020-01-01 --vol-targets 30 --out "$R/t2_compare"

# 2. every trend result as 7 tranches
run t2_trend_majors python research/trendlab.py backtest $T --ensemble "$E" --universe majors --vol-targets 20,30,40 \
    --out "$R/t2_trend_majors"
run t2_trend_majors_cost10 python research/trendlab.py backtest $T --ensemble "$E" --universe majors --vol-targets 30 \
    --cost-bp 10 --out "$R/t2_trend_majors_cost10"
run t2_trend_alts python research/trendlab.py backtest $T --ensemble "$E" --universe all --exclude "$NOT_BTC_MAJ" \
    --vol-targets 30 --out "$R/t2_trend_alts"
run t2_trend_spot_2017_2019 python research/trendlab.py backtest $T --ensemble "$E" --file-kind spot --symbols "$MAJ" \
    --until 2019-12-31 --min-days 180 --vol-targets 20,30,40 --out "$R/t2_trend_spot_2017_2019"
run t2_trend_spot_all python research/trendlab.py backtest $T --ensemble "$E" --file-kind spot --symbols "$MAJ" \
    --min-days 180 --vol-targets 30 --out "$R/t2_trend_spot_all"
run t2_trend_search python research/trendlab.py search --data "$D" --universe majors --vol-targets 30 --fast-span 20 \
    --rebal-phase all --out "$R/t2_trend_search"

# 3. the blends: the real carry stitch (HTX, then Hyperliquid), Hyperliquid alone, and constant carry at 12% and 8%
CF="$R/carry_htx/margin_curve_equity.csv,$R/carry_hl_small/margin_curve_equity.csv"
CC="lev4_Y0_cap1,lev5_Y0.03_cap5"
run t2_blend_real python research/trendlab.py blend $T --ensemble "$E" --universe majors --carry-file "$CF" \
    --carry-col "$CC" --vol-targets 20,30,40 --out "$R/t2_blend_real"
run t2_blend_full python research/trendlab.py blend $T --ensemble "$E" --universe majors --carry-file "$CF" \
    --carry-col "$CC" --carry-fill 10 --vol-targets 20,30,40 --out "$R/t2_blend_full"
run t2_blend_hl python research/trendlab.py blend $T --ensemble "$E" --universe majors \
    --carry-file "$R/carry_hl_small/margin_curve_equity.csv" --carry-col lev5_Y0.03_cap5 --vol-targets 20,30,40 \
    --out "$R/t2_blend_hl"
run t2_blend_const12 python research/trendlab.py blend $T --ensemble "$E" --universe majors --carry-const 12 \
    --vol-targets 20,30,40 --out "$R/t2_blend_const12"
run t2_blend_const8 python research/trendlab.py blend $T --ensemble "$E" --universe majors --carry-const 8 \
    --vol-targets 20,30,40 --out "$R/t2_blend_const8"
run t2_stress python research/trendlab.py stress $T --ensemble "$E" --universe majors --carry-file "$CF" \
    --carry-col "$CC" --carry-fill 10 --vol-targets 40 --shares 0.5,0.6,0.7,0.8 --carry-lev 5 --out "$R/t2_stress"

{
  echo "REPORT TREND  $(date -u '+%Y-%m-%d %H:%M UTC')  git $(git rev-parse --short HEAD 2>/dev/null)"
  for f in "$R"/log_t2_*.txt; do
    [ -f "$f" ] || continue
    echo; echo "################ $(basename "$f" .txt)"; cat "$f"
  done
} > "$R/report_trend.txt"
echo "done: $R/report_trend.txt ($(wc -c < "$R/report_trend.txt") bytes)"
