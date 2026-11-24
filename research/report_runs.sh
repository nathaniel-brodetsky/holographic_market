#!/usr/bin/env bash
# report_runs.sh -- every number in the report, recomputed from the data on disk with one fixed configuration.
# Tables (csv) go to ~/hma_data/report/<step>/, what each step printed to ~/hma_data/report/log_<step>.txt, and all of
# it, in order, to ~/hma_data/report/report_all.txt. Nothing here sends orders.
#
#   bash research/report_runs.sh              # everything (the spot download takes a while the first time)
#   SKIP_DOWNLOAD=1 bash research/report_runs.sh
set -u
R="$HOME/hma_data/report"
mkdir -p "$R"
cd "$(dirname "$0")/.." || exit 1

run() {                                   # run NAME command...: print the step, keep its output in log_NAME.txt
  local name="$1"; shift
  echo "== $name: $*" | cut -c1-200
  "$@" > "$R/log_$name.txt" 2>&1
  echo "   exit $?, $(wc -l < "$R/log_$name.txt") lines"
}

MAJ="BTC,ETH,SOL,XRP,DOGE,BNB,ADA,LINK,AVAX,LTC,BCH,TRX,DOT"
NOT_BTC_MAJ="ETH,SOL,XRP,DOGE,BNB,ADA,LINK,AVAX,LTC,BCH,TRX,DOT"
E="brk:5,10,20,40;ema:10,20,40,80"

# ── 0. the code checks itself ───────────────────────────────────────────────────────────────────────────────────
run selftest_carry python research/carryrisk.py selftest
run selftest_trend python research/trendlab.py selftest
run selftest_maker python research/makerlab.py selftest

# ── 1. spot closes for 2017-2019, before perps existed (only spot is fetched: the perp files on disk are kept) ──
if [ -z "${SKIP_DOWNLOAD:-}" ]; then
  run download_spot python research/fundspread.py download --data "$HOME/hma_data/trend" --since 2017-01-01 \
      --venues binance --spot --skip-existing --symbols "$MAJ"
fi

# ── 2. carry: short Hyperliquid, long Binance, the final configuration ──────────────────────────────────────────
#    rotation 90 d lookback / 30 d hold, filled best first, 10% of open interest at most, measured impact Y 0.03
#    (and 0.06 as a margin), hourly rebalancing with an emergency top-up, collateral yield 2% on HL / 4% on Binance
C="--lagger hlx --leader binance --wick-pct 3 --cost-bp 3.5 --focus-rebalance-h 1 --focus-delay-h 0 --focus-trigger 3"
Y="--collateral-yield 2,4 --collateral-ratio 1,0.95"
F="--rotate 90,30,1 --weights fill --max-oi 0.1 --universe $HOME/hma_data/carryrisk/universe_hl.csv"
run carry_hl_small python research/carryrisk.py margin $C $Y $F --impact 0.03,0.06 --max-weight 0.05 \
    --fill-days 0.1,0.25 --lev 4,5 --capital-musd 0.5,1,2,5,10,20 --out "$R/carry_hl_small"
run carry_hl_big python research/carryrisk.py margin $C $Y $F --impact 0.03,0.06 --max-weight 0.15 \
    --fill-days 0.25 --lev 4,5 --capital-musd 20,50,100,200 --out "$R/carry_hl_big"
run carry_hl_noyield python research/carryrisk.py margin $C $F --impact 0,0.03 --max-weight 0.05 \
    --fill-days 0.25 --lev 4,5 --capital-musd 1,5 --out "$R/carry_hl_noyield"
run carry_hl_pooled python research/carryrisk.py margin $C $Y $F --impact 0.03 --cross --max-weight 0.05 \
    --fill-days 0.25 --lev 6,8,10 --capital-musd 1,5 --out "$R/carry_hl_pooled"
run carry_hl_stress python research/carryrisk.py stress --lagger hlx --leader binance --lev 4,5 --out "$R/carry_hl_stress"
#    HTX before Hyperliquid's history: its own small book (no impact model there: its volumes are in contracts)
run carry_htx python research/carryrisk.py margin --lagger htx --leader binance --wick-pct 3 --cost-bp 3.5 \
    --focus-rebalance-h 1 --focus-delay-h 0 --focus-trigger 3 --collateral-yield 0,4 --collateral-ratio 1,0.95 \
    --impact 0 --rotate 30,7,0.25,0.6 --lev 4 --capital-musd 1 --out "$R/carry_htx"

# ── 3. trend: the frozen book (brk 5-40 d + ema 10-80 d, half-size shorts, BTC regime, weekly trades) ──────────────
T="--data $HOME/hma_data/trend/binance --fast-span 20 --modes ls50 --regime --rebal-days 7"
run trend_majors python research/trendlab.py backtest $T --ensemble "$E" --universe majors --vol-targets 20,30,40 \
    --out "$R/trend_majors"
run trend_majors_cost10 python research/trendlab.py backtest $T --ensemble "$E" --universe majors --vol-targets 30 \
    --cost-bp 10 --out "$R/trend_majors_cost10"
run trend_alts python research/trendlab.py backtest $T --ensemble "$E" --universe all --exclude "$NOT_BTC_MAJ" \
    --vol-targets 30 --out "$R/trend_alts"
run trend_spot_2017_2019 python research/trendlab.py backtest $T --ensemble "$E" --file-kind spot --symbols "$MAJ" \
    --until 2019-12-31 --min-days 180 --vol-targets 20,30,40 --out "$R/trend_spot_2017_2019"
run trend_spot_all python research/trendlab.py backtest $T --ensemble "$E" --file-kind spot --symbols "$MAJ" \
    --min-days 180 --vol-targets 30 --out "$R/trend_spot_all"
run trend_search python research/trendlab.py search --data "$HOME/hma_data/trend/binance" --universe majors \
    --vol-targets 30 --fast-span 20 --out "$R/trend_search"

# ── 4. the two books together, on the real carry history (HTX, then Hyperliquid) ─────────────────────────────────
CF="$R/carry_htx/margin_curve_equity.csv,$R/carry_hl_small/margin_curve_equity.csv"
CC="lev4_Y0_cap1,lev5_Y0.03_cap5"
run blend_real python research/trendlab.py blend $T --ensemble "$E" --universe majors --carry-file "$CF" \
    --carry-col "$CC" --vol-targets 20,30,40 --out "$R/blend_real"
run blend_full python research/trendlab.py blend $T --ensemble "$E" --universe majors --carry-file "$CF" \
    --carry-col "$CC" --carry-fill 10 --vol-targets 20,30,40 --out "$R/blend_full"
run stress_combined python research/trendlab.py stress $T --ensemble "$E" --universe majors --carry-file "$CF" \
    --carry-col "$CC" --carry-fill 10 --vol-targets 40 --shares 0.5,0.6,0.7,0.8 --carry-lev 5 --out "$R/stress"

# ── 5. earlier measurements the report quotes (kept as they were run) ─────────────────────────────────────────
for f in mk_fills_imb mk_impact mk_impact_local rotate_venues curve_fastops curve_cross_fixed curve_collateral \
         curve_sharpe_big curve_sharpe_small curve_room; do
  [ -f "$HOME/hma_data/$f.txt" ] && cp "$HOME/hma_data/$f.txt" "$R/earlier_$f.txt"
done

# ── 6. one file with everything, in order ─────────────────────────────────────────────────────────────────────
{
  echo "REPORT RUNS  $(date -u '+%Y-%m-%d %H:%M UTC')  git $(git rev-parse --short HEAD 2>/dev/null)"
  for f in "$R"/log_*.txt "$R"/earlier_*.txt; do
    [ -f "$f" ] || continue
    echo; echo "################ $(basename "$f" .txt)"; cat "$f"
  done
} > "$R/report_all.txt"
echo "done: $R/report_all.txt ($(wc -c < "$R/report_all.txt") bytes)"
