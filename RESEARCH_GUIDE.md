# HMA V3 — research guide: where things are and how to test them

For anyone (person or AI) re-running the HMA research under other conditions.
The math and the limits are in the doc "HMA V3 — математика и границы применимости";
this file is the practical side: layout, data, commands, what to look at.

Step-by-step run and test instructions: `TESTING.md`.

**Ground rules**
- Nothing here sends orders. All runs are backtests on historical tick data (Tardis.dev).
- Report results from the *combined* rows, the per-day table and the out-of-sample split —
  never from the single best pair/cell (with dozens of cells one always looks good by chance).
- Always run with `--clock exchange --max-age-ms 300 --book-ticker binance-futures`
  (clean data). Without them stale quotes create fake edge (01.09 13:06: +13.9 bps raw vs −0.4 clean).

## 1. Layout

| Path | What it is |
| --- | --- |
| `research/xvenue_maker.py` | **Main model.** Maker quote on Q + taker hedge on H (SPARK-style). Numba kernel `run_maker`, queue model, latency, depth cost, fees, per-day stats. |
| `research/xvenue_arb.py` | Older taker–taker model (both legs market orders). Baseline: shows *no* edge. Also holds `TAKER_BPS` and `ewma_causal`. |
| `research/maker_tstat.py` | Event-level t-statistics (overall, in-sample, out-of-sample) from `maker_trips.csv`. |
| `research/maker_concurrency.py` | Peak open notional per venue and margin at a leverage, from `maker_trips.csv`. |
| `research/xvenue_capacity.py` | Older capacity study (taker model). |
| `infra/tardis_free_days.py` | Data downloader (free first-of-month days; other days need `TARDIS_API_KEY`). |
| `tests/test_maker.py` | Unit checks of the maker kernel (queue, latency, trade-through, volume fills). Must print `MAKER OK`. |
| `tests/test_parity.py` | Console engine == `xvenue_arb.py`, trade for trade. |
| `tests/test_bridge.py` | Shared-memory bridge contract to SPARK. |
| `hma_console/` | Replay TUI, live shadow mode, investor demo (`python -m hma_console --help`). Taker–taker logic. |
| `bridge/` | C++ side of the SPARK signal bridge (`SPEC.md`, `hma_signal.h`). |
| `engine/`, `src/`, `run_research.py` | Older V1/V2 C++/CUDA engine. Not used by the V3 results. |

Data lives **outside** the repo: `~/hma_data/tardis/<exchange>/<type>/<YYYY-MM-DD>_<SYMBOL>.csv.gz`.
Results go to `--out` (default `~/hma_data/results_maker`): `maker_trips.csv` (one row per round trip),
`maker_summary.csv`.

## 2. Setup

```bash
git clone git@github.com:<you>/<repo>.git && cd <repo>
git checkout feature/v3-maker            # all research branches are pushed; this one has everything
conda create -n hma python=3.12 -y && conda activate hma
pip install -r requirements-research.txt
export PYTHONNOUSERSITE=1                # avoid a stray numba in ~/.local
python tests/test_maker.py               # -> MAKER OK
```

Memory: a day of BTC+ETH quotes is ~10 GB peak. Run one asset at a time on a 16 GB machine,
or wrap runs in `systemd-run --user --scope -p MemoryMax=10G …` (Linux) so the OS kills only the run.

## 3. Data

```bash
# 12 free days (1st of each month), BTC+ETH, 3 venues: quotes, trades, top-5 book (~25 GB)
python infra/tardis_free_days.py --months 12 --symbols BTC,ETH --types quotes,trades,book_snapshot_5
# Binance futures native best bid/ask stream (clean source for Binance)
python infra/tardis_free_days.py --months 12 --symbols BTC,ETH --venues binance-futures --types book_ticker
# 25-level book for size studies (~2 GB per day for BTC+ETH)
python infra/tardis_free_days.py --months 4 --symbols BTC,ETH --types book_snapshot_25
# other instruments: {A} = asset
python infra/tardis_free_days.py --symbols BTC --venues '' --instruments 'binance:{A}USDT,binance:{A}USDC'
python infra/tardis_free_days.py --check   # sanity-check files
```

## 4. Reference run (reproduces the reported numbers)

```bash
D12=2025-11-01,2025-12-01,2026-01-01,2026-02-01,2026-03-01,2026-04-01,2026-05-01,2026-06-01,2026-07-01,2026-08-01,2026-09-01,2026-10-01
python research/xvenue_maker.py --assets BTC --dates $D12 \
  --book-ticker binance-futures --max-age-ms 300 --clock exchange \
  --thetas 12 --latencies-ms 5 --hedge-ms 20 --grids dma --clip-usd 40000 \
  --depth --fill volume --out ~/hma_data/results_ref_BTC
```

Expected (combined row): BTC ≈ 561 trips, net ≈ +2.15 bps, ≈ $400/day at $40k.
Same with `--assets ETH`: ≈ 2,075 trips, net ≈ +0.78 bps. If you are far off, the data or the env differs.

## 5. Changing the conditions — the flags that matter

| Condition | Flag | Notes |
| --- | --- | --- |
| Entry threshold θ (bps) | `--thetas 8,10,12,14,16` | list = grid; θ<12 was flat/negative out of sample |
| Latency server→Q (ms) | `--latencies-ms 5,20,50,150` | applies to every new/cancel/fill notice |
| Distance server→H (ms) | `--hedge-ms 0,20,50` | hedge arrives L+D after the fill |
| Maker fee per venue (bps) | `--maker binance-futures=0.5,bybit=1` | **assumed 0** in all reported runs — most sensitive input |
| Taker fee per venue (bps) | `--taker binance-futures=1.76,bybit=2.4,okex-swap=1.5` | defaults = ALPHABANX rates |
| Fee grid | `--grids dma` (or `spark`) | `spark` grid is not a real rate card; use `dma` + overrides |
| Size | `--clip-usd 40000,100000,250000,500000` | per position, any asset |
| Fill rule | `--fill volume` | strict (queue + clip must trade through). `print` = optimistic, do not report |
| Hedge depth | `--depth --book-levels 5|25` | 25 needs `book_snapshot_25`; `short%` = trips deeper than the book |
| Assets / venues | `--assets BTC,ETH,SOL,XRP` `--venues …` `--extra 'binance:{A}USDC'` | pairs form inside each asset |
| Basis half-life (s) | `--halflife-s 300` | |
| Warm-up (s) | `--warmup-s 1800` | |
| Stale filter (ms) | `--max-age-ms 300` | |
| Exit | `--hold-s 300 --min-profit 0` | timeout → taker exit on both legs |
| Gap trade-out | `--gap-bps 0` | 0 = always hedge |
| Days | `--dates …` | comma list of YYYY-MM-DD |
| Clock | `--clock exchange` | `local` = receive time; use exchange |

## 6. How to read the output

- **Combined row per asset** — `trips`, `net` (bps per round trip, after fees and depth), `usd/day`,
  `win%`, `target%/timeout%`.
- `hedge_slip` — H move between our fill and our hedge (negative = against us); the price of latency.
- `markout1s` — Q mid 1 s after the fill **vs our fill price**. Positive is expected for a quote placed
  θ away from fair value (that is the reversion we trade); adverse selection shows up in `hedge_slip`.
- `depth_cost`, `short%` — extra cost of sweeping the hedge through the book; `short%` > ~20% means
  the cost is understated (remainder priced at the last level).
- **Per-day table** — is it every day, or two lucky days? Top 3 days currently give 75–82% of the total.
- Event t-stat: trips within 2 s are one market event; t is computed on per-event sums, overall and
  in/out of sample: `python research/maker_tstat.py <out>/maker_trips.csv`. Require t ≥ 2.
- Out of sample: choose parameters on 2026-07..10, check unchanged on 2025-11..2026-06.

Margin at a leverage:
```bash
python research/maker_concurrency.py ~/hma_data/results_ref_BTC/maker_trips.csv --leverage 5 [--net]
```

## 7. Open checks worth running

1. **Threshold cliff** — `--thetas 11,12,13,14,16` on the 8 out-of-sample days. Smooth = structure; only 12 = overfit.
2. **Maker fee sensitivity** — `--maker binance-futures=0.5,bybit=0.5,okex-swap=0.5` and `=1`. Expected: −1 bp maker ≈ −2 bps per trip.
3. **Latency** — `--latencies-ms 5,20,50 --hedge-ms 20,50` (real SPARK placement unknown).
4. **Size on 12 days** — download `book_snapshot_25` for all days, rerun the size grid.
5. **Tails** — trips during big moves (largest |entry_dev|, timeouts): how much do they cost?
6. **Markout vs mid at fill** (not in the output yet) — should be negative; confirms the adverse-selection accounting.
7. New markets — follow the checklist in the math doc (§10) before any live use.

## 8. Known limits of the model

- Maker fee 0 (unconfirmed). Own-quote market impact not modelled. Hidden liquidity ignored.
- Queue position = full visible size at arrival (conservative), no priority gains from cancels ahead other than shrink-to-visible.
- 12 days are monthly snapshots, not a continuous year.
- Latencies are assumptions (5 ms to Q, 20 ms to H).
