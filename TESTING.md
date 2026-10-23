# HMA V3 — how to run and test

Step by step, in order. Each step says the command and what a correct result looks like.
Background (layout, flags, how to read the output): `RESEARCH_GUIDE.md`.

Requirements: Linux or macOS, Python 3.12, `g++` (for the bridge test), 16 GB RAM, ~30 GB disk for data.

## 0. Install

```bash
git clone <repo url> hma && cd hma
git checkout feature/v3-maker
conda create -n hma python=3.12 -y && conda activate hma      # or: python3.12 -m venv .venv && . .venv/bin/activate
pip install -r requirements-research.txt
export PYTHONNOUSERSITE=1          # put this in ~/.bashrc; a numba in ~/.local breaks imports
```

## 1. Unit tests (no data needed, ~1 min)

```bash
python tests/test_maker.py         # -> 6 "ok" lines, then MAKER OK
python tests/test_bridge.py        # -> builds bridge/spark_stub, then BRIDGE OK
```

Any FAILED → stop; the environment or the code differs. Do not continue to backtests.

## 2. Data (~25 GB, 30–90 min)

```bash
D12=2025-11-01,2025-12-01,2026-01-01,2026-02-01,2026-03-01,2026-04-01,2026-05-01,2026-06-01,2026-07-01,2026-08-01,2026-09-01,2026-10-01

python infra/tardis_free_days.py --dates $D12 --symbols BTC,ETH --types quotes,trades,book_snapshot_5
python infra/tardis_free_days.py --dates $D12 --symbols BTC,ETH --venues binance-futures --types book_ticker
python infra/tardis_free_days.py --check            # every file "ok"
```

Files land in `~/hma_data/tardis/<exchange>/<type>/<day>_<SYMBOL>.csv.gz` (`--out` to change).
Only the 1st of each month is free; other days need `export TARDIS_API_KEY=...`.

## 3. Parity test (needs data, ~5 min)

```bash
python tests/test_parity.py --day 2026-09-01        # -> PARITY OK
```

The console engine and `research/xvenue_arb.py` must agree trade for trade.

## 4. Reference backtests — must reproduce before changing anything

One asset per run (memory). On Linux, `systemd-run --user --scope -p MemoryMax=10G` in front keeps
an out-of-memory run from killing the terminal.

```bash
CLEAN="--book-ticker binance-futures --max-age-ms 300 --clock exchange"
BASE="--thetas 12 --latencies-ms 5 --hedge-ms 20 --grids dma --clip-usd 40000 --depth --fill volume"

python research/xvenue_maker.py --assets BTC --dates $D12 $CLEAN $BASE --out ~/hma_data/ref_BTC | tee ref_BTC.log
python research/xvenue_maker.py --assets ETH --dates $D12 $CLEAN $BASE --out ~/hma_data/ref_ETH | tee ref_ETH.log
```

Expected, combined row (bps per round trip, after fees and depth):

| Asset | trips | net | usd/day | days positive |
| --- | --- | --- | --- | --- |
| BTC | ≈ 561 | ≈ +2.15 | ≈ 400 | 10 of 12 |
| ETH | ≈ 2,075 | ≈ +0.78 | ≈ 540 | 11 of 12 |

Small differences (a few %) are fine; a different sign means the data or the setup differs — stop and check.

Then the significance and margin checks on the same output:

```bash
python research/maker_tstat.py ~/hma_data/ref_BTC/maker_trips.csv      # all_t and oos_t
python research/maker_tstat.py ~/hma_data/ref_ETH/maker_trips.csv
python research/maker_concurrency.py ~/hma_data/ref_BTC/maker_trips.csv --leverage 5 --net
```

## 5. Tests under other conditions

Each line changes **one** thing against the reference. Keep `$CLEAN` always.
Read: combined `net`, `usd/day`, the per-day table, `maker_tstat.py` (`all_t`, `oos_t`).

| # | Question | Command (add `--assets BTC` or `ETH`, `--dates $D12 $CLEAN`) | Good sign |
| --- | --- | --- | --- |
| T1 | Is θ = 12 overfit? | `--thetas 10,11,12,13,14,16 --latencies-ms 5 --hedge-ms 20 --grids dma --clip-usd 40000 --depth --fill volume` | net and oos_t change smoothly with θ, not a spike at 12 |
| T2 | Real maker fee | `… $BASE --maker binance-futures=0.5,bybit=0.5,okex-swap=0.5` then `=1` | BTC stays > 0 at 0.5; expect ≈ −2 bps per +1 bp maker |
| T3 | Real latency | `--thetas 12 --latencies-ms 5,20,50,150 --hedge-ms 20,50 --grids dma --clip-usd 40000 --depth --fill volume` | net still > 0 at the latency SPARK will really have |
| T4 | Size | `--thetas 12 --latencies-ms 5 --hedge-ms 20 --grids dma --clip-usd 40000,100000,250000,500000 --depth --book-levels 25 --fill volume` (needs `book_snapshot_25`) | net > 0 and `short%` < ~20% at the size you want |
| T5 | Taker fees of another account | `… $BASE --taker binance-futures=X,bybit=Y,okex-swap=Z` | |
| T6 | Basis half-life | `… $BASE --halflife-s 60` / `600` | result not hostage to 300 s |
| T7 | Other assets | `--assets SOL` / `XRP` with `$BASE` (download them first) | usually weak: thin books |
| T8 | Other instruments | `--extra 'binance:{A}USDC'` (download with `--instruments`) | |
| T9 | Optimistic fills (for contrast only) | `… $BASE` with `--fill print` | if only `print` is positive, the edge is not real |
| T10 | Dirty data (for contrast only) | `$BASE` without `$CLEAN` | shows how stale quotes fake an edge |

For T4 download first:
`python infra/tardis_free_days.py --dates $D12 --symbols BTC,ETH --types book_snapshot_25` (~2 GB per day).

## 6. Pass / fail

A configuration is usable only if **all** hold:
1. combined `net` > 0 with `--fill volume` and `--depth`;
2. `maker_tstat.py`: `all_t` ≥ 2 **and** `oos_t` ≥ 2;
3. most days positive, and the result does not hinge on 1–2 days;
4. holds at the real fees and the real latency (T2, T3);
5. at the intended size, `short%` < ~20% (T4).

Report the combined rows, the per-day table and the t-stats — never the single best pair.

## 7. Console (optional, visual check)

```bash
python -m hma_console replay 2026-09-01 --at 13:06:40 --fast-start --book-ticker binance-futures --stale-ms 300 --clock exchange
python -m hma_console demo
```

`q` quits. The console shows the taker–taker model (no orders are ever sent).

## 8. Troubleshooting

| Symptom | Fix |
| --- | --- |
| `ImportError` from numba / numpy | `export PYTHONNOUSERSITE=1`, run inside the env |
| Run ends silently, prompt returns | out of memory: one asset per run, close the browser, `MemoryMax=10G` |
| `--depth needs top-5 snapshots` | download `book_snapshot_5` (or `_25` with `--book-levels 25`) |
| `skip: missing` for a day | that day's file is not downloaded |
| `no maker fee for …` / `no taker fee for …` | exchange outside the grid: pass `--maker ex=bps` / `--taker ex=bps` |
| Numbers far from §4 | check `--clock exchange`, `--book-ticker`, `--fill volume`, the dates |
