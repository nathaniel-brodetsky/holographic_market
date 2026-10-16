# HMA V3 console

Replay (and, from M3, live shadow mode) for the cross-venue dislocation
engine. Same logic as `research/xvenue_arb.py`, proven trade-for-trade by
`tests/test_parity.py`. **No orders are ever sent.**

## Setup
```bash
conda activate hma
conda install -c conda-forge rich -y        # numpy/pandas already in the env
```

## Replay
```bash
python -m hma_console replay 2026-09-01 --at 13:06:40        # jump to an event, play 1x
python -m hma_console replay 2026-07-01 --events-only        # fast-forward, slow-mo on every event
python -m hma_console replay 2026-09-01 --speed 4            # 4x from the start (after warm-up)
python -m hma_console replay 2026-09-01 --no-ui              # plain log (pipe/grep friendly)
```
Keys: `space` pause · `n` next event · `←/→` speed · `f` fee profile · `l` latency · `q` quit

Options: `--theta 15` · `--latencies 5,50,150` · `--fees bts,retail` (or `venue=bps,...`)
· `--clip-btc 1` · `--clock local|exchange` · `--data ~/hma_data/tardis`

The first 30 min of a day are EWMA warm-up (no signals); `--at` and
`--events-only` fast-forward through it.

## Screen
- **VENUES** — top of book per venue, deviation of each venue's mid from the others.
- **EDGE MATRIX** — ln(bid sell / ask buy) for all six directions; ◆ = above θ vs its norm.
- **SAME EVENT · DIFFERENT LATENCY** — the current incident simulated at 5/50/150 ms.
- **EVENT LOG** — DETECT → ORDER → FILL / ONE-LEG / MISSED → EXIT for the selected profile.
- **SESSION** — running totals; $ for both fee profiles.

## Output
Every session writes `~/hma_data/console/<mode>_<source>_<time>.jsonl` (all engine
events, all profiles) and a Markdown summary on exit.

## Parity check
```bash
python -m hma_console parity --day 2026-09-01 --thetas 5,15 --latencies-ms 5,50
```
