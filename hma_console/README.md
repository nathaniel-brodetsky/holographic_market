# HMA V3 console

Replay, live shadow mode and a guided investor demo for the cross-venue
dislocation engine. Same logic as `research/xvenue_arb.py`, proven trade-for-trade by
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

## Demo (for investors)
```bash
python -m hma_console demo                       # intro card → 3 recorded events → closing card
python -m hma_console demo --card-s 0            # cards wait for space (presenter mode)
python -m hma_console demo --script my.json      # your own events (copy hma_console/demo_events.json)
asciinema rec hma_demo.cast -c "python -m hma_console demo"   # record the terminal
```
Each segment warm-starts shortly before the event, so the demo needs no
waiting. The closing card states the four-day results, including where the
strategy loses (retail fees, slow routes). Edit `demo_events.json` to change
events or wording.

## Live shadow mode
```bash
conda install -c conda-forge websockets -y
python -m hma_console shadow                     # screen
python -m hma_console shadow --headless          # log only; run under nohup/tmux for the weekend
```
Public WebSockets (Binance bookTicker, Bybit orderbook.1, OKX bbo-tbt), no API
keys, **no orders**. The first 30 min are warm-up. A venue that stops quoting
for 2 s (`--stale-ms`) pauses only its own pairs. Live quotes are recorded in
Tardis format under `~/hma_data/shadow`, so any session can be replayed:
`python -m hma_console replay <YYYY-MM-DD> --data ~/hma_data/shadow`.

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

## V3 analytics layer (`hma_console/analytics/`)
Off the critical path, exactly as in the V3 design: the engine detects, the
analytics layer only scores, and an optional gate may veto before orders go out.

| module | what it computes (causally, data at or before the signal) |
|---|---|
| `hawkes.py` | exp-kernel Hawkes per venue × aggressor side, MLE fit (numba). Intensity, **endogenous share** (how much of the current flow is self-excited = cascade), buy/sell imbalance |
| `wasserstein.py` | 2-Wasserstein distance between a venue's current 5-level book shape and its own 60 s baseline (quantile closed form), touch-size ratio, 5-level depth |
| `features.py` | loads trades + books for a day, fits/caches Hawkes params, returns the feature vector for a (buy venue, sell venue) signal |

Needs `trades` and `book_snapshot_5` from Tardis in addition to `quotes`.

```bash
conda install -c conda-forge numba scipy -y
python -m hma_console replay 2026-09-01 --at 13:06:40 --analytics          # show features at every signal
python -m hma_console replay 2026-09-01 --gate "w2_askA>=0.4"               # block signals failing a rule
python research/v3_analytics_ab.py                                          # does any of it help? (out of sample)
```
Hawkes parameters for a day are always fitted on the *other* downloaded days.

`research/v3_analytics_ab.py` answers whether the analytics add value: rules are
chosen on other days, scored on the held-out day, measured as **skill** (net bps
beyond a random subset of the same size) and checked against a **permutation
null** (`p_family` corrects for trying many rules). Only `p_family ≤ 0.10`,
repeated on more days, counts as evidence.

## SPARK bridge
Signals can be published to SPARK (BTS's OMS) over a shared-memory contract —
see `bridge/SPEC.md`, C++ header `bridge/hma_signal.h`.
```bash
cd bridge && make && ./spark_stub            # reference SPARK-side reader (shadow, sends nothing)
python -m hma_console replay 2026-09-01 --at 13:06:40 --publish     # console publishes signals
python -m hma_console shadow --publish                              # live
python tests/test_bridge.py                  # Python writer vs C++ reader, layout + 2-process test
```
The console log shows `SIGNAL #id → SPARK` and `SPARK #id <decision>`; the footer
shows the link state and accept/reject counts.
