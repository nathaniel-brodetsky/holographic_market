# HMA → SPARK signal contract — v0.1 (draft for review with BTS)

Status: **draft, implemented and tested on the HMA side** (publisher in
`hma_console/bridge.py`, reference reader `bridge/spark_stub.cpp`,
cross-language test `tests/test_bridge.py`). Everything below is open for
change until agreed with BTS.

## 1. Division of responsibility

| HMA (ALPHABANX) | SPARK (BTS) |
|---|---|
| Market data, detection, analytics | Pre-trade risk, routing, execution, hedging (persist logic) |
| Publishes **signals**: what is mispriced, where, at which limit, for how long | Decides whether and how much to trade; owns every order |
| Never sends orders | Never waits on HMA: one atomic load on its hot path |
| Reads SPARK **reports** for reconciliation | Answers every signal it read on the report ring |

HMA proposes, SPARK disposes. A signal is a bounded, expiring *offer of an
opportunity*, not an order instruction.

## 2. Transport

POSIX shared memory, two rings, single writer each:

| ring | default path | writer | reader | slot |
|---|---|---|---|---|
| signals | `/dev/shm/hma_signals_v1` | HMA | SPARK | 256 B `HmaSignalV1` |
| reports | `/dev/shm/hma_spark_reports_v1` | SPARK | HMA | 64 B `SparkReportV1` |

Ring = 4096-byte header + `capacity` slots (power of two, default 4096).
Header: `magic` (`"HMA_SIG1"` / `"SPK_REP1"`), `version` = 1, `slot_size`,
`capacity`, `mode` (1 replay, 2 live shadow, 3 live trading), `write_seq`
(slots ever published), `heartbeat_ns`, `writer_state`.

**Publication protocol (per slot stamp):**
writer: `stamp = 0` → payload → `stamp = seq+1` (release) → `write_seq = seq+1` (release).
reader: load `write_seq` (acquire); for each new seq: `s1 = stamp`, copy, `s2 = stamp`;
valid iff `s1 == s2 == seq+1`. If `write_seq − next > capacity` the reader was
overrun: skip ahead and count drops.

Exact layout and a ready reader: `bridge/hma_signal.h` (C++17, header-only,
`static_assert`ed offsets). The SPARK side only needs to `#include` it.

## 3. Signal fields (`HmaSignalV1`)

| field | meaning |
|---|---|
| `signal_id` | ring sequence number, unique per HMA run |
| `t_market_ns` | market time of the decision (engine clock; historical in replay) |
| `t_publish_ns` | wall clock at publication (CLOCK_REALTIME) |
| `ttl_ns` | act only before `t_publish_ns + ttl_ns` (HMA default 50 ms) |
| `buy_venue`, `sell_venue` | venue enum: 1 Binance USDⓈ-M, 2 Bybit linear, 3 OKX swap, 4 Gate futures, 5 HTX linear, 6 Bitget, 7 BitMEX, 8 Hyperliquid |
| `buy_limit_px`, `sell_limit_px` | IOC limits = touch prices when the dislocation was seen |
| `max_qty_btc` | size available at both touches (min), BTC |
| `edge_bps` | `ln(sell_limit / buy_limit)·1e4`, before fees |
| `dev_bps`, `theta_bps`, `norm_bps` | deviation from the pair's causal norm, the trigger threshold, the norm itself |
| `fee_rt_bps` | HMA's round-trip fee assumption (information only; SPARK applies real fees) |
| `flags` | bit0 replay, bit1 analytics present, bit2 analytics gate passed |
| `features[16]` | float32 analytics (NaN if absent): 0 Hawkes endogenous sell share on buy venue, 1 Hawkes imbalance A, 2 activity A, 3 imbalance B, 4 activity B, 5 W2 ask-side A (bps), 6 touch ratio ask A, 7 depth5 ask A (BTC), 8 W2 bid-side B, 9 touch ratio bid B, 10 depth5 bid B |
| `symbol` | `"BTC"` |

## 4. Report fields (`SparkReportV1`)

`signal_id`, `t_received_ns`, `t_decided_ns`, `decision`
(1 ACCEPT_SHADOW, 2 REJECT_STALE, 3 REJECT_TTL, 4 REJECT_RISK,
5 REJECT_VERSION, 6 SENT_LIVE), `reason_code` (SPARK-specific), `qty_btc`,
two free doubles (e.g. expected slippage, realised P&L).

## 5. Fail-safe rules (reader MUST)

1. Wrong `magic`/`version`/`slot_size` → ignore the ring entirely.
2. `now − heartbeat_ns > 1 s` → publisher dead → REJECT_STALE everything.
   (The writer refreshes the heartbeat on every publish and at least every
   100 ms while idle; HMA's console does it every 50 ms.)
3. `now > t_publish_ns + ttl_ns` → REJECT_TTL, never trade a late signal.
4. HMA silent ≠ "no opportunity": SPARK continues its own hedging/persist logic
   for anything already open; the bridge never cancels or creates hedges.
5. Mode 1 (replay) signals must never reach an exchange.

## 6. Shadow-mode procedure

1. HMA: `python -m hma_console shadow --publish` (or `replay … --publish`).
2. SPARK (or `bridge/spark_stub`) reads, decides, writes reports, sends nothing.
3. HMA console shows `SIGNAL #id → SPARK` and `SPARK #id <decision>` lines and
   a reconciliation summary per session (JSONL + Markdown).

## 7. Measured on the reference implementation

Python publisher → C++ stub, 3,000 signals: all answered exactly once,
0 dropped, 0 torn; publish→seen mean ≈ 0.2 ms with the stub's 200 µs idle
sleep (a busy-polling reader removes most of that). The HMA side is Python for
shadow mode; the live critical path is expected to be C++ (same layout).

## 8. Open questions for BTS

1. Transport: is shared memory on the same host acceptable, or does SPARK
   need a network transport (UDP multicast / TCP) between hosts?
2. Which fields does SPARK's pre-trade risk need that are missing
   (e.g. account/strategy id, max notional, urgency, min edge after fees)?
3. Instrument identity: venue enum + `symbol` enough, or SPARK instrument ids?
4. Units: BTC quantity vs contracts per venue — who converts?
5. TTL default (50 ms) and heartbeat timeout (1 s) — acceptable?
6. How does SPARK's existing shadow/log-only mode work, and what should the
   report ring carry back for reconciliation (fills, slippage, hedge events)?
7. Real round-turn fee model (maker rebates, zero-taker venues) so HMA's
   `fee_rt_bps` and research use the same numbers as SPARK.
