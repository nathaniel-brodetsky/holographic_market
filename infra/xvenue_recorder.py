#!/usr/bin/env python3
"""
xvenue_recorder.py -- raw cross-venue market-data recorder for HMA V3.

Records public WebSocket market data for USDT-margined perpetuals on
Binance, Bybit and OKX, exactly as received, with a local receive
timestamp (CLOCK_REALTIME ns) on every message. Nothing is parsed or
normalised at record time: the raw archive is the source of truth, and
the V3 replay builds books from it later. This keeps the recorder simple,
lossless and fast.

Streams per symbol:
  Binance  : bookTicker (every BBO change), depth5@100ms, aggTrade
  Bybit    : orderbook.1 (BBO, 10ms), orderbook.50 (snapshot+delta), publicTrade
  OKX      : bbo-tbt (BBO tick-by-tick), books5, trades

Output: <out>/<venue>/<venue>_<YYYYMMDD>_<HH>.jsonl.gz (UTC hour rotation)
Each line: <recv_ns>\t<raw message>
Connection events are written as lines with a {"_rec": ...} payload, so
gaps are explicit in the data rather than silent.

Usage:
  python xvenue_recorder.py                       # BTC + ETH, all 3 venues, ./data/raw
  python xvenue_recorder.py --symbols BTC,ETH,SOL --out ~/hma_data/raw
  python xvenue_recorder.py --venues binance,okx
  python xvenue_recorder.py --check ~/hma_data/raw   # summarise what was recorded

Requires: pip install websockets   (or: conda install -c conda-forge websockets)
"""
from __future__ import annotations

import argparse
import asyncio
import gzip
import json
import os
import signal
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

try:
    import websockets
except ImportError:  # pragma: no cover
    sys.exit("missing dependency: conda install -c conda-forge websockets")

# ── Venue definitions ────────────────────────────────────────────────────────

BINANCE_URL = "wss://fstream.binance.com/stream?streams="
BYBIT_URL = "wss://stream.bybit.com/v5/public/linear"
OKX_URL = "wss://ws.okx.com:8443/ws/v5/public"


def binance_url(symbols: list[str]) -> str:
    streams = []
    for s in symbols:
        sym = f"{s.lower()}usdt"
        streams += [f"{sym}@bookTicker", f"{sym}@depth5@100ms", f"{sym}@aggTrade"]
    return BINANCE_URL + "/".join(streams)


def bybit_sub(symbols: list[str]) -> list[str]:
    args = []
    for s in symbols:
        sym = f"{s.upper()}USDT"
        args += [f"orderbook.1.{sym}", f"orderbook.50.{sym}", f"publicTrade.{sym}"]
    # Bybit allows up to 10 args per subscribe request.
    return [json.dumps({"op": "subscribe", "args": args[i:i + 10]})
            for i in range(0, len(args), 10)]


def okx_sub(symbols: list[str]) -> list[str]:
    args = []
    for s in symbols:
        inst = f"{s.upper()}-USDT-SWAP"
        args += [{"channel": "bbo-tbt", "instId": inst},
                 {"channel": "books5", "instId": inst},
                 {"channel": "trades", "instId": inst}]
    return [json.dumps({"op": "subscribe", "args": args})]


# ── Rotating gzip writer ─────────────────────────────────────────────────────

class HourlyGzipWriter:
    def __init__(self, root: Path, venue: str, flush_s: float = 5.0):
        self.dir = root / venue
        self.dir.mkdir(parents=True, exist_ok=True)
        self.venue = venue
        self.flush_s = flush_s
        self._fh = None
        self._key = None
        self._last_flush = time.monotonic()

    def _rotate(self, now_ns: int):
        dt = datetime.fromtimestamp(now_ns / 1e9, tz=timezone.utc)
        key = dt.strftime("%Y%m%d_%H")
        if key != self._key:
            self.close()
            path = self.dir / f"{self.venue}_{key}.jsonl.gz"
            # Append mode: a restart within the same hour adds a new gzip
            # member to the same file; zcat/gzip.open read it transparently.
            self._fh = gzip.open(path, "at", compresslevel=6, encoding="utf-8")
            self._key = key

    def write(self, recv_ns: int, payload: str):
        self._rotate(recv_ns)
        self._fh.write(f"{recv_ns}\t{payload}\n")
        now = time.monotonic()
        if now - self._last_flush >= self.flush_s:
            self._fh.flush()
            self._last_flush = now

    def event(self, kind: str, **kw):
        self.write(time.time_ns(), json.dumps({"_rec": kind, **kw}))

    def close(self):
        if self._fh is not None:
            self._fh.close()
            self._fh = None


# ── Venue session loop ───────────────────────────────────────────────────────

class Stats:
    def __init__(self):
        self.msgs = Counter()
        self.reconnects = Counter()


async def run_venue(venue: str, symbols: list[str], out: Path, stats: Stats,
                    stop: asyncio.Event):
    w = HourlyGzipWriter(out, venue)
    if venue == "binance":
        url, subs, ping_payload, ping_every = binance_url(symbols), [], None, None
    elif venue == "bybit":
        url, subs, ping_payload, ping_every = BYBIT_URL, bybit_sub(symbols), json.dumps({"op": "ping"}), 20
    elif venue == "okx":
        url, subs, ping_payload, ping_every = OKX_URL, okx_sub(symbols), "ping", 20
    else:
        raise ValueError(venue)

    backoff = 1.0
    try:
        while not stop.is_set():
            try:
                async with websockets.connect(url, max_size=2 ** 23, ping_interval=20,
                                              ping_timeout=20, close_timeout=5,
                                              open_timeout=15) as ws:
                    w.event("connect", url=url, symbols=symbols)
                    for s in subs:
                        await ws.send(s)
                    backoff = 1.0
                    pinger = None
                    if ping_payload:
                        async def _ping():
                            try:
                                while True:
                                    await asyncio.sleep(ping_every)
                                    await ws.send(ping_payload)
                            except (asyncio.CancelledError, websockets.ConnectionClosed):
                                pass
                        pinger = asyncio.create_task(_ping())
                    try:
                        async for msg in ws:
                            recv_ns = time.time_ns()
                            if isinstance(msg, bytes):
                                msg = msg.decode("utf-8", "replace")
                            if msg == "pong":
                                continue
                            w.write(recv_ns, msg)
                            stats.msgs[venue] += 1
                            if stop.is_set():
                                break
                    finally:
                        if pinger:
                            pinger.cancel()
                    if not stop.is_set():
                        # Clean server-side close (e.g. Binance's 24h rotation):
                        # iteration ends without an exception. Record the gap.
                        raise ConnectionError(f"server closed (code={ws.close_code})")
            except asyncio.CancelledError:
                raise
            except Exception as e:  # network errors, server closes, etc.
                w.event("disconnect", error=f"{type(e).__name__}: {e}")
                stats.reconnects[venue] += 1
                print(f"[{venue}] disconnected: {type(e).__name__}: {e} -- retry in {backoff:.0f}s",
                      file=sys.stderr, flush=True)
                try:
                    await asyncio.wait_for(stop.wait(), timeout=backoff)
                except asyncio.TimeoutError:
                    pass
                backoff = min(backoff * 2, 60.0)
    finally:
        w.event("stop")
        w.close()


async def report(stats: Stats, stop: asyncio.Event, every: float = 60.0):
    last = Counter()
    while not stop.is_set():
        try:
            await asyncio.wait_for(stop.wait(), timeout=every)
        except asyncio.TimeoutError:
            pass
        ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
        parts = []
        for v in sorted(set(stats.msgs) | set(stats.reconnects)):
            rate = (stats.msgs[v] - last[v]) / every
            parts.append(f"{v}={rate:,.0f}/s (total {stats.msgs[v]:,}, reconn {stats.reconnects[v]})")
        print(f"[{ts}Z] " + " | ".join(parts), flush=True)
        last = Counter(stats.msgs)


async def main_async(args):
    symbols = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    venues = [v.strip().lower() for v in args.venues.split(",") if v.strip()]
    out = Path(args.out).expanduser()
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stop.set)
    stats = Stats()
    print(f"recording {symbols} on {venues} -> {out}  (Ctrl+C to stop)", flush=True)
    tasks = [asyncio.create_task(run_venue(v, symbols, out, stats, stop)) for v in venues]
    tasks.append(asyncio.create_task(report(stats, stop)))
    await stop.wait()
    # Give each venue loop a moment to close its file cleanly.
    await asyncio.sleep(1.0)
    for t in tasks:
        t.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
    print("stopped; files closed.", flush=True)


# ── --check: summarise what has been recorded ────────────────────────────────

def check(root: Path):
    root = root.expanduser()
    files = sorted(root.glob("*/*.jsonl.gz"))
    if not files:
        print(f"no files under {root}")
        return
    total_bytes = 0
    for f in files:
        n = ev = 0
        first = last = None
        max_gap = 0
        prev = None
        try:
            with gzip.open(f, "rt", encoding="utf-8") as fh:
                for line in fh:
                    ts_s, _, payload = line.partition("\t")
                    try:
                        ts = int(ts_s)
                    except ValueError:
                        continue
                    if payload.startswith('{"_rec"'):
                        ev += 1
                        continue
                    n += 1
                    first = ts if first is None else first
                    if prev is not None:
                        max_gap = max(max_gap, ts - prev)
                    prev = last = ts
        except (EOFError, OSError):
            pass  # file still being written / truncated tail: count what we have
        size = f.stat().st_size
        total_bytes += size
        span = (last - first) / 1e9 if first and last else 0
        print(f"{f.relative_to(root)}  {size / 1e6:7.1f} MB  msgs={n:>10,}  "
              f"span={span / 60:5.1f} min  max_gap={max_gap / 1e9:6.2f}s  rec_events={ev}")
    print(f"total {total_bytes / 1e9:.2f} GB in {len(files)} files")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--symbols", default="BTC,ETH")
    ap.add_argument("--venues", default="binance,bybit,okx")
    ap.add_argument("--out", default="data/raw")
    ap.add_argument("--check", metavar="DIR", help="summarise recorded files and exit")
    args = ap.parse_args()
    if args.check:
        check(Path(args.check))
        return
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
