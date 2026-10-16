"""Live top-of-book feeds (public WebSockets, no keys) for the shadow mode.

  Binance USDS-M  bookTicker        every best bid/ask change
  Bybit linear    orderbook.1       best bid/ask, 10 ms
  OKX swap        bbo-tbt           best bid/ask tick-by-tick

Every update is normalised to (venue_idx, t_local_us, t_exchange_us, bid, ask,
bid_size, ask_size) -- sizes in the venue's own units (OKX: 0.01-BTC contracts),
the same convention as the Tardis files -- and put on an asyncio queue.

QuoteWriter appends the stream in Tardis `quotes` format
(<root>/<venue>/quotes/<YYYY-MM-DD>_<SYMBOL>.csv.gz), so a recorded day can be
replayed later with `hma_console replay <day> --data <root>`.
"""
from __future__ import annotations

import asyncio
import gzip
import json
import time
from datetime import datetime, timezone
from pathlib import Path

URLS = {
    "binance-futures": "wss://fstream.binance.com/stream?streams=btcusdt@bookTicker",
    "bybit": "wss://stream.bybit.com/v5/public/linear",
    "okex-swap": "wss://ws.okx.com:8443/ws/v5/public",
}
SUBSCRIBE = {
    "binance-futures": None,
    "bybit": json.dumps({"op": "subscribe", "args": ["orderbook.1.BTCUSDT"]}),
    "okex-swap": json.dumps({"op": "subscribe", "args": [{"channel": "bbo-tbt", "instId": "BTC-USDT-SWAP"}]}),
}
PING = {"binance-futures": None, "bybit": json.dumps({"op": "ping"}), "okex-swap": "ping"}


def now_us() -> int:
    return time.time_ns() // 1000


class _Parser:
    """Per-venue message -> (t_exch_us, bid, ask, bq, aq) or None."""

    def __init__(self, venue: str):
        self.venue = venue
        self.top = {"b": None, "a": None}        # bybit level-1 state: (price, size)

    def __call__(self, msg: str):
        if msg == "pong" or not msg.startswith("{"):
            return None
        d = json.loads(msg)
        if self.venue == "binance-futures":
            x = d.get("data") or d
            if x.get("e") != "bookTicker":
                return None
            return (int(x.get("T") or x.get("E")) * 1000, float(x["b"]), float(x["a"]),
                    float(x["B"]), float(x["A"]))
        if self.venue == "bybit":
            if not str(d.get("topic", "")).startswith("orderbook.1"):
                return None
            data = d["data"]
            if d.get("type") == "snapshot":
                self.top = {"b": None, "a": None}
            for side in ("b", "a"):
                for p, q in data.get(side, []):
                    p, q = float(p), float(q)
                    if q > 0:
                        self.top[side] = (p, q)
                    elif self.top[side] and self.top[side][0] == p:
                        self.top[side] = None
            if not (self.top["b"] and self.top["a"]):
                return None
            ts = int(d.get("cts") or d.get("ts")) * 1000
            return ts, self.top["b"][0], self.top["a"][0], self.top["b"][1], self.top["a"][1]
        if self.venue == "okex-swap":
            if "data" not in d:
                return None
            x = d["data"][0]
            if not x.get("bids") or not x.get("asks"):
                return None
            return (int(x["ts"]) * 1000, float(x["bids"][0][0]), float(x["asks"][0][0]),
                    float(x["bids"][0][1]), float(x["asks"][0][1]))
        return None


class FeedStats:
    def __init__(self, n: int):
        self.msgs = [0] * n
        self.reconnects = [0] * n
        self.connected = [False] * n
        self.last_error = [""] * n


async def run_feed(i: int, venue: str, queue: asyncio.Queue, stats: FeedStats, stop: asyncio.Event,
                   url: str | None = None):
    import websockets

    url = url or URLS[venue]
    parse = _Parser(venue)
    backoff = 1.0
    while not stop.is_set():
        try:
            async with websockets.connect(url, max_size=2 ** 22, ping_interval=20, ping_timeout=20,
                                          open_timeout=15, close_timeout=3) as ws:
                if SUBSCRIBE[venue]:
                    await ws.send(SUBSCRIBE[venue])
                stats.connected[i] = True
                backoff = 1.0
                pinger = None
                if PING[venue]:
                    async def _ping():
                        try:
                            while True:
                                await asyncio.sleep(20)
                                await ws.send(PING[venue])
                        except Exception:
                            pass
                    pinger = asyncio.create_task(_ping())
                try:
                    async for raw in ws:
                        t = now_us()
                        if isinstance(raw, bytes):
                            raw = raw.decode("utf-8", "replace")
                        q = parse(raw)
                        if q is None:
                            continue
                        te, b, a, bq, aq = q
                        if not (b > 0 and a > b):
                            continue
                        stats.msgs[i] += 1
                        queue.put_nowait((i, t, te, b, a, bq, aq))
                        if stop.is_set():
                            break
                finally:
                    if pinger:
                        pinger.cancel()
                if not stop.is_set():
                    raise ConnectionError(f"server closed (code={ws.close_code})")
        except asyncio.CancelledError:
            raise
        except Exception as e:
            stats.connected[i] = False
            stats.reconnects[i] += 1
            stats.last_error[i] = f"{type(e).__name__}: {e}"[:120]
            try:
                await asyncio.wait_for(stop.wait(), timeout=backoff)
            except asyncio.TimeoutError:
                pass
            backoff = min(backoff * 2, 30.0)
    stats.connected[i] = False


class QuoteWriter:
    """Append quotes in Tardis `quotes` CSV format, one gzip file per venue per UTC day."""
    HEADER = "exchange,symbol,timestamp,local_timestamp,ask_amount,ask_price,bid_price,bid_amount\n"

    def __init__(self, root: str | Path, venues: list[str], symbols: dict):
        self.root = Path(root).expanduser()
        self.venues, self.symbols = venues, symbols
        self.fh = {}
        self.day = {}
        self.last_flush = time.monotonic()

    def write(self, i: int, t_local: int, t_exch: int, b: float, a: float, bq: float, aq: float):
        v = self.venues[i]
        day = datetime.fromtimestamp(t_local / 1e6, tz=timezone.utc).strftime("%Y-%m-%d")
        if self.day.get(v) != day:
            if v in self.fh:
                self.fh[v].close()
            d = self.root / v / "quotes"
            d.mkdir(parents=True, exist_ok=True)
            f = d / f"{day}_{self.symbols[v]}.csv.gz"
            new = not f.exists()
            self.fh[v] = gzip.open(f, "at", compresslevel=5)
            if new:
                self.fh[v].write(self.HEADER)
            self.day[v] = day
        self.fh[v].write(f"{v},{self.symbols[v]},{t_exch},{t_local},{aq!r},{a!r},{b!r},{bq!r}\n")
        if time.monotonic() - self.last_flush > 5:
            for h in self.fh.values():
                h.flush()
            self.last_flush = time.monotonic()

    def close(self):
        for h in self.fh.values():
            h.close()
        self.fh = {}
