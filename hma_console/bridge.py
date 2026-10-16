"""HMA side of the HMA -> SPARK signal contract (bridge/hma_signal.h, SPEC.md).

SignalPublisher writes HmaSignalV1 slots into a shared-memory ring
(default /dev/shm/hma_signals_v1) with the per-slot stamp protocol, keeps the
header heartbeat alive, and ReportReader reads SparkReportV1 answers back
from SPARK (or bridge/spark_stub) for reconciliation in the console.

The byte layout here must stay identical to hma_signal.h; tests/test_bridge.py
checks it against the compiled C++ reader.

Atomicity: fields another process reads concurrently (slot stamps, write_seq,
heartbeat) are 8-byte aligned and written/read through a numpy uint64/int64
view, i.e. as single 64-bit stores/loads. struct.pack_into with an explicit
byte order writes byte by byte, so a concurrent reader could see a torn value
(a heartbeat seconds off -> false REJECT_STALE). Payload bytes are written with
struct but are protected by the slot stamp.
"""
from __future__ import annotations

import math
import mmap
import os
import struct
import time
from pathlib import Path

import numpy as np

SIGNAL_MAGIC = int.from_bytes(b"HMA_SIG1", "little")
REPORT_MAGIC = int.from_bytes(b"SPK_REP1", "little")
VERSION = 1
HEADER_BYTES = 4096
HEADER_FMT = "<QIIIIQqII"                         # 48 bytes
SIGNAL_SIZE = 256
SIGNAL_PAYLOAD_FMT = "<QqqqHHHHdddddddd16f16s64x"   # bytes 8..256 of the slot
REPORT_SIZE = 64
REPORT_FMT = "<QQqqHHIddd"                        # whole slot
assert struct.calcsize(HEADER_FMT) == 48
assert struct.calcsize(SIGNAL_PAYLOAD_FMT) == SIGNAL_SIZE - 8
assert struct.calcsize(REPORT_FMT) == REPORT_SIZE

VENUE_ID = {"binance-futures": 1, "bybit": 2, "okex-swap": 3, "gate-io-futures": 4,
            "huobi-dm-linear-swap": 5, "bitget-futures": 6, "bitmex": 7, "hyperliquid": 8}
FEATURES = ["hk_endo_sellA", "hk_imbA", "hk_exciteA", "hk_imbB", "hk_exciteB",
            "w2_askA", "touchr_askA", "depth5_askA", "w2_bidB", "touchr_bidB", "depth5_bidB"]
FLAG_REPLAY, FLAG_ANALYTICS, FLAG_GATE_PASSED = 1, 2, 4
DECISIONS = {0: "NONE", 1: "ACCEPT_SHADOW", 2: "REJECT_STALE", 3: "REJECT_TTL",
             4: "REJECT_RISK", 5: "REJECT_VERSION", 6: "SENT_LIVE"}
MODE = {"replay": 1, "shadow": 2, "live": 3}


def _now_ns() -> int:
    return time.time_ns()


class _Mapped:
    def __init__(self, path: Path, size: int, create: bool):
        flags = os.O_RDWR | (os.O_CREAT if create else 0)
        fd = os.open(path, flags, 0o660)
        try:
            if create:
                os.ftruncate(fd, size)
            else:
                size = os.fstat(fd).st_size
            self.mm = mmap.mmap(fd, size, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
        finally:
            os.close(fd)
        self.size = size
        # 64-bit views for single-instruction aligned loads/stores (x86-64 / arm64)
        self.u64 = np.frombuffer(self.mm, dtype="<u8", count=size // 8)
        self.i64 = self.u64.view("<i8")

    def store_u64(self, offset: int, value: int):
        self.u64[offset // 8] = value

    def load_u64(self, offset: int) -> int:
        return int(self.u64[offset // 8])

    def close(self):
        del self.u64, self.i64          # release the exported buffer before closing
        self.mm.flush()
        self.mm.close()

    def header(self):
        return struct.unpack_from(HEADER_FMT, self.mm, 0)


class SignalPublisher:
    def __init__(self, path: str | Path = "/dev/shm/hma_signals_v1", capacity: int = 4096,
                 mode: str = "replay"):
        assert capacity & (capacity - 1) == 0, "capacity must be a power of two"
        self.path = Path(path)
        self.cap = capacity
        self.m = _Mapped(self.path, HEADER_BYTES + capacity * SIGNAL_SIZE, create=True)
        self.m.mm[:HEADER_BYTES + capacity * SIGNAL_SIZE] = bytes(HEADER_BYTES + capacity * SIGNAL_SIZE)
        # header without magic first, magic last (readers check magic)
        struct.pack_into(HEADER_FMT, self.m.mm, 0, 0, VERSION, SIGNAL_SIZE, capacity, MODE[mode],
                         0, _now_ns(), 1, 0)
        self.m.store_u64(0, SIGNAL_MAGIC)
        self.seq = 0

    def heartbeat(self):
        self.m.i64[32 // 8] = _now_ns()

    def publish(self, *, t_market_ns: int, ttl_ns: int, buy_venue: str, sell_venue: str,
                buy_px: float, sell_px: float, max_qty_btc: float, edge_bps: float, dev_bps: float,
                theta_bps: float, norm_bps: float, fee_rt_bps: float, features: dict | None,
                replay: bool, gate_passed: bool = False, symbol: str = "BTC") -> int:
        seq = self.seq
        off = HEADER_BYTES + (seq & (self.cap - 1)) * SIGNAL_SIZE
        feats = [float(features.get(k, math.nan)) if features else math.nan for k in FEATURES]
        feats += [math.nan] * (16 - len(feats))
        flags = (FLAG_REPLAY if replay else 0) | (FLAG_ANALYTICS if features else 0) | \
                (FLAG_GATE_PASSED if gate_passed else 0)
        self.m.store_u64(off, 0)                                        # stamp = 0: being written
        struct.pack_into(SIGNAL_PAYLOAD_FMT, self.m.mm, off + 8,
                         seq, int(t_market_ns), _now_ns(), int(ttl_ns),
                         VENUE_ID.get(buy_venue, 0), VENUE_ID.get(sell_venue, 0), flags, 0,
                         buy_px, sell_px, max_qty_btc, edge_bps, dev_bps, theta_bps, norm_bps, fee_rt_bps,
                         *feats, symbol.encode()[:16])
        self.m.store_u64(off, seq + 1)                                  # stamp = seq + 1: valid
        self.m.store_u64(24, seq + 1)                                   # header.write_seq
        self.heartbeat()                                                # publishing implies alive
        self.seq = seq + 1
        return seq

    def close(self):
        struct.pack_into("<I", self.m.mm, 40, 2)                        # writer_state = stopped
        self.m.close()


class ReportReader:
    """Reads SPARK answers; tolerant of the report ring not existing yet."""

    def __init__(self, path: str | Path = "/dev/shm/hma_spark_reports_v1"):
        self.path = Path(path)
        self.m = None
        self.next = 0
        self.cap = 0

    def _open(self) -> bool:
        if self.m is not None:
            return True
        if not self.path.exists():
            return False
        try:
            m = _Mapped(self.path, 0, create=False)
        except OSError:
            return False
        h = m.header()
        if h[0] != REPORT_MAGIC or h[1] != VERSION or h[2] != REPORT_SIZE:
            return False
        self.m, self.cap = m, h[3]
        self.next = 0
        return True

    def heartbeat_age_ms(self) -> float | None:
        if not self._open():
            return None
        return (_now_ns() - int(self.m.i64[32 // 8])) / 1e6

    def poll(self) -> list[dict]:
        if not self._open():
            return []
        out = []
        w = self.m.load_u64(24)
        if w < self.next:                         # SPARK side restarted and reset its ring
            self.next = 0
        if w - self.next > self.cap:
            self.next = w - self.cap
        while self.next < w:
            seq = self.next
            self.next += 1
            off = HEADER_BYTES + (seq & (self.cap - 1)) * REPORT_SIZE
            s1 = self.m.load_u64(off)
            if s1 != seq + 1:
                continue
            f = struct.unpack_from(REPORT_FMT, self.m.mm, off)
            if self.m.load_u64(off) != s1:
                continue
            out.append({"signal_id": f[1], "t_received_ns": f[2], "t_decided_ns": f[3],
                        "decision": DECISIONS.get(f[4], str(f[4])), "reason_code": f[5],
                        "qty_btc": f[7], "value1": f[8], "value2": f[9]})
        return out


class Bridge:
    """Publisher + report reader + bookkeeping used by the console session."""

    def __init__(self, directory: str = "/dev/shm", mode: str = "replay", ttl_ms: float = 50.0,
                 capacity: int = 4096):
        d = Path(directory)
        self.pub = SignalPublisher(d / "hma_signals_v1", capacity, mode)
        self.rep = ReportReader(d / "hma_spark_reports_v1")
        self.ttl_ns = int(ttl_ms * 1e6)
        self.replay = mode == "replay"
        self.sent: dict[int, tuple] = {}      # signal_id -> (t_market, pair)
        self.counts: dict[str, int] = {}
        self.last_tick = 0.0
        self.published = 0
        self._seen = set()

    def tick(self) -> list[dict]:
        """heartbeat + new reports (call often; cheap)."""
        now = time.monotonic()
        if now - self.last_tick < 0.05:
            return []
        self.last_tick = now
        self.pub.heartbeat()
        reps = self.rep.poll()
        for r in reps:
            self.counts[r["decision"]] = self.counts.get(r["decision"], 0) + 1
        return reps

    def close(self):
        self.pub.close()
