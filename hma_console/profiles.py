"""Venues, fee schedules and latency profiles."""
from .engine import Profile

VENUES = ["binance-futures", "bybit", "okex-swap"]
SHORT = {"binance-futures": "BIN", "bybit": "BYB", "okex-swap": "OKX"}
SYMBOL = {"binance-futures": "BTCUSDT", "bybit": "BTCUSDT", "okex-swap": "BTC-USDT-SWAP"}

# Futures taker fees, bps per fill.
FEES = {
    # ALPHAWORX_DMA_FEES_1.0.1.xlsx ("BTS - specific")
    "bts":    {"binance-futures": 1.76, "bybit": 2.40, "okex-swap": 1.50},
    # typical entry-tier retail account -- check your own account's schedule
    "retail": {"binance-futures": 5.00, "bybit": 5.50, "okex-swap": 5.00},
}
LATENCIES_MS = [5.0, 50.0, 150.0]


def parse_fees(spec: str) -> dict:
    """'bts' | 'retail' | 'binance-futures=1.7,bybit=2,okex-swap=1.5'"""
    if spec in FEES:
        return dict(FEES[spec])
    out = dict(FEES["bts"])
    for kv in spec.split(","):
        k, v = kv.split("=")
        if k.strip() not in out:
            raise ValueError(f"unknown venue {k!r}")
        out[k.strip()] = float(v)
    return out


def make_profiles(fee_names: list[str], latencies: list[float]) -> list[Profile]:
    return [Profile(f"{fn}@{int(l)}ms", parse_fees(fn), l) for fn in fee_names for l in latencies]
