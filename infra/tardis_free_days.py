#!/usr/bin/env python3
"""
tardis_free_days.py -- download real historical order-book data from
Tardis.dev for cross-venue HMA V3 research.

Tardis serves the FIRST DAY OF EVERY MONTH without an API key. Other days
need a key (subscription or free trial): pass it via TARDIS_API_KEY.

Venues (Tardis exchange id / dataset symbol):
  binance-futures  BTCUSDT        (Binance USDS-M perpetual)
  bybit            BTCUSDT        (Bybit linear perpetual)
  okex-swap        BTC-USDT-SWAP  (OKX USDT swap)

Data types (one gzip CSV per day / venue / type / symbol; timestamps in us):
  quotes           best bid/ask on every top-of-book change (built from L2)
  trades           every trade, aggressor side
  book_snapshot_5  top 5 levels on every change      (large -- opt-in)

Output: <out>/<exchange>/<type>/<YYYY-MM-DD>_<SYMBOL>.csv.gz

Usage:
  python tardis_free_days.py                         # BTC, last 4 free days, quotes+trades
  python tardis_free_days.py --months 6 --symbols BTC,ETH
  python tardis_free_days.py --types quotes,trades,book_snapshot_5
  python tardis_free_days.py --dates 2026-10-01,2026-09-01
  python tardis_free_days.py --dry-run               # list URLs only
  python tardis_free_days.py --check                 # sanity-check downloaded files
  python tardis_free_days.py --symbols BTC,ETH --venues binance-futures --instruments 'binance-futures:{A}USDC'
  python tardis_free_days.py --venues '' --instruments 'binance:{A}USDT,binance:{A}USDC,binance:{A}USD1'
  (any Tardis exchange id works in --instruments, e.g. binance = Binance spot)
"""
from __future__ import annotations

import argparse
import csv
import gzip
import io
import os
import sys
import time
from datetime import date, datetime, timezone
from pathlib import Path
from urllib.parse import quote

try:
    import requests
except ImportError:  # pragma: no cover
    sys.exit("missing dependency: conda install -c conda-forge requests")

BASE = "https://datasets.tardis.dev/v1"
VENUES = {
    "binance-futures": lambda s: f"{s}USDT",
    "bybit":           lambda s: f"{s}USDT",
    "okex-swap":       lambda s: f"{s}-USDT-SWAP",
    # wider universe (opt-in via --venues)
    "gate-io-futures":      lambda s: f"{s}_USDT",                         # USDT perpetual
    "huobi-dm-linear-swap": lambda s: f"{s}-USDT",                         # HTX USDT-M swap
    "bitget-futures":       lambda s: f"{s}USDT",                          # USDT perpetual
    "bitmex":               lambda s: "XBTUSD" if s == "BTC" else f"{s}USD",  # inverse; Tardis data ends 2026-09-22
    "hyperliquid":          lambda s: s,                                   # USDC-settled perpetual
}
DEFAULT_VENUES = ["binance-futures", "bybit", "okex-swap"]


def free_days(months: int, today: date) -> list[date]:
    """First day of the current month (if its export is likely done) and the
    previous months, most recent first."""
    out = []
    y, m = today.year, today.month
    # The 1st of this month is exported by ~06:00 UTC on the 2nd.
    if today.day < 2:
        m -= 1
    for _ in range(months):
        if m <= 0:
            y, m = y - 1, m + 12
        out.append(date(y, m, 1))
        m -= 1
    return out


def url_for(exchange: str, dtype: str, d: date, symbol: str) -> str:
    return f"{BASE}/{exchange}/{dtype}/{d:%Y/%m/%d}/{quote(symbol, safe='')}.csv.gz"


def download(url: str, dest: Path, api_key: str | None, retries: int = 5) -> str:
    """Resumable download into dest. Returns 'ok', 'skip', 'empty' or 'error:...'."""
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    part = dest.with_suffix(dest.suffix + ".part")
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return "skip"
    for attempt in range(1, retries + 1):
        have = part.stat().st_size if part.exists() else 0
        h = dict(headers)
        if have:
            h["Range"] = f"bytes={have}-"
        try:
            with requests.get(url, headers=h, stream=True, timeout=(15, 120),
                              allow_redirects=True) as r:
                if r.status_code == 416:          # already complete
                    part.rename(dest)
                    return "ok"
                if r.status_code in (401, 403):
                    return f"error:HTTP {r.status_code} (this date needs TARDIS_API_KEY)"
                if r.status_code == 404:
                    return "error:HTTP 404 (symbol/type not available)"
                r.raise_for_status()
                mode = "ab" if (have and r.status_code == 206) else "wb"
                total = r.headers.get("Content-Length")
                total = int(total) + (have if mode == "ab" else 0) if total else None
                done = have if mode == "ab" else 0
                t0, last = time.time(), 0.0
                with open(part, mode) as f:
                    for chunk in r.iter_content(chunk_size=1 << 20):
                        if not chunk:
                            continue
                        f.write(chunk)
                        done += len(chunk)
                        now = time.time()
                        if now - last > 2:
                            pct = f"{100 * done / total:5.1f}%" if total else ""
                            rate = done / max(now - t0, 1e-6) / 1e6
                            print(f"\r    {done / 1e6:8.1f} MB {pct} {rate:6.1f} MB/s", end="", flush=True)
                            last = now
                print("\r" + " " * 50 + "\r", end="")
            part.rename(dest)
            return "empty" if dest.stat().st_size < 64 else "ok"
        except (requests.RequestException, OSError) as e:
            wait = min(2 ** attempt, 60)
            print(f"\n    attempt {attempt}/{retries} failed: {type(e).__name__}: {e} -- retry in {wait}s")
            time.sleep(wait)
    return "error:retries exhausted"


def check(root: Path, max_rows: int):
    files = sorted(root.glob("*/*/*.csv.gz"))
    if not files:
        print(f"no files under {root}")
        return
    print(f"{'file':60s} {'MB':>8s} {'rows*':>10s}  first_ts (UTC)        last_ts (UTC)          notes")
    for f in files:
        size = f.stat().st_size / 1e6
        rows = 0
        first = last = None
        crossed = 0
        note = ""
        try:
            with gzip.open(f, "rt", newline="") as fh:
                rd = csv.DictReader(fh)
                for row in rd:
                    rows += 1
                    ts = int(row["timestamp"])
                    first = ts if first is None else first
                    last = ts
                    if "bid_price" in row and row["bid_price"] and row["ask_price"]:
                        if float(row["bid_price"]) >= float(row["ask_price"]):
                            crossed += 1
                    if rows >= max_rows:
                        note = f"(stopped at {max_rows:,} rows) "
                        break
        except (EOFError, OSError, KeyError, ValueError) as e:
            note += f"READ ERROR {type(e).__name__}"
        fmt = lambda us: datetime.fromtimestamp(us / 1e6, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S") if us else "-"
        if crossed:
            note += f"crossed/locked={crossed}"
        print(f"{str(f.relative_to(root)):60s} {size:8.1f} {rows:>10,}  {fmt(first):21s} {fmt(last):21s} {note}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--symbols", default="BTC", help="base assets, e.g. BTC,ETH")
    ap.add_argument("--venues", default=",".join(DEFAULT_VENUES),
                    help=f"comma list; available: {', '.join(VENUES)}")
    ap.add_argument("--instruments", default="",
                    help="extra exchange:symbol per asset, {A} = asset, e.g. "
                         "'binance-futures:{A}USDC,binance:{A}USDT,binance:{A}USD1' (use --venues '' for only these)")
    ap.add_argument("--types", default="quotes,trades")
    ap.add_argument("--months", type=int, default=4, help="number of free first-of-month days")
    ap.add_argument("--dates", help="explicit YYYY-MM-DD list (non-1st days need TARDIS_API_KEY)")
    ap.add_argument("--out", default="~/hma_data/tardis")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--check", action="store_true", help="sanity-check downloaded files")
    ap.add_argument("--check-rows", type=int, default=2_000_000)
    args = ap.parse_args()

    out = Path(args.out).expanduser()
    if args.check:
        check(out, args.check_rows)
        return

    api_key = os.environ.get("TARDIS_API_KEY") or None
    days = ([date.fromisoformat(x.strip()) for x in args.dates.split(",")] if args.dates
            else free_days(args.months, datetime.now(timezone.utc).date()))
    if not api_key:
        bad = [d for d in days if d.day != 1]
        if bad:
            sys.exit(f"these dates need TARDIS_API_KEY (only the 1st of a month is free): {bad}")
    symbols = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    venues = [v.strip() for v in args.venues.split(",") if v.strip()]
    types = [t.strip() for t in args.types.split(",") if t.strip()]
    for v in venues:
        if v not in VENUES:
            sys.exit(f"unknown venue {v}; choose from {list(VENUES)}")
    extra = [x.strip() for x in args.instruments.split(",") if x.strip()]
    pairs = [(v, VENUES[v](s)) for s in symbols for v in venues] + \
            [tuple(x.format(A=s).split(":", 1)) for s in symbols for x in extra]

    jobs = [(d, v, t, sym) for d in days for (v, sym) in pairs for t in types]
    print(f"{len(jobs)} files: days={[str(d) for d in days]} instruments={[f'{v}:{s}' for v, s in pairs]} types={types}")
    results = {}
    for i, (d, v, t, sym) in enumerate(jobs, 1):
        url = url_for(v, t, d, sym)
        dest = out / v / t / f"{d.isoformat()}_{sym}.csv.gz"
        if args.dry_run:
            print(url)
            continue
        print(f"[{i}/{len(jobs)}] {v} {t} {sym} {d}")
        status = download(url, dest, api_key)
        results[(d, v, t, sym)] = status
        size = f"{dest.stat().st_size / 1e6:.1f} MB" if dest.exists() else ""
        print(f"    -> {status} {size}")
    if results:
        bad = {k: s for k, s in results.items() if s.startswith("error") or s == "empty"}
        print(f"\ndone: {len(results) - len(bad)} ok/skip, {len(bad)} problems")
        for k, s in bad.items():
            print(f"  {k}: {s}")
        print(f"next: python {Path(__file__).name} --check   (sanity-check files)")


if __name__ == "__main__":
    main()
