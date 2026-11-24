"""The crowd faded (hypothesis 018/019), the whole strategy in one file: numpy and the standard
library only, reading the same folder marketlab reads (binance-data). The repository's code is
the reference (marketlab/xsection.py: universe, _pick, holdings, portfolio;
marketlab/positioning.py: the signal); this is the same rule written out in one place, and
--check compares the two.

The rule, each UTC day:
  1. The universe: the 50 USD-M perpetuals on coins with the most quote volume over the last
     30 days (among those with a close that day and 30 days before).
  2. The signal: Binance's all-accounts long/short ratio of each, its last 5-minute reading of
     the day (um/metrics/<SYMBOL>/<SYMBOL>-metrics-<DAY>.zip, count_long_short_ratio).
  3. Long the coins whose ratio is strictly in the lowest 20% of the universe, short those
     strictly in the highest 20%: half the capital a side, equal weights; nothing unless both
     sides have a coin (coins tied at a cut are not ranked).
  4. Held 7 days as seven portfolios with a seventh of the capital each, one rebalanced each
     day; decided at the daily close, traded `hours` after it (1 in 018/019).
  5. 9 bp a round trip on every unit traded; the funding as settled.

    python crowd_strategy.py binance-data --from 2024-01-01 --to 2026-10-31 [--hours 1]
    python crowd_strategy.py binance-data --today          what to hold over the next day
    python crowd_strategy.py binance-data --from ... --to ... --check   (inside the repository)
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import io
import zipfile
from pathlib import Path

import numpy as np

TOP, Q, HOLD, COST_BP = 50, 0.2, 7, 9.0
DAY, HOUR = 86_400_000, 3_600_000
NOT_COINS = {"USDCUSDT", "BTCDOMUSDT", "DEFIUSDT", "BLUEBIRDUSDT", "FOOTBALLUSDT", "PAXGUSDT",
             "XAUTUSDT"}  # fmt: skip


# --- the data ---------------------------------------------------------------------------------


def coins(root: Path) -> list[str]:
    """The perpetuals on coins: listed with a coin underlying, or gone from the list; not the
    seven that are not a coin's own price."""
    um = root / "um"
    files = sorted(f.stem for f in (um / "klines1d").glob("*.csv") if f.stem not in NOT_COINS)
    if not (um / "universe.csv").exists():
        return files
    with (um / "universe.csv").open(newline="") as f:
        keep = {r["symbol"] for r in csv.DictReader(f)
                if (r.get("underlying_type") or "").upper() in ("", "COIN")}  # fmt: skip
    if (um / "gone.csv").exists():
        with (um / "gone.csv").open(newline="") as f:
            keep |= {r["symbol"] for r in csv.DictReader(f)}
    return [s for s in files if s in keep]


def day_index(first: str, last: str) -> tuple[list[str], int]:
    d0 = dt.date.fromisoformat(first)
    n = (dt.date.fromisoformat(last) - d0).days + 1
    return [(d0 + dt.timedelta(days=k)).isoformat() for k in range(n)], (d0 - dt.date(1970, 1, 1)).days


def load(root: Path, first: str, last: str):
    """Daily closes, quote volumes, funding a day (summed settlements) and the crowd's ratio,
    days x symbols, from 40 days before `first` (the signals' windows) to `last`."""
    start = (dt.date.fromisoformat(first) - dt.timedelta(days=40)).isoformat()
    dates, day0 = day_index(start, last)
    syms = coins(root)
    n, m = len(dates), len(syms)
    close, qvol = np.full((n, m), np.nan), np.full((n, m), np.nan)
    funding, ratio = np.full((n, m), np.nan), np.full((n, m), np.nan)
    row = {d: i for i, d in enumerate(dates)}
    for j, s in enumerate(syms):
        with (root / "um" / "klines1d" / f"{s}.csv").open(newline="") as f:
            for r in csv.DictReader(f):
                i = int(r["open_time"]) // DAY - day0
                if 0 <= i < n:
                    close[i, j], qvol[i, j] = float(r["close"]), float(r["quote_volume"])
        fr = root / "um" / "fundingRate" / s / f"{s}-fundingRate.csv"
        if fr.exists():
            funding[:, j] = 0.0
            with fr.open(newline="") as f:
                for r in csv.DictReader(f):
                    i = int(r["funding_time"]) // DAY - day0
                    if 0 <= i < n:
                        funding[i, j] += float(r["funding_rate"])
        folder = root / "um" / "metrics" / s
        if folder.is_dir():
            for d, i in row.items():
                z = folder / f"{s}-metrics-{d}.zip"
                if z.exists():
                    ratio[i, j] = last_reading(z)
    return dates, syms, close, qvol, funding, ratio


def last_reading(z: Path) -> float:
    with zipfile.ZipFile(z) as f:
        text = f.read(next(x for x in f.namelist() if x.endswith(".csv"))).decode()
    rows = sorted(csv.DictReader(io.StringIO(text)), key=lambda r: r.get("create_time", ""))
    vals = [float(r["count_long_short_ratio"]) for r in rows if r.get("count_long_short_ratio")]
    return vals[-1] if vals else np.nan


def hour_returns(root: Path, dates: list[str], syms: list[str], hours: int) -> np.ndarray:
    """A long's day traded `hours` after each close: from the open of that hour's bar after one
    close to that after the next (um/klines/<SYMBOL>/1h), less the funding settled between."""
    day0 = (dt.date.fromisoformat(dates[0]) - dt.date(1970, 1, 1)).days
    n, m = len(dates), len(syms)
    price, fund = np.full((n, m), np.nan), np.zeros((n, m))
    for j, s in enumerate(syms):
        opens = {}
        for z in sorted((root / "um" / "klines" / s / "1h").glob(f"{s}-1h-*.zip")):
            with zipfile.ZipFile(z) as f:
                text = f.read(next(x for x in f.namelist() if x.endswith(".csv"))).decode()
            for r in csv.reader(io.StringIO(text)):
                if r and r[0].isdigit():
                    t = int(r[0])
                    t = t // 1000 if t > 10**14 else t  # microseconds from 2025 on
                    opens[t // HOUR] = float(r[1])
        for i in range(n):
            price[i, j] = opens.get((day0 + 1 + i) * 24 + hours, np.nan)
        fr = root / "um" / "fundingRate" / s / f"{s}-fundingRate.csv"
        if fr.exists():
            with fr.open(newline="") as f:
                for r in csv.DictReader(f):
                    i = (int(r["funding_time"]) - hours * HOUR) // DAY - day0
                    if 0 <= i < n:
                        fund[i, j] += float(r["funding_rate"])
    before = np.vstack([np.full((1, m), np.nan), price[:-1]])
    return price / before - 1 - fund


# --- the rule ---------------------------------------------------------------------------------


def trailing_mean(a: np.ndarray, k: int) -> np.ndarray:
    """The mean of the last k rows, NaN unless all are there; each window summed on its own."""
    out = np.full(a.shape, np.nan)
    if len(a) >= k:
        last = len(a) - k + 1
        s = a[:last].astype(float)
        for t in range(1, k):
            s = s + a[t : t + last]
        out[k - 1 :] = s / k
    return out


def universe(close: np.ndarray, qvol: np.ndarray) -> np.ndarray:
    liq = trailing_mean(qvol, 30)
    before = np.vstack([np.full((30, close.shape[1]), np.nan), close[:-30]])
    ok = np.isfinite(close) & np.isfinite(before) & np.isfinite(liq)
    out = np.zeros(close.shape, dtype=bool)
    for i in range(len(close)):
        idx = np.flatnonzero(ok[i])
        if len(idx):
            out[i, idx[np.argsort(-liq[i, idx], kind="stable")[:TOP]]] = True
    return out


def pick(x: np.ndarray, inu: np.ndarray) -> np.ndarray:
    """One rebalance: long strictly above the 80th percentile of x, short strictly below the
    20th, half the capital a side; nothing unless both sides have a coin."""
    w = np.zeros(len(x))
    idx = np.flatnonzero(inu & np.isfinite(x))
    if len(idx):
        v = x[idx]
        longs, shorts = idx[v > np.quantile(v, 1 - Q)], idx[v < np.quantile(v, Q)]
        if len(longs) and len(shorts):
            w[longs], w[shorts] = 0.5 / len(longs), -0.5 / len(shorts)
    return w


def holdings(x: np.ndarray, inu: np.ndarray, start: int) -> tuple[np.ndarray, np.ndarray]:
    """Seven portfolios, the k-th rebalanced every 7 days from `start + k`, a seventh each:
    the weights held over each day (decided at the close before) and the weight traded."""
    n, m = x.shape
    held, traded = np.zeros((n, m)), np.zeros(n)
    for k in range(HOLD):
        w = np.zeros(m)
        for i in range(start + k, n - 1):
            if (i - start - k) % HOLD == 0:
                new = pick(x[i], inu[i])
                traded[i] += np.abs(new - w).sum() / HOLD
                w = new
            held[i + 1] += w / HOLD
    return held, traded


def backtest(root: Path, first: str, last: str, hours: int):
    dates, syms, close, qvol, funding, ratio = load(root, first, last)
    x = -ratio  # the crowd faded: the lowest ratio ranks highest, held long
    inu = universe(close, qvol)
    if hours:
        r = hour_returns(root, dates, syms, hours)
    else:
        r = close / np.vstack([np.full((1, len(syms)), np.nan), close[:-1]]) - 1 - np.nan_to_num(funding)
    start = dates.index(first)
    held, traded = holdings(x, inu, start)
    net = (held * np.nan_to_num(r)).sum(axis=1) - traded * COST_BP / 2 / 1e4
    return dates[start:], net[start:], held, syms


def today(root: Path) -> None:
    """What to hold over the day after the last close in the data (as the shadow decides it:
    an API reading in live.csv where the close's file is not out yet)."""
    files = sorted((root / "um" / "klines1d").glob("*.csv"))
    last = max(dt.date(1970, 1, 1) + dt.timedelta(days=int(line.split(",")[0]) // DAY)
               for f in files for line in f.read_text().splitlines()[1:] if line)  # fmt: skip
    close_day = last.isoformat()
    first = (last - dt.timedelta(days=4 * HOLD + 10)).isoformat()
    dates, syms, close, qvol, _, ratio = load(root, first, close_day)
    for j, s in enumerate(syms):
        live = root / "um" / "metrics" / s / "live.csv"
        if live.exists():
            with live.open(newline="") as f:
                for r in csv.DictReader(f):
                    if r["day"] in dates and not np.isfinite(ratio[dates.index(r["day"]), j]):
                        ratio[dates.index(r["day"]), j] = float(r["count_long_short_ratio"])
    x = np.vstack([-ratio, np.full((1, len(syms)), np.nan)])
    inu = np.vstack([universe(close, qvol), np.zeros((1, len(syms)), dtype=bool)])
    held, _ = holdings(x, inu, 0)
    w = held[len(dates)]
    print(f"after the close of {close_day}, to trade at {last + dt.timedelta(days=1)} 01:00 UTC:")
    for j in np.argsort(-w):
        if w[j]:
            print(f"  {syms[j]:<16}{w[j]:+.4f}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("root", type=Path)
    p.add_argument("--from", dest="first")
    p.add_argument("--to")
    p.add_argument("--hours", type=int, default=1)
    p.add_argument("--today", action="store_true")
    p.add_argument("--check", action="store_true", help="against marketlab, inside the repository")
    a = p.parse_args()
    if a.today:
        today(a.root)
        return
    dates, net, _, _ = backtest(a.root, a.first, a.to, a.hours)
    month = np.array([d[:7] for d in dates])
    sums = np.array([net[month == m].sum() for m in dict.fromkeys(month)])
    cum = np.cumsum(net)
    dd = (np.maximum.accumulate(np.concatenate([[0.0], cum]))[1:] - cum).max()
    print(f"{a.first} .. {a.to}, {a.hours} h after the close: {net.mean() * 365 * 100:+.1f}% a year, "
          f"Sharpe from months {sums.mean() / sums.std(ddof=1) * 12**0.5:.2f}, worst drawdown {dd * 100:.1f}%")
    for y in dict.fromkeys(d[:4] for d in dates):
        print(f"  {y}: {sum(v for d, v in zip(dates, net, strict=True) if d[:4] == y) * 100:+.1f}%")
    if a.check:
        from marketlab import positioning as pos
        from marketlab import xsection as xs
        from marketlab import xsection_kind as xk

        held_out = a.to > xs.DEV_END
        panel = xs.load(a.root, a.first, a.to, held_out=held_out)
        rule = xk.Rule("crowd", HOLD, TOP, Q, a.hours, True)
        want = xk.follow(panel, rule, a.first, COST_BP, {}, a.root, held_out)
        same = np.allclose(net, want.net, rtol=0, atol=1e-12)
        print(f"marketlab's {len(want.net)} days: {'the same' if same else 'NOT THE SAME'} "
              f"(largest difference {np.abs(net - want.net).max():.2e})")
        assert pos  # the signal marketlab read


if __name__ == "__main__":
    main()
