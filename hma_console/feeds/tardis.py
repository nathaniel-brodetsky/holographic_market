"""Historical feed: Tardis.dev `quotes` files (see infra/tardis_free_days.py).

Loads the three venues for one day with exactly the same cleaning as
research/xvenue_arb.py (drop empty/crossed quotes, keep the last quote per
timestamp per venue) and yields rows (t, [(venue_idx, bid, ask, bid_sz, ask_sz), ...])
in time order.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..profiles import SYMBOL


def load_venue(root: Path, venue: str, day: str, clock: str, dtype: str = "quotes",
               window: tuple[int, int] | None = None) -> pd.DataFrame:
    """window=(t_lo, t_hi) in us: keep only quotes inside it, reading the file in chunks
    (a native book_ticker day can be 30M rows -- too much to hold whole for a short replay)."""
    f = root / venue / dtype / f"{day}_{SYMBOL[venue]}.csv.gz"
    if not f.exists():
        raise FileNotFoundError(f"{f}  (download: python infra/tardis_free_days.py --dates {day})")
    col = "local_timestamp" if clock == "local" else "timestamp"
    kw = dict(usecols=[col, "bid_price", "ask_price", "bid_amount", "ask_amount"],
              dtype={col: np.int64, "bid_price": np.float64, "ask_price": np.float64,
                     "bid_amount": np.float64, "ask_amount": np.float64})
    if window is None:
        df = pd.read_csv(f, **kw)
    else:
        lo, hi = window
        parts = [c[(c[col] >= lo) & (c[col] <= hi)] for c in pd.read_csv(f, chunksize=2_000_000, **kw)]
        df = pd.concat(parts, ignore_index=True)
    df = df.dropna()
    df = df[(df.bid_price > 0) & (df.ask_price > df.bid_price)]
    df = df.rename(columns={col: "ts"}).sort_values("ts", kind="stable")
    df = df.drop_duplicates("ts", keep="last").reset_index(drop=True)
    return df


class TardisDay:
    def __init__(self, root: str | Path, venues: list[str], day: str, clock: str = "local",
                 book_ticker: set | None = None, window: tuple[int, int] | None = None):
        """book_ticker: venues to read from the native book_ticker channel instead of quotes.
        window: (t_lo, t_hi) us -- load only that part of the day (short replays, demo)."""
        book_ticker = book_ticker or set()
        root = Path(root).expanduser()
        self.day = day
        frames = []
        for i, v in enumerate(venues):
            q = load_venue(root, v, day, clock, "book_ticker" if v in book_ticker else "quotes", window)
            frames.append(pd.DataFrame({"ts": q.ts.to_numpy(), "v": np.full(len(q), i, np.int8),
                                        "bid": q.bid_price.to_numpy(), "ask": q.ask_price.to_numpy(),
                                        "bq": q.bid_amount.to_numpy(), "aq": q.ask_amount.to_numpy()}))
        allq = pd.concat(frames, ignore_index=True).sort_values(["ts", "v"], kind="stable")
        self.ts = allq.ts.to_numpy(np.int64)
        self.v = allq.v.to_numpy(np.int64)
        self.bid = allq.bid.to_numpy()
        self.ask = allq.ask.to_numpy()
        self.bq = allq.bq.to_numpy()
        self.aq = allq.aq.to_numpy()
        # row boundaries: positions where ts changes
        self.starts = np.flatnonzero(np.r_[True, self.ts[1:] != self.ts[:-1]])
        self.ends = np.r_[self.starts[1:], len(self.ts)]
        self.n_quotes = len(self.ts)
        self.n_rows = len(self.starts)
        self.t_first = int(self.ts[0]) if len(self.ts) else 0
        self.t_last = int(self.ts[-1]) if len(self.ts) else 0

    def row_at(self, t_us: int) -> int:
        """index of the first row at or after t_us"""
        return int(np.searchsorted(self.ts[self.starts], t_us, side="left"))

    def rows(self, start_row: int = 0, block: int = 200_000):
        """Yield rows in time order; converts to Python lists one block of rows at a time
        so memory stays flat however long the day is."""
        starts, ends = self.starts, self.ends
        for b0 in range(start_row, self.n_rows, block):
            b1 = min(b0 + block, self.n_rows)
            q0, q1 = int(starts[b0]), int(ends[b1 - 1])
            tsl = self.ts[q0:q1].tolist()
            v, bid, ask = self.v[q0:q1].tolist(), self.bid[q0:q1].tolist(), self.ask[q0:q1].tolist()
            bq, aq = self.bq[q0:q1].tolist(), self.aq[q0:q1].tolist()
            for s, e in zip((starts[b0:b1] - q0).tolist(), (ends[b0:b1] - q0).tolist()):
                yield tsl[s], [(v[k], bid[k], ask[k], bq[k], aq[k]) for k in range(s, e)]
