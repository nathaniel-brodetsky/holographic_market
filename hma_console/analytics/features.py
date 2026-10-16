"""
Analytics layer for one day: Hawkes intensities from trades and W2 book-shape
scores from 5-level snapshots, evaluated causally at the moment of a signal.

AnalyticsDay(...).features(t, buy_venue_idx, sell_venue_idx) -> dict
  A = venue we buy on (the cheap one), B = venue we sell on (the rich one)
  hk_endo_sellA  endogenous share of SELL market-order intensity on A
  hk_imbA        (lambda_sell - lambda_buy) / (lambda_sell + lambda_buy) on A
  hk_exciteA     total intensity on A / its baseline (mu_buy + mu_sell)
  hk_imbB, hk_exciteB   same on B
  w2_askA        W2 of A's ask-side shape vs its 60 s baseline, bps
  touchr_askA    log(ask size at touch on A / baseline)
  depth5_askA    BTC on A's 5 ask levels (what we buy into)
  w2_bidB, touchr_bidB, depth5_bidB   same for B's bids (what we sell into)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..profiles import SYMBOL
from .hawkes import HawkesDay, HawkesParams, event_times, fit
from .wasserstein import BookDay

SIZE_MULT = {"okex-swap": 0.01}
SIDES = ("buy", "sell")


def _ts_col(clock: str) -> str:
    return "local_timestamp" if clock == "local" else "timestamp"


def load_trades(root: Path, venue: str, day: str, clock: str) -> dict[str, np.ndarray]:
    f = root / venue / "trades" / f"{day}_{SYMBOL[venue]}.csv.gz"
    if not f.exists():
        raise FileNotFoundError(f"{f}  (download: python infra/tardis_free_days.py --types trades --dates {day})")
    col = _ts_col(clock)
    df = pd.read_csv(f, usecols=[col, "side"], dtype={col: np.int64, "side": "string"})
    return {s: event_times(df.loc[df.side == s, col].to_numpy(np.int64)) for s in SIDES}


def load_book(root: Path, venue: str, day: str, clock: str) -> BookDay:
    f = root / venue / "book_snapshot_5" / f"{day}_{SYMBOL[venue]}.csv.gz"
    if not f.exists():
        raise FileNotFoundError(f"{f}  (download: python infra/tardis_free_days.py --types book_snapshot_5 --dates {day})")
    col = _ts_col(clock)
    cols = [col] + [f"{s}[{i}].{x}" for i in range(5) for s in ("asks", "bids") for x in ("price", "amount")]
    df = pd.read_csv(f, usecols=cols).sort_values(col, kind="stable")
    return BookDay(df, col, SIZE_MULT.get(venue, 1.0))


def fit_day(root: Path, venue: str, day: str, clock: str, cache_dir: Path,
            hours: tuple[int, ...] = (0, 4, 8, 12, 16, 20)) -> dict[str, HawkesParams]:
    """Hawkes MLE per aggressor side on one-hour windows of one day (cached)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cf = cache_dir / f"hawkes_v2_{venue}_{day}_{clock}.json"     # v2: 1 ms events, half-life floor
    if cf.exists():
        d = json.loads(cf.read_text())
        return {s: HawkesParams(**d[s]) for s in SIDES}
    tr = load_trades(root, venue, day, clock)
    d0 = int(pd.Timestamp(day, tz="UTC").value // 1000)
    out = {}
    for s in SIDES:
        wins = []
        for h in hours:
            a, b = d0 + h * 3_600_000_000, d0 + (h + 1) * 3_600_000_000
            ts = tr[s][(tr[s] >= a) & (tr[s] < b)]
            if len(ts) > 50:
                wins.append((ts, a, b))
        out[s] = fit(wins)
    cf.write_text(json.dumps({s: out[s].__dict__ for s in SIDES}, indent=1))
    return out


def combine(params: list[HawkesParams]) -> HawkesParams:
    """Median of per-day fits (used for leave-one-day-out)."""
    return HawkesParams(mu=float(np.median([p.mu for p in params])),
                        alpha=float(np.median([p.alpha for p in params])),
                        beta=float(np.median([p.beta for p in params])),
                        n_events=int(sum(p.n_events for p in params)))


class AnalyticsDay:
    def __init__(self, root, venues: list[str], day: str, clock: str,
                 hawkes_params: dict[str, dict[str, HawkesParams]]):
        root = Path(root).expanduser()
        self.venues = venues
        self.params = hawkes_params
        self.hk = []
        self.books = []
        for v in venues:
            tr = load_trades(root, v, day, clock)
            self.hk.append({s: HawkesDay(tr[s], hawkes_params[v][s]) for s in SIDES})
            self.books.append(load_book(root, v, day, clock))

    def _hawkes(self, i: int, t: int):
        lb, eb = self.hk[i]["buy"].at(t)
        ls, es = self.hk[i]["sell"].at(t)
        mu = self.hk[i]["buy"].p.mu + self.hk[i]["sell"].p.mu
        return {"lam_buy": lb, "lam_sell": ls, "endo_buy": eb, "endo_sell": es,
                "imb": (ls - lb) / (ls + lb), "excite": (lb + ls) / mu}

    def features(self, t: int, a: int, b: int) -> dict:
        ha, hb = self._hawkes(a, t), self._hawkes(b, t)
        ba, bb = self.books[a].at(t, "ask"), self.books[b].at(t, "bid")
        return {"hk_endo_sellA": ha["endo_sell"], "hk_imbA": ha["imb"], "hk_exciteA": ha["excite"],
                "hk_imbB": hb["imb"], "hk_exciteB": hb["excite"],
                "w2_askA": ba["w2"], "touchr_askA": ba["touch_ratio"], "depth5_askA": ba["depth5"],
                "w2_bidB": bb["w2"], "touchr_bidB": bb["touch_ratio"], "depth5_bidB": bb["depth5"]}
