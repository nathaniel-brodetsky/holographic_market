#!/usr/bin/env python3
"""
xvenue_arb.py -- first honest measurement of cross-venue edge for HMA V3.

Same asset (BTC perpetual), three venues (Binance USDS-M, Bybit linear,
OKX swap), real top-of-book quotes from Tardis.dev (see
infra/tardis_free_days.py). For every ordered venue pair (buy A, sell B):

PART 1 -- Instant arbitrage ("is there free money on the screen?")
  edge_AB(t) = ln(bid_B / ask_A) in bps: profit of buying A's ask and
  selling B's bid right now, before fees. Reports how often and for how
  long edge_AB exceeds the entry fees (fA+fB) and the full round-trip
  fees (2*(fA+fB)), and how many of those episodes last longer than a
  given reaction latency (the "decay test").

PART 2 -- Basis reversion, simulated causally with executable prices
  Perpetuals on different venues trade at a small, slowly varying basis.
  mu_AB(t) is a causal EWMA of the mid basis ln(mid_B/mid_A). Signal when
  the EXECUTABLE edge exceeds its normal level by theta:
      edge_AB(t) - mu_AB(t) >= theta
  Entry: IOC on both legs at the signal-time prices, arriving after a
  latency L. A leg fills only if its price is still available at arrival.
  One leg filled, other missed -> the filled leg is unwound at market.
  Exit: as soon as the position can be closed (crossing both spreads) for
  a gross profit >= round-trip fees + min_profit, otherwise at timeout.
  All taker fees per venue from the ALPHAWORX DMA fee sheet.
  One open position per pair at a time; no look-ahead anywhere.

Usage:
  python research/xvenue_arb.py                      # all days in ~/hma_data/tardis
  python research/xvenue_arb.py --dates 2026-10-01
  python research/xvenue_arb.py --thetas 1,2,4,8 --latencies-ms 5,50 --timeout-s 60
  python research/xvenue_arb.py --clock exchange     # use exchange timestamps
  python research/xvenue_arb.py --fees binance-futures=0,bybit=-0.5,okex-swap=-0.5   # maker what-if

Output: printed report + <out>/xvenue_trades.csv + <out>/xvenue_summary.csv
"""
from __future__ import annotations

import argparse
import itertools
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

VENUES = ["binance-futures", "bybit", "okex-swap"]          # default set; --venues selects others
SYMBOL = {"binance-futures": "BTCUSDT", "bybit": "BTCUSDT", "okex-swap": "BTC-USDT-SWAP",
          "gate-io-futures": "BTC_USDT", "huobi-dm-linear-swap": "BTC-USDT", "bitget-futures": "BTCUSDT",
          "bitmex": "XBTUSD", "hyperliquid": "BTC"}
SHORT = {"binance-futures": "BIN", "bybit": "BYB", "okex-swap": "OKX", "gate-io-futures": "GATE",
         "huobi-dm-linear-swap": "HTX", "bitget-futures": "BITG", "bitmex": "BMEX", "hyperliquid": "HL"}
# Futures TAKER fees per fill, bps -- ALPHAWORX_DMA_FEES_1.0.1.xlsx
TAKER_BPS = {"binance-futures": 1.76, "bybit": 2.40, "okex-swap": 1.50,
             "gate-io-futures": 1.80, "huobi-dm-linear-swap": 2.70, "bitmex": 2.70,
             # NOT in the DMA sheet -- assumed public entry-tier taker fees, override with --fees
             "bitget-futures": 6.00, "hyperliquid": 4.50}
FEE_ASSUMED = {"bitget-futures", "hyperliquid"}


# ── data ─────────────────────────────────────────────────────────────────────

def load_quotes(root: Path, venue: str, day: str, clock: str, dtype: str = "quotes") -> pd.DataFrame:
    """dtype: 'quotes' (Tardis top of book rebuilt from the L2 stream) or 'book_ticker'
    (the exchange's native best-bid/offer channel, e.g. Binance bookTicker)."""
    f = root / venue / dtype / f"{day}_{SYMBOL[venue]}.csv.gz"
    if not f.exists():
        raise FileNotFoundError(f)
    col = "local_timestamp" if clock == "local" else "timestamp"
    df = pd.read_csv(f, usecols=[col, "bid_price", "ask_price", "bid_amount", "ask_amount"],
                     dtype={col: np.int64, "bid_price": np.float64, "ask_price": np.float64,
                            "bid_amount": np.float64, "ask_amount": np.float64})
    df = df.dropna()
    df = df[(df.bid_price > 0) & (df.ask_price > df.bid_price)]
    df = df.rename(columns={col: "ts"}).sort_values("ts", kind="stable")
    # keep the last quote per timestamp
    df = df.drop_duplicates("ts", keep="last").reset_index(drop=True)
    return df


class Book:
    """Quotes of all venues aligned on the union of their timestamps
    (each venue forward-filled: its last quote at or before t)."""

    def __init__(self, quotes: dict[str, pd.DataFrame]):
        self.venues = list(quotes)
        t = np.unique(np.concatenate([q.ts.to_numpy() for q in quotes.values()]))
        start = max(q.ts.iloc[0] for q in quotes.values())   # all venues have a quote
        self.t = t[t >= start]
        self.bid, self.ask, self.qts = {}, {}, {}
        for v, q in quotes.items():
            idx = np.searchsorted(q.ts.to_numpy(), self.t, side="right") - 1
            self.bid[v] = q.bid_price.to_numpy()[idx]
            self.ask[v] = q.ask_price.to_numpy()[idx]
            self.qts[v] = q.ts.to_numpy()[idx]          # time of the quote in force (for staleness)
        # time each union row stays current (for time-weighted stats)
        self.dt = np.diff(self.t, append=self.t[-1])

    def fresh(self, a: str, b: str, max_age_us: int | None) -> np.ndarray | bool:
        """True where both venues' quotes are at most max_age_us old (None = no filter)."""
        if max_age_us is None:
            return True
        return ((self.t - self.qts[a]) <= max_age_us) & ((self.t - self.qts[b]) <= max_age_us)

    def at(self, ts_us: int) -> int:
        """index of the last row at or before ts_us"""
        return int(np.searchsorted(self.t, ts_us, side="right") - 1)

    def first_at_or_after(self, ts_us: int) -> int:
        return int(np.searchsorted(self.t, ts_us, side="left"))


def ewma_causal(t_us: np.ndarray, x: np.ndarray, halflife_s: float, grid_ms: int = 100) -> np.ndarray:
    """Causal time-based EWMA of x(t), evaluated at every t. Computed on a
    regular grid (value at grid point g uses only samples at or before g)
    and mapped back to each t via the last grid point at or before t."""
    g = np.arange(t_us[0], t_us[-1] + 1, grid_ms * 1000, dtype=np.int64)
    xg = x[np.searchsorted(t_us, g, side="right") - 1]
    span = halflife_s * 1000.0 / grid_ms
    mu_g = pd.Series(xg).ewm(halflife=span, adjust=False).mean().to_numpy()
    return mu_g[np.searchsorted(g, t_us, side="right") - 1]


# ── part 1: instant arbitrage ────────────────────────────────────────────────

def runs(mask: np.ndarray):
    """(start, end_exclusive) index pairs of consecutive True runs"""
    if not mask.any():
        return np.empty(0, np.int64), np.empty(0, np.int64)
    d = np.diff(mask.astype(np.int8), prepend=0, append=0)
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


def instant_arb(book: Book, a: str, b: str, fees: dict, latencies_ms: list[int],
                max_age_us: int | None = None) -> dict:
    edge = np.log(book.bid[b] / book.ask[a]) * 1e4
    fresh = book.fresh(a, b, max_age_us)
    total_time = float(book.t[-1] - book.t[0])
    fe = fees[a] + fees[b]
    out = {"pair": f"buy {SHORT[a]} / sell {SHORT[b]}", "buy": SHORT[a], "sell": SHORT[b],
           "edge_p50": float(np.median(edge)),
           "edge_p99": float(np.percentile(edge, 99)), "edge_max": float(edge.max())}
    # gt10bp: fee-independent size of dislocations (comparable across venues whatever their fees)
    for label, hurdle in (("gt0", 0.0), ("gt_entry_fees", fe), ("gt_roundtrip_fees", 2 * fe), ("gt10bp", 10.0)):
        m = (edge > hurdle) & fresh
        s, e = runs(m)
        t_end = book.t[np.minimum(e, len(book.t) - 1)]
        dur_ms = (t_end - book.t[s]) / 1000.0
        out[f"{label}_time_pct"] = 100.0 * float(book.dt[m].sum()) / total_time if total_time else 0.0
        out[f"{label}_episodes"] = int(len(s))
        out[f"{label}_dur_p50_ms"] = float(np.median(dur_ms)) if len(s) else 0.0
        out[f"{label}_dur_p90_ms"] = float(np.percentile(dur_ms, 90)) if len(s) else 0.0
        for L in latencies_ms:
            out[f"{label}_episodes_ge_{L}ms"] = int((dur_ms >= L).sum())
    return out


# ── part 2: basis reversion with executable prices ──────────────────────────

def simulate_pair(book: Book, a: str, b: str, fees: dict, theta: float, latency_ms: float,
                  timeout_s: float, min_profit: float, mu: np.ndarray, warmup_s: float,
                  day: str, max_age_us: int | None = None) -> list[dict]:
    t = book.t
    bid_a, ask_a, bid_b, ask_b = book.bid[a], book.ask[a], book.bid[b], book.ask[b]
    edge = np.log(bid_b / ask_a) * 1e4
    signal = (edge - mu) >= theta
    signal &= t >= t[0] + int(warmup_s * 1e6)
    signal &= book.fresh(a, b, max_age_us)          # no signal on a stale quote (frozen feed)
    sig_idx = np.flatnonzero(signal)
    rt_fees = 2.0 * (fees[a] + fees[b])
    lat_us = int(latency_ms * 1000)
    to_us = int(timeout_s * 1e6)
    trades = []
    cursor_t = -1
    k = 0
    while k < len(sig_idx):
        i = sig_idx[k]
        if t[i] <= cursor_t:
            k = int(np.searchsorted(sig_idx, np.searchsorted(t, cursor_t, side="right")))
            continue
        j = book.first_at_or_after(t[i] + lat_us)          # orders arrive
        if j >= len(t):
            break
        pa, pb = ask_a[i], bid_b[i]                        # IOC limits = signal-time prices
        fill_a = ask_a[j] <= pa
        fill_b = bid_b[j] >= pb
        base = {"day": day, "pair": f"{SHORT[a]}>{SHORT[b]}", "theta": theta,
                "latency_ms": latency_ms, "signal_ts": int(t[i]), "signal_edge": float(edge[i]),
                "signal_dev": float(edge[i] - mu[i])}
        if not fill_a and not fill_b:
            trades.append({**base, "outcome": "missed", "gross": 0.0, "net": 0.0, "hold_ms": 0.0,
                           "entry_ts": int(t[j]), "exit_ts": int(t[j])})
            cursor_t = t[j]
            k += 1
            continue
        if fill_a != fill_b:
            # leg risk: unwind the filled leg at market immediately
            if fill_a:
                g = math.log(bid_a[j] / pa) * 1e4
                net = g - 2 * fees[a]
            else:
                g = math.log(pb / ask_b[j]) * 1e4
                net = g - 2 * fees[b]
            trades.append({**base, "outcome": "one_leg", "gross": g, "net": net, "hold_ms": 0.0,
                           "entry_ts": int(t[j]), "exit_ts": int(t[j])})
            cursor_t = t[j]
            k += 1
            continue
        # both legs filled: long A @pa, short B @pb. Mark to closing prices.
        end = int(np.searchsorted(t, t[j] + to_us, side="right"))
        end = max(end, j + 1)
        seg = slice(j, min(end, len(t)))
        mark = (np.log(bid_a[seg] / pa) + np.log(pb / ask_b[seg])) * 1e4
        hit = np.flatnonzero(mark >= rt_fees + min_profit)
        if len(hit):
            x = j + int(hit[0]); outcome = "target"
        else:
            x = min(end, len(t)) - 1; outcome = "timeout"
        gross = float(mark[x - j])
        trades.append({**base, "outcome": outcome, "gross": gross, "net": gross - rt_fees,
                       "hold_ms": (t[x] - t[j]) / 1000.0,
                       "entry_ts": int(t[j]), "exit_ts": int(t[x])})
        cursor_t = t[x]
        k += 1
    return trades


# ── driver ───────────────────────────────────────────────────────────────────

def parse_fees(s: str | None) -> dict:
    fees = dict(TAKER_BPS)
    if s:
        for kv in s.split(","):
            k, v = kv.split("=")
            if k.strip() not in fees:
                sys.exit(f"unknown venue in --fees: {k}")
            fees[k.strip()] = float(v)
    return fees


def main():
    global VENUES
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="~/hma_data/tardis")
    ap.add_argument("--venues", default=",".join(VENUES),
                    help=f"comma list (default: the three majors); available: {', '.join(SYMBOL)}")
    ap.add_argument("--dates", help="comma list YYYY-MM-DD (default: every day with all selected venues)")
    ap.add_argument("--clock", choices=["local", "exchange"], default="local")
    ap.add_argument("--thetas", default="1,2,3,5,8")
    ap.add_argument("--latencies-ms", default="5,50")
    ap.add_argument("--timeout-s", type=float, default=60.0)
    ap.add_argument("--halflife-s", type=float, default=300.0)
    ap.add_argument("--warmup-s", type=float, default=1800.0)
    ap.add_argument("--min-profit", type=float, default=0.0, help="bps above round-trip fees to take profit")
    ap.add_argument("--fees", help="override per-fill fees in bps, e.g. bybit=-0.5,okex-swap=-0.5")
    ap.add_argument("--max-age-ms", type=float,
                    help="ignore moments where either venue's quote is older than this (frozen feeds)")
    ap.add_argument("--book-ticker", default="",
                    help="venues to load from the native book_ticker channel instead of L2-derived quotes, "
                         "e.g. binance-futures")
    ap.add_argument("--out", default="~/hma_data/results")
    args = ap.parse_args()

    VENUES = [v.strip() for v in args.venues.split(",") if v.strip()]
    for v in VENUES:
        if v not in SYMBOL:
            sys.exit(f"unknown venue {v}; available: {', '.join(SYMBOL)}")
    root = Path(args.data).expanduser()
    out = Path(args.out).expanduser(); out.mkdir(parents=True, exist_ok=True)
    bt_venues = {v.strip() for v in args.book_ticker.split(",") if v.strip()}
    max_age_us = None if args.max_age_ms is None else int(args.max_age_ms * 1000)
    fees = parse_fees(args.fees)
    thetas = [float(x) for x in args.thetas.split(",")]
    lats = [float(x) for x in args.latencies_ms.split(",")]
    if args.dates:
        days = [d.strip() for d in args.dates.split(",")]
    else:
        sets = [{p.name[:10] for p in (root / v / ("book_ticker" if v in bt_venues else "quotes")).glob("*.csv.gz")}
                for v in VENUES]
        days = sorted(set.intersection(*sets))
    if not days:
        sys.exit(f"no days with quotes for all venues under {root}")

    print(f"venues={[SHORT[v] for v in VENUES]}  days={days}  clock={args.clock}")
    print(f"quote source: " + ", ".join(f"{SHORT[v]} {'book_ticker' if v in bt_venues else 'quotes(L2)'}" for v in VENUES)
          + f"  |  max quote age: {'off' if max_age_us is None else f'{args.max_age_ms:g} ms'}")
    print("taker fees bps/fill: " + ", ".join(f"{SHORT[v]} {fees[v]:g}{' (ASSUMED)' if v in FEE_ASSUMED else ''}"
                                             for v in VENUES))
    print(f"thetas={thetas}  latencies_ms={lats}  timeout={args.timeout_s}s  "
          f"basis halflife={args.halflife_s}s  warmup={args.warmup_s}s")

    pairs = list(itertools.permutations(VENUES, 2))
    inst_rows, trades = [], []
    for day in days:
        print(f"\n=== {day}: loading quotes ...", flush=True)
        quotes = {v: load_quotes(root, v, day, args.clock,
                                 "book_ticker" if v in bt_venues else "quotes") for v in VENUES}
        for v, q in quotes.items():
            spr = ((q.ask_price - q.bid_price) / ((q.ask_price + q.bid_price) / 2) * 1e4)
            print(f"  {SHORT[v]}: {len(q):>9,} quotes, median spread {spr.median():.3f} bps")
        book = Book(quotes)
        print(f"  aligned rows: {len(book.t):,}")
        for a, b in pairs:
            r = instant_arb(book, a, b, fees, [int(x) for x in lats], max_age_us)
            r["day"] = day
            inst_rows.append(r)
        mids = {v: (book.bid[v] + book.ask[v]) / 2 for v in VENUES}
        for a, b in pairs:
            basis = np.log(mids[b] / mids[a]) * 1e4
            mu = ewma_causal(book.t, basis, args.halflife_s)
            for th in thetas:
                for L in lats:
                    trades += simulate_pair(book, a, b, fees, th, L, args.timeout_s,
                                            args.min_profit, mu, args.warmup_s, day, max_age_us)
        print(f"  simulated; trades so far: {len(trades):,}", flush=True)

    # ── report part 1
    inst = pd.DataFrame(inst_rows)
    print("\n" + "═" * 100)
    print(" PART 1 — INSTANT CROSS-VENUE ARBITRAGE (gross edge = ln(bid_sell / ask_buy), bps)")
    print("═" * 100)
    g = inst.groupby("pair")
    cols = ["edge_p50", "edge_p99", "edge_max", "gt0_time_pct", "gt_entry_fees_time_pct",
            "gt_entry_fees_episodes", "gt_entry_fees_dur_p50_ms", "gt_roundtrip_fees_episodes"]
    cols += [f"gt_entry_fees_episodes_ge_{int(L)}ms" for L in lats]
    summ1 = g[cols].agg({c: ("sum" if "episodes" in c else "mean") for c in cols})
    with pd.option_context("display.width", 200, "display.max_columns", 50, "display.float_format", "{:.3f}".format):
        print(summ1.to_string())
    print("  *_time_pct: share of time the condition holds;  *_episodes: count over all days;")
    print("  dur_p50: median episode length;  _ge_Lms: episodes lasting at least L ms (capturable at that latency)")

    # per-venue view, fee-independent: how often / how long is this venue >= 10 bp off another one?
    if len(VENUES) > 3:
        rows_v = []
        for v in VENUES:
            sv = SHORT[v]
            cheap = inst[inst.buy == sv]
            rich = inst[inst.sell == sv]
            both = pd.concat([cheap, rich])
            rows_v.append({"venue": sv, "fee_bp": fees[v],
                           "≥10bp episodes (cheap side)": int(cheap.gt10bp_episodes.sum()),
                           "≥10bp episodes (rich side)": int(rich.gt10bp_episodes.sum()),
                           "≥10bp median dur ms": float(both.loc[both.gt10bp_episodes > 0, "gt10bp_dur_p50_ms"].median())
                           if (both.gt10bp_episodes > 0).any() else 0.0,
                           "≥10bp lasting ≥50ms": int(both[f"gt10bp_episodes_ge_{int(lats[-1])}ms"].sum())
                           if f"gt10bp_episodes_ge_{int(lats[-1])}ms" in both else 0,
                           "> round-trip fees episodes": int(both.gt_roundtrip_fees_episodes.sum())})
        print("\n-- per venue (each venue vs all others; fee-independent ≥10 bp dislocations) --")
        with pd.option_context("display.width", 200, "display.float_format", "{:.1f}".format):
            print(pd.DataFrame(rows_v).sort_values("≥10bp episodes (cheap side)", ascending=False).to_string(index=False))
        print(f"  last 'lasting' column uses the largest --latencies-ms value ({int(lats[-1])} ms)")

    # ── report part 2
    print("\n" + "═" * 100)
    print(" PART 2 — BASIS REVERSION, CAUSAL, IOC ENTRY AT SIGNAL PRICES, TAKER FEES BOTH WAYS")
    print("═" * 100)
    td = pd.DataFrame(trades)
    if td.empty:
        print("  no signals at any theta")
    else:
        td.to_csv(out / "xvenue_trades.csv", index=False)
        done = td[td.outcome.isin(["target", "timeout", "one_leg"])]

        def agg(x):
            filled = x[x.outcome.isin(["target", "timeout"])]
            return pd.Series({
                "signals": len(x),
                "fill%": 100 * len(filled) / max(len(x), 1),
                "one_leg%": 100 * (x.outcome == "one_leg").mean(),
                "trades": len(filled),
                "gross_bps": filled.gross.mean() if len(filled) else np.nan,
                "net_bps": x[x.outcome != "missed"].net.mean() if (x.outcome != "missed").any() else np.nan,
                "win%": 100 * (x[x.outcome != "missed"].net > 0).mean() if (x.outcome != "missed").any() else np.nan,
                "target%": 100 * (filled.outcome == "target").mean() if len(filled) else np.nan,
                "hold_p50_s": filled.hold_ms.median() / 1000 if len(filled) else np.nan,
                "sum_net_bps": x.net.sum(),
                "per_day_net": x.net.sum() / len(days),
            })
        summ2 = td.groupby(["theta", "latency_ms", "pair"]).apply(agg, include_groups=False)
        tot = td.groupby(["theta", "latency_ms"]).apply(agg, include_groups=False)
        with pd.option_context("display.width", 220, "display.max_columns", 50, "display.max_rows", 500,
                               "display.float_format", "{:.2f}".format):
            print("\n-- all pairs combined --")
            print(tot.to_string())
            print("\n-- by pair --")
            print(summ2.to_string())
        summ2.to_csv(out / "xvenue_summary.csv")
        print(f"\n  per-trade detail: {out / 'xvenue_trades.csv'}")
        print(f"  summary:          {out / 'xvenue_summary.csv'}")
    inst.to_csv(out / "xvenue_instant.csv", index=False)
    print(f"  instant-arb rows: {out / 'xvenue_instant.csv'}")
    print("\nNOTES: quotes are top-of-book only (size not modelled: assume small clips);"
          "\n       'local' clock = Tardis receive time, which differs by venue location;"
          "\n       rerun with --clock exchange to check that results are not a feed-latency artefact.")


if __name__ == "__main__":
    main()
