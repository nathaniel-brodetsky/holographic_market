#!/usr/bin/env python3
"""
xvenue_maker.py -- SPARK-style auto-spreader backtest: passive quote on one
venue, taker hedge on the other.

This is the execution model described for BTS SPARK ("quoting leg" + "lean /
hedge leg"), measured on the same Tardis data as research/xvenue_arb.py.

For every ordered venue pair (Q = quoting venue, H = hedge venue) and both
directions d (+1: buy Q passively / sell H; -1: sell Q passively / buy H):

  basis     mu(t) = causal EWMA of ln(mid_H / mid_Q)            (same as xvenue_arb)
  ENTRY     a post-only limit on Q priced off H's touch so that, if filled
            and hedged at that touch, the position is theta bps away from the
            normal basis:
                d=+1: P = H_bid * exp(-(mu + theta))   (buy Q,  sell H)
                d=-1: P = H_ask * exp(-(mu - theta))   (sell Q, buy H)
            floored/ceiled to the tick, capped one tick inside the opposite touch.
            The quote follows H with a requote tolerance; every new/cancel
            message reaches Q only after the latency L, and the old order stays
            live (and fillable) until then -- this is where adverse selection
            comes from.
  FILL      queue model from Q's trade tape: a trade THROUGH our price fills us;
            trades AT our price first consume the queue ahead of us (visible
            size at the touch when we arrive / when our level becomes the touch;
            the queue only ever shrinks to the visible size), then our clip.
  HEDGE     taker on H, arriving L after the fill, at H's touch then.
            Optional gap trade-out (--gap-bps): if the hedge price is more than
            gap bps worse than the touch at fill time, do not hedge; close the
            Q leg as a taker instead.
  DISTANCE  --hedge-ms D: one-way delay between the server (co-located with Q) and H.
            H's quotes are seen D late (they price our quote), and a hedge sent
            at t executes against H's book at t + D (lookup at t + 2D on the
            delayed stream). D = 0 means both venues in one place.
  EXIT      a passive order on Q (opposite side) priced so that, hedged at H's
            touch, the round trip makes its fees + min_profit; requoted like the
            entry; hedged on H as a taker L after its fill.
            Timeout (--hold-s): close both legs as takers.

Fees per fill (bps; negative = rebate):
  --grid spark : maker -0.2, taker 3.0 on every venue (the SPARK fee grid quoted to us)
  --grid dma   : taker from the ALPHAWORX DMA sheet, maker 0.0 (ASSUMED, not in the sheet)
  --maker / --taker venue=bps,... override either grid.

Size: --clip-btc 0.1,0.5,1 runs each clip (the queue model uses it); --depth charges every
taker leg (hedges, timeout and trade-out exits) its sweep through the top 5 levels of
Tardis book_snapshot_5 at the moment it executes.

Conservative by construction: no queue position better than the visible size,
no fills from book changes without a trade, no partial fills, one position per
pair+direction, hedge always at the touch (small clips), no look-ahead in any
decision (look-ahead only for the 1 s mark-out statistic).

Usage:
  python research/xvenue_maker.py --book-ticker binance-futures --max-age-ms 300
  python research/xvenue_maker.py --thetas 2,4,6,8 --latencies-ms 5,50 --grids spark,dma --gap-bps 5
"""
from __future__ import annotations

import argparse
import itertools
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

sys.path.insert(0, str(Path(__file__).resolve().parent))
from xvenue_arb import SHORT, SYMBOL, TAKER_BPS, ewma_causal, load_quotes  # noqa: E402

VENUES = ["binance-futures", "bybit", "okex-swap"]
TICK = {"binance-futures": 0.1, "bybit": 0.1, "okex-swap": 0.1, "gate-io-futures": 0.1,
        "huobi-dm-linear-swap": 0.1, "bitget-futures": 0.1, "bitmex": 0.5, "hyperliquid": 1.0}
# venues whose Tardis amounts are contracts, not BTC (queue and trade sizes stay in venue units;
# only the clip is converted)
CONTRACT_BTC = {"okex-swap": 0.01}
GRIDS = {
    "spark": ({v: -0.2 for v in TAKER_BPS}, {v: 3.0 for v in TAKER_BPS}),
    "dma": ({v: 0.0 for v in TAKER_BPS}, dict(TAKER_BPS)),
}
OUTCOMES = ["target", "timeout", "tradeout"]


# ── data ─────────────────────────────────────────────────────────────────────

def load_trades(root: Path, venue: str, day: str, clock: str) -> pd.DataFrame:
    f = root / venue / "trades" / f"{day}_{SYMBOL[venue]}.csv.gz"
    if not f.exists():
        raise FileNotFoundError(f"{f}  (download: python infra/tardis_free_days.py --types trades --dates {day})")
    col = "local_timestamp" if clock == "local" else "timestamp"
    df = pd.read_csv(f, usecols=[col, "side", "price", "amount"],
                     dtype={col: np.int64, "side": str, "price": np.float64, "amount": np.float64})
    df = df[df.side.isin(["buy", "sell"]) & (df.price > 0) & (df.amount > 0)]
    df = df.rename(columns={col: "ts"}).sort_values("ts", kind="stable").reset_index(drop=True)
    return df


def align_pair(qq: pd.DataFrame, qh: pd.DataFrame, h_delay_us: int = 0):
    """Q and H quotes on the union of their timestamps (forward-filled).
    h_delay_us: H's quotes reach us this much later (server sits next to Q)."""
    if h_delay_us:
        qh = qh.assign(ts=qh.ts + h_delay_us)
    t = np.unique(np.concatenate([qq.ts.to_numpy(), qh.ts.to_numpy()]))
    t = t[t >= max(qq.ts.iloc[0], qh.ts.iloc[0])]
    out = {"t": t}
    for name, q in (("q", qq), ("h", qh)):
        idx = np.searchsorted(q.ts.to_numpy(), t, side="right") - 1
        out[name + "b"] = q.bid_price.to_numpy()[idx]
        out[name + "a"] = q.ask_price.to_numpy()[idx]
        out[name + "bs"] = q.bid_amount.to_numpy()[idx]
        out[name + "as"] = q.ask_amount.to_numpy()[idx]
        out[name + "ts"] = q.ts.to_numpy()[idx]
    return out


# ── the state machine ────────────────────────────────────────────────────────
# out columns
C_TF, C_CODE, C_GROSS, C_FEES, C_NET, C_SLIP, C_MK1S, C_HOLD, C_DEV, C_EXITWAIT, C_TH1, C_TH2, C_TQ = range(13)
NCOL = 13
# C_TH1 / C_TH2: times the entry / exit taker legs hit H (on H's delayed stream), C_TQ: time of a taker leg on Q


@njit(cache=True)
def _floor_tick(x, tick):
    return math.floor(x / tick + 1e-9) * tick


@njit(cache=True)
def _ceil_tick(x, tick):
    return math.ceil(x / tick - 1e-9) * tick


@njit(cache=True)
def run_maker(t, qb, qa, qbs, qas, hb, ha, mu, ok,
              tt, tp, tsz, tside,
              d, theta, lat_us, hl_us, tick, clip, rq_bps, hold_us, gap_bps, g_exit,
              mQ, tQ, tH, out):
    n = t.shape[0]
    m = tt.shape[0]
    eps = tick * 1e-3
    i = 0
    j = 0
    cur = -1
    # live order on Q
    live = False
    lp = 0.0
    lq = 0.0
    lside = 0
    # in-flight message (new order or cancel); replaces the live order on arrival
    pend = False
    pcancel = False
    pp = 0.0
    parr = 0
    pside = 0
    # strategy phase: 0 quote entry, 1 wait entry hedge, 2 quote exit, 3 wait exit hedge
    phase = 0
    P = 0.0
    Hf = 0.0
    Rf = 0.0
    Xp = 0.0
    tf = 0
    th = 0
    tpos = 0
    th1 = 0
    slip = 0.0
    mk1s = 0.0
    dev = 0.0
    ntr = 0
    nmsg = 0
    nfill = 0
    K = out.shape[0]
    while i < n or j < m:
        is_row = (j >= m) or (i < n and t[i] <= tt[j])
        now = t[i] if is_row else tt[j]

        # message arrival at Q
        if pend and parr <= now and cur >= 0:
            pend = False
            if pcancel:
                live = False
            else:
                live = True
                lp = pp
                lside = pside
                best = qb[cur] if lside == 1 else qa[cur]
                bsz = qbs[cur] if lside == 1 else qas[cur]
                if abs(lp - best) <= eps:
                    lq = bsz                                   # join the touch: behind all visible size
                elif (lside == 1 and lp > best) or (lside == -1 and lp < best):
                    lq = 0.0                                   # new best level, alone
                else:
                    lq = 1e300                                 # behind the touch: only trade-through fills

        # entry hedge arrives at H
        if phase == 1 and now >= th:
            k = np.searchsorted(t, th, side="right") - 1
            Hf = hb[k] if d == 1 else ha[k]
            slip = d * math.log(Hf / Rf) * 1e4
            if gap_bps > 0.0 and slip < -gap_bps:
                xq = qb[k] if d == 1 else qa[k]                # trade out the Q leg as taker
                gross = d * math.log(xq / P) * 1e4
                fees = mQ + tQ
                if ntr < K:
                    out[ntr, C_TF] = tf; out[ntr, C_CODE] = 2; out[ntr, C_GROSS] = gross
                    out[ntr, C_FEES] = fees; out[ntr, C_NET] = gross - fees; out[ntr, C_SLIP] = slip
                    out[ntr, C_MK1S] = mk1s; out[ntr, C_HOLD] = (th - tf) / 1000.0; out[ntr, C_DEV] = dev
                    out[ntr, C_EXITWAIT] = 0.0
                    out[ntr, C_TH1] = 0.0; out[ntr, C_TH2] = 0.0; out[ntr, C_TQ] = th
                ntr += 1
                phase = 0
            else:
                phase = 2
                tpos = th
                th1 = th

        # exit hedge arrives at H
        if phase == 3 and now >= th:
            k = np.searchsorted(t, th, side="right") - 1
            y = ha[k] if d == 1 else hb[k]
            gross = d * (math.log(Xp / P) - math.log(y / Hf)) * 1e4
            fees = 2.0 * (mQ + tH)
            if ntr < K:
                out[ntr, C_TF] = tf; out[ntr, C_CODE] = 0; out[ntr, C_GROSS] = gross
                out[ntr, C_FEES] = fees; out[ntr, C_NET] = gross - fees; out[ntr, C_SLIP] = slip
                out[ntr, C_MK1S] = mk1s; out[ntr, C_HOLD] = (th - tf) / 1000.0; out[ntr, C_DEV] = dev
                out[ntr, C_EXITWAIT] = (th - tpos) / 1000.0
                out[ntr, C_TH1] = th1; out[ntr, C_TH2] = th; out[ntr, C_TQ] = 0.0
            ntr += 1
            phase = 0

        if is_row:
            cur = i
            # timeout: cancel the exit quote, close both legs as takers
            if phase == 2 and now - tpos >= hold_us:
                kq = np.searchsorted(t, now + lat_us, side="right") - 1
                kh = np.searchsorted(t, now + lat_us + hl_us, side="right") - 1
                xq = qb[kq] if d == 1 else qa[kq]
                y = ha[kh] if d == 1 else hb[kh]
                gross = d * (math.log(xq / P) - math.log(y / Hf)) * 1e4
                fees = mQ + tH + tQ + tH
                if ntr < K:
                    out[ntr, C_TF] = tf; out[ntr, C_CODE] = 1; out[ntr, C_GROSS] = gross
                    out[ntr, C_FEES] = fees; out[ntr, C_NET] = gross - fees; out[ntr, C_SLIP] = slip
                    out[ntr, C_MK1S] = mk1s; out[ntr, C_HOLD] = (now - tf) / 1000.0; out[ntr, C_DEV] = dev
                    out[ntr, C_EXITWAIT] = (now - tpos) / 1000.0
                    out[ntr, C_TH1] = th1; out[ntr, C_TH2] = now + lat_us + hl_us; out[ntr, C_TQ] = now + lat_us
                ntr += 1
                live = False
                pend = False
                phase = 0

            want = False
            side = 0
            D = 0.0
            if phase == 0 and ok[i]:
                side = d
                if d == 1:
                    D = hb[i] * math.exp(-(mu[i] + theta) / 1e4)
                else:
                    D = ha[i] * math.exp(-(mu[i] - theta) / 1e4)
                want = True
            elif phase == 2 and ok[i]:
                side = -d
                r = ha[i] if d == 1 else hb[i]
                D = P * (r / Hf) * math.exp(d * g_exit / 1e4)
                want = True
            if want:
                if side == 1:
                    D = min(_floor_tick(D, tick), qa[i] - tick)   # post-only
                else:
                    D = max(_ceil_tick(D, tick), qb[i] + tick)
                has_intent = (pend and not pcancel) or ((not pend) and live)
                ip = pp if pend else lp
                iside = pside if pend else lside
                if (not has_intent) or iside != side or abs(math.log(D / ip)) * 1e4 > rq_bps:
                    pend = True; pcancel = False; pp = D; pside = side; parr = now + lat_us
                    nmsg += 1
            elif phase == 0 or phase == 2:
                if (pend and not pcancel) or ((not pend) and live):
                    pend = True; pcancel = True; parr = now + lat_us
                    nmsg += 1
            # queue can only be as long as the visible size while our level is the touch
            if live:
                best = qb[i] if lside == 1 else qa[i]
                if abs(lp - best) <= eps:
                    bsz = qbs[i] if lside == 1 else qas[i]
                    if bsz < lq:
                        lq = bsz
            i += 1
        else:
            if live and (phase == 0 or phase == 2) and tside[j] == -lside:
                p = tp[j]
                filled = False
                if (lside == 1 and p < lp - eps) or (lside == -1 and p > lp + eps):
                    filled = True
                elif abs(p - lp) <= eps:
                    lq -= tsz[j]
                    if lq <= -clip:
                        filled = True
                if filled:
                    nfill += 1
                    live = False
                    pend = False
                    if phase == 0:
                        P = lp
                        tf = now
                        Rf = hb[cur] if d == 1 else ha[cur]
                        dev = d * math.log(Rf / P) * 1e4 - d * mu[cur]
                        k = np.searchsorted(t, now + 1_000_000, side="right") - 1
                        mk1s = d * math.log(0.5 * (qb[k] + qa[k]) / P) * 1e4
                        th = now + lat_us + hl_us
                        phase = 1
                    else:
                        Xp = lp
                        th = now + lat_us + hl_us
                        phase = 3
            j += 1

    # end of data: close an open position at the last quotes
    if phase == 2 or phase == 3:
        k = n - 1
        xq = (qb[k] if d == 1 else qa[k]) if phase == 2 else Xp
        y = ha[k] if d == 1 else hb[k]
        gross = d * (math.log(xq / P) - math.log(y / Hf)) * 1e4
        fees = (mQ + tH + tQ + tH) if phase == 2 else 2.0 * (mQ + tH)
        if ntr < K:
            out[ntr, C_TF] = tf; out[ntr, C_CODE] = 1; out[ntr, C_GROSS] = gross
            out[ntr, C_FEES] = fees; out[ntr, C_NET] = gross - fees; out[ntr, C_SLIP] = slip
            out[ntr, C_MK1S] = mk1s; out[ntr, C_HOLD] = (t[k] - tf) / 1000.0; out[ntr, C_DEV] = dev
            out[ntr, C_EXITWAIT] = (t[k] - tpos) / 1000.0
            out[ntr, C_TH1] = th1; out[ntr, C_TH2] = t[k]; out[ntr, C_TQ] = t[k] if phase == 2 else 0.0
        ntr += 1
    return min(ntr, K), nmsg, nfill


# ── driver ───────────────────────────────────────────────────────────────────

def parse_override(base: dict, s: str | None) -> dict:
    base = dict(base)
    if s:
        for kv in s.split(","):
            k, v = kv.split("=")
            if k.strip() not in base:
                sys.exit(f"unknown venue: {k}")
            base[k.strip()] = float(v)
    return base


def load_book5_at(root: Path, venue: str, day: str, clock: str, times_us: np.ndarray):
    """Top-5 book in force at each time (last book_snapshot_5 row at or before it).
    Reads the file twice (timestamps, then only the needed rows in chunks) to stay light on memory.
    Returns (bid_px, bid_sz, ask_px, ask_sz), each (len(times), 5); NaN where no snapshot yet."""
    f = root / venue / "book_snapshot_5" / f"{day}_{SYMBOL[venue]}.csv.gz"
    if not f.exists():
        raise FileNotFoundError(f"{f}  (download: python infra/tardis_free_days.py --types book_snapshot_5 --dates {day})")
    col = "local_timestamp" if clock == "local" else "timestamp"
    ts = pd.read_csv(f, usecols=[col], dtype={col: np.int64})[col].to_numpy()
    order = np.argsort(ts, kind="stable")
    pos = np.searchsorted(ts[order], times_us, side="right") - 1
    file_row = np.where(pos >= 0, order[np.maximum(pos, 0)], -1)
    need = np.unique(file_row[file_row >= 0])
    names = [f"{s}[{i}].{k}" for s in ("bids", "asks") for k in ("price", "amount") for i in range(5)]
    got = {}
    off = 0
    for ch in pd.read_csv(f, usecols=names, dtype=np.float64, chunksize=2_000_000):
        sel = need[(need >= off) & (need < off + len(ch))]
        if len(sel):
            vals = ch[names].to_numpy()[sel - off]
            for r, v in zip(sel.tolist(), vals):
                got[r] = v
        off += len(ch)
    out = np.full((len(times_us), 20), np.nan)
    for k, r in enumerate(file_row.tolist()):
        if r >= 0 and r in got:
            out[k] = got[r]
    return out[:, 0:5], out[:, 5:10], out[:, 10:15], out[:, 15:20]


def walk_cost(px: np.ndarray, sz: np.ndarray, size: float, buy: bool):
    """Taker cost in bps vs the touch of sweeping `size` through 5 levels (beyond level 5: at level 5's price,
    flagged). Returns (cost_bps >= 0, short flag, missing flag)."""
    missing = ~np.isfinite(px[:, 0])
    px = np.where(np.isfinite(px), px, 0.0)
    sz = np.where(np.isfinite(sz), sz, 0.0)
    cum = np.cumsum(sz, axis=1)
    take = np.clip(size - (cum - sz), 0.0, sz)
    rem = np.maximum(size - cum[:, -1], 0.0)
    last = np.where(px[:, -1] > 0, px[:, -1], px[:, 0])
    with np.errstate(divide="ignore", invalid="ignore"):
        vwap = ((take * px).sum(1) + rem * last) / size
        cost = np.log(vwap / px[:, 0]) * 1e4 if buy else np.log(px[:, 0] / vwap) * 1e4
    cost = np.where(missing, 0.0, np.maximum(cost, 0.0))
    return cost, (rem > 1e-12) & ~missing, missing


def add_depth_costs(day_rows: list[dict], root: Path, day: str, clock: str, venues: list[str]):
    """Charge every taker leg of the day's round trips its sweep cost through the top 5 levels."""
    legs = []                                        # (row index, venue, time, buy?)
    long_name = {SHORT[v]: v for v in venues}
    for k, r in enumerate(day_rows):
        d, D = r["dir"], int(r["hedge_ms"] * 1000)
        Hv, Qv = long_name[r["hedge"]], long_name[r["quote"]]
        if r["_th1"] > 0:
            legs.append((k, Hv, r["_th1"] - D, d == -1))
        if r["_th2"] > 0:
            legs.append((k, Hv, r["_th2"] - D, d == 1))
        if r["_tq"] > 0:
            legs.append((k, Qv, r["_tq"], d == -1))
    cost = np.zeros(len(day_rows))
    short = np.zeros(len(day_rows), bool)
    miss = np.zeros(len(day_rows), bool)
    if not legs:
        return
    L = pd.DataFrame(legs, columns=["k", "venue", "t", "buy"])
    L["clip"] = [day_rows[k]["clip"] for k in L.k]
    for v, g in L.groupby("venue"):
        bp, bs, ap_, as_ = load_book5_at(root, v, day, clock, g.t.to_numpy(np.int64))
        unit = CONTRACT_BTC.get(v, 1.0)
        for (buy, clip), gg in g.assign(_i=np.arange(len(g))).groupby(["buy", "clip"]):
            ii = gg._i.to_numpy()
            c, sh, ms = walk_cost(ap_[ii] if buy else bp[ii], as_[ii] if buy else bs[ii], clip / unit, bool(buy))
            np.add.at(cost, gg.k.to_numpy(), c)
            short[gg.k.to_numpy()] |= sh
            miss[gg.k.to_numpy()] |= ms
    for k, r in enumerate(day_rows):
        r["depth_cost"] = float(cost[k])
        r["depth_short"] = bool(short[k])
        r["depth_missing"] = bool(miss[k])
        r["net_touch"] = r["net"]
        r["net"] = r["net"] - cost[k]
        r["usd"] = r["net"] / 1e4 * r["clip"] * r["px"]


def summarize(df: pd.DataFrame, by: list[str], n_days: int) -> pd.DataFrame:
    df = df.assign(_tg=100.0 * (df.outcome == "target"), _to=100.0 * (df.outcome == "timeout"),
                   _tr=100.0 * (df.outcome == "tradeout"), _w=100.0 * (df.net > 0))
    g = df.groupby(by, sort=True)
    cols = {
        "trips": g.size(),
        "target%": g._tg.mean(),
        "timeout%": g._to.mean(),
        "tradeout%": g._tr.mean(),
        "markout1s": g.mk1s.mean(),
        "hedge_slip": g.slip.mean(),
        "gross": g.gross.mean(),
        "fees": g.fees.mean(),
    }
    if "depth_cost" in df:
        cols["depth_cost"] = g.depth_cost.mean()
        cols["short%"] = g.depth_short.mean() * 100.0
    cols.update({"net": g.net.mean(), "win%": g._w.mean(), "hold_p50_s": g.hold_ms.median() / 1000.0,
                 "sum_net": g.net.sum()})
    s = pd.DataFrame(cols)
    s["per_day_net"] = s.sum_net / n_days
    s["usd/day"] = g.usd.sum() / n_days
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="~/hma_data/tardis")
    ap.add_argument("--venues", default=",".join(VENUES))
    ap.add_argument("--dates", default="2026-07-01,2026-08-01,2026-09-01,2026-10-01")
    ap.add_argument("--clock", choices=["local", "exchange"], default="local")
    ap.add_argument("--thetas", default="2,4,6,8,10")
    ap.add_argument("--latencies-ms", default="5,50", help="server <-> Q (quote, cancel, fill notice)")
    ap.add_argument("--hedge-ms", default="0", help="one-way server -> H distance, e.g. 0,25 (Tokyo-HK ~25)")
    ap.add_argument("--grids", default="spark,dma")
    ap.add_argument("--maker", help="override maker bps per venue, e.g. binance-futures=-0.5")
    ap.add_argument("--taker", help="override taker bps per venue")
    ap.add_argument("--clip-btc", default="0.01", help="order size in BTC; a list runs each, e.g. 0.1,0.5,1")
    ap.add_argument("--depth", action="store_true",
                    help="charge every taker leg its sweep through the top 5 levels (needs book_snapshot_5)")
    ap.add_argument("--requote-bps", type=float, default=0.5, help="move the quote only if it is off by more")
    ap.add_argument("--hold-s", type=float, default=300.0, help="exit as taker after this")
    ap.add_argument("--min-profit", type=float, default=0.0, help="bps above round-trip fees for the exit quote")
    ap.add_argument("--gap-bps", type=float, default=0.0, help="gap trade-out threshold (0 = always hedge)")
    ap.add_argument("--halflife-s", type=float, default=300.0)
    ap.add_argument("--warmup-s", type=float, default=1800.0)
    ap.add_argument("--max-age-ms", type=float, default=300.0, help="no quoting on quotes older than this")
    ap.add_argument("--book-ticker", default="", help="venues read from native book_ticker, e.g. binance-futures")
    ap.add_argument("--out", default="~/hma_data/results_maker")
    args = ap.parse_args()

    root = Path(args.data).expanduser()
    venues = [v.strip() for v in args.venues.split(",") if v.strip()]
    days = [d.strip() for d in args.dates.split(",") if d.strip()]
    thetas = [float(x) for x in args.thetas.split(",")]
    lats = [float(x) for x in args.latencies_ms.split(",")]
    hms = [float(x) for x in args.hedge_ms.split(",")]
    clips = [float(x) for x in args.clip_btc.split(",")]
    grids = {}
    for gname in [g.strip() for g in args.grids.split(",") if g.strip()]:
        mk, tk = GRIDS[gname]
        grids[gname] = (parse_override(mk, args.maker), parse_override(tk, args.taker))
    bt = {v.strip() for v in args.book_ticker.split(",") if v.strip()}
    max_age_us = int(args.max_age_ms * 1000)
    out_dir = Path(args.out).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"venues={[SHORT[v] for v in venues]}  days={days}  clock={args.clock}")
    print("quote source: " + ", ".join(f"{SHORT[v]} {'book_ticker' if v in bt else 'quotes(L2)'}" for v in venues)
          + f"  |  max quote age {args.max_age_ms:g} ms")
    for gname, (mk, tk) in grids.items():
        print(f"grid {gname:5s}: " + ", ".join(f"{SHORT[v]} mk {mk[v]:+.2f} / tk {tk[v]:.2f}" for v in venues)
              + ("   (maker ASSUMED 0)" if gname == "dma" and not args.maker else ""))
    print(f"thetas={thetas}  latencies_ms={lats}  hedge_ms={hms}  clips={clips} BTC  requote={args.requote_bps} bps  "
          f"hold={args.hold_s:g}s  gap trade-out={'off' if args.gap_bps <= 0 else f'{args.gap_bps:g} bps'}  "
          f"taker legs: {'swept through 5 levels' if args.depth else 'at the touch'}")

    rows = []
    msgs = []
    for day in days:
        t0 = time.time()
        print(f"\n=== {day}: loading ...", flush=True)
        try:
            quotes = {v: load_quotes(root, v, day, args.clock, "book_ticker" if v in bt else "quotes") for v in venues}
            trades = {v: load_trades(root, v, day, args.clock) for v in venues}
        except FileNotFoundError as e:
            print(f"  skip day: {e}")
            continue
        for v in venues:
            print(f"  {SHORT[v]}: {len(quotes[v]):>11,} quotes  {len(trades[v]):>10,} trades")
        day_start = len(rows)
        for (Q, H), hm in itertools.product(itertools.permutations(venues, 2), hms):
            A = align_pair(quotes[Q], quotes[H], int(hm * 1000))
            t = A["t"]
            mu = ewma_causal(t, np.log(((A["hb"] + A["ha"]) / 2) / ((A["qb"] + A["qa"]) / 2)) * 1e4, args.halflife_s)
            ok = ((t - A["qts"]) <= max_age_us) & ((t - A["hts"]) <= max_age_us) & (t >= t[0] + int(args.warmup_s * 1e6))
            tr = trades[Q]
            tt = tr.ts.to_numpy(np.int64)
            tp = tr.price.to_numpy(np.float64)
            tsz = tr.amount.to_numpy(np.float64)
            tside = np.where(tr.side.to_numpy() == "buy", 1, -1).astype(np.int8)
            for (gname, (mk, tk)), th_, L, d, cb in itertools.product(grids.items(), thetas, lats, (1, -1), clips):
                g_exit = 2.0 * (mk[Q] + tk[H]) + args.min_profit
                buf = np.zeros((200_000, NCOL))
                n, nmsg, nfill = run_maker(t, A["qb"], A["qa"], A["qbs"], A["qas"], A["hb"], A["ha"], mu, ok,
                                           tt, tp, tsz, tside,
                                           d, th_, int(L * 1000), int(2 * hm * 1000), TICK[Q],
                                           cb / CONTRACT_BTC.get(Q, 1.0), args.requote_bps,
                                           int(args.hold_s * 1e6), args.gap_bps, g_exit,
                                           mk[Q], tk[Q], tk[H], buf)
                lab = f"{'buy' if d == 1 else 'sell'} {SHORT[Q]}(mk) / {SHORT[H]}(tk)"
                msgs.append({"grid": gname, "theta": th_, "latency_ms": L, "hedge_ms": hm, "clip": cb, "day": day,
                             "pair": lab, "msgs": nmsg, "fills": nfill})
                fi = np.clip(np.searchsorted(t, buf[:n, C_TF].astype(np.int64), side="right") - 1, 0, len(t) - 1)
                pxs = 0.5 * (A["qb"][fi] + A["qa"][fi])
                for r, px in zip(buf[:n], pxs):
                    rows.append({"day": day, "grid": gname, "theta": th_, "latency_ms": L, "hedge_ms": hm, "clip": cb,
                                 "pair": lab, "quote": SHORT[Q], "hedge": SHORT[H], "dir": d,
                                 "fill_ts": int(r[C_TF]), "outcome": OUTCOMES[int(r[C_CODE])],
                                 "gross": r[C_GROSS], "fees": r[C_FEES], "net": r[C_NET],
                                 "slip": r[C_SLIP], "mk1s": r[C_MK1S], "hold_ms": r[C_HOLD],
                                 "entry_dev": r[C_DEV], "exit_wait_ms": r[C_EXITWAIT], "px": float(px),
                                 "usd": r[C_NET] / 1e4 * cb * float(px),
                                 "_th1": int(r[C_TH1]), "_th2": int(r[C_TH2]), "_tq": int(r[C_TQ])})
            del A, t, mu, ok
        if args.depth and len(rows) > day_start:
            t1 = time.time()
            try:
                add_depth_costs(rows[day_start:], root, day, args.clock, venues)
            except FileNotFoundError as e:
                sys.exit(f"--depth needs top-5 snapshots: {e}")
            print(f"  depth costs from book_snapshot_5 in {time.time() - t1:.0f}s", flush=True)
        del quotes, trades
        print(f"  simulated in {time.time() - t0:.0f}s; round trips so far: {len(rows):,}", flush=True)

    if not rows:
        sys.exit("no round trips (no data, or nothing filled)")
    df = pd.DataFrame(rows).drop(columns=["_th1", "_th2", "_tq"])
    M = pd.DataFrame(msgs)
    n_days = df.day.nunique()
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.float_format", lambda x: f"{x:9.2f}")

    print("\n" + "═" * 110)
    print(" SPARK-STYLE AUTO-SPREADER: PASSIVE QUOTE ON Q, TAKER HEDGE ON H  (bps per round trip)")
    print("═" * 110)
    print("  markout1s : Q mid 1 s after our fill vs our price (negative = we were picked off)")
    print("  hedge_slip: hedge price vs H's touch at the moment of our fill (negative = H moved away)")
    print("  fees      : actual fees paid per round trip (rebates included)")
    if args.depth:
        print("  depth_cost: extra cost of sweeping the clip through H's (and Q's, on taker exits) top 5 levels;")
        print("              net already includes it.  short% = trips where 5 levels were not enough")
    print("  usd/day   : net in USD per day at that clip (all pairs together; one position per pair+direction)")
    key = ["theta", "latency_ms", "hedge_ms", "clip"]
    for gname in grids:
        sub = df[df.grid == gname]
        if sub.empty:
            continue
        print(f"\n-- grid {gname}: all pairs combined --")
        s = summarize(sub, key, n_days)
        mm = M[M.grid == gname].groupby(key)[["msgs", "fills"]].sum() / n_days
        s["msgs/day"] = mm.msgs
        print(s.to_string())
        print(f"\n-- grid {gname}: net bps by day (sum over trips; is it every day or one lucky day?) --")
        print(sub.pivot_table(index=key, columns="day", values="net", aggfunc="sum", fill_value=0.0).to_string())
    for gname in grids:
        sub = df[df.grid == gname]
        if not sub.empty:
            s = summarize(sub, key + ["pair"], n_days)
            s = s[s.trips >= 5]
            print(f"\n-- grid {gname}: best 12 pair/direction cells (>= 5 round trips) --")
            print(s.sort_values("per_day_net", ascending=False).head(12).to_string())
    df.to_csv(out_dir / "maker_trips.csv", index=False)
    M.to_csv(out_dir / "maker_msgs.csv", index=False)
    summarize(df, ["grid"] + key + ["pair"], n_days).to_csv(out_dir / "maker_summary.csv")
    print(f"\n  per-trip detail: {out_dir / 'maker_trips.csv'}")
    print(f"  summary:         {out_dir / 'maker_summary.csv'}")
    print("\nNOTES: queue position is never better than the visible size; no fills without a trade print;")
    print("       " + ("taker legs pay the sweep through 5 levels." if args.depth else
                       "taker legs fill at the touch (use --depth for size).")
          + " A single cell with few trips is noise --")
    print("       look at the combined rows, the per-day table and markout1s (adverse selection) first.")


if __name__ == "__main__":
    main()
