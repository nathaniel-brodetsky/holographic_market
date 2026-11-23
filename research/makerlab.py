#!/usr/bin/env python3
"""
makerlab.py -- passive (maker) execution on Tardis tick data: how often a limit order resting at the touch fills, what
the price does after the fill (markout), what an order-flow-imbalance (OFI) filter keeps, what speed is worth, and what
it costs to enter a position maker-first instead of crossing the spread.

  fills     one order on each side, always re-joining the best price: fills per hour, time to fill, markout at several
            horizons, net of the maker fee; for each latency and OFI filter
  entry     building a position: post at the touch, re-peg, cross the spread if not filled within W seconds; cost per
            side against the mid at the start, next to crossing at once (what the carry book pays per trade)
  impact    how far the mid moves with the net taker flow over windows of minutes to hours, by the flow's size against
            the day's traded value: the square-root-law coefficient Y that carryrisk --impact needs, and how much of
            the move is still there later
  selftest  synthetic books with known answers

  python research/makerlab.py selftest
  python research/makerlab.py fills --venues binance-futures,hyperliquid --symbols ZEC,NEAR,ENA
  python research/makerlab.py fills --latencies-ms 1,10,50,200 --filters none,-1,-0.5,0 --window-ms 1000
  python research/makerlab.py entry --waits-s 5,30,120,600 --every-min 15
  python research/makerlab.py impact --symbols ZEC,NEAR,ENA --windows-min 5,15,60,240

Data: the layout tardis_free_days.py writes, <data>/<exchange>/{quotes,trades}/<YYYY-MM-DD>_<SYMBOL>.csv.gz (Tardis
CSV: quotes = best bid/ask on every change; trades = every trade with the aggressor side; timestamps in microseconds).

Model (one small order, at the back of the queue):
  * an order goes live `latency` after the decision, at the best price on its side then; the queue ahead of it is the
    size displayed there at that moment
  * trades on our side at our price eat the queue ahead; a trade through our price, or the opposite best price reaching
    ours, fills us; displayed size that leaves our level without a trade is cancels, a share `cancel-ahead` of which
    was ahead of us (0 = all behind us, pessimistic; 1 = spread evenly)
  * when a better price appears on our side we cancel and re-join at the new best (after `latency`)
  * OFI over the last `window` (Cont, Kukanov and Stoikov 2014), in units of the average displayed depth: the bid is
    quoted only while OFI >= filter, the ask only while OFI <= -filter ('none' = always); a resting order whose side
    turns against the filter is cancelled (after `latency`)
  * markout of a fill = how far the mid moved in our favour h seconds later, bp of the fill price; at h = 0 it is the
    half-spread earned. net = markout - maker fee. Inventory is not modelled: each fill is scored on its own.
Hourly-level carry is in carryrisk.py; nothing here sends orders.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from numba import njit
except ImportError:                                            # pragma: no cover
    def njit(*a, **k):
        return (lambda f: f) if not (a and callable(a[0])) else a[0]

PD_OPTS = {"display.width": 250, "display.max_columns": 40, "display.max_rows": 500}
SYMBOL = {"binance-futures": lambda s: f"{s}USDT", "bybit": lambda s: f"{s}USDT", "okex-swap": lambda s: f"{s}-USDT-SWAP",
          "hyperliquid": lambda s: s, "huobi-dm-linear-swap": lambda s: f"{s}-USDT", "gate-io-futures": lambda s: f"{s}_USDT",
          "bitget-futures": lambda s: f"{s}USDT"}
# base-tier fees, bp (maker, taker): check the venue's current schedule and your tier, or pass --maker-bp/--taker-bp
FEES = {"binance-futures": (2.0, 5.0), "bybit": (2.0, 5.5), "okex-swap": (2.0, 5.0), "hyperliquid": (1.5, 4.5),
        "huobi-dm-linear-swap": (2.0, 5.0), "gate-io-futures": (2.0, 5.0), "bitget-futures": (2.0, 6.0)}


def _fmt():
    for k, v in PD_OPTS.items():
        pd.set_option(k, v)
    pd.set_option("display.float_format", lambda x: f"{x:,.2f}")


# ── data ────────────────────────────────────────────────────────────────────────────────────────────────────────
def load_day(qpath: Path, tpath: Path, clock: str = "local") -> dict:
    """Quotes and trades of one day merged into one time-ordered event stream (a trade before a quote with the same
    timestamp). Arrays: t (us), kind (0 trade, 1 quote), and per kind: trade side (+1 buyer took the ask, -1 seller hit
    the bid), price, size; quote bid price, bid size, ask price, ask size."""
    tc = "local_timestamp" if clock == "local" else "timestamp"
    q = pd.read_csv(qpath, usecols=[tc, "ask_amount", "ask_price", "bid_price", "bid_amount"])
    q = q[(q.bid_price > 0) & (q.ask_price > q.bid_price) & (q.bid_amount > 0) & (q.ask_amount > 0)]
    tr = pd.read_csv(tpath, usecols=[tc, "side", "price", "amount"], dtype={"side": "category"})   # a string column
    tr = tr[(tr.price > 0) & (tr.amount > 0)]                     # of 10M+ trades would take gigabytes
    cats = [str(c).lower() for c in tr.side.cat.categories]
    sign = np.array([1.0 if c.startswith("b") else -1.0 if c.startswith("s") else 0.0 for c in cats] + [0.0])
    codes = tr.side.cat.codes.to_numpy()
    sd = sign[np.where(codes < 0, len(cats), codes)]
    n_q, n_t = len(q), len(tr)
    t = np.concatenate([tr[tc].to_numpy(np.int64), q[tc].to_numpy(np.int64)])
    kind = np.concatenate([np.zeros(n_t, np.int8), np.ones(n_q, np.int8)])
    f1 = np.concatenate([sd, q.bid_price.to_numpy(float)])
    f2 = np.concatenate([tr.price.to_numpy(float), q.bid_amount.to_numpy(float)])
    f3 = np.concatenate([tr.amount.to_numpy(float), q.ask_price.to_numpy(float)])
    f4 = np.concatenate([np.zeros(n_t), q.ask_amount.to_numpy(float)])
    o = np.lexsort((kind, t))
    return {"t": t[o], "kind": kind[o], "f1": f1[o], "f2": f2[o], "f3": f3[o], "f4": f4[o], "n_quotes": n_q,
            "n_trades": n_t}


def mids(E: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    q = E["kind"] == 1
    return E["t"][q], (E["f1"][q] + E["f3"][q]) / 2, (E["f3"][q] - E["f1"][q]) / ((E["f1"][q] + E["f3"][q]) / 2) * 1e4


def ofi_signal(E: dict, window_us: int, depth_us: int = 300_000_000, use_trades: bool = False) -> np.ndarray:
    """OFI over the last window at every event (past and current events only), divided by the average displayed depth
    (mean of bid and ask size) over the last depth_us. use_trades adds signed trade size over the same window."""
    t, kind, f1, f2, f3, f4 = E["t"], E["kind"], E["f1"], E["f2"], E["f3"], E["f4"]
    n = len(t)
    idx = np.where(kind == 1)[0]
    e = np.zeros(n)
    if len(idx) > 1:
        b, bs, a, az = f1[idx], f2[idx], f3[idx], f4[idx]
        eb = np.where(b[1:] >= b[:-1], bs[1:], 0.0) - np.where(b[1:] <= b[:-1], bs[:-1], 0.0)
        ea = np.where(a[1:] <= a[:-1], az[1:], 0.0) - np.where(a[1:] >= a[:-1], az[:-1], 0.0)
        e[idx[1:]] = eb - ea
    if use_trades:
        tq = kind == 0
        e[tq] += f1[tq] * f3[tq]
    cs = np.cumsum(e)
    j = np.searchsorted(t, t - window_us, side="right") - 1
    win = cs - np.where(j >= 0, cs[np.maximum(j, 0)], 0.0)
    dq = np.zeros(n)
    dq[idx] = (f2[idx] + f4[idx]) / 2
    cd, cc = np.cumsum(dq), np.cumsum((kind == 1).astype(float))
    jd = np.searchsorted(t, t - depth_us, side="right") - 1
    num = cd - np.where(jd >= 0, cd[np.maximum(jd, 0)], 0.0)
    den = cc - np.where(jd >= 0, cc[np.maximum(jd, 0)], 0.0)
    depth = np.where(den > 0, num / np.maximum(den, 1.0), np.nan)
    return np.where(depth > 0, win / depth, 0.0)


def imb_signal(E: dict) -> np.ndarray:
    """Queue imbalance at the touch, (bid size - ask size) / (bid size + ask size) of the latest quote, at every event:
    +1 = all the displayed size is on the bid (price tends to tick up), -1 = all on the ask."""
    q = E["kind"] == 1
    bs = pd.Series(np.where(q, E["f2"], np.nan)).ffill().to_numpy()
    az = pd.Series(np.where(q, E["f4"], np.nan)).ffill().to_numpy()
    tot = bs + az
    return np.where(tot > 0, (bs - az) / np.where(tot > 0, tot, 1.0), 0.0)


# ── the queue model ─────────────────────────────────────────────────────────────────────────────────────────────
@njit(cache=True)
def _mm_side(t, kind, f1, f2, f3, f4, sig, side, lat, k, cf, use_filter):
    """One order on one side (+1 our bid, -1 our ask), always re-joining the touch. Returns fill times, prices, waits
    (from going live to the fill) and the time spent live."""
    n = len(t)
    ft = np.empty(n, np.int64)
    fp = np.empty(n)
    fw = np.empty(n, np.int64)
    nf = 0
    bb = np.nan
    bs = 0.0
    ba = np.nan
    az = 0.0
    status = 0                                             # 0 idle, 1 going live at ta, 2 live, 3 live until tc
    ta = 0
    tc = 0
    px = 0.0
    qa = 0.0
    D = 0.0
    tj = 0
    live = 0
    last = t[0] if n else 0
    for i in range(n):
        ti = t[i]
        if status == 2 or status == 3:
            live += ti - last
        last = ti
        if status == 1 and ti >= ta:
            if bb == bb:
                if side > 0:
                    px = bb
                    qa = bs
                else:
                    px = ba
                    qa = az
                D = qa
                status = 2
                tj = ti
            else:
                status = 0
        if status == 3 and ti >= tc:
            status = 0
        filled = False
        if kind[i] == 0:
            if status == 2 or status == 3:
                ts, tp, tz = f1[i], f2[i], f3[i]
                if side > 0 and ts < 0:
                    if tp < px:
                        filled = True
                    elif tp == px:
                        qa -= tz
                        D -= tz
                        if qa < 0:
                            filled = True
                elif side < 0 and ts > 0:
                    if tp > px:
                        filled = True
                    elif tp == px:
                        qa -= tz
                        D -= tz
                        if qa < 0:
                            filled = True
        else:
            nb, nbs, na, nas = f1[i], f2[i], f3[i], f4[i]
            if status == 2 or status == 3:
                if side > 0:
                    own, osz, better, through = nb, nbs, nb > px, na <= px
                else:
                    own, osz, better, through = na, nas, na < px, nb >= px
                if through:
                    filled = True
                elif better:
                    if status == 2:
                        status = 1
                        ta = ti + lat
                elif own == px:
                    if osz < D and D > 0:
                        qa -= (D - osz) * cf * max(qa, 0.0) / D
                    D = osz
                else:                                      # our level emptied without a trade: we are alone there
                    qa = min(qa, 0.0)
                    D = 0.0
            bb, bs, ba, az = nb, nbs, na, nas
        if filled:
            ft[nf] = ti
            fp[nf] = px
            fw[nf] = ti - tj
            nf += 1
            status = 0
        if status == 2 and use_filter and side * sig[i] < k:
            status = 3
            tc = ti + lat
        if status == 0 and bb == bb and ((not use_filter) or side * sig[i] >= k):
            status = 1
            ta = ti + lat
    return ft[:nf], fp[:nf], fw[:nf], live


@njit(cache=True)
def _entry(t, kind, f1, f2, f3, f4, st, sd, lat, wait, cf):
    """Maker-first entries: at each start time st[j] (sorted, far enough apart) post one order on side sd[j] at the
    touch, re-peg when the touch moves away, cross at the opposite best if not filled after `wait`. Returns per start:
    mid and opposite best at the start, the price paid, whether it filled as maker, the time it took."""
    n, m = len(t), len(st)
    r_mid = np.full(m, np.nan)
    r_far = np.full(m, np.nan)
    r_px = np.full(m, np.nan)
    r_mk = np.zeros(m, np.bool_)
    r_w = np.zeros(m, np.int64)
    bb = np.nan
    bs = 0.0
    ba = np.nan
    az = 0.0
    j = 0
    status = 0
    side = 1.0
    ta = 0
    t0 = 0
    px = 0.0
    qa = 0.0
    D = 0.0
    for i in range(n):
        ti = t[i]
        if status == 1 and ti >= ta:
            px = bb if side > 0 else ba
            qa = bs if side > 0 else az
            D = qa
            status = 2
        filled = False
        if kind[i] == 0:
            if status == 2:
                ts, tp, tz = f1[i], f2[i], f3[i]
                if (side > 0 and ts < 0) or (side < 0 and ts > 0):
                    if (side > 0 and tp < px) or (side < 0 and tp > px):
                        filled = True
                    elif tp == px:
                        qa -= tz
                        D -= tz
                        if qa < 0:
                            filled = True
        else:
            nb, nbs, na, nas = f1[i], f2[i], f3[i], f4[i]
            if status == 2:
                if side > 0:
                    own, osz, better, through = nb, nbs, nb > px, na <= px
                else:
                    own, osz, better, through = na, nas, na < px, nb >= px
                if through:
                    filled = True
                elif better:
                    status = 1
                    ta = ti + lat
                elif own == px:
                    if osz < D and D > 0:
                        qa -= (D - osz) * cf * max(qa, 0.0) / D
                    D = osz
                else:
                    qa = min(qa, 0.0)
                    D = 0.0
            bb, bs, ba, az = nb, nbs, na, nas
        if filled:
            r_px[j] = px
            r_mk[j] = True
            r_w[j] = ti - t0
            status = 0
            j += 1
        elif (status == 1 or status == 2) and ti >= t0 + wait and bb == bb:
            r_px[j] = ba if side > 0 else bb
            r_w[j] = ti - t0
            status = 0
            j += 1
        if j >= m:
            break
        if status == 0 and ti >= st[j]:
            if bb == bb:
                side = sd[j]
                r_mid[j] = (bb + ba) / 2
                r_far[j] = ba if side > 0 else bb
                t0 = ti
                status = 1
                ta = ti + lat
            else:
                j += 1
                if j >= m:
                    break
    return r_mid, r_far, r_px, r_mk, r_w


def markouts(ft: np.ndarray, fp: np.ndarray, side: int, qt: np.ndarray, qm: np.ndarray, hs_s: list[float]) -> dict:
    """bp in our favour: mid h seconds after the fill against the fill price; fills too close to the end are dropped
    (NaN)."""
    out = {}
    for h in hs_s:
        tt = ft + int(h * 1e6)
        j = np.searchsorted(qt, tt, side="right") - 1
        ok = (j >= 0) & (tt <= qt[-1])
        m = np.where(ok, qm[np.clip(j, 0, len(qm) - 1)], np.nan)
        out[h] = side * (m - fp) / fp * 1e4
    return out


# ── commands ────────────────────────────────────────────────────────────────────────────────────────────────────
def _files(a) -> list[tuple[str, str, str, Path, Path]]:
    root = Path(a.data).expanduser()
    venues = [v.strip() for v in a.venues.split(",") if v.strip()]
    bases = [s.strip().upper() for s in a.symbols.split(",") if s.strip()]
    dates = {d.strip() for d in a.dates.split(",") if d.strip()}
    out = []
    for v in venues:
        qd = root / v / "quotes"
        for qp in sorted(qd.glob("*.csv.gz")):
            day, sym = qp.name[:10], qp.name[11:-7]
            if dates and day not in dates:
                continue
            base = next((b for b in bases if SYMBOL.get(v, lambda s: s)(b) == sym), None) if bases else sym
            if base is None:
                continue
            tp = root / v / "trades" / qp.name
            if tp.exists():
                out.append((v, base, day, qp, tp))
    return out


def _fees(a, venue: str) -> tuple[float, float]:
    mk, tk = FEES.get(venue, (2.0, 5.0))
    return (a.maker_bp if a.maker_bp is not None else mk), (a.taker_bp if a.taker_bp is not None else tk)


def cmd_fills(a) -> int:
    _fmt()
    files = _files(a)
    if not files:
        raise SystemExit(f"no quotes+trades files for {a.venues} / {a.symbols or 'any symbol'} under {a.data}: run "
                         f"tardis_free_days.py first")
    lats = [int(float(x) * 1000) for x in a.latencies_ms.split(",")]
    filters = [x.strip() for x in a.filters.split(",") if x.strip()]
    hs = [float(x) for x in a.horizons_s.split(",")]
    rows = []
    sdesc = ("queue imbalance at the touch, (bid - ask size) / total" if a.signal == "imb" else
             f"OFI window {a.window_ms:g} ms{' + trades' if a.with_trades else ''}")
    print(f"FILLS  {len(files)} venue-symbol-days under {a.data}; one order a side at the touch, cancel-ahead "
          f"{a.cancel_ahead:g}, filter signal: {sdesc}, clock {a.clock}. "
          f"markout = mid h s later vs the fill, bp in our favour; net = markout - maker fee.", flush=True)
    for v, base, day, qp, tp in files:
        print(f"   {v} {base} {day}: loading {qp.stat().st_size / 1e6 + tp.stat().st_size / 1e6:,.0f} MB ...", end="",
              flush=True)
        E = load_day(qp, tp, a.clock)
        if E["n_quotes"] < 1000:
            print(" too few quotes, skipped")
            continue
        qt, qm, spr = mids(E)
        sig = imb_signal(E) if a.signal == "imb" else ofi_signal(E, int(a.window_ms * 1000), use_trades=a.with_trades)
        hours = (E["t"][-1] - E["t"][0]) / 3.6e9
        mk, _ = _fees(a, v)
        for lat in lats:
            for flt in filters:
                use = flt != "none"
                k = float(flt) if use else 0.0
                fts, mos, waits, live = [], {h: [] for h in [0.0] + hs}, [], 0
                for side in (1, -1):
                    ft, fp, fw, lv = _mm_side(E["t"], E["kind"], E["f1"], E["f2"], E["f3"], E["f4"], sig, float(side),
                                              lat, k, a.cancel_ahead, use)
                    live += lv
                    mo = markouts(ft, fp, side, qt, qm, [0.0] + hs)
                    for h in mo:
                        mos[h].append(mo[h])
                    waits.append(fw)
                    fts.append(ft)
                M = {h: np.concatenate(mos[h]) for h in mos}
                nfill = sum(len(x) for x in fts)
                row = {"venue": v, "sym": base, "day": day, "lat_ms": lat / 1000, "filter": flt,
                       "spread_bp": float(np.median(spr)), "live %": 100 * live / 2 / max(E["t"][-1] - E["t"][0], 1),
                       "fills/h": nfill / hours, "wait_s med": float(np.median(np.concatenate(waits))) / 1e6
                       if nfill else np.nan}
                for h in [0.0] + hs:
                    x = M[h][np.isfinite(M[h])]
                    row[f"mo{h:g}s"] = float(x.mean()) if len(x) else np.nan
                for h in hs:
                    x = M[h][np.isfinite(M[h])] - mk
                    row[f"net{h:g}s"] = float(x.mean()) if len(x) else np.nan
                    if h == hs[-1]:
                        row[f"t{h:g}s"] = float(x.mean() / (x.std(ddof=1) / np.sqrt(len(x)))) if len(x) > 2 and \
                            x.std() > 0 else np.nan
                row["n"] = nfill
                rows.append(row)
        print(f"\r   {v} {base} {day}: {E['n_quotes']:,} quotes, {E['n_trades']:,} trades, median spread "
              f"{np.median(spr):.2f} bp", flush=True)
        del E, sig
    Z = pd.DataFrame(rows)
    if not len(Z):
        raise SystemExit("nothing to report")
    hcols = [c for c in Z.columns if c.startswith(("mo", "net"))]
    G = Z.groupby(["venue", "sym", "lat_ms", "filter"]).apply(
        lambda d: pd.Series({"days": len(d), "spread_bp": d.spread_bp.mean(), "live %": d["live %"].mean(),
                             "fills/h": d["fills/h"].mean(), "wait_s med": d["wait_s med"].median(),
                             **{c: np.average(d[c].fillna(0), weights=d.n) if d.n.sum() else np.nan for c in hcols},
                             "n": d.n.sum()}), include_groups=False).reset_index()
    print(f"\n1. per venue, symbol, latency and filter (days pooled, weighted by fills). maker fee per venue: "
          f"{ {v: _fees(a, v)[0] for v in Z.venue.unique()} } bp")
    print(G.to_string(index=False))
    hl = f"net{hs[-1]:g}s"
    hm = f"net{hs[1]:g}s" if len(hs) > 1 else hl
    print(f"\n2. what speed is worth: {hm} and {hl} by latency (best filter at each latency, by {hm})")
    best = G.sort_values(hm, ascending=False).groupby(["venue", "sym", "lat_ms"]).head(1)
    print(best[["venue", "sym", "lat_ms", "filter", "fills/h", hm, hl, "n"]].sort_values(["venue", "sym", "lat_ms"])
          .to_string(index=False))
    print(f"\n   read: net > 0 at {hm}-{hl} with thousands of fills = a maker edge after fees. Positive at 1 ms and "
          f"negative at 50 ms = speed is the edge. Positive only with a filter = the OFI filter is the edge.")
    if a.out:
        out = Path(a.out).expanduser()
        out.mkdir(parents=True, exist_ok=True)
        Z.to_csv(out / "makerlab_fills_days.csv", index=False)
        G.to_csv(out / "makerlab_fills.csv", index=False)
    return 0


def cmd_entry(a) -> int:
    _fmt()
    files = _files(a)
    if not files:
        raise SystemExit("no quotes+trades files: run tardis_free_days.py first")
    waits = [float(x) for x in a.waits_s.split(",")]
    lat = int(a.latency_ms * 1000)
    rows = []
    print(f"ENTRY  {len(files)} venue-symbol-days; a start every {a.every_min:g} min, alternating buy and sell; post "
          f"at the touch ({a.latency_ms:g} ms latency), re-peg, cross the spread after W s if not filled. cost = paid vs "
          f"the mid at the start + fee, bp per side (what the carry book pays per trade).", flush=True)
    for v, base, day, qp, tp in files:
        E = load_day(qp, tp, a.clock)
        if E["n_quotes"] < 1000:
            continue
        mk, tk = _fees(a, v)
        t0, t1 = E["t"][0], E["t"][-1]
        step = int(a.every_min * 60e6)
        for W in waits:
            wu = int(W * 1e6)
            st = np.arange(t0 + 60_000_000, t1 - wu - 60_000_000, max(step, wu + 1_000_000), dtype=np.int64)
            if not len(st):
                continue
            sd = np.where(np.arange(len(st)) % 2 == 0, 1.0, -1.0)
            mid, far, px, mkr, w = _entry(E["t"], E["kind"], E["f1"], E["f2"], E["f3"], E["f4"], st, sd, lat, wu,
                                         a.cancel_ahead)
            ok = np.isfinite(px) & np.isfinite(mid)
            if not ok.any():
                continue
            cost = sd[ok] * (px[ok] - mid[ok]) / mid[ok] * 1e4 + np.where(mkr[ok], mk, tk)
            taker = sd[ok] * (far[ok] - mid[ok]) / mid[ok] * 1e4 + tk
            rows.append({"venue": v, "sym": base, "day": day, "wait_s": W, "n": int(ok.sum()),
                         "maker fill %": 100 * mkr[ok].mean(), "maker-first bp": cost.mean(),
                         "p90 bp": np.percentile(cost, 90), "cross now bp": taker.mean(),
                         "saving bp": taker.mean() - cost.mean(), "time s": np.median(w[ok]) / 1e6})
        print(f"   {v} {base} {day}", flush=True)
    Z = pd.DataFrame(rows)
    if not len(Z):
        raise SystemExit("nothing to report")
    G = Z.groupby(["venue", "sym", "wait_s"]).apply(
        lambda d: pd.Series({"days": len(d), "n": d.n.sum(),
                             **{c: np.average(d[c], weights=d.n) for c in ("maker fill %", "maker-first bp", "p90 bp",
                                                                          "cross now bp", "saving bp", "time s")}}),
        include_groups=False).reset_index()
    print("\n1. cost per side, bp (fees per venue: " + ", ".join(f"{v} maker {_fees(a, v)[0]:g} taker {_fees(a, v)[1]:g}"
                                                             for v in Z.venue.unique()) + ")")
    print(G.to_string(index=False))
    print("\n   carryrisk assumed 3, 8 and 15 bp per side: compare with maker-first bp at the wait the book can afford "
          "(the rotation re-ranks every 14 d, so minutes of waiting cost nothing)")
    if a.out:
        out = Path(a.out).expanduser()
        out.mkdir(parents=True, exist_ok=True)
        G.to_csv(out / "makerlab_entry.csv", index=False)
    return 0


# ── impact: how far the mid moves with the net taker flow ──────────────────────────────────────────────────────────
IMPACT_BUCKETS = [0.0, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, np.inf]


def load_mids(qpath: Path, clock: str = "local") -> tuple[np.ndarray, np.ndarray]:
    """Only the quotes of one day: time (us) and mid."""
    tc = "local_timestamp" if clock == "local" else "timestamp"
    q = pd.read_csv(qpath, usecols=[tc, "ask_price", "bid_price"])
    q = q[(q.bid_price > 0) & (q.ask_price > q.bid_price)].sort_values(tc, kind="stable")
    return q[tc].to_numpy(np.int64), ((q.bid_price + q.ask_price) / 2).to_numpy(float)


def flow_windows(E: dict, w_us: int, hedge: tuple | None = None) -> dict:
    """Back-to-back windows of w_us over the day: net taker flow Q ($, buys minus sells), the mid's return over the
    window and over the next window of the same length, and the day's traded value ($, scaled to 24 h) and daily
    volatility (5-minute mid returns x sqrt 288). hedge = (times, mids) of the same coin on another venue: its returns
    over the same windows (rh, rh_next; NaN without it)."""
    tq = E["kind"] == 0
    tt, sd, px, am = E["t"][tq], E["f1"][tq], E["f2"][tq], E["f3"][tq]
    usd = px * am
    qt, qm, _ = mids(E)
    if len(qt) < 3 or not len(tt):
        return {}
    t0, t1 = int(qt[0]), int(qt[-1])
    span_h = (t1 - t0) / 3.6e9

    def mid_at(T):
        return qm[np.clip(np.searchsorted(qt, T, side="right") - 1, 0, len(qm) - 1)]
    g = np.arange(t0, t1, 300_000_000, dtype=np.int64)
    lr = np.diff(np.log(mid_at(g)))
    sig_d = float(np.std(lr, ddof=1) * np.sqrt(288)) if len(lr) > 10 else np.nan
    V = float(usd.sum() * 24 / max(span_h, 1e-9))
    st = np.arange(t0, t1 - 2 * w_us + 1, w_us, dtype=np.int64)
    cs = np.concatenate([[0.0], np.cumsum(sd * usd)])
    Q = cs[np.searchsorted(tt, st + w_us, side="left")] - cs[np.searchsorted(tt, st, side="left")]
    m0, m1, m2 = mid_at(st), mid_at(st + w_us), mid_at(st + 2 * w_us)
    rh = rhn = np.full(len(st), np.nan)
    if hedge is not None and len(hedge[0]) > 2:
        ht, hm = hedge

        def h_at(T):
            j = np.searchsorted(ht, T, side="right") - 1
            return np.where(j >= 0, hm[np.clip(j, 0, len(hm) - 1)], np.nan)
        h0, h1, h2 = h_at(st), h_at(st + w_us), h_at(st + 2 * w_us)
        rh, rhn = (h1 - h0) / h0, (h2 - h1) / h0
    return {"Q": Q, "r": (m1 - m0) / m0, "r_next": (m2 - m1) / m0, "V": V, "sig": sig_d, "rh": rh, "rh_next": rhn}


def fit_y(q_over_v: np.ndarray, move_over_sig: np.ndarray) -> tuple[float, float]:
    """Y in move = Y x sigma x sqrt(|Q| / V), signed by Q: least squares through the origin, and its standard error."""
    x = np.sqrt(np.abs(q_over_v))
    y = np.sign(q_over_v) * move_over_sig
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    sxx = float((x ** 2).sum())
    if len(x) < 3 or sxx <= 0:
        return np.nan, np.nan
    b = float((x * y).sum() / sxx)
    return b, float(np.sqrt(((y - b * x) ** 2).sum() / (len(x) - 1) / sxx))


def fit_local(q_over_v: np.ndarray, r_over_sig: np.ndarray, rh_over_sig: np.ndarray) -> tuple[float, float, float, float]:
    """r / sigma = Y x sign(Q) sqrt(|Q| / V) + beta x (hedge venue's return / sigma), least squares through the origin:
    Y = how far this venue's price moves with its own net flow beyond what the other venue did at the same time. Returns
    Y, its standard error, beta, its standard error."""
    x1 = np.sign(q_over_v) * np.sqrt(np.abs(q_over_v))
    ok = np.isfinite(x1) & np.isfinite(r_over_sig) & np.isfinite(rh_over_sig)
    X = np.column_stack([x1[ok], rh_over_sig[ok]])
    y = r_over_sig[ok]
    if len(y) < 5:
        return np.nan, np.nan, np.nan, np.nan
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ b
    cov = np.linalg.pinv(X.T @ X) * float(res @ res) / (len(y) - 2)
    return float(b[0]), float(np.sqrt(cov[0, 0])), float(b[1]), float(np.sqrt(cov[1, 1]))


def cmd_impact(a) -> int:
    _fmt()
    files = _files(a)
    if not files:
        raise SystemExit("no quotes+trades files: run tardis_free_days.py first")
    wins = [float(x) for x in a.windows_min.split(",") if x.strip()]
    print(f"IMPACT  {len(files)} venue-symbol-days; back-to-back windows of {', '.join(f'{w:g}' for w in wins)} min. "
          f"Q = net taker flow in the window ($, buys - sells), V = the day's traded value ($), sigma = the day's "
          f"volatility.\n   move = the mid's return over the window in the direction of Q; sqrt law at Y = 1: sigma x "
          f"sqrt(|Q| / V); Y = move / that (carryrisk --impact). kept % = share of the move still there one more "
          f"window later.\n   Read with care: the market's net flow is partly informed (it moves with news), and an "
          f"uninformed order of the same size usually moves the price less; the flows of many traders also offset. A "
          f"reference for carryrisk's Y, not a measurement of our own orders.", flush=True)
    rows = []
    root = Path(a.data).expanduser()
    for v, base, day, qp, tp in files:
        E = load_day(qp, tp, a.clock)
        if E["n_quotes"] < 1000:
            continue
        H, note = None, ""
        if a.hedge and v != a.hedge:
            hp = root / a.hedge / "quotes" / f"{day}_{SYMBOL.get(a.hedge, lambda s: s)(base)}.csv.gz"
            if hp.exists():
                H = load_mids(hp, a.clock)
                note = f", {a.hedge} mids {len(H[0]):,}"
            else:
                note = f", no {a.hedge} quotes that day"
        for w in wins:
            F = flow_windows(E, int(w * 60e6), H)
            if not F or not np.isfinite(F["sig"]) or F["V"] <= 0:
                continue
            rows.append(pd.DataFrame({"venue": v, "sym": base, "day": day, "win_min": w, "Q": F["Q"], "V": F["V"],
                                      "sig": F["sig"], "r": F["r"], "r_next": F["r_next"], "rh": F["rh"],
                                      "rh_next": F["rh_next"]}))
        print(f"   {v} {base} {day}: {E['n_trades']:,} trades{note}", flush=True)
        del E, H
    if not rows:
        raise SystemExit("nothing to report")
    Z = pd.concat(rows, ignore_index=True)
    Z["qv"] = Z.Q / Z.V
    Z["s"] = np.sign(Z.Q)
    Z["move_bp"] = 1e4 * Z.s * Z.r
    Z["next_bp"] = 1e4 * Z.s * Z.r_next
    Z["law_bp"] = 1e4 * Z.sig * np.sqrt(Z.qv.abs())
    Z["bucket"] = pd.cut(Z.qv.abs(), IMPACT_BUCKETS, right=False,
                         labels=["<0.01%", "0.01-0.03%", "0.03-0.1%", "0.1-0.3%", "0.3-1%", "1-3%", ">3%"])
    D = Z.groupby(["venue", "sym", "day"]).agg(V=("V", "first"), sig=("sig", "first")).reset_index()
    print("\n1. the market: per venue and symbol, median over the days")
    print(D.groupby(["venue", "sym"]).agg(days=("day", "nunique"), traded_musd_day=("V", lambda x: x.median() / 1e6),
                                          daily_vol_pct=("sig", lambda x: 100 * x.median())).reset_index()
          .to_string(index=False))

    def summ(d):
        mv, lw = d.move_bp.mean(), d.law_bp.mean()
        se = d.move_bp.std(ddof=1) / np.sqrt(len(d)) if len(d) > 2 else np.nan
        return pd.Series({"n": len(d), "|Q|/V med %": 100 * d.qv.abs().median(), "move bp": mv, "+-": se,
                          "sqrt law Y=1 bp": lw, "Y": mv / lw if lw > 0 else np.nan,
                          "Y +-": se / lw if lw > 0 else np.nan,
                          "kept %": 100 * (mv + d.next_bp.mean()) / mv if abs(mv) > 2 * (se if se == se else 0) and
                          abs(mv) > 1e-9 else np.nan})
    B = Z.groupby(["venue", "win_min", "bucket"], observed=True).apply(summ, include_groups=False).reset_index()
    print("\n2. by size of the net flow, all symbols and days pooled: how far the mid moved with it (+- = one standard "
          "error; kept % only where the move is more than two of them)")
    print(B.to_string(index=False))
    Fz = Z.groupby(["venue", "sym", "win_min"]).apply(
        lambda d: pd.Series({"n": len(d), "Y fit": fit_y(d.qv.to_numpy(), (d.r / d.sig).to_numpy())[0]}),
        include_groups=False).reset_index()
    P = Fz.pivot_table(index=["venue", "sym"], columns="win_min", values="Y fit")
    P.columns = [f"Y {c:g} min" for c in P.columns]
    print("\n3. Y fitted per symbol (least squares through zero, every window), by window length")
    print(P.to_string())
    pooled = Z.groupby(["venue", "win_min"]).apply(
        lambda d: fit_y(d.qv.to_numpy(), (d.r / d.sig).to_numpy()), include_groups=False)
    print("\n4. pooled Y by venue and window, +- one standard error (every symbol and day together)")
    for (v, w), (y, e) in pooled.items():
        print(f"   {v:>16} {w:>5g} min: Y {y:5.2f} +- {e:.2f}")
    print("   carryrisk positions at $0.25-5M of capital are about 0.5-10% of a day's Hyperliquid volume per pair, worked "
          "over hours: read the 60-240 min rows at 0.3-3%.")
    Lz = Z[Z.rh.notna()].copy()
    if len(Lz):
        print(f"\n5. LOCAL impact: the same, net of what {a.hedge} did in the same window. A hedged pair (short here, "
              f"long on {a.hedge}) does not pay for moves both venues make together; it pays for this venue moving "
              f"against the other one while it trades. Fit: r/sigma = Y x sign(Q) sqrt(|Q|/V) + beta x r_{a.hedge}/sigma.")
        LF = Lz.groupby(["venue", "win_min"]).apply(
            lambda d: pd.Series(dict(zip(["Y local", "+-", "beta", "beta +-"],
                                         fit_local(d.qv.to_numpy(), (d.r / d.sig).to_numpy(),
                                                   (d.rh / d.sig).to_numpy())))), include_groups=False).reset_index()
        print(LF.to_string(index=False))
        bmap = {(r.venue, r.win_min): r.beta for r in LF.itertuples()}
        bb = np.array([bmap.get((v, w), np.nan) for v, w in zip(Lz.venue, Lz.win_min)])
        Lz["move_bp"] = 1e4 * Lz.s * (Lz.r - bb * Lz.rh)
        Lz["next_bp"] = 1e4 * Lz.s * (Lz.r_next - bb * Lz.rh_next)
        LB = Lz.groupby(["venue", "win_min", "bucket"], observed=True).apply(summ, include_groups=False).reset_index()
        print(f"\n   by size of the net flow: this venue's move beyond beta x {a.hedge}'s (kept % = how much of that gap "
              f"is still open one window later)")
        print(LB.to_string(index=False))
        LP = Lz.groupby(["venue", "sym", "win_min"]).apply(
            lambda d: fit_local(d.qv.to_numpy(), (d.r / d.sig).to_numpy(), (d.rh / d.sig).to_numpy())[0],
            include_groups=False).unstack("win_min")
        LP.columns = [f"Y local {c:g} min" for c in LP.columns]
        print("\n   Y local per symbol")
        print(LP.to_string())
        print("   carryrisk --impact for the hedged book: the local Y at 60-240 min (the Binance leg's own impact is "
              "small next to it: its volume is 10-30 times larger)")
        if a.out:
            out = Path(a.out).expanduser()
            out.mkdir(parents=True, exist_ok=True)
            LB.to_csv(out / "makerlab_impact_local.csv", index=False)
    if a.out:
        out = Path(a.out).expanduser()
        out.mkdir(parents=True, exist_ok=True)
        B.to_csv(out / "makerlab_impact.csv", index=False)
        P.to_csv(out / "makerlab_impact_fit.csv")
    return 0


# ── selftest ────────────────────────────────────────────────────────────────────────────────────────────────────
def _synth(events: list[tuple]) -> dict:
    """events: ('q', t_us, bid, bidsz, ask, asksz) or ('t', t_us, side, px, sz)."""
    t = np.array([e[1] for e in events], np.int64)
    kind = np.array([1 if e[0] == "q" else 0 for e in events], np.int8)
    f = np.zeros((len(events), 4))
    for i, e in enumerate(events):
        f[i, :len(e) - 2] = e[2:]
    o = np.lexsort((kind, t))
    return {"t": t[o], "kind": kind[o], "f1": f[o, 0], "f2": f[o, 1], "f3": f[o, 2], "f4": f[o, 3],
            "n_quotes": int(kind.sum()), "n_trades": int((kind == 0).sum())}


def cmd_selftest(a) -> int:
    oks = []
    S = 1_000_000

    # 1) queue: the bid shows 10 at 100; sellers hit it 4 at a time each second; we join at 1 s behind the 10 -> the
    #    third sale (at 4 s) takes the queue to -2 and fills us
    ev = [("q", 0, 100.0, 10.0, 100.1, 10.0)] + [("t", s * S, -1.0, 100.0, 4.0) for s in range(2, 7)] + \
         [("q", s * S + 1, 100.0, 10.0, 100.1, 10.0) for s in range(1, 8)]
    E = _synth(ev)
    sig = np.zeros(len(E["t"]))
    ft, fp, fw, _ = _mm_side(E["t"], E["kind"], E["f1"], E["f2"], E["f3"], E["f4"], sig, 1.0, S // 2, 0.0, 0.0, False)
    oks.append((f"queue: first fill at {ft[0] / S if len(ft) else -1:.0f} s at {fp[0] if len(fp) else 0:.1f} (expect 4, "
                f"100.0)", len(ft) >= 1 and ft[0] == 4 * S and fp[0] == 100.0))

    # 2) a trade through our price fills at once; 3) the markout of that buy when the mid rises to 100.15 is 15 bp
    ev = [("q", 0, 100.0, 50.0, 100.1, 10.0), ("t", 2 * S, -1.0, 99.9, 1.0), ("q", 2 * S + 1, 99.9, 5.0, 100.0, 5.0),
          ("q", 3 * S, 100.1, 5.0, 100.2, 5.0), ("q", 9 * S, 100.1, 5.0, 100.2, 5.0)]
    E = _synth(ev)
    sig = np.zeros(len(E["t"]))
    ft, fp, _, _ = _mm_side(E["t"], E["kind"], E["f1"], E["f2"], E["f3"], E["f4"], sig, 1.0, 1000, 0.0, 0.0, False)
    qt, qm, _ = mids(E)
    mo = markouts(ft[:1], fp[:1], 1, qt, qm, [5.0])[5.0]
    oks.append((f"trade-through fill at {ft[0] / S if len(ft) else -1:.0f} s; markout 5 s {mo[0] if len(mo) else 0:.1f} bp "
                f"(expect 2, 15.0)", len(ft) >= 1 and ft[0] == 2 * S and abs(mo[0] - 15.0) < 1e-6))

    # 4) the filter: with selling pressure (signal -1) and filter 0 the bid is never posted -> no fills
    ft, _, _, _ = _mm_side(E["t"], E["kind"], E["f1"], E["f2"], E["f3"], E["f4"], -np.ones(len(E["t"])), 1.0, 1000,
                           0.0, 0.0, True)
    oks.append((f"OFI filter against the bid: fills {len(ft)} (expect 0)", len(ft) == 0))

    # 5) OFI: the bid size grows at the same price -> positive; the ask size grows -> negative
    E5 = _synth([("q", 0, 100.0, 10.0, 100.1, 10.0), ("q", S, 100.0, 20.0, 100.1, 10.0),
                 ("q", 2 * S, 100.0, 20.0, 100.1, 30.0)])
    s5 = ofi_signal(E5, 10 * S)
    oks.append((f"OFI: +bid size {s5[1]:+.2f}, then +ask size {s5[2] - s5[1]:+.2f} (expect positive, negative)",
                s5[1] > 0 and s5[2] < s5[1]))

    # 6) entry: nobody sells, so the maker bid never fills and the buy crosses at 100.1 after 30 s: cost = half spread
    #    (5 bp of 100.05) + taker fee 5
    ev = [("q", s * S, 100.0, 10.0, 100.1, 10.0) for s in range(0, 200)]
    E = _synth(ev)
    mid, far, px, mkr, w = _entry(E["t"], E["kind"], E["f1"], E["f2"], E["f3"], E["f4"], np.array([10 * S], np.int64),
                                  np.array([1.0]), 1000, 30 * S, 0.0)
    cost = (px[0] - mid[0]) / mid[0] * 1e4 + (2.0 if mkr[0] else 5.0)
    oks.append((f"entry with no sellers: maker {bool(mkr[0])}, cost {cost:.2f} bp after {w[0] / S:.0f} s (expect False, "
                f"9.998, 30)", (not mkr[0]) and abs(cost - (0.05 / 100.05 * 1e4 + 5)) < 1e-6 and w[0] == 30 * S))

    # 7) queue imbalance: 30 on the bid and 10 on the ask -> +0.5, carried to the trade that follows
    E7 = _synth([("q", 0, 100.0, 30.0, 100.1, 10.0), ("t", S, -1.0, 100.0, 1.0)])
    i7 = imb_signal(E7)
    oks.append((f"queue imbalance {i7[0]:+.2f}, at the next trade {i7[1]:+.2f} (expect +0.50, +0.50)",
                abs(i7[0] - 0.5) < 1e-12 and abs(i7[1] - 0.5) < 1e-12))

    # 8) flow windows of 60 s: buy $200 and sell $50 while the mid goes 100 -> 101 (+1%, then back to 100.5 in the next
    #    window, -0.5% of the start); the second window has a $101 buy and the mid falls 101 -> 100.5
    ev = [("q", 0, 99.95, 1.0, 100.05, 1.0), ("t", 10 * S, 1.0, 100.0, 2.0), ("t", 20 * S, -1.0, 100.0, 0.5),
          ("q", 30 * S, 100.95, 1.0, 101.05, 1.0), ("t", 70 * S, 1.0, 101.0, 1.0), ("q", 90 * S, 100.45, 1.0, 100.55, 1.0),
          ("q", 200 * S, 100.45, 1.0, 100.55, 1.0)]
    F8 = flow_windows(_synth(ev), 60 * S)
    ok8 = (len(F8["Q"]) == 2 and abs(F8["Q"][0] - 150) < 1e-9 and abs(F8["Q"][1] - 101) < 1e-9
           and abs(F8["r"][0] - 0.01) < 1e-12 and abs(F8["r_next"][0] + 0.005) < 1e-12)
    oks.append((f"flow windows: Q {F8['Q'].round(2).tolist()}, move {100 * F8['r'][0]:+.2f}%, next {100 * F8['r_next'][0]:+.2f}% "
                f"(expect [150, 101], +1.00%, -0.50%)", ok8))

    # 9) the fit recovers Y = 0.3 from moves that follow the square-root law exactly, buys and sells
    qv9 = np.array([1e-4, -4e-4, 1e-3, -9e-3, 2.5e-2])
    y9 = fit_y(qv9, 0.3 * np.sign(qv9) * np.sqrt(np.abs(qv9)))[0]
    oks.append((f"square-root fit: Y {y9:.3f} (expect 0.300)", abs(y9 - 0.3) < 1e-12))

    # 10) with a hedge venue whose mid goes 200 -> 204 in the first window: its return there is +2%
    F10 = flow_windows(_synth(ev), 60 * S, (np.array([0, 30 * S, 150 * S], np.int64), np.array([200.0, 204.0, 204.0])))
    oks.append((f"hedge venue over the same windows: {100 * F10['rh'][0]:+.2f}%, next {100 * F10['rh_next'][0]:+.2f}% "
                f"(expect +2.00%, +0.00%)", abs(F10["rh"][0] - 0.02) < 1e-12 and abs(F10["rh_next"][0]) < 1e-12))

    # 11) local fit: moves = 0.2 x own flow term + 1.0 x the other venue's move, exactly: recovers 0.2 and 1.0
    rng = np.random.default_rng(1)
    qv11 = rng.normal(0, 0.01, 400)
    rh11 = rng.normal(0, 0.05, 400)
    y11 = 0.2 * np.sign(qv11) * np.sqrt(np.abs(qv11)) + 1.0 * rh11
    Y11, _, b11, _ = fit_local(qv11, y11, rh11)
    oks.append((f"local fit: Y {Y11:.3f}, beta {b11:.3f} (expect 0.200, 1.000)", abs(Y11 - 0.2) < 1e-9 and
                abs(b11 - 1.0) < 1e-9))

    for s, ok in oks:
        print(f"  {'PASS' if ok else 'FAIL'}  {s}")
    print("ALL PASS" if all(ok for _, ok in oks) else "SOME FAILED")
    return 0 if all(ok for _, ok in oks) else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("fills", "entry", "impact", "selftest"):
        p = sub.add_parser(name)
        p.add_argument("--data", default="~/hma_data/tardis")
        p.add_argument("--venues", default="binance-futures,hyperliquid")
        p.add_argument("--symbols", default="", help="base assets, e.g. ZEC,NEAR (default: every file found)")
        p.add_argument("--dates", default="", help="YYYY-MM-DD list (default: every day found)")
        p.add_argument("--clock", default="local", choices=["local", "exchange"],
                       help="local = when the collector received it (what a trader sees)")
        p.add_argument("--cancel-ahead", type=float, default=0.5, help="share of cancels at our level that were ahead "
                                                                       "of us (0 pessimistic, 1 even)")
        p.add_argument("--maker-bp", type=float, default=None, help="override the maker fee, bp")
        p.add_argument("--taker-bp", type=float, default=None, help="override the taker fee, bp")
        p.add_argument("--latencies-ms", default="1,10,50,200", help="fills: decision to order live (and to cancel)")
        p.add_argument("--filters", default="none,-1,-0.5,0", help="fills: quote the bid while OFI >= f, the ask while "
                                                                  "OFI <= -f ('none' = always)")
        p.add_argument("--window-ms", type=float, default=1000.0, help="fills: OFI window")
        p.add_argument("--signal", default="ofi", choices=["ofi", "imb"], help="fills: filter on order-flow imbalance "
                                                                             "or on the queue imbalance at the touch")
        p.add_argument("--with-trades", action="store_true", help="fills: add signed trade size to the OFI")
        p.add_argument("--horizons-s", default="1,5,30,60", help="fills: markout horizons")
        p.add_argument("--waits-s", default="5,30,120,600", help="entry: seconds to wait before crossing")
        p.add_argument("--every-min", type=float, default=15.0, help="entry: minutes between starts")
        p.add_argument("--latency-ms", type=float, default=50.0, help="entry: order latency")
        p.add_argument("--windows-min", default="5,15,60,240", help="impact: window lengths, minutes")
        p.add_argument("--hedge", default="binance-futures", help="impact: venue whose same-window move is taken out "
                                                                  "(the hedge leg); '' = off")
        p.add_argument("--out", default="~/hma_data/makerlab")
    a = ap.parse_args()
    if a.out in ("", "none"):
        a.out = ""
    return {"fills": cmd_fills, "entry": cmd_entry, "impact": cmd_impact, "selftest": cmd_selftest}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
