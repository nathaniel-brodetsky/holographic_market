#!/usr/bin/env python3
"""
btcdom_history.py -- BTCDOM over its whole life (listing in 2021 -> now), hourly bars.

  1. download   hourly BTCDOMUSDT perp, index price, premium index, funding; ETHBTC spot
                (monthly bulk files from data.binance.vision, REST for the current month)
  2. analyze    A. the two-leg trade (BTCDOM perp vs 1/ETHBTC) at slow horizons, rolling walk-forward:
                   every quarter, the hedge ratio and the parameter cell are chosen on the previous 12 months
                   and traded unchanged for the next 3; mean reversion and trend-following; costs and funding
                B. perp vs its own index by year (basis level, size, how often it exceeds costs)
                C. liquidity and funding by year (traded value, funding paid)
  3. carry      short perp + long index replica held throughout: funding of every leg, basis P&L, rebalancing,
                drawdowns, by year; open interest for capacity
  4. oi         open interest for every day since listing (daily metrics files)
  5. pilot      sizing on prime-broker terms (BTC collateral at 0 haircut, free financing, cross margin): capital =
                stress buffer; income, return on capital and survival by size and buffer
  5b. risk      what could break the carry: the interest-rate floor if our short removes the premium, size vs
                open interest, two pre-set timing rules, margin and one-leg-lost moves, BTC cash-and-carry benchmark
  6. selftest   synthetic data with a known answer (mean-reverting spread -> positive; random walk -> ~0)
  7. components hourly spot of BTC + ~70 candidate alts since 2021 and each alt's perp funding
  8. linear     the REAL hedge: weekly reconstruction of the index quantities, then short (carry) and long (R) BTCDOM
                against linear legs (dollars long/short BTC and alts), rehedged every 1/4/24/168 h. Splits P&L into
                funding, basis, tracking and CONVEXITY (what linear legs lose to the ratio index); survival by leverage.
                `carry` and `pilot` assume replica == index and leave the convexity out.
  9. linselftest synthetic market with a known convexity

  python research/btcdom_history.py download
  python research/btcdom_history.py analyze
  python research/btcdom_history.py carry
  python research/btcdom_history.py oi
  python research/btcdom_history.py risk
  python research/btcdom_history.py selftest

Nothing here sends orders.
"""
from __future__ import annotations

import argparse
import io
import json
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

FAPI = "https://fapi.binance.com"
SAPI = "https://api.binance.com"
VISION = "https://data.binance.vision/data"
EPOCH = pd.Timestamp("1970-01-01")
HOUR_MS = 3_600_000


# ── download ───────────────────────────────────────────────────────────────────
def _http(url: str, tries: int = 4) -> bytes | None:
    for k in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code in (400, 404):
                return None
            time.sleep(60 if e.code in (418, 429) else 2 * (k + 1))
        except Exception:                                      # noqa: BLE001
            time.sleep(2 * (k + 1))
    return None


def _ms(t: pd.Timestamp) -> int:
    return int((t - EPOCH) // pd.Timedelta(milliseconds=1))


def _norm(v) -> np.ndarray:
    v = np.asarray(v).astype("int64")
    return np.where(v > 10 ** 14, v // 1000, v)


KINDS = {   # name: (bulk path template, REST base, REST path, REST symbol key)
    "perp": ("futures/um/monthly/klines/{s}/1h/{s}-1h-{m}.zip", FAPI, "/fapi/v1/klines", "symbol"),
    "index": ("futures/um/monthly/indexPriceKlines/{s}/1h/{s}-1h-{m}.zip", FAPI, "/fapi/v1/indexPriceKlines", "pair"),
    "premium": ("futures/um/monthly/premiumIndexKlines/{s}/1h/{s}-1h-{m}.zip", FAPI, "/fapi/v1/premiumIndexKlines", "symbol"),
    "ethbtc": ("spot/monthly/klines/{s}/1h/{s}-1h-{m}.zip", SAPI, "/api/v3/klines", "symbol"),
}


def _bulk(kind: str, sym: str, month: pd.Timestamp) -> pd.DataFrame | None:
    raw = _http(f"{VISION}/" + KINDS[kind][0].format(s=sym, m=f"{month:%Y-%m}"))
    if raw is None:
        return None
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        df = pd.read_csv(z.open(z.namelist()[0]), header=None)
    df = df[pd.to_numeric(df[0], errors="coerce").notna()]
    return pd.DataFrame({"ts": _norm(df[0].astype("int64")), "close": df[4].astype(float).to_numpy(),
                         "qvol": pd.to_numeric(df[7], errors="coerce").fillna(0).to_numpy()})


def _rest(kind: str, sym: str, start: int, end: int) -> pd.DataFrame | None:
    _, base, path, key = KINDS[kind]
    out, t = [], start
    while t < end:
        raw = _http(f"{base}{path}?{key}={sym}&interval=1h&startTime={t}&endTime={end}&limit=1000")
        if raw is None:
            break
        rows = json.loads(raw)
        if not rows:
            break
        out += [(int(r[0]), float(r[4]), float(r[7]) if len(r) > 7 else 0.0) for r in rows]
        t = int(rows[-1][0]) + HOUR_MS
        time.sleep(0.4)
    return pd.DataFrame(out, columns=["ts", "close", "qvol"]) if out else None


def _funding_month(sym: str, month: pd.Timestamp) -> pd.DataFrame | None:
    raw = _http(f"{VISION}/futures/um/monthly/fundingRate/{sym}/{sym}-fundingRate-{month:%Y-%m}.zip")
    if raw is None:
        return None
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        df = pd.read_csv(z.open(z.namelist()[0]))
    return pd.DataFrame({"ts": _norm(df.iloc[:, 0]), "rate": df.iloc[:, -1].astype(float).to_numpy()})


def _funding_rest(sym: str, start: int, end: int) -> pd.DataFrame | None:
    out, t = [], start
    while t < end:
        raw = _http(f"{FAPI}/fapi/v1/fundingRate?symbol={sym}&startTime={t}&endTime={end}&limit=1000")
        if raw is None:
            break
        rows = json.loads(raw)
        if not rows:
            break
        out += [(int(r["fundingTime"]), float(r["fundingRate"])) for r in rows]
        t = int(rows[-1]["fundingTime"]) + 1
        time.sleep(0.4)
    return pd.DataFrame(out, columns=["ts", "rate"]) if out else None


def cmd_download(a) -> int:
    root = Path(a.data).expanduser()
    root.mkdir(parents=True, exist_ok=True)
    now = pd.Timestamp.utcnow().tz_localize(None)
    this_month = pd.Timestamp(year=now.year, month=now.month, day=1)
    months = pd.date_range(pd.Timestamp(a.start), this_month, freq="MS")[:-1]
    end = _ms(now.floor("h"))
    kl = [] if a.only_funding else [("perp", "BTCDOMUSDT"), ("index", "BTCDOMUSDT"), ("premium", "BTCDOMUSDT"),
                                     ("ethbtc", "ETHBTC")]
    for kind, sym in kl:
        parts = []
        for m in months:
            p = _bulk(kind, sym, m)
            if p is None:
                p = _rest(kind, sym, _ms(m), _ms(m + pd.offsets.MonthBegin(1)))
            if p is not None and len(p):
                parts.append(p)
        tail = _rest(kind, sym, _ms(this_month), end)
        if tail is not None:
            parts.append(tail)
        if not parts:
            print(f"  {kind}: nothing")
            continue
        df = pd.concat(parts).drop_duplicates("ts").sort_values("ts")
        df.to_csv(root / f"h_{kind}.csv.gz", index=False)
        print(f"  {kind:8s} {len(df):,} hours  {pd.to_datetime(df.ts.min(), unit='ms')} .. "
              f"{pd.to_datetime(df.ts.max(), unit='ms')}", flush=True)
    for asset in ["BTCDOM"] + [x.strip() for x in a.funding_assets.split(",") if x.strip()]:
        sym = f"{asset}USDT"
        parts = [p for m in months if (p := _funding_month(sym, m)) is not None]
        tail = _funding_rest(sym, _ms(this_month), end)
        if tail is not None:
            parts.append(tail)
        if parts:
            f = pd.concat(parts).drop_duplicates("ts").sort_values("ts")
            name = "h_funding.csv.gz" if asset == "BTCDOM" else f"h_funding_{asset}.csv.gz"
            f.to_csv(root / name, index=False)
            print(f"  funding {asset:6s} {len(f):,} prints", flush=True)
    raw = _http(f"{FAPI}/futures/data/openInterestHist?symbol=BTCDOMUSDT&period=1d&limit=30")
    if raw:
        oi = pd.DataFrame(json.loads(raw))
        if len(oi):
            oi.to_csv(root / "h_open_interest.csv", index=False)
            print(f"  open interest, last {len(oi)} days saved")
    return 0


# ── analysis ───────────────────────────────────────────────────────────────────
def _load(root: Path, name: str, col: str = "close") -> pd.Series:
    df = pd.read_csv(root / f"h_{name}.csv.gz")
    idx = pd.DatetimeIndex(pd.to_datetime(df.ts.astype("int64"), unit="ms")).floor("h")
    s = pd.Series(df[col].to_numpy(), index=idx)
    return s[~s.index.duplicated()].sort_index()


def tstat(x):
    return x.mean() / (x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 2 else np.nan


def trades(s, carry_cum, lo, hi, W, k, mode, hold):
    """Hourly z-score trades on s (bps) over [lo, hi). revert: against |z|>=k until z crosses 0 (cap `hold` h);
    momentum: with |z|>=k for exactly `hold` hours. Returns rows (entry, gross, carry, hours)."""
    ser = pd.Series(s)
    m = ser.rolling(W, min_periods=W).mean().shift(1).to_numpy()
    sd = ser.rolling(W, min_periods=W).std().shift(1).to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        z = (s - m) / sd
    res, i = [], max(lo, W)
    while i < hi - 2:
        if np.isfinite(z[i]) and abs(z[i]) >= k:
            d = -np.sign(z[i]) if mode == "revert" else np.sign(z[i])
            e = j = i + 1
            while j < hi - 2 and j - e < hold:
                j += 1
                if mode == "revert" and np.isfinite(z[j]) and np.sign(z[j]) != np.sign(z[i]):
                    break
            x = j + 1
            res.append((e, d * (s[x] - s[e]), -d * (carry_cum[x] - carry_cum[e]), x - e))
            i = x
        else:
            i += 1
    return np.array(res) if res else np.zeros((0, 4))


def walk_forward(lp, ly, carry, grid, train_h, step_h, min_trades):
    """Rolling: hedge ratio and cell chosen on the previous `train_h` hours, traded for the next `step_h`."""
    n = len(lp)
    out, chosen = [], []
    start = train_h
    while start < n - 24:
        tr0, tr1, te1 = start - train_h, start, min(start + step_h, n)
        rx = np.diff(lp[tr0:tr1:4])
        ry = np.diff(ly[tr0:tr1:4])
        ok = np.isfinite(rx) & np.isfinite(ry)
        beta = np.cov(rx[ok], ry[ok])[0, 1] / ry[ok].var()
        s = (lp - beta * ly) * 1e4                      # same beta for train and the period traded after it
        carry_cum = np.cumsum(carry)                    # funding paid by a LONG spread (long perp)
        best, bv = None, -np.inf
        for (W, k, mode, hold) in grid:
            t = trades(s, carry_cum, tr0, tr1, W, k, mode, hold)
            if len(t) >= min_trades and (t[:, 1] + t[:, 2]).mean() > bv:
                best, bv = (W, k, mode, hold), (t[:, 1] + t[:, 2]).mean()
        if best:
            t = trades(s, carry_cum, tr1, te1, *best)
            for r in t:
                out.append((int(r[0]), r[1], r[2], r[3]))
            chosen.append((start, beta, best, len(t)))
        start += step_h
    return np.array(out) if out else np.zeros((0, 4)), chosen


def cmd_analyze(a) -> int:
    root = Path(a.data).expanduser()
    perp = _load(root, "perp")
    idx = _load(root, "index")
    eth = _load(root, "ethbtc")
    qv = _load(root, "perp", "qvol")
    grid_t = perp.index.intersection(eth.index)
    p, e = perp.reindex(grid_t), eth.reindex(grid_t)
    n = len(grid_t)
    years = grid_t.year
    lp, ly = np.log(p.to_numpy()), np.log(1 / e.to_numpy())
    fund = np.zeros(n)
    fpath = root / "h_funding.csv.gz"
    fser = None
    if fpath.exists():
        fser = _load(root, "funding", "rate")
        pos = np.searchsorted(grid_t.asi8, fser.index.asi8)
        okp = pos < n
        np.add.at(fund, pos[okp], fser.to_numpy()[okp] * 1e4)

    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.float_format", lambda v: f"{v:,.2f}")
    print(f"BTCDOMUSDT perp vs 1/ETHBTC, hourly: {n:,} hours  {grid_t[0]} .. {grid_t[-1]}")

    # how the two legs move, by year
    rows = []
    for y in sorted(set(years)):
        m = years == y
        a4x, a4y = np.diff(lp[m][::4]), np.diff(ly[m][::4])
        ok = np.isfinite(a4x) & np.isfinite(a4y)
        b = np.cov(a4x[ok], a4y[ok])[0, 1] / a4y[ok].var()
        r2 = np.corrcoef(a4x[ok], a4y[ok])[0, 1] ** 2
        s = (lp[m] - b * ly[m]) * 1e4
        rows.append({"year": y, "hours": int(m.sum()), "beta_4h": b, "R2_4h": r2,
                     "spread_drift_1d": np.nanstd(s[24:] - s[:-24]), "spread_drift_1w": np.nanstd(s[168:] - s[:-168])})
    print("\nA0. how the legs move, by year (spread = ln perp - beta ln(1/ETHBTC), bps)")
    print(pd.DataFrame(rows).to_string(index=False))

    grid = []
    for W in (24, 72, 168, 336, 720):
        for k in (1.0, 1.5, 2.0, 2.5):
            grid.append((W, k, "revert", 720))
            for hold in (24, 72, 168):
                grid.append((W, k, "momentum", hold))
    tr, chosen = walk_forward(lp, ly, fund, grid, a.train_days * 24, a.step_days * 24, a.min_trades)
    print(f"\nA1. rolling walk-forward: every {a.step_days} days, beta + cell chosen on the previous {a.train_days} days "
          f"from {len(grid)} cells (revert / momentum), traded unchanged for the next {a.step_days}")
    if len(tr):
        g = tr[:, 1] + tr[:, 2]
        ty = grid_t[tr[:, 0].astype(int)].year
        rows = []
        for y in sorted(set(ty)) + ["ALL"]:
            mm = (ty == y) if y != "ALL" else np.ones(len(g), bool)
            x = g[mm]
            rows.append({"year": y, "trades": int(mm.sum()), "edge_bp": x.mean(), "t": tstat(x),
                         "net@9.7": (x - 9.7).mean(), "net@16.5": (x - 16.5).mean(),
                         "hold_med_h": np.median(tr[mm, 3]), "win%": (x > 0).mean() * 100})
        print(pd.DataFrame(rows).to_string(index=False))
        modes = pd.Series([c[2][2] for c in chosen]).value_counts().to_dict()
        print(f"   cells chosen: {modes}; betas {min(c[1] for c in chosen):.2f} .. {max(c[1] for c in chosen):.2f}")
        x = g
        ok = len(x) >= 30 and x.mean() - 9.7 > 0 and tstat(x - 9.7) >= 2
        print(f"   VERDICT (net of 9.7 bp round trip, >= 30 trades, t >= 2): {'PASSES' if ok else 'does NOT pass'}")
    else:
        print("   no trades")

    # every cell, whole history, no selection: is anything consistently positive?
    s_full = (lp - np.nanmedian([c[1] for c in chosen] or [0.6]) * ly) * 1e4
    cc = np.cumsum(fund)
    rows = []
    for (W, k, mode, hold) in grid:
        t = trades(s_full, cc, 0, n, W, k, mode, hold)
        if len(t) >= 10:
            x = t[:, 1] + t[:, 2]
            yrs = grid_t[t[:, 0].astype(int)].year
            pos_years = sum((x[yrs == y].mean() > 0) for y in set(yrs))
            rows.append({"W_h": W, "k": k, "mode": mode, "hold_h": hold, "trades": len(t), "edge_bp": x.mean(),
                         "t": tstat(x), "years_pos": f"{pos_years}/{len(set(yrs))}"})
    R = pd.DataFrame(rows).sort_values("t", ascending=False)
    print(f"\nA2. every cell on the whole history (no selection; median beta), top 8 and bottom 3 by t of the edge before costs:")
    print(pd.concat([R.head(8), R.tail(3)]).to_string(index=False))
    print(f"   {len(R)} cells; with this many, |t| about 2.5-3 for the best one is expected by chance alone")

    # B. perp vs index, by year
    b = pd.concat([perp.rename("p"), idx.rename("i")], axis=1, join="inner").dropna()
    b["bp"] = 1e4 * np.log(b.p / b.i)
    prem_path = root / "h_premium.csv.gz"
    if prem_path.exists():
        pr = _load(root, "premium")
        b = b.join((pr * 1e4).rename("prem_bp"), how="left")
    rows = []
    for y, g in b.groupby(b.index.year):
        r = {"year": y, "hours": len(g), "basis_mean": g.bp.mean(), "basis_sd": g.bp.std(),
             "p1": g.bp.quantile(0.01), "p99": g.bp.quantile(0.99),
             "%h |dev|>10bp": (np.abs(g.bp - g.bp.median()) > 10).mean() * 100,
             "%h |dev|>20bp": (np.abs(g.bp - g.bp.median()) > 20).mean() * 100}
        if "prem_bp" in g:
            r["impact_sd"] = g.prem_bp.std()
        rows.append(r)
    print("\nB. perp vs its own index by year (hourly closes, bps)")
    print(pd.DataFrame(rows).to_string(index=False))

    # C. liquidity and funding, by year
    dv = (qv.resample("1D").sum())
    dv = dv[dv > 0]
    rows = []
    for y, g in dv.groupby(dv.index.year):
        r = {"year": y, "days": len(g), "traded_med_$m": g.median() / 1e6, "p10_$m": g.quantile(0.1) / 1e6,
             "p90_$m": g.quantile(0.9) / 1e6, "max_$m": g.max() / 1e6}
        if fser is not None:
            fy = fser[fser.index.year == y]
            if len(fy):
                r["funding_mean_bp"] = fy.mean() * 1e4
                r["funding_abs_bp"] = fy.abs().mean() * 1e4
        rows.append(r)
    print("\nC. BTCDOMUSDT liquidity and funding by year (traded value per day; funding per print)")
    print(pd.DataFrame(rows).to_string(index=False))
    return 0


def _daily_funding(root: Path, name: str) -> pd.Series:
    p = root / name
    if not p.exists():
        return pd.Series(dtype=float)
    s = _load(root, name.replace("h_", "").replace(".csv.gz", ""), "rate")
    return (s * 1e4).groupby(s.index.floor("D")).sum()


def _prints(root: Path, name: str) -> pd.DataFrame:
    """Funding prints (bp) with the hours each one covers and the interest-rate level for that interval.
    Binance: F = P + clamp(I - P, -0.05%, +0.05%), so F == I whenever the premium P sits in [I - 5 bp, I + 5 bp].
    I is taken as the most common print for each interval length (0.01% per 8 h on Binance)."""
    if not (root / name).exists():
        return pd.DataFrame(columns=["bp", "h", "I"])
    s = _load(root, name.replace("h_", "").replace(".csv.gz", ""), "rate") * 1e4
    gap = s.index.to_series().diff().dt.total_seconds() / 3600
    gap = gap.bfill().fillna(8)
    h = np.select([gap <= 1.5, gap <= 3, gap <= 6], [1, 2, 4], 8)
    df = pd.DataFrame({"bp": s.to_numpy(), "h": h}, index=s.index)
    lvl = {}
    for hh, g in df.groupby("h"):
        r = g.bp.round(4)
        m = r.mode()
        v = float(m.iloc[0]) if len(g) >= 50 and len(m) else hh / 8
        share = (r == v).mean()
        lvl[hh] = v if (0.3 <= v <= 1.2 or (v == 0 and share >= 0.2)) else hh / 8   # some contracts have I = 0
    df["I"] = df.h.map(lvl)
    return df


def _carry_frame(a, root: Path, f_dom: pd.Series | None = None) -> pd.DataFrame:
    """Daily P&L of the carry, bps of notional. f_dom overrides the BTCDOM funding (for scenarios)."""
    if f_dom is None:
        f_dom = _daily_funding(root, "h_funding.csv.gz")
    f_btc = _daily_funding(root, "h_funding_BTC.csv.gz")
    w = {k: float(v) for k, v in (x.split("=") for x in a.weights.split(","))}
    alts = {k: _daily_funding(root, f"h_funding_{k}.csv.gz") for k in w}
    alts = {k: v for k, v in alts.items() if len(v)}
    days = f_dom.index
    A = pd.DataFrame({k: v.reindex(days) for k, v in alts.items()})
    W = pd.DataFrame({k: np.where(A[k].notna(), w[k], 0.0) for k in A.columns}, index=days)
    f_alt = (A.fillna(0) * W).sum(axis=1) / W.sum(axis=1).replace(0, np.nan)
    perp, idx = _load(root, "perp"), _load(root, "index")
    b = (1e4 * np.log(perp / idx)).dropna()
    b_day = b.groupby(b.index.floor("D")).last().reindex(days).ffill()
    D = pd.DataFrame({"f_dom": f_dom, "f_btc": f_btc.reindex(days), "f_alt": f_alt, "basis": b_day}).dropna()
    D["btc_leg"] = -D.f_btc if getattr(a, "btc_leg", "perp") == "perp" else 0.0   # spot BTC pays no funding
    D["funding"] = D.f_dom + D.btc_leg + D.f_alt
    D["basis_pnl"] = -D.basis.diff().fillna(0)
    D["rebal"] = np.where(D.index.dayofweek == 3, -a.rebal_bp, 0.0)            # Thursdays
    D["pnl"] = D.funding + D.basis_pnl + D.rebal
    return D


def _capital(a, L: float, legs_on_futures: int = 3) -> tuple[float, float]:
    """(capital, room to liquidation), both per $1 of notional N, cross margin.
    perp: BTCDOM, BTC and alts all futures -> margin 3N/L.
    spot: BTC held as spot (fully paid) and posted as collateral at `btc_collateral`; only BTCDOM and alts on futures."""
    if getattr(a, "btc_leg", "perp") == "perp":
        cap = legs_on_futures / L
        return cap, cap - a.mmr_pct / 100 * legs_on_futures
    fut = legs_on_futures - 1
    extra = max(0.0, fut / L - a.btc_collateral)                 # USDT needed on top of the BTC collateral
    return 1 + extra, a.btc_collateral + extra - a.mmr_pct / 100 * fut


def _cstats(g: pd.DataFrame, col: str = "pnl") -> dict:
    x = g[col]
    cum = x.cumsum()
    yrs = len(g) / 365
    return {"days": len(g), "total_%yr": x.sum() / 100 / yrs,
            "sharpe": x.mean() / x.std() * np.sqrt(365) if x.std() > 0 else np.nan,
            "max_dd_bp": (cum - cum.cummax()).min(), "worst_day_bp": x.min(),
            "pos_months_%": (x.groupby(g.index.to_period("M")).sum() > 0).mean() * 100}


def cmd_carry(a) -> int:
    """Short BTCDOMUSDT perp + long the index (replicated as long BTC, short alts by weight), held throughout.
    Daily P&L (bps of notional) = funding received on the perp - funding paid on the BTC leg + funding received
    on the short alts - change in the perp-index basis - weekly rebalancing cost."""
    root = Path(a.data).expanduser()
    f_dom = _daily_funding(root, "h_funding.csv.gz")
    f_btc = _daily_funding(root, "h_funding_BTC.csv.gz")
    w = {k: float(v) for k, v in (x.split("=") for x in a.weights.split(","))}
    alts = {k: _daily_funding(root, f"h_funding_{k}.csv.gz") for k in w}
    alts = {k: v for k, v in alts.items() if len(v)}
    days = f_dom.index
    A = pd.DataFrame({k: v.reindex(days) for k, v in alts.items()})
    W = pd.DataFrame({k: np.where(A[k].notna(), w[k], 0.0) for k in A.columns}, index=days)
    f_alt = (A.fillna(0) * W).sum(axis=1) / W.sum(axis=1).replace(0, np.nan)
    perp, idx = _load(root, "perp"), _load(root, "index")
    b = (1e4 * np.log(perp / idx)).dropna()
    b_day = b.groupby(b.index.floor("D")).last().reindex(days).ffill()
    D = pd.DataFrame({"f_dom": f_dom, "f_btc": f_btc.reindex(days), "f_alt": f_alt, "basis": b_day}).dropna()
    D["funding"] = D.f_dom - D.f_btc + D.f_alt
    D["basis_pnl"] = -D.basis.diff().fillna(0)
    D["rebal"] = np.where(D.index.dayofweek == 3, -a.rebal_bp, 0.0)            # Thursdays
    D["pnl"] = D.funding + D.basis_pnl + D.rebal
    D["dom_only"] = D.f_dom + D.basis_pnl + D.rebal                             # if the hedge legs paid nothing

    def stats(g):
        cum = g.pnl.cumsum()
        dd = (cum - cum.cummax()).min()
        yrs = len(g) / 365
        return {"days": len(g), "BTCDOM_funding_%yr": g.f_dom.sum() / 100 / yrs, "BTC_leg_%yr": -g.f_btc.sum() / 100 / yrs,
                "alt_legs_%yr": g.f_alt.sum() / 100 / yrs, "basis_bp": g.basis_pnl.sum(), "rebal_bp": g.rebal.sum(),
                "total_%yr": g.pnl.sum() / 100 / yrs, "sharpe": g.pnl.mean() / g.pnl.std() * np.sqrt(365),
                "max_dd_bp": dd, "worst_day_bp": g.pnl.min(), "pos_months_%": (g.pnl.groupby(g.index.to_period("M")).sum() > 0).mean() * 100}

    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.float_format", lambda v: f"{v:,.2f}")
    print(f"carry: short BTCDOMUSDT perp + long index replica, held; {D.index[0].date()} .. {D.index[-1].date()} ({len(D)} days)")
    print(f"hedge weights for alt funding: {a.weights} (normalised over assets with data); rebalance {a.rebal_bp} bp per week")
    rows = [{"year": y, **stats(g)} for y, g in D.groupby(D.index.year)]
    rows.append({"year": "ALL", **stats(D)})
    print(pd.DataFrame(rows).to_string(index=False))
    q = D.pnl.groupby(D.index.to_period("Q")).sum()
    print(f"\nquarters positive: {(q > 0).sum()} of {len(q)};  worst quarter {q.min():+.0f} bp ({q.idxmin()}), "
          f"best {q.max():+.0f} bp ({q.idxmax()})")
    print(f"entry + exit once (taker on 22 legs) costs about {a.entry_exit_bp:g} bp in total, not included above")
    print("\nBTCDOM funding vs the hedge legs, mean bp per day:  BTCDOM %+.2f  BTC leg %+.2f  alt legs %+.2f" %
          (D.f_dom.mean(), -D.f_btc.mean(), D.f_alt.mean()))
    oi_p = root / "h_open_interest.csv"
    if oi_p.exists():
        oi = pd.read_csv(oi_p)
        col = "sumOpenInterestValue" if "sumOpenInterestValue" in oi else oi.columns[-1]
        v = pd.to_numeric(oi[col], errors="coerce")
        print(f"open interest BTCDOMUSDT, last {len(oi)} days: median ${v.median() / 1e6:.1f}m, "
              f"min ${v.min() / 1e6:.1f}m, max ${v.max() / 1e6:.1f}m")
    D.to_csv(root / "carry_daily.csv")
    print(f"saved {root / 'carry_daily.csv'}")
    return 0


# ── open-interest history (daily metrics files) ────────────────────────────────
def _metrics_day(sym: str, day: pd.Timestamp):
    raw = _http(f"{VISION}/futures/um/daily/metrics/{sym}/{sym}-metrics-{day:%Y-%m-%d}.zip", tries=3)
    if raw is None:
        return None
    try:
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            df = pd.read_csv(z.open(z.namelist()[0]))
    except Exception:                                          # noqa: BLE001
        return None
    col = "sum_open_interest_value" if "sum_open_interest_value" in df else df.columns[3]
    v = pd.to_numeric(df[col], errors="coerce").dropna()
    if not len(v):
        return None
    r = {"day": f"{day:%Y-%m-%d}", "oi_usd": float(v.median()), "oi_usd_last": float(v.iloc[-1])}
    if "count_long_short_ratio" in df:
        r["acct_long_short"] = float(pd.to_numeric(df["count_long_short_ratio"], errors="coerce").median())
    return r


def cmd_oi(a) -> int:
    """Download BTCDOMUSDT open interest for every day since listing (data.binance.vision daily metrics)."""
    from concurrent.futures import ThreadPoolExecutor
    root = Path(a.data).expanduser()
    root.mkdir(parents=True, exist_ok=True)
    now = pd.Timestamp.utcnow().tz_localize(None).floor("D")
    days = pd.date_range(pd.Timestamp(a.start), now - pd.Timedelta(days=1), freq=f"{a.oi_step}D")
    print(f"open interest: trying {len(days)} days ({days[0].date()} .. {days[-1].date()}), 8 at a time", flush=True)
    rows, done = [], 0
    with ThreadPoolExecutor(8) as ex:
        for r in ex.map(lambda d: _metrics_day("BTCDOMUSDT", d), days):
            done += 1
            if r:
                rows.append(r)
            if done % 200 == 0:
                print(f"  {done}/{len(days)} days, {len(rows)} with data", flush=True)
    if not rows:
        print("  nothing found")
        return 1
    O = pd.DataFrame(rows).sort_values("day")
    O.to_csv(root / "h_oi_daily.csv", index=False)
    print(f"  saved {len(O)} days  {O.day.iloc[0]} .. {O.day.iloc[-1]}  -> {root / 'h_oi_daily.csv'}")
    return 0


# ── risk: capacity, timing, margin ─────────────────────────────────────────────
def cmd_risk(a) -> int:
    """What could break the carry: (1) how much of BTCDOM funding is the fixed interest component that survives
    if our short removes the premium; (2) open interest and size; (3) two pre-set timing rules vs always holding;
    (4) margin, leverage and one-leg-lost moves; (5) the plain BTC cash-and-carry as a benchmark."""
    root = Path(a.data).expanduser()
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.float_format", lambda v: f"{v:,.2f}")
    D = _carry_frame(a, root)
    y0, y1 = D.index[0], D.index[-1]
    if a.btc_leg == "spot":
        print(f"VARIANT: BTC leg held as SPOT (no BTC funding paid), posted as futures collateral at {a.btc_collateral:g}\n")

    # 1. funding mechanics
    names = {"BTCDOM": "h_funding.csv.gz", "BTC": "h_funding_BTC.csv.gz"}
    names.update({k: f"h_funding_{k}.csv.gz" for k in (x.split("=")[0] for x in a.weights.split(","))})
    rows = []
    P = {}
    for k, f in names.items():
        p = _prints(root, f)
        if not len(p):
            continue
        p = p[(p.index >= y0) & (p.index < y1 + pd.Timedelta(days=1))]
        P[k] = p
        at = (p.bp - p.I).abs() < 0.005
        per_day = p.bp.groupby(p.index.floor("D")).sum()
        exc = (p.bp - p.I).groupby(p.index.floor("D")).sum()
        rows.append({"asset": k, "prints": len(p), "hours_each": "/".join(str(x) for x in sorted(p.h.unique())),
                     "I_bp(8h)": float((p.I * 8 / p.h).median()), "%_at_I": at.mean() * 100,
                     "%_above_I": ((p.bp > p.I) & ~at).mean() * 100, "%_0_to_I": ((p.bp > 0) & (p.bp < p.I) & ~at).mean() * 100,
                     "%_negative": (p.bp < 0).mean() * 100, "mean_%yr": per_day.mean() * 365 / 100,
                     "excess_over_I_%yr": exc.mean() * 365 / 100})
    print(f"1. funding mechanics, {y0.date()} .. {y1.date()}  (F = P + clamp(I - P, +-5 bp): F == I while the premium is "
          f"between I-5 and I+5 bp)")
    print(pd.DataFrame(rows).to_string(index=False))

    if "BTCDOM" in P:
        p = P["BTCDOM"]
        floor_daily = np.minimum(p.bp, p.I).groupby(p.index.floor("D")).sum()
        Dn = _carry_frame(a, root, f_dom=floor_daily)
        Dn = Dn[(Dn.index >= y0) & (Dn.index <= y1)]
        rows = []
        for y in sorted(set(D.index.year)) + ["ALL"]:
            g, gn = (D, Dn) if y == "ALL" else (D[D.index.year == y], Dn[Dn.index.year == y])
            rows.append({"year": y, "actual_%yr": _cstats(g)["total_%yr"], "floor_%yr": _cstats(gn)["total_%yr"],
                         "floor_sharpe": _cstats(gn)["sharpe"], "floor_max_dd_bp": _cstats(gn)["max_dd_bp"],
                         "BTCDOM_actual_%yr": g.f_dom.sum() / 100 / (len(g) / 365),
                         "BTCDOM_floor_%yr": gn.f_dom.sum() / 100 / (len(gn) / 365)})
        print("\n   floor scenario: our short removes every bit of BTCDOM premium above the interest rate "
              "(each print capped at I; negative prints kept); hedge legs unchanged")
        print(pd.DataFrame(rows).to_string(index=False))
        prem_p = root / "h_premium.csv.gz"
        if prem_p.exists():
            pr = _load(root, "premium") * 1e4
            print("   floor breaks only if the premium stays below I-5 bp (about -4 bp); share of hours it already was, by year: " +
                  ", ".join(f"{y} {(g < -4).mean() * 100:.1f}%" for y, g in pr.groupby(pr.index.year)))

    # 2. open interest and size
    qv = _load(root, "perp", "qvol")
    dv = qv.resample("1D").sum()
    dv = dv[dv > 0]
    oi_p = root / "h_oi_daily.csv"
    print("\n2. size")
    if oi_p.exists():
        O = pd.read_csv(oi_p)
        O = pd.Series(O.oi_usd.to_numpy(), index=pd.to_datetime(O.day)).sort_index()
        rows = []
        for y, g in O.groupby(O.index.year):
            rows.append({"year": y, "days": len(g), "OI_med_$m": g.median() / 1e6, "OI_min_$m": g.min() / 1e6,
                         "OI_max_$m": g.max() / 1e6, "traded_med_$m": dv[dv.index.year == y].median() / 1e6,
                         "BTCDOM_fund_%yr": D.f_dom[D.index.year == y].mean() * 365 / 100})
        print(pd.DataFrame(rows).to_string(index=False))
        mo = pd.DataFrame({"oi": O.groupby(O.index.to_period("M")).median(),
                           "f": D.f_dom.groupby(D.index.to_period("M")).mean()}).dropna()
        if len(mo) > 12:
            print(f"   monthly BTCDOM funding vs open interest, rank correlation: levels {mo.oi.corr(mo.f, method='spearman'):+.2f}, "
                  f"changes {mo.oi.pct_change().corr(mo.f.diff(), method='spearman'):+.2f}  ({len(mo)} months; association, not cause)")
        ref_oi = O[O.index >= O.index[-1] - pd.Timedelta(days=90)].median()
    else:
        print("   no h_oi_daily.csv (run the `oi` command); using the 30-day snapshot if present")
        snap = root / "h_open_interest.csv"
        ref_oi = np.nan
        if snap.exists():
            s = pd.read_csv(snap)
            ref_oi = pd.to_numeric(s["sumOpenInterestValue"] if "sumOpenInterestValue" in s else s.iloc[:, -1],
                                   errors="coerce").median()
    ref_dv = dv[dv.index >= dv.index[-1] - pd.Timedelta(days=90)].median()
    print(f"   last 90 days: open interest median ${ref_oi / 1e6:.1f}m, traded median ${ref_dv / 1e6:.1f}m per day")
    rows = []
    for n in (0.25e6, 0.5e6, 1e6, 2e6, 5e6):
        rows.append({"position_$m": n / 1e6, "%_of_OI": n / ref_oi * 100, "days_to_build_at_10%_of_volume": n / (0.1 * ref_dv),
                     "carry_$k_per_yr_at_actual": n * _cstats(D)["total_%yr"] / 100 / 1e3})
    print(pd.DataFrame(rows).to_string(index=False))

    # 3. timing rules, fixed in advance (no fitting)
    c = a.entry_exit_bp / 2
    D3 = D.iloc[30:].copy()
    sig = {"always": pd.Series(True, index=D3.index),
           "trail30_funding>0": (D.funding.rolling(30).sum().shift(1) > 0).iloc[30:],
           "trail7_funding>0": (D.funding.rolling(7).sum().shift(1) > 0).iloc[30:]}
    out = {}
    for name, s in sig.items():
        pos = s.astype(float)
        sw = pos.diff().fillna(pos.iloc[0])
        pnl = pos * D3.pnl - sw.abs() * c
        pnl.iloc[-1] -= pos.iloc[-1] * c
        out[name] = (pnl, pos, int((sw > 0).sum()))
    rows = []
    for y in sorted(set(D3.index.year)) + ["ALL"]:
        r = {"year": y}
        for name, (pnl, pos, ent) in out.items():
            m = (pnl.index.year == y) if y != "ALL" else np.ones(len(pnl), bool)
            g = pd.DataFrame({"pnl": pnl[m]})
            r[f"{name}_%yr"] = _cstats(g)["total_%yr"]
            if name != "always":
                r[f"{name}_in%"] = pos[m].mean() * 100
        rows.append(r)
    print(f"\n3. timing rules set in advance (decided on data to the previous day; {a.entry_exit_bp:g} bp per round trip "
          f"charged on every entry and exit)")
    print(pd.DataFrame(rows).to_string(index=False))
    print("   " + ";  ".join(f"{n}: {ent} entries, Sharpe {_cstats(pd.DataFrame({'pnl': p}))['sharpe']:.2f}, "
                           f"max DD {_cstats(pd.DataFrame({'pnl': p}))['max_dd_bp']:.0f} bp"
                           for n, (p, _, ent) in out.items()))

    # 4. margin, leverage, one leg lost
    idx = np.log(_load(root, "index"))
    rows = []
    for hrs, lab in ((1, "1h"), (24, "1d"), (168, "1w"), (720, "30d")):
        mv = (idx.diff(hrs) * 1e4).dropna()
        rows.append({"horizon": lab, "p1_bp": mv.quantile(0.01), "p99_bp": mv.quantile(0.99),
                     "worst_down_bp": mv.min(), "worst_up_bp": mv.max()})
    print("\n4. BTCDOM index moves (what one leg would be exposed to if the other side were closed, e.g. by ADL, "
          "until it is rehedged)")
    print(pd.DataFrame(rows).to_string(index=False))
    tot = _cstats(D)
    worst_1d = (idx.diff(24) * 1e4).abs().max()
    rows = []
    for L in (float(x) for x in a.levs.split(",")):
        cap, room = _capital(a, L)
        rows.append({"leverage_on_gross": L, "capital_per_$1_notional": cap, "return_on_capital_%yr": tot["total_%yr"] / cap,
                     "max_dd_%_of_capital": tot["max_dd_bp"] / 100 / cap, "room_to_liquidation_%_of_N": room * 100,
                     "room / worst_1d_index_move": room * 1e4 / worst_1d})
    print(f"   cross margin, maintenance about {a.mmr_pct:g}% of each leg; history carry {tot['total_%yr']:.2f}%/yr on notional; "
          f"BTC leg {a.btc_leg}")
    print(pd.DataFrame(rows).to_string(index=False))

    # 5. benchmark: plain BTC cash-and-carry (short BTCUSDT perp + long BTC spot)
    L = float(a.levs.split(",")[1] if "," in a.levs else a.levs)
    cap_dom, _ = _capital(a, L)
    cap_cc = 1 + max(0.0, 1 / L - a.btc_collateral)              # spot BTC as collateral for the one short perp
    rows = []
    for y in sorted(set(D.index.year)) + ["ALL"]:
        g = D if y == "ALL" else D[D.index.year == y]
        yrs = len(g) / 365
        b_not = g.f_btc.sum() / 100 / yrs
        rows.append({"year": y, "BTCDOM_carry_%yr_notional": _cstats(g)["total_%yr"], "BTC_cash_carry_%yr_notional": b_not,
                     f"BTCDOM_on_capital_L{L:g}": _cstats(g)["total_%yr"] / cap_dom,
                     f"BTC_cash_carry_on_capital_L{L:g}": b_not / cap_cc})
    print(f"\n5. benchmark: short BTCUSDT perp + long BTC spot (spot posted as collateral at {a.btc_collateral:g}; "
          f"perp margin at {L:g}x; before its own costs). BTCDOM capital per $1: {cap_dom:.2f}; cash-and-carry: {cap_cc:.2f}")
    print(pd.DataFrame(rows).to_string(index=False))
    return 0


def _liquidations(c: np.ndarray, room_bp: float) -> tuple[int, list]:
    """Hourly cumulative P&L c (bp of N). Profits are swept as they come, so the account always holds just the buffer:
    a liquidation is a drawdown from the running peak deeper than the room (buffer - maintenance). After one, the
    position is reopened with a fresh buffer (the peak resets)."""
    if room_bp <= 0:
        return len(c), [0]
    n, where, peak = 0, [], c[0]
    for k in range(len(c)):
        if c[k] > peak:
            peak = c[k]
        elif peak - c[k] > room_bp:
            n += 1
            where.append(k)
            peak = c[k]
    return n, where


def cmd_pilot(a) -> int:
    """Sizing on prime-broker terms: BTC held as spot collateral at a 0 haircut with free financing and one cross margin
    over all legs. The BTC leg is its own margin, so own capital is only a buffer on top of the perp legs' maintenance.
    For each buffer (or venue leverage) the hourly path since 2021 is replayed to count liquidations; income per $1 of
    notional comes from the history (actual, and the worst case where our short removes the BTCDOM premium)."""
    root = Path(a.data).expanduser()
    a.btc_leg = "spot"
    legs = 3.0                                                    # BTCDOM N, BTC N, alts N
    perp_legs = 2.0                                               # BTCDOM short + alt shorts carry maintenance
    leg_rt = a.rt_bp if a.rt_per == "leg" else a.rt_bp / legs     # round turn per unit of one leg, bp
    once_bp = leg_rt * legs                                       # entry + exit of the whole position, bp of N
    a.rebal_bp = a.turnover * leg_rt / 2                          # weekly: turnover x one side
    fin_day = a.fin_pct / 365 * 100                               # bp of N per day
    mm = a.mmr_pct * perp_legs                                    # % of N

    D = _carry_frame(a, root)
    D["pnl"] = D.pnl - fin_day
    p = _prints(root, "h_funding.csv.gz")
    floor_daily = np.minimum(p.bp, p.I).groupby(p.index.floor("D")).sum()
    Dn = _carry_frame(a, root, f_dom=floor_daily)
    Dn["pnl"] = Dn.pnl - fin_day
    Dn = Dn[Dn.index.isin(D.index)]
    last = D.index[-1] - pd.Timedelta(days=365)
    rate = {"hist": D.pnl.mean() * 365 / 100, "12m": D.pnl[D.index > last].mean() * 365 / 100,
            "floor_12m": Dn.pnl[Dn.index > last].mean() * 365 / 100, "floor_hist": Dn.pnl.mean() * 365 / 100}

    # hourly path: basis marked every hour, funding and rebalancing booked at the end of each day
    perp, idx = _load(root, "perp"), _load(root, "index")
    b = (1e4 * np.log(perp / idx)).dropna()
    b = b[(b.index >= D.index[0]) & (b.index < D.index[-1] + pd.Timedelta(days=1))]
    hr = -b.diff().fillna(0)
    rest = (D.funding + D.rebal - fin_day)
    day_end = hr.groupby(hr.index.floor("D")).apply(lambda g: g.index[-1])
    booked = pd.Series(0.0, index=hr.index)
    common = rest.index.intersection(day_end.index)
    booked.loc[day_end.loc[common].to_numpy()] = rest.loc[common].to_numpy()
    c = (hr + booked).cumsum().to_numpy()
    li = np.log(idx)
    mv1 = (li.diff(1).abs() * 1e4).dropna()
    mv24 = (li.diff(24).abs() * 1e4).dropna()

    track_dd = track_worst = 0.0
    ex = Path(a.exact).expanduser()
    if ex.exists():
        E = pd.read_csv(ex, index_col=0)
        if "track_pnl" in E:
            t = E.track_pnl.fillna(0)
            ct = t.cumsum()
            track_dd, track_worst = -(ct - ct.cummax()).min(), -t.min()

    oi_p = root / "h_oi_daily.csv"
    ref_oi = np.nan
    if oi_p.exists():
        O = pd.read_csv(oi_p)
        O = pd.Series(O.oi_usd.to_numpy(), index=pd.to_datetime(O.day)).sort_index()
        ref_oi = O[O.index >= O.index[-1] - pd.Timedelta(days=90)].median()

    pd.set_option("display.width", 240)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.float_format", lambda v: f"{v:,.1f}")
    st, stn = _cstats(D), _cstats(Dn)
    print(f"PILOT SIZING  {D.index[0].date()} .. {D.index[-1].date()}  ({len(c):,} hours replayed)")
    print(f"terms: BTC spot as collateral (haircut 0), financing {a.fin_pct:g}%/yr, one cross margin; round turn "
          f"{a.rt_bp:g} bp per {a.rt_per} -> entry+exit {once_bp:.1f} bp of N once, rebalancing {a.rebal_bp:.2f} bp/week; "
          f"maintenance {a.mmr_pct:g}% on each perp leg = {mm:.2f}% of N")
    print(f"\nincome, % a year on notional N:  history {rate['hist']:.1f}   last 12 months {rate['12m']:.1f}   "
          f"worst case (premium removed): history {rate['floor_hist']:.1f}, last 12 months {rate['floor_12m']:.1f}")
    print(f"losses, % of N:  worst drawdown {abs(st['max_dd_bp']) / 100:.2f} (worst case {abs(stn['max_dd_bp']) / 100:.2f}); "
          f"worst day {max(0.0, -st['worst_day_bp']) / 100:.2f}; worst 1-hour basis jump {max(0.0, -hr.min()) / 100:.2f}")
    if ex.exists():
        print(f"replica tracking (exact 180 days, our weights): worst day {track_worst / 100:.2f}, worst drawdown "
              f"{track_dd / 100:.2f} % of N  (Binance's published quantities would track better)")
    print(f"index move if a leg is lost (ADL): worst 1 hour {mv1.max() / 100:.1f}%, worst 1 day {mv24.max() / 100:.1f}%")

    rows = []
    for buf in (float(x) for x in a.buffers.split(",")):
        room = (buf - mm) * 100                                   # bp of N
        n_liq, where = _liquidations(c, room)
        n_liq_t, _ = _liquidations(c, room - track_dd)
        first = "; ".join(str(b.index[k].date()) for k in where[:4]) if room > 0 and where else ""
        rows.append({"buffer_%N": buf, "perp_leverage_x": perp_legs / buf * 100, "room_%N": room / 100,
                     "liquidations_since_2021": n_liq if room > 0 else "instantly",
                     "with_tracking": n_liq_t if room - track_dd > 0 else "instantly",
                     "P(liq)_leg_lost_1h_%": (mv1 > room).mean() * 100 if room > 0 else 100.0,
                     "P(liq)_leg_lost_1d_%": (mv24 > room).mean() * 100 if room > 0 else 100.0,
                     "first_liquidations": first})
    print("\nsurvival by buffer (own capital as % of notional; leverage = perp legs / buffer). Hourly replay since 2021, "
          "profits swept, so the account always holds only the buffer")
    print(pd.DataFrame(rows).to_string(index=False))

    rows = []
    for n_m in (float(x) for x in a.notionals.split(",")):
        n = n_m * 1e6
        for buf in (float(x) for x in a.buffers.split(",")):
            cap = n * buf / 100
            inc_hi, inc_lo = n * rate["12m"] / 100, n * rate["floor_12m"] / 100
            rows.append({"notional_$m": n_m, "%_of_OI": n / ref_oi * 100, "buffer_%N": buf, "capital_$k": cap / 1e3,
                         "income_12m_$k": inc_hi / 1e3, "income_worstcase_$k": inc_lo / 1e3,
                         "ROC_12m_%": inc_hi / cap * 100, "ROC_worstcase_%": inc_lo / cap * 100,
                         "entry_exit_$k": n * once_bp / 1e4 / 1e3})
    print("\nsizing grid (income before the one-off entry/exit cost; at 10%+ of open interest expect the worst-case column)")
    print(pd.DataFrame(rows).to_string(index=False))

    buf = float(a.show_buffer)
    rows = []
    for y in sorted(set(D.index.year)) + ["ALL"]:
        g = D if y == "ALL" else D[D.index.year == y]
        gn = Dn if y == "ALL" else Dn[Dn.index.year == y]
        sg, sgn = _cstats(g), _cstats(gn)
        rows.append({"year": y, "carry_%N": sg["total_%yr"], f"ROC_%_buffer{buf:g}": sg["total_%yr"] / buf * 100,
                     "worst_case_%N": sgn["total_%yr"], f"ROC_worst_%_buffer{buf:g}": sgn["total_%yr"] / buf * 100,
                     "max_dd_%_of_capital": sg["max_dd_bp"] / buf, "worst_day_%_of_capital": sg["worst_day_bp"] / buf})
    print(f"\nby year at a {buf:g}% buffer (capital = {buf:g}% of notional)")
    print(pd.DataFrame(rows).to_string(index=False))
    return 0


# ── the real hedge: linear legs against a convex index ─────────────────────────
# BTCDOM = sum_i q_i * BTC/ALT_i with q_i fixed for a week. BTC/ALT is convex in the alt price, so a position held
# in dollars (long BTC, short alts) cannot follow the index: over an interval it lags by
#     sum_i w_i * r_A (r_A - r_B) / (1 + r_A)      (expected value ~ sum_i w_i (s_A^2 - rho s_A s_B) per year)
# A short perp hedged this way pays that; the long perp (R side) earns it. `carry` and `pilot` above assume the
# replica equals the index and therefore leave this term out.
KINDS["spot"] = ("spot/monthly/klines/{s}/1h/{s}-1h-{m}.zip", SAPI, "/api/v3/klines", "symbol")
ALTS_HIST = ("ETH,BNB,XRP,ADA,SOL,DOGE,DOT,LUNA,AVAX,MATIC,POL,SHIB,LTC,UNI,LINK,TRX,BCH,ATOM,XLM,ALGO,ETC,VET,FIL,"
             "ICP,THETA,XMR,EOS,AAVE,FTT,AXS,SAND,MANA,NEAR,FTM,EGLD,HBAR,XTZ,APT,ARB,OP,TON,SUI,TAO,PEPE,ENA,ONDO,"
             "WLD,TRUMP,WLFI,INJ,RENDER,IMX,STX,SEI,TIA,MKR,LDO,CRV,GRT,QNT,CAKE,NEO,CHZ,ZEC,KSM,RUNE,FET,BONK,WIF,"
             "JUP,S")
ANCHOR_H = pd.Timestamp("2026-01-01 08:00")       # a Thursday 08:00 UTC: BTCDOM quantities are reset weekly
WEEK = pd.Timedelta(days=7)


def _span(start: str):
    now = pd.Timestamp.utcnow().tz_localize(None)
    this_month = pd.Timestamp(year=now.year, month=now.month, day=1)
    return pd.date_range(pd.Timestamp(start), this_month, freq="MS")[:-1], this_month, _ms(now.floor("h"))


def cmd_components(a) -> int:
    """Hourly spot closes (and quote volume) of BTC and the candidate alts, and each alt's USDT-perp funding."""
    from concurrent.futures import ThreadPoolExecutor
    root = Path(a.data).expanduser()
    for sub in ("spot", "funding"):
        (root / "comp" / sub).mkdir(parents=True, exist_ok=True)
    months, this_month, end = _span(a.start)
    assets = ["BTC"] + [x.strip() for x in a.alts.split(",") if x.strip()]

    def one(asset: str) -> str:
        msg = [f"{asset:7s}"]
        parts = [p for m in months if (p := _bulk("spot", f"{asset}USDT", m)) is not None]
        tail = _rest("spot", f"{asset}USDT", _ms(this_month), end)
        if tail is not None:
            parts.append(tail)
        if parts:
            df = pd.concat(parts).drop_duplicates("ts").sort_values("ts")
            df.to_csv(root / "comp" / "spot" / f"{asset}.csv.gz", index=False)
            msg.append(f"spot {len(df):6,} h from {pd.to_datetime(df.ts.min(), unit='ms').date()}")
        else:
            msg.append("spot -")
        if asset != "BTC":
            for sym in (f"{asset}USDT", f"1000{asset}USDT"):
                fp = [p for m in months if (p := _funding_month(sym, m)) is not None]
                ft = _funding_rest(sym, _ms(this_month), end)
                if ft is not None:
                    fp.append(ft)
                if fp:
                    f = pd.concat(fp).drop_duplicates("ts").sort_values("ts")
                    f.to_csv(root / "comp" / "funding" / f"{asset}.csv.gz", index=False)
                    msg.append(f"funding {sym} {len(f):,}")
                    break
            else:
                msg.append("funding -")
        return "  ".join(msg)

    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        for line in ex.map(one, assets):
            print(" ", line, flush=True)
    return 0


def _nnls(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    from scipy.optimize import nnls
    scale = A.mean(axis=0)
    x, _ = nnls(A / scale, b, maxiter=50 * A.shape[1])
    return x / scale


def _load_comp(root: Path, grid: pd.DatetimeIndex):
    close, qvol, fund = {}, {}, {}
    for f in sorted((root / "comp" / "spot").glob("*.csv.gz")):
        df = pd.read_csv(f)
        ix = pd.DatetimeIndex(pd.to_datetime(df.ts.astype("int64"), unit="ms")).floor("h")
        d = pd.DataFrame({"c": df.close.to_numpy(), "v": df.qvol.to_numpy()}, index=ix)
        d = d[~d.index.duplicated()].sort_index().reindex(grid)
        close[f.name.split(".")[0]] = d.c.ffill(limit=3)
        qvol[f.name.split(".")[0]] = d.v.fillna(0)
    for f in sorted((root / "comp" / "funding").glob("*.csv.gz")):
        df = pd.read_csv(f)
        fund[f.name.split(".")[0]] = pd.Series(df.rate.to_numpy(), index=pd.to_datetime(df.ts.astype("int64"), unit="ms"))
    return pd.DataFrame(close), pd.DataFrame(qvol), fund


def _prints_to_bars(grid: pd.DatetimeIndex, s: pd.Series | None) -> np.ndarray:
    """Funding prints (decimal rates) summed into the hourly bar that contains them."""
    out = np.zeros(len(grid))
    if s is None or not len(s):
        return out
    pos = grid.searchsorted(s.index.floor("h"), side="left")
    ok = pos < len(grid)
    np.add.at(out, pos[ok], s.to_numpy()[ok])
    return out


def _reconstruct(I: pd.Series, Bs: pd.Series, A: pd.DataFrame, V: pd.DataFrame, top_k: int):
    """Every BTCDOM week: non-negative least squares of the index on BTC/ALT ratios -> quantities q_i.
    Candidates: alts with >= 95% of the week's hours, the top_k by trailing 30-day quote volume."""
    wk = np.floor(((I.index + pd.Timedelta(minutes=59)) - ANCHOR_H) / WEEK).astype(int)
    ratios = A.rdiv(Bs, axis=0)
    vol30 = V.rolling(24 * 30, min_periods=24).sum().shift(1)
    Q = np.zeros(A.shape)
    rows = []
    for w in np.unique(wk):
        m = np.where(wk == w)[0]
        if len(m) < 24:
            continue
        cov = ratios.iloc[m].notna().mean()
        v = vol30.iloc[m[0]]
        cands = [c for c in A.columns if cov[c] >= 0.95 and np.isfinite(v.get(c, np.nan))]
        cands = sorted(cands, key=lambda c: -v[c])[:top_k]
        if not cands:
            continue
        R = ratios.iloc[m][cands].ffill().bfill().to_numpy()
        y = I.iloc[m].to_numpy()
        q = _nnls(R, y)
        res = 1e4 * np.log(y / (R @ q))
        Q[np.ix_(m, [A.columns.get_loc(c) for c in cands])] = q
        contrib = q * R.mean(axis=0)
        wts = contrib / contrib.sum()
        top = np.argsort(-wts)[:5]
        rows.append({"week": I.index[m[0]], "hours": len(m), "cands": len(cands), "legs": int((wts > 0.001).sum()),
                     "resid_sd_bp": np.std(res), "max_abs_resid_bp": np.max(np.abs(res)),
                     "top": "  ".join(f"{cands[i]} {wts[i] * 100:.0f}" for i in top if wts[i] > 0.005)})
    return wk, Q, pd.DataFrame(rows)


def _linear_paths(I, P, Bs, A, Q, wk, f_dom, f_btc, F_alt, H: int, btc_leg: str, leg_rt: float) -> pd.DataFrame:
    """Hourly P&L (bp of notional) of SHORT BTCDOM perp + linear hedge (long BTC $1, short alt_i $w_i), rehedged every
    H hours and at every weekly reset. The long side (R) is the mirror, with its own funding signs. Components:
    basis = perp vs index, recon = index vs our fitted basket, conv = fitted basket vs the linear legs (convexity)."""
    T, N = A.shape
    k = np.arange(T)
    Iv, Pv, Bv = I.to_numpy(), P.to_numpy(), Bs.to_numpy()
    Av = A.to_numpy()
    last_of_week = np.r_[wk[1:] != wk[:-1], False]
    start = (k % H == 0) | last_of_week
    start[0], start[-1] = True, False
    nxt = np.minimum(k + 1, T - 1)
    Qn = Q[nxt]                                                   # quantities of the week the hedge is held into
    val = np.where(Qn > 0, Qn * (Bv[:, None] / np.where(np.isfinite(Av), Av, np.nan)), 0.0)
    val = np.nan_to_num(val)
    X = val.sum(axis=1)
    W = np.divide(val, X[:, None], out=np.zeros_like(val), where=X[:, None] > 0)
    last = np.maximum.accumulate(np.where(start, k, 0))
    ref = np.r_[0, last[:-1]]                                     # the start each bar's position was set at
    Wr, Qr = W[ref], Qn[ref]
    with np.errstate(invalid="ignore", divide="ignore"):
        relA = np.where(Wr > 0, Av / Av[ref], 1.0)
        relA = np.where(np.isfinite(relA), relA, 1.0)
        relB, relP, relI = Bv / Bv[ref], Pv / Pv[ref], Iv / Iv[ref]
        Xk = np.nansum(np.where(Qr > 0, Qr * (Bv[:, None] / Av), 0.0), axis=1)
        relX = np.where(X[ref] > 0, Xk / X[ref], 1.0)
    lin = relB - (Wr * relA).sum(axis=1)                          # long BTC, short alts: return per $1
    comp = {"basis": -(relP - relI), "recon": -(relI - relX), "conv": -((relX - 1.0) - lin)}
    out = {}
    same = np.r_[False, ref[1:] == ref[:-1]]                      # bar k-1 in the same segment as bar k
    for name, lvl in comp.items():
        lvl = np.where(k == ref, 0.0, lvl)
        prev = np.r_[0.0, lvl[:-1]]
        out[name] = 1e4 * (lvl - np.where(same, prev, 0.0))
    alt_f = (Wr * F_alt).sum(axis=1)
    btc_f = f_btc if btc_leg == "perp" else 0.0
    out["fund_short"] = 1e4 * (f_dom - btc_f + alt_f)
    out["fund_long"] = 1e4 * (-f_dom + f_btc - alt_f)             # the R side shorts BTC as a perp
    # rehedge turnover at each start (perp, BTC and every alt leg back to $1 / $w)
    turn = np.zeros(T)
    s_idx = np.where(start)[0]
    for s in s_idx[1:]:
        r = ref[s]
        turn[s] = abs(relP[s] - 1) + abs(relB[s] - 1) + np.abs(W[s] - Wr[s] * relA[s]).sum()
    cost = turn * leg_rt / 2
    cost[0] += 3 * leg_rt / 2
    cost[-1] += 3 * leg_rt / 2
    out["cost"] = -cost
    # convexity "theory": sum_i w_i (r_A^2 - r_A r_B) bar by bar
    with np.errstate(invalid="ignore", divide="ignore"):
        rA = np.nan_to_num(Av / np.r_[Av[:1], Av[:-1]] - 1)
        rB = np.nan_to_num(Bv / np.r_[Bv[:1], Bv[:-1]] - 1)
    out["theory"] = 1e4 * (Wr * (rA ** 2 - rA * rB[:, None])).sum(axis=1)
    D = pd.DataFrame(out, index=I.index)
    D["short"] = D.basis + D.recon + D.conv + D.fund_short + D.cost
    D["long"] = -(D.basis + D.recon + D.conv) + D.fund_long + D.cost
    D["old_short"] = D.basis + D.fund_short + D.cost              # what `carry` assumed: replica == index
    return D


def _lstats(x: pd.Series) -> dict:
    yrs = len(x) / 8760
    d = x.groupby(x.index.floor("D")).sum()
    cum = x.cumsum()
    return {"%yr": x.sum() / 100 / yrs, "sharpe": d.mean() / d.std() * np.sqrt(365) if d.std() > 0 else np.nan,
            "max_dd_%N": (cum - cum.cummax()).min() / 100}


def _linear_core(a) -> dict:
    root = Path(a.data).expanduser()
    I, P = _load(root, "index"), _load(root, "perp")
    grid = I.index.intersection(P.index)
    A, V, fund = _load_comp(root, grid)
    if "BTC" not in A:
        raise SystemExit("no comp/spot/BTC.csv.gz: run  python research/btcdom_history.py components")
    Bs = A.pop("BTC")
    V = V.drop(columns="BTC")
    ok = np.isfinite(I.reindex(grid)) & np.isfinite(P.reindex(grid)) & np.isfinite(Bs)
    grid = grid[ok.to_numpy()]
    I, P, Bs, A, V = I.reindex(grid), P.reindex(grid), Bs.reindex(grid), A.reindex(grid), V.reindex(grid)
    wk, Q, R = _reconstruct(I, Bs, A, V, a.top_k)
    fitted = Q.sum(axis=1) > 0
    drop = int((~fitted).sum())
    I, P, Bs, A, Q, wk = I[fitted], P[fitted], Bs[fitted], A[fitted], Q[fitted], wk[fitted]
    grid = I.index
    f_dom = _prints_to_bars(grid, _load(root, "funding", "rate") if (root / "h_funding.csv.gz").exists() else None)
    f_btc = _prints_to_bars(grid, _load(root, "funding_BTC", "rate") if (root / "h_funding_BTC.csv.gz").exists() else None)
    F_alt = np.column_stack([_prints_to_bars(grid, fund.get(c)) for c in A.columns])
    leg_rt = a.rt_bp if a.rt_per == "leg" else a.rt_bp / 3
    pd.set_option("display.width", 240)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.float_format", lambda v: f"{v:,.2f}")
    print(f"LINEAR HEDGE  {grid[0]} .. {grid[-1]}  ({len(grid):,} hours; {drop} hours without a fitted week dropped)")
    print(f"index reconstruction: {len(R)} weeks, candidates per week up to {a.top_k}; residual sd median "
          f"{R.resid_sd_bp.median():.1f} bp, 95th pct {R.resid_sd_bp.quantile(0.95):.1f} bp; legs per week median "
          f"{R.legs.median():.0f}")
    if len(R):
        print(f"  last week {R.week.iloc[-1]}: {R.top.iloc[-1]}")
    print(f"costs: round turn {a.rt_bp:g} bp per {a.rt_per} -> {leg_rt:g} bp per leg; rehedge = turnover x half of it; "
          f"BTC leg on the short side: {a.btc_leg}")
    res = {"R": R}
    rows = []
    paths = {}
    for H in (int(x) for x in a.hedge_hours.split(",")):
        D = _linear_paths(I, P, Bs, A, Q, wk, f_dom, f_btc, F_alt, H, a.btc_leg, leg_rt)
        paths[H] = D
        yrs = len(D) / 8760
        for side in ("short", "long"):
            st = _lstats(D[side])
            sgn = 1 if side == "short" else -1
            last = D[D.index > D.index[-1] - pd.Timedelta(days=365)]
            rows.append({"rehedge_h": H, "side": side, "total_%yr": st["%yr"],
                         "funding_%yr": D[f"fund_{side}"].sum() / 100 / yrs,
                         "convexity_%yr": sgn * D.conv.sum() / 100 / yrs, "basis_%yr": sgn * D.basis.sum() / 100 / yrs,
                         "tracking_%yr": sgn * D.recon.sum() / 100 / yrs, "costs_%yr": D.cost.sum() / 100 / yrs,
                         "sharpe": st["sharpe"], "max_dd_%N": st["max_dd_%N"],
                         "last_365d_%": last[side].sum() / 100})
        rows.append({"rehedge_h": H, "side": "short, replica=index (old)", "total_%yr": _lstats(D.old_short)["%yr"],
                     "funding_%yr": D.fund_short.sum() / 100 / yrs, "convexity_%yr": 0.0,
                     "basis_%yr": D.basis.sum() / 100 / yrs, "tracking_%yr": 0.0, "costs_%yr": D.cost.sum() / 100 / yrs,
                     "sharpe": _lstats(D.old_short)["sharpe"], "max_dd_%N": _lstats(D.old_short)["max_dd_%N"],
                     "last_365d_%": D.old_short[D.index > D.index[-1] - pd.Timedelta(days=365)].sum() / 100})
    T = pd.DataFrame(rows)
    res["table"] = T
    print("\n1. both sides with a real (linear) hedge, % a year on notional N. convexity = what the linear legs lose to "
          "the index (short pays, long earns)")
    print(T.to_string(index=False))
    Hs = int(a.show_h) if int(a.show_h) in paths else list(paths)[0]
    D = paths[Hs]
    yrs = len(D) / 8760
    th = D.theory.sum() / 100 / yrs
    print(f"\n2. convexity check: sum w_i (r_A^2 - r_A r_B) from hourly returns = {th:.1f}% a year; measured at "
          f"{Hs} h rehedge {D.conv.sum() / 100 / yrs * -1:.1f}% a year (the two should be close)")
    res["theory"], res["conv"] = th, -D.conv.sum() / 100 / yrs
    rows = []
    for y, g in D.groupby(D.index.year):
        gy = len(g) / 8760
        rows.append({"year": y, "BTCDOM_funding_%": g.fund_short.sum() / 100 / gy, "convexity_%": -g.conv.sum() / 100 / gy,
                     "short_%": g.short.sum() / 100 / gy, "long_R_%": g.long.sum() / 100 / gy,
                     "short_old_%": g.old_short.sum() / 100 / gy})
    print(f"\n3. by year at {Hs} h rehedge, % a year on N (funding = all legs, short side)")
    print(pd.DataFrame(rows).to_string(index=False))
    rows = []
    for side, legs in (("short", 2.0 if a.btc_leg == "spot" else 3.0), ("long", 3.0)):
        c = D[side].cumsum().to_numpy()
        mm = a.mmr_pct * legs
        for buf in (float(x) for x in a.buffers.split(",")):
            room = (buf - mm) * 100
            n, where = _liquidations(c, room)
            rows.append({"side": side, "buffer_%N": buf, "leverage_on_perp_legs_x": legs / buf * 100,
                         "liquidations": n if room > 0 else "instantly",
                         "first": "; ".join(str(D.index[i].date()) for i in where[:3]) if room > 0 else "",
                         f"return_on_capital_%yr": _lstats(D[side])["%yr"] / buf * 100})
    print(f"\n4. survival, hourly replay at {Hs} h rehedge (profits swept; maintenance {a.mmr_pct:g}% per perp leg)")
    print(pd.DataFrame(rows).to_string(index=False))
    res["survival"] = pd.DataFrame(rows)
    D.to_csv(root / f"linear_hourly_{Hs}h.csv.gz")
    print(f"\nsaved {root / f'linear_hourly_{Hs}h.csv.gz'}")
    return res


def cmd_linear(a) -> int:
    _linear_core(a)
    return 0


def cmd_linselftest(a) -> int:
    """Synthetic market with a known convexity: 6 alts, BTC, index rebuilt weekly from fixed target weights,
    BTCDOM funding 20%/yr, no other funding, no costs. Expected: tracking ~0, measured convexity ~ theory
    sum w (s_A^2 - rho s_A s_B), short ~ 20% - convexity, long ~ convexity - 20%, old method ~ 20%."""
    import tempfile
    rng = np.random.default_rng(7)
    root = Path(tempfile.mkdtemp(prefix="btcdom_lin_"))
    (root / "comp" / "spot").mkdir(parents=True)
    (root / "comp" / "funding").mkdir(parents=True)
    T, dt = 24 * 365 * 2, 1 / 8760
    grid = pd.Timestamp("2024-01-04 07:00") + pd.to_timedelta(np.arange(T), "h")
    sB, rho = 0.5, 0.7
    sA = np.array([0.6, 0.7, 0.8, 0.9, 1.0, 1.1])
    wt = np.array([0.40, 0.20, 0.15, 0.10, 0.10, 0.05])
    zB = rng.standard_normal(T)
    zA = rho * zB[:, None] + np.sqrt(1 - rho ** 2) * rng.standard_normal((T, len(sA)))
    B = 40_000 * np.exp(np.cumsum(-0.5 * sB ** 2 * dt + sB * np.sqrt(dt) * zB))
    A = 10 * np.exp(np.cumsum(-0.5 * sA ** 2 * dt + sA * np.sqrt(dt) * zA, axis=0))
    wk = np.floor(((grid + pd.Timedelta(minutes=59)) - ANCHOR_H) / WEEK).astype(int)
    I = np.empty(T)
    level, prev_w = 1000.0, None
    for i in range(T):
        if wk[i] != prev_w:
            j = max(i - 1, 0)
            q = wt * level / (B[j] / A[j])
            prev_w = wk[i]
        I[i] = (q * B[i] / A[i]).sum()
        level = I[i]
    b = np.zeros(T)
    for i in range(1, T):
        b[i] = 0.98 * b[i - 1] + rng.normal(0, 2e-4)
    ts = (grid - EPOCH) // pd.Timedelta(milliseconds=1)
    pd.DataFrame({"ts": ts, "close": I, "qvol": 0}).to_csv(root / "h_index.csv.gz", index=False)
    pd.DataFrame({"ts": ts, "close": I * np.exp(3e-4 + b), "qvol": 0}).to_csv(root / "h_perp.csv.gz", index=False)
    fts = ts[(grid.hour % 8 == 0)]
    pd.DataFrame({"ts": fts, "rate": 0.20 / 1095}).to_csv(root / "h_funding.csv.gz", index=False)
    pd.DataFrame({"ts": fts, "rate": 0.0}).to_csv(root / "h_funding_BTC.csv.gz", index=False)
    pd.DataFrame({"ts": ts, "close": B, "qvol": 1e6}).to_csv(root / "comp" / "spot" / "BTC.csv.gz", index=False)
    for n in range(len(sA)):
        pd.DataFrame({"ts": ts, "close": A[:, n], "qvol": 1e6}).to_csv(root / "comp" / "spot" / f"A{n}.csv.gz", index=False)
        pd.DataFrame({"ts": fts, "rate": 0.0}).to_csv(root / "comp" / "funding" / f"A{n}.csv.gz", index=False)
    theory = float((wt * (sA ** 2 - rho * sA * sB)).sum() * 100)
    a.data, a.rt_bp, a.hedge_hours, a.show_h, a.btc_leg = str(root), 0.0, "1,24", 24, "perp"
    print(f"===== synthetic: known convexity {theory:.1f}% a year, BTCDOM funding 20.0% a year =====")
    r = _linear_core(a)
    T_ = r["table"].set_index(["rehedge_h", "side"])
    checks = [
        ("tracking of the fitted basket ~ 0", abs(r["R"].resid_sd_bp.median()) < 1.0),
        ("measured convexity within 15% of theory", abs(r["conv"] - theory) < 0.15 * theory),
        ("short ~ 20% - convexity (+-3 pts)", abs(T_.loc[(24, "short"), "total_%yr"] - (20 - r["conv"])) < 3),
        ("long ~ convexity - 20% (+-3 pts)", abs(T_.loc[(24, "long"), "total_%yr"] - (r["conv"] - 20)) < 3),
        ("old method (replica = index) ~ 20% (+-2 pts)", abs(T_.loc[(24, "short, replica=index (old)"), "total_%yr"] - 20) < 2),
        ("hourly and daily rehedge agree on convexity (+-4 pts)",
         abs(T_.loc[(1, "short"), "convexity_%yr"] - T_.loc[(24, "short"), "convexity_%yr"]) < 4),
    ]
    print()
    for name, ok in checks:
        print(f"   {'PASS' if ok else 'FAIL'}  {name}")
    print(f"   VERDICT: {'ALL PASS' if all(ok for _, ok in checks) else 'SOMETHING FAILED'}")
    return 0 if all(ok for _, ok in checks) else 1


def cmd_selftest(a) -> int:
    import tempfile
    rng = np.random.default_rng(3)
    root = Path(tempfile.mkdtemp(prefix="btcdom_hist_"))
    n = 24 * 365 * 3
    t0 = _ms(pd.Timestamp("2022-01-01"))
    ts = t0 + np.arange(n) * HOUR_MS
    ly = np.cumsum(rng.normal(0, 0.006, n))                     # ln(1/ETHBTC), random walk
    for name, kappa in (("revert", 1 / 24), ("randomwalk", 0.0)):
        e = np.zeros(n)
        for i in range(1, n):
            e[i] = e[i - 1] * (1 - kappa) + rng.normal(0, 0.002)
        lp = np.log(5000) + 0.65 * ly + e
        d = root / name
        d.mkdir()
        pd.DataFrame({"ts": ts, "close": np.exp(lp), "qvol": 2e6 / 24}).to_csv(d / "h_perp.csv.gz", index=False)
        pd.DataFrame({"ts": ts, "close": np.exp(lp - 3e-4), "qvol": 0}).to_csv(d / "h_index.csv.gz", index=False)
        pd.DataFrame({"ts": ts, "close": np.exp(-ly) * 0.03, "qvol": 0}).to_csv(d / "h_ethbtc.csv.gz", index=False)
        print(f"\n===== synthetic: {name} (expect {'POSITIVE edge' if kappa else 'edge ~ 0'}) =====")
        a.data = str(d)
        cmd_analyze(a)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("download", "analyze", "selftest", "carry", "oi", "risk", "pilot", "components", "linear",
                 "linselftest"):
        p = sub.add_parser(name)
        p.add_argument("--data", default="~/hma_data/btcdom_hist")
        p.add_argument("--start", default="2021-06-01", help="first month to try (BTCDOMUSDT listed mid-2021)")
        p.add_argument("--train-days", type=int, default=365)
        p.add_argument("--step-days", type=int, default=91)
        p.add_argument("--min-trades", type=int, default=8)
        p.add_argument("--funding-assets", default="BTC,ETH,BNB,XRP,SOL,DOGE,ADA,TRX",
                       help="hedge legs whose funding is downloaded")
        p.add_argument("--weights", default="ETH=45,BNB=15,XRP=13,SOL=10,TRX=5,DOGE=2,ADA=1",
                       help="alt weights in the replica (normalised) for the alt-leg funding")
        p.add_argument("--rebal-bp", type=float, default=1.0, help="weekly rebalancing cost, bp of notional")
        p.add_argument("--entry-exit-bp", type=float, default=13.0)
        p.add_argument("--only-funding", action="store_true", help="download: funding and open interest only")
        p.add_argument("--oi-step", type=int, default=1, help="oi: take every n-th day")
        p.add_argument("--levs", default="2,3,5", help="risk: leverage on gross notional to show")
        p.add_argument("--mmr-pct", type=float, default=1.0, help="risk: maintenance margin, %% of each leg")
        p.add_argument("--btc-leg", default="perp", choices=["perp", "spot"],
                       help="risk: hold the BTC leg as a perp (pays BTC funding) or as spot (no funding, more capital)")
        p.add_argument("--btc-collateral", type=float, default=0.9,
                       help="risk, spot BTC leg: share of its value counted as futures margin (check the venue's haircut)")
        p.add_argument("--notionals", default="0.5,1,2", help="pilot: position sizes, $m of notional")
        p.add_argument("--buffers", default="2,4,10,20", help="pilot: own capital as %% of notional (2 = 100x on the perp legs)")
        p.add_argument("--exact", default="~/hma_data/btcdom/carry_exact_daily.csv", help="pilot: exact 180-day carry (for tracking error)")
        p.add_argument("--rt-bp", type=float, default=5.0, help="pilot: round-turn cost, bp")
        p.add_argument("--rt-per", default="leg", choices=["leg", "basket"], help="pilot: round turn quoted per leg or per whole basket")
        p.add_argument("--turnover", type=float, default=0.25, help="pilot: weekly alt-weight turnover (median 0.25)")
        p.add_argument("--fin-pct", type=float, default=0.0, help="pilot: financing rate on the BTC spot leg, %%/yr")
        p.add_argument("--show-buffer", type=float, default=10.0, help="pilot: buffer for the by-year table, %% of notional")
        p.add_argument("--alts", default=ALTS_HIST, help="components: candidate alts for the index reconstruction")
        p.add_argument("--workers", type=int, default=8, help="components: parallel downloads")
        p.add_argument("--top-k", type=int, default=30, help="linear: candidates per week (by trailing 30-day volume)")
        p.add_argument("--hedge-hours", default="1,4,24,168", help="linear: rehedge intervals to compare, hours")
        p.add_argument("--show-h", type=int, default=24, help="linear: rehedge interval for the by-year and survival tables")
    a = ap.parse_args()
    if a.cmd in ("linear", "linselftest") and a.buffers == "2,4,10,20":
        a.buffers = "2,4,5,10,20,33"
    return {"download": cmd_download, "analyze": cmd_analyze, "selftest": cmd_selftest, "carry": cmd_carry,
            "oi": cmd_oi, "risk": cmd_risk, "pilot": cmd_pilot, "components": cmd_components, "linear": cmd_linear,
            "linselftest": cmd_linselftest}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
