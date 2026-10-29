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
  3. selftest   synthetic data with a known answer (mean-reverting spread -> positive; random walk -> ~0)

  python research/btcdom_history.py download
  python research/btcdom_history.py analyze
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
    for kind, sym in (("perp", "BTCDOMUSDT"), ("index", "BTCDOMUSDT"), ("premium", "BTCDOMUSDT"), ("ethbtc", "ETHBTC")):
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
    parts = [p for m in months if (p := _funding_month("BTCDOMUSDT", m)) is not None]
    tail = _funding_rest("BTCDOMUSDT", _ms(this_month), end)
    if tail is not None:
        parts.append(tail)
    if parts:
        f = pd.concat(parts).drop_duplicates("ts").sort_values("ts")
        f.to_csv(root / "h_funding.csv.gz", index=False)
        print(f"  funding  {len(f):,} prints")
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
    for name in ("download", "analyze", "selftest"):
        p = sub.add_parser(name)
        p.add_argument("--data", default="~/hma_data/btcdom_hist")
        p.add_argument("--start", default="2021-06-01", help="first month to try (BTCDOMUSDT listed mid-2021)")
        p.add_argument("--train-days", type=int, default=365)
        p.add_argument("--step-days", type=int, default=91)
        p.add_argument("--min-trades", type=int, default=8)
    a = ap.parse_args()
    return {"download": cmd_download, "analyze": cmd_analyze, "selftest": cmd_selftest}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
