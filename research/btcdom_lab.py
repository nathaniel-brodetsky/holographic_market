#!/usr/bin/env python3
"""
btcdom_lab.py -- full research pipeline for BTCDOM relative-value trades (Binance public data, 1 minute).

  1. download     1m spot + USDT-perp klines and funding for BTC and ~35 candidate alts
                  (monthly bulk files from data.binance.vision, REST for the current month)
  2. reconstruct  recover the BTCDOM index every rebalance week (Thursday 08:01 UTC):
                  index = sum_i q_i * BTC/alt_i with q_i fixed within the week (Binance methodology);
                  non-negative least squares on the official index price -> q_i, weights, tracking error
  3. ladder       hedge the BTCDOMUSDT perp with the top-k components (k = 1, 3, 5, 10, all) and with the
                  official index; for each: residual statistics (R2, drift, half-life, Engle-Granger),
                  costs per leg count, funding carry of every leg, mean-reversion trading with a
                  pre-registered rule (60/40 split) and a monthly walk-forward, bootstrap confidence intervals

  python research/btcdom_lab.py download --days 180
  python research/btcdom_lab.py reconstruct
  python research/btcdom_lab.py ladder
  python research/btcdom_lab.py all --days 180          # the three in a row
  python research/btcdom_lab.py carry                   # short perp + long replica held: funding of every leg
  python research/btcdom_lab.py selftest                # synthetic market with a known answer

Data dir: ~/hma_data/btcdom (index.csv / perp.csv / funding.csv from btcdom_study.py are reused).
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
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

FAPI = "https://fapi.binance.com"
SAPI = "https://api.binance.com"
VISION = "https://data.binance.vision/data"
ALTS = ("ETH,XRP,BNB,SOL,DOGE,ADA,TRX,SUI,LINK,AVAX,XLM,BCH,TON,HBAR,DOT,LTC,UNI,TAO,NEAR,APT,"
        "SHIB,PEPE,AAVE,ICP,ETC,ENA,ONDO,WLD,ATOM,FIL,ARB,OP,POL,TRUMP,WLFI")
ANCHOR = pd.Timestamp("2026-01-01 08:01", tz="UTC")       # a Thursday: rebalance time
WEEK = pd.Timedelta(days=7)
MIN_US = 60_000


# ═══════════════════════════ 1. download ═══════════════════════════════════════
def _http(url: str, tries: int = 4) -> bytes | None:
    for k in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code in (400, 404):
                return None
            if e.code in (418, 429):                          # rate limit: back off hard
                print(f"    rate limited ({e.code}), waiting 60 s", flush=True)
                time.sleep(60)
            else:
                time.sleep(2 * (k + 1))
        except Exception:                                     # noqa: BLE001
            time.sleep(2 * (k + 1))
    return None


def _norm_ts(v: np.ndarray) -> np.ndarray:
    v = v.astype("int64")
    return np.where(v > 10 ** 14, v // 1000, v)                # spot files since 2025 are in microseconds


def _bulk_klines(market: str, sym: str, month: pd.Timestamp) -> pd.DataFrame | None:
    base = {"spot": f"{VISION}/spot/monthly/klines", "um": f"{VISION}/futures/um/monthly/klines",
            "premium": f"{VISION}/futures/um/monthly/premiumIndexKlines"}[market]
    raw = _http(f"{base}/{sym}/1m/{sym}-1m-{month:%Y-%m}.zip")
    if raw is None:
        return None
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        df = pd.read_csv(z.open(z.namelist()[0]), header=None)
    df = df[pd.to_numeric(df[0], errors="coerce").notna()]      # futures files have a header row
    return pd.DataFrame({"ts": _norm_ts(df[0].astype("int64").to_numpy()),
                         "close": df[4].astype(float).to_numpy(), "qvol": df[7].astype(float).to_numpy()})


def _rest_klines(market: str, sym: str, start: int, end: int) -> pd.DataFrame | None:
    base, path = {"spot": (SAPI, "/api/v3/klines"), "um": (FAPI, "/fapi/v1/klines"),
                  "premium": (FAPI, "/fapi/v1/premiumIndexKlines")}[market]
    out, t = [], start
    while t < end:
        raw = _http(f"{base}{path}?symbol={sym}&interval=1m&startTime={t}&endTime={end}&limit=1000")
        if raw is None:
            return None if not out else pd.DataFrame(out, columns=["ts", "close", "qvol"])
        rows = json.loads(raw)
        if not rows:
            break
        out += [(int(r[0]), float(r[4]), float(r[7])) for r in rows]
        t = int(rows[-1][0]) + MIN_US
        time.sleep(0.15 if market == "spot" else 0.4)          # futures klines weigh 5: stay under 2400/min
    return pd.DataFrame(out, columns=["ts", "close", "qvol"]) if out else None


def _bulk_funding(sym: str, month: pd.Timestamp) -> pd.DataFrame | None:
    raw = _http(f"{VISION}/futures/um/monthly/fundingRate/{sym}/{sym}-fundingRate-{month:%Y-%m}.zip")
    if raw is None:
        return None
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        df = pd.read_csv(z.open(z.namelist()[0]))
    return pd.DataFrame({"ts": _norm_ts(df.iloc[:, 0].to_numpy()), "rate": df.iloc[:, -1].astype(float).to_numpy()})


def _rest_funding(sym: str, start: int, end: int) -> pd.DataFrame | None:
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


def _series(market: str, sym: str, start: int, end: int, kind: str = "klines") -> pd.DataFrame | None:
    """Complete months from bulk files, the rest from REST."""
    epoch = pd.Timestamp("1970-01-01")                            # all naive UTC: no timezone arithmetic

    def ms(t):
        return int((t - epoch) // pd.Timedelta(milliseconds=1))

    first = epoch + pd.Timedelta(milliseconds=start)
    last = epoch + pd.Timedelta(milliseconds=end)
    this_month = pd.Timestamp(year=last.year, month=last.month, day=1)
    first_month = pd.Timestamp(year=first.year, month=first.month, day=1)
    months = pd.date_range(first_month, this_month, freq="MS")[:-1]
    parts = []
    for m in months:
        part = _bulk_klines(market, sym, m) if kind == "klines" else _bulk_funding(sym, m)
        if part is None:                                          # bulk missing -> REST for that month
            m_end = ms(m + pd.offsets.MonthBegin(1))
            part = (_rest_klines(market, sym, ms(m), m_end) if kind == "klines" else _rest_funding(sym, ms(m), m_end))
        if part is not None:
            parts.append(part)
    tail_start = ms(this_month)
    tail = (_rest_klines(market, sym, tail_start, end) if kind == "klines" else _rest_funding(sym, tail_start, end))
    if tail is not None:
        parts.append(tail)
    if not parts:
        return None
    df = pd.concat(parts).drop_duplicates("ts").sort_values("ts")
    return df[(df.ts >= start) & (df.ts <= end)]


def cmd_download(a) -> int:
    root = Path(a.data).expanduser()
    for sub in ("spot", "perp", "funding"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    end = int(time.time() // 60 * 60 * 1000)
    start = end - a.days * 86_400_000
    assets = ["BTC"] + [x.strip() for x in a.alts.split(",") if x.strip()]

    if a.only_premium:
        assets = []

    def one(asset: str) -> str:
        msg = [asset]
        sp = _series("spot", f"{asset}USDT", start, end)
        if sp is not None and len(sp):
            sp.to_csv(root / "spot" / f"{asset}.csv.gz", index=False)
            msg.append(f"spot {len(sp):,}")
        else:
            msg.append("spot -")
        for psym, mult in ((f"{asset}USDT", 1), (f"1000{asset}USDT", 1000)):
            pp = _series("um", psym, start, end)
            if pp is not None and len(pp):
                pp["close"] = pp.close / mult
                pp.to_csv(root / "perp" / f"{asset}.csv.gz", index=False)
                ff = _series("um", psym, start, end, kind="funding")
                if ff is not None:
                    ff.to_csv(root / "funding" / f"{asset}.csv.gz", index=False)
                msg.append(f"perp {psym} {len(pp):,}" + (f" funding {len(ff)}" if ff is not None else ""))
                break
        else:
            msg.append("perp -")
        return "  ".join(msg)

    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        for line in ex.map(one, assets):
            print(" ", line, flush=True)
    pr = _series("premium", "BTCDOMUSDT", start, end)          # basis at impact bid/ask (executable size)
    if pr is not None and len(pr):
        pr.to_csv(root / "premium.csv.gz", index=False)
        print(f"  BTCDOMUSDT premium index (impact prices) {len(pr):,} minutes")
    else:
        print("  BTCDOMUSDT premium index: not available")
    if not (root / "index.csv").exists():
        print("  index.csv / perp.csv / funding.csv missing: run  python research/btcdom_study.py download "
              f"--days {a.days}")
    return 0


# ═══════════════════════════ shared loading ════════════════════════════════════
def _read_csv_ts(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, index_col=0)
    df.index = pd.DatetimeIndex(pd.to_datetime(df.index, utc=True, format="ISO8601")).floor("min").as_unit("ns")
    return df[~df.index.duplicated()].sort_index()


def _read_gz(path: Path, col: str) -> pd.Series:
    df = pd.read_csv(path)
    s = pd.Series(df[col].to_numpy(), index=pd.DatetimeIndex(pd.to_datetime(df.ts.astype("int64"), unit="ms", utc=True)).floor("min").as_unit("ns"))
    return s[~s.index.duplicated()].sort_index()


def load_market(root: Path):
    idx = _read_csv_ts(root / "index.csv").close.rename("index")
    perp = _read_csv_ts(root / "perp.csv").close.rename("perp")
    grid = idx.index.intersection(perp.index)
    spot = {}
    for f in sorted((root / "spot").glob("*.csv.gz")):
        s = _read_gz(f, "close").reindex(grid).ffill(limit=5)
        if s.notna().mean() > 0.2:
            spot[f.name.split(".")[0]] = s
    if "BTC" not in spot:
        raise SystemExit("no BTC spot data: run download first")
    return idx.reindex(grid), perp.reindex(grid), pd.DataFrame(spot)


def week_id(ts: pd.DatetimeIndex) -> np.ndarray:
    return np.floor((ts - ANCHOR) / WEEK).astype(int)


# ═══════════════════════════ 2. reconstruct ════════════════════════════════════
def nnls(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    from scipy.optimize import nnls as _nnls
    scale = A.mean(axis=0)
    x, _ = _nnls(A / scale, b, maxiter=50 * A.shape[1])
    return x / scale


def cmd_reconstruct(a) -> int:
    root = Path(a.data).expanduser()
    idx, perp, spot = load_market(root)
    btc = spot.pop("BTC")
    ratios = spot.rdiv(btc, axis=0)                               # BTC / alt
    wk = week_id(idx.index)
    rows, fits = [], []
    print(f"index minutes {len(idx):,}  {idx.index[0]} .. {idx.index[-1]}   candidate alts {spot.shape[1]}")
    oos = f"  (quantities fitted on the first {a.fit_hours:g} h of each week; resid columns = rest of the week, out of sample)" \
        if a.fit_hours > 0 else ""
    print(f"{'week start':>18}  {'min':>6}  {'R2(log)':>8}  {'resid sd':>8}  {'max|res|':>8}  {'n>0.1%':>6}  top weights{oos}")
    for w in np.unique(wk):
        m = (wk == w)
        t0 = ANCHOR + w * WEEK
        settle = idx.index >= t0 + pd.Timedelta(minutes=a.settle_min)
        sel = m & settle & idx.notna().to_numpy()
        cols = [c for c in ratios.columns if ratios.loc[sel, c].notna().mean() > 0.99]
        if sel.sum() < 1000 or not cols:
            continue
        fsel = sel.copy()
        if a.fit_hours > 0:
            fsel &= idx.index < t0 + pd.Timedelta(minutes=a.settle_min) + pd.Timedelta(hours=a.fit_hours)
        R = ratios.loc[fsel, cols].ffill().bfill().to_numpy()
        y = idx[fsel].to_numpy()
        q = nnls(R, y)
        Rall = ratios.loc[m, cols].ffill().bfill().to_numpy()
        fit = Rall @ q
        res = 1e4 * np.log(idx[m].to_numpy() / fit)
        res_s = res[(sel & ~fsel)[m]] if a.fit_hours > 0 else res[settle[m]]
        contrib = q * R.mean(axis=0)
        wts = contrib / contrib.sum()
        order = np.argsort(-wts)
        r2 = 1 - np.var(np.log(y / (R @ q))) / np.var(np.log(y))
        top = "  ".join(f"{cols[i]} {wts[i] * 100:.1f}" for i in order[:6] if wts[i] > 0.001)
        print(f"{t0:%Y-%m-%d %H:%M}  {sel.sum():6d}  {r2:8.5f}  {np.nanstd(res_s):7.2f}bp  "
              f"{np.nanmax(np.abs(res_s)):7.1f}bp  {(wts > 0.001).sum():6d}  {top}")
        for i, c in enumerate(cols):
            if q[i] > 0:
                rows.append({"week": int(w), "week_start": t0, "asset": c, "q": q[i], "weight": wts[i]})
        fr = pd.DataFrame({"fit": fit, "resid_bp": res}, index=idx.index[m])
        if a.fit_hours > 0:
            fr.loc[~(sel & ~fsel)[m], "resid_bp"] = np.nan          # summary over out-of-sample minutes only
        fits.append(fr)
    W = pd.DataFrame(rows)
    W.to_csv(root / "recon_weights.csv", index=False)
    F = pd.concat(fits)
    F.to_csv(root / "recon_fit.csv.gz")
    allres = F.resid_bp.to_numpy()
    print(f"\nall weeks: tracking error sd {np.nanstd(allres):.2f} bp, p99 |res| {np.nanpercentile(np.abs(allres), 99):.1f} bp")
    avg = W.groupby("asset").weight.mean().sort_values(ascending=False)
    print("average weight over the period: " + "  ".join(f"{k} {v * 100:.1f}%" for k, v in avg.head(12).items()))
    print(f"saved {root / 'recon_weights.csv'} and recon_fit.csv.gz")
    return 0


# ═══════════════════════════ 3. ladder ═════════════════════════════════════════
def half_life(s: np.ndarray, step: int):
    v = s[::step]
    v = v[np.isfinite(v)]
    ds, lag = np.diff(v), v[:-1]
    X = np.column_stack([np.ones_like(lag), lag])
    coef, *_ = np.linalg.lstsq(X, ds, rcond=None)
    e = ds - X @ coef
    se = np.sqrt(e.var(ddof=2) / ((lag - lag.mean()) ** 2).sum())
    b = coef[1]
    hl = np.inf if b >= 0 else (0.0 if b <= -1 else -np.log(2) / np.log(1 + b) * step)
    return hl, b / se


def tstat(x):
    return x.mean() / (x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 2 else np.nan


def boot_ci(x, n=2000, seed=0):
    if len(x) < 5:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    m = rng.choice(x, size=(n, len(x)), replace=True).mean(axis=1)
    return tuple(np.percentile(m, [2.5, 97.5]))


def chained_log(level: np.ndarray, wk: np.ndarray) -> np.ndarray:
    """log level made continuous across weekly basket changes (jumps at week starts removed)."""
    lg = np.log(level)
    d = np.diff(lg, prepend=lg[0])
    d[np.r_[True, wk[1:] != wk[:-1]]] = 0.0
    d[~np.isfinite(d)] = 0.0
    return np.cumsum(d)


def funding_minutes(path: Path, grid: pd.DatetimeIndex) -> np.ndarray:
    out = np.zeros(len(grid))
    if not path.exists():
        return out
    f = _read_gz(path, "rate") if path.suffix == ".gz" else _read_csv_ts(path).rate
    pos = np.searchsorted(grid.asi8, f.index.asi8)
    ok = pos < len(grid)
    np.add.at(out, pos[ok], f.to_numpy()[ok] * 1e4)
    return out


MODE = "revert"


def trades_z(s, carry_cum, lo, hi, W, k, timeout):
    """revert:   enter against a |z| >= k move, exit when z crosses its rolling mean (or at the timeout)
       momentum: enter WITH a |z| >= k move, hold for the timeout (trend-following control)."""
    ser = pd.Series(s)
    m = ser.rolling(W, min_periods=W).mean().shift(1).to_numpy()
    sd = ser.rolling(W, min_periods=W).std().shift(1).to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        z = (s - m) / sd
    res, i = [], max(lo, W)
    while i < hi - 2:
        if np.isfinite(z[i]) and abs(z[i]) >= k:
            d = -np.sign(z[i]) if MODE == "revert" else np.sign(z[i])
            e = j = i + 1
            while j < hi - 2 and j - e < timeout:
                j += 1
                if MODE == "revert" and np.isfinite(z[j]) and np.sign(z[j]) != np.sign(z[i]):
                    break
            x = j + 1
            res.append((e, d * (s[x] - s[e]), -d * (carry_cum[x] - carry_cum[e]), x - e))
            i = x
        else:
            i += 1
    return np.array(res) if res else np.zeros((0, 4))


def pick_and_run(s, carry_cum, lo_tr, hi_tr, lo_te, hi_te, grid_p, timeout, min_tr):
    """Choose the cell with the best mean (gross + carry) on [lo_tr, hi_tr) among cells with >= min_tr trades,
    then trade it unchanged on [lo_te, hi_te). Costs are constant per trade, so the choice does not depend on them."""
    best, bv = None, -np.inf
    for Wn, k in grid_p:
        t = trades_z(s, carry_cum, lo_tr, hi_tr, Wn, k, timeout)
        if len(t) >= min_tr and (t[:, 1] + t[:, 2]).mean() > bv:
            best, bv = (Wn, k), (t[:, 1] + t[:, 2]).mean()
    if best is None:
        return None, np.zeros((0, 4))
    return best, trades_z(s, carry_cum, lo_te, hi_te, *best, timeout)


def cmd_ladder(a) -> int:
    global MODE
    MODE = a.mode
    root = Path(a.data).expanduser()
    idx, perp, spot = load_market(root)
    W = pd.read_csv(root / "recon_weights.csv")
    grid = idx.index
    wk = week_id(grid)
    btc = spot["BTC"]
    n = len(grid)
    cut = int(n * a.train)
    days_te = (n - cut) / 1440
    hs = {k: float(v) for k, v in (x.split("=") for x in a.hs_map.split(","))} if a.hs_map else {}

    def hs_of(asset):
        return hs.get(asset, a.hs_btc if asset == "BTC" else a.hs_major if asset in ("ETH", "XRP", "BNB", "SOL", "DOGE")
                      else a.hs_alt)

    f_dom = funding_minutes(root / "funding.csv", grid)
    f_btc = funding_minutes(root / "funding" / "BTC.csv.gz", grid)
    f_alt = {c: funding_minutes(root / "funding" / f"{c}.csv.gz", grid) for c in spot.columns if c != "BTC"}
    lp = np.log(perp.to_numpy())
    li = np.log(idx.to_numpy())
    print(f"BTCDOMUSDT perp vs hedges: {n:,} minutes {grid[0]} .. {grid[-1]}; train {grid[0].date()}..{grid[cut].date()}, "
          f"test ..{grid[-1].date()} ({days_te:.0f} days)")
    print(f"half-spreads (bp): BTCDOM {a.hs_dom}, BTC {a.hs_btc}, ETH/XRP/BNB/SOL/DOGE {a.hs_major}, other alts {a.hs_alt}\n")

    def basket(K):
        level = np.full(n, np.nan)
        alt_w = {}
        for w, g in W.groupby("week"):
            m = wk == w
            if not m.any():
                continue
            g = g.sort_values("weight", ascending=False).head(K)
            lv = np.zeros(m.sum())
            for _, r in g.iterrows():
                if r.asset in spot:
                    lv += r.q * (btc[m] / spot[r.asset][m]).to_numpy()
            level[m] = lv
            tot = g.weight.sum()
            for _, r in g.iterrows():
                alt_w.setdefault(r.asset, np.zeros(n))[m] = r.weight / tot
        return chained_log(level, wk), alt_w

    ks = [int(x) for x in a.ks.split(",")]
    hedges = []
    for K in ks:
        lb, alt_w = basket(K)
        hedges.append((f"top-{K}", K, lb, alt_w, None))
    full_w = hedges[-1][3]                                   # the index is replicated with the largest basket
    hedges.append(("index (last price)", ks[-1], li.copy(), full_w, 1.0))
    prem_path = root / "premium.csv.gz"
    if prem_path.exists():
        prem = _read_gz(prem_path, "close").reindex(grid).ffill(limit=5).to_numpy()
        hedges.append(("index (impact px)", ks[-1], lp - np.log1p(prem), full_w, 1.0))

    grid_p = [(int(Wn), float(k)) for Wn in a.windows.split(",") for k in a.zk.split(",")]
    if a.rows:
        keep = [x.strip() for x in a.rows.split(",")]
        hedges = [h for h in hedges if any(h[0] == k or (k == "index" and h[0].startswith("index")) for k in keep)]
    print(f"mode {MODE}; z-score windows {a.windows} min, entry |z| {a.zk}; timeout {a.timeout_min} min\n")
    months = grid.tz_convert(None).to_period("M")
    mlist = months.unique()
    track, edge, scen, stab, permonth = [], [], [], [], {}
    for name, ncomp, lb, alt_w, beta_fixed in hedges:
        rx, ry = np.diff(lp[:cut][::15]), np.diff(lb[:cut][::15])
        good = np.isfinite(rx) & np.isfinite(ry)
        beta = beta_fixed if beta_fixed else np.cov(rx[good], ry[good])[0, 1] / ry[good].var()
        s = (lp - beta * lb) * 1e4
        s = s - np.nanmean(s[:cut])
        s = pd.Series(s).ffill().bfill().to_numpy()
        r2 = {}
        for h in (1, 60, 1440):
            ax, ay = np.diff(lp[::h]), np.diff(lb[::h])
            g2 = np.isfinite(ax) & np.isfinite(ay)
            r2[h] = np.corrcoef(ax[g2], ay[g2])[0, 1] ** 2
        drift = {h: np.nanstd(s[h:] - s[:-h]) for h in (60, 1440, 10080) if h < n}
        hl1, t1 = half_life(s[:cut], 1)
        hl60, t60 = half_life(s[:cut], 60)
        _, t60t = half_life(s[cut:], 60)
        track.append({"hedge": name, "legs": 1 + ncomp, "beta": beta, "R2_1m": r2[1], "R2_1h": r2[60],
                      "R2_1d": r2[1440], "drift_1h": drift.get(60), "drift_1d": drift.get(1440),
                      "drift_1w": drift.get(10080), "HL_1m_min": hl1, "DF_1m": t1, "HL_1h_min": hl60,
                      "DF_1h": t60, "DF_1h_test": t60t})

        # carry of a LONG spread: long perp pays f_dom; short beta*basket = short BTC (receives f_btc),
        # long alts (pay f_alt)
        carry = f_dom - beta * f_btc
        for c, wv in alt_w.items():
            carry = carry + beta * wv * f_alt.get(c, np.zeros(n))
        carry_cum = np.cumsum(carry)

        best, tt = pick_and_run(s, carry_cum, 0, cut, cut, n, grid_p, a.timeout_min, a.min_train_trades)
        ge = tt[:, 1] + tt[:, 2] if len(tt) else np.array([])
        wf, wf_m = [], {}
        for mi in range(2, len(mlist)):
            tr = np.where((months >= mlist[mi - 2]) & (months <= mlist[mi - 1]))[0]
            te = np.where(months == mlist[mi])[0]
            _, t = pick_and_run(s, carry_cum, tr[0], tr[-1], te[0], te[-1], grid_p, a.timeout_min,
                                max(3, a.min_train_trades // 2))
            if len(t):
                wf.append(t[:, 1] + t[:, 2])
                wf_m[str(mlist[mi])] = (t[:, 1] + t[:, 2]).mean()
        wf = np.concatenate(wf) if wf else np.array([])
        permonth[name] = wf_m
        edge.append({"hedge": name, "rule": f"W{best[0]} k{best[1]}" if best else "-", "test_n": len(tt),
                     "per_day": len(tt) / days_te, "gross": tt[:, 1].mean() if len(tt) else np.nan,
                     "carry": tt[:, 2].mean() if len(tt) else np.nan, "edge_test": ge.mean() if len(ge) else np.nan,
                     "t_test": tstat(ge) if len(ge) else np.nan,
                     "CI95": "%+.1f..%+.1f" % boot_ci(ge) if len(ge) >= 5 else "-",
                     "hold_med": np.median(tt[:, 3]) if len(tt) else np.nan,
                     "WF_n": len(wf), "edge_WF": wf.mean() if len(wf) else np.nan, "t_WF": tstat(wf) if len(wf) else np.nan})

        # every cell on the test part: is the chosen one a lucky outlier?
        row = {"hedge": name}
        for Wn, k in grid_p:
            t = trades_z(s, carry_cum, cut, n, Wn, k, a.timeout_min)
            row[f"W{Wn}k{k}"] = f"{(t[:, 1] + t[:, 2]).mean():+.1f}({len(t)})" if len(t) else "-"
        stab.append(row)

        # cost scenarios (bp of perp notional per round trip)
        wmean = {c: np.nanmean(v[v > 0]) for c, v in alt_w.items() if (v > 0).any()}
        tw = sum(wmean.values())
        hs_basket = a.hs_btc + sum(wmean[c] / tw * hs_of(c) for c in wmean)

        def basket_cost(fee):
            return 2 * beta * (2 * fee + hs_basket)

        perp_hs = 0.0 if "impact" in name else a.hs_dom          # impact prices already pay the perp spread
        sc = [("taker all @%.2f" % a.fee, 2 * (a.fee + perp_hs) + basket_cost(a.fee))]
        for bf in [float(x) for x in a.basket_fees.split(",")]:
            sc.append((f"maker perp + taker basket @{bf:.2f}", basket_cost(bf)))
        sc.append(("maker everywhere, fee 0", 0.0))
        for sname, c in sc:
            nt, nw = ge - c, wf - c
            ok = (len(nt) >= 30 and len(nw) >= 30 and nt.mean() > 0 and tstat(nt) >= 2 and nw.mean() > 0
                  and tstat(nw) >= 2)
            scen.append({"hedge": name, "scenario": sname, "cost_rt": c,
                         "net_test": nt.mean() if len(nt) else np.nan, "t_test": tstat(nt) if len(nt) else np.nan,
                         "net_WF": nw.mean() if len(nw) else np.nan, "t_WF": tstat(nw) if len(nw) else np.nan,
                         "verdict": "PASSES" if ok else "-"})

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    pd.set_option("display.float_format", lambda v: f"{v:8.2f}")
    T, E, C = pd.DataFrame(track), pd.DataFrame(edge), pd.DataFrame(scen)
    print("1) how well each hedge tracks the BTCDOM perp (spread = ln perp - beta ln hedge, bp)")
    print(T.to_string(index=False))
    print("   Engle-Granger 5 % critical value with an estimated beta: -3.34; index rows (beta = 1): -2.86")
    print("\n2) edge BEFORE trading costs (gross + funding carry, bp per round trip of perp notional) = the break-even cost")
    print("   rule chosen on train (60 %), judged on test (40 %); walk-forward: best cell of 2 months -> next month")
    print(E.to_string(index=False))
    print("\n3) after costs, per execution scenario (PASSES = net > 0 and t >= 2 on test AND walk-forward, >= 30 trades)")
    print(C.to_string(index=False))
    print("\n4) stability: test edge (bp) of every parameter cell, trades in brackets")
    print(pd.DataFrame(stab).to_string(index=False))
    print("\n5) walk-forward edge by month (bp per trade, before costs)")
    print(pd.DataFrame(permonth).T.to_string())

    # capacity of the perp leg
    pcsv = _read_csv_ts(root / "perp.csv")
    if "volume" in pcsv:
        dv = (pcsv.volume * pcsv.close).resample("1D").sum()
        dv = dv[dv > 0]
        print(f"\n6) BTCDOMUSDT perp traded value per day: median ${dv.median() / 1e6:.1f}m, "
              f"10th pct ${dv.quantile(0.1) / 1e6:.1f}m, 90th pct ${dv.quantile(0.9) / 1e6:.1f}m")
    pd.concat([T.set_index("hedge"), E.set_index("hedge")], axis=1).to_csv(root / "ladder_summary.csv")
    C.to_csv(root / "ladder_costs.csv", index=False)

    b = (lp - li) * 1e4
    win = []
    for w in np.unique(wk):
        i0 = np.searchsorted(grid.asi8, (ANCHOR + w * WEEK).value)
        if 60 <= i0 < n - 60:
            win.append(b[i0 - 60:i0 + 60] - np.nanmedian(b[i0 - 60:i0]))
    if win:
        wv = np.nanmean(np.array(win), axis=0)
        print(f"\n7) perp-index basis around the weekly rebalance ({len(win)} weeks), mean change vs the prior hour: "
              + "  ".join(f"{m:+d}m {wv[60 + m]:+.2f}" for m in (-30, -5, 0, 1, 5, 15, 30, 59)))
    print(f"\nsaved {root / 'ladder_summary.csv'} and ladder_costs.csv")
    return 0


# ═══════════════════════════ 4. carry (exact, 180 days) ═══════════════════════
def cmd_carry(a) -> int:
    """Short BTCDOMUSDT perp + long the replica (long BTC, short alts at the reconstructed weekly weights), held.
    Uses every leg's own funding, weekly turnover of the reconstructed weights, the perp-index basis and the
    replica's tracking error. bps of notional per day."""
    root = Path(a.data).expanduser()
    idx, perp, spot = load_market(root)
    W = pd.read_csv(root / "recon_weights.csv")
    grid = idx.index
    days = grid.floor("D")
    wk = week_id(grid)

    def daily(arr):
        return pd.Series(arr, index=grid).groupby(days).sum()

    f_dom = daily(funding_minutes(root / "funding.csv", grid))
    f_btc = daily(funding_minutes(root / "funding" / "BTC.csv.gz", grid))
    fa = {}
    for c in W.asset.unique():
        fa[c] = funding_minutes(root / "funding" / f"{c}.csv.gz", grid)
    walt = np.zeros(len(grid))
    turnover = {}
    prev = None
    for w, g in W.groupby("week"):
        m = wk == w
        ww = (g.set_index("asset").weight / g.weight.sum())
        for c, v in ww.items():
            walt[m] += v * fa[c][m]
        if prev is not None:
            turnover[w] = (ww.reindex(ww.index.union(prev.index)).fillna(0)
                           - prev.reindex(ww.index.union(prev.index)).fillna(0)).abs().sum()
        prev = ww
    f_alt = daily(walt)
    basis = pd.Series(1e4 * np.log(perp.to_numpy() / idx.to_numpy()), index=grid).groupby(days).last()
    fit = pd.read_csv(root / "recon_fit.csv.gz", index_col=0)
    fit.index = pd.DatetimeIndex(pd.to_datetime(fit.index, utc=True, format="ISO8601")).as_unit("ns")
    trk = fit.resid_bp.reindex(grid).ffill().groupby(days).last()
    rebal_cost = (a.fee + a.hs_alt)                                  # bp per unit of turnover (one side traded)
    reb = pd.Series(0.0, index=f_dom.index)
    for w, tv in turnover.items():
        d0 = (ANCHOR + w * WEEK).floor("D")
        if d0 in reb.index:
            reb[d0] -= tv * rebal_cost
    D = pd.DataFrame({"f_dom": f_dom, "f_btc": f_btc, "f_alt": f_alt, "basis_pnl": -basis.diff().fillna(0),
                      "track_pnl": trk.diff().fillna(0), "rebal": reb}).dropna()
    D["funding"] = D.f_dom - D.f_btc + D.f_alt
    D["pnl_index"] = D.funding + D.basis_pnl + D.rebal                    # replica tracks the index exactly
    D["pnl_replica"] = D.pnl_index + D.track_pnl                          # with our reconstructed weights
    yrs = len(D) / 365
    pd.set_option("display.float_format", lambda v: f"{v:,.2f}")
    print(f"carry, exact legs: {D.index[0].date()} .. {D.index[-1].date()} ({len(D)} days); "
          f"weekly turnover of the alt weights: median {np.median(list(turnover.values())) * 100:.1f}%")
    rows = []
    for col in ("f_dom", "f_btc", "f_alt", "funding", "basis_pnl", "rebal", "track_pnl", "pnl_index", "pnl_replica"):
        x = D[col] * (-1 if col == "f_btc" else 1)
        rows.append({"component": {"f_dom": "BTCDOM funding received", "f_btc": "BTC leg funding",
                                   "f_alt": "alt legs funding", "funding": "net funding", "basis_pnl": "perp-index basis",
                                   "rebal": "weekly rebalancing", "track_pnl": "replica tracking error",
                                   "pnl_index": "TOTAL (replica = index)", "pnl_replica": "TOTAL (our replica)"}[col],
                     "total_bp": x.sum(), "per_year_%": x.sum() / 100 / yrs, "daily_sd_bp": x.std()})
    print(pd.DataFrame(rows).to_string(index=False))
    for col in ("pnl_index", "pnl_replica"):
        cum = D[col].cumsum()
        print(f"  {col}: Sharpe {D[col].mean() / D[col].std() * np.sqrt(365):.2f}, max drawdown {(cum - cum.cummax()).min():.0f} bp, "
              f"worst day {D[col].min():.0f} bp, months positive "
              f"{(D[col].groupby(D.index.tz_convert(None).to_period('M')).sum() > 0).mean() * 100:.0f}%")
    D.to_csv(root / "carry_exact_daily.csv")
    return 0


# ═══════════════════════════ selftest ══════════════════════════════════════════
def cmd_selftest(a) -> int:
    """Synthetic market where the answer is known: index = sum q*BTC/alt with weekly q; perp = index * exp(OU)."""
    import tempfile
    rng = np.random.default_rng(1)
    root = Path(tempfile.mkdtemp(prefix="btcdom_selftest_"))
    (root / "spot").mkdir()
    n = 60 * 24 * 7 * 6
    grid = pd.date_range(ANCHOR, periods=n, freq="min")
    names = ["ETH", "XRP", "BNB", "SOL", "DOGE", "ADA", "TRX", "LINK"]
    true_w = np.array([0.40, 0.18, 0.12, 0.11, 0.06, 0.05, 0.04, 0.04])
    lbtc = np.log(100_000) + np.cumsum(rng.normal(0, 4e-4, n))
    common = np.cumsum(rng.normal(0, 3e-4, n))
    alts = {}
    for j, c in enumerate(names):
        alts[c] = np.log(10 ** (3 - j * 0.4)) + 1.2 * common + np.cumsum(rng.normal(0, 3e-4, n))
    wk = week_id(grid)
    index = np.zeros(n)
    for w in np.unique(wk):
        m = wk == w
        i0 = np.where(m)[0][0]
        r0 = np.array([np.exp(lbtc[i0] - alts[c][i0]) for c in names])
        q = true_w * 5000 / r0
        index[m] = sum(q[j] * np.exp(lbtc[m] - alts[c][m]) for j, c in enumerate(names))
    ou = np.zeros(n)
    for i in range(1, n):
        ou[i] = ou[i - 1] * (1 - 1 / 15) + rng.normal(0, 1.5e-4)
    perp = index * np.exp(3e-4 + ou)

    def dump(arr, name):
        pd.DataFrame({"ts": grid.as_unit("ns").asi8 // 10 ** 6, "close": arr, "qvol": 1.0}).to_csv(root / "spot" / f"{name}.csv.gz",
                                                                                      index=False)
    dump(np.exp(lbtc), "BTC")
    for c in names:
        dump(np.exp(alts[c]), c)
    dump(np.exp(np.log(5) + np.cumsum(rng.normal(0, 5e-4, n))), "NOISE")          # a non-member
    for nm, arr in (("index", index), ("perp", perp)):
        pd.DataFrame({"close": arr}, index=pd.Index(grid, name="ts")).to_csv(root / f"{nm}.csv")
    a.data = str(root)
    print(f"synthetic data in {root}\n--- reconstruct ---")
    cmd_reconstruct(a)
    W = pd.read_csv(root / "recon_weights.csv")
    est = W.groupby("asset").weight.mean().reindex(names + ["NOISE"]).fillna(0)
    err = np.abs(est[names].to_numpy() - true_w).max()
    print(f"weights: true {dict(zip(names, true_w))}\n         est  {est.round(3).to_dict()}")
    print(f"max weight error {err:.4f}  NOISE weight {est['NOISE']:.4f}  ->  {'OK' if err < 0.01 and est['NOISE'] < 0.005 else 'FAILED'}")
    print("--- ladder (perp = index * exp(OU, half-life ~10 min): the index row must show fast mean reversion) ---")
    a.ks = "1,3,5"
    cmd_ladder(a)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--data", default="~/hma_data/btcdom")
        p.add_argument("--settle-min", type=int, default=30, help="minutes after a rebalance excluded from the fit")
        p.add_argument("--fit-hours", type=float, default=0.0,
                       help="fit each week's quantities on its first N hours only (0 = whole week); "
                            "the rest of the week is then out of sample")

    def ladder_args(p):
        p.add_argument("--ks", default="1,3,5,10,20")
        p.add_argument("--train", type=float, default=0.6)
        p.add_argument("--fee", type=float, default=1.76, help="taker fee per fill on every perp leg, bp")
        p.add_argument("--hs-dom", type=float, default=1.0, help="BTCDOM perp half-spread, bp")
        p.add_argument("--hs-btc", type=float, default=0.05)
        p.add_argument("--hs-major", type=float, default=0.5, help="ETH XRP BNB SOL DOGE half-spread, bp")
        p.add_argument("--hs-alt", type=float, default=1.0, help="other alts half-spread, bp")
        p.add_argument("--hs-map", default="", help="per-asset half-spreads, e.g. ETH=0.1,TON=3")
        p.add_argument("--basket-fees", default="1.76,1.0,0.5",
                       help="taker fees for the basket legs in the 'maker perp + taker basket' scenarios, bp")
        p.add_argument("--timeout-min", type=int, default=2880)
        p.add_argument("--windows", default="60,240,1440", help="z-score windows, minutes")
        p.add_argument("--zk", default="2,2.5,3", help="entry thresholds |z|")
        p.add_argument("--mode", choices=["revert", "momentum"], default="revert")
        p.add_argument("--min-train-trades", type=int, default=20)
        p.add_argument("--rows", default="", help="only these hedges, e.g. 'top-1,top-5,index'")

    d = sub.add_parser("download")
    common(d)
    d.add_argument("--days", type=int, default=180)
    d.add_argument("--alts", default=ALTS)
    d.add_argument("--workers", type=int, default=4)
    d.add_argument("--only-premium", action="store_true", help="only the BTCDOMUSDT premium index klines")
    r = sub.add_parser("reconstruct")
    common(r)
    lad = sub.add_parser("ladder")
    common(lad)
    ladder_args(lad)
    al = sub.add_parser("all")
    common(al)
    al.add_argument("--days", type=int, default=180)
    al.add_argument("--alts", default=ALTS)
    al.add_argument("--workers", type=int, default=4)
    al.add_argument("--only-premium", action="store_true")
    ladder_args(al)
    cy = sub.add_parser("carry")
    common(cy)
    ladder_args(cy)
    st = sub.add_parser("selftest")
    common(st)
    ladder_args(st)
    a = ap.parse_args()
    if a.cmd == "download":
        return cmd_download(a)
    if a.cmd == "reconstruct":
        return cmd_reconstruct(a)
    if a.cmd == "ladder":
        return cmd_ladder(a)
    if a.cmd == "selftest":
        return cmd_selftest(a)
    if a.cmd == "carry":
        return cmd_carry(a)
    cmd_download(a)
    cmd_reconstruct(a)
    return cmd_ladder(a)


if __name__ == "__main__":
    raise SystemExit(main())
