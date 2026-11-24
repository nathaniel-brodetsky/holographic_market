#!/usr/bin/env python3
"""
nightlab.py -- many hypotheses in one run, each under the same rule and the same honesty:

  factors   ~30 cross-sectional signals on the 50 most traded Binance USD-M perpetuals (positioning, open interest,
            momentum and reversal, volatility, lottery, volume, funding, listing age, and a few combinations), each
            through the crowd book's rule (20% a side, 7 daily tranches, traded 1 h after the close, 9 bp, funding).
            The direction of every signal is fixed on 2022-23 and only read on 2024-26; each signal also runs in a
            3 x 3 neighbourhood (share 10/20/30%, hold 3/7/14 days). Then: the survivors, how they correlate with
            the crowd, trend and carry books, and how each did in up and down markets (BTC's 90-day trend) and in
            positive and negative funding regimes.
  lst       long a liquid staking token, short its base coin (WBETH vs ETH, BNSOL / JitoSOL vs SOL, wherever the
            exchanges list them): how fast the ratio climbs, how deep it has fallen, and the net with a short perp
            paying or receiving funding on each venue we have funding for
  stables   one coin priced in different stablecoins on Binance spot (USDT, USDC, FDUSD, USD1): how far the 1-minute
            closes drift apart once the stablecoins' own rate is taken out, how often past the fees, and for how long
  selftest  synthetic data with known answers

  python research/nightlab.py selftest
  python research/nightlab.py factors --data ~/projects/marketlab/binance-data --strategy research/crowd_strategy.py
  python research/nightlab.py lst
  python research/nightlab.py stables --days 30

factors reads crowdlab's cached panel (~/hma_data/crowd); lst and stables download with ccxt. Nothing sends orders.
"""
from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import crowdlab as cl  # noqa: E402

_fmt = cl._fmt


# ── signals: each array is days x coins, known at that day's close; higher = held long ───────────────────────────
def _shift(a: np.ndarray, L: int) -> np.ndarray:
    return np.vstack([np.full((L, a.shape[1]), np.nan), a[:-L]]) if L > 0 else a


def _roll(a: np.ndarray, L: int, how: str, minp: int | None = None) -> np.ndarray:
    R = pd.DataFrame(a).rolling(L, min_periods=minp or max(2, int(L * 0.7)))
    return getattr(R, how)().to_numpy()


def _log(a: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(a > 0, np.log(a), np.nan)


def _xrank(a: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Each day's rank across the coins in mask, scaled to -0.5 .. 0.5 (NaN outside)."""
    A = pd.DataFrame(np.where(mask & np.isfinite(a), a, np.nan))
    return (A.rank(axis=1, pct=True) - 0.5).to_numpy()


def build_signals(P, inu: np.ndarray, ages: np.ndarray) -> dict[str, tuple[str, np.ndarray]]:
    """name -> (what it is, signal). Directions are as named; the factors run flips any whose 2022-23 Sharpe is
    negative and says so."""
    M = P.metrics
    close = P.close
    lr = _log(close / _shift(close, 1))
    r1 = close / _shift(close, 1) - 1
    ratio, tacc, tpos = _log(M["count_long_short_ratio"]), _log(M["count_toptrader_long_short_ratio"]), \
        _log(M["sum_toptrader_long_short_ratio"])
    taker = _log(M["sum_taker_long_short_vol_ratio"])
    oi = _log(M["sum_open_interest_value"])
    f = np.where(np.isfinite(P.funding), P.funding, np.nan)
    f7 = cl.trailing_sum(P.funding, 7)
    qv30 = cl.trailing_mean(P.qvol, 30)
    vol30 = _roll(lr, 30, "std")
    S = {
        "crowd": ("all-accounts long/short ratio, faded (the crowd book)", -ratio),
        "top accounts": ("top traders' account ratio, faded", -tacc),
        "top positions": ("top traders' position ratio, faded", -tpos),
        "smart - crowd": ("top traders' position ratio over the crowd's: follow the top traders", tpos - ratio),
        "crowd change 1d": ("the crowd's ratio, change over 1 day, faded", -(ratio - _shift(ratio, 1))),
        "crowd change 7d": ("the crowd's ratio, change over 7 days, faded", -(ratio - _shift(ratio, 7))),
        "taker flow": ("taker buy/sell volume ratio, last 5 minutes of the day", taker),
        "OI change 1d": ("open interest value, change over 1 day, faded", -(oi - _shift(oi, 1))),
        "OI change 7d": ("open interest value, change over 7 days, faded", -(oi - _shift(oi, 7))),
        "OI / volume": ("open interest over 30-day mean daily volume, faded (crowded leverage)",
                        -_log(np.exp(oi) / qv30)),
        "momentum 7d": ("return over 7 days", close / _shift(close, 7) - 1),
        "momentum 30d": ("return over 30 days", close / _shift(close, 30) - 1),
        "momentum 90d": ("return over 90 days", close / _shift(close, 90) - 1),
        "reversal 1d": ("return over 1 day, faded", -r1),
        "reversal 3d": ("return over 3 days, faded", -(close / _shift(close, 3) - 1)),
        "low volatility": ("30-day volatility, faded (long the calm coins)", -vol30),
        "lottery": ("largest daily return in 30 days, faded", -_roll(r1, 30, "max")),
        "skew": ("30-day skew of daily returns, faded", -_roll(lr, 30, "skew")),
        "near the high": ("close over its 90-day high", close / _roll(close, 90, "max", 60)),
        "volume shock": ("the day's volume over its 30-day mean, faded", -_log(P.qvol / qv30)),
        "carry 7d": ("funding over 7 days, faded (long where longs are paid)", -f7),
        "carry 1d": ("the day's funding, faded", -f),
        "funding change": ("7-day funding, change over 7 days, faded", -(f7 - _shift(f7, 7))),
        "listing age": ("days since listing (long the old, short the young)", _log(np.maximum(ages, 1.0))),
    }
    rk = {k: _xrank(v[1], inu) for k, v in S.items() if k in ("crowd", "carry 7d", "momentum 30d", "smart - crowd",
                                                               "OI change 7d")}
    S["crowd + carry"] = ("ranks of crowd and carry 7d, averaged", rk["crowd"] + rk["carry 7d"])
    S["crowd + momentum"] = ("ranks of crowd and momentum 30d, averaged", rk["crowd"] + rk["momentum 30d"])
    S["crowd + smart"] = ("ranks of crowd and smart - crowd, averaged", rk["crowd"] + rk["smart - crowd"])
    S["crowd + OI"] = ("ranks of crowd and OI change 7d, averaged", rk["crowd"] + rk["OI change 7d"])
    mom7, mom30 = close / _shift(close, 7) - 1, close / _shift(close, 30) - 1
    S["crowd residual"] = ("the crowd's ratio less what 7 d and 30 d returns and 7 d funding explain",
                           cl.residual_signal(-ratio, [mom7, mom30, -f7], inu))
    hot = np.abs(f7) / 7 >= 5e-4
    S["crowd where funding hot*"] = ("the crowd book only on coins whose funding runs at 5 bp a day or more "
                                     "(* idea read off the held-out years: valid only going forward)",
                                     np.where(hot, -ratio, np.nan))
    return S


# ── factors ────────────────────────────────────────────────────────────────────────────────────────────────────
def _sh(s: pd.Series, a, b) -> float:
    return cl.stats(cl._period(s, a, b)).get("sharpe", np.nan)


def cmd_factors(a) -> int:
    _fmt()
    cs = cl.load_strategy(a.strategy)
    root = Path(a.data).expanduser()
    cache = Path(a.cache).expanduser()
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    P = cl.load_panel(cs, root, a.dev_from, a.to, a.hours, cache, False)
    start = P.dates.index(a.dev_from)
    inu = cl.universe(P.close, P.qvol, 50)
    lst = cl.listing_dates(root, P.syms)
    days = np.array(P.dates, dtype="datetime64[D]")
    lt = np.array([np.datetime64(lst[s_].date(), "D") if pd.notna(lst[s_]) else np.datetime64("1990-01-01", "D")
                   for s_ in P.syms])
    ages = (days[:, None] - lt[None, :]).astype(float)                  # days since listing
    S = build_signals(P, inu, ages)
    dv, ho = (a.dev_from, a.dev_to), (a.hold_from, a.to)
    print(f"FACTORS  {len(S)} signals x 9 rules each on the 50 most traded Binance USD-M perpetuals, "
          f"{P.dates[start]} .. {P.dates[-1]}; the crowd book's rule otherwise (7 daily tranches, traded {a.hours} h "
          f"after the close, {a.cost_bp:g} bp a round trip, funding paid). Direction of each signal fixed on "
          f"{dv[0]}..{dv[1]} (flipped if its Sharpe there is negative) and read on {ho[0]}..{ho[1]}. "
          f"Survivor: Sharpe >= 0.5 on both, and 7 of its 9 rules positive held out.", flush=True)

    rows, nets, drift = [], {}, {}
    for name, (desc, x) in S.items():
        base = cl.run_book(P, x, start, cost_bp=a.cost_bp, inu=inu)["net"]
        sgn = 1.0
        if _sh(base, *dv) < 0:
            sgn = -1.0
            base = cl.run_book(P, -x, start, cost_bp=a.cost_bp, inu=inu)["net"]
        xs = sgn * x
        nb = []
        for q in (0.1, 0.2, 0.3):
            for h in (3, 7, 14):
                s_ = base if (q, h) == (0.2, 7) else cl.run_book(P, xs, start, q=q, hold=h, cost_bp=a.cost_bp, inu=inu)["net"]
                nb.append((_sh(s_, *dv), _sh(s_, *ho)))
        bh = cl.book_bh(P, xs, start, inu, cost_bp=a.cost_bp)["net"]
        nets[name], drift[name] = base, bh
        st_all, sb = cl.stats(base), cl.stats(bh)
        nbh = np.array([v[1] for v in nb])
        rows.append({"signal": name, "direction": "as named" if sgn > 0 else "REVERSED",
                     "sharpe dev": _sh(base, *dv), "sharpe held out": _sh(base, *ho),
                     "%/yr all": st_all.get("%/yr"), "maxDD%": st_all.get("maxDD%"),
                     "neighbours + held out": f"{int((nbh > 0).sum())}/9",
                     "drift: sharpe dev": _sh(bh, *dv), "drift: sharpe held out": _sh(bh, *ho),
                     "drift: %/yr all": sb.get("%/yr"), "_nb_pos": int((nbh > 0).sum()),
                     "_sr": base.mean() / base.std() if base.std() > 0 else np.nan})
        print(f"   {name:<28} done ({time.time() - t0:,.0f} s)", flush=True)
    Z = pd.DataFrame(rows)
    crowd = drift["crowd"]
    Z["corr with crowd"] = [pd.concat([crowd, drift[k]], axis=1).corr().iloc[0, 1] for k in Z.signal]
    Z["survivor"] = np.where((Z["sharpe dev"] >= 0.5) & (Z["sharpe held out"] >= 0.5) & (Z["_nb_pos"] >= 7), "YES", "")
    show = Z.sort_values("sharpe held out", ascending=False)
    print("\n1. every signal (fixed weights unless 'drift:'; drift = positions held through the week, as traded)")
    print(show.drop(columns=["_nb_pos", "_sr"]).to_string(index=False))
    print("\n   what each signal is:")
    for name, (desc, _) in S.items():
        print(f"   {name:<28} {desc}")
    n_tries = len(S) * 9
    var = float(Z["_sr"].var())
    best = Z.loc[Z["sharpe dev"].idxmax()]
    p, sr0 = cl.deflated_sharpe(cl._period(nets[best.signal], *dv), n_tries, var)
    print(f"\n   counting {n_tries} rules tried on 2022-23 (the signs too), a no-skill best would show Sharpe "
          f"{sr0:.2f} there; the best ({best.signal}, {best['sharpe dev']:.2f}) clears it with probability "
          f"{100 * p:.0f}%. The held-out column is the protection that matters: its direction was not chosen on it.")

    surv = list(Z.loc[Z.survivor == "YES", "signal"])
    tr, cr = cl.our_books(a)
    print(f"\n2. the survivors ({len(surv)}): daily correlation of their as-traded books with each other and with "
          f"trend and carry")
    if surv:
        cols = {k: drift[k] for k in surv}
        if tr is not None:
            cols["TREND"] = tr
        if cr is not None:
            cols["CARRY"] = cr
        C = pd.concat(cols, axis=1, sort=True).corr(min_periods=60)
        print(C.to_string())

    print("\n3. by market regime (as-traded books; regimes known at the day before): %/yr in each")
    btc = P.syms.index("BTCUSDT") if "BTCUSDT" in P.syms else None
    idx = pd.DatetimeIndex(P.dates)
    if btc is not None:
        b90 = pd.Series(P.close[:, btc] / _shift(P.close, 90)[:, btc] - 1, index=idx).shift(1)
        up = (b90 > 0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            mf = pd.Series(np.nanmedian(np.where(inu, cl.trailing_sum(P.funding, 7), np.nan), axis=1), index=idx).shift(1)
        regimes = {"BTC up (90 d)": up, "BTC down": ~up & b90.notna(), "funding > 0": mf > 0, "funding < 0": mf < 0}
        series = {k: drift[k] for k in (["crowd"] + [s for s in surv if s != "crowd"])}
        if tr is not None:
            series["TREND (40% vol)"] = tr
        if cr is not None:
            series["CARRY (HL replay)"] = cr
        rrows = []
        for k, s in series.items():
            row = {"book": k}
            for rn, msk in regimes.items():
                m_ = msk.reindex(s.index).fillna(False).astype(bool)
                row[rn] = 100 * s[m_].mean() * 365 if m_.sum() > 30 else np.nan
                row[f"{rn} days"] = int(m_.sum())
            rrows.append(row)
        R = pd.DataFrame(rrows)
        print(R[["book"] + list(regimes)].to_string(index=False))
        print("   days in each regime: " + ", ".join(f"{rn} {int(R[f'{rn} days'].max())}" for rn in regimes))
    Z.drop(columns=["_sr"]).to_csv(out / "factors.csv", index=False)
    pd.DataFrame(drift).to_csv(out / "factors_drift_returns.csv")
    print(f"\n   tables saved in {out} ({time.time() - t0:,.0f} s)")
    return 0


# ── downloads (ccxt) ─────────────────────────────────────────────────────────────────────────────────────────────
def _ex(name: str):
    import ccxt  # noqa: PLC0415 -- only the download commands need it
    e = getattr(ccxt, name)({"enableRateLimit": True})
    e.load_markets()
    return e


def fetch_ohlcv(ex, sym: str, tf: str, since_ms: int, until_ms: int | None = None, limit: int = 1000) -> pd.Series:
    """Closes from since_ms on, paged; empty if the market is not there."""
    if sym not in ex.markets:
        return pd.Series(dtype=float)
    out, t = [], since_ms
    step = ex.parse_timeframe(tf) * 1000
    until_ms = until_ms or int(time.time() * 1000)
    while t < until_ms:
        try:
            rows = ex.fetch_ohlcv(sym, tf, since=t, limit=limit)
        except Exception as e:  # noqa: BLE001 -- a refused page ends this market, and says why
            print(f"      {ex.id} {sym}: stopped at {pd.Timestamp(t, unit='ms')} ({type(e).__name__})", flush=True)
            break
        if not rows:
            break
        out.extend(rows)
        nt = rows[-1][0] + step
        if nt <= t:
            break
        t = nt
    if not out:
        return pd.Series(dtype=float)
    d = pd.DataFrame(out, columns=["t", "o", "h", "l", "c", "v"]).drop_duplicates("t")
    return pd.Series(d.c.to_numpy(float), index=pd.to_datetime(d.t, unit="ms")).sort_index()


# ── lst: long a staking token, short its coin ───────────────────────────────────────────────────────────────────
LST = {"ETH": ["WBETH", "WSTETH", "STETH", "CBETH", "RETH"], "SOL": ["BNSOL", "JITOSOL", "JUPSOL", "MSOL", "BBSOL"]}
LST_VENUES = ["binance", "bybit", "okx", "gate", "kucoin", "bitget", "htx", "mexc"]


def lst_ratio(lst_usd: pd.Series, base_usd: pd.Series, direct: pd.Series | None = None) -> pd.Series:
    """The staking token in units of its coin: the direct pair when there is one, else the ratio of the two USDT
    closes on the same venue (daily)."""
    if direct is not None and len(direct) > 30:
        return direct.groupby(direct.index.floor("D")).last()
    J = pd.concat([lst_usd, base_usd], axis=1, sort=True).dropna()
    r = J.iloc[:, 0] / J.iloc[:, 1]
    return r.groupby(r.index.floor("D")).last()


def lst_stats(r: pd.Series) -> dict:
    """How fast the ratio climbs (a year, log) and how far it fell below its running high."""
    r = r.dropna()
    if len(r) < 60:
        return {}
    yrs = (r.index[-1] - r.index[0]).days / 365
    lr = np.log(r)
    dd = r / r.cummax() - 1
    t = np.arange(len(r))
    slope = np.polyfit(t, lr.to_numpy(), 1)[0] * 365
    resid = lr.to_numpy() - np.polyval(np.polyfit(t, lr.to_numpy(), 1), t)
    return {"from": f"{r.index[0]:%Y-%m-%d}", "days": len(r), "%/yr (ends)": 100 * (np.exp((lr.iloc[-1] - lr.iloc[0]) / yrs) - 1),
            "%/yr (fit)": 100 * (np.exp(slope) - 1), "deepest fall below high, bp": 1e4 * dd.min(),
            "worst day, bp": 1e4 * r.pct_change().min(), "noise around the line, bp": 1e4 * np.std(resid)}


def funding_daily(path: Path) -> pd.Series:
    s = pd.read_csv(path) if path.exists() else None
    if s is None or "rate" not in s.columns:
        return pd.Series(dtype=float)
    x = pd.Series(s["rate"].to_numpy(float), index=pd.to_datetime(s["ts"].to_numpy(np.int64), unit="ms"))
    return x.groupby(x.index.floor("D")).sum()


def cmd_lst(a) -> int:
    _fmt()
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    since = int(pd.Timestamp(a.since).value // 10**6)
    found = {}
    print(f"LST  staking tokens against their coin on {', '.join(LST_VENUES)}, daily closes from {a.since}.", flush=True)
    for v in LST_VENUES:
        try:
            ex = _ex(v)
        except Exception as e:  # noqa: BLE001
            print(f"   {v}: not reachable ({type(e).__name__})")
            continue
        for base, toks in LST.items():
            bu = None
            for tok in toks:
                cands = [f"{tok}/{base}", f"{tok}/USDT"]
                if not any(c in ex.markets for c in cands):
                    continue
                direct = fetch_ohlcv(ex, f"{tok}/{base}", "1d", since)
                tu = fetch_ohlcv(ex, f"{tok}/USDT", "1d", since) if len(direct) < 30 else pd.Series(dtype=float)
                if len(direct) < 30 and bu is None:
                    bu = fetch_ohlcv(ex, f"{base}/USDT", "1d", since)
                r = lst_ratio(tu, bu if bu is not None else pd.Series(dtype=float), direct if len(direct) else None)
                if len(r) > 60:
                    found[(v, tok, base)] = r
                    print(f"   {v} {tok}/{base}: {len(r)} days", flush=True)
    if not found:
        print("   no staking token found on any venue (or no network): nothing to measure")
        return 0
    print("\n1. the ratio itself: how fast it climbs and how far it has fallen")
    rows = [{"venue": v, "token": t, "coin": b, **lst_stats(r)} for (v, t, b), r in found.items()]
    print(pd.DataFrame(rows).to_string(index=False))
    print("\n2. long the token, short the coin's perpetual (1x, no leverage): the climb plus the funding the short "
          "receives (minus what it pays), by year and venue of the short; funding from ~/hma_data/fundspread")
    fr = Path(a.funding_root).expanduser()
    rows = []
    for (v, t, b), r in found.items():
        climb = np.log(r).diff()
        for fv in sorted(p.name for p in fr.glob("*") if p.is_dir()):
            f = funding_daily(fr / fv / f"{b}_funding.csv.gz")
            if f.empty:
                continue
            J = pd.concat({"climb": climb, "fund": f}, axis=1).dropna()
            for y, g in J.groupby(J.index.year):
                if len(g) < 60:
                    continue
                k = 365 / len(g)
                rows.append({"token": f"{t} ({v})", "short on": fv, "year": y, "days": len(g),
                             "climb %/yr": 100 * g.climb.sum() * k, "funding to the short %/yr": 100 * g.fund.sum() * k,
                             "net %/yr": 100 * (g.climb.sum() + g.fund.sum()) * k,
                             "share of days funding < 0 %": 100 * (g.fund < 0).mean()})
    if rows:
        print(pd.DataFrame(rows).to_string(index=False))
    else:
        print(f"   no funding files for ETH or SOL under {fr}")
    pd.DataFrame({f"{v}|{t}|{b}": r for (v, t, b), r in found.items()}).to_csv(out / "lst_ratios.csv")
    return 0


# ── stables: one coin in several stablecoins on Binance spot ───────────────────────────────────────────────────
COINS = ["BTC", "ETH", "SOL", "XRP", "BNB"]
QUOTES = ["USDC", "FDUSD", "USD1"]


def basis_stats(p_q: pd.Series, p_usdt: pd.Series, rate: pd.Series, fee_bp: float) -> dict:
    """The coin priced in stablecoin q, turned into USDT at q's own rate, against its USDT price: basis in bp per
    minute; how often past the fee, and how long such runs last."""
    J = pd.concat({"q": p_q, "u": p_usdt, "r": rate}, axis=1).dropna()
    if len(J) < 1000:
        return {}
    b = 1e4 * (J.q * J.r / J.u - 1)
    over = (b.abs() > fee_bp).to_numpy()
    runs, cur = [], 0
    for o in over:
        if o:
            cur += 1
        elif cur:
            runs.append(cur)
            cur = 0
    if cur:
        runs.append(cur)
    return {"minutes": len(b), "median |basis| bp": b.abs().median(), "95th bp": b.abs().quantile(0.95),
            "99th bp": b.abs().quantile(0.99), f"past {fee_bp:g} bp %": 100 * over.mean(),
            "runs past it": len(runs), "median run, min": float(np.median(runs)) if runs else 0.0,
            "longest run, min": max(runs) if runs else 0}


def cmd_stables(a) -> int:
    _fmt()
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    now = int(time.time() * 1000)
    since = now - a.days * 86_400_000
    try:
        ex = _ex("binance")
    except Exception as e:  # noqa: BLE001
        print(f"binance not reachable ({type(e).__name__}): nothing to measure")
        return 0
    print(f"STABLES  Binance spot, 1-minute closes, last {a.days} days. Basis = price in the stablecoin x that "
          f"stablecoin's own USDT rate / USDT price - 1. Closes of different books are not simultaneous trades, so "
          f"these are an upper bound on what could be taken; {a.fee_bp:g} bp = two taker fees.", flush=True)
    rates = {}
    for q in QUOTES:
        s = fetch_ohlcv(ex, f"{q}/USDT", "1m", since, now)
        if len(s):
            rates[q] = s
            print(f"   {q}/USDT: {len(s)} minutes", flush=True)
    rows = []
    for c in COINS:
        pu = fetch_ohlcv(ex, f"{c}/USDT", "1m", since, now)
        if pu.empty:
            continue
        for q, rate in rates.items():
            pq = fetch_ohlcv(ex, f"{c}/{q}", "1m", since, now)
            if pq.empty:
                continue
            st = basis_stats(pq, pu, rate, a.fee_bp)
            if st:
                rows.append({"coin": c, "quote": q, **st})
                print(f"   {c}/{q} vs {c}/USDT done", flush=True)
    if rows:
        T = pd.DataFrame(rows)
        print("\n1. the basis between quotes, after the stablecoins' own rate")
        print(T.to_string(index=False))
        T.to_csv(out / "stables.csv", index=False)
    else:
        print("   no pairs measured")
    return 0


# ── selftest ───────────────────────────────────────────────────────────────────────────────────────────────────
def cmd_selftest(a) -> int:
    oks = []
    rng = np.random.default_rng(11)
    # 1) ranks: -0.5..0.5 within the mask, NaN outside
    a1 = rng.normal(0, 1, (5, 10))
    m1 = np.ones((5, 10), dtype=bool)
    m1[:, 0] = False
    r1 = _xrank(a1, m1)
    oks.append((f"cross-section ranks within -0.5 .. 0.5 and NaN outside: {np.nanmin(r1):.2f} .. {np.nanmax(r1):.2f}",
                np.isnan(r1[:, 0]).all() and np.nanmax(r1) <= 0.5 and np.nanmin(r1) >= -0.5))
    # 2) shifts and rolling windows look only backward
    x = np.arange(20, dtype=float)[:, None] * np.ones((1, 3))
    oks.append((f"shift by 3: row 5 holds {_shift(x, 3)[5, 0]:.0f} (expect 2); rolling max over 4 at row 6: "
                f"{_roll(x, 4, 'max')[6, 0]:.0f} (expect 6)", _shift(x, 3)[5, 0] == 2 and _roll(x, 4, "max")[6, 0] == 6))
    # 3) the staking ratio: a token that gains 4% a year over its coin reads 4%, and a 2% depeg reads -200 bp
    d = pd.date_range("2024-01-01", periods=730, freq="D")
    base = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.03, 730))), index=d)
    tok = base * np.exp(np.log(1.04) / 365 * np.arange(730))
    tok.iloc[400:410] *= 0.98
    st = lst_stats(lst_ratio(tok, base))
    oks.append((f"staking ratio: {st['%/yr (fit)']:.2f}%/yr (expect ~4), deepest fall {st['deepest fall below high, bp']:.0f} bp "
                f"(expect about -200)", abs(st["%/yr (fit)"] - 4) < 0.2 and -215 < st["deepest fall below high, bp"] < -185))
    # 4) the stablecoin basis: a USDC book 3 bp rich over USDT at par reads 3 bp; runs past a 2 bp fee are counted
    t = pd.date_range("2026-01-01", periods=2000, freq="min")
    pu = pd.Series(50_000.0, index=t)
    pq = pd.Series(50_000.0 * 1.0003, index=t)
    pq.iloc[1000:1010] = 50_000.0
    rate = pd.Series(1.0, index=t)
    bs = basis_stats(pq, pu, rate, 2.0)
    oks.append((f"stablecoin basis: median {bs['median |basis| bp']:.2f} bp (expect 3.00), {bs['runs past it']} runs "
                f"past 2 bp (expect 2), longest {bs['longest run, min']} min (expect 1000)",
                abs(bs["median |basis| bp"] - 3) < 1e-6 and bs["runs past it"] == 2 and bs["longest run, min"] == 1000))
    for s_, ok in oks:
        print(f"  {'PASS' if ok else 'FAIL'}  {s_}")
    print("ALL PASS" if all(ok for _, ok in oks) else "SOME FAILED")
    return 0 if all(ok for _, ok in oks) else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("factors", "lst", "stables", "selftest"):
        p = sub.add_parser(name)
        p.add_argument("--strategy", default="research/crowd_strategy.py")
        p.add_argument("--data", default="~/projects/marketlab/binance-data")
        p.add_argument("--cache", default="~/hma_data/crowd", help="crowdlab's cached panel")
        p.add_argument("--dev-from", default="2022-01-01")
        p.add_argument("--dev-to", default="2023-12-31")
        p.add_argument("--hold-from", default="2024-01-01")
        p.add_argument("--to", default="2026-10-31")
        p.add_argument("--hours", type=int, default=1)
        p.add_argument("--cost-bp", type=float, default=9.0)
        p.add_argument("--trend-file", default="~/hma_data/report/t2_trend_majors/trend_returns_majors.csv")
        p.add_argument("--trend-vol", type=float, default=40.0)
        p.add_argument("--carry-file", default="~/hma_data/report/carry_hl_small/margin_curve_equity.csv")
        p.add_argument("--carry-col", default="lev5_Y0.03_cap5")
        p.add_argument("--carry-const", type=float, default=12.0)
        p.add_argument("--since", default="2022-01-01", help="lst: first day")
        p.add_argument("--funding-root", default="~/hma_data/fundspread", help="lst: <venue>/<COIN>_funding.csv.gz")
        p.add_argument("--days", type=int, default=30, help="stables: how many days of minutes")
        p.add_argument("--fee-bp", type=float, default=20.0, help="stables: the bar, bp (two taker fees)")
        p.add_argument("--out", default="~/hma_data/night")
    a = ap.parse_args()
    return {"factors": cmd_factors, "lst": cmd_lst, "stables": cmd_stables, "selftest": cmd_selftest}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
