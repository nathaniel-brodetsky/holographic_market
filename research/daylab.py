#!/usr/bin/env python3
"""
daylab.py -- the worst days of portfolio A, taken apart. At a volatility target of 120% the worst day held out closed
-30..-41%; even at 60%, -16..-20% (a six-sigma day). What were they?

  For the worst days of the whole sample (dev and held out; ranked at vol 120%, scale limit 20x, no carry):
  1. the day: the portfolio at vol 60% / 10x and 120% / 20x, the scale k, the mix's move in sigmas of its last 60
     days, the market (BTC, the 50 most traded equal weight, how many of them fell / rose 10%+)
  2. who lost: each family's share, long against short, the five coins that cost most (position and move)
  3. inside the day (01:00 to 01:00 UTC, the hourly klines of every coin held over 0.25% of capital): the worst
     hourly mark of the account, and the bound if every position had hit its worst wick of the day at once
  4. how often: days below -10 / -20 / -30% at each setting, dev and held out; and whether they cluster after calm
     stretches (k high because the last 60 days were quiet)

  python research/daylab.py run --data ~/projects/marketlab/binance-data --strategy research/crowd_strategy.py
  python research/daylab.py selftest
Nothing here sends orders.
"""
from __future__ import annotations

import argparse
import csv
import io
import sys
import time
import warnings
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import coinlab as ko  # noqa: E402
import crowdlab as cl  # noqa: E402
import portlab as pl  # noqa: E402

HOUR, DAY = 3_600_000, 86_400_000
SETS = ((0.6, 10.0), (1.2, 20.0))
NWORST = 15
SHORT = {"trend majors": "trend maj", "trend alts": "trend alt", "crowd top 50": "crowd50", "crowd top 150": "crowd150",
         "crowd 51-150": "crowd51-150", "flow top 100": "flow100", "flow top 200": "flow200"}


# ── hourly klines ───────────────────────────────────────────────────────────────────────────────────────────────
def read_hours(root: Path, sym: str, t0: int, t1: int, cache: dict) -> pd.DataFrame:
    """Hourly bars (open time ms, open, high, low) of sym with open time in [t0, t1]."""
    d0, d1 = pd.Timestamp(t0, unit="ms"), pd.Timestamp(t1, unit="ms")
    months = sorted({f"{d0:%Y-%m}", f"{d1:%Y-%m}"})
    folder = root / "um" / "klines" / sym / "1h"

    def load(files) -> pd.DataFrame:
        out = []
        for zf in files:
            if zf in cache:
                out.append(cache[zf])
                continue
            rows = []
            try:
                with zipfile.ZipFile(zf) as f:
                    text = f.read(next(x for x in f.namelist() if x.endswith(".csv"))).decode()
            except (zipfile.BadZipFile, StopIteration, OSError):
                continue
            for r in csv.reader(io.StringIO(text)):
                if r and r[0].isdigit() and len(r) >= 5:
                    t = int(r[0])
                    rows.append((t // 1000 if t > 10 ** 14 else t, float(r[1]), float(r[2]), float(r[3])))
            df = pd.DataFrame(rows, columns=["t", "open", "high", "low"])
            cache[zf] = df
            out.append(df)
        return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["t", "open", "high", "low"])

    files = [z for mo in months for z in sorted(folder.glob(f"{sym}-1h-{mo}*.zip"))]
    D = load(files)
    D = D[(D.t >= t0) & (D.t <= t1)]
    if D.empty:
        D = load(sorted(folder.glob(f"{sym}-1h-*.zip")))
        D = D[(D.t >= t0) & (D.t <= t1)]
    return D.drop_duplicates("t").sort_values("t")


def intraday(E_row: np.ndarray, syms: list[str], root: Path, day: pd.Timestamp, cache: dict,
             floor: float = 0.0025) -> dict:
    """The account inside one day (01:00 to 01:00 UTC the next day) from the positions over `floor` of capital:
    the worst hourly mark, the close of the window, and the bound if every position hit its worst wick at once."""
    t0 = int((day + pd.Timedelta(hours=1)).value // 10 ** 6)
    t1 = t0 + DAY
    hours = np.arange(t0, t1 + 1, HOUR)
    keep = np.flatnonzero(np.abs(E_row) >= floor)
    covered = np.abs(E_row[keep]).sum() / max(np.abs(E_row).sum(), 1e-12)
    path = np.zeros(len(hours))
    wick = 0.0
    for j in keep:
        D = read_hours(root, syms[j], t0, t1, cache)
        if D.empty or D.t.iloc[0] != t0:
            continue
        o = D.set_index("t")["open"].reindex(hours).ffill().to_numpy()
        p0 = o[0]
        path += E_row[j] * (o / p0 - 1)
        bars = D[D.t < t1]
        worst = (bars.low.min() / p0 - 1) if E_row[j] > 0 else (bars.high.max() / p0 - 1)
        wick += E_row[j] * worst
    i = int(np.argmin(path)) + 1
    return {"worst hourly mark %": 100 * path.min(), "worst hour (UTC)": f"{i % 24:02d}:00" + (" next day" if i >= 24 else ""),
            "window close %": 100 * path[-1], "all-wicks bound %": 100 * wick, "positions covered %": 100 * covered}


# ── run ─────────────────────────────────────────────────────────────────────────────────────────────────────────
def cmd_run(a) -> int:
    cl._fmt()
    t0 = time.time()
    days = pd.date_range(a.dev_from, a.to, freq="D")
    d0 = pd.Timestamp(a.dev_from) + pd.Timedelta(days=a.warmup)
    dev = np.asarray((days >= d0) & (days <= pd.Timestamp(a.dev_to)))
    hol = np.asarray((days >= pd.Timestamp(a.hold_from)) & (days <= pd.Timestamp(a.to)))
    live = np.asarray(days >= d0)
    print(f"DAYS  the worst days of portfolio A (every family on equal risk, nothing chosen, no carry), {d0:%Y-%m-%d}.."
          f"{a.to}; dev to {a.dev_to}. Each day runs 01:00 to 01:00 UTC. Building ...", flush=True)
    fams, ctx, ref = ko.build(a, days, d0)
    P, start = ctx["P"], ctx["start"]
    root = ctx["root"]
    names = [n for n in list(ref) + ["flow top 100", "flow top 200"] if n in fams]
    idx = pd.DatetimeIndex(P.dates[start:]).normalize()
    rows = idx.get_indexer(days)
    okr = rows >= 0
    m = len(P.syms)

    def on_days(X):
        out = np.zeros((len(days), m))
        out[okr] = X[start:][rows[okr]]
        return out
    ok = np.isfinite(P.pr)
    rr = on_days(np.where(ok, P.pr - P.fund, 0.0))
    pr = on_days(np.where(ok, P.pr, 0.0))
    top50 = np.zeros((len(days), m), dtype=bool)
    top50[okr] = cl.universe(P.close, P.qvol, 50)[start:][rows[okr]]
    M = np.column_stack([fams[n]["ret"].to_numpy() for n in names])
    raw, w = pl.risk_parity(M)
    tv = pl.trailing_vol(raw[:, None], 60)[:, 0] / np.sqrt(365)
    pos = [fams[n]["pos"] for n in names]
    S, E, K = {}, {}, {}
    for tau, kmax in SETS:
        S[(tau, kmax)], K[(tau, kmax)] = pl.scale_k(raw, tau, kmax)
        E[(tau, kmax)], _ = ko.exposure(K[(tau, kmax)], w, pos, 0.0)
    hi = SETS[-1]
    r_hi = np.where(live, S[hi], np.inf)
    worst = np.argsort(r_hi)[:NWORST]
    btc = P.syms.index("BTCUSDT") if "BTCUSDT" in P.syms else None
    print(f"   built ({time.time() - t0:,.0f} s)", flush=True)

    rows1, rows2, rows3 = [], [], []
    cache: dict = {}
    for t in worst:
        day = days[t]
        u = top50[t] & (pr[t] != 0)
        mk = pr[t][u]
        row = {"day": f"{day:%Y-%m-%d}", "period": "dev" if dev[t] else ("held out" if hol[t] else "-")}
        for tau, kmax in SETS:
            row[f"vol {tau:g}/{kmax:g}x %"] = 100 * S[(tau, kmax)][t]
            row[f"k at {tau:g}"] = K[(tau, kmax)][t]
        row["mix move, sigmas"] = raw[t] / tv[t] if tv[t] > 0 else np.nan
        row["BTC %"] = 100 * pr[t, btc] if btc is not None else np.nan
        row["top 50 avg %"] = 100 * mk.mean() if len(mk) else np.nan
        row["top 50 down 10%+"] = int((mk <= -0.10).sum())
        row["top 50 up 10%+"] = int((mk >= 0.10).sum())
        rows1.append(row)
        Eh = E[hi][t]
        cp = Eh * rr[t]
        k_ = K[hi][t]
        fam_part = {SHORT.get(n, n[:12]): 100 * k_ * w[t, i] * fams[n]["ret"].iloc[t] for i, n in enumerate(names)}
        r2 = {"day": f"{day:%Y-%m-%d}", **fam_part, "long leg %": 100 * cp[Eh > 0].sum(),
              "short leg %": 100 * cp[Eh < 0].sum()}
        top = np.argsort(cp)[:5]
        r2["costliest coins (position%, move%, cost%)"] = "; ".join(
            f"{P.syms[j].replace('USDT', '')} {100 * Eh[j]:+.0f}/{100 * pr[t, j]:+.0f}/{100 * cp[j]:+.1f}" for j in top)
        rows2.append(r2)
        r3 = {"day": f"{day:%Y-%m-%d}", f"close-to-close at vol {hi[0]:g} %": 100 * S[hi][t]}
        r3.update(intraday(Eh, P.syms, root, day, cache))
        rows3.append(r3)
        print(f"   {day:%Y-%m-%d} read ({time.time() - t0:,.0f} s)", flush=True)

    print(f"\n1. the {NWORST} worst days at vol {hi[0]:g} / {hi[1]:g}x (whole sample), the same days at vol "
          f"{SETS[0][0]:g} / {SETS[0][1]:g}x; mix move in sigmas of its last 60 days; the market that day")
    print(pd.DataFrame(rows1).to_string(index=False))
    print(f"\n2. who lost (vol {hi[0]:g}, % of capital): each family, long and short positions (all books netted), and "
          f"the five coins that cost most as position / coin move / cost, all in %")
    print(pd.DataFrame(rows2).to_string(index=False))
    print(f"\n3. inside the day at vol {hi[0]:g}: the account marked every hour from 01:00 (positions over 0.25% of "
          f"capital, before funding), and the bound if every position had hit its worst wick at the same moment")
    print(pd.DataFrame(rows3).to_string(index=False))

    print("\n4. how often, and when: days below each loss (count), dev / held out; and the scale k and the mix's last "
          "60 days' volatility on those days against all days")
    rows4 = []
    for tau, kmax in SETS:
        s = S[(tau, kmax)]
        for lab, msk in (("dev", dev), ("held out", hol)):
            row = {"setting": f"vol {tau:g}/{kmax:g}x", "period": lab, "days": int(msk.sum())}
            for th in (-0.10, -0.20, -0.30):
                row[f"< {100 * th:g}%"] = int((s[msk] < th).sum())
            bad = msk & (s < np.percentile(s[live], 1))
            row["k on the worst 1% of days"] = np.median(K[(tau, kmax)][bad]) if bad.any() else np.nan
            row["k on all days"] = np.median(K[(tau, kmax)][msk])
            row["60d vol before the worst 1% (ann.%)"] = 100 * np.sqrt(365) * np.median(tv[bad]) if bad.any() else np.nan
            row["60d vol, all days (ann.%)"] = 100 * np.sqrt(365) * np.nanmedian(tv[msk])
            rows4.append(row)
    print(pd.DataFrame(rows4).to_string(index=False))
    print(f"\n   done in {time.time() - t0:,.0f} s")
    return 0


def cmd_selftest(a) -> int:
    import tempfile
    oks = []
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        day = pd.Timestamp("2025-10-10")
        t0 = int((day + pd.Timedelta(hours=1)).value // 10 ** 6)
        for sym, f in (("AAAUSDT", lambda h: 100 * (1 - 0.02 * min(h, 10)) if h <= 10 else 80 + h - 10),
                       ("BBBUSDT", lambda h: 50.0)):
            d = root / "um" / "klines" / sym / "1h"
            d.mkdir(parents=True)
            lines = []
            for h in range(-3, 30):
                o = f(max(h, 0))
                lines.append(f"{t0 + h * HOUR},{o},{o * 1.01},{o * 0.95},{o},0,0,0,0,0,0,0")
            with zipfile.ZipFile(d / f"{sym}-1h-2025-10.zip", "w") as z:
                z.writestr(f"{sym}-1h-2025-10.csv", "\n".join(lines))
        cache: dict = {}
        r = intraday(np.array([0.5, -0.2]), ["AAAUSDT", "BBBUSDT"], root, day, cache)
        oks.append((f"a long falling 20% by 11:00 then recovering to -6%: worst mark {r['worst hourly mark %']:.1f}% "
                    f"(-10.0) at {r['worst hour (UTC)']}, close {r['window close %']:.1f}% (-3.0)",
                    abs(r["worst hourly mark %"] + 10) < 1e-9 and r["worst hour (UTC)"] == "11:00"
                    and abs(r["window close %"] + 3.0) < 1e-9))
        want = 100 * (0.5 * (0.8 * 0.95 - 1) + -0.2 * 0.01)
        oks.append((f"all-wicks bound: the long at its lowest low, the short at its highest high: {r['all-wicks bound %']:.2f}% "
                    f"({want:.2f})", abs(r["all-wicks bound %"] - want) < 1e-9))
        oks.append(("positions under 0.25% of capital are left out and the coverage says so",
                    intraday(np.array([0.5, -0.001]), ["AAAUSDT", "BBBUSDT"], root, day, cache)["positions covered %"]
                    < 100))
    for s_, ok in oks:
        print(f"  {'PASS' if ok else 'FAIL'}  {s_}")
    print("ALL PASS" if all(ok for _, ok in oks) else "SOME FAILED")
    return 0 if all(ok for _, ok in oks) else 1


def main() -> int:
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    cmds = {"run": cmd_run, "selftest": cmd_selftest}
    for name in cmds:
        p = sub.add_parser(name)
        p.add_argument("--strategy", default="research/crowd_strategy.py")
        p.add_argument("--data", default="~/projects/marketlab/binance-data")
        p.add_argument("--cache", default="~/hma_data/crowd")
        p.add_argument("--trend-data", default="~/hma_data/trend/binance")
        p.add_argument("--dev-from", default="2022-01-01")
        p.add_argument("--dev-to", default="2023-12-31")
        p.add_argument("--hold-from", default="2024-01-01")
        p.add_argument("--to", default="2026-10-31")
        p.add_argument("--warmup", type=int, default=60)
        p.add_argument("--trend-file", default="~/hma_data/report/t2_trend_majors/trend_returns_majors.csv")
        p.add_argument("--trend-vol", type=float, default=40.0)
        p.add_argument("--carry-file", default="")
        p.add_argument("--carry-col", default="")
        p.add_argument("--top", type=int, default=50)
        p.add_argument("--top-wide", type=int, default=150)
        p.add_argument("--min-coverage", type=float, default=0.9)
        p.add_argument("--age-cap", type=float, default=2.0)
    a = ap.parse_args()
    return cmds[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
