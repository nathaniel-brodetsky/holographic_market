#!/usr/bin/env python3
"""
reservelab.py -- do stablecoin pairs move when reserve reports come out? (James, Nov 2026: "track exactly when
stablecoin reserves are being published, day, date & time. More often than not those are the days to watch out for.")

  fetch-usd1   downloads BitGo's monthly USD1 reserve attestation PDFs (Apr 2025 on) and records when each appeared:
               the server's Last-Modified time and the PDF's own creation / modification time
  run          on the Binance spot 1-minute data stablelab already holds (from 2024): for each publication, the pairs
               that coin trades in, the day of publication and the day after (UTC) against the same pair's other days
               within +-30 days: the largest deviation from the 7-day mean, the day's range, minutes beyond 5 bp, and
               whether it went past James's ladder (4 + 10 steps = 13 bp). Pooled: where event days rank (no effect =
               the 50th percentile; 10% of them above the 90th), with a permutation test. And the other way round:
               each pair's 15 worst days since 2024, and whether a publication fell within two days of them.

  python research/reservelab.py fetch-usd1
  python research/reservelab.py run
Nothing here sends orders.
"""
from __future__ import annotations

import argparse
import datetime as dt
import re
import sys
import urllib.error
import urllib.request
import warnings
from email.utils import parsedate_to_datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stablelab as sl  # noqa: E402

# publications: (coin, UTC date, how it is known). Tether's quarterly BDO attestations: 2025-10 on confirmed in the
# press on the day; earlier ones from memory, +-1 day. FDUSD: First Digital's attestation of 2 Apr 2025, released the
# day its reserves were questioned in public.
EVENTS = [("USDT", "2024-01-31", "memory"), ("USDT", "2024-05-01", "memory"), ("USDT", "2024-07-31", "memory"),
          ("USDT", "2024-10-31", "memory"), ("USDT", "2025-01-31", "memory"), ("USDT", "2025-05-01", "memory"),
          ("USDT", "2025-07-31", "memory"), ("USDT", "2025-10-31", "press"), ("USDT", "2026-01-30", "press"),
          ("USDT", "2026-05-01", "press"), ("USDT", "2026-07-31", "press"), ("USDT", "2026-10-30", "press"),
          ("FDUSD", "2025-04-02", "press")]
PAIRS_OF = {"USDT": ["USDCUSDT", "FDUSDUSDT", "USD1USDT", "RLUSDUSDT", "USDEUSDT"],
            "USD1": ["USD1USDT", "USD1USDC"], "FDUSD": ["FDUSDUSDT", "FDUSDUSDC"]}
CALENDAR = [
    ("USDT", "Tether", "quarterly reserve attestation (BDO, ISAE 3000)", "last business day of the month after the quarter: "
     "31 Oct 2025, 30 Jan 2026, 1 May 2026, 31 Jul 2026, 30 Oct 2026; next due about 29 Jan 2027"),
    ("USDC", "Circle", "monthly reserve attestation (Deloitte); weekly reserve composition", "monthly, about a month after "
     "month-end"),
    ("USD1", "World Liberty Financial / BitGo", "monthly reserve attestation PDF", "monthly; dates and times from fetch-usd1"),
    ("FDUSD", "First Digital", "monthly attestation", "monthly; an extra report on 2 Apr 2025 under public pressure"),
    ("RLUSD", "Ripple", "monthly attestation", "monthly"),
    ("USDe", "Ethena", "custodian attestations and proof of reserves", "weekly"),
]
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
          "November", "December"]
USD1_URL = "https://landing.bitgo.com/rs/552-OGK-141/images/USD1_Reserve_Attestation_Report_{m}_{y}{sp}.pdf?version=0"
LADDER_BP = 13.0


# ── USD1 publication times ─────────────────────────────────────────────────────────────────────────────────────
def pdf_dates(body: bytes) -> dict:
    """The PDF's own creation / modification time, from the Info dictionary or the XMP packet (when not compressed)."""
    out = {}
    for key, pat in (("created", rb"/CreationDate\s*\(D:(\d{14})"), ("modified", rb"/ModDate\s*\(D:(\d{14})")):
        m = re.search(pat, body)
        if m:
            out[key] = dt.datetime.strptime(m.group(1).decode(), "%Y%m%d%H%M%S").isoformat(sep=" ")
    if "created" not in out:
        m = re.search(rb"<xmp:CreateDate>([0-9T:\-+.Z]+)</xmp:CreateDate>", body)
        if m:
            out["created"] = m.group(1).decode()
    return out


def http_time(s: str | None) -> str:
    """A server's Last-Modified as 'YYYY-MM-DD HH:MM'. The standard form ('Mon, 04 Aug 2025 11:20:05 GMT') is turned
    into UTC. BitGo's file host sends '2025-08-04 11:20:05' instead; that form names no zone and is kept as sent."""
    if not s:
        return ""
    s = s.strip()
    try:
        return parsedate_to_datetime(s).astimezone(dt.timezone.utc).strftime("%Y-%m-%d %H:%M")
    except (TypeError, ValueError, IndexError):
        pass
    try:
        t = dt.datetime.fromisoformat(s.replace("Z", "+00:00"))
        return (t.astimezone(dt.timezone.utc) if t.tzinfo else t).strftime("%Y-%m-%d %H:%M")
    except ValueError:
        return ""


def cmd_fetch_usd1(a) -> int:
    root = Path(a.root).expanduser() / "attest" / "usd1"
    root.mkdir(parents=True, exist_ok=True)
    rows = []
    d = dt.date(2025, 4, 1)
    while d <= dt.date.fromisoformat(a.to):
        got = None
        for sp in ("", "%20"):
            url = USD1_URL.format(m=MONTHS[d.month - 1], y=d.year, sp=sp)
            try:
                with urllib.request.urlopen(url, timeout=a.timeout) as r:
                    body, lm = r.read(), r.headers.get("Last-Modified")
                if body[:4] == b"%PDF":
                    got = (url, body, lm)
                    break
            except (urllib.error.URLError, TimeoutError, OSError):
                continue
        if got:
            url, body, lm = got
            (root / f"USD1_{d:%Y-%m}.pdf").write_bytes(body)
            try:
                pdd = pdf_dates(body)
            except ValueError:
                pdd = {}
            lm_t = http_time(lm)
            rows.append({"report month": f"{d:%Y-%m}", "server last-modified (UTC)": lm_t,
                         "server header as sent": lm or "",
                         "pdf created": pdd.get("created", ""), "pdf modified": pdd.get("modified", ""), "url": url})
            print(f"  {d:%Y-%m}: last-modified {lm_t or '?'} (sent as {lm!r}), pdf created {pdd.get('created', '?')}",
                  flush=True)
        else:
            print(f"  {d:%Y-%m}: not found", flush=True)
        d = (d.replace(day=28) + dt.timedelta(days=4)).replace(day=1)
    out = root.parent / "usd1_dates.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"{len(rows)} reports; dates in {out}")
    return 0


def usd1_events(root: Path) -> list[tuple[str, str, str]]:
    f = root / "attest" / "usd1_dates.csv"
    if not f.exists():
        return []
    D = pd.read_csv(f).fillna("")
    ev = []
    for _, r in D.iterrows():
        t = r["pdf created"] or r["server last-modified (UTC)"]
        if t and re.match(r"\d{4}-\d{2}-\d{2}", str(t)):
            ev.append(("USD1", str(t)[:10], "pdf created" if r["pdf created"] else "server time"))
    days = [e[1] for e in ev]
    shared = sorted({x for x in days if days.count(x) > 1})
    if shared:
        print(f"   USD1: several monthly reports carry the same date ({', '.join(shared)}): probably re-uploaded together, "
              f"so those dates may not be when the reports first appeared; each date counted once")
    seen, out = set(), []
    for e in ev:
        if e[1] not in seen:
            seen.add(e[1])
            out.append(e)
    return out


# ── the pairs, day by day ──────────────────────────────────────────────────────────────────────────────────────
def daily_table(df: pd.DataFrame, start: pd.Timestamp) -> pd.DataFrame:
    """Per UTC day: the largest |deviation| from the 7-day mean (bp), the day's high-low range (bp of the mean),
    minutes beyond 5 bp, and whether the deviation went past the ladder."""
    c = df["c"]
    mean = pd.Series(sl.rolling_mean(c, 7.0), index=df.index)
    dev = (c / mean - 1) * 1e4
    hi = (df["h"] / mean - 1) * 1e4
    lo = (df["l"] / mean - 1) * 1e4
    day = df.index.floor("D")
    T = pd.DataFrame({"maxdev": pd.concat([hi.abs(), lo.abs()], axis=1).max(axis=1).groupby(day).max(),
                      "range": (hi - lo).groupby(day).max().combine((hi.groupby(day).max() - lo.groupby(day).min()), max),
                      "beyond5": (dev.abs() > 5).groupby(day).sum()})
    T["past ladder"] = T["maxdev"] > LADDER_BP
    return T[T.index >= start].dropna()


def event_rank(T: pd.DataFrame, d: pd.Timestamp, col: str, span: int = 30, gap: int = 3) -> float | None:
    """Percentile of the larger of day d and d+1 among the same pair's days d-span..d+span outside +-gap."""
    win = T.loc[(T.index >= d) & (T.index <= d + pd.Timedelta(days=1)), col]
    if win.empty:
        return None
    v = win.max()
    base = T.loc[(T.index >= d - pd.Timedelta(days=span)) & (T.index <= d + pd.Timedelta(days=span))
                 & ((T.index < d - pd.Timedelta(days=gap)) | (T.index > d + pd.Timedelta(days=gap))), col]
    base = base.rolling(2).max().dropna()               # the same two-day window for the baseline
    if len(base) < 20:
        return None
    return 100 * float((base < v).mean() + 0.5 * (base == v).mean())


def cmd_run(a) -> int:
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.max_colwidth", 200)
    pd.set_option("display.float_format", lambda x: f"{x:,.2f}")
    root = Path(a.root).expanduser()
    start = pd.Timestamp(a.start)
    print("RESERVES  do stablecoin pairs move when reserve reports come out? Binance spot 1-minute data from "
          f"{a.start}; each publication's day and the day after (UTC) against the same pair's days within +-30 days "
          f"(+-3 left out).\n\nCALENDAR (what each issuer publishes and when)")
    print(pd.DataFrame(CALENDAR, columns=["coin", "issuer", "report", "when"]).to_string(index=False))
    events = EVENTS + usd1_events(root)
    print(f"\n   {len(events)} publications: " + ", ".join(f"{c} {d}" + ("*" if h == "memory" else "")
                                                     for c, d, h in events) + "   (* from memory, +-1 day)")
    tables = {}
    for sym in sorted({p for v in PAIRS_OF.values() for p in v}):
        df = sl.load_pair(root / "spot1m", sym, root / "cache")
        if df is not None and len(df) > 60 * 1440:
            tables[sym] = daily_table(df, start)
    rows = []
    for coin, d, how in events:
        for sym in PAIRS_OF.get(coin, []):
            T = tables.get(sym)
            if T is None:
                continue
            day = pd.Timestamp(d)
            r = {"coin": coin, "date": d, "known": how, "pair": sym}
            for col in ("maxdev", "range", "beyond5"):
                r[f"{col} pct"] = event_rank(T, day, col)
            w = T.loc[(T.index >= day) & (T.index <= day + pd.Timedelta(days=1))]
            r["maxdev bp"] = w["maxdev"].max() if len(w) else np.nan
            r["past ladder"] = bool(w["past ladder"].any()) if len(w) else False
            rows.append(r)
    E = pd.DataFrame(rows).dropna(subset=["maxdev pct"])
    print("\n1. each publication: where the publication day and the day after rank among the pair's nearby days "
          "(percentile; 50 = ordinary, 100 = the most extreme), the largest deviation in bp, past the 13 bp ladder?")
    print(E.to_string(index=False))
    print("\n2. pooled by coin: mean percentile (no effect = 50), share above the 90th percentile (no effect = 10%), and a "
          "permutation p-value (the same pairs, random days, 5,000 draws)")
    rng = np.random.default_rng(1)
    out = []
    for coin, g in E.groupby("coin"):
        for col in ("maxdev", "range", "beyond5"):
            obs = g[f"{col} pct"].mean()
            sims = []
            for _ in range(a.draws):
                vals = []
                for sym in g.pair:
                    T = tables[sym]
                    ok = T.index[(T.index > T.index[0] + pd.Timedelta(days=31)) & (T.index < T.index[-1] - pd.Timedelta(days=31))]
                    if len(ok):
                        vals.append(event_rank(T, ok[rng.integers(len(ok))], col) or 50.0)
                sims.append(np.mean(vals) if vals else 50.0)
            sims = np.array(sims)
            out.append({"coin": coin, "measure": col, "events x pairs": len(g), "mean pct": obs,
                        "above 90th %": 100 * (g[f"{col} pct"] > 90).mean(), "p (one-sided)": float((sims >= obs).mean())})
    print(pd.DataFrame(out).to_string(index=False))
    print("\n3. the other way round: each pair's 15 worst days since " + a.start + " by largest deviation, and the "
          "nearest publication of either coin in the pair within two days")
    ev_by = {}
    for coin, d, _ in events:
        ev_by.setdefault(coin, []).append(pd.Timestamp(d))
    for sym, T in tables.items():
        coins = [c for c, ps in PAIRS_OF.items() if sym in ps]
        top = T.sort_values("maxdev", ascending=False).head(15)
        marks = []
        for day in top.index:
            near = [f"{c} {e:%m-%d}" for c in coins for e in ev_by.get(c, []) if abs((day - e).days) <= 2]
            marks.append(", ".join(near))
        top = top.assign(publication=marks)
        hit = sum(bool(m) for m in marks)
        n_days = len(T)
        n_ev_days = sum(1 for c in coins for e in ev_by.get(c, []) if T.index[0] <= e <= T.index[-1]) * 5
        print(f"\n   {sym}: {hit} of the 15 worst days within two days of a publication (by chance about "
              f"{15 * min(1.0, n_ev_days / max(n_days, 1)):.1f})")
        print(top[["maxdev", "range", "beyond5", "past ladder", "publication"]].to_string())
    return 0


def cmd_selftest(a) -> int:
    oks = []
    body = b"%PDF-1.7 ... /CreationDate (D:20260814153000+00'00') /ModDate (D:20260815090000Z) ..."
    p = pdf_dates(body)
    oks.append((f"pdf dates read: {p}", p.get("created") == "2026-08-14 15:30:00" and p.get("modified") == "2026-08-15 09:00:00"))
    h = (http_time("Mon, 04 Aug 2025 11:20:05 GMT"), http_time("2025-08-04 11:20:05"), http_time("garbage"), http_time(None))
    oks.append((f"server times read in both forms (BitGo sends the second): {h}",
                h == ("2025-08-04 11:20", "2025-08-04 11:20", "", "")))
    idx = pd.date_range("2024-01-01", periods=120 * 1440, freq="min")
    rng = np.random.default_rng(0)
    c = 1 + rng.normal(0, 1e-5, len(idx))
    ev_day = pd.Timestamp("2024-03-15")
    m = (idx >= ev_day + pd.Timedelta(hours=14)) & (idx < ev_day + pd.Timedelta(hours=15))
    c[m] -= 0.0020
    df = pd.DataFrame({"o": c, "h": c + 2e-6, "l": c - 2e-6, "c": c}, index=idx)
    T = daily_table(df, pd.Timestamp("2024-01-08"))
    r_ev, r_quiet = event_rank(T, ev_day, "maxdev"), event_rank(T, pd.Timestamp("2024-02-15"), "maxdev")
    oks.append((f"a 20 bp hour on the event day ranks at the {r_ev:.0f}th percentile; a quiet day at the {r_quiet:.0f}th; "
                f"past the ladder: {bool(T.loc[ev_day, 'past ladder'])}", r_ev > 95 and r_quiet < 95 and T.loc[ev_day, "past ladder"]))
    for s_, ok in oks:
        print(f"  {'PASS' if ok else 'FAIL'}  {s_}")
    print("ALL PASS" if all(ok for _, ok in oks) else "SOME FAILED")
    return 0 if all(ok for _, ok in oks) else 1


def main() -> int:
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    cmds = {"fetch-usd1": cmd_fetch_usd1, "run": cmd_run, "selftest": cmd_selftest}
    for name in cmds:
        p = sub.add_parser(name)
        p.add_argument("--root", default="~/hma_data/stable")
        p.add_argument("--start", default="2024-01-01")
        p.add_argument("--to", default="2026-11-30")
        p.add_argument("--timeout", type=float, default=60.0)
        p.add_argument("--draws", type=int, default=5000)
    a = ap.parse_args()
    return cmds[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
