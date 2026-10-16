#!/usr/bin/env python3
"""
Cross-language test of the HMA -> SPARK contract.

  python tests/test_bridge.py            # builds bridge/spark_stub with $CXX (or g++), runs all checks

1. layout   Python publishes known signals into a ring file; the C++ reader
            (spark_stub --dump) decodes them; every field must match.
2. live     spark_stub runs as a separate process on the rings while Python
            publishes 3,000 signals with a live heartbeat; every signal must be
            answered exactly once, with the expected decision:
              normal -> ACCEPT_SHADOW, ttl 1 ns -> REJECT_TTL, tiny size -> REJECT_RISK
3. stale    publisher heartbeat older than 1 s -> REJECT_STALE
"""
from __future__ import annotations

import csv
import io
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from hma_console.bridge import ReportReader, SignalPublisher  # noqa: E402

FAIL = []


def check(cond, msg):
    print(("  ok    " if cond else "  FAIL  ") + msg)
    if not cond:
        FAIL.append(msg)


def build(tmp: Path) -> Path:
    exe = tmp / "spark_stub"
    cxx = os.environ.get("CXX") or shutil.which("g++") or shutil.which("c++")
    if not cxx:
        sys.exit("no C++ compiler found (set CXX)")
    r = subprocess.run([cxx, "-std=c++17", "-O2", "-Wall", "-Wextra", "-o", str(exe),
                        str(REPO / "bridge" / "spark_stub.cpp")], capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit("build failed:\n" + r.stderr)
    return exe


def sig(i, **kw):
    base = dict(t_market_ns=1_790_000_000_000_000_000 + i, ttl_ns=5_000_000_000, buy_venue="binance-futures",
                sell_venue="okex-swap", buy_px=77352.1 + i * 0.1, sell_px=77477.9 + i * 0.1, max_qty_btc=1.5,
                edge_bps=16.2, dev_bps=15.7 + i / 1000, theta_bps=15.0, norm_bps=0.5, fee_rt_bps=6.52,
                features={"hk_endo_sellA": 0.25 + i / 1e4, "w2_askA": 0.012}, replay=True, gate_passed=True)
    base.update(kw)
    return base


def test_layout(exe: Path, tmp: Path):
    print("1. layout: Python writer -> C++ reader")
    ring = tmp / "layout_signals"
    pub = SignalPublisher(ring, capacity=64, mode="replay")
    sent = [sig(i) for i in range(10)]
    for s in sent:
        pub.publish(**s)
    pub.heartbeat()
    r = subprocess.run([str(exe), "--dump", str(ring)], capture_output=True, text=True)
    rows = list(csv.DictReader(io.StringIO(r.stdout)))
    check(len(rows) == 10, f"C++ decoded {len(rows)}/10 signals")
    ok = True
    for i, (row, s) in enumerate(zip(rows, sent)):
        ok &= int(row["signal_id"]) == i
        ok &= int(row["t_market_ns"]) == s["t_market_ns"]
        ok &= int(row["ttl_ns"]) == s["ttl_ns"]
        ok &= row["buy"] == "BIN" and row["sell"] == "OKX"
        ok &= int(row["flags"]) == 1 | 2 | 4
        for k_csv, k_py in (("buy_px", "buy_px"), ("sell_px", "sell_px"), ("max_qty_btc", "max_qty_btc"),
                            ("edge_bps", "edge_bps"), ("dev_bps", "dev_bps"), ("theta_bps", "theta_bps"),
                            ("norm_bps", "norm_bps"), ("fee_rt_bps", "fee_rt_bps")):
            ok &= math.isclose(float(row[k_csv]), s[k_py], rel_tol=1e-9)
        ok &= row["symbol"] == "BTC"
        ok &= math.isclose(float(row["f0"]), struct.unpack("f", struct.pack("f", s["features"]["hk_endo_sellA"]))[0],
                           rel_tol=1e-6)
        ok &= math.isclose(float(row["f5"]), 0.012, rel_tol=1e-6)
    check(ok, "every field identical across languages (ids, times, venues, flags, prices, features)")
    pub.close()


def test_live(exe: Path, tmp: Path):
    print("2. live: two processes, 3,000 signals")
    sig_path, rep_path = tmp / "hma_signals_v1", tmp / "hma_spark_reports_v1"
    pub = SignalPublisher(sig_path, capacity=4096, mode="replay")
    pub.heartbeat()
    stub = subprocess.Popen([str(exe), "--signals", str(sig_path), "--reports", str(rep_path),
                             "--quiet", "--run-s", "120", "--min-btc", "0.01"],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    t0 = time.time()
    while not rep_path.exists() and time.time() - t0 < 5:
        time.sleep(0.05)
    expect = {}
    for i in range(3000):
        if i % 10 == 3:
            kw, want = dict(ttl_ns=1), "REJECT_TTL"
        elif i % 10 == 7:
            kw, want = dict(max_qty_btc=0.001), "REJECT_RISK"
        else:
            kw, want = {}, "ACCEPT_SHADOW"
        sid = pub.publish(**sig(i, **kw))
        expect[sid] = want
        if i % 100 == 0:
            pub.heartbeat()
            time.sleep(0.001)
    pub.heartbeat()
    rr = ReportReader(rep_path)
    got = {}
    t0 = time.time()
    while len(got) < len(expect) and time.time() - t0 < 60:     # generous: slow / loaded machines
        for r in rr.poll():
            got.setdefault(r["signal_id"], []).append(r["decision"])
        time.sleep(0.02)
    stub.send_signal(2)
    out, _ = stub.communicate(timeout=10)
    check(len(got) == len(expect), f"answered {len(got)}/{len(expect)} signals")
    check(all(len(v) == 1 for v in got.values()), "each signal answered exactly once")
    wrong = [(k, expect[k], v[0]) for k, v in got.items() if v[0] != expect[k]]
    check(not wrong, f"decisions as expected ({len(wrong)} mismatches{'' if not wrong else ': ' + str(wrong[:3])})")
    last = [l for l in out.splitlines() if l.startswith("[spark_stub] done")]
    print("        " + (last[0] if last else out.strip()[-200:]))
    check(bool(last) and "dropped 0 torn 0" in last[0], "no dropped or torn reads")
    pub.close()


def test_stale(exe: Path, tmp: Path):
    print("3. stale: dead publisher heartbeat")
    sig_path, rep_path = tmp / "stale_signals", tmp / "stale_reports"
    pub = SignalPublisher(sig_path, capacity=64, mode="replay")
    for i in range(5):                                                      # published, then the
        pub.publish(**sig(i))                                               # publisher "dies":
    pub.m.i64[4] = time.time_ns() - 5_000_000_000                          # heartbeat 5 s old
    stub = subprocess.Popen([str(exe), "--signals", str(sig_path), "--reports", str(rep_path),
                             "--quiet", "--run-s", "3", "--from-start"], stdout=subprocess.PIPE, text=True)
    t0 = time.time()
    while not rep_path.exists() and time.time() - t0 < 5:
        time.sleep(0.05)
    rr = ReportReader(rep_path)
    got = []
    t0 = time.time()
    while len(got) < 5 and time.time() - t0 < 5:
        got += rr.poll()
        time.sleep(0.02)
    stub.wait(timeout=10)
    check(len(got) == 5 and all(r["decision"] == "REJECT_STALE" for r in got),
          f"all signals rejected as STALE ({[r['decision'] for r in got]})")
    pub.close()


def main():
    tmp = Path(tempfile.mkdtemp(prefix="hma_bridge_"))
    try:
        exe = build(tmp)
        test_layout(exe, tmp)
        test_live(exe, tmp)
        test_stale(exe, tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("\nBRIDGE OK" if not FAIL else f"\nBRIDGE FAILED ({len(FAIL)} checks)")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
