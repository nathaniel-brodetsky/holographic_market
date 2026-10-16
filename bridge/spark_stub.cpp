// spark_stub.cpp -- reference SPARK-side consumer of the HMA signal contract.
//
// Stands in for SPARK until BTS wires the real reader in: it reads HMA
// signals through hma_signal.h exactly as SPARK would, applies the contract's
// fail-safe rules (heartbeat, TTL, version) plus a toy pre-trade risk check,
// and answers every signal on the report ring. Nothing is ever sent to an
// exchange.
//
//   build:  g++ -std=c++17 -O2 -Wall -Wextra -o spark_stub spark_stub.cpp
//   run:    ./spark_stub                         # waits for /dev/shm/hma_signals_v1
//           ./spark_stub --max-btc 0.5 --run-s 600
//           ./spark_stub --dump ring_file.bin    # decode a ring to CSV and exit
//
#include "hma_signal.h"

#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>

using namespace hma;

static volatile std::sig_atomic_t g_stop = 0;
static void on_sig(int) { g_stop = 1; }

struct Config {
    std::string signals = "/dev/shm/hma_signals_v1";
    std::string reports = "/dev/shm/hma_spark_reports_v1";
    double max_btc = 1.0;      // toy risk: clip size cap
    double min_btc = 0.001;    // toy risk: below this the trade is not worth it
    int64_t stale_ns = 1'000'000'000;
    double run_s = 0;          // 0 = until Ctrl+C
    bool from_start = false;
    bool quiet = false;
    std::string dump;
};

static void usage() {
    std::puts("spark_stub [--signals PATH] [--reports PATH] [--max-btc X] [--min-btc X]\n"
              "           [--stale-ms N] [--run-s N] [--from-start] [--quiet] [--dump RINGFILE]");
}

static int dump(const std::string& path) {
    SignalRing ring;
    if (!ring.open(path, false, kSignalMagic)) {
        std::fprintf(stderr, "cannot open signal ring %s\n", path.c_str());
        return 2;
    }
    SignalReader rd(ring);
    rd.rewind();
    HmaSignalV1 s{};
    std::printf("signal_id,t_market_ns,t_publish_ns,ttl_ns,buy,sell,flags,buy_px,sell_px,max_qty_btc,"
                "edge_bps,dev_bps,theta_bps,norm_bps,fee_rt_bps,symbol,f0,f5\n");
    while (rd.next(s)) {
        char sym[17] = {0};
        std::memcpy(sym, s.symbol, 16);
        std::printf("%llu,%lld,%lld,%lld,%s,%s,%u,%.10g,%.10g,%.10g,%.10g,%.10g,%.10g,%.10g,%.10g,%s,%.7g,%.7g\n",
                    (unsigned long long)s.signal_id, (long long)s.t_market_ns, (long long)s.t_publish_ns,
                    (long long)s.ttl_ns, venue_name(s.buy_venue), venue_name(s.sell_venue), s.flags,
                    s.buy_limit_px, s.sell_limit_px, s.max_qty_btc, s.edge_bps, s.dev_bps, s.theta_bps,
                    s.norm_bps, s.fee_rt_bps, sym, double(s.features[0]), double(s.features[5]));
    }
    std::fprintf(stderr, "dropped=%llu torn=%llu\n", (unsigned long long)rd.dropped(),
                 (unsigned long long)rd.torn());
    return 0;
}

int main(int argc, char** argv) {
    Config c;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto val = [&](void) -> std::string {
            if (i + 1 >= argc) { usage(); std::exit(1); }
            return argv[++i];
        };
        if (a == "--signals") c.signals = val();
        else if (a == "--reports") c.reports = val();
        else if (a == "--max-btc") c.max_btc = std::atof(val().c_str());
        else if (a == "--min-btc") c.min_btc = std::atof(val().c_str());
        else if (a == "--stale-ms") c.stale_ns = int64_t(std::atof(val().c_str()) * 1e6);
        else if (a == "--run-s") c.run_s = std::atof(val().c_str());
        else if (a == "--from-start") c.from_start = true;
        else if (a == "--quiet") c.quiet = true;
        else if (a == "--dump") c.dump = val();
        else { usage(); return a == "-h" || a == "--help" ? 0 : 1; }
    }
    if (!c.dump.empty()) return dump(c.dump);

    std::signal(SIGINT, on_sig);
    std::signal(SIGTERM, on_sig);

    SignalRing sig;
    std::printf("[spark_stub] waiting for HMA signal ring %s ...\n", c.signals.c_str());
    std::fflush(stdout);
    while (!g_stop && !sig.open(c.signals, false, kSignalMagic))
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
    if (g_stop) return 0;
    ReportRing rep;
    if (!rep.open(c.reports, true, kReportMagic, 4096, sig.hdr()->mode)) {
        std::fprintf(stderr, "cannot create report ring %s\n", c.reports.c_str());
        return 2;
    }
    std::printf("[spark_stub] connected (mode %u, capacity %u). SHADOW: nothing is sent.\n",
                sig.hdr()->mode, sig.hdr()->capacity);
    std::fflush(stdout);

    SignalReader rd(sig);
    if (c.from_start) rd.rewind();
    uint64_t n[8] = {0};
    int64_t lat_sum = 0, lat_max = 0;
    uint64_t lat_n = 0;
    const int64_t t_start = now_ns();
    HmaSignalV1 s{};
    while (!g_stop) {
        if (c.run_s > 0 && now_ns() - t_start > int64_t(c.run_s * 1e9)) break;
        rep.heartbeat();
        bool any = false;
        while (rd.next(s)) {
            any = true;
            SparkReportV1 r{};
            r.signal_id = s.signal_id;
            r.t_received_ns = now_ns();
            const int64_t hb_age = r.t_received_ns - sig.heartbeat_ns();
            if (hb_age > c.stale_ns) {
                r.decision = DEC_REJECT_STALE;
            } else if (s.ttl_ns > 0 && r.t_received_ns > s.t_publish_ns + s.ttl_ns) {
                r.decision = DEC_REJECT_TTL;
            } else {
                double q = std::isfinite(s.max_qty_btc) ? std::fmin(s.max_qty_btc, c.max_btc) : 0.0;
                if (q < c.min_btc) {
                    r.decision = DEC_REJECT_RISK;
                    r.reason_code = 1;            // size below minimum
                } else if (!(s.sell_limit_px > s.buy_limit_px)) {
                    r.decision = DEC_REJECT_RISK;
                    r.reason_code = 2;            // prices do not cross
                } else {
                    r.decision = DEC_ACCEPT_SHADOW;
                    r.qty_btc = q;
                }
            }
            r.t_decided_ns = now_ns();
            const int64_t lat = r.t_received_ns - s.t_publish_ns;
            lat_sum += lat; lat_max = lat > lat_max ? lat : lat_max; ++lat_n;
            rep.publish(r);
            ++n[r.decision < 8 ? r.decision : 0];
            if (!c.quiet) {
                std::printf("#%llu %s>%s edge %+.1f bp dev %+.1f  max %.3f BTC  -> %s%s  (seen %.0f us after publish)\n",
                            (unsigned long long)s.signal_id, venue_name(s.buy_venue), venue_name(s.sell_venue),
                            s.edge_bps, s.dev_bps, s.max_qty_btc, decision_name(r.decision),
                            r.decision == DEC_ACCEPT_SHADOW ? "" : "", double(lat) / 1e3);
                std::fflush(stdout);
            }
        }
        if (!any) std::this_thread::sleep_for(std::chrono::microseconds(200));  // production: spin / busy-poll
    }
    rep.hdr()->writer_state = 2;
    std::printf("[spark_stub] done: accept %llu, stale %llu, ttl %llu, risk %llu | dropped %llu torn %llu | "
                "publish->seen mean %.0f us max %.0f us\n",
                (unsigned long long)n[DEC_ACCEPT_SHADOW], (unsigned long long)n[DEC_REJECT_STALE],
                (unsigned long long)n[DEC_REJECT_TTL], (unsigned long long)n[DEC_REJECT_RISK],
                (unsigned long long)rd.dropped(), (unsigned long long)rd.torn(),
                lat_n ? double(lat_sum) / lat_n / 1e3 : 0.0, double(lat_max) / 1e3);
    return 0;
}
