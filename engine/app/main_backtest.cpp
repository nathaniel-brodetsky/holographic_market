#include <core/memory_arena.hpp>
#include <core/lockfree_ring_buffer.hpp>
#include <core/lob_core.hpp>
#include <math/cuda_pipeline.cuh>
#include <net/csv_replay.hpp>
#include <net/signal_router.hpp>
#include <net/symbols.hpp>
#include <app/markout_tracker.hpp>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <span>
#include <string>
#include <string_view>
#include <vector>

using namespace holo;

struct CliArgs {
    std::string   csv_path;
    ReplayMode    mode{ReplayMode::Fastest};
    std::uint32_t throttle_rate{100'000U};
    int           gpu_device{0};
    std::size_t   arena_mb{512U};
    std::string   out_dir{"../data"};
};

static void print_usage() {
    std::puts(
        "Usage: backtest <lob_data.csv> [options]\n"
        "  --mode <fastest|realtime|throttled>  replay mode (default: fastest)\n"
        "  --throttle-rate <N>                   msgs/sec, only used with --mode throttled (default: 100000)\n"
        "  --gpu-device <N>                      CUDA device index (default: 0)\n"
        "  --arena-mb <N>                         memory arena size in MB (default: 512)\n"
        "  --out-dir <path>                       where advanced_metrics.csv is written (default: ../data)");
}

// Was previously ignoring argc entirely and hardcoding argv[1] as the only
// input — CliArgs had mode/throttle_rate/gpu_device/arena_mb fields that
// were never actually settable from the command line, always silently
// using their struct defaults. See holographic_market_AUDIT.md §10.6.
static CliArgs parse_args(int argc, char **argv) {
    CliArgs a;
    a.csv_path = argv[1];
    for (int i = 2; i < argc; ++i) {
        const std::string_view arg = argv[i];
        const bool has_value = (i + 1 < argc);
        if (arg == "--mode" && has_value) {
            const std::string_view v = argv[++i];
            if (v == "fastest") a.mode = ReplayMode::Fastest;
            else if (v == "realtime") a.mode = ReplayMode::Realtime;
            else if (v == "throttled") a.mode = ReplayMode::Throttled;
            else { std::fprintf(stderr, "[ERROR] unknown --mode \"%.*s\"\n",
                                 static_cast<int>(v.size()), v.data()); print_usage(); std::exit(1); }
        } else if (arg == "--throttle-rate" && has_value) {
            a.throttle_rate = static_cast<std::uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (arg == "--gpu-device" && has_value) {
            a.gpu_device = std::atoi(argv[++i]);
        } else if (arg == "--arena-mb" && has_value) {
            a.arena_mb = static_cast<std::size_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (arg == "--out-dir" && has_value) {
            a.out_dir = argv[++i];
        } else if (arg == "--help" || arg == "-h") {
            print_usage(); std::exit(0);
        } else {
            std::fprintf(stderr, "[ERROR] unrecognized argument \"%.*s\"\n",
                         static_cast<int>(arg.size()), arg.data());
            print_usage(); std::exit(1);
        }
    }
    return a;
}

struct TickRecord {
    std::uint64_t timestamp_ns;
    double        pnl;
    double        cumulative_pnl;
    float         yang_mills_action;
    float         max_curl;
    float         floer_asd_residual;
    int           betti_1;
    float         spread_bps;
};

// Effective k_alpha for the EWMA baseline. Reads HOLO_K_ALPHA once (cached in
// a function-local static), falls back to 0.02 if unset/unparseable.
static double active_k_alpha() noexcept {
    static const double v = [] {
        if (const char *env = std::getenv("HOLO_K_ALPHA")) {
            try { return std::stod(env); } catch (...) { /* fall through */ }
        }
        return 0.02;
    }();
    return v;
}

struct EwmaPair {
    double mu{0.0};
    double m2{1e-8};
    bool   warm{false};
    static constexpr double k_min_sigma     = 1e-5;
    static constexpr float  k_max_gross_bps = 5.0F;

    double update(double log_ratio) noexcept {
        if (!warm) { mu = log_ratio; m2 = 1e-8; warm = true; return 0.0; }
        const double alpha = active_k_alpha();
        const double diff = log_ratio - mu;
        mu += alpha * diff;
        m2  = (1.0 - alpha) * m2 + alpha * diff * diff;
        const double sigma = std::sqrt(std::max(m2, k_min_sigma * k_min_sigma));
        return (log_ratio - mu) / sigma;
    }

    float sigma_bps() const noexcept {
        return static_cast<float>(std::sqrt(std::max(m2, EwmaPair::k_min_sigma
                                                       * EwmaPair::k_min_sigma)) * 1e4);
    }
};

struct PnlTracker {
    std::vector<double>     equity_curve{0.0};
    std::vector<TickRecord> ticks;
    double                  current_pnl{0.0};
    double                  sum_ret{0.0};
    double                  sum_ret2{0.0};
    std::uint64_t           n{0U};
    std::uint64_t           wins{0U};
    std::uint64_t           filtered{0U};
    std::uint64_t           prev_signal_ts_ns{0U};

    // [DIAG] Funnel counters added during the 2026-09-06 debugging session
    // to trace exactly where signals die between GPU generation and
    // executed trade. record()'s three early returns previously exited
    // silently with no counter at all, so "Filtered: 0" in print_report()
    // could mean either "the cost filter never rejected anything" or "we
    // never even reached the cost filter" -- those are very different
    // diagnoses and were previously indistinguishable from the printed
    // report alone.
    std::uint64_t           rejected_mid_invalid{0U};
    std::uint64_t           rejected_index_oob{0U};
    std::uint64_t           rejected_not_warm{0U};

    // Sized as k_feed_n_instruments^2 (a full pairwise matrix), not a bare
    // "16" — previously this, the bounds check below, and the LobSoA/
    // SignalRouter construction in main() each hardcoded "4" independently;
    // adding a 5th instrument meant updating all of them by hand, and
    // missing one would silently out-of-bounds or drop signals instead of
    // failing loudly. See holographic_market_AUDIT.md §10.5.
    EwmaPair baselines[holo::net::k_feed_n_instruments * holo::net::k_feed_n_instruments]{};

    // Returns the trade direction (+1/-1) if the signal was executed, 0.0F
    // otherwise, so the caller can hand executed signals to MarkoutTracker.
    float record(
        const RoutedEdge               &edge,
        float                           mid_src,
        float                           mid_dst,
        float                           spread_price,
        const holo::cuda::SignalRecord  &sig) noexcept
    {
        if (mid_src <= 0.0F || mid_dst <= 0.0F) { ++rejected_mid_invalid; return 0.0F; }

        const std::size_t src = static_cast<std::size_t>(edge.src_instrument);
        const std::size_t dst = static_cast<std::size_t>(edge.dst_instrument);
        if (src >= holo::net::k_feed_n_instruments || dst >= holo::net::k_feed_n_instruments) { ++rejected_index_oob; return 0.0F; }

        const double log_ratio = std::log(static_cast<double>(mid_dst)
                                        / static_cast<double>(mid_src));
        EwmaPair &bl = baselines[src * holo::net::k_feed_n_instruments + dst];
        const double z_score = bl.update(log_ratio);

        if (!bl.warm) { ++rejected_not_warm; return 0.0F; }

        const float signal_strength = std::tanh(edge.harmonic_flow);
        const float sigma_bps   = bl.sigma_bps();
        const float z_f         = static_cast<float>(z_score);
        const float direction   = -std::copysign(1.0F, z_f) * std::copysign(1.0F, signal_strength);
        const float gross_ret   = std::min(
            std::abs(signal_strength) * std::abs(z_f) * sigma_bps,
            EwmaPair::k_max_gross_bps);

        const float spread_bps = (spread_price / mid_src) * 1e4F;

        if (gross_ret <= spread_bps || std::abs(z_f) < 0.5F) {
            ++filtered; return 0.0F;
        }

        const float net_ret = direction * (gross_ret - spread_bps);

        sum_ret  += net_ret;
        sum_ret2 += static_cast<double>(net_ret) * net_ret;
        ++n;
        if (net_ret > 0.0F) ++wins;
        current_pnl += net_ret;
        equity_curve.push_back(current_pnl);

        ticks.push_back(TickRecord{
            .timestamp_ns       = sig.timestamp_ns,
            .pnl                = net_ret,
            .cumulative_pnl     = current_pnl,
            .yang_mills_action  = sig.yang_mills_action,
            .max_curl           = sig.max_curl,
            .floer_asd_residual = sig.floer_asd_residual,
            .betti_1            = sig.floer_HF1,
            .spread_bps         = spread_bps,
        });
        prev_signal_ts_ns = sig.timestamp_ns;
        return direction;
    }

    void print_report(double elapsed_s) const noexcept {
        std::puts("\n══════════════════════════════════════════════");
        // NOTE: these figures score the signal formula at the signal instant
        // (no future price is involved). They are NOT trading performance --
        // see the MARK-OUT REPORT below for forward-price, cost-inclusive
        // results. Kept for continuity with earlier runs.
        std::puts("  FORMULA SCORE (signal-time formula, NOT trading PnL)");
        std::puts("══════════════════════════════════════════════");
        if (n == 0U) {
            std::printf("  No signals passed filter. Filtered: %llu\n",
                        static_cast<unsigned long long>(filtered));
            return;
        }
        const double mean   = sum_ret / static_cast<double>(n);
        const double var    = (sum_ret2 / static_cast<double>(n)) - (mean * mean);
        const double stdv   = (var > 0.0) ? std::sqrt(var) : 1.0;
        const double sharpe = mean / stdv;
        const double wr     = static_cast<double>(wins) / static_cast<double>(n) * 100.0;

        std::printf("  Signals executed : %llu\n",  static_cast<unsigned long long>(n));
        std::printf("  Filtered (cost)  : %llu\n",  static_cast<unsigned long long>(filtered));
        std::printf("  Win Rate         : %.1f%%\n", wr);
        std::printf("  Mean net(bps)    : %.4f\n",   mean);
        std::printf("  Std dev  (bps)   : %.4f\n",   stdv);
        std::printf("  Sharpe (per-sig) : %.4f\n",   sharpe);
        std::printf("  Terminal PnL     : %.2f bps\n", current_pnl);
        std::printf("  Elapsed          : %.2f s\n",   elapsed_s);
        std::puts("══════════════════════════════════════════════\n");
    }

    void flush_csv(const std::string &dir) const {
        std::filesystem::create_directories(dir);
        std::ofstream f(dir + "/advanced_metrics.csv", std::ios::trunc);
        if (!f) { std::fputs("[ERROR] Cannot open advanced_metrics.csv\n", stderr); return; }
        f << "timestamp_ns,pnl,cumulative_pnl,yang_mills_action,"
             "max_curl,floer_asd_residual,betti_1,spread_bps\n";
        for (const auto &t : ticks) {
            f << t.timestamp_ns       << ','
              << t.pnl                << ','
              << t.cumulative_pnl     << ','
              << t.yang_mills_action  << ','
              << t.max_curl           << ','
              << t.floer_asd_residual << ','
              << t.betti_1            << ','
              << t.spread_bps         << '\n';
        }
        std::printf("  [SUCCESS] advanced_metrics.csv saved (%zu ticks)\n", ticks.size());
    }
};

int main(int argc, char **argv) {
    if (argc < 2) { print_usage(); return 1; }

    const CliArgs cli = parse_args(argc, argv);
    std::fprintf(stderr, "[CONFIG] HOLO_K_ALPHA effective = %.6f%s\n",
                 active_k_alpha(),
                 std::getenv("HOLO_K_ALPHA") ? " (from env)" : " (default)");
    MemoryArena   arena{cli.arena_mb * 1024UL * 1024UL};

    LobSoA lob_soa{arena, holo::net::k_feed_n_instruments, 1U};
    DynamicSpscRingBuffer<LobUpdate> ring{arena, 8'388'608U};
    CsvReplayHandler replay{ring, cli.csv_path,
                            ReplayConfig{cli.mode, cli.throttle_rate, 500U}};
    holo::cuda::CudaPipeline gpu_pipeline{lob_soa, arena, cli.gpu_device};

    SignalRouter             router{holo::net::k_feed_n_instruments};
    PnlTracker               pnl;
    MarkoutTracker           markout{MarkoutTracker::config_from_env()};
    std::uint64_t            now_ns = 0U;   // replay clock = last applied update
    {
        const auto &mc = markout.config();
        std::fprintf(stderr, "[CONFIG] markout horizons(ms) =");
        for (auto h : mc.horizons_ns) std::fprintf(stderr, " %.0f", static_cast<double>(h) / 1e6);
        std::fprintf(stderr, " | entry delay = %.0f ms | fee = %.2f bps/fill\n",
                     static_cast<double>(mc.entry_delay_ns) / 1e6, mc.fee_bps_per_fill);
    }
    SignalRouter::TopKBuffer top_edges{};

    const auto t_start = std::chrono::steady_clock::now();
    replay.start();
    std::puts("[backtest] Processing...");

    // Deterministic single-consumer loop: the CSV replay thread (inside
    // CsvReplayHandler) is the only producer feeding the ring buffer, and
    // this loop is the only consumer. Every 2048th applied LOB update
    // triggers exactly one gpu_pipeline.run_once() call, in file order,
    // regardless of how fast/slow the GPU happens to run on this particular
    // execution. This removes the previous two-thread race where a slow
    // GPU pass (e.g. under compute-sanitizer, or just system jitter) caused
    // whole batches of market updates to be silently skipped, making the
    // backtest's signal count and win rate non-reproducible run to run.
    // Configurable via HOLO_GPU_BATCH (default 2048, the original hardcoded
    // value) instead of a compile-time constant -- lets a batch-size sweep
    // run without a recompile per value. Larger batches amortize the GPU
    // pipeline's fixed per-call overhead over more raw rows (faster), at
    // the direct cost of sampling the order-book graph less often (the
    // strategy sees fewer, coarser snapshots of the market) -- this is a
    // real methodology tradeoff, not a free speedup; see the batch-size
    // sweep comparison chart for how much it actually costs in Sharpe/PnL.
    const std::uint64_t k_gpu_batch = [] {
        if (const char* env = std::getenv("HOLO_GPU_BATCH")) {
            const auto v = std::strtoull(env, nullptr, 10);
            if (v > 0ULL) return v;
        }
        return 2048ULL;
    }();

    std::uint64_t local_count = 0U;
    LobUpdate     u{};

    // [DIAG] Funnel counters for the two decision points that live in this
    // lambda (yang_mills_action early-out, and whether the router actually
    // produced any routable edges) -- see PnlTracker's rejected_* counters
    // above for the three decision points inside record() itself. Together
    // these six numbers span the entire path from "GPU produced a signal"
    // to "trade executed", so a run that ends with zero executed trades
    // can be localized to one specific stage instead of guessed at.
    std::uint64_t diag_above_threshold = 0U;
    std::uint64_t diag_topo_ok         = 0U;
    std::uint64_t diag_routed_total    = 0U;

    const auto process_signal = [&]() {
        gpu_pipeline.run_once();

        // FIX (2026-09-06, post Finding-1-step-4/N regression): this
        // replay loop has no wall-clock gap between run_once() and the
        // last_signal()/last_topology() reads below -- ReplayMode::Fastest
        // drives iterations back-to-back as fast as the ring buffer will
        // allow. record_signal() (called inside run_once()) publishes
        // asynchronously via a GPU callback now; without waiting for it
        // here, last_signal()/last_topology() would read the PREVIOUS
        // tick's data paired with THIS tick's (always-synchronous)
        // LobSoA mid-price/spread reads, on nearly every iteration.
        // Caught via a ~52% Terminal PnL regression with near-identical
        // funnel counts -- see wait_for_pending_signal()'s comment
        // (cuda_pipeline.cuh) for the full explanation. main_live.cpp
        // does NOT need this call: its drain loop polls with a real 2ms
        // sleep between checks, which is ample time for the callback
        // (low single-digit microseconds) to complete before the next
        // read in practice.
        gpu_pipeline.wait_for_pending_signal();

        const auto sig = gpu_pipeline.last_signal();

        // FIX (2026-09-06): this used to be `> 1e-4F`, a second,
        // independent threshold on yang_mills_action duplicated from
        // SignalRouter's own gate (previously a shared active_threshold()
        // default of 10.0f -- three orders of magnitude off the observed
        // signal scale, which is why this pipeline routed zero edges on
        // every tick until instrumented and traced). Real gating on
        // yang_mills_action now lives solely in
        // SignalRouter::active_ym_threshold() (see signal_router.hpp) so
        // there is exactly one source of truth for this value. This is
        // now just a cheap `> 0` early-out to skip touching topology at
        // all when the GPU pipeline found no active loops this tick.
        if (sig.yang_mills_action > 0.0F) {
            ++diag_above_threshold;
            const auto topo = gpu_pipeline.last_topology();

            if (topo.n_edges > 0 && topo.harmonic_flow != nullptr) {
                ++diag_topo_ok;
                const std::size_t n_routed = router.route(
                    sig,
                    std::span<const float>{topo.harmonic_flow, static_cast<std::size_t>(topo.n_edges)},
                    std::span<const int>{topo.edge_src,        static_cast<std::size_t>(topo.n_edges)},
                    std::span<const int>{topo.edge_dst,        static_cast<std::size_t>(topo.n_edges)},
                    top_edges);
                diag_routed_total += n_routed;

                for (std::size_t r = 0U; r < n_routed; ++r) {
                    const auto &re = top_edges[r];
                    const float dir = pnl.record(
                        re,
                        lob_soa.mid_price(re.src_instrument),
                        lob_soa.mid_price(re.dst_instrument),
                        lob_soa.spread(re.src_instrument),
                        sig);
                    markout.open(static_cast<int>(re.src_instrument),
                                 static_cast<int>(re.dst_instrument), dir, now_ns);
                }
            }
        }
    };

    while (!replay.finished() || !ring.empty()) {
        if (ring.try_pop(u)) {
            lob_soa.apply(u);
            now_ns = u.timestamp_ns;
            markout.on_update(lob_soa, now_ns);
            ++local_count;
            if (local_count % k_gpu_batch == 0U)
                process_signal();
        } else {
            __builtin_ia32_pause();
        }
    }

    // Flush the trailing partial batch (< k_gpu_batch updates) instead of
    // silently dropping it, so the very end of the file is still analyzed.
    if (local_count % k_gpu_batch != 0U)
        process_signal();

    const double elapsed =
        std::chrono::duration<double>(
            std::chrono::steady_clock::now() - t_start).count();

    pnl.print_report(elapsed);
    markout.print_report();
    const auto &rm = replay.metrics();
    std::printf("  Rows read        : %llu\n", static_cast<unsigned long long>(rm.rows_read.load()));
    std::printf("  Updates dropped  : %llu\n", static_cast<unsigned long long>(rm.updates_dropped.load()));
    std::printf("  Push wait (diag) : %.2f s (producer time spent blocked on a full ring)\n",
                 static_cast<double>(rm.push_wait_ns.load()) / 1e9);

    const auto &gpu_m    = gpu_pipeline.metrics();
    const auto &router_m = router.metrics();
    std::printf("  [DIAG] GPU calls total       : %llu\n",
                static_cast<unsigned long long>(local_count / k_gpu_batch));
    std::printf("  [DIAG] Zero-edge ticks total : %llu\n",
                static_cast<unsigned long long>(gpu_pipeline.zero_edge_ticks_total()));
    std::printf("  [DIAG] Zero-edge streak max  : %llu\n",
                static_cast<unsigned long long>(gpu_pipeline.zero_edge_streak_max()));
    std::printf("  [DIAG] Arbitrage signals     : %llu\n",
                static_cast<unsigned long long>(gpu_m.n_arbitrage_signals.load()));
    std::printf("  [DIAG] Last YM action        : %.8f\n",
                static_cast<double>(gpu_m.last_ym_action.load()));
    std::printf("  [DIAG] Last harmonic dims    : %d\n",
                gpu_m.last_harmonic_dims.load());
    std::printf("  [DIAG] Above zero YM action  : %llu / %llu\n",
                static_cast<unsigned long long>(diag_above_threshold),
                static_cast<unsigned long long>(local_count / k_gpu_batch));
    std::printf("  [DIAG] Topo OK (routable)    : %llu\n",
                static_cast<unsigned long long>(diag_topo_ok));
    std::printf("  [DIAG] Routed edges total    : %llu\n",
                static_cast<unsigned long long>(diag_routed_total));
    std::printf("  [DIAG] Router suppressed     : %llu / %llu\n",
                static_cast<unsigned long long>(router_m.signals_suppressed.load()),
                static_cast<unsigned long long>(router_m.signals_processed.load()));
    std::printf("  [DIAG] Rejected mid invalid  : %llu\n",
                static_cast<unsigned long long>(pnl.rejected_mid_invalid));
    std::printf("  [DIAG] Rejected index OOB    : %llu\n",
                static_cast<unsigned long long>(pnl.rejected_index_oob));
    std::printf("  [DIAG] Rejected not warm     : %llu\n",
                static_cast<unsigned long long>(pnl.rejected_not_warm));

    pnl.flush_csv(cli.out_dir);
    markout.flush_csv(cli.out_dir);
    return 0;
}