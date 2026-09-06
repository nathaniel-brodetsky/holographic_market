#pragma once

#include <math/cuda_pipeline.cuh>
#include <math/hodge_kernel.cuh>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <span>

namespace holo::net
{

static constexpr std::size_t k_signal_router_top_k = 3U;

struct alignas(32) RoutedEdge
{
    std::uint32_t src_instrument{0U};
    std::uint32_t dst_instrument{0U};
    float         harmonic_flow{0.0F};
    float         yang_mills_action{0.0F};
    std::uint64_t signal_ts_ns{0U};
    std::uint32_t edge_index{0U};
    std::uint32_t _pad{0U};
};
static_assert(sizeof(RoutedEdge) == 32U);

struct alignas(64) RouterMetrics
{
    std::atomic<std::uint64_t> signals_processed{0U};
    std::atomic<std::uint64_t> edges_routed{0U};
    std::atomic<std::uint64_t> signals_suppressed{0U};
    std::byte _pad[64U - 3U * sizeof(std::atomic<std::uint64_t>)]{};
};
static_assert(sizeof(RouterMetrics) == 64U);

// FIX (2026-09-06 debugging session): these used to be a single
// active_threshold() shared between the tick-level yang_mills_action gate
// and the per-edge harmonic_flow gate. Those are two physically distinct
// quantities -- yang_mills_action is a scalar curvature of the whole
// graph for this tick; harmonic_flow is a per-edge flow magnitude -- and
// coupling them to one constant meant a value that happened to gate one
// correctly could silently mis-gate the other. That is exactly what
// caused SignalRouter::route() to return 0 routed edges on every single
// tick of a full backtest run: the shared default (10.0f) was three
// orders of magnitude above the observed yang_mills_action scale (~1e-2
// on real 2024-03-15 BTCUSDT/ETHUSDT/SOLUSDT/BNBUSDT data), so every call
// was suppressed at the very first check in route(), before the per-edge
// loop ever ran.
//
// Both defaults below (0.005f) are the value that was confirmed, by
// direct instrumentation, to let signals through on that one day's data.
// They are NOT walk-forward-validated and should NOT be treated as
// production-ready constants -- run infra/run_wfo.sh across multiple
// non-overlapping windows before trusting either value out of sample.
static float active_ym_threshold() noexcept {
    if (const char* env = std::getenv("HOLO_YM_THRESHOLD")) return std::strtof(env, nullptr);
    return 0.005f;   // TODO: replace with a WFO-validated value, not a guess.
}
static float active_edge_threshold() noexcept {
    if (const char* env = std::getenv("HOLO_EDGE_THRESHOLD")) return std::strtof(env, nullptr);
    return 0.005f;   // TODO: independently calibrate -- do not assume this
                      // should equal active_ym_threshold() just because
                      // today's single test value happens to work for both.
}

class SignalRouter final
{
public:
    using TopKBuffer = std::array<RoutedEdge, k_signal_router_top_k>;

    explicit SignalRouter(std::size_t n_instruments) noexcept
        : n_instruments_{n_instruments} {}

    SignalRouter(const SignalRouter&)            = delete;
    SignalRouter& operator=(const SignalRouter&) = delete;
    SignalRouter(SignalRouter&&)                 = delete;
    SignalRouter& operator=(SignalRouter&&)      = delete;

    [[nodiscard]] std::size_t route(
        const cuda::SignalRecord& sig,
        std::span<const float>   h_curl_flow,
        std::span<const int>     h_edge_src,
        std::span<const int>     h_edge_dst,
        TopKBuffer&              out_buf) noexcept
    {
        metrics_.signals_processed.fetch_add(1U, std::memory_order_relaxed);

        if (sig.yang_mills_action < active_ym_threshold())
        {
            metrics_.signals_suppressed.fetch_add(1U, std::memory_order_relaxed);
            return 0U;
        }

        const std::size_t n_edges = h_curl_flow.size();
        if (n_edges == 0U) return 0U;

        static constexpr std::uint32_t kNoInstrument = 0xFFFFFFFFU;
        std::array<std::uint32_t, k_signal_router_top_k * 2U> used_instruments{};
        for (auto& u : used_instruments) u = kNoInstrument;
        std::size_t n_used = 0U;

        const auto is_used = [&](std::uint32_t instr) noexcept {
            for (std::size_t i = 0U; i < n_used; ++i)
                if (used_instruments[i] == instr) return true;
            return false;
        };

        std::size_t written = 0U;
        for (std::size_t slot = 0U; slot < k_signal_router_top_k; ++slot)
        {
            float       best_af  = 0.0F;
            std::size_t best_idx = n_edges;
            bool        found    = false;

            for (std::size_t e = 0U; e < n_edges; ++e)
            {
                const float af = (h_curl_flow[e] < 0.0F) ? -h_curl_flow[e] : h_curl_flow[e];
                if (af < active_edge_threshold()) continue;
                if (e >= h_edge_src.size() || e >= h_edge_dst.size()) continue;

                const auto src = static_cast<std::uint32_t>(h_edge_src[e]);
                const auto dst = static_cast<std::uint32_t>(h_edge_dst[e]);
                if (is_used(src) || is_used(dst)) continue;

                if (!found || af > best_af)
                {
                    best_af  = af;
                    best_idx = e;
                    found    = true;
                }
            }

            if (!found) break;

            const std::size_t e = best_idx;
            auto& re = out_buf[written];
            re.src_instrument    = static_cast<std::uint32_t>(h_edge_src[e]);
            re.dst_instrument    = static_cast<std::uint32_t>(h_edge_dst[e]);
            re.harmonic_flow     = h_curl_flow[e];
            re.yang_mills_action = sig.yang_mills_action;
            re.signal_ts_ns      = sig.timestamp_ns;
            re.edge_index        = static_cast<std::uint32_t>(e);
            re._pad              = 0U;
            ++written;

            used_instruments[n_used++] = re.src_instrument;
            used_instruments[n_used++] = re.dst_instrument;
        }

        metrics_.edges_routed.fetch_add(written, std::memory_order_relaxed);
        return written;
    }

    [[nodiscard]] const RouterMetrics& metrics() const noexcept { return metrics_; }

private:
    const std::size_t n_instruments_;
    RouterMetrics     metrics_;
};

} // namespace holo::net
