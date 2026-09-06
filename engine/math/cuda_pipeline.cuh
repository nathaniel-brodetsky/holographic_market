#pragma once

#include <cstddef>
#include <cstdint>
#include <atomic>

#include <cuda_runtime.h>

#include <math/cuda_utils.cuh>
#include <math/lobpcg_solver.cuh>
#include <math/hodge_kernel.cuh>
#include <math/floer_homology.cuh>
#include <ai/cuml_clustering.cuh>
#include <core/lob_core.hpp>
#include <core/memory_arena.hpp>

namespace holo::cuda
{

static constexpr std::uint64_t k_pipeline_poll_ns  = 1'000'000ULL;
static constexpr std::size_t   k_signal_history_len = 1024U;

// Stage VI (regime clustering) config. Each SignalRecord already IS a
// per-tick (S_YM, max|γ|, mean|γ|, β₁) feature vector -- yang_mills_action,
// max_curl, mean_curl, floer_HF1 -- so "building the feature window" is
// just stacking the last k_cluster_window entries of signal_history_ into
// an [k_cluster_window x 4] matrix; no new per-window aggregation math is
// needed beyond what record_signal()/run_floer_pass() already compute.
//
// k_cluster_window / k_cluster_refit_every are placeholders, not values
// pulled from README §III.6 -- tune them against the real budget there:
// DBSCAN over ~128 points is well under a millisecond on any RTX-class
// GPU, so the window size is really about how many recent ticks should
// define a "regime" for your instruments, not a performance constraint.
// Refitting every 10 new signals (rather than every tick) keeps this off
// the <1ms per-tick hot path, matching the "async/every-10-cycles DBSCAN
// path" note in ai/cuml_clustering.cu.
static constexpr int k_cluster_window       = 128;
static constexpr int k_cluster_features     = 4; // S_YM, max|γ|, mean|γ|, β₁
static constexpr std::uint64_t k_cluster_refit_every = 10U;

struct alignas(16) GpuLobSnapshot
{
    float        *d_bid_prices{nullptr};
    float        *d_ask_prices{nullptr};
    float        *d_bid_qtys{nullptr};
    float        *d_ask_qtys{nullptr};
    std::uint32_t n_instruments{0U};
    std::uint32_t depth{0U};
    std::uint64_t generation{0U};
    std::uint64_t transfer_ts_ns{0U};
};

// Diagnostics for the seqlock-guarded staging copy in GpuLobMirror.
// snapshots_taken / retries let us confirm in production that the writer
// never actually starves the reader (retries should stay ~0..low single
// digits); forced_after_max_retries should stay at 0 forever — if it
// isn't, the retry budget was exhausted on a genuinely torn read.
//
// FIX (2026-09-06, Finding 3 hardening): forced_after_max_retries firing
// used to mean "we pushed a possibly-torn snapshot to the GPU and only
// logged it." A torn cross-instrument order-book snapshot feeding the
// Hodge/Laplacian solver produces a mathematically well-formed but
// physically meaningless signal -- silently, with no crash and no
// indication in the output that anything was wrong. stage_snapshot() and
// async_push() below now return bool and the caller (CudaPipeline::
// transfer_lob_to_gpu()) skips the entire tick on failure instead of
// feeding a torn snapshot into spectral pruning / Hodge decomposition.
// forced_after_max_retries remains the counter to alert on in production;
// it should still read 0 in steady state, but if it isn't, the tick is
// now dropped, not silently consumed.
struct alignas(holo::core::k_cache_line) MirrorMetrics
{
    std::atomic<std::uint64_t> snapshots_taken{0U};
    std::atomic<std::uint64_t> retries{0U};
    std::atomic<std::uint64_t> forced_after_max_retries{0U};
    std::byte _pad[holo::core::k_cache_line - 3U * sizeof(std::atomic<std::uint64_t>)];
};

static_assert(sizeof(MirrorMetrics) == holo::core::k_cache_line);

class GpuLobMirror final
{
public:
    GpuLobMirror(const holo::core::LobSoA &lob_soa, cudaStream_t transfer_stream);
    ~GpuLobMirror() noexcept;

    GpuLobMirror(const GpuLobMirror &)            = delete;
    GpuLobMirror &operator=(const GpuLobMirror &) = delete;
    GpuLobMirror(GpuLobMirror &&)                 = delete;
    GpuLobMirror &operator=(GpuLobMirror &&)      = delete;

    // FIX (Finding 3): returns false if the seqlock retry budget was
    // exhausted on a genuinely torn read. The caller MUST NOT treat the
    // GPU-side buffers as valid in that case -- no cudaMemcpyAsync is
    // issued at all when this returns false (see .cu).
    [[nodiscard]] bool async_push(std::uint64_t current_generation) noexcept;

    [[nodiscard]] GpuLobSnapshot snapshot() const noexcept;
    [[nodiscard]] std::size_t n_floats()      const noexcept { return n_floats_; }
    [[nodiscard]] std::size_t n_instruments() const noexcept { return n_instruments_; }
    [[nodiscard]] std::size_t depth()         const noexcept { return depth_; }
    [[nodiscard]] const MirrorMetrics &metrics() const noexcept { return metrics_; }

private:
    // Seqlock-guarded host-to-host copy: reads a consistent snapshot of
    // LobSoA's raw arrays into the pinned staging buffers below. Bounded
    // retry loop -- see .cu for rationale. Returns false if the retry
    // budget was exhausted and the copy may be torn -- caller MUST NOT
    // treat the staging buffers as valid in that case.
    [[nodiscard]] bool stage_snapshot() noexcept;

    std::size_t  n_instruments_;
    std::size_t  depth_;
    std::size_t  n_floats_;
    cudaStream_t stream_;
    std::uint64_t generation_;

    const holo::core::LobSoA *lob_ref_;

    const float *h_bid_prices_;
    const float *h_ask_prices_;
    const float *h_bid_qtys_;
    const float *h_ask_qtys_;

    // Pinned staging (shadow) buffers. stage_snapshot() copies a
    // seqlock-verified consistent snapshot from h_*_ into these; only
    // THESE are ever the source of cudaMemcpyAsync, so the async DMA
    // never races against LobSoA's writer thread.
    float *stage_bid_prices_{nullptr};
    float *stage_ask_prices_{nullptr};
    float *stage_bid_qtys_{nullptr};
    float *stage_ask_qtys_{nullptr};

    float *d_bid_prices_{nullptr};
    float *d_ask_prices_{nullptr};
    float *d_bid_qtys_{nullptr};
    float *d_ask_qtys_{nullptr};

    MirrorMetrics metrics_{};
};

struct alignas(64) PipelineMetrics
{
    std::atomic<std::uint64_t> n_transfers{0U};
    std::atomic<std::uint64_t> n_decompositions{0U};
    std::atomic<std::uint64_t> n_arbitrage_signals{0U};
    std::atomic<std::uint64_t> total_transfer_ns{0U};
    std::atomic<std::uint64_t> total_decomp_ns{0U};
    // FIX (Finding 3): counts ticks skipped whole because
    // GpuLobMirror::async_push() reported a torn seqlock read (retry
    // budget exhausted). Distinct from zero_edge_ticks_total_ below --
    // that one means "the solver ran and legitimately found no active
    // loops"; this one means "the solver did not run at all this tick
    // because the input snapshot was not trustworthy." Should read 0 in
    // steady state; if it isn't, correlate against MirrorMetrics::
    // forced_after_max_retries, which increments alongside it.
    std::atomic<std::uint64_t> n_torn_read_skips{0U};
    std::atomic<float>         last_ym_action{0.0F};
    std::atomic<int>           last_harmonic_dims{0};

    static constexpr std::size_t k_used =
        6U * sizeof(std::atomic<std::uint64_t>) +
        1U * sizeof(std::atomic<float>) +
        1U * sizeof(std::atomic<int>);
    std::byte _pad[64U - k_used % 64U]{};
};

struct SignalRecord
{
    std::uint64_t timestamp_ns{0U};
    float         yang_mills_action{0.0F};
    int           n_active_loops{0};
    int           n_harmonic_dims{0};
    float         max_curl{0.0F};
    float         mean_curl{0.0F};
    int           n_edges{0};
    int           floer_HF0{0};
    int           floer_HF1{0};
    int           floer_HF2{0};
    int           floer_euler{0};
    int           floer_n_instantons{0};
    float         floer_entry_action{0.0F};
    float         floer_exit_action{0.0F};
    float         floer_instanton_len{0.0F};
    float         floer_asd_residual{0.0F};
    std::uint8_t  floer_signal{1U};
    bool          floer_instanton_found{false};
};

// FIX (Finding 1, step 4/N -- 2026-09-06 hardening): context for
// record_signal()'s cudaLaunchHostFunc callback. Exactly TWO instances
// exist (see CudaPipeline::pending_publish_[2] below), one per double-
// buffer slot -- NOT a per-tick heap allocation, and not an unbounded
// pool. This relies on a documented CUDA guarantee: operations enqueued
// on the same stream execute in strict FIFO order, and a stream will not
// begin any operation enqueued after a cudaLaunchHostFunc call until
// that host function has returned. Since every tick's copy+callback for
// a given slot is enqueued on signal_stream_ strictly before the NEXT
// tick that reuses that same slot (two ticks later, given only 2 slots),
// by the time slot A's buffer is written to again, slot A's PREVIOUS
// callback is guaranteed to have already completed and be safe to
// overwrite/reuse -- no extra in-flight flags or locks needed.
//
// CRITICAL CONSTRAINT: the callback that reads this struct
// (publish_signal_callback in cuda_pipeline.cu) runs on an internal CUDA
// driver thread and must NEVER call any CUDA API and must be fast --
// it blocks signal_stream_ from proceeding until it returns.
struct PendingSignalPublish
{
    class CudaPipeline *self{nullptr};
    int                 slot{0};
    std::uint64_t       idx{0U};
    SignalRecord        rec{};      // max_curl/mean_curl filled in by the callback
    int                 n_edges{0};
};

    struct TopologySnapshot {
        const float* harmonic_flow{nullptr};
        const int*   edge_src{nullptr};
        const int*   edge_dst{nullptr};
        int          n_edges{0};
    };

// FIX (Finding 1, step 4/N): forward-declared here so CudaPipeline's
// friend declaration refers to this exact free function. Defined in
// cuda_pipeline.cu. See PendingSignalPublish's comment above for the
// CUDA-stream-ordering guarantee that makes this safe with only 2
// reused contexts.
void CUDART_CB publish_signal_callback(void *user_data) noexcept;

class CudaPipeline final
{
    // FIX (Finding 1, step 4/N): this callback runs on an internal CUDA
    // driver thread (via cudaLaunchHostFunc in record_signal()) and needs
    // direct access to h_curl_out_, signal_history_, signal_write_idx_,
    // published_topo_slot_, and metrics_ -- friend rather than public
    // accessors, since none of this should be part of the public API,
    // only this one specific callback needs it.
    friend void CUDART_CB publish_signal_callback(void *user_data) noexcept;

public:
    CudaPipeline(
        holo::core::LobSoA  &lob_soa,
        holo::core::MemoryArena &arena,
        int                  gpu_device = 0);

    ~CudaPipeline() noexcept;

    CudaPipeline(const CudaPipeline &)            = delete;
    CudaPipeline &operator=(const CudaPipeline &) = delete;
    CudaPipeline(CudaPipeline &&)                 = delete;
    CudaPipeline &operator=(CudaPipeline &&)      = delete;

    void run_once();
    void run_continuous(std::atomic<bool> &shutdown_flag);

    [[nodiscard]] TopologySnapshot last_topology() const noexcept
    {
        // FIX (Finding 1, step 3/N -- 2026-09-06 hardening): reads whichever
        // slot was last fully published by record_signal(), via an
        // acquire load paired with the release store at the end of that
        // function. main_live.cpp calls this from the main thread while
        // pipeline.run_continuous() runs record_signal() on a separate
        // pipeline_thread -- this is genuine cross-thread access, so a
        // plain int slot index would not be safe here; this needs the
        // same acquire/release discipline already used for
        // signal_write_idx_ below. The double buffer itself (h_harmonic_out_[2]
        // etc.) exists so a future async record_signal() (writing via
        // cudaLaunchHostFunc instead of a blocking cudaStreamSynchronize)
        // can safely start writing the OTHER slot while a caller might
        // still be reading the last-published one -- with a single
        // buffer, that would be the exact same class of torn-read bug
        // Finding 3 fixed on the GPU-ingest side, just on the signal-
        // output side instead.
        const int slot = published_topo_slot_.load(std::memory_order_acquire);
        return TopologySnapshot{
            .harmonic_flow = h_harmonic_out_[slot],
            .edge_src      = h_edge_src_[slot],
            .edge_dst      = h_edge_dst_[slot],
            .n_edges       = last_signal().n_edges
        };
    }

    [[nodiscard]] const PipelineMetrics &metrics() const noexcept { return metrics_; }

    // FIX (Finding 1, step 4/N -- 2026-09-06 hardening, post-regression):
    // record_signal() is now async (published via a cudaLaunchHostFunc
    // callback on signal_stream_ -- see cuda_pipeline.cu). That's safe
    // and beneficial for callers with real wall-clock gaps between polls
    // (main_live.cpp's drain loop polls every 2ms with a real sleep,
    // giving the callback -- typically low single-digit microseconds --
    // ample time to complete before the next read).
    //
    // It is NOT safe to skip this for callers with a tight, back-to-back
    // loop and no wall-clock gap between run_once() and the immediately-
    // following last_signal()/last_topology() call -- such a caller would
    // read last_signal()/last_topology() before the just-enqueued
    // callback has necessarily fired, silently getting the PREVIOUS
    // tick's data paired with THIS tick's (always-synchronous, unrelated)
    // LobSoA mid-price/spread reads. That mismatch was caught via a
    // backtest regression (Terminal PnL dropped ~52% after step 4/N,
    // despite near-identical funnel counts) -- systematically stale
    // topology paired with fresh prices produces materially different,
    // not just noisier, trading decisions every single tick.
    //
    // main_backtest.cpp's replay loop is exactly this tight-loop case
    // (ReplayMode::Fastest has no inter-tick sleep at all) -- call this
    // right after run_once() there, before reading last_signal()/
    // last_topology(), to restore the pre-step-4 synchronous guarantee
    // for that call site specifically, without giving up the async
    // benefit for main_live.cpp's genuinely-gapped polling pattern.
    void wait_for_pending_signal() noexcept
    {
        cudaStreamSynchronize(signal_stream_.get());
    }

    // Diagnostic for tracking down poll_wake_to_signal_noticed spikes:
    // how many consecutive run_once() ticks had zero edges survive
    // spectral pruning (record_signal() -- and signal_write_idx_ -- don't
    // advance during such a streak, so last_signal() keeps returning a
    // stale timestamp for the whole stretch).
    [[nodiscard]] std::uint64_t zero_edge_streak_max() const noexcept {
        return zero_edge_streak_max_.load(std::memory_order_relaxed);
    }
    [[nodiscard]] std::uint64_t zero_edge_ticks_total() const noexcept {
        return zero_edge_ticks_total_.load(std::memory_order_relaxed);
    }

    [[nodiscard]] SignalRecord last_signal() const noexcept
    {
        const std::uint64_t write_idx =
            signal_write_idx_.load(std::memory_order_acquire);
        const std::uint64_t read_idx =
            (write_idx + k_signal_history_len - 1U) % k_signal_history_len;
        return signal_history_[read_idx];
    }

    // Copy of the last DBSCAN regime-clustering result (d_labels is the
    // raw device pointer TopologyClusterer owns internally -- valid until
    // the next fit() call or this CudaPipeline's destruction, whichever
    // comes first; callers that need it past that must copy it out
    // themselves). Default-constructed (n_samples == 0) until the window
    // has filled and the first fit() has actually run.
    [[nodiscard]] ClusteringResult last_clustering() const noexcept
    {
        return clusterer_ != nullptr ? clusterer_->result() : ClusteringResult{};
    }

private:
    void init_gpu(int device);
    // FIX (Finding 3): returns false when GpuLobMirror::async_push()
    // reports a torn seqlock read. See .cu for how run_once() uses this.
    [[nodiscard]] bool transfer_lob_to_gpu();
    void run_spectral_pruning();
    void run_hodge_decomposition();
    void record_signal(const ArbitrageSignal &sig);
    void run_floer_pass(SignalRecord &rec);
    void build_cluster_window_and_fit();

    holo::core::LobSoA &lob_soa_;

    CudaHandles   handles_;
    StreamGuard   transfer_stream_;
    StreamGuard   compute_stream_;
    StreamGuard   signal_stream_;

    EventGuard    ev_transfer_start_;
    EventGuard    ev_transfer_done_;
    EventGuard    ev_compute_start_;
    EventGuard    ev_compute_done_;

    GpuLobMirror   *gpu_mirror_{nullptr};
    SparseLaplacian  laplacian_;
    LobpcgWorkspace  lobpcg_ws_;
    HodgeWorkspace   hodge_ws_;
    FloerWorkspace   floer_ws_;

    // Double-buffered: h_harmonic_out_[write_slot_] etc. is what
    // record_signal() is currently writing into; h_*_[published_topo_slot_]
    // is the last fully-completed slot, safe for last_topology() to read
    // from any thread. See last_topology()'s comment above for why this
    // needs to be double-buffered rather than a single pointer.
    float *h_harmonic_out_[2]{nullptr, nullptr};
    float *h_curl_out_[2]{nullptr, nullptr};
    int   *h_edge_src_[2]{nullptr, nullptr};
    int   *h_edge_dst_[2]{nullptr, nullptr};

    PipelineMetrics  metrics_;

    SignalRecord              signal_history_[k_signal_history_len]{};
    std::atomic<std::uint64_t> signal_write_idx_{0U};

    // Stage VI: dedicated stream so DBSCAN refits never block
    // compute_stream_/signal_stream_'s per-tick hot path; owns
    // clusterer_'s lifetime and must outlive it (see StreamGuard member
    // order below -- destroyed in reverse declaration order, after
    // clusterer_ has already been destroyed in ~CudaPipeline()).
    StreamGuard        cluster_stream_;
    TopologyClusterer  *clusterer_{nullptr};
    float              *h_cluster_features_{nullptr}; // pinned, [k_cluster_window x k_cluster_features]
    float              *d_cluster_features_{nullptr};
    std::uint64_t       last_cluster_refit_signal_count_{0U};

    std::uint64_t last_lob_generation_{0U};
    int           sm_count_{0};

    // See last_topology()'s comment above. write_slot_ is only ever
    // touched by the pipeline thread (record_signal() runs there
    // exclusively), so it needs no synchronization of its own -- it's
    // plain single-writer state, same reasoning as last_lob_generation_
    // above. published_topo_slot_ is the cross-thread-visible one: it's
    // what last_topology() actually reads, via acquire/release paired
    // with the store at the end of record_signal().
    int                    write_slot_{0};
    std::atomic<int>       published_topo_slot_{0};

    // FIX (Finding 1, step 4/N): exactly 2 reused contexts, one per
    // double-buffer slot -- see PendingSignalPublish's comment
    // (cuda_pipeline.cuh) for why this is safe without extra locking
    // FOR THE GPU-SIDE BUFFERS (h_curl_out_ etc). callback_pending_ is a
    // separate, necessary guard for the ctx struct ITSELF: unlike
    // h_curl_out_[slot], pending_publish_[slot] is written directly by
    // this (CPU) thread, not via a stream-ordered GPU operation -- so
    // CUDA's same-stream FIFO guarantee does NOT protect it. Without this
    // flag, a sufficiently delayed driver callback thread could still be
    // reading pending_publish_[slot] from tick N while this thread
    // overwrites it for tick N+2, a genuine data race on plain memory.
    // record_signal() checks this (acquire) before reusing a slot's ctx
    // and falls back to cudaStreamSynchronize() in the rare case it's
    // still set; publish_signal_callback() clears it (release) as its
    // last action.
    PendingSignalPublish   pending_publish_[2]{};
    std::atomic<bool>      callback_pending_[2]{};

    // See zero_edge_streak_max()/zero_edge_ticks_total() above.
    std::atomic<std::uint64_t> zero_edge_streak_current_{0U};
    std::atomic<std::uint64_t> zero_edge_streak_max_{0U};
    std::atomic<std::uint64_t> zero_edge_ticks_total_{0U};
};

} // namespace holo::cuda

namespace holo::math { namespace cuda = holo::cuda; }
