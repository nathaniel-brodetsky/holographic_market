#include <math/cuda_pipeline.cuh>
#include <math/floer_homology.cuh>
#include <math/cuda_utils.cuh>
#include <math/hodge_kernel.cuh>
#include <math/lobpcg_solver.cuh>
#include <core/latency_trace.hpp>

#include <cstdio>
#include <cstring>
#include <atomic>
#include <thread>

#if defined(__linux__)
#include <time.h>
#endif

namespace holo::cuda
{

    static uint64_t pipeline_now_ns() noexcept
    {
        struct timespec ts{};
        clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
        return static_cast<uint64_t>(ts.tv_sec) * 1'000'000'000ULL + static_cast<uint64_t>(ts.tv_nsec);
    }

    CudaPipeline::CudaPipeline(
        LobSoA &lob_soa,
        MemoryArena &arena,
        int gpu_device)
        : lob_soa_{lob_soa}, ev_transfer_start_{cudaEventDisableTiming}, ev_transfer_done_{cudaEventDefault}, ev_compute_start_{cudaEventDisableTiming}, ev_compute_done_{cudaEventDefault}
    {
        (void)arena;
        init_gpu(gpu_device);

        gpu_mirror_ = new GpuLobMirror(lob_soa_, transfer_stream_);

        const int n = static_cast<int>(lob_soa_.n_instruments());

        hodge_workspace_init(
            hodge_ws_,
            n,
            k_max_edges,
            k_max_triangles,
            compute_stream_);

        h_harmonic_out_[0] = pinned_alloc<float>(static_cast<size_t>(k_max_edges));
        h_harmonic_out_[1] = pinned_alloc<float>(static_cast<size_t>(k_max_edges));
        h_edge_src_[0] = pinned_alloc<int>(k_max_edges);
        h_edge_src_[1] = pinned_alloc<int>(k_max_edges);
        h_edge_dst_[0] = pinned_alloc<int>(k_max_edges);
        h_edge_dst_[1] = pinned_alloc<int>(k_max_edges);
        h_curl_out_[0] = pinned_alloc<float>(static_cast<size_t>(k_max_edges));
        h_curl_out_[1] = pinned_alloc<float>(static_cast<size_t>(k_max_edges));

        std::memset(h_harmonic_out_[0], 0, static_cast<size_t>(k_max_edges) * sizeof(float));
        std::memset(h_harmonic_out_[1], 0, static_cast<size_t>(k_max_edges) * sizeof(float));
        std::memset(h_curl_out_[0], 0, static_cast<size_t>(k_max_edges) * sizeof(float));
        std::memset(h_curl_out_[1], 0, static_cast<size_t>(k_max_edges) * sizeof(float));

        // Stage VI: fixed-size clustering buffers, allocated once here and
        // never resized -- same "zero allocations after warmup" contract
        // TopologyClusterer::ensure_label_buffer() documents for its own
        // (much smaller) label buffer.
        h_cluster_features_ = pinned_alloc<float>(
            static_cast<size_t>(k_cluster_window) * k_cluster_features);
        d_cluster_features_ = device_alloc<float>(
            static_cast<size_t>(k_cluster_window) * k_cluster_features);
        std::memset(h_cluster_features_, 0,
            static_cast<size_t>(k_cluster_window) * k_cluster_features * sizeof(float));

        ClusteringConfig cluster_cfg;
        // See ai/cuml_clustering.cu: eps=0.15F default is a placeholder for
        // real normalized signal data, unverified against a live feed --
        // revisit once build_cluster_window_and_fit() has actually run on
        // market-derived (not synthetic) feature vectors.
        clusterer_ = new TopologyClusterer(cluster_stream_, cluster_cfg);

        CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
    }

    CudaPipeline::~CudaPipeline() noexcept
    {
        cudaStreamSynchronize(transfer_stream_);
        cudaStreamSynchronize(compute_stream_);
        cudaStreamSynchronize(signal_stream_);
        cudaStreamSynchronize(cluster_stream_);

        // clusterer_ must be torn down before cluster_stream_ (a member
        // below it, but that's not what saves us here): ~TopologyClusterer()
        // calls cudaFreeAsync(..., cluster_stream_), so it has to run while
        // cluster_stream_ is still alive. Deleting it explicitly here, in
        // this destructor's *body*, guarantees that -- member destructors
        // (including cluster_stream_'s, a StreamGuard) only run after this
        // body finishes. This is the exact bug the top-level
        // smoke_test_clustering.cu hit when TopologyClusterer's stream was
        // destroyed before the object was -- see that file's fix for the
        // full writeup.
        delete clusterer_;
        clusterer_ = nullptr;

        delete gpu_mirror_;

        if (h_harmonic_out_[0]) cudaFreeHost(h_harmonic_out_[0]);
        if (h_harmonic_out_[1]) cudaFreeHost(h_harmonic_out_[1]);
        if (h_curl_out_[0])     cudaFreeHost(h_curl_out_[0]);
        if (h_curl_out_[1])     cudaFreeHost(h_curl_out_[1]);
        if (h_edge_src_[0])     cudaFreeHost(h_edge_src_[0]);
        if (h_edge_src_[1])     cudaFreeHost(h_edge_src_[1]);
        if (h_edge_dst_[0])     cudaFreeHost(h_edge_dst_[0]);
        if (h_edge_dst_[1])     cudaFreeHost(h_edge_dst_[1]);
        if (h_cluster_features_)  cudaFreeHost(h_cluster_features_);
        if (d_cluster_features_)  device_free(d_cluster_features_);
    }

    void CudaPipeline::init_gpu(int device)
    {
        CUDA_CHECK(cudaSetDevice(device));

        cudaDeviceProp prop{};
        CUDA_CHECK(cudaGetDeviceProperties(&prop, device));

        sm_count_ = prop.multiProcessorCount;

        floer_ws_.allocate(k_floer_max_criticals);

        std::printf(
            "  [GPU] %-30s | SM: %d | VRAM: %.1f GB | "
            "PCIe Gen%d x%d | CC: %d.%d\n",
            prop.name,
            prop.multiProcessorCount,
            static_cast<double>(prop.totalGlobalMem) / 1e9,
            prop.pciBusID,
            prop.pciDeviceID,
            prop.major, prop.minor);
    }

    // FIX (2026-09-06, Finding 3 hardening): returns bool now. When
    // gpu_mirror_->async_push() reports a torn seqlock read, this
    // deliberately does NOT advance last_lob_generation_, does NOT wait on
    // ev_transfer_done_, and does NOT touch metrics_ transfer counters --
    // there was no transfer. Not advancing last_lob_generation_ means the
    // next run_once() call retries against this same generation with a
    // fresh seqlock attempt (the writer burst that caused the tear is, by
    // construction, over by then in the overwhelming majority of cases).
    bool CudaPipeline::transfer_lob_to_gpu()
    {
        const uint64_t gen =
            lob_soa_.stats().total_updates.load(std::memory_order_acquire);

        if (gen == last_lob_generation_)
            return true;   // nothing new -- not a failure, just a no-op

        const uint64_t t0 = pipeline_now_ns();

        ev_transfer_start_.record(transfer_stream_);
        const bool pushed = gpu_mirror_->async_push(gen);
        ev_transfer_done_.record(transfer_stream_);

        if (!pushed) [[unlikely]]
        {
            // Torn snapshot -- do not wait on this transfer, do not
            // advance last_lob_generation_, do not touch transfer metrics.
            return false;
        }

        // FIX (Finding 1, step 1/N -- 2026-09-06 hardening): removed the
        // host-blocking cudaStreamSynchronize(transfer_stream_) that used
        // to sit here. It was NOT protecting correctness: compute_stream_
        // already waits on ev_transfer_done_ ON THE DEVICE via
        // cudaStreamWaitEvent below, which guarantees no compute_stream_
        // kernel launches before the async H2D copies have landed. The
        // host does not also need to block waiting for that -- doing so
        // stalled the host thread for the full transfer duration on every
        // single tick, fully serializing what four separate streams
        // (transfer_/compute_/signal_/cluster_) were specifically built
        // to let overlap. This was one of the largest sources of the
        // "async multi-stream pipeline that is actually fully serialized"
        // problem identified in the architecture audit.
        //
        // NOTE -- real tradeoff, not a free win: total_transfer_ns below
        // now measures host-side enqueue latency (time to run the
        // seqlock-guarded staging copy + issue 4 cudaMemcpyAsync calls),
        // NOT actual PCIe transfer completion time, because the host no
        // longer waits for completion and so cannot observe it
        // synchronously here. If true device-side transfer duration is
        // needed later, record it via cudaEventElapsedTime(ev_transfer_start_,
        // ev_transfer_done_, ...) polled on a LATER tick once
        // cudaEventQuery(ev_transfer_done_) confirms it has actually
        // completed -- note both events must be created WITHOUT
        // cudaEventDisableTiming for that to work, which is not the case
        // for ev_transfer_start_ today (see the CudaPipeline constructor).
        CUDA_CHECK(cudaStreamWaitEvent(
            compute_stream_, ev_transfer_done_.get(), 0));

        last_lob_generation_ = gen;

        const uint64_t t1 = pipeline_now_ns();
        metrics_.total_transfer_ns.fetch_add(t1 - t0, std::memory_order_relaxed);
        metrics_.n_transfers.fetch_add(1U, std::memory_order_relaxed);
        return true;
    }

    void CudaPipeline::run_spectral_pruning()
    {
        const GpuLobSnapshot snap = gpu_mirror_->snapshot();
        if (snap.n_instruments == 0U)
            return;

        build_normalized_laplacian(
            snap.d_bid_prices,
            snap.d_ask_prices,
            snap.n_instruments,
            snap.depth,
            laplacian_,
            handles_.cusparse(),
            compute_stream_);

        if (laplacian_.n_rows < 4)
            return;

        lobpcg_workspace_init(
            lobpcg_ws_,
            laplacian_.n_rows,
            k_lobpcg_block_size,
            laplacian_,
            handles_.cusparse(),
            compute_stream_);

        const FiedlerResult fiedler = lobpcg_solve(
            lobpcg_ws_,
            laplacian_,
            handles_.cublas(),
            handles_.cusparse(),
            compute_stream_);

        fiedler_prune_mask(
            fiedler.d_fiedler_vec,
            laplacian_.n_rows,
            99.0F,
            hodge_ws_.d_prune_mask,
            compute_stream_);
    }

    void CudaPipeline::run_hodge_decomposition()
    {
        if (laplacian_.n_rows < 4 || laplacian_.nnz == 0)
            return;

        const GpuLobSnapshot snap = gpu_mirror_->snapshot();

        build_incidence_matrices(
            hodge_ws_,
            laplacian_,
            hodge_ws_.d_prune_mask,
            handles_.cusparse(),
            compute_stream_);

        if (hodge_ws_.n_edges <= 0)
            return;

        const int blk = k_hodge_block_dim;
        const int grd = (hodge_ws_.n_edges + blk - 1) / blk;

        kernel_build_flow_vector<<<grd, blk, 0, compute_stream_>>>(
            snap.d_bid_prices,
            snap.d_ask_prices,
            snap.d_bid_qtys,
            snap.d_ask_qtys,
            hodge_ws_.d_edge_src,
            hodge_ws_.d_edge_dst,
            hodge_ws_.n_edges,
            snap.depth,
            hodge_ws_.d_omega);

        const uint64_t t0 = pipeline_now_ns();

        // FIX (Finding 1, step 2/N -- 2026-09-06 hardening): removed the
        // cudaStreamSynchronize(compute_stream_) that used to sit here.
        // compute_hodge_decomposition() (hodge_kernel.cu) already
        // synchronizes this exact same stream internally -- twice, in
        // fact, once for the cusolverDnSsyevd info readback and once for
        // the harmonic-eigenvalue readback -- before it returns. This
        // call was therefore a pure no-op duplicate: by the time control
        // returns here, compute_stream_ is already guaranteed idle. It
        // was not protecting anything; it was just adding one more
        // redundant host stall on top of ones already paid for inside
        // the callee. Timing below (t1 - t0) is unaffected in accuracy
        // by removing it, since the callee's own internal syncs already
        // guarantee the work is done by the time we reach t1.
        compute_hodge_decomposition(
            hodge_ws_,
            handles_.cublas(),
            handles_.cusparse(),
            compute_stream_);

        const uint64_t t1 = pipeline_now_ns();

        metrics_.total_decomp_ns.fetch_add(t1 - t0, std::memory_order_relaxed);
        metrics_.n_decompositions.fetch_add(1U, std::memory_order_relaxed);
    }

    void CudaPipeline::record_signal(const ArbitrageSignal &sig)
    {
        if (sig.n_edges <= 0)
            return;

        // FIX (Finding 1, step 3/N): write into write_slot_, the buffer
        // NOT currently exposed by last_topology() (which reads
        // published_topo_slot_, only advanced to this slot once we're
        // fully done below). write_slot_ is pipeline-thread-only state --
        // record_signal() only ever runs on the pipeline thread -- so no
        // synchronization is needed to read/toggle it, only the
        // eventually-cross-thread-visible published_topo_slot_ needs
        // atomics.
        const int slot = write_slot_;

        copy_signal_to_host(
            sig,
            h_harmonic_out_[slot],
            h_curl_out_[slot],
            sig.n_edges,
            signal_stream_);

        CUDA_CHECK(cudaMemcpyAsync(
            h_edge_src_[slot], hodge_ws_.d_edge_src,
            sig.n_edges * sizeof(int),
            cudaMemcpyDeviceToHost, signal_stream_.get()
        ));

        CUDA_CHECK(cudaMemcpyAsync(
            h_edge_dst_[slot], hodge_ws_.d_edge_dst,
            sig.n_edges * sizeof(int),
            cudaMemcpyDeviceToHost, signal_stream_.get()
        ));

        // NOTE: this sync is UNCHANGED from before -- still fully
        // synchronous. The double buffer introduced in this step is
        // deliberately not yet paired with an async completion path;
        // it exists so a future step can flip copy_signal_to_host() /
        // the two cudaMemcpyAsync calls above onto a cudaLaunchHostFunc
        // callback without a torn-read window, but that callback
        // conversion is its own separate, riskier step (step 4/N) and is
        // not done here. This step alone changes nothing observable --
        // it only prepares the buffer layout and publish protocol.
        CUDA_CHECK(cudaStreamSynchronize(signal_stream_));

        float max_curl = 0.0F;
        float mean_curl = 0.0F;
        for (int e = 0; e < sig.n_edges; ++e)
        {
            if (h_curl_out_[slot][e] > max_curl)
                max_curl = h_curl_out_[slot][e];
            mean_curl += h_curl_out_[slot][e];
        }
        mean_curl /= static_cast<float>(sig.n_edges);

        // BUG FIX: this used to fetch_add (and thereby PUBLISH, via
        // acq_rel, to any acquire-loading reader) the new index BEFORE
        // run_floer_pass() -- real GPU work, not free -- and the actual
        // write into signal_history_[idx] had even happened. A reader
        // racing in during that window would see the new index but read
        // stale data (whatever was in that ring slot k_signal_history_len
        // ticks ago) -- likely THE explanation for the multi-second
        // poll_wake_to_signal_noticed spikes this was written to chase
        // down. Fix: compute idx via a relaxed load (safe -- this
        // function only ever runs on the single pipeline thread, so
        // there's no other writer to race against for signal_write_idx_
        // itself), do ALL the payload work, write signal_history_[idx],
        // and only THEN publish via fetch_add(..., release) -- so an
        // acquire-loading reader is guaranteed by release-acquire
        // happens-before to see the completed write, not a stale slot.
        const uint64_t idx =
            signal_write_idx_.load(std::memory_order_relaxed) % k_signal_history_len;

        SignalRecord new_rec{
            .timestamp_ns = sig.signal_ts_ns,
            .yang_mills_action = sig.yang_mills_action,
            .n_active_loops = sig.n_active_loops,
            .n_harmonic_dims = hodge_ws_.n_harmonic_dims,
            .max_curl = max_curl,
            .mean_curl = mean_curl,
            .n_edges = sig.n_edges
        };
        run_floer_pass(new_rec);
        signal_history_[idx] = new_rec;
        signal_write_idx_.fetch_add(1U, std::memory_order_release);

        // FIX (Finding 1, step 3/N): publish this slot as the one
        // last_topology() should read, using the same release ordering
        // as signal_write_idx_ above -- this pairs with the acquire load
        // in last_topology() (cuda_pipeline.cuh). Only flip write_slot_
        // to the OTHER buffer after this publish, so the buffer we just
        // finished writing stays stable and readable by other threads
        // for as long as it remains the published one (i.e. until the
        // NEXT record_signal() call publishes its successor).
        published_topo_slot_.store(slot, std::memory_order_release);
        write_slot_ = slot ^ 1;

        metrics_.n_arbitrage_signals.fetch_add(1U, std::memory_order_relaxed);
        metrics_.last_ym_action.store(sig.yang_mills_action, std::memory_order_relaxed);
        metrics_.last_harmonic_dims.store(
            hodge_ws_.n_harmonic_dims, std::memory_order_relaxed);
    }


    void CudaPipeline::run_floer_pass(SignalRecord &rec)
    {
        if (hodge_ws_.n_edges <= 0) return;
        const FloerRecord floer = run_floer_analysis(
            floer_ws_,
            hodge_ws_.d_curl_magnitude,
            hodge_ws_.d_coexact,
            hodge_ws_.d_edge_src,
            hodge_ws_.d_edge_dst,
            hodge_ws_.n_edges,
            hodge_ws_.yang_mills_action,
            compute_stream_);
        rec.floer_HF0             = floer.rank_HF0;
        rec.floer_HF1             = floer.rank_HF1;
        rec.floer_HF2             = floer.rank_HF2;
        rec.floer_euler           = floer.euler_characteristic;
        rec.floer_n_instantons    = floer.n_instantons;
        rec.floer_entry_action    = floer.entry_action;
        rec.floer_exit_action     = floer.exit_action;
        rec.floer_instanton_len   = floer.instanton_length;
        rec.floer_asd_residual    = floer.mean_self_dual_residual;
        rec.floer_signal          = static_cast<std::uint8_t>(floer.entry_signal);
        rec.floer_instanton_found = floer.instanton_found;
    }

    // Stage V + wiring into stage VI: each SignalRecord already holds a
    // per-tick (S_YM, max|γ|, mean|γ|, β₁) reduction -- yang_mills_action,
    // max_curl, mean_curl, floer_HF1 -- computed in record_signal() /
    // run_floer_pass() above. "Building the feature window" is therefore
    // just gathering the k_cluster_window most recent SignalRecords out of
    // the signal_history_ ring buffer into a dense [window x 4] matrix and
    // uploading it, not a new aggregation kernel.
    void CudaPipeline::build_cluster_window_and_fit()
    {
        const std::uint64_t total =
            signal_write_idx_.load(std::memory_order_acquire);

        // Not enough history yet to fill a full window.
        if (total < static_cast<std::uint64_t>(k_cluster_window))
            return;

        // Throttle: refit every k_cluster_refit_every new signals, not
        // every tick -- keeps DBSCAN off the <1ms per-tick hot path (see
        // the note in ai/cuml_clustering.cu and the k_cluster_* comments
        // in cuda_pipeline.cuh).
        if (total - last_cluster_refit_signal_count_ < k_cluster_refit_every)
            return;

        for (int i = 0; i < k_cluster_window; ++i)
        {
            const std::uint64_t src_idx =
                (total - static_cast<std::uint64_t>(k_cluster_window) + static_cast<std::uint64_t>(i))
                % k_signal_history_len;
            const SignalRecord &rec = signal_history_[src_idx];

            float *row = h_cluster_features_ + static_cast<std::size_t>(i) * k_cluster_features;
            row[0] = rec.yang_mills_action;
            row[1] = rec.max_curl;
            row[2] = rec.mean_curl;
            row[3] = static_cast<float>(rec.floer_HF1); // β₁
        }

        CUDA_CHECK(cudaMemcpyAsync(
            d_cluster_features_, h_cluster_features_,
            static_cast<std::size_t>(k_cluster_window) * k_cluster_features * sizeof(float),
            cudaMemcpyHostToDevice, cluster_stream_.get()));

        // fit() synchronizes cluster_stream_ internally before returning
        // (it reads labels back to host), so this call is blocking with
        // respect to cluster_stream_ but never touches compute_stream_ /
        // signal_stream_ -- the per-tick hot path is unaffected.
        clusterer_->fit(d_cluster_features_, k_cluster_window, k_cluster_features);

        last_cluster_refit_signal_count_ = total;
    }

    // FIX (2026-09-06, Finding 3 hardening): transfer_lob_to_gpu() now
    // returns bool. When it reports false (torn seqlock read on the LOB
    // mirror's staging buffer), this skips run_spectral_pruning(),
    // run_hodge_decomposition(), and everything downstream entirely for
    // this tick -- a torn cross-instrument snapshot must never reach the
    // solver. n_torn_read_skips is a distinct counter from the zero-edge
    // streak below: that one means "the solver ran and legitimately found
    // no active loops"; this one means "the solver did not run at all
    // because the input was not trustworthy."
    void CudaPipeline::run_once()
    {
        const uint64_t t_run_once_start = pipeline_now_ns();

        if (!transfer_lob_to_gpu()) [[unlikely]]
        {
            metrics_.n_torn_read_skips.fetch_add(1U, std::memory_order_relaxed);
            core::g_latency.record(core::Stage::GpuRunOnce,
                                    pipeline_now_ns() - t_run_once_start);
            return;
        }

        run_spectral_pruning();
        run_hodge_decomposition();


        if (hodge_ws_.n_edges > 0)
        {
            zero_edge_streak_current_.store(0U, std::memory_order_relaxed);
            // FIX (Finding 1, step 2/N): removed the
            // cudaStreamSynchronize(compute_stream_) that used to sit
            // here. extract_arbitrage_signal() (hodge_kernel.cu) already
            // synchronizes this exact same stream internally, after its
            // own cudaMemcpyAsync of h_count -- by the time it returns,
            // compute_stream_ is already idle and sig's host-side fields
            // (yang_mills_action, n_active_loops, n_edges, signal_ts_ns)
            // are already fully valid to read. This call was a pure
            // no-op duplicate, not a correctness requirement.
            ArbitrageSignal sig = extract_arbitrage_signal(hodge_ws_, compute_stream_);
            record_signal(sig);
            build_cluster_window_and_fit();
        }
        else
        {
            const std::uint64_t streak =
                zero_edge_streak_current_.fetch_add(1U, std::memory_order_relaxed) + 1U;
            zero_edge_ticks_total_.fetch_add(1U, std::memory_order_relaxed);
            std::uint64_t prev_max = zero_edge_streak_max_.load(std::memory_order_relaxed);
            while (streak > prev_max &&
                   !zero_edge_streak_max_.compare_exchange_weak(prev_max, streak,
                                                                  std::memory_order_relaxed))
            {
            }
        }

        core::g_latency.record(core::Stage::GpuRunOnce,
                                pipeline_now_ns() - t_run_once_start);
    }

    void CudaPipeline::run_continuous(std::atomic<bool> &shutdown_flag)
    {
        while (!shutdown_flag.load(std::memory_order_acquire))
        {
            run_once();

            const uint64_t t0 = pipeline_now_ns();
            while (pipeline_now_ns() - t0 < k_pipeline_poll_ns && !shutdown_flag.load(std::memory_order_relaxed))
            {
                __builtin_ia32_pause();
            }
        }
    }

} // namespace holo::cuda
