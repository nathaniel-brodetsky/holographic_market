#pragma once
//
// order_wal.hpp
// holo::net — durable write-ahead log of order-submission intents.
//
// MOTIVATION (architecture audit, Finding 4): a process crash or restart
// between "we decided to send this order" and "the exchange acknowledged
// it" previously left no durable local record the order was ever
// attempted -- OMSCore's order tracking is in-memory only. On restart,
// UserDataFeed's reconciliation (see user_data_feed.hpp) can query the
// exchange's own /fapi/v1/openOrders and /fapi/v1/order endpoints, but
// those only tell you what the EXCHANGE currently thinks -- if the
// process crashed before the order even reached the exchange (network
// failure, process killed mid-send), there is nothing on either side to
// reconcile against, and that order simply vanishes from every record
// this system keeps.
//
// This WAL closes that gap: every order intent is fsync'd to a local,
// append-only file BEFORE the network send. A crash at ANY point after
// that fsync leaves a durable record on disk -- symbol, side, price,
// qty, client_order_id, wall-clock send time -- that a human (or an
// automated startup reconciliation step; not implemented here, that
// would be a further extension) can diff against the exchange's own
// order/trade history to find out what actually happened to it.
//
// EXPLICIT LATENCY TRADEOFF, not a free addition: fsync() is a blocking
// syscall. On local NVMe this is typically sub-millisecond; on network-
// attached or virtualized cloud storage it can be low single-digit
// milliseconds or worse. This sits directly on ExecutionEngine::
// on_signal()'s hot path, BEFORE the gateway send, once per leg. That
// ordering (durability before network) is deliberate -- an order whose
// intent was never durably recorded is a worse failure mode than a few
// extra milliseconds of latency on an already-network-bound order send
// -- but it is a real, measurable cost. Profile it (see
// core/latency_trace.hpp) once wired in; do not assume it away.
//
// FORMAT: one CSV line per intent --
//   seq,client_order_id,symbol,side,price,qty,sent_wall_ns\n
// Deliberately NOT a binary format -- this file is meant to be `grep`-able
// and `diff`-able by a human during an incident, not just machine-parsed.
//
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>

#include <fcntl.h>
#include <unistd.h>

namespace holo::net {

class OrderIntentWal final {
public:
    explicit OrderIntentWal(std::string path) : path_(std::move(path)) {
        // O_APPEND: the kernel atomically positions every write() at the
        // current end of file, even under concurrent writers -- avoids a
        // separate seek+write race without needing our own file-offset
        // bookkeeping. O_CREAT so a fresh process starts a log if none
        // exists; existing content is NEVER truncated -- this file is
        // meant to accumulate across restarts, which is the entire point.
        fd_ = ::open(path_.c_str(), O_WRONLY | O_CREAT | O_APPEND, 0644);
        if (fd_ < 0) {
            throw std::runtime_error("OrderIntentWal: failed to open " + path_);
        }
    }

    ~OrderIntentWal() noexcept {
        if (fd_ >= 0) ::close(fd_);
    }

    OrderIntentWal(const OrderIntentWal&)            = delete;
    OrderIntentWal& operator=(const OrderIntentWal&) = delete;
    OrderIntentWal(OrderIntentWal&&)                 = delete;
    OrderIntentWal& operator=(OrderIntentWal&&)      = delete;

    // Appends one intent record and fsyncs before returning successfully.
    // Throws on ANY failure (open write, short write, fsync failure) --
    // a WAL write that silently fails defeats the entire point of having
    // one. The caller (ExecutionEngine::on_signal()) is expected to treat
    // a throw here as "do not send this order", not swallow it and
    // proceed with an order the WAL never actually recorded.
    void append(std::string_view client_order_id,
                std::string_view symbol,
                std::string_view side,   // "BUY" / "SELL" -- caller's
                                          // choice of representation,
                                          // this class doesn't interpret it
                double price,
                double qty,
                std::int64_t sent_wall_ns) {
        const std::uint64_t seq = seq_.fetch_add(1U, std::memory_order_relaxed);

        char buf[256];
        const int n = std::snprintf(buf, sizeof(buf),
            "%llu,%.*s,%.*s,%.*s,%.10g,%.10g,%lld\n",
            static_cast<unsigned long long>(seq),
            static_cast<int>(client_order_id.size()), client_order_id.data(),
            static_cast<int>(symbol.size()), symbol.data(),
            static_cast<int>(side.size()), side.data(),
            price, qty,
            static_cast<long long>(sent_wall_ns));
        if (n <= 0 || static_cast<std::size_t>(n) >= sizeof(buf)) {
            throw std::runtime_error("OrderIntentWal: record formatting failed or truncated");
        }

        // Serializes writers. ExecutionEngine's coroutines all currently
        // run on a single asio executor thread (see main_live.cpp), so
        // this is not contended in practice today -- but the WAL itself
        // should not silently corrupt interleaved writes if that
        // assumption ever changes (e.g. a future multi-threaded executor).
        std::lock_guard<std::mutex> lk(write_mtx_);

        const ssize_t written = ::write(fd_, buf, static_cast<std::size_t>(n));
        if (written != n) {
            throw std::runtime_error("OrderIntentWal: short or failed write to " + path_);
        }
        if (::fsync(fd_) != 0) {
            throw std::runtime_error("OrderIntentWal: fsync failed for " + path_);
        }
    }

private:
    std::string path_;
    int fd_{-1};
    std::atomic<std::uint64_t> seq_{0U};
    std::mutex write_mtx_;
};

} // namespace holo::net
