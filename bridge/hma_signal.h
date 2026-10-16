// hma_signal.h -- HMA -> SPARK signal contract, version 1 (C++17, header-only).
//
// Two shared-memory rings (POSIX shm, e.g. /dev/shm/hma_signals_v1):
//
//   SIGNAL RING   written by HMA, read by SPARK      magic "HMA_SIG1"
//   REPORT RING   written by SPARK, read by HMA      magic "SPK_REP1"
//
// Each ring = 4096-byte header + `capacity` fixed-size slots. Single writer,
// any number of readers. A slot is published with a per-slot stamp:
//
//   writer:  stamp = 0  ->  write payload  ->  stamp = seq + 1 (release)
//            then header.write_seq = seq + 1 (release)
//   reader:  s1 = stamp (acquire) -> copy payload -> s2 = stamp (acquire)
//            valid iff s1 == s2 == seq + 1, otherwise torn / overwritten
//
// The SPARK critical path never blocks on HMA: it does one atomic load of
// write_seq, and only if it moved does it copy the new slots. All integers are
// little-endian, times are CLOCK_REALTIME nanoseconds unless noted.
//
// The writer refreshes header.heartbeat_ns on every publish and at least
// every 100 ms while idle.
//
// Fail-safe rules for the reader (see SPEC.md):
//   * header.magic / version mismatch       -> ignore the ring
//   * now - header.heartbeat_ns > 1 s        -> publisher considered dead
//   * now > slot.t_publish_ns + slot.ttl_ns   -> signal expired, never act on it
//   * write_seq - next_seq > capacity        -> reader overrun, skip ahead
//
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <ctime>
#include <string>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace hma {

constexpr uint64_t kSignalMagic = 0x314749535F414D48ULL;  // bytes "HMA_SIG1" (little-endian)
constexpr uint64_t kReportMagic = 0x315045525F4B5053ULL;  // bytes "SPK_REP1" (little-endian)
constexpr uint32_t kVersion = 1;
constexpr size_t kHeaderBytes = 4096;

enum Venue : uint16_t {
    VENUE_UNKNOWN = 0, BINANCE_USDM = 1, BYBIT_LINEAR = 2, OKX_SWAP = 3, GATE_FUTURES = 4,
    HTX_LINEAR = 5, BITGET_USDT = 6, BITMEX = 7, HYPERLIQUID = 8,
};

enum SignalFlags : uint16_t {
    FLAG_REPLAY = 1u << 0,      // historical replay, not live market
    FLAG_ANALYTICS = 1u << 1,   // features[] populated
    FLAG_GATE_PASSED = 1u << 2, // analytics gate evaluated and passed
};

enum Decision : uint16_t {
    DEC_NONE = 0,
    DEC_ACCEPT_SHADOW = 1,   // would trade (shadow mode, nothing sent)
    DEC_REJECT_STALE = 2,    // publisher heartbeat stale
    DEC_REJECT_TTL = 3,      // signal arrived after its time-to-live
    DEC_REJECT_RISK = 4,     // pre-trade risk said no (reason_code = SPARK-specific)
    DEC_REJECT_VERSION = 5,  // unknown contract version
    DEC_SENT_LIVE = 6,       // orders sent (reserved for live mode)
};

// Feature slots in HmaSignalV1::features (NaN when not available).
enum Feature : int {
    F_HK_ENDO_SELL_A = 0, F_HK_IMB_A, F_HK_EXCITE_A, F_HK_IMB_B, F_HK_EXCITE_B,
    F_W2_ASK_A, F_TOUCHR_ASK_A, F_DEPTH5_ASK_A, F_W2_BID_B, F_TOUCHR_BID_B, F_DEPTH5_BID_B,
    F_COUNT_USED, F_MAX = 16,
};

#pragma pack(push, 1)
struct RingHeader {               // 4096 bytes reserved, 48 used
    uint64_t magic;               // 0
    uint32_t version;             // 8
    uint32_t slot_size;           // 12
    uint32_t capacity;            // 16  power of two
    uint32_t mode;                // 20  1 = replay, 2 = live shadow, 3 = live trading
    uint64_t write_seq;           // 24  number of slots ever published (atomic)
    int64_t  heartbeat_ns;        // 32  writer alive (atomic)
    uint32_t writer_state;        // 40  1 = running, 2 = stopped
    uint32_t reserved0;           // 44
};

struct HmaSignalV1 {              // 256 bytes
    uint64_t stamp;               // 0    seqlock stamp, see top of file
    uint64_t signal_id;           // 8    == ring sequence number
    int64_t  t_market_ns;         // 16   market time of the decision (engine clock)
    int64_t  t_publish_ns;        // 24   wall clock when published
    int64_t  ttl_ns;              // 32   act only before t_publish_ns + ttl_ns
    uint16_t buy_venue;           // 40   Venue: where to BUY (the cheap venue)
    uint16_t sell_venue;          // 42   Venue: where to SELL (the rich venue)
    uint16_t flags;               // 44   SignalFlags
    uint16_t reserved1;           // 46
    double   buy_limit_px;        // 48   IOC limit for the buy leg (ask at signal time)
    double   sell_limit_px;       // 56   IOC limit for the sell leg (bid at signal time)
    double   max_qty_btc;         // 64   size available at both touches (min), BTC
    double   edge_bps;            // 72   ln(sell_limit / buy_limit) * 1e4, before fees
    double   dev_bps;             // 80   edge minus its causal norm (what triggered)
    double   theta_bps;           // 88   trigger threshold in force
    double   norm_bps;            // 96   causal EWMA norm of the pair's basis
    double   fee_rt_bps;          // 104  HMA's round-trip fee assumption (info only)
    float    features[F_MAX];     // 112  analytics, see Feature
    char     symbol[16];          // 176  e.g. "BTC", NUL-padded
    uint8_t  reserved2[64];       // 192
};

struct SparkReportV1 {            // 64 bytes
    uint64_t stamp;               // 0
    uint64_t signal_id;           // 8    which signal this answers
    int64_t  t_received_ns;       // 16   SPARK saw it (wall clock)
    int64_t  t_decided_ns;        // 24   SPARK decided (wall clock)
    uint16_t decision;            // 32   Decision
    uint16_t reason_code;         // 34   SPARK-specific detail
    uint32_t reserved;            // 36
    double   qty_btc;             // 40   quantity SPARK would trade / traded
    double   value1;              // 48   free (e.g. expected slippage, bps)
    double   value2;              // 56   free
};
#pragma pack(pop)

static_assert(sizeof(RingHeader) == 48, "header layout");
static_assert(sizeof(HmaSignalV1) == 256, "signal layout");
static_assert(sizeof(SparkReportV1) == 64, "report layout");
static_assert(offsetof(HmaSignalV1, features) == 112, "features offset");
static_assert(offsetof(HmaSignalV1, symbol) == 176, "symbol offset");

inline int64_t now_ns() {
    timespec ts{};
    clock_gettime(CLOCK_REALTIME, &ts);
    return int64_t(ts.tv_sec) * 1'000'000'000 + ts.tv_nsec;
}

inline const char* venue_name(uint16_t v) {
    switch (v) {
        case BINANCE_USDM: return "BIN"; case BYBIT_LINEAR: return "BYB"; case OKX_SWAP: return "OKX";
        case GATE_FUTURES: return "GATE"; case HTX_LINEAR: return "HTX"; case BITGET_USDT: return "BITG";
        case BITMEX: return "BMEX"; case HYPERLIQUID: return "HL"; default: return "?";
    }
}

inline const char* decision_name(uint16_t d) {
    switch (d) {
        case DEC_ACCEPT_SHADOW: return "ACCEPT_SHADOW"; case DEC_REJECT_STALE: return "REJECT_STALE";
        case DEC_REJECT_TTL: return "REJECT_TTL"; case DEC_REJECT_RISK: return "REJECT_RISK";
        case DEC_REJECT_VERSION: return "REJECT_VERSION"; case DEC_SENT_LIVE: return "SENT_LIVE";
        default: return "NONE";
    }
}

// ── memory-mapped ring ──────────────────────────────────────────────────────

template <class Slot>
class Ring {
public:
    // Open (create=false) or create/reset (create=true) a ring file. `path` is a
    // filesystem path, e.g. "/dev/shm/hma_signals_v1" or any regular file.
    bool open(const std::string& path, bool create, uint64_t magic, uint32_t capacity = 4096,
              uint32_t mode = 0) {
        int fd = ::open(path.c_str(), create ? (O_RDWR | O_CREAT) : O_RDWR, 0660);
        if (fd < 0) return false;
        size_t bytes = kHeaderBytes + size_t(capacity) * sizeof(Slot);
        if (create) {
            if (ftruncate(fd, off_t(bytes)) != 0) { ::close(fd); return false; }
        } else {
            struct stat st{};
            if (fstat(fd, &st) != 0 || size_t(st.st_size) < kHeaderBytes) { ::close(fd); return false; }
            bytes = size_t(st.st_size);
        }
        void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        ::close(fd);
        if (p == MAP_FAILED) return false;
        base_ = static_cast<uint8_t*>(p);
        bytes_ = bytes;
        if (create) {
            std::memset(base_, 0, bytes);
            hdr()->version = kVersion;
            hdr()->slot_size = sizeof(Slot);
            hdr()->capacity = capacity;
            hdr()->mode = mode;
            hdr()->writer_state = 1;
            __atomic_store_n(&hdr()->magic, magic, __ATOMIC_RELEASE);
        }
        return valid(magic);
    }
    ~Ring() { if (base_) munmap(base_, bytes_); }

    bool valid(uint64_t magic) const {
        return base_ && __atomic_load_n(&hdr()->magic, __ATOMIC_ACQUIRE) == magic &&
               hdr()->version == kVersion && hdr()->slot_size == sizeof(Slot) &&
               hdr()->capacity && kHeaderBytes + size_t(hdr()->capacity) * sizeof(Slot) <= bytes_;
    }
    RingHeader* hdr() const { return reinterpret_cast<RingHeader*>(base_); }
    uint64_t write_seq() const { return __atomic_load_n(&hdr()->write_seq, __ATOMIC_ACQUIRE); }
    int64_t heartbeat_ns() const { return __atomic_load_n(&hdr()->heartbeat_ns, __ATOMIC_ACQUIRE); }
    void heartbeat() { __atomic_store_n(&hdr()->heartbeat_ns, now_ns(), __ATOMIC_RELEASE); }

    Slot* slot(uint64_t seq) const {
        return reinterpret_cast<Slot*>(base_ + kHeaderBytes + (seq & (hdr()->capacity - 1)) * sizeof(Slot));
    }

    // Writer: publish one slot (payload's stamp field is ignored). Returns its seq.
    uint64_t publish(const Slot& payload) {
        uint64_t seq = hdr()->write_seq;
        Slot* s = slot(seq);
        __atomic_store_n(&s->stamp, uint64_t(0), __ATOMIC_RELEASE);
        std::memcpy(reinterpret_cast<uint8_t*>(s) + 8, reinterpret_cast<const uint8_t*>(&payload) + 8,
                    sizeof(Slot) - 8);
        __atomic_store_n(&s->stamp, seq + 1, __ATOMIC_RELEASE);
        __atomic_store_n(&hdr()->write_seq, seq + 1, __ATOMIC_RELEASE);
        heartbeat();                       // publishing implies the writer is alive
        return seq;
    }

    // Reader: copy slot `seq` if it is intact. false = torn or already overwritten.
    bool read(uint64_t seq, Slot& out) const {
        const Slot* s = slot(seq);
        uint64_t s1 = __atomic_load_n(&s->stamp, __ATOMIC_ACQUIRE);
        if (s1 != seq + 1) return false;
        std::memcpy(&out, s, sizeof(Slot));
        std::atomic_thread_fence(std::memory_order_acquire);
        uint64_t s2 = __atomic_load_n(&s->stamp, __ATOMIC_ACQUIRE);
        return s2 == s1;
    }

private:
    uint8_t* base_ = nullptr;
    size_t bytes_ = 0;
};

using SignalRing = Ring<HmaSignalV1>;
using ReportRing = Ring<SparkReportV1>;

// Polling reader with overrun handling, for use on the SPARK side.
class SignalReader {
public:
    explicit SignalReader(const SignalRing& r) : ring_(r), next_(r.write_seq()) {}
    // Start from the beginning of what is still in the ring (tests / catch-up).
    void rewind() {
        uint64_t w = ring_.write_seq(), cap = ring_.hdr()->capacity;
        next_ = w > cap ? w - cap : 0;
    }
    // Returns true and fills `out` with the next intact signal, false if none new.
    bool next(HmaSignalV1& out) {
        uint64_t w = ring_.write_seq();                 // the single atomic load on the hot path
        while (next_ < w) {
            uint64_t cap = ring_.hdr()->capacity;
            if (w - next_ > cap) { dropped_ += (w - next_) - cap; next_ = w - cap; }
            uint64_t seq = next_++;
            if (ring_.read(seq, out)) return true;
            ++torn_;
        }
        return false;
    }
    uint64_t dropped() const { return dropped_; }
    uint64_t torn() const { return torn_; }

private:
    const SignalRing& ring_;
    uint64_t next_;
    uint64_t dropped_ = 0, torn_ = 0;
};

}  // namespace hma
