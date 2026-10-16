#pragma once
// markout_tracker.hpp -- forward-looking, executable-price evaluation of
// backtest signals.
//
// WHY THIS EXISTS
// PnlTracker::record() scores each signal with a formula evaluated at the
// signal instant (tanh(flow) * |z| * sigma, signed by -sign(z)*sign(flow),
// minus spread). No future price enters that formula, so its "PnL", win
// rate and Sharpe describe the formula, not trading. They are kept for
// continuity but must not be quoted as performance.
//
// This tracker instead treats every executed signal as a unit-notional
// pair trade on the ratio s = log(P_dst / P_src) and settles it on prices
// that occur AFTER the signal:
//
//   direction > 0  (expect s to rise):  long dst, short src
//   direction < 0  (expect s to fall):  short dst, long src
//
//   entry  at t_sig + entry_delay : cross the spread on both legs
//   exit   at entry + H           : cross the spread back on both legs
//   net    = gross - 4 * fee_per_fill   (4 taker fills per round trip)
//
// Entry/exit use the first book state at or after the due time (the book
// as it stands when the replay clock passes the due timestamp), so the
// evaluation never looks at data earlier than it could have traded on.
//
// Every trade is evaluated independently at unit notional; overlapping
// trades are not netted. That is the right lens for "does the signal
// predict anything after costs"; a position-level simulator comes later.
//
// Config (env):
//   HOLO_MARKOUT_MS       comma list of horizons in ms   (default 100,500,1000,5000)
//   HOLO_ENTRY_DELAY_MS   signal-to-entry latency in ms   (default 10)
//   HOLO_FEE_BPS_PER_FILL taker fee per fill in bps       (default 1.63 = 6.52 bps
//                         round-turn / 4 fills, per the ALPHAWORX DMA fee sheet)

#include <core/lob_core.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace holo {

class MarkoutTracker {
public:
    struct Config {
        std::vector<std::uint64_t> horizons_ns;
        std::uint64_t              entry_delay_ns{10'000'000ULL};
        double                     fee_bps_per_fill{1.63};
    };

    static Config config_from_env() {
        Config c;
        const char *h = std::getenv("HOLO_MARKOUT_MS");
        std::string hs = h ? h : "100,500,1000,5000";
        std::size_t pos = 0;
        while (pos < hs.size()) {
            const std::size_t comma = hs.find(',', pos);
            const std::string tok = hs.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
            const auto ms = std::strtoull(tok.c_str(), nullptr, 10);
            if (ms > 0ULL) c.horizons_ns.push_back(ms * 1'000'000ULL);
            if (comma == std::string::npos) break;
            pos = comma + 1;
        }
        if (c.horizons_ns.empty()) c.horizons_ns = {100'000'000ULL, 500'000'000ULL,
                                                    1'000'000'000ULL, 5'000'000'000ULL};
        std::sort(c.horizons_ns.begin(), c.horizons_ns.end());
        if (const char *d = std::getenv("HOLO_ENTRY_DELAY_MS"))
            c.entry_delay_ns = std::strtoull(d, nullptr, 10) * 1'000'000ULL;
        if (const char *f = std::getenv("HOLO_FEE_BPS_PER_FILL")) {
            try { c.fee_bps_per_fill = std::stod(f); } catch (...) {}
        }
        return c;
    }

    explicit MarkoutTracker(Config cfg)
        : cfg_{std::move(cfg)}
        , exits_(cfg_.horizons_ns.size())
        , stats_(cfg_.horizons_ns.size()) {}

    const Config &config() const noexcept { return cfg_; }

    // Called when PnlTracker executes a signal. now_ns = replay clock
    // (timestamp of the last applied book update).
    void open(int src, int dst, float direction, std::uint64_t now_ns) {
        if (direction == 0.0F) return;
        pending_entry_.push_back(Pending{src, dst, direction > 0.0F ? 1 : -1,
                                         now_ns, now_ns + cfg_.entry_delay_ns});
        ++opened_;
    }

    // Called after every applied book update, with that update's timestamp.
    void on_update(const LobSoA &lob, std::uint64_t now_ns) {
        while (!pending_entry_.empty() && pending_entry_.front().due_ns <= now_ns) {
            const Pending p = pending_entry_.front();
            pending_entry_.pop_front();
            Leg e{};
            if (!snapshot(lob, p.src, p.dst, e)) { ++invalid_quotes_; continue; }
            const std::uint64_t entry_ts = now_ns;
            for (std::size_t h = 0; h < exits_.size(); ++h)
                exits_[h].push_back(Open{p, e, entry_ts, entry_ts + cfg_.horizons_ns[h]});
        }
        for (std::size_t h = 0; h < exits_.size(); ++h) {
            auto &q = exits_[h];
            while (!q.empty() && q.front().due_ns <= now_ns) {
                settle(lob, h, q.front(), now_ns);
                q.pop_front();
            }
        }
    }

    void print_report() const {
        std::puts("\n══════════════════════════════════════════════════════════════════════");
        std::puts("  MARK-OUT REPORT (forward prices, both legs cross the spread, fees)");
        std::puts("══════════════════════════════════════════════════════════════════════");
        std::printf("  Trades opened      : %llu   (entry delay %.0f ms, fee %.2f bps/fill x4)\n",
                    static_cast<unsigned long long>(opened_),
                    static_cast<double>(cfg_.entry_delay_ns) / 1e6, cfg_.fee_bps_per_fill);
        std::printf("  Invalid quotes     : %llu   (no bid/ask at entry)\n",
                    static_cast<unsigned long long>(invalid_quotes_));
        std::puts("  ----------------------------------------------------------------------");
        std::puts("  Horizon   Trades   Gross(bps)  Net(bps)   Std(bps)  Win%   Sharpe  SumNet(bps)");
        for (std::size_t h = 0; h < stats_.size(); ++h) {
            const auto &s = stats_[h];
            const double n  = static_cast<double>(s.n);
            if (s.n == 0) {
                std::printf("  %6.0fms  %7d\n", static_cast<double>(cfg_.horizons_ns[h]) / 1e6, 0);
                continue;
            }
            const double mg = s.sum_gross / n;
            const double mn = s.sum_net / n;
            const double var = s.sum_net2 / n - mn * mn;
            const double sd = var > 0.0 ? std::sqrt(var) : 0.0;
            std::printf("  %6.0fms  %7llu  %10.4f  %9.4f  %9.4f  %5.1f  %7.4f  %11.2f\n",
                        static_cast<double>(cfg_.horizons_ns[h]) / 1e6,
                        static_cast<unsigned long long>(s.n), mg, mn, sd,
                        100.0 * static_cast<double>(s.wins) / n,
                        sd > 0.0 ? mn / sd : 0.0, s.sum_net);
        }
        std::puts("  ----------------------------------------------------------------------");
        std::uint64_t locked = 0, total = 0;
        for (const auto &s : stats_) { locked += s.locked_or_crossed; total += s.n; }
        const double frac = total ? 100.0 * static_cast<double>(locked) / static_cast<double>(total) : 0.0;
        std::printf("  Locked/crossed quotes at entry or exit: %llu of %llu settlements (%.1f%%)\n",
                    static_cast<unsigned long long>(locked), static_cast<unsigned long long>(total), frac);
        if (frac > 1.0) {
            std::puts("  [WARN] Input quotes are frequently locked (bid==ask) or crossed (bid>ask).");
            std::puts("         This is the signature of quotes synthesised from trades, not a real");
            std::puts("         order book. Those settlements are valued at mid on both sides (no");
            std::puts("         spread cost), so Gross/Net above are OPTIMISTIC. Use recorded");
            std::puts("         bookTicker/depth data for a decision-grade result.");
        }
        std::size_t unresolved = pending_entry_.size();
        for (const auto &q : exits_) unresolved += q.size();
        std::printf("  Unresolved at EOF  : %zu (entry or exit due after the last row)\n", unresolved);
        std::puts("══════════════════════════════════════════════════════════════════════\n");
    }

    void flush_csv(const std::string &dir) const {
        std::filesystem::create_directories(dir);
        std::ofstream f(dir + "/markout_trades.csv", std::ios::trunc);
        if (!f) { std::fputs("[ERROR] Cannot open markout_trades.csv\n", stderr); return; }
        f << "signal_ts_ns,entry_ts_ns,exit_ts_ns,horizon_ms,src,dst,direction,"
             "gross_bps,net_bps,locked_or_crossed\n";
        for (const auto &r : rows_) {
            f << r.signal_ts << ',' << r.entry_ts << ',' << r.exit_ts << ','
              << r.horizon_ms << ',' << r.src << ',' << r.dst << ',' << r.dir << ','
              << r.gross << ',' << r.net << ',' << (r.locked ? 1 : 0) << '\n';
        }
        std::printf("  [SUCCESS] markout_trades.csv saved (%zu rows)\n", rows_.size());
    }

private:
    struct Pending { int src, dst, dir; std::uint64_t signal_ns, due_ns; };
    struct Leg { double bid_src, ask_src, bid_dst, ask_dst; bool locked; };
    struct Open { Pending p; Leg entry; std::uint64_t entry_ns, due_ns; };
    struct Stat { std::uint64_t n{0}, wins{0}, locked_or_crossed{0};
                  double sum_gross{0}, sum_net{0}, sum_net2{0}; };
    struct Row  { std::uint64_t signal_ts, entry_ts, exit_ts; double horizon_ms;
                  int src, dst, dir; double gross, net; bool locked; };

    // Reads executable prices. Locked/crossed quotes are replaced by mid on
    // both sides and flagged, so they can never manufacture a profit.
    static bool snapshot(const LobSoA &lob, int src, int dst, Leg &out) {
        const auto s = static_cast<std::size_t>(src);
        const auto d = static_cast<std::size_t>(dst);
        double bs = lob.best_bid(s), as = lob.best_ask(s);
        double bd = lob.best_bid(d), ad = lob.best_ask(d);
        if (!(bs > 0.0 && as > 0.0 && bd > 0.0 && ad > 0.0)) return false;
        out.locked = false;
        if (bs >= as) { const double m = 0.5 * (bs + as); bs = as = m; out.locked = true; }
        if (bd >= ad) { const double m = 0.5 * (bd + ad); bd = ad = m; out.locked = true; }
        out.bid_src = bs; out.ask_src = as; out.bid_dst = bd; out.ask_dst = ad;
        return true;
    }

    void settle(const LobSoA &lob, std::size_t h, const Open &o, std::uint64_t now_ns) {
        Leg x{};
        if (!snapshot(lob, o.p.src, o.p.dst, x)) return;
        const Leg &e = o.entry;
        double gross;
        if (o.p.dir > 0) {
            // long dst (buy ask, sell bid later), short src (sell bid, buy ask later)
            gross = std::log(x.bid_dst / e.ask_dst) + std::log(e.bid_src / x.ask_src);
        } else {
            // short dst, long src
            gross = std::log(e.bid_dst / x.ask_dst) + std::log(x.bid_src / e.ask_src);
        }
        gross *= 1e4;
        const double net = gross - 4.0 * cfg_.fee_bps_per_fill;
        auto &s = stats_[h];
        ++s.n;
        if (net > 0.0) ++s.wins;
        const bool locked = e.locked || x.locked;
        if (locked) ++s.locked_or_crossed;
        s.sum_gross += gross; s.sum_net += net; s.sum_net2 += net * net;
        rows_.push_back(Row{o.p.signal_ns, o.entry_ns, now_ns,
                            static_cast<double>(cfg_.horizons_ns[h]) / 1e6,
                            o.p.src, o.p.dst, o.p.dir, gross, net, locked});
    }

    Config                         cfg_;
    std::deque<Pending>            pending_entry_;
    std::vector<std::deque<Open>>  exits_;
    std::vector<Stat>              stats_;
    std::vector<Row>               rows_;
    std::uint64_t                  opened_{0}, invalid_quotes_{0};
};

} // namespace holo
