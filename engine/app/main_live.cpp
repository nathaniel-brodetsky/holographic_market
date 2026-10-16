#include <core/memory_arena.hpp>
#include <core/lockfree_ring_buffer.hpp>
#include <core/lob_core.hpp>
#include <math/cuda_pipeline.cuh>
#include <math/cuda_utils.cuh>
#include <net/binance_feed.hpp>
#include <net/signal_router.hpp>
#include <net/oms_core.hpp>
#include <net/user_data_feed.hpp>
#include <net/binance_gateway.hpp>
#include <net/execution_engine.hpp>
#include <core/latency_trace.hpp>

#include <thread>
#include <iostream>
#include <string>
#include <vector>
#include <chrono>
#include <iomanip>
#include <cstdlib>

#include <boost/asio.hpp>
#include <boost/beast.hpp>
#include <boost/beast/ssl.hpp>
#include <boost/beast/http.hpp>

using namespace holo;
using namespace holo::cuda;
using namespace holo::net;

// Функция для получения ListenKey (нужен для User Data Stream)
std::string fetch_listen_key(const std::string& api_key) {
    namespace beast = boost::beast;
    namespace http = beast::http;
    namespace asio = boost::asio;
    namespace ssl = asio::ssl;

    asio::io_context ioc;
    ssl::context ctx(ssl::context::tlsv12_client);
    ctx.set_default_verify_paths();

    asio::ip::tcp::resolver resolver(ioc);
    beast::ssl_stream<beast::tcp_stream> stream(ioc, ctx);

    auto const results = resolver.resolve("testnet.binancefuture.com", "443");
    beast::get_lowest_layer(stream).connect(results);

    if(!SSL_set_tlsext_host_name(stream.native_handle(), "testnet.binancefuture.com")) {
        throw std::runtime_error("SNI Failed");
    }

    stream.handshake(ssl::stream_base::client);

    http::request<http::empty_body> req{http::verb::post, "/fapi/v1/listenKey", 11};
    req.set(http::field::host, "testnet.binancefuture.com");
    req.set("X-MBX-APIKEY", api_key);

    http::write(stream, req);

    beast::flat_buffer buffer;
    http::response<http::string_body> res;
    http::read(stream, buffer, res);

    beast::error_code ec;
    stream.shutdown(ec);

    std::string body = res.body();
    size_t pos = body.find(R"("listenKey":")");
    if(pos != std::string::npos) {
        pos += 13;
        return body.substr(pos, body.find("\"", pos) - pos);
    }
    throw std::runtime_error("Failed to get listenKey. Response: " + body);
}


void renew_listen_key(const std::string& api_key) {
    namespace beast = boost::beast;
    namespace http = beast::http;
    namespace asio = boost::asio;
    namespace ssl = asio::ssl;

    asio::io_context ioc;
    ssl::context ctx(ssl::context::tlsv12_client);
    ctx.set_default_verify_paths();

    asio::ip::tcp::resolver resolver(ioc);
    beast::ssl_stream<beast::tcp_stream> stream(ioc, ctx);

    auto const results = resolver.resolve("testnet.binancefuture.com", "443");
    beast::get_lowest_layer(stream).connect(results);

    if(!SSL_set_tlsext_host_name(stream.native_handle(), "testnet.binancefuture.com")) {
        throw std::runtime_error("SNI Failed");
    }

    stream.handshake(ssl::stream_base::client);

    http::request<http::empty_body> req{http::verb::put, "/fapi/v1/listenKey", 11};
    req.set(http::field::host, "testnet.binancefuture.com");
    req.set("X-MBX-APIKEY", api_key);

    http::write(stream, req);

    beast::flat_buffer buffer;
    http::response<http::string_body> res;
    http::read(stream, buffer, res);

    beast::error_code ec;
    stream.shutdown(ec);

    if (res.result_int() != 200) {
        throw std::runtime_error("listenKey keepalive failed (status=" +
            std::to_string(res.result_int()) + "): " + res.body());
    }
}

double safe_maker_price(std::string_view symbol, bool is_buy, double touch_price) {
    double tick = 1.0;
    for (int i = 0; i < holo::net::detail::precision_for(symbol).price_decimals; ++i) tick /= 10.0;
    return is_buy ? touch_price - tick : touch_price + tick;
}

int main() {
    // --- 1. CONFIGURATION ---
    // Credentials must never live in source (they end up in git history and
    // in every build artifact). Set these in the environment before
    // starting the process, e.g.:
    //   export HOLO_API_KEY=...
    //   export HOLO_API_SECRET=...
    const char* env_key = std::getenv("HOLO_API_KEY");
    const char* env_secret = std::getenv("HOLO_API_SECRET");
    if (!env_key || !env_secret) {
        std::cerr << "[FATAL] HOLO_API_KEY and HOLO_API_SECRET environment variables must be "
                     "set (do not hardcode credentials in source).\n";
        return 1;
    }
    std::string api_key = env_key;
    std::string api_secret = env_secret;

    const double order_size_usd = 100.0;
    const double max_position_usd = 100'000.0;

    std::cout << "========================================================\n";
    std::cout << "  HOLOGRAPHIC MARKET ARCHITECTURE  v2.0 (Maker OMS)\n";
    std::cout << "========================================================\n";

    // --- 2. MEMORY & DATA STRUCTURES ---
    MemoryArena arena{256U * 1024U * 1024U};
    auto* ring_ptr = arena.emplace<DynamicSpscRingBuffer<holo::core::LobUpdate>>(arena, 1U << 17U);
    auto* lob_ptr = arena.emplace<holo::core::LobSoA>(arena, k_feed_n_instruments, 1U);

    // --- 3. BINANCE MARKET DATA FEED ---
    BinanceFeedHandler feed{*ring_ptr};
    feed.start();
    std::cout << "[INFO] Market data feed started. Warming up (2s)...\n";
    std::this_thread::sleep_for(std::chrono::seconds(2));

    holo::core::LobUpdate u{};
    while (ring_ptr->try_pop(u)) {
        lob_ptr->apply(u);
    }

    // --- 4. CUDA PIPELINE & ROUTER ---
    CudaPipeline pipeline{*lob_ptr, arena, 0};
    SignalRouter router{k_feed_n_instruments};

    // --- 5. ASIO & OMS INITIALIZATION ---
    boost::asio::io_context ioc;
    boost::asio::ssl::context ssl_ctx(boost::asio::ssl::context::tlsv12_client);

    std::string listen_key;
    try {
        listen_key = fetch_listen_key(api_key);
        std::cout << "[INFO] ListenKey acquired.\n";
    } catch (const std::exception& e) {
        std::cerr << "[ERROR] Could not fetch ListenKey: " << e.what() << "\n";
        return 1;
    }

    OMSCore oms;

    // UserDataFeed (Слушает исполнение ордеров по WebSocket)
    UserDataFeed ud_feed(ioc.get_executor(), ssl_ctx, "testnet.binancefuture.com",
                         "stream.binancefuture.com", listen_key, api_key, api_secret, oms);
    ud_feed.start();

    // Шлюз отправки ордеров по WebSocket
    BinanceGateway gateway(ioc.get_executor(), ssl_ctx, api_key, api_secret, oms);
    gateway.start();

    // Мозг: Execution Engine
    ExecutionEngine exec(ioc.get_executor(), oms, gateway);
    exec.start_stale_order_sweeper();

    // FIX (Finding 4, 2026-09 audit hardening): wire UserDataFeed's
    // reconnect/reconciliation halt-resume protocol to ExecutionEngine's
    // existing circuit breaker (force_halt()/reset_halt()) -- see
    // set_halt_callback()'s comment in user_data_feed.hpp for the full
    // rationale. Safe to register here even though ud_feed.start() was
    // already called above: start() only posts a coroutine onto ioc,
    // which does not begin executing until asio_thread calls ioc.run()
    // below -- these callbacks are guaranteed registered well before
    // that.
    ud_feed.set_halt_callback([&](std::string_view reason) {
        exec.force_halt(reason);
    });
    ud_feed.set_resume_callback([&]() {
        exec.reset_halt();
    });

    // FIX: set_margin_call_callback() existed but was never actually
    // wired to anything -- a real MARGIN_CALL event from the exchange
    // was previously only logged loudly (see UserDataFeed::handle_
    // message()), not acted on. A margin call means one or more
    // positions are at genuine liquidation risk; the only sane default
    // is to stop submitting new orders immediately and let a human
    // investigate, exactly like the existing reject-burst circuit
    // breaker already does for a different failure mode.
    ud_feed.set_margin_call_callback([&](std::string_view) {
        exec.force_halt("MARGIN_CALL received from exchange");
    });

    // --- 6. BACKGROUND THREADS ---
    std::thread asio_thread([&ioc]() {
        auto work_guard = boost::asio::make_work_guard(ioc);
        ioc.run();
    });

    std::atomic<bool> shutdown{false};
    std::thread listen_key_keepalive_thread{[&]() {
    // listenKey живёт 60 минут; обновляем раз в 30 — с запасом, если
    // один цикл вдруг сорвётся (сетевой сбой и т.п.).
    const auto interval = std::chrono::minutes(30);
    while (!shutdown.load(std::memory_order_relaxed)) {
        std::this_thread::sleep_for(interval);
        if (shutdown.load(std::memory_order_relaxed)) break;
        try {
            renew_listen_key(api_key);
            std::cerr << "[ListenKeyKeepalive] renewed OK\n";
        } catch (const std::exception& e) {
            std::cerr << "[ListenKeyKeepalive] renew failed: " << e.what()
                      << " -- will retry next cycle\n";
        }
    }
}};
    std::thread pipeline_thread{[&]() { pipeline.run_continuous(shutdown); }};
    std::thread drain_thread{[&]() {
        while(!shutdown.load(std::memory_order_relaxed)) {
            while (ring_ptr->try_pop(u)) {
                const std::uint64_t t_apply_start = holo::core::latency_now_ns();
                lob_ptr->apply(u);
                holo::core::g_latency.record(holo::core::Stage::RingPopToLobApply,
                                              holo::core::latency_now_ns() - t_apply_start);
            }
            std::this_thread::sleep_for(std::chrono::microseconds(200));
        }
    }};

    // Фоновый поток для логирования профита раз в 5 секунд
    std::thread pnl_logger_thread{[&]() {
        while(!shutdown.load(std::memory_order_relaxed)) {
            std::this_thread::sleep_for(std::chrono::seconds(5));
            double total = exec.pnl().total_pnl([&](std::string_view sym) {
                if (sym == "BTCUSDT") return lob_ptr->mid_price(0);
                if (sym == "ETHUSDT") return lob_ptr->mid_price(1);
                if (sym == "SOLUSDT") return lob_ptr->mid_price(2);
                if (sym == "BNBUSDT") return lob_ptr->mid_price(3);
                return 0.0f;
            });
            std::cout << "\n[PNL] Live MTM PnL (Realized + Unrealized): " << std::fixed << std::setprecision(4) << total << " USD | Live Orders in Book: " << oms.live_order_count() << "\n";

            holo::core::g_latency.dump(stdout);
            std::cout << "[ZeroEdgeDiag] longest zero-edge streak: "
                      << pipeline.zero_edge_streak_max() << " ticks ("
                      << (static_cast<double>(pipeline.zero_edge_streak_max()) / 1000.0) << "s @ 1ms/tick), "
                      << "total zero-edge ticks: " << pipeline.zero_edge_ticks_total() << "\n";
        }
    }};

    std::cout << "[INFO] HFT Maker Engine is LIVE and hunting for arbitrage...\n";
    std::uint64_t last_sig_ts = 0;

    // --- 7. MAIN EVENT LOOP ---
    while (true) {
        std::this_thread::sleep_for(std::chrono::milliseconds(2));

        auto sig = pipeline.last_signal();
        if (sig.timestamp_ns != last_sig_ts && sig.timestamp_ns != 0) {
            last_sig_ts = sig.timestamp_ns;

            // Measures ONLY "GPU decided -> main loop noticed", separate
            // from SignalToOrderSend's full "GPU decided -> order
            // dispatched" span -- see core/latency_trace.hpp for why.
            holo::core::g_latency.record(holo::core::Stage::PollWakeToSignalNoticed,
                holo::core::latency_now_ns() - sig.timestamp_ns);

            auto topo = pipeline.last_topology();
            if (topo.n_edges > 0) {
                SignalRouter::TopKBuffer edges{};
                size_t n_routed = router.route(
                    sig,
                    std::span<const float>{topo.harmonic_flow, (size_t)topo.n_edges},
                    std::span<const int>{topo.edge_src, (size_t)topo.n_edges},
                    std::span<const int>{topo.edge_dst, (size_t)topo.n_edges},
                    edges
                );

                // If the engine is halted (circuit breaker) or already at
                // its concurrent-order ceiling, on_signal() would drop
                // every one of these anyway (and already logs a throttled
                // reason for it). Skip the per-edge work, the mid-price
                // lookups, and — most importantly — the "[SIGNAL] Placing
                // Maker Limits" print entirely in that case: printing
                // "Placing" for something that is guaranteed to be dropped
                // is exactly what made the earlier logs look like orders
                // were going out while the whole engine was blocked.
                if (exec.is_halted() || exec.is_at_capacity()) {
                    continue;
                }

                for (size_t i = 0; i < n_routed; ++i) {
                    const auto& edge = edges[i];
                    bool is_long = edge.harmonic_flow > 0.0f;

                    std::string sym1 = std::string(k_symbols_upper[edge.src_instrument]);
                    std::string sym2 = std::string(k_symbols_upper[edge.dst_instrument]);

                    // Проверяем лимиты риска из PnlBook
                    double cur_pos1_qty = std::abs(exec.pnl().snapshot(sym1).qty);
                    if (cur_pos1_qty * lob_ptr->mid_price(edge.src_instrument) > max_position_usd) continue;

                    // Нога 1 (Лимитка в спред)
                    ExecutionEngine::ArbLeg leg1{
                        sym1,
                        is_long ? holo::net::Side::Buy : holo::net::Side::Sell,
                        order_size_usd / lob_ptr->mid_price(edge.src_instrument),
                        safe_maker_price(sym1, is_long,
                            is_long ? lob_ptr->best_bid(edge.src_instrument) : lob_ptr->best_ask(edge.src_instrument))
                    };
                    
                    ExecutionEngine::ArbLeg leg2{
                        sym2,
                        is_long ? holo::net::Side::Sell : holo::net::Side::Buy,
                        order_size_usd / lob_ptr->mid_price(edge.dst_instrument),
                        safe_maker_price(sym2, !is_long,
                            is_long ? lob_ptr->best_ask(edge.dst_instrument) : lob_ptr->best_bid(edge.dst_instrument))
                    };

                    std::cout << "[SIGNAL] S_YM=" << sig.yang_mills_action << " | Placing Maker Limits for " << leg1.symbol << " & " << leg2.symbol << "\n";

                    // sig.timestamp_ns and latency_now_ns() are both
                    // CLOCK_MONOTONIC_RAW (see math/hodge_kernel.cu /
                    // core/latency_trace.hpp) so this is a direct,
                    // comparable measurement -- not two different clocks
                    // glued together. This is the full cost of noticing a
                    // signal exists (bounded below by the GPU pipeline's
                    // own <=1ms poll) plus this loop's own <=2ms poll,
                    // before the order is even dispatched to asio.
                    holo::core::g_latency.record(holo::core::Stage::SignalToOrderSend,
                        holo::core::latency_now_ns() - sig.timestamp_ns);

                    // Запускаем корутину
                    boost::asio::co_spawn(ioc, exec.on_signal(leg1, leg2), boost::asio::detached);
                }
            }
        }
    }

    shutdown = true;
    pipeline_thread.join();
    drain_thread.join();
    pnl_logger_thread.join();
    ioc.stop();
    asio_thread.join();

    return 0;
}