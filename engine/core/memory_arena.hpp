#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <concepts>
#include <span>
#include <type_traits>
#include <cassert>
#include <new>

#ifndef NDEBUG
#include <thread>
#endif

namespace holo::core
{
    static constexpr std::size_t k_cache_line = 64U;
    static constexpr std::size_t k_page_size = 4096U;
    static constexpr std::size_t k_arena_align = k_page_size;

    template <typename T>
    concept ArenaAllocatable =
        std::is_trivially_destructible_v<T> &&
        std::is_standard_layout_v<T>;

    [[nodiscard]] constexpr std::size_t align_up(
        std::size_t value,
        std::size_t alignment) noexcept
    {
        assert((alignment & (alignment - 1U)) == 0U);
        return (value + alignment - 1U) & ~(alignment - 1U);
    }

    class MemoryArena final
    {
    public:
        explicit MemoryArena(std::size_t capacity_bytes)
            : capacity_{align_up(capacity_bytes, k_arena_align)}, base_{
                                                                      static_cast<std::byte *>(
                                                                          ::operator new(capacity_, std::align_val_t{k_arena_align}))},
              cursor_{0U}
        {
            std::memset(base_, 0, capacity_);
        }

        ~MemoryArena() noexcept
        {
            ::operator delete(base_, std::align_val_t{k_arena_align});
        }

        MemoryArena(const MemoryArena &) = delete;

        MemoryArena &operator=(const MemoryArena &) = delete;

        MemoryArena(MemoryArena &&) = delete;

        MemoryArena &operator=(MemoryArena &&) = delete;

        // FIX (Finding 5, 2026-09 audit hardening): MemoryArena is, and is
        // meant to remain, a fast single-writer bump allocator -- cursor_
        // is a plain std::size_t with zero synchronization by design, and
        // that is correct as long as exactly one thread ever calls
        // alloc()/alloc_span()/emplace() on a given instance. That
        // invariant held trivially while every construction site was
        // startup-only, single-threaded code. It stops holding the moment
        // a natural-looking refactor spins up one feed-handler thread per
        // venue and has each of them call arena.alloc<T>() on a shared
        // arena at init -- two threads racing on this unsynchronized
        // cursor_ increment don't crash cleanly, they get overlapping
        // return pointers: two live structures silently sharing memory.
        // That is a heap-corruption bug that only manifests as
        // intermittent, unreproducible data corruption under specific
        // interleavings -- the worst possible bug class for a live
        // trading system, because it passes every deterministic backtest.
        //
        // Rather than retrofitting thread-safety onto this type (which
        // would slow down the single-writer fast path for a case that
        // should never happen), this enforces the invariant structurally:
        // the first thread to call alloc() on an instance becomes its
        // permanent owner for the rest of that instance's lifetime, and
        // any later call from a different thread trips an assert in
        // debug builds. Debug-only (NDEBUG-gated) because it exists to
        // catch this during development/testing, not to pay a
        // std::this_thread::get_id() call on the hot allocation path in
        // release builds -- allocation happens at startup only under the
        // "zero allocations after warmup" contract documented elsewhere
        // in this codebase, so release builds get no runtime cost either
        // way. If you genuinely need per-venue/per-thread teardown and
        // reinit, that is a slab/pool allocator with a freelist, not this
        // type -- don't retrofit free() semantics here; build a second
        // allocator for that lifecycle and keep this one exactly as
        // static-lifetime and single-owner as it is now.
#ifndef NDEBUG
        void check_owner_thread() noexcept
        {
            const auto self = std::this_thread::get_id();
            if (owner_ == std::thread::id{})
            {
                owner_ = self; // first caller claims ownership
                return;
            }
            assert(owner_ == self &&
                   "MemoryArena: cross-thread alloc() detected. This arena "
                   "is a single-writer bump allocator by design -- build a "
                   "separate MemoryArena instance per thread/venue instead "
                   "of sharing one across threads.");
        }
#else
        void check_owner_thread() noexcept {}
#endif

        template <ArenaAllocatable T>
        [[nodiscard]] T *alloc(std::size_t count = 1U) noexcept
        {
            check_owner_thread();

            const std::size_t alignment = alignof(T) < k_cache_line
                                              ? alignof(T)
                                              : k_cache_line;
            const std::size_t aligned_cursor = align_up(cursor_, alignment);
            const std::size_t required = sizeof(T) * count;

            if (aligned_cursor + required > capacity_) [[unlikely]]
            {
                return nullptr;
            }

            T *const ptr = reinterpret_cast<T *>(base_ + aligned_cursor);
            cursor_ = aligned_cursor + required;
            return ptr;
        }

        template <ArenaAllocatable T>
        [[nodiscard]] std::span<T> alloc_span(std::size_t count) noexcept
        {
            T *const ptr = alloc<T>(count);
            if (ptr == nullptr) [[unlikely]]
            {
                return {};
            }
            return std::span<T>{ptr, count};
        }

        template <ArenaAllocatable T, typename... Args>
            requires std::is_constructible_v<T, Args...>
        [[nodiscard]] T *emplace(Args &&...args) noexcept
        {
            T *const ptr = alloc<T>(1U);
            if (ptr == nullptr) [[unlikely]]
            {
                return nullptr;
            }
            ::new (ptr) T(static_cast<Args &&>(args)...);
            return ptr;
        }

        // Resets the bump cursor back to zero, reclaiming the whole arena
        // at once (there is no partial free -- see the FIX note above for
        // why that's a deliberate limitation, not an oversight). Also
        // releases ownership, since a reset is a natural point for a new
        // owning thread to take over (e.g. a pooled arena instance being
        // handed to a different worker between backtest runs). If you
        // need a fresh arena on the SAME thread that just reset it,
        // that's still fine -- check_owner_thread() will simply re-claim
        // the same thread id on the next alloc() call.
        void reset() noexcept
        {
            cursor_ = 0U;
#ifndef NDEBUG
            owner_ = std::thread::id{};
#endif
        }

        [[nodiscard]] std::size_t used() const noexcept { return cursor_; }
        [[nodiscard]] std::size_t capacity() const noexcept { return capacity_; }
        [[nodiscard]] std::size_t remaining() const noexcept { return capacity_ - cursor_; }

        [[nodiscard]] double utilization() const noexcept
        {
            return static_cast<double>(cursor_) / static_cast<double>(capacity_);
        }

        [[nodiscard]] const std::byte *base_ptr() const noexcept { return base_; }

    private:
        std::size_t capacity_;
        std::byte *base_;
        std::size_t cursor_;
#ifndef NDEBUG
        std::thread::id owner_{};
#endif
    };
} // namespace holo::core

// Backward-compatibility: holo:: still resolves to holo::core:: for existing code.
namespace holo { using namespace holo::core; }