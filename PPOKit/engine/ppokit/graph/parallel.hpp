// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file PPOKit/engine/ppokit/graph/parallel.hpp
 * @brief Threads for the passes of an update: the same arithmetic, shared between threads.
 * @details A block of ppokit/graph/blocks.hpp computes a batch row after row, and every
 * number it writes is one chain of additions in a fixed order (the sum of an output over its
 * inputs, the gradient of a weight over the rows). Threads may share the chains, never
 * split one: each thread computes whole chains, in their order, into memory no other thread
 * touches. Whatever the number of threads, every output, every gradient and every
 * accumulated parameter gradient is then the same, bit for bit, as on one thread.
 *
 * A learner that owns threads (a Parallel) offers them for the duration of an update with a
 * ParallelScope; a block asks for them with ParallelFor(work), which answers nothing for a
 * pass too small for threads to pay, outside a scope, and on the threads of a Parallel
 * themselves. Without an answer a block runs the plain loop it always ran: a learner that
 * never opens a scope (one thread) executes the same code as before threads existed.
 *
 * Exceptions: what can fail is the start-up of the threads (memory for them, the system
 * refusing one), never a pass. ParallelFor starts the threads it offers (Parallel::Start)
 * before the pass begins: it is not noexcept, and the passes that call it run inside an
 * update, whose rollback (GraphLearner::Update, HostedTrainer::Update for a team) undoes the
 * update a failed start-up interrupts. Parallel::Run, RunRanges and the bodies they run are
 * noexcept: a pass, once started, completes on the threads that run, the caller's alone when
 * no other started, with the same results (each share computes the same whatever thread runs it).
 *
 * @code
 * if (Parallel* const threads = ParallelFor(rows * inputs * outputs))
 * {
 *     RunRanges(*threads, rows, [&](std::size_t first, std::size_t last) noexcept { ... rows first..last ... });
 * }
 * @endcode
 */
#pragma once

#include <cstddef>
#include <type_traits>

namespace ppokit::graph {

/**
 * @brief Threads that run one job together (ppokit/runtime/update_threads.hpp is the one
 *        implementation; the blocks only see this interface).
 */
class Parallel
{
public:
    /** @brief A job: `context` is the caller's, `share` the part to work on (below Shares()). */
    using Job = void (*)(void* context, std::size_t share) noexcept;

    Parallel() = default;
    Parallel(Parallel const&) = delete;
    Parallel& operator=(Parallel const&) = delete;
    virtual ~Parallel() = default;

    /** @brief Parts a job is run in (one or a few per thread); at least 2. */
    virtual std::size_t Shares() const noexcept = 0;
    /**
     * @brief Starts the threads the following runs share their jobs with, unless started.
     * @details Called by ParallelFor before every pass offered the threads, from the thread
     * that runs them; once it has succeeded it does nothing. A thread the system refuses
     * leaves fewer of them (the caller runs their shares).
     * @throws std::bad_alloc (or what the threads' start-up throws besides a refused thread):
     *         the threads already started stay, the next call starts the others.
     */
    virtual void Start() = 0;
    /**
     * @brief Runs `job(context, share)` once for every share, on any of the threads (the
     *        caller's included), several at a time, and returns when all are done.
     * @details Never throws and allocates nothing: when no other thread runs (none started,
     * or none could), the caller runs every share, which gives the same results. A job must
     * not throw, and must not depend on the thread or the order its shares run in.
     */
    virtual void Run(Job job, void* context) noexcept = 0;
};

namespace detail {

/** @brief The threads offered to the passes of the calling thread; null for none. */
inline Parallel*& OfferedParallel() noexcept
{
    static thread_local Parallel* offered = nullptr;
    return offered;
}

} // namespace detail

/**
 * @brief Multiplications below which a pass stays on the calling thread.
 * @details Handing a pass to threads that are awake costs a few microseconds; a pass of this
 * size takes some tens of them on one thread (64 rows of a dense layer of 64 x 64).
 */
constexpr std::size_t ParallelWorkThreshold = std::size_t{1} << 18;

/**
 * @brief Offers `threads` to the passes the calling thread runs until the scope ends; null
 *        withdraws the offer (the threads of a Parallel run their shares under such a scope).
 */
class ParallelScope final
{
public:
    explicit ParallelScope(Parallel* threads) noexcept : previous_(detail::OfferedParallel())
    {
        detail::OfferedParallel() = threads;
    }
    ~ParallelScope() { detail::OfferedParallel() = previous_; }
    ParallelScope(ParallelScope const&) = delete;
    ParallelScope& operator=(ParallelScope const&) = delete;

private:
    Parallel* previous_;
};

/**
 * @brief The threads offered to a pass of `work` multiplications, started (Parallel::Start);
 *        null when it should run on the caller's alone.
 * @throws What Parallel::Start throws: call it where the pass has not begun, never from a
 *         noexcept function.
 */
inline Parallel* ParallelFor(std::size_t work)
{
    Parallel* const threads = work >= ParallelWorkThreshold ? detail::OfferedParallel() : nullptr;
    if (threads != nullptr)
    {
        threads->Start();
    }
    return threads;
}

/**
 * @brief Runs `body(first, last)` on consecutive ranges that cover `0` to `count`, one per
 *        share of `threads` (a share whose range is empty does nothing).
 * @details Share `s` takes `count * s / shares .. count * (s + 1) / shares`: which thread
 * computes an item changes with the number of threads and from one run to the next, what it
 * computes does not. `body` is noexcept, as Parallel::Run: so is a pass that has begun.
 */
template<typename Body>
void RunRanges(Parallel& threads, std::size_t count, Body&& body) noexcept
{
    static_assert(std::is_nothrow_invocable_v<Body&, std::size_t, std::size_t>,
        "RunRanges: the body of a share must be noexcept");
    struct Ranges final
    {
        std::remove_reference_t<Body>* body;
        std::size_t count;
        std::size_t shares;
    };
    Ranges ranges{&body, count, threads.Shares()};
    threads.Run(
        [](void* context, std::size_t share) noexcept {
            Ranges const& self = *static_cast<Ranges*>(context);
            std::size_t const first = self.count * share / self.shares;
            std::size_t const last = self.count * (share + 1) / self.shares;
            if (first != last)
            {
                (*self.body)(first, last);
            }
        },
        &ranges);
}

} // namespace ppokit::graph
