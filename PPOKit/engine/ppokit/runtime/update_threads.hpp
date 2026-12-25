// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file PPOKit/engine/ppokit/runtime/update_threads.hpp
 * @brief The threads a learner offers to the passes of its updates (ppokit/graph/parallel.hpp).
 * @details A pass is cut into shares (a few per thread) and every thread, the caller's
 * included, takes the next share nobody has taken until none is left. A Run returns when
 * every share is done, not when every thread has shown up: on a machine whose processors are
 * busy elsewhere, a thread that is not scheduled takes nothing and the others do its part, so
 * a pass is never slower than its slowest thread. (StepPool, which steps the environments of
 * a collection, gives each thread its fixed items: right for environments that must stay on
 * their thread, wrong for work any thread can do.) Which thread computes a share changes
 * from one run to the next; what a share computes does not, so the results never do.
 *
 * The threads are created at the first pass that takes them (Start, from ParallelFor): a
 * learner whose networks are too small for threads to pay never creates any. Between two
 * passes they watch for the next one for a short time, then sleep: during a collection they
 * cost nothing.
 *
 * Failures, and what they leave:
 * - the system refuses a thread (std::system_error): Start keeps those started, the caller
 *   takes the shares of the others; results are unchanged (each share computes the same on
 *   any thread);
 * - memory runs out, or the launcher throws anything else: Start throws it, before the pass
 *   begins, inside the update, whose rollback undoes it; the next Start tries again;
 * - the mutex cannot be taken (std::mutex::lock fails only on a system error): Run publishes
 *   the pass without it, a thread about to sleep may then sleep through it, and the caller
 *   takes its shares.
 * Run itself allocates nothing and throws nothing. The destructor and the threads' own
 * loop take the mutex too: there a failure to lock would end the program, as any exception
 * leaving a destructor or a thread.
 *
 * @code
 * runtime::UpdateThreads threads(runtime::UpdateThreadCount(requested));   // requested: 0 for "auto"
 * learner.SetParallel(threads.Parallel());                                 // null on one thread
 * @endcode
 */
#pragma once

#include "ppokit/graph/parallel.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <system_error>
#include <thread>
#include <vector>

#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86)
#include <immintrin.h>
#endif

namespace ppokit::runtime {

/**
 * @brief Threads of an update: `requested`, or one per processor when it is 0 ("auto"), and
 *        never more than the processors (threads beyond them only take turns).
 */
inline std::size_t UpdateThreadCount(std::size_t requested) noexcept
{
    // hardware_concurrency may be 0 (unknown): one thread is then the safe choice.
    std::size_t const hardware = std::max<std::size_t>(1, std::thread::hardware_concurrency());
    return requested == 0 ? hardware : std::min(requested, hardware);
}

class UpdateThreads final : public graph::Parallel
{
public:
    /**
     * @brief Creates the thread `worker` (1 to Threads() - 1) of `threads`, running its loop.
     * @throws std::system_error when the system refuses it; anything else stops Start.
     */
    using Launcher = std::thread (*)(UpdateThreads& threads, std::size_t worker);

    /**
     * @param threads Threads of a pass, the caller's included; one (or zero) for none.
     * @param launcher How Start creates a thread: LaunchWorker; another for tests, to make
     *        the start-up fail.
     */
    explicit UpdateThreads(std::size_t threads, Launcher launcher = &LaunchWorker)
        : threads_(std::min<std::size_t>(std::max<std::size_t>(1, threads), MaximumThreads)),
          shares_(threads_ * SharesPerThread),
          // Threads that outnumber the processors would watch for work in place of those that have some.
          watches_(threads_ <= std::thread::hardware_concurrency()), launcher_(launcher)
    {
    }

    /** @brief The thread `worker` of `threads`, running its loop until the destructor. */
    static std::thread LaunchWorker(UpdateThreads& threads, std::size_t /*worker*/)
    {
        return std::thread(&UpdateThreads::Work, &threads);
    }

    ~UpdateThreads() override
    {
        {
            std::lock_guard<std::mutex> const lock(mutex_);
            stopping_.store(true, std::memory_order_release);
        }
        wake_.notify_all();
        for (std::thread& worker : workers_)
        {
            worker.join();
        }
    }

    /** @brief What a learner offers to its passes: this, or null on one thread. */
    graph::Parallel* Parallel() noexcept { return threads_ > 1 ? this : nullptr; }
    std::size_t Threads() const noexcept { return threads_; }
    /** @brief Threads started besides the caller's (fewer than Threads() - 1 when the system refused some). */
    std::size_t Started() const noexcept { return workers_.size(); }

    std::size_t Shares() const noexcept override { return shares_; }

    /**
     * @brief Starts the threads not started yet (graph::Parallel::Start).
     * @throws std::bad_alloc, or what the launcher throws besides std::system_error: the
     *         threads already started stay, the next call starts the others.
     */
    void Start() override
    {
        if (started_)
        {
            return;
        }
        workers_.reserve(threads_ - 1);
        for (std::size_t worker = workers_.size() + 1; worker < threads_; ++worker)
        {
            // A thread that cannot start leaves fewer of them: the caller takes every share left.
            try
            {
                workers_.push_back(launcher_(*this, worker));
            }
            catch (std::system_error const&)
            {
                break;
            }
        }
        started_ = true;
    }

    /** @brief graph::Parallel::Run: on the threads Start started, the caller's alone before. */
    void Run(Job job, void* context) noexcept override
    {
        // The caller runs shares too: a pass inside one must not ask for the threads again.
        graph::ParallelScope const alone(nullptr);
        job_ = job;
        context_ = context;
        done_.store(0, std::memory_order_relaxed);
        std::uint64_t const run = (state_.load(std::memory_order_relaxed) >> ShareBits) + 1;
        Publish(run);
        TakeShares(run);
        // The shares left are in the hands of threads that are computing them: a short wait.
        for (std::size_t look = 0; done_.load(std::memory_order_acquire) != shares_; ++look)
        {
            if (look < LooksBeforeYielding)
            {
                Relax();
            }
            else
            {
                std::this_thread::yield();
            }
        }
    }

private:
    /** @brief Shares of a pass for each thread: enough for the threads that run to take the part of one that does not. */
    static constexpr std::size_t SharesPerThread = 2;
    /** @brief The low bits of state_ count the shares taken; the others number the run. */
    static constexpr unsigned ShareBits = 16;
    static constexpr std::uint64_t ShareMask = (std::uint64_t{1} << ShareBits) - 1;
    static constexpr std::size_t MaximumThreads = (std::size_t{1} << (ShareBits - 1)) / SharesPerThread;
    /** @brief How long a thread watches for the next pass before it sleeps (the passes of an update follow closely). */
    static constexpr std::chrono::microseconds ActiveWait{200};
    static constexpr int LooksPerClockReading = 32;
    static constexpr std::size_t LooksBeforeYielding = 4096;

    static void Relax() noexcept
    {
#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86)
        _mm_pause();
#else
        std::this_thread::yield();
#endif
    }

    /**
     * @brief Makes run `run` the one in progress and wakes the threads for it.
     * @details The run number changes under the mutex: a thread that just read the former one
     * under the mutex and is about to sleep cannot miss the notification that follows. When
     * the mutex cannot be taken the number changes without it: such a thread sleeps through
     * the run, whose shares the others take, the caller's at least.
     */
    void Publish(std::uint64_t run) noexcept
    {
        try
        {
            std::lock_guard<std::mutex> const lock(mutex_);
            state_.store(run << ShareBits, std::memory_order_release);
        }
        catch (std::system_error const&)
        {
            state_.store(run << ShareBits, std::memory_order_release);
        }
        wake_.notify_all();
    }

    /**
     * @brief Takes and runs shares of run `run` until none is left or another run has begun.
     * @details A share is taken by moving state_ from (run, share) to (run, share + 1) at
     * once: a thread that was late for `run` finds another number and takes nothing. job_ and
     * context_ were written before the number of the run, and stay until all its shares are done.
     */
    void TakeShares(std::uint64_t run) noexcept
    {
        for (;;)
        {
            std::uint64_t state = state_.load(std::memory_order_acquire);
            for (;;)
            {
                if ((state >> ShareBits) != run || (state & ShareMask) >= shares_)
                {
                    return;
                }
                if (state_.compare_exchange_weak(state, state + 1, std::memory_order_acq_rel, std::memory_order_acquire))
                {
                    break;
                }
            }
            job_(context_, static_cast<std::size_t>(state & ShareMask));
            done_.fetch_add(1, std::memory_order_acq_rel);
        }
    }

    /** @brief Body of a thread: shares of every run it is awake for, until the destructor. */
    void Work()
    {
        std::uint64_t seen = 0;
        auto const called = [this, &seen] {
            return stopping_.load(std::memory_order_acquire)
                || (state_.load(std::memory_order_acquire) >> ShareBits) != seen;
        };
        for (;;)
        {
            if (!(watches_ && WatchFor(called)))
            {
                std::unique_lock<std::mutex> lock(mutex_);
                wake_.wait(lock, called);
            }
            if (stopping_.load(std::memory_order_acquire))
            {
                return;
            }
            seen = state_.load(std::memory_order_acquire) >> ShareBits;
            TakeShares(seen);
        }
    }

    /** @brief Watches `ready` for at most ActiveWait, without sleeping. @return Whether it became true. */
    template<typename Ready>
    static bool WatchFor(Ready const& ready) noexcept
    {
        auto const deadline = std::chrono::steady_clock::now() + ActiveWait;
        for (;;)
        {
            for (int look = 0; look < LooksPerClockReading; ++look)
            {
                if (ready())
                {
                    return true;
                }
                Relax();
            }
            if (std::chrono::steady_clock::now() >= deadline)
            {
                return ready();
            }
        }
    }

    std::size_t const threads_;
    std::size_t const shares_;
    /** @brief Whether a thread watches for the next pass before sleeping (read by the threads). */
    bool const watches_;
    Launcher const launcher_;
    std::vector<std::thread> workers_;
    /** @brief Start succeeded: no thread is created after it. */
    bool started_ = false;
    std::mutex mutex_;
    std::condition_variable wake_;
    /** @brief The job of the run in progress: written before its number, read by who took a share of it. */
    Job job_ = nullptr;
    void* context_ = nullptr;
    /** @brief Number of the run in progress and shares of it already taken. */
    std::atomic<std::uint64_t> state_{0};
    /** @brief Shares of the run in progress that are done. */
    std::atomic<std::size_t> done_{0};
    /** @brief Set under mutex_ by the destructor. */
    std::atomic<bool> stopping_{false};
};

} // namespace ppokit::runtime
