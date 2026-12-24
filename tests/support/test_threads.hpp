// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file tests/support/test_threads.hpp
 * @brief Threads for the tests of ppokit/graph/parallel.hpp: a new thread per share at each
 *        Run (slow, and enough to prove that sharing a pass changes no bit of it); and
 *        launchers that make the start-up of runtime::UpdateThreads fail.
 */
#pragma once

#include "ppokit/graph/parallel.hpp"
#include "ppokit/runtime/update_threads.hpp"

#include <cstddef>
#include <exception>
#include <new>
#include <system_error>
#include <thread>
#include <vector>

namespace ppokit::tests {

class TestThreads final : public graph::Parallel
{
public:
    explicit TestThreads(std::size_t shares) : shares_(shares) { others_.reserve(shares_ - 1); }

    std::size_t Shares() const noexcept override { return shares_; }
    /** @brief Runs so far: tells a pass that took the threads from one that stayed on the caller's. */
    std::size_t Runs() const noexcept { return runs_; }

    /** @brief Nothing to start: each run creates its threads. */
    void Start() override {}

    void Run(Job job, void* context) noexcept override
    {
        ++runs_;
        // As the threads of a learner: the caller runs a share and must not ask for them again.
        graph::ParallelScope const alone(nullptr);
        // The last share first, so that the shares do not start in their order.
        for (std::size_t share = shares_; share-- > 1;)
        {
            RunOnThread(job, context, share);
        }
        job(context, 0);
        for (std::thread& other : others_)
        {
            other.join();
        }
        others_.clear();
    }

private:
    /** @brief Runs a share on a new thread, or on the caller's when none can be created. */
    void RunOnThread(Job job, void* context, std::size_t share) noexcept
    {
        try
        {
            others_.emplace_back(job, context, share);
        }
        catch (std::exception const&)
        {
            job(context, share);
        }
    }

    std::size_t shares_;
    std::size_t runs_ = 0;
    /** @brief The threads of the run in progress (room for all, reserved at construction). */
    std::vector<std::thread> others_;
};

/** @brief An UpdateThreads launcher of a system that refuses every thread. */
inline std::thread RefuseEveryThread(runtime::UpdateThreads& /*threads*/, std::size_t /*worker*/)
{
    throw std::system_error(std::make_error_code(std::errc::resource_unavailable_try_again));
}

/** @brief An UpdateThreads launcher of a system that gives one thread, then refuses the others. */
inline std::thread GiveOneThread(runtime::UpdateThreads& threads, std::size_t worker)
{
    if (worker > 1)
    {
        return RefuseEveryThread(threads, worker);
    }
    return runtime::UpdateThreads::LaunchWorker(threads, worker);
}

/** @brief An UpdateThreads launcher that finds no memory for a thread. */
inline std::thread NoMemoryForThreads(runtime::UpdateThreads& /*threads*/, std::size_t /*worker*/)
{
    throw std::bad_alloc();
}

} // namespace ppokit::tests
