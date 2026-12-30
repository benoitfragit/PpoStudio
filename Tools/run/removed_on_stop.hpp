// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Tools/run/removed_on_stop.hpp
 * @brief A temporary folder that does not outlive a command which Ctrl+C ends at once.
 */
#pragma once

#include "stop_request.hpp"

#include <chrono>
#include <condition_variable>
#include <csignal>
#include <filesystem>
#include <mutex>
#include <system_error>
#include <thread>
#include <utility>

namespace ppokit::tools {

/**
 * @brief While it lives, a stop signal removes a folder, then ends the process as it would have done without this.
 * @details For a command that nothing else stops: it holds the StopSignals, of which there is one at a time. A second signal ends
 * the process at once.
 */
class RemovedOnStop final
{
public:
    explicit RemovedOnStop(std::filesystem::path folder) : folder_(std::move(folder)), watcher_([this] { Watch(); }) {}
    ~RemovedOnStop()
    {
        {
            std::lock_guard<std::mutex> const lock(mutex_);
            over_ = true;
        }
        changed_.notify_all();
        watcher_.join();
    }
    RemovedOnStop(RemovedOnStop const&) = delete;
    RemovedOnStop& operator=(RemovedOnStop const&) = delete;

private:
    void Watch()
    {
        // A signal handler may remove nothing: it raises a flag, read here.
        std::unique_lock<std::mutex> lock(mutex_);
        while (!changed_.wait_for(lock, std::chrono::milliseconds(50), [this] { return over_; }))
        {
            int const signal = StopSignals::Signal();
            if (signal == 0) continue;
            std::error_code ignored;
            std::filesystem::remove_all(folder_, ignored);
            // The handler gave the signal its default action back.
            std::raise(signal);
        }
    }

    std::filesystem::path folder_;
    StopSignals signals_;
    std::mutex mutex_;
    std::condition_variable changed_;
    bool over_ = false;
    std::thread watcher_;
};

} // namespace ppokit::tools
