// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Distributed/worker/job_program.hpp
 * @brief The program started for a main computer: its messages go to the channel, its error output is kept.
 */
#pragma once

#include "ppokit/runtime/child_process.hpp"
#include "transport/channel.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace ppokit::distributed::worker {

/** @brief Killed with this object, which is to be made and destroyed by the same thread. */
class JobProgram final
{
public:
    /** @brief The end of the error output sent to the main computer when the program ends. */
    static constexpr std::size_t KeptLog = 32768;

    struct Command final
    {
        std::filesystem::path program;
        std::vector<std::string> arguments;
        std::filesystem::path folder;
        /** @brief Where its error output is written, for the user of this computer; a former one is replaced. */
        std::filesystem::path log;
    };

    /**
     * @param number What the main computer calls it.
     * @param channel Outlives this object. Once the program ended by itself, Ended is sent on it.
     * @throws std::runtime_error when it cannot be started.
     */
    JobProgram(Command const& command, std::uint32_t number, transport::Channel& channel);
    ~JobProgram();
    JobProgram(JobProgram const&) = delete;
    JobProgram& operator=(JobProgram const&) = delete;

    std::uint32_t Number() const noexcept { return number_; }
    /** @brief Gives it a message; waits while it does not read, so that the main computer waits too. Lost once it ended. */
    void Give(Bytes message);

private:
    void WriteInput();
    void ReadOutput();
    void ReadErrors();
    /** @brief Fills `bytes`. @return False when the output ends before. */
    bool ReadWhole(std::uint8_t* bytes, std::size_t size);
    /** @brief One read, that ends with the program even when something it started keeps the pipe open. */
    runtime::ChildProcess::Read ReadSome(runtime::ChildProcess::Output output, void* bytes, std::size_t size);
    void Finish(std::string const& problem);

    std::uint32_t const number_;
    transport::Channel& channel_;
    std::ofstream logFile_;
    runtime::ChildProcess process_;
    std::atomic<bool> stopping_{false};
    std::mutex mutex_;
    std::condition_variable changed_;
    std::deque<Bytes> input_;
    std::size_t queued_ = 0;
    bool inputClosed_ = false;
    bool errorsRead_ = false;
    std::string log_;
    std::vector<std::thread> threads_;
};

} // namespace ppokit::distributed::worker
