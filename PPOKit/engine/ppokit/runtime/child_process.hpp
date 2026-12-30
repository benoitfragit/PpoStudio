// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file PPOKit/engine/ppokit/runtime/child_process.hpp
 * @brief A program started by this one, that never outlives it, and the pipes to it.
 * @details On Windows it runs in a job object closed with its owner, on Linux in its own process group with a parent-death
 * signal. That signal is sent when the thread that started the program ends: start it from a thread that lives as long
 * as the ChildProcess.
 */
#pragma once

#include <chrono>
#include <cstddef>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace ppokit::runtime {

class ChildProcess final
{
public:
    enum class Streams
    {
        /** @brief What a person would read: both outputs together, and nothing to write to it. */
        Console,
        /** @brief Its input, its output and its errors, each apart: a program that is talked to. */
        Separate,
    };
    enum class Output { Standard, Errors };

    /** @brief A wait that only the end of the program ends. */
    static constexpr std::chrono::milliseconds Forever = std::chrono::hours(24 * 365);

    /**
     * @brief Starts `program` with UTF-8 `arguments` in `folder` (this one's when empty).
     * @details The paths are made absolute first; Windows receives paths and arguments in UTF-16.
     * @throws std::runtime_error when it cannot be started. On Linux a file that is not a program exits with 126 or 127.
     */
    ChildProcess(std::filesystem::path const& program, std::vector<std::string> const& arguments, std::filesystem::path const& folder, Streams streams);
    /** @brief Ends the program and what it started, then closes the pipes: no other thread may still use them. */
    ~ChildProcess();
    ChildProcess(ChildProcess const&) = delete;
    ChildProcess& operator=(ChildProcess const&) = delete;

    /** @brief Its exit code once it ended, 128 and more for a signal; nothing while it runs. Any thread. */
    std::optional<int> ExitCode();

    /** @brief Ends the program and what it started, at once. Any thread. */
    void Kill() noexcept;

    struct Read final
    {
        std::size_t bytes = 0;
        /** @brief Nothing will come any more. */
        bool ended = false;
    };
    /**
     * @brief Reads what is there, at most `size` bytes, once there is something; no byte when `patience` ran out.
     * @details One thread for each output. Errors only with Streams::Separate.
     */
    Read ReadSome(Output output, void* bytes, std::size_t size, std::chrono::milliseconds patience) noexcept;

    /** @brief Writes all of it to the input of the program (Streams::Separate). @return False once it does not read any more. */
    bool Write(void const* bytes, std::size_t size) noexcept;

private:
    struct State;
    std::unique_ptr<State> state_;
};

} // namespace ppokit::runtime
