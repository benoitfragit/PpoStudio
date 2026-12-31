// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file src/environment/python_process.hpp
 * @brief A Python program that answers requests on its standard input and output.
 */
#pragma once

#include <chrono>
#include <cstddef>
#include <filesystem>
#include <string>

namespace ppokit::environment::detail {

/**
 * @brief The program and the channel to it. Its error output is that of this process.
 * @details It does not receive Ctrl+C (the training decides when it stops), and ends by itself
 *          when the channel closes, even if this process is killed.
 */
class PythonProcess final
{
public:
    /** @brief What a program that was left may take to end before it is ended. */
    static constexpr std::chrono::milliseconds ClosingTime{2000};

    /** @brief Starts `python -c code`. @throws std::runtime_error when it cannot be started. */
    PythonProcess(std::filesystem::path const& python, std::string const& code);
    /** @brief Leaves, gives the program the rest of its ClosingTime, then ends it. */
    ~PythonProcess();
    PythonProcess(PythonProcess const&) = delete;
    PythonProcess& operator=(PythonProcess const&) = delete;

    /** @brief Closes the channel, the first time, and waits up to `moment` for the program to end. @return True once it has. */
    bool Leave(std::chrono::milliseconds moment) noexcept;

    /** @brief Sends all of `data`. @return False when the program is gone. */
    bool Send(void const* data, std::size_t size) noexcept;
    /** @brief Waits for exactly `size` bytes. @return False when the program ended before. */
    bool Receive(void* data, std::size_t size) noexcept;

private:
    /** @brief When a program that was left has had its ClosingTime. */
    std::chrono::steady_clock::time_point limit_;
#if defined(_WIN32)
    void* process_ = nullptr;
    void* requests_ = nullptr;
    void* answers_ = nullptr;
    /** @brief Ends the program when this process ends, whatever the reason. */
    void* job_ = nullptr;
#else
    int process_ = -1;
    int channel_ = -1;
#endif
};

} // namespace ppokit::environment::detail
