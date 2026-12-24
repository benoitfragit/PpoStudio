// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file src/environment/python_process.hpp
 * @brief A Python program that answers requests on its standard input and output.
 */
#pragma once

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
    /** @brief Starts `python -c code`. @throws std::runtime_error when it cannot be started. */
    PythonProcess(std::filesystem::path const& python, std::string const& code);
    /** @brief Closes the channel, leaves the program a moment to end, then ends it. */
    ~PythonProcess();
    PythonProcess(PythonProcess const&) = delete;
    PythonProcess& operator=(PythonProcess const&) = delete;

    /** @brief Sends all of `data`. @return False when the program is gone. */
    bool Send(void const* data, std::size_t size) noexcept;
    /** @brief Waits for exactly `size` bytes. @return False when the program ended before. */
    bool Receive(void* data, std::size_t size) noexcept;

private:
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
