// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Tools/run/program_silence.hpp
 * @brief Tells the program of another computer that hangs from one that works: the computer answers for both.
 */
#pragma once

#include "ppokit/distributed/computers.hpp"

#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace ppokit::tools {

/** @brief A program at work says so every second at least. PPOKIT_COMPUTERS_SILENCE, in seconds, is for the tests. */
inline std::chrono::milliseconds AllowedSilence()
{
    char const* const text = std::getenv("PPOKIT_COMPUTERS_SILENCE");
    if (text == nullptr) return std::chrono::seconds(60);
    std::string_view const value(text);
    unsigned seconds = 0;
    auto const read = std::from_chars(value.data(), value.data() + value.size(), seconds);
    if (read.ec != std::errc() || read.ptr != value.data() + value.size() || seconds == 0)
        throw std::runtime_error("PPOKIT_COMPUTERS_SILENCE must be a number of seconds");
    return std::chrono::seconds(seconds);
}

/**
 * @brief Receives what a program says, until it says nothing for too long.
 * @details The bytes of a message on its way are words too: a slow network is no silence. Only the time spent here counts.
 */
class ProgramSilence final
{
public:
    ProgramSilence(distributed::RemoteProgram& program, std::chrono::milliseconds allowed) noexcept
        : program_(program), allowed_(allowed), arrived_(program.ArrivedBytes())
    {
    }

    /** @brief The next message; nothing after `patience`. @throws ComputerLost; std::runtime_error once it was silent for too long. */
    std::optional<distributed::Bytes> Receive(std::chrono::milliseconds patience)
    {
        auto const start = std::chrono::steady_clock::now();
        std::optional<distributed::Bytes> message = program_.Receive(patience);
        std::uint64_t const arrived = program_.ArrivedBytes();
        if (bool const spoke = arrived != std::exchange(arrived_, arrived); message || spoke)
        {
            silent_ = {};
            return message;
        }
        silent_ += std::chrono::steady_clock::now() - start;
        if (silent_ < allowed_) return std::nullopt;
        throw std::runtime_error("it has said nothing for " + std::to_string(std::chrono::duration_cast<std::chrono::seconds>(allowed_).count()) + " s");
    }

private:
    distributed::RemoteProgram& program_;
    std::chrono::milliseconds allowed_;
    std::uint64_t arrived_;
    std::chrono::steady_clock::duration silent_{};
};

} // namespace ppokit::tools
