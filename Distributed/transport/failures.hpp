// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Distributed/transport/failures.hpp
 * @brief The addresses that fail to prove who they are, which wait longer and longer before they are heard again.
 * @details A code has 80 random bits: nobody finds it by trying. This only keeps a computer that tries, or a program gone
 * wrong, from taking the time of this one.
 */
#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <map>
#include <mutex>

namespace ppokit::distributed::transport {

class Failures final
{
public:
    using Clock = std::chrono::steady_clock;

    /** @brief Failures that cost nothing: a person who types a wrong code tries again at once. */
    static constexpr unsigned Free = 5;
    static constexpr std::chrono::seconds LongestWait{300};
    /** @brief Addresses remembered at most: the one heard the longest ago is forgotten first. */
    static constexpr std::size_t Remembered = 256;

    /** @brief Whether this address is heard now. */
    bool Allows(std::uint32_t address, Clock::time_point now = Clock::now()) const;
    /** @brief It failed: beyond Free in a row, it waits 1 s, 2 s, 4 s... */
    void Failed(std::uint32_t address, Clock::time_point now = Clock::now());
    /** @brief It proved who it is: its failures are forgotten. */
    void Succeeded(std::uint32_t address);

private:
    struct Entry final
    {
        unsigned count = 0;
        Clock::time_point last;
        Clock::time_point until;
    };

    mutable std::mutex mutex_;
    std::map<std::uint32_t, Entry> entries_;
};

} // namespace ppokit::distributed::transport
