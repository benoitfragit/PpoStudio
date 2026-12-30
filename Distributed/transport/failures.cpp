// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Distributed/transport/failures.cpp
 * @brief Who failed, how often, and until when it waits.
 */
#include "transport/failures.hpp"

#include <algorithm>

namespace ppokit::distributed::transport {

bool Failures::Allows(std::uint32_t address, Clock::time_point now) const
{
    std::lock_guard<std::mutex> const lock(mutex_);
    auto const found = entries_.find(address);
    return found == entries_.end() || now >= found->second.until;
}

void Failures::Failed(std::uint32_t address, Clock::time_point now)
{
    std::lock_guard<std::mutex> const lock(mutex_);
    if (entries_.size() >= Remembered && entries_.count(address) == 0)
        entries_.erase(std::min_element(entries_.begin(), entries_.end(), [](auto const& a, auto const& b) { return a.second.last < b.second.last; }));
    Entry& entry = entries_[address];
    // An address that behaved for as long as the longest wait starts again.
    if (entry.count != 0 && now - entry.last > 2 * LongestWait) entry.count = 0;
    ++entry.count;
    entry.last = now;
    entry.until = now;
    if (entry.count > Free) entry.until += std::min<std::chrono::seconds>(LongestWait, std::chrono::seconds(1U << std::min(entry.count - Free - 1, 10U)));
}

void Failures::Succeeded(std::uint32_t address)
{
    std::lock_guard<std::mutex> const lock(mutex_);
    entries_.erase(address);
}

} // namespace ppokit::distributed::transport
