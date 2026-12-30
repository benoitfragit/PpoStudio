// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Distributed/scheduling/work_queue.cpp
 * @brief The items of a job, from hand to hand.
 */
#include "ppokit/distributed/work_queue.hpp"

#include <algorithm>

namespace ppokit::distributed::scheduling {

WorkQueue::WorkQueue(std::size_t items) : items_(items)
{
    for (std::size_t item = 0; item < items; ++item) waiting_.insert(waiting_.end(), item);
}

std::optional<Packet> WorkQueue::Take(std::size_t computer, std::size_t most)
{
    if (waiting_.empty()) return std::nullopt;
    Packet packet;
    packet.number = next_++;
    packet.computer = computer;
    std::size_t const count = std::min(std::max<std::size_t>(most, 1), waiting_.size());
    packet.items.reserve(count);
    while (packet.items.size() < count)
    {
        packet.items.push_back(*waiting_.begin());
        waiting_.erase(waiting_.begin());
    }
    Given& given = packets_[packet.number];
    given.computer = computer;
    given.items.insert(packet.items.begin(), packet.items.end());
    given.open = given.items;
    return packet;
}

Verdict WorkQueue::Finish(std::uint64_t packet, std::size_t item)
{
    auto const found = packets_.find(packet);
    if (found == packets_.end() || found->second.items.count(item) == 0) return Verdict::Unknown;
    Given& given = found->second;
    if (given.open.erase(item) == 0) return Verdict::Duplicate;
    if (given.taken) return Verdict::Late;
    ++finished_;
    return Verdict::Accepted;
}

std::size_t WorkQueue::Lose(std::size_t computer)
{
    std::size_t lost = 0;
    for (auto& [number, given] : packets_)
    {
        if (given.computer != computer || given.taken) continue;
        given.taken = true;
        waiting_.insert(given.open.begin(), given.open.end());
        lost += given.open.size();
    }
    return lost;
}

std::size_t PacketSize(std::size_t waiting, std::size_t threads, std::size_t allThreads) noexcept
{
    std::size_t const mine = std::max<std::size_t>(threads, 1);
    std::size_t const all = std::max(allThreads, mine);
    double const share = static_cast<double>(waiting) * static_cast<double>(mine) / (2.0 * static_cast<double>(all));
    std::size_t const rounds = static_cast<std::size_t>(share / static_cast<double>(mine));
    return std::max<std::size_t>(rounds, 1) * mine;
}

} // namespace ppokit::distributed::scheduling
