// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Distributed/scheduling/work_queue.cpp
 * @brief The items of a job, from hand to hand.
 */
#include "ppokit/distributed/work_queue.hpp"

#include <algorithm>
#include <utility>

namespace ppokit::distributed::scheduling {

WorkQueue::WorkQueue(std::size_t items) : items_(items), doing_(items, 0), done_(items, false)
{
    for (std::size_t item = 0; item < items; ++item) waiting_.insert(waiting_.end(), item);
}

std::optional<Packet> WorkQueue::Take(std::size_t computer, std::size_t most)
{
    if (waiting_.empty()) return std::nullopt;
    std::size_t const count = std::min(std::max<std::size_t>(most, 1), waiting_.size());
    std::vector<std::size_t> items;
    items.reserve(count);
    while (items.size() < count)
    {
        items.push_back(*waiting_.begin());
        waiting_.erase(waiting_.begin());
    }
    return Give(computer, std::move(items));
}

std::optional<Packet> WorkQueue::TakeAgain(std::size_t computer)
{
    for (auto number = open_.rbegin(); number != open_.rend(); ++number)
    {
        Given const& given = packets_.at(*number);
        if (given.computer == computer) continue;
        for (auto item = given.open.rbegin(); item != given.open.rend(); ++item)
            if (!done_[*item] && doing_[*item] < 2) return Give(computer, {*item});
    }
    return std::nullopt;
}

Packet WorkQueue::Give(std::size_t computer, std::vector<std::size_t> items)
{
    Packet packet;
    packet.number = next_++;
    packet.computer = computer;
    packet.items = std::move(items);
    Given& given = packets_[packet.number];
    given.computer = computer;
    given.items.insert(packet.items.begin(), packet.items.end());
    given.open = given.items;
    for (std::size_t const item : packet.items) ++doing_[item];
    open_.insert(open_.end(), packet.number);
    return packet;
}

Verdict WorkQueue::Finish(std::uint64_t packet, std::size_t item)
{
    auto const found = packets_.find(packet);
    if (found == packets_.end() || found->second.items.count(item) == 0) return Verdict::Unknown;
    Given& given = found->second;
    if (given.open.erase(item) == 0) return Verdict::Duplicate;
    if (given.taken) return Verdict::Late;
    --doing_[item];
    if (given.open.empty()) open_.erase(packet);
    if (done_[item]) return Verdict::Duplicate;
    done_[item] = true;
    ++finished_;
    return Verdict::Accepted;
}

std::size_t WorkQueue::Lose(std::size_t computer)
{
    std::size_t lost = 0;
    for (auto number = open_.begin(); number != open_.end();)
    {
        Given& given = packets_.at(*number);
        if (given.computer != computer)
        {
            ++number;
            continue;
        }
        given.taken = true;
        for (std::size_t const item : given.open)
        {
            if (--doing_[item] != 0 || done_[item]) continue;
            waiting_.insert(item);
            ++lost;
        }
        number = open_.erase(number);
    }
    return lost;
}

WorkAhead::WorkAhead(std::size_t threads) noexcept : threads_(std::max<std::size_t>(threads, 1)) {}

std::size_t WorkAhead::Wanted(std::size_t held) const noexcept
{
    std::size_t const whole = threads_ + ahead_;
    return whole > held ? whole - held : 0;
}

void WorkAhead::Answered(std::size_t finished, std::size_t held) noexcept
{
    // A thread had nothing left: it could have finished more. Else half of the way towards what it needs, and a margin.
    if (held < threads_) ahead_ = std::max(ahead_, 2 * finished);
    else ahead_ = (ahead_ + finished + finished / 2 + 1) / 2;
}

} // namespace ppokit::distributed::scheduling
