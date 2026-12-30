// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Distributed/include/ppokit/distributed/work_queue.hpp
 * @brief Numbered items of work given to several computers by packets, each done exactly once.
 * @details Pure bookkeeping: no thread, no clock, no network. Whoever uses it from several threads locks it.
 *
 * @code
 * WorkResults<EpisodeResult> work(episodes);
 * while (auto packet = work.Take(computer, PacketSize(work.Waiting(), threads, allThreads)))
 *     for (std::size_t item : packet->items) work.Accept(packet->number, item, Play(item));
 * work.Lose(computer);                      // it went away: what it had not finished is given again
 * std::vector<EpisodeResult> results = std::move(work).InOrder();   // whoever played them
 * @endcode
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ppokit::distributed::scheduling {

/** @brief Items given together to a computer. */
struct Packet final
{
    /** @brief Never used twice, even for the same items: a late result is recognised by it. */
    std::uint64_t number = 0;
    std::size_t computer = 0;
    /** @brief In increasing order. */
    std::vector<std::size_t> items;
};

/** @brief What becomes of a result. */
enum class Verdict : std::uint8_t
{
    Accepted,
    /** @brief The packet was taken back from its computer: its items were given to another. */
    Late,
    /** @brief The item of this packet already has its result. */
    Duplicate,
    /** @brief No such packet, or the item is not in it. */
    Unknown,
};

/** @brief Which items wait, which are being done and by whom, which are done. */
class WorkQueue final
{
public:
    explicit WorkQueue(std::size_t items);

    /**
     * @brief The next items, lowest numbers first, for `computer`.
     * @param most Items at most; at least one is given.
     * @return Nothing when no item waits: all are done, or being done elsewhere (Done tells).
     */
    std::optional<Packet> Take(std::size_t computer, std::size_t most);

    /** @brief A result for `item` arrived under the number of its packet; only Accepted counts it. */
    Verdict Finish(std::uint64_t packet, std::size_t item);

    /** @brief `computer` went away: what it had not finished waits again. @return How many items. */
    std::size_t Lose(std::size_t computer);

    /** @brief Items that wait for a computer. */
    std::size_t Waiting() const noexcept { return waiting_.size(); }
    std::size_t Finished() const noexcept { return finished_; }
    std::size_t Items() const noexcept { return items_; }
    bool Done() const noexcept { return finished_ == items_; }

private:
    struct Given final
    {
        std::size_t computer = 0;
        std::set<std::size_t> items;
        std::set<std::size_t> open;
        bool taken = false;
    };

    std::size_t items_;
    std::size_t finished_ = 0;
    std::uint64_t next_ = 1;
    std::set<std::size_t> waiting_;
    std::map<std::uint64_t, Given> packets_;
};

/** @brief A WorkQueue that keeps the results, and gives them back in the order of the items. */
template<typename Result>
class WorkResults final
{
public:
    explicit WorkResults(std::size_t items) : queue_(items), results_(items) {}

    std::optional<Packet> Take(std::size_t computer, std::size_t most) { return queue_.Take(computer, most); }

    /** @brief Keeps `result` when it is Accepted, and forgets it otherwise. */
    Verdict Accept(std::uint64_t packet, std::size_t item, Result result)
    {
        Verdict const verdict = queue_.Finish(packet, item);
        if (verdict == Verdict::Accepted) results_[item].emplace(std::move(result));
        return verdict;
    }

    std::size_t Lose(std::size_t computer) { return queue_.Lose(computer); }
    std::size_t Waiting() const noexcept { return queue_.Waiting(); }
    std::size_t Finished() const noexcept { return queue_.Finished(); }
    bool Done() const noexcept { return queue_.Done(); }

    /** @brief The results from item 0 on, once Done. @throws std::logic_error before. */
    std::vector<Result> InOrder() &&
    {
        if (!Done()) throw std::logic_error("the work is not done: its results are not complete");
        std::vector<Result> ordered;
        ordered.reserve(results_.size());
        for (std::optional<Result>& result : results_) ordered.push_back(std::move(*result));
        return ordered;
    }

private:
    WorkQueue queue_;
    std::vector<std::optional<Result>> results_;
};

/**
 * @brief How many items to give to a computer that runs `threads` of the `allThreads` of the job.
 * @details Half of its share of what waits, in whole rounds of its threads: large packets first, which spare
 * messages, small ones at the end, so that the slowest computer does not make the others wait for long.
 */
std::size_t PacketSize(std::size_t waiting, std::size_t threads, std::size_t allThreads) noexcept;

} // namespace ppokit::distributed::scheduling
