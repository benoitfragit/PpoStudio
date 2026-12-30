// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Distributed/include/ppokit/distributed/work_queue.hpp
 * @brief Numbered items of work given to several computers by packets, each done exactly once.
 * @details Pure bookkeeping: no thread, no clock, no network. Whoever uses it from several threads locks it.
 *
 * @code
 * WorkResults<EpisodeResult> work(episodes);
 * while (auto packet = work.Take(computer, most))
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
    /** @brief The item already has its result, from this packet or from another one. */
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

    /**
     * @brief An item that another computer has not finished, for `computer` to do as well: the first result counts.
     * @details The last one given to the others, which is the furthest from its end. An item is done by two computers at most.
     * @return Nothing when no such item is left.
     */
    std::optional<Packet> TakeAgain(std::size_t computer);

    /** @brief A result for `item` arrived under the number of its packet; only Accepted counts it. */
    Verdict Finish(std::uint64_t packet, std::size_t item);

    /** @brief `computer` went away: what it had not finished, and nobody else does, waits again. @return How many items. */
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

    /** @brief A new packet of `items` for `computer`. */
    Packet Give(std::size_t computer, std::vector<std::size_t> items);

    std::size_t items_;
    std::size_t finished_ = 0;
    std::uint64_t next_ = 1;
    std::set<std::size_t> waiting_;
    std::map<std::uint64_t, Given> packets_;
    /** @brief The packets with an item that is awaited: those of `packets_` neither finished nor taken back. */
    std::set<std::uint64_t> open_;
    /** @brief For each item, how many computers do it now. */
    std::vector<std::size_t> doing_;
    std::vector<bool> done_;
};

/** @brief A WorkQueue that keeps the results, and gives them back in the order of the items. */
template<typename Result>
class WorkResults final
{
public:
    explicit WorkResults(std::size_t items) : queue_(items), results_(items) {}

    std::optional<Packet> Take(std::size_t computer, std::size_t most) { return queue_.Take(computer, most); }

    std::optional<Packet> TakeAgain(std::size_t computer) { return queue_.TakeAgain(computer); }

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
 * @brief How much work a computer holds, so that its threads never wait for an answer of the main one.
 * @details One item for each of its threads, and as many ahead as it finishes between two of its answers: one when the items are
 * long, so that a slow computer keeps little, and many when they are short, so that a slow network carries few messages.
 */
class WorkAhead final
{
public:
    explicit WorkAhead(std::size_t threads) noexcept;

    /** @brief How many items to add to the `held` ones it has not finished. */
    std::size_t Wanted(std::size_t held) const noexcept;
    /** @brief An answer came, with `finished` items; it still held `held` when it left. */
    void Answered(std::size_t finished, std::size_t held) noexcept;

private:
    std::size_t threads_;
    std::size_t ahead_ = 1;
};

} // namespace ppokit::distributed::scheduling
