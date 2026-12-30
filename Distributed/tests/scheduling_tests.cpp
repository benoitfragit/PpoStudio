// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Distributed/tests/scheduling_tests.cpp
 * @brief Work given to computers that break at random: everything is done exactly once, in order. Then environments
 *        shared between unequal computers, against every other sharing.
 */
#include "check.hpp"
#include "ppokit/distributed/environment_shares.hpp"
#include "ppokit/distributed/work_queue.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>

namespace {

using namespace ppokit::distributed::scheduling;
using ppokit::distributed::test::Check;
using ppokit::distributed::test::CheckRefused;

void VerdictsOfResults()
{
    WorkResults<int> work(4);
    auto const first = work.Take(0, 3);
    auto const second = work.Take(1, 3);
    Check(first && first->items == std::vector<std::size_t>{0, 1, 2} && second && second->items == std::vector<std::size_t>{3},
        "items are given in order, and never more than there are");
    Check(!work.Take(2, 1) && !work.Done(), "nothing waits while all is being done, which is not the end");
    Check(work.Accept(first->number, 1, 10) == Verdict::Accepted, "a result is accepted");
    Check(work.Accept(first->number, 1, 11) == Verdict::Duplicate, "once");
    Check(work.Accept(first->number, 3, 0) == Verdict::Unknown, "an item of another packet is refused");
    Check(work.Accept(99, 0, 0) == Verdict::Unknown, "a packet that was never given is refused");
    Check(work.Lose(0) == 2 && work.Waiting() == 2, "a lost computer gives back what it had not finished");
    Check(work.Lose(0) == 0, "once");
    Check(work.Accept(first->number, 0, 12) == Verdict::Late, "its late results are refused");
    CheckRefused<std::logic_error>([&] { (void)std::move(work).InOrder(); }, "not done", "no result before the end");
    auto const again = work.Take(1, 5);
    Check(again && again->items == std::vector<std::size_t>{0, 2} && again->number != first->number,
        "what was lost is given again, under another number");
    Check(work.Accept(again->number, 2, 20) == Verdict::Accepted && work.Accept(again->number, 0, 0) == Verdict::Accepted
            && work.Accept(second->number, 3, 30) == Verdict::Accepted && work.Done(),
        "the work ends");
    Check(std::move(work).InOrder() == std::vector<int>({0, 10, 20, 30}), "the results are in the order of the items");
    Check(WorkQueue(0).Done(), "no work is done work");
}

/** @brief Computers take, finish, repeat themselves, break and come back, in an order drawn from `seed`. */
void RandomFailures(unsigned seed)
{
    std::mt19937 random(seed);
    auto const draw = [&random](std::size_t count) { return static_cast<std::size_t>(random() % count); };
    std::size_t const items = draw(60);
    std::size_t const computers = 1 + draw(5);
    WorkResults<std::size_t> work(items);
    std::vector<int> accepted(items, 0);
    std::vector<std::pair<Packet, std::vector<std::size_t>>> given; // with what is left to answer
    std::vector<Packet> lost;
    std::size_t steps = 0;
    while (!work.Done() && steps++ < 100000)
    {
        std::size_t const computer = draw(computers);
        std::size_t const what = draw(100);
        if (what < 40)
        {
            auto packet = work.Take(computer, 1 + draw(8));
            if (!packet) packet = work.TakeAgain(computer);
            if (packet) given.emplace_back(*packet, packet->items);
        }
        else if (what < 90 && !given.empty())
        {
            auto& [packet, left] = given[draw(given.size())];
            if (left.empty()) continue;
            std::size_t const at = draw(left.size());
            std::size_t const item = left[at];
            left.erase(left.begin() + static_cast<std::ptrdiff_t>(at));
            // Two computers may do the same item: the first result counts.
            Verdict const first = work.Accept(packet.number, item, item * 7);
            Check(first == (accepted[item] == 0 ? Verdict::Accepted : Verdict::Duplicate), "a first result is accepted, and only that one");
            if (first == Verdict::Accepted) ++accepted[item];
            Check(work.Accept(packet.number, item, 0) == Verdict::Duplicate, "a repeated one is not");
        }
        else if (what < 93)
        {
            work.Lose(computer);
            for (auto entry = given.begin(); entry != given.end();)
            {
                if (entry->first.computer != computer) { ++entry; continue; }
                Packet late = entry->first;
                late.items = entry->second;
                lost.push_back(std::move(late));
                entry = given.erase(entry);
            }
        }
        else if (!lost.empty())
        {
            Packet& packet = lost[draw(lost.size())];
            if (packet.items.empty()) continue;
            Check(work.Accept(packet.number, packet.items.back(), 1) == Verdict::Late, "a result of a lost computer is late");
            packet.items.pop_back();
        }
    }
    Check(work.Done(), "the work ends whatever breaks");
    Check(std::all_of(accepted.begin(), accepted.end(), [](int times) { return times == 1; }), "each item is done exactly once");
    std::vector<std::size_t> const results = std::move(work).InOrder();
    bool ordered = results.size() == items;
    for (std::size_t item = 0; ordered && item < items; ++item) ordered = results[item] == item * 7;
    Check(ordered, "the order does not depend on who did what");
}

/** @brief Near the end, what a slow computer has not finished is done by another one as well. */
void WorkDoneTwice()
{
    WorkResults<int> work(3);
    auto const slow = work.Take(1, 2);
    auto const here = work.Take(0, 1);
    auto const again = work.TakeAgain(0);
    Check(again && again->items == std::vector<std::size_t>{1}, "the last item given to another computer");
    Check(work.TakeAgain(0)->items == std::vector<std::size_t>{0} && !work.TakeAgain(0), "then the one before");
    Check(work.TakeAgain(1)->items == std::vector<std::size_t>{2}, "the slow computer may help as well");
    Check(!work.TakeAgain(2), "two computers at most do the same item");
    Check(work.Accept(again->number, 1, 10) == Verdict::Accepted && work.Accept(slow->number, 1, 11) == Verdict::Duplicate, "the first result counts");
    Check(work.Lose(1) == 0 && work.Waiting() == 0, "what another one does already does not wait again");
    Check(work.Lose(0) == 2 && work.Accept(here->number, 2, 0) == Verdict::Late, "what nobody does any more does");
    auto const last = work.Take(2, 5);
    Check(last && last->items == std::vector<std::size_t>{0, 2} && work.Accept(last->number, 0, 0) == Verdict::Accepted
            && work.Accept(last->number, 2, 20) == Verdict::Accepted && work.Done(), "the work ends");
    Check(std::move(work).InOrder() == std::vector<int>({0, 10, 20}), "with the results that counted");
}

/** @brief A computer of `threads` that finishes `finished` items between two answers: how much it ends up holding. */
std::size_t Held(std::size_t threads, std::size_t finished, std::size_t& starved)
{
    WorkAhead ahead(threads);
    std::size_t held = 0;
    for (int answer = 0; answer < 200; ++answer)
    {
        held += ahead.Wanted(held);
        std::size_t const done = std::min(held, finished);
        held -= done;
        if (answer >= 20 && held < threads) ++starved;
        ahead.Answered(done, held);
    }
    return held + ahead.Wanted(held);
}

void AheadOfTheThreads()
{
    std::size_t starved = 0;
    Check(Held(4, 0, starved) == 5 && Held(1, 1, starved) <= 4, "long items: one ahead");
    std::size_t const many = Held(4, 5000, starved);
    Check(many >= 5004 && many < 12000, "short items: what it finishes meanwhile, and not much more: " + std::to_string(many));
    Check(starved == 0, "its threads always have work");
    Check(WorkAhead(0).Wanted(0) == 2 && WorkAhead(2).Wanted(50) == 0, "a computer has a thread, and nothing is added to what is enough");
}

double Slowest(std::vector<ComputerSpeed> const& computers, std::vector<std::size_t> const& counts)
{
    double slowest = 0.0;
    for (std::size_t index = 0; index < computers.size(); ++index)
        slowest = std::max(slowest, CollectionSeconds(computers[index], counts[index]));
    return slowest;
}

/** @brief The best time of every way to share. */
double BestOfAll(std::vector<ComputerSpeed> const& computers, std::vector<std::size_t>& counts, std::size_t index, std::size_t left)
{
    if (index + 1 == computers.size())
    {
        counts[index] = left;
        return Slowest(computers, counts);
    }
    double best = std::numeric_limits<double>::infinity();
    for (std::size_t count = 0; count <= left; ++count)
    {
        counts[index] = count;
        best = std::min(best, BestOfAll(computers, counts, index + 1, left - count));
    }
    return best;
}

void Shares()
{
    auto const same = ShareEnvironments(16, {{1.0, 4, 0.0}, {1.0, 4, 0.0}});
    Check(same.ranges[0].count == 8 && same.ranges[1].first == 8 && same.ranges[1].count == 8 && same.seconds == 2.0,
        "equal computers share equally, by ranges that follow each other");
    auto const twice = ShareEnvironments(12, {{1.0, 1, 0.0}, {0.5, 1, 0.0}});
    Check(twice.ranges[0].count == 4 && twice.ranges[1].count == 8, "a computer twice as fast gets twice as much");
    auto const uneven = ShareEnvironments(7, {{1.0, 2, 0.0}, {1.0, 2, 0.0}});
    Check(uneven.ranges[0].count == 4 && uneven.seconds == 2.0 && CollectionSeconds({1.0, 2, 0.0}, 3) == 1.5 && CollectionSeconds({1.0, 4, 0.0}, 3) == 1.0,
        "threads take turns with their environments; one environment takes its whole time");
    auto const slow = ShareEnvironments(4, {{1.0, 4, 0.0}, {1.0, 4, 3.0}});
    Check(slow.ranges[0].count == 4 && slow.ranges[1].count == 0, "a computer that would slow the whole down gets nothing");
    auto const useless = ShareEnvironments(16, {{1.0, 16, 0.0}, {1.0, 16, 0.0}});
    Check(useless.ranges[1].count == 0 && useless.ranges[1].first == 16, "more cores than environments: the main computer is enough");
    auto const network = ShareEnvironments(8, {{1.0, 2, 0.0}, {1.0, 2, 0.0, 10.0}});
    Check(network.ranges[1].count == 0, "a network too slow for its rows leaves the work here");
    CheckRefused<std::invalid_argument>([] { ShareEnvironments(4, {}); }, "no computer", "no computer is refused");
    CheckRefused<std::invalid_argument>([] { ShareEnvironments(4, {{std::nan(""), 1, 0.0}}); }, "positive finite", "a speed is a number");

    std::mt19937 random(5);
    std::uniform_real_distribution<double> seconds(0.05, 2.0);
    for (int run = 0; run < 300; ++run)
    {
        std::vector<ComputerSpeed> computers;
        for (std::size_t index = 0, count = 1 + random() % 3; index < count; ++index)
            computers.push_back({seconds(random), 1 + random() % 4, index == 0 ? 0.0 : seconds(random), index == 0 ? 0.0 : seconds(random) / 20.0});
        std::size_t const environments = random() % 14;
        EnvironmentShares const shares = ShareEnvironments(environments, computers);
        std::vector<std::size_t> counts(computers.size(), 0);
        double const best = BestOfAll(computers, counts, 0, environments);
        Check(shares.seconds == best, "no other sharing ends earlier");
        std::size_t next = 0;
        for (std::size_t index = 0; index < computers.size(); ++index)
        {
            Check(shares.ranges[index].first == next, "the ranges follow each other");
            next += shares.ranges[index].count;
            counts[index] = shares.ranges[index].count;
        }
        Check(next == environments && Slowest(computers, counts) == shares.seconds, "every environment is played, in the time announced");
    }
}

} // namespace

int main()
{
    VerdictsOfResults();
    for (unsigned seed = 0; seed < 400; ++seed) RandomFailures(seed);
    WorkDoneTwice();
    AheadOfTheThreads();
    Shares();
    return ppokit::distributed::test::Report("scheduling");
}
