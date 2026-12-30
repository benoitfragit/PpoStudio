// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Tools/tests/run/campaign_player_tests.cpp
 * @brief The campaign of a suite on several threads: the results of one thread, whatever their
 *        number; the failure of the first group that fails; a stop and a pause heard by every
 *        thread; environments created and destroyed alone; and a report that refuses groups that
 *        are missing, given twice or not whole.
 */
#include "instance_gate.hpp"
#include "reach_campaign.hpp"
#include "ppokit/runtime/step_pool.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <sys/resource.h>
#endif

namespace {

using namespace ppokit;
using namespace ppokit::test;

void ThreadsChangeNothing(Fixture& fixture)
{
    // The environment refuses to be created, and says it was destroyed, while another one is called.
    fs::path const project = fixture.setup.project.root;
    std::ofstream(project / "watch-creation.fixture") << "";
    eval::EvaluationSuite const suite = MakeSuite(fixture.setup, 9, 3);
    tools::Campaign const campaign{fixture.setup, suite, {}, {2.0, 1.0, 0.5}, tools::CurriculumEvaluationContext{"far", "{}", 1}};
    TestControl control;
    std::string const alone = TextOf(tools::PlayCampaign(campaign, fixture.Players(), 1, control));
    Check(fixture.opened == 0 && Contains(alone, "\"far\""), "one thread opens no other policy: " + alone);
    std::size_t const processors = std::max(1U, std::thread::hardware_concurrency());
    for (std::size_t const threads : {std::size_t{2}, std::size_t{4}, std::size_t{9}, processors + 3, std::size_t{40}})
    {
        fixture.opened = 0;
        std::string const shared = TextOf(tools::PlayCampaign(campaign, fixture.Players(), threads, control));
        Check(shared == alone, std::to_string(threads) + " threads give the report of one");
        Check(fixture.opened == static_cast<int>(std::min<std::size_t>(threads, 9)) - 1,
            std::to_string(threads) + " threads: one policy for each that has a group to play, not " + std::to_string(fixture.opened));
    }
    Check(TextOf(tools::PlayCampaign(campaign, fixture.Players(), 0, control)) == alone, "auto gives the report of one thread");
    Check(!fs::exists(project / "destroyed-during-a-call.txt"), "an environment is destroyed while no other one is called");
    fs::remove(project / "watch-creation.fixture");
}

void GroupsMayBePlayedApart(Fixture& fixture)
{
    eval::EvaluationSuite const suite = MakeSuite(fixture.setup, 5, 2);
    tools::Campaign const campaign{fixture.setup, suite, {}, {}, {}};
    TestControl control;
    std::string const whole = TextOf(tools::PlayCampaign(campaign, fixture.Players(), 1, control));
    auto const play = [&](std::vector<std::size_t> const& groups, std::size_t threads) {
        return tools::PlaySeedGroups(campaign, groups, fixture.Players(), threads, control);
    };
    std::vector<tools::SeedGroupResult> const some = play({1, 4}, 2);
    std::vector<tools::SeedGroupResult> const others = play({0, 2, 3}, 1);
    auto joined = some;
    joined.insert(joined.end(), others.begin(), others.end());
    Check(TextOf(tools::AssembleCampaign(suite, joined)) == whole, "groups played apart give the whole campaign");
    Check(play({}, 4).empty(), "no group, no result");

    auto const refusal = [&suite](std::vector<tools::SeedGroupResult> const& groups) {
        return FailureOf([&] { (void)tools::AssembleCampaign(suite, groups); });
    };
    Check(Contains(refusal(others), "seed 102 is missing"), "a missing group is named: " + refusal(others));
    Check(Contains(refusal({}), "seed 101 is missing"), "a campaign without a group is refused");
    auto twice = joined;
    twice.push_back(some.back());
    Check(Contains(refusal(twice), "seed 105 was given twice"), "a group given twice is named: " + refusal(twice));
    auto last = others;
    last.push_back(some.front());
    Check(Contains(refusal(last), "seed 105 is missing"), "the last group may be missing too: " + refusal(last));
    auto unknown = joined;
    unknown.push_back(some.back());
    unknown.back().group = 5;
    Check(Contains(refusal(unknown), "is not of this suite"), "a group the suite does not have is refused: " + refusal(unknown));
    auto cut = joined;
    cut.front().episodes.pop_back();
    Check(Contains(refusal(cut), "seed 102 does not hold its episodes"), "a group that is not whole is refused: " + refusal(cut));
    auto mixed = joined;
    std::swap(mixed.front().episodes.front().seed, mixed.back().episodes.front().seed);
    Check(Contains(refusal(mixed), "does not hold its episodes"), "a group of other seeds is refused");
    auto silent = joined;
    for (auto& group : silent) group.context.reset();
    Check(Contains(refusal(silent), "what the campaign was played with"), "the first group gives the context");
    Check(!FailureOf([&] { (void)play({1, 1}, 2); }).empty() && !FailureOf([&] { (void)play({2, 5}, 1); }).empty(),
        "groups are distinct seeds of the suite");
}

/** @brief The first group that fails is the one reported, even when a later one failed long before it. */
void TheFirstFailureIsReported(Fixture& fixture)
{
    fs::path const failing = fixture.setup.project.root / "fail-seeds.fixture";
    std::ofstream(failing) << "103 25\n104 1\n106 1\n";
    eval::EvaluationSuite const suite = MakeSuite(fixture.setup, 8, 4);
    tools::Campaign const campaign{fixture.setup, suite, {}, {}, {}};
    TestControl control;
    for (std::size_t const threads : {1, 2, 4, 8, 0})
    {
        for (int run = 0; run < 10; ++run)
        {
            std::string const failure =
                FailureOf([&] { (void)tools::PlayCampaign(campaign, fixture.Players(), threads, control); });
            Check(Contains(failure, "fails at step 25 of seed 103"),
                "the failure of the first group, on " + std::to_string(threads) + " threads: " + failure);
        }
    }
    fs::remove(failing);
}

/** @brief A stop is heard by every thread, also when the caller's has nothing left to play. */
void AStopEndsEveryThread(Fixture& fixture)
{
    eval::EvaluationSuite const suite = MakeSuite(fixture.setup, 4, 1000);
    tools::Campaign const campaign{fixture.setup, suite, {}, {}, {}};
    auto const stops = [&](std::size_t threads, tools::CampaignPlayers const& players, std::function<bool()> const& when) {
        TestControl control(when);
        try
        {
            (void)tools::PlayCampaign(campaign, players, threads, control);
        }
        catch (tools::RunStopped const&)
        {
            return true;
        }
        return false;
    };
    for (std::size_t const threads : {1, 2, 4, 0})
    {
        int asked = 0;
        Check(stops(threads, fixture.Players(), [&] { return ++asked == 50; }),
            "a stop on " + std::to_string(threads) + " threads is no result");
    }
    // One episode for the caller; the other thread would play for minutes.
    eval::EvaluationSuite const pair = MakeSuite(fixture.setup, 2, 1);
    tools::Campaign const slow{fixture.setup, pair, {}, {}, {}};
    std::atomic<bool> playing{false};
    auto const sleepy = [&playing] {
        playing = true;
        std::this_thread::sleep_for(std::chrono::seconds(1));
    };
    // The caller takes its time, between steps that let the other thread in, until that one has a group.
    Walker patient([&playing] { std::this_thread::sleep_for(std::chrono::milliseconds(playing ? 0 : 2)); });
    tools::CampaignPlayers players{patient, fixture.observers};
    players.another = [&] { return tools::CampaignSeat{std::make_unique<Walker>(sleepy), {}}; };
    auto const started = std::chrono::steady_clock::now();
    TestControl control([&] { return std::chrono::steady_clock::now() - started > std::chrono::milliseconds(200); });
    bool stopped = false;
    try
    {
        (void)tools::PlayCampaign(slow, players, 2, control);
    }
    catch (tools::RunStopped const&)
    {
        stopped = true;
    }
    Check(stopped && std::chrono::steady_clock::now() - started < std::chrono::seconds(5),
        "a stop reaches the other threads at their next step once the caller's thread has finished");
}

/** @brief Nobody decides anything while the campaign is paused. */
void APauseHoldsEveryThread(Fixture& fixture)
{
    class Pausing final : public tools::PlayControl
    {
    public:
        explicit Pausing(std::atomic<long>& decisions) : decisions_(decisions) {}
        void WaitForResume() override
        {
            long const before = decisions_;
            std::this_thread::sleep_for(std::chrono::milliseconds(30));
            moved = moved || decisions_ != before;
            ++pauses;
        }
        bool Paused() override { return pauses < 3 && decisions_ > 200 * (pauses + 1); }
        bool moved = false;
        int pauses = 0;

    private:
        std::atomic<long>& decisions_;
    };
    eval::EvaluationSuite const suite = MakeSuite(fixture.setup, 8, 20);
    tools::Campaign const campaign{fixture.setup, suite, {}, {}, {}};
    std::atomic<long> decisions{0};
    Walker counting([&] { ++decisions; });
    tools::CampaignPlayers players{counting, fixture.observers};
    players.another = [&] { return tools::CampaignSeat{std::make_unique<Walker>([&] { ++decisions; }), {}}; };
    Pausing control(decisions);
    (void)tools::PlayCampaign(campaign, players, 4, control);
    Check(control.pauses == 3 && !control.moved, "a pause holds every thread between two steps");
}

/** @brief Groups that come while others are played, one of which stops to matter. */
class ArrivingGroups final : public tools::SeedGroupFeed
{
public:
    /** @param unwanted A group whose result comes from elsewhere as soon as it is taken. */
    ArrivingGroups(std::size_t groups, std::size_t unwanted) : groups_(groups), unwanted_(unwanted) {}
    std::size_t Most() const noexcept override { return groups_; }
    std::optional<std::size_t> Take(std::chrono::milliseconds) override
    {
        std::lock_guard<std::mutex> const lock(mutex_);
        // Every other time, nothing has come.
        if (++asked_ % 2 == 1 || next_ == groups_) return std::nullopt;
        return next_++;
    }
    bool Ended() const noexcept override { return ended && given == groups_ - 1; }
    bool Wanted(std::size_t group) const noexcept override { return group != unwanted_; }
    void Give(tools::SeedGroupResult result) override
    {
        std::lock_guard<std::mutex> const lock(mutex_);
        results.push_back(std::move(result));
        ++given;
    }

    /** @brief Whether it ends once every result is there. */
    bool ended = true;
    std::vector<tools::SeedGroupResult> results;
    std::atomic<std::size_t> given{0};

private:
    std::size_t const groups_;
    std::size_t const unwanted_;
    std::mutex mutex_;
    std::size_t asked_ = 0;
    std::size_t next_ = 0;
};

void GroupsMayArriveMeanwhile(Fixture& fixture)
{
    eval::EvaluationSuite const suite = MakeSuite(fixture.setup, 9, 2);
    tools::Campaign const campaign{fixture.setup, suite, {}, {}, {}};
    TestControl control;
    std::vector<tools::SeedGroupResult> const alone = tools::PlaySeedGroups(campaign, tools::AllSeedGroups(suite), fixture.Players(), 1, control);
    std::string const expected = TextOf(tools::AssembleCampaign(suite, alone));
    for (std::size_t const threads : {1, 2, 4})
    {
        ArrivingGroups feed(9, 3);
        tools::PlaySeedGroups(campaign, feed, fixture.Players(), threads, control);
        Check(std::none_of(feed.results.begin(), feed.results.end(), [](auto const& result) { return result.group == 3; }), "a group of no use is left");
        feed.results.push_back(alone[3]);
        Check(TextOf(tools::AssembleCampaign(suite, std::move(feed.results))) == expected, "the thread that left it plays the following ones");

        // Nothing comes any more, and nothing says that it is the end.
        ArrivingGroups endless(9, 9);
        endless.ended = false;
        TestControl stopping([&] { return endless.given == 9; });
        bool stopped = false;
        try
        {
            tools::PlaySeedGroups(campaign, endless, fixture.Players(), threads, stopping);
        }
        catch (tools::RunStopped const&)
        {
            stopped = true;
        }
        Check(stopped, "a stop is heard while every thread waits for a group");
        std::ofstream(fixture.setup.project.root / "fail-seeds.fixture") << "105 1\n";
        ArrivingGroups failing(9, 9);
        failing.ended = false;
        Check(Contains(FailureOf([&] { tools::PlaySeedGroups(campaign, failing, fixture.Players(), threads, control); }), "seed 105"),
            "so is a failure");
        fs::remove(fixture.setup.project.root / "fail-seeds.fixture");
    }
}

void SomeCampaignsStayOnOneThread(Fixture& fixture, Fixture& serial, fs::path const& root)
{
    eval::EvaluationSuite const suite = MakeSuite(fixture.setup, 4, 2);
    eval::EvaluationSuite const shared = MakeSuite(fixture.setup, 4, 2, true);
    auto const why = [](Fixture& of, eval::EvaluationSuite const& played, tools::CampaignPlayers const& players) {
        return tools::WhyOneThread({of.setup, played, {}, {}, {}}, players);
    };
    Check(why(fixture, suite, fixture.Players()).empty(), "reach may be played by several threads: " + why(fixture, suite, fixture.Players()));
    Check(Contains(why(fixture, shared, fixture.Players()), "share one environment"), "a suite of one environment stays on one thread");
    Check(Contains(why(serial, suite, serial.Players()), "does not declare parallel instances"), "a library that shares state stays on one thread");
    Check(!why(fixture, suite, {fixture.actor, fixture.observers}).empty(), "a policy that cannot be opened again stays on one thread");
    tools::CampaignPlayers recorded = fixture.Players();
    view::ReplayWriter replay(root / "recorded.ppkr", {{"world", 4, 0}}, 4, 1);
    recorded.recording.replay = &replay;
    Check(Contains(why(fixture, suite, recorded), "recording"), "a recording stays on one thread");
    TestControl control;
    for (auto const& [of, played] : {std::pair<Fixture*, eval::EvaluationSuite const*>{&fixture, &shared}, {&serial, &suite}})
    {
        of->opened = 0;
        tools::Campaign const campaign{of->setup, *played, {}, {}, {}};
        std::string const alone = TextOf(tools::PlayCampaign(campaign, of->Players(), 1, control));
        Check(TextOf(tools::PlayCampaign(campaign, of->Players(), 4, control)) == alone && of->opened == 0,
            "the caller's thread plays such a campaign alone");
    }
    tools::Campaign const together{fixture.setup, shared, {}, {}, {}};
    Check(!FailureOf([&] { (void)tools::PlaySeedGroups(together, {1, 2}, fixture.Players(), 1, control); }).empty(),
        "the seeds of one environment are not played apart");
}

/** @brief A thread without a policy, and threads the system refuses, leave their part to the others. */
void MissingThreadsChangeNothing(Fixture& fixture)
{
    eval::EvaluationSuite const suite = MakeSuite(fixture.setup, 64, 1);
    tools::Campaign const campaign{fixture.setup, suite, {}, {}, {}};
    TestControl control;
    std::string const alone = TextOf(tools::PlayCampaign(campaign, fixture.Players(), 1, control));
    tools::CampaignPlayers players{fixture.actor, fixture.observers};
    players.another = []() -> tools::CampaignSeat { throw std::runtime_error("no policy left"); };
    Check(TextOf(tools::PlayCampaign(campaign, players, 4, control)) == alone, "a thread that cannot open its policy leaves its part");
#if defined(__linux__) && !defined(__SANITIZE_THREAD__) && !defined(__SANITIZE_ADDRESS__)
    // The stacks of 63 threads do not fit in what is left of the address space.
    rlimit former{};
    getrlimit(RLIMIT_AS, &former);
    std::size_t pages = 0;
    std::ifstream("/proc/self/statm") >> pages;
    rlimit limited = former;
    limited.rlim_cur = pages * 4096 + 100U * 1024 * 1024;
    Check(setrlimit(RLIMIT_AS, &limited) == 0, "the address space can be limited");
    bool refused = false;
    try
    {
        runtime::StepPool const pool(64, 64);
    }
    catch (std::system_error const&)
    {
        refused = true;
    }
    std::string const few = TextOf(tools::PlayCampaign(campaign, fixture.Players(), 64, control));
    setrlimit(RLIMIT_AS, &former);
    Check(refused && few == alone, "threads the system refuses change nothing");
#endif
}

} // namespace

int main()
{
    fs::path const root = fs::temp_directory_path() / "ppokit_campaign_player_tests";
    std::error_code ignored;
    fs::remove_all(root, ignored);
    try
    {
        Fixture fixture(MakeSetup(root / "reach", PPOKIT_REACH_ENVIRONMENT, PPOKIT_SHARED_GRAPH_NETWORK));
        Fixture serial(MakeSetup(root / "serial", PPOKIT_REACH_SERIAL_ENVIRONMENT, PPOKIT_SHARED_GRAPH_NETWORK));
        ThreadsChangeNothing(fixture);
        GroupsMayBePlayedApart(fixture);
        TheFirstFailureIsReported(fixture);
        AStopEndsEveryThread(fixture);
        APauseHoldsEveryThread(fixture);
        GroupsMayArriveMeanwhile(fixture);
        SomeCampaignsStayOnOneThread(fixture, serial, root);
        MissingThreadsChangeNothing(fixture);
    }
    catch (std::exception const& failure)
    {
        std::cerr << "FAILED: " << failure.what() << '\n';
        ++failures;
    }
    fs::remove_all(root, ignored);
    if (failures == 0) std::cout << "campaign player tests passed\n";
    return failures == 0 ? 0 : 1;
}
