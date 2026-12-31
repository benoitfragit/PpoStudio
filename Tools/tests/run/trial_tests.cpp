// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Tools/tests/run/trial_tests.cpp
 * @brief Who takes which trial, what becomes of one that is given back, the messages of a trial, and its temporary folder.
 * @details tests/shared_work.py carries out real trials.
 */
#include "temporary_folder.hpp"
#include "trial_messages.hpp"
#include "trial_sharing.hpp"

#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace ppokit;
using namespace std::chrono_literals;

int failures = 0;

void Check(bool condition, std::string const& description)
{
    if (condition) return;
    std::cerr << "FAILED: " << description << '\n';
    ++failures;
}

bool Refused(std::function<void()> const& call)
{
    try
    {
        call();
    }
    catch (std::exception const&)
    {
        return true;
    }
    return false;
}

tools::TrialOutcome Problem(std::string const& problem)
{
    tools::TrialOutcome outcome;
    outcome.problem = problem;
    return outcome;
}

void EachTrialIsDoneOnce()
{
    std::multiset<std::size_t> finished;
    tools::TrialEvents events;
    events.finished = [&](std::size_t trial, tools::TrialOutcome const&) {
        finished.insert(trial);
        return true;
    };
    tools::TrialBoard board(200, events);
    std::vector<std::thread> threads;
    for (int computer = 0; computer < 4; ++computer)
        threads.emplace_back([&board, computer] {
            // Each one goes away once in the middle of a trial, but the first.
            bool leaves = computer != 0;
            while (auto const trial = board.Take("PC-" + std::to_string(computer)))
            {
                if (leaves && *trial % 7 == static_cast<std::size_t>(computer))
                {
                    leaves = false;
                    board.GiveBack(*trial);
                    continue;
                }
                board.Finish(*trial, {});
            }
        });
    for (std::thread& thread : threads) thread.join();
    Check(finished.size() == 200 && std::set<std::size_t>(finished.begin(), finished.end()).size() == 200, "every trial is finished once");
}

void ATrialGivenBackFindsSomeone()
{
    tools::TrialEvents events;
    tools::TrialBoard board(1, events);
    auto const taken = board.Take("PC-Salon");
    std::atomic<bool> found{false};
    std::thread here([&] {
        if (auto const trial = board.Take({}))
        {
            found = true;
            board.Finish(*trial, {});
        }
    });
    std::this_thread::sleep_for(50ms);
    Check(taken && !found && !board.TryTake({}), "nothing waits while another computer does it");
    board.GiveBack(*taken);
    here.join();
    Check(found && !board.Take("PC-Salon"), "it is done here, then nothing is left");
}

void ATrialKeptHereIsForThisComputer()
{
    tools::TrialEvents events;
    tools::TrialBoard board(2, events);
    auto const failed = board.Take("PC-Salon");
    board.KeepHere(*failed);
    auto const other = board.Take("PC-Salon");
    Check(other && *other != *failed && !board.TryTake("PC-Salon"), "another computer does not take it again");
    Check(board.TryTake({}) == failed && !board.TryTake({}), "this one does");
    std::atomic<bool> left{false};
    std::thread there([&] { left = !board.Take("PC-Salon"); });
    board.Finish(*failed, {});
    board.Finish(*other, {});
    there.join();
    Check(left, "the end lets everyone go");
}

void AProblemStartsNoOther()
{
    tools::TrialEvents events;
    events.finished = [](std::size_t, tools::TrialOutcome const& outcome) { return outcome.problem.empty(); };
    tools::TrialBoard board(3, events);
    auto const first = board.Take({});
    auto const second = board.Take({});
    board.Finish(*first, Problem("no disk"));
    Check(!board.Take({}) && !board.TryTake({}), "no other trial is started");
    board.Finish(*second, {});
}

void MessagesTravelExactly()
{
    tools::TrialOrder order;
    order.kind = tools::TrialKind::NextRung;
    order.rules.updates = 18446744073709551615ULL;
    order.rules.suite = "validation";
    order.rules.rankBy = "win.rate";
    order.settings = {"slow", tools::Json::parse(R"({"rate": 0.1, "epochs": 4, "exact": 1.0})")};
    order.settings.values["third"] = 1.0 / 3.0;
    order.weights = {"base", tools::Json::object()};
    order.seed = 4294967295U;
    order.name = "slow__base__seed1";
    distributed::Bytes const contents = tools::OrderContents(order);
    tools::TrialOrder const read = tools::ReadTrialOrder(contents);
    Check(tools::OrderContents(read) == contents && read.kind == order.kind && read.settings.values == order.settings.values
            && read.settings.values.at("third").get<double>() == 1.0 / 3.0 && read.rules.updates == order.rules.updates, "an order travels exactly");
    Check(read.settings.values.at("exact").is_number_float() && read.settings.values.at("epochs").is_number_integer(), "a number keeps its kind");

    editor::TuneSeedScore score;
    score.seed = 3;
    score.meanReturn = 0.1 + 0.2;
    Check(!tools::ReadTrialScore(tools::ScoreContents(score)).score, "a failed seed has no score");
    score.score = 5e-324;
    score.stoppedAt = 12;
    editor::TuneSeedScore const back = tools::ReadTrialScore(tools::ScoreContents(score));
    Check(back.score == score.score && back.meanReturn == score.meanReturn && back.stoppedAt == score.stoppedAt && !back.curriculumCompletedAt, "a score travels exactly");

    distributed::Bytes const message = tools::Encode({tools::TrialMessageKind::Folder, 0x0102030405060708ULL, {1, 2, 3}});
    tools::TrialMessage const opened = tools::ReadTrialMessage(message);
    Check(opened.kind == tools::TrialMessageKind::Folder && opened.trial == 0x0102030405060708ULL && opened.contents == distributed::Bytes{1, 2, 3}, "a message names its trial");
    Check(tools::ReadTrialMessage(tools::Encode({tools::TrialMessageKind::Working, 0, {}})).kind == tools::TrialMessageKind::Working, "a program says that it runs");
    for (std::size_t size = 0; size < message.size() - 3; ++size)
        Check(Refused([&] { tools::ReadTrialMessage(distributed::Bytes(message.begin(), message.begin() + static_cast<std::ptrdiff_t>(size))); }), "a header cut short is refused");
    for (std::size_t const field : {std::size_t{0}, std::size_t{4}, std::size_t{5}})
    {
        distributed::Bytes wrong = message;
        wrong[field] = 9;
        Check(Refused([&] { tools::ReadTrialMessage(wrong); }), "another program, version or kind is refused");
    }
    for (std::string const text : {"", "{}", "[]", R"({"kind": "other"})"})
        Check(Refused([&] { tools::ReadTrialOrder({text.begin(), text.end()}); }) && Refused([&] { tools::ReadTrialScore({text.begin(), text.end()}); }), "contents that are not whole are refused: " + text);
    // Found by the fuzzing: a number that no 64 bits hold has no conversion.
    for (std::string const count : {"2222222222222222222222222", "-1", "0.5", "\"3\""})
    {
        std::string const text = "{\"seed\":0,\"mean_return\":0.0,\"stopped_at\":" + count + "}";
        Check(Refused([&] { tools::ReadTrialScore({text.begin(), text.end()}); }), "a count that is no whole number is refused: " + count);
    }
}

/** @brief A program that is killed leaves its folder: the next one removes it, and no other. */
void AnAbandonedFolderIsRemoved()
{
    namespace fs = std::filesystem;
    std::string const purpose = "test" + std::to_string(std::random_device{}());
    fs::path const abandoned = fs::temp_directory_path() / ("ppokit-" + purpose + "-1-1");
    fs::path const unknown = fs::temp_directory_path() / ("ppokit-" + purpose + "-2-2");
    fs::create_directories(abandoned / "project");
    std::ofstream(abandoned / runtime::WriterLockFileName) << "";
    fs::create_directories(unknown);
    {
        tools::TemporaryFolder const first(purpose);
        Check(!fs::exists(abandoned), "the folder of a program that is gone is removed");
        Check(fs::exists(unknown), "a folder that has no lock yet stays");
        fs::path second;
        {
            tools::TemporaryFolder const other(purpose);
            second = other.Path();
            Check(fs::exists(first.Path()) && fs::exists(second), "a folder in use stays");
        }
        Check(!fs::exists(second), "a folder goes with its object");
    }
    fs::remove_all(unknown);
}

} // namespace

int main()
{
    AnAbandonedFolderIsRemoved();
    EachTrialIsDoneOnce();
    ATrialGivenBackFindsSomeone();
    ATrialKeptHereIsForThisComputer();
    AProblemStartsNoOther();
    MessagesTravelExactly();
    if (failures == 0) std::cout << "trial tests passed\n";
    return failures == 0 ? 0 : 1;
}
