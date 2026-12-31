// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file tests/computers_tests.cpp
 * @brief The other computers as the studio reads them: the JSON of docs/reference/computers.md, the words made of it, and
 *        the programs started for it, with a ppokit-run that has no network (support/computers_program.cpp).
 */
#include "ppokit/editor/computers.hpp"
#include "ppokit/editor/computers_session.hpp"

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <iterator>
#include <string>
#include <thread>

namespace {

using namespace ppokit;
using editor::ComputerDot;
using editor::ComputersUse;

int failures = 0;

void Check(bool condition, std::string const& description)
{
    if (!condition)
    {
        std::cerr << "FAILED: " << description << '\n';
        ++failures;
    }
}

void WriteFile(std::filesystem::path const& path, std::string const& text) { std::ofstream(path, std::ios::binary) << text; }

std::string ReadFile(std::filesystem::path const& path)
{
    std::ifstream stream(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>()};
}

void WatchedLines()
{
    // The example of the reference, and a second computer that uses all it lends.
    auto const seen = editor::ParseComputersSeen(R"({"schema": "ppokit.computers/1", "event": "state",
        "computers": [{"id": "21fc", "name": "PC-Salon", "state": "busy", "advice": "", "added": true, "enabled": true,
                       "threads": 0, "offered_threads": 16, "address": "192.168.1.21", "variant": "linux-x64", "version": "2.9.0"},
                      {"id": "77aa", "name": "PC-Bureau", "state": "other_version", "advice": "Install 2.9.0 there.", "added": true,
                       "enabled": false, "threads": 4, "offered_threads": 8, "future": [1]},
                      {"id": "88bb", "name": "Portable", "state": "not_added"}],
        "addresses": ["192.168.1.20"], "problem": ""})");
    Check(seen && seen->computers.size() == 3 && seen->addresses == std::vector<std::string>{"192.168.1.20"} && seen->problem.empty(), "a line is read whole");
    if (!seen) return;
    editor::Computer const& salon = seen->computers[0];
    Check(salon.UsedThreads() == 16 && salon.Dot() == ComputerDot::Orange && salon.address == "192.168.1.21", "a computer that lends all its threads, busy");
    editor::Computer const& bureau = seen->computers[1];
    Check(bureau.UsedThreads() == 4 && bureau.Dot() == ComputerDot::Red
            && bureau.StateText() == "It has another version of PPOStudio.\nInstall 2.9.0 there.",
        "the meaning of a dot comes with what to do: " + bureau.StateText());
    Check(seen->Added().size() == 2, "one that was not added is not in the list");
    Check(seen->Summary() == "This computer and PC-Salon", "only the computers used are named: " + seen->Summary());
    Check(editor::ComputersSeen{}.Summary() == "This computer", "alone");
    Check(editor::ParseComputersSeen(R"({"schema":"ppokit.computers/1","event":"state","computers":[{"state":"sleeping","added":7}]})")
                ->computers[0].Dot() == ComputerDot::Grey,
        "a state that is not known, and a value of another type, do not stop the reading");
    for (char const* other : {"", "Listening...", "{", "[1]", R"({"schema":"ppokit.computers/2","event":"state"})",
             R"({"schema":"ppokit.computers/1","event":"later"})"})
        Check(!editor::ParseComputersSeen(other), std::string("ignored: ") + other);
}

void Estimates()
{
    auto const estimate = editor::ParseComputersEstimate(R"({"schema": "ppokit.computers-estimate/1", "speedup": 1.6,
        "sentence": "With PC-Salon: about 1.6x faster.", "needs_random_key": false, "refused": "",
        "computers": [{"id": "", "name": "This computer", "this": true, "environments": 6}, {"id": "21fc", "name": "PC-Salon", "environments": 10}]})");
    Check(estimate && estimate->Text() == "With PC-Salon: about 1.6x faster." && editor::Percentages(estimate->parts) == std::vector<int>{38, 62},
        "an estimate gives its sentence, and parts that add up to 100 %");
    auto const refused = editor::ParseComputersEstimate(
        R"({"schema": "ppokit.computers-estimate/1", "speedup": 1.0, "sentence": "x", "refused": "SAC trains on one computer only."})");
    Check(refused && refused->Text() == "SAC trains on one computer only.", "a refusal is what is said");
    Check(!editor::ParseComputersEstimate("Playing a little on each computer..."), "another line is no estimate");
    auto const explained = editor::ParseComputersEstimate(R"({"schema":"ppokit.computers-estimate/1","sentence":"With PC-Salon: about 1.1x faster. Learning takes 80 %. It stays here.",
        "computers":[{"id":""},{"id":"21fc"}]})");
    Check(explained && explained->Headline() == "With PC-Salon: about 1.1x faster." && explained->Reasons() == "Learning takes 80 %. It stays here.", "one sentence, and why");
    Check(explained && explained->Counts("21fc") && !explained->Counts("99"), "an estimate knows which computers it counts");
    Check(editor::AwaitsPermission("Waiting on PC-Salon: its user must allow 'duel' there.") && !editor::AwaitsPermission("Waiting."), "a question asked on another computer");
    Check(editor::Percentages({{"", "a", 0}, {"", "b", 0}}) == std::vector<int>{0, 0}, "no part of nothing");
}

std::string StatusText(std::string const& computers, std::string const& message = "", double speedup = 1.62)
{
    return R"({"schema":"ppokit.computers-status/1","update":12,"speedup":)" + std::to_string(speedup) + R"(,"message":")" + message
        + R"(","computers":[)" + computers + "]}";
}

void StatusOfATraining(std::filesystem::path const& folder)
{
    std::string const here = R"({"id":"","name":"This computer","this":true,"state":"working","environments":8,"collect_seconds":11.2,"wait_seconds":0.4})";
    std::string const salon = R"({"id":"21fc","name":"PC-Salon","state":"working","environments":8,"collect_seconds":8,"network_seconds":0.5,"wait_seconds":3.1})";
    auto const status = editor::ParseComputersStatus(StatusText(here + "," + salon));
    Check(status && status->Headline() == "1.6x faster with PC-Salon." && status->update == 12, "the gain is said: " + (status ? status->Headline() : ""));
    Check(status && status->Parts() == "This computer 50 %, PC-Salon 50 %. The others wait for this computer.",
        "the parts, then who makes the others wait: " + (status ? status->Parts() : ""));
    Check(status && status->Times() == "This computer: plays 11.2 s, network 0.0 s, waits 0.4 s\nPC-Salon: plays 8.0 s, network 0.5 s, waits 3.1 s",
        "the times: " + (status ? status->Times() : ""));
    std::string const quick = R"({"id":"21fc","name":"PC-Salon","state":"working","environments":8,"collect_seconds":11,"wait_seconds":0.2})";
    Check(editor::ParseComputersStatus(StatusText(here + "," + quick))->Slowest() == nullptr, "a wait nobody would notice is not said");
    Check(editor::ParseComputersStatus(StatusText(here + "," + salon, "", 1.0))->Headline() == "No faster with PC-Salon.", "no gain is said too");
    Check(editor::ParseComputersStatus(StatusText(here + "," + salon, "", 0.0))->Headline() == "Training with PC-Salon.", "nor is one invented");
    std::string const lost = R"({"id":"21fc","name":"PC-Salon","state":"lost","environments":0})";
    auto const alone = editor::ParseComputersStatus(StatusText(here + "," + lost, "PC-Salon is gone. The training goes on here."));
    Check(alone && alone->Headline() == "This computer trains alone." && alone->Parts().empty() && alone->Event() == "PC-Salon is gone."
            && alone->EventDetail() == "The training goes on here.",
        "a computer lost leaves the others at work");

    std::string const idle = R"({"id":"21fc","name":"PC-Salon","state":"idle","environments":0})";
    Check(editor::ParseComputersStatus(StatusText(here + "," + idle))->Headline() == "This computer trains alone: another one would bring nothing here.",
        "a computer left idle is explained");

    editor::ComputersStatusFile absent(folder / "nowhere");
    Check(absent.Read() == nullptr, "without the file there is nothing to say");
    WriteFile(folder / "computers.json", StatusText(here));
    editor::ComputersStatusFile file(folder);
    Check(file.Read() != nullptr && file.Read()->update == 12, "the file is read");
    WriteFile(folder / "computers.json", "{\"schema\":");
    std::this_thread::sleep_for(std::chrono::milliseconds(1100));
    Check(file.Read() != nullptr, "a file that does not read keeps the last status");
    std::filesystem::remove(folder / "computers.json");
    std::this_thread::sleep_for(std::chrono::milliseconds(1100));
    Check(file.Read() == nullptr, "it goes with its file");
}

void CodesAndLaunches()
{
    Check(editor::TypedCode(" k7qm-4txb 9rwd\t2hpc\r\n") == "K7QM4TXB9RWD2HPC", "capitals, spaces and dashes do not matter");
    Check(editor::TypedCode("").empty() && editor::TypedCode("k7!") == "K7!", "what is no code is left to ppokit-run to refuse");
    for (char const* command : {"eval", "tune", "sweep"})
        Check(editor::UseOfComputers(command, true, false) == ComputersUse::Shared, std::string(command) + " is shared whatever the training");
    Check(editor::UseOfComputers("train", true, true) == ComputersUse::Shared, "a training that can be shared is");
    Check(editor::UseOfComputers("train", true, false) == ComputersUse::TrainingNotReady, "one that cannot is said to run here");
    Check(editor::UseOfComputers("train", false, false) == ComputersUse::Alone && editor::UseOfComputers("play", true, true) == ComputersUse::Alone,
        "without other computers, or for another command, nothing changes");
}

/** @brief Polls until `done`, at most 20 s. */
bool Until(editor::ComputersSession& session, std::function<bool()> const& done)
{
    for (int attempt = 0; attempt < 2000; ++attempt)
    {
        session.Poll();
        if (done()) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return false;
}

std::size_t Calls(std::filesystem::path const& folder, std::string const& command)
{
    std::string const log = ReadFile(folder / "calls.log");
    std::size_t count = 0;
    for (std::size_t at = log.find(command); at != std::string::npos; at = log.find(command, at + 1)) ++count;
    return count;
}

void Session(std::filesystem::path const& folder)
{
#if defined(_WIN32)
    _putenv_s("PPOKIT_COMPUTERS_DIR", folder.string().c_str());
#else
    ::setenv("PPOKIT_COMPUTERS_DIR", folder.c_str(), 1);
#endif
    Check(editor::ComputersSession::DefaultListFile() == folder / "computers.json", "the folder of ppokit-run is the one read");
    std::string const salon = R"({"id":"21fc","name":"PC-Salon","state":"ready","offered_threads":16,"address":"192.168.1.21","code":"K7QM4TXB9RWD2HPC"})";
    WriteFile(folder / "network.json", R"({"computers":[)" + salon + R"(],"addresses":["192.168.1.20"]})");

    WriteFile(folder / "no_computers", "");
    editor::ComputersSession older;
    older.SetRunner(PPOKIT_COMPUTERS_PROGRAM);
    for (int turn = 0; turn < 100; ++turn)
    {
        older.Poll();
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    Check(!older.Available(), "a ppokit-run without the command offers nothing");
    std::filesystem::remove(folder / "no_computers");

    editor::ComputersSession session;
    Check(!session.OthersEnabled(), "nothing was added yet");
    session.SetRunner(PPOKIT_COMPUTERS_PROGRAM);
    Check(Until(session, [&] { return session.Available(); }), "a ppokit-run with the command is recognised");
    Check(Calls(folder, "computers watch") == 0, "without listening on the network");
    session.Watch(true);
    Check(Until(session, [&] { return session.Heard(); }) && session.Seen().computers.size() == 1 && session.Seen().Added().empty(), "a computer announces itself");

    session.Request({"add", "WRONGWRONGWRONG2"});
    std::optional<editor::ComputersAnswer> answer;
    auto const answered = [&] { return (answer = session.TakeAnswer()).has_value(); };
    Check(Until(session, answered) && !answer->done
            && answer->text == "None of the computers seen (PC-Salon) has this code: check it on the computer to add.",
        "a wrong code says what to do: " + (answer ? answer->text : ""));
    session.Request({"add", "K7QM4TXB9RWD2HPC"});
    Check(Until(session, answered) && answer->done && answer->text == "PC-Salon is added.", "the right one is added");
    Check(Until(session, [&] { return session.Seen().Added().size() == 1; }) && session.OthersEnabled(), "and is seen as added");

    // Two changes at once: one after the other.
    session.Request({"rename", "21fc", "Salon"});
    session.Request({"disable", "21fc"});
    Check(!session.OthersEnabled(), "a switch follows the click");
    Check(Until(session, answered) && answer->done && Until(session, answered) && answer->done, "both are made");
    Check(Until(session, [&] { return session.Seen().computers[0].name == "Salon" && !session.Seen().computers[0].enabled; }), "and seen");
    session.Request({"enable", "21fc"});
    Check(Until(session, answered) && answer->done, "enabled again");

    WriteFile(folder / "estimate.json", R"({"schema":"ppokit.computers-estimate/1","speedup":1.6,"sentence":"With Salon: about 1.6x faster."})");
    session.Estimate(folder, "one");
    Check(Until(session, [&] { session.Estimate(folder, "one"); return session.Estimated().has_value(); }), "the estimate arrives");
    for (int turn = 0; turn < 20; ++turn) session.Estimate(folder, "one");
    Check(Calls(folder, "computers estimate --project") == 1, "it is asked once");
    session.StopEstimate();
    Check(session.Estimated().has_value(), "a launch does not forget an answer");
    std::filesystem::remove(folder / "estimate.json");
    session.Estimate(folder, "two");
    Check(Until(session, [&] { return !session.EstimateProblem().empty(); }) && session.EstimateProblem() == "The game does not start.",
        "asked again for another state, and a failure is said: " + session.EstimateProblem());

    session.Watch(false);
    Check(session.OthersEnabled() && !session.Heard() && session.Seen().Added().size() == 1
            && session.Seen().Added()[0].state == editor::ComputerState::Unknown,
        "once nobody watches, the list stays, without the states");
    Check(Until(session, [&] { return !session.Watching(); }), "and the program that watched has ended");
    editor::ComputersSession next;
    Check(next.OthersEnabled(), "the next studio knows the list without any program");
    // Another program changes the list: a launch sees it at once, the pages within a second or so.
    std::string const list = ReadFile(folder / "computers.json");
    WriteFile(folder / "computers.json", R"({"schema":"ppokit.paired_computers/1","computers":[]})");
    Check(!next.OthersEnabled(true) && !next.OthersEnabled(), "a launch looks at the list as it is now");
    WriteFile(folder / "computers.json", list);
    Check(Until(next, [&] { return next.OthersEnabled(); }), "a page sees the list change");
}

} // namespace

int main()
{
    std::filesystem::path const folder = std::filesystem::temp_directory_path() / "ppokit_computers_tests";
    std::filesystem::remove_all(folder);
    std::filesystem::create_directories(folder / "status");
    WatchedLines();
    Estimates();
    StatusOfATraining(folder / "status");
    CodesAndLaunches();
    Session(folder);
    std::filesystem::remove_all(folder);
    if (failures != 0) return 1;
    std::cout << "computers checks passed\n";
    return 0;
}
