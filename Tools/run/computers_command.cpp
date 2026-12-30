// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file tools/computers_command.cpp
 * @brief The words of the command line, the table of a person and the JSON lines of Studio (ppokit.computers/1).
 */
#include "computers_command.hpp"

#include "computers_check.hpp"
#include "trials.hpp"
#include "ppokit/distributed/computer_watch.hpp"
#include "ppokit/schema/program_folder.hpp"
#include "stop_request.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <charconv>
#include <iomanip>
#include <iostream>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace ppokit::tools {
namespace {

using namespace std::chrono_literals;
using distributed::ComputersSeen;
using distributed::ComputerState;
using distributed::PairedComputer;
using distributed::PairedComputers;
using distributed::WatchedComputer;
using Words = std::vector<std::string>;

/** @brief A worker announces itself each second: two announcements, and the time to connect. */
constexpr auto ListPatience = 2500ms;
constexpr auto MeetPatience = 10s;
constexpr auto FirstLook = 1500ms;
constexpr auto WatchPeriod = 500ms;

struct StateName final
{
    ComputerState state;
    char const* json;
    char const* text;
};
constexpr StateName StateNames[] = {
    {ComputerState::Ready, "ready", "ready"},
    {ComputerState::Busy, "busy", "busy"},
    {ComputerState::Offline, "offline", "not there"},
    {ComputerState::NotAdded, "not_added", "not added"},
    {ComputerState::CodeChanged, "code_changed", "its code changed"},
    {ComputerState::OtherVersion, "other_version", "other version"},
    {ComputerState::OtherVariant, "other_variant", "other system"},
};

StateName const& NameOf(ComputerState state)
{
    return *std::find_if(std::begin(StateNames), std::end(StateNames), [&](StateName const& name) { return name.state == state; });
}

std::string JsonLine(ComputersSeen const& seen)
{
    nlohmann::ordered_json line{{"schema", "ppokit.computers/1"}, {"event", "state"}, {"computers", nlohmann::ordered_json::array()},
        {"addresses", seen.addresses}, {"problem", seen.problem}};
    for (WatchedComputer const& computer : seen.computers)
        line["computers"].push_back({{"id", computer.id}, {"name", computer.name}, {"state", NameOf(computer.state).json}, {"advice", computer.advice},
            {"added", computer.added}, {"enabled", computer.enabled}, {"threads", computer.threads}, {"offered_threads", computer.offeredThreads},
            {"address", computer.address}, {"variant", computer.variant}, {"version", computer.version}});
    // The reason of a socket comes from the system, in letters of its own on an old Windows.
    return line.dump(-1, ' ', false, nlohmann::ordered_json::error_handler_t::replace);
}

void PrintTable(ComputersSeen const& seen)
{
    if (!seen.problem.empty()) std::cout << seen.problem << "\n";
    if (seen.computers.empty() && seen.problem.empty())
    {
        std::cout << "No computer is added, and none announces itself. Start ppokit-worker on another one, then: ppokit-run computers add CODE\n";
        if (!seen.addresses.empty()) std::cout << "Addresses of this computer, for a worker that does not find it:";
        for (std::string const& address : seen.addresses) std::cout << " " << address;
        std::cout << std::endl;
        return;
    }
    std::size_t width = 4;
    for (WatchedComputer const& computer : seen.computers) width = std::max(width, computer.name.size());
    for (WatchedComputer const& computer : seen.computers)
    {
        std::cout << std::left << std::setw(static_cast<int>(width) + 2) << computer.name << NameOf(computer.state).text;
        if (computer.added && !computer.enabled) std::cout << ", disabled";
        std::size_t const threads = computer.threads == 0 ? computer.offeredThreads : std::min(computer.threads, std::max<std::size_t>(computer.offeredThreads, 1));
        if (computer.offeredThreads != 0) std::cout << ", " << threads << " of " << computer.offeredThreads << " threads, " << computer.address;
        if (!computer.advice.empty()) std::cout << "\n    " << computer.advice;
        std::cout << "\n";
    }
    std::cout << std::flush;
}

int Watch(bool json)
{
    StopSignals const signals;
    distributed::ComputerWatch watch;
    std::optional<ComputersSeen> shown;
    // Nobody reads any more: Studio is gone.
    while (!StopSignals::Requested() && std::cout)
    {
        // First the time to hear each computer once: those that are there are not shown away.
        ComputersSeen const seen = watch.Look(shown ? WatchPeriod : FirstLook);
        if (shown == seen) continue;
        if (json) std::cout << JsonLine(seen) << std::endl;
        else
        {
            if (shown) std::cout << "\n";
            PrintTable(seen);
        }
        shown = seen;
    }
    return 0;
}

distributed::ProgressListener Interruptible()
{
    distributed::ProgressListener listener;
    listener.stopping = [] { return StopSignals::Requested(); };
    return listener;
}

int Add(Words words)
{
    std::string name;
    auto const option = std::find(words.begin(), words.end(), "--name");
    if (option != words.end())
    {
        if (std::next(option) == words.end()) throw std::invalid_argument("--name needs a value");
        name = *std::next(option);
        words.erase(option, option + 2);
    }
    // A code typed with spaces comes in several words.
    std::string code;
    for (std::string const& word : words) code += word;
    if (code.empty()) throw std::invalid_argument("expected the code that ppokit-worker shows: ppokit-run computers add CODE");
    StopSignals const signals;
    PairedComputers paired;
    PairedComputer const computer = distributed::AddComputer(paired, code, name, MeetPatience, Interruptible());
    std::cout << computer.name << " is added.\n";
    return 0;
}

int Test(std::string const& name)
{
    StopSignals const signals;
    PairedComputers paired;
    distributed::ComputerMeasure const measure = distributed::MeasureComputer(paired, name, MeetPatience, Interruptible());
    std::cout << measure.name << ": " << std::fixed << std::setprecision(2) << static_cast<double>(measure.latency.count()) / 1000.0 << " ms round trip, "
              << std::setprecision(0) << measure.sendMebibytesPerSecond << " MiB/s sent, " << measure.receiveMebibytesPerSecond << " MiB/s received\n";
    return 0;
}

std::size_t ParseCount(std::string const& text, char const* expected)
{
    std::size_t count = 0;
    auto const read = std::from_chars(text.data(), text.data() + text.size(), count);
    if (read.ec != std::errc() || read.ptr != text.data() + text.size() || count > 65535)
        throw std::invalid_argument(std::string("expected ") + expected + ", not '" + text + "'");
    return count;
}

/** @brief Without a project, the example that every package holds. */
int Check(Words const& words, char const* program)
{
    ComputersCheck check;
    check.project = schema::ProgramFolder() / ".." / "share" / "PPOStudio" / "examples" / "pong";
    check.example = std::find(words.begin(), words.end(), "--project") == words.end();
    check.report = "two-computers-report.txt";
    for (std::size_t index = 0; index < words.size(); index += 2)
    {
        if (index + 1 == words.size()) throw std::invalid_argument(words[index] + " needs a value");
        std::string const& value = words[index + 1];
        if (words[index] == "--project") check.project = std::filesystem::u8path(value);
        else if (words[index] == "--report") check.report = std::filesystem::u8path(value);
        else if (words[index] == "--seconds") check.seconds = static_cast<double>(ParseCount(value, "a number of seconds"));
        else throw std::invalid_argument("computers check does not know '" + words[index] + "'");
    }
    return CheckComputers(SelfPath(program), check);
}

std::size_t ParseThreads(std::string const& text) { return text == "all" ? 0 : ParseCount(text, "a number of threads or 'all'"); }

} // namespace

void PrintComputersUsage(std::ostream& stream)
{
    stream << "ppokit-run computers list | watch [--json] | add CODE [--name NAME] | test NAME\n"
              "ppokit-run computers remove NAME | enable NAME | disable NAME | rename NAME NEW_NAME | threads NAME N|all\n"
              "ppokit-run computers estimate --project DIR [--threads auto|N] [--json]\n"
              "ppokit-run computers check [--project DIR] [--report FILE] [--seconds N]\n";
}

int RunComputers(int argc, char** argv)
{
    Words words(argv + std::min(argc, 2), argv + argc);
    std::string const command = words.empty() ? "list" : words.front();
    if (!words.empty()) words.erase(words.begin());
    auto const expect = [&](std::size_t count) {
        if (words.size() == count) return;
        std::ostringstream usage;
        PrintComputersUsage(usage);
        throw std::invalid_argument("computers " + command + " takes " + std::to_string(count) + (count == 1 ? " value" : " values") + "\n" + usage.str());
    };
    if (command == "add") return Add(std::move(words));
    if (command == "check") return Check(words, argv[0]);
    if (command == "watch")
    {
        bool const json = !words.empty() && words.front() == "--json";
        if (json) words.clear();
        expect(0);
        return Watch(json);
    }
    if (command == "list")
    {
        expect(0);
        PrintTable(distributed::ComputerWatch().Look(ListPatience));
        return 0;
    }
    if (command == "test")
    {
        expect(1);
        return Test(words[0]);
    }
    PairedComputers paired;
    if (command == "remove")
    {
        expect(1);
        std::string const name = paired.Find(words[0]).name;
        paired.Remove(words[0]);
        std::cout << name << " is removed.\n";
        return 0;
    }
    if (command == "enable" || command == "disable")
    {
        expect(1);
        PairedComputer const computer = paired.Change(words[0], [&](PairedComputer& changed) { changed.enabled = command == "enable"; });
        std::cout << computer.name << " is " << command << "d.\n";
        return 0;
    }
    if (command == "rename")
    {
        expect(2);
        std::string const name = paired.Change(words[0], [&](PairedComputer& changed) { changed.name = words[1]; }).name;
        std::cout << "It is now " << name << ".\n";
        return 0;
    }
    if (command == "threads")
    {
        expect(2);
        std::size_t const threads = ParseThreads(words[1]);
        PairedComputer const computer = paired.Change(words[0], [&](PairedComputer& changed) { changed.threads = threads; });
        std::cout << computer.name << " helps with " << (threads == 0 ? "all its threads" : "at most " + std::to_string(threads) + " threads") << ".\n";
        return 0;
    }
    std::ostringstream usage;
    PrintComputersUsage(usage);
    throw std::invalid_argument("computers does not know '" + command + "'\n" + usage.str());
}

} // namespace ppokit::tools
