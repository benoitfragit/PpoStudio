// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file tests/integration/signals_tests.cpp
 * @brief The signals of a game, from its class to the row a computation reads; and the libraries that have none.
 */
#include "ppokit/compute/plan.hpp"
#include "ppokit/compute/signal_row.hpp"
#include "ppokit/environment/environment_library.hpp"
#include "ppokit/schema/compute_schema.hpp"
#include "ppokit/schema/signal_catalog.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <new>
#include <string>
#include <vector>

namespace {

std::atomic<long> allocations{0};
int failures = 0;
int checks = 0;

void Check(bool condition, std::string const& what)
{
    ++checks;
    if (condition) return;
    std::cerr << "FAILED: " << what << '\n';
    ++failures;
}

/** @brief `body` must throw a message that holds every word of `words`. */
void CheckRefused(std::function<void()> const& body, std::vector<std::string> const& words, std::string const& what)
{
    try
    {
        body();
    }
    catch (std::exception const& refusal)
    {
        std::string const message = refusal.what();
        for (std::string const& word : words)
            Check(message.find(word) != std::string::npos, what + ": \"" + message + "\" does not say \"" + word + "\"");
        return;
    }
    Check(false, what + ": accepted");
}

using ppokit::compute::SignalRow;
using ppokit::environment::Environment;
using ppokit::environment::EnvironmentLibrary;

/** @brief The game, and the memory of its other buffers. */
struct Play final
{
    explicit Play(std::shared_ptr<EnvironmentLibrary const> library, std::uint64_t seed = 4) : environment(std::move(library), ".", seed) {}
    void Reset() { environment.Reset(&observation, &available, nullptr); }
    void Step() { (void)environment.Step(&action, &observation, &available, nullptr, &reward, &channel); }
    void Read(SignalRow& row)
    {
        row.Clear();
        environment.WriteSignals(&available, row.Buffers(), row.Count());
        row.Collect();
    }

    Environment environment;
    float observation = 0.F;
    float action = 0.F;
    std::uint8_t available = 0;
    double reward = 0.0;
    double channel = 0.0;
};

void TestGameWithSignals()
{
    auto const library = EnvironmentLibrary::Open(PPOKIT_SIGNAL_GAME);
    auto const catalog = ppokit::schema::ParseSignalCatalog(library->DescribeSignals("."), "signals");
    Check(library->Info().abi == 8, "the ABI stays 8");
    Check(catalog.signals.size() == 5 && !catalog.beginStep, "five signals are described");
    Check(catalog.signals[0].name == "flight.speed" && catalog.signals[0].unit == "m/s" && catalog.signals[0].help == "Air speed",
        "an Entry& stays valid after the next signal");
    Check(catalog.signals[1].size == 3 && catalog.signals[1].names == std::vector<std::string>{"north", "east", "up"}, "a vector keeps its names");
    Check(catalog.signals[1].help == "In the \"local\" horizon\n", "quotes and line ends go through the description");
    Check(catalog.signals[3].kind == ppokit::schema::SignalKind::Category && catalog.signals[3].names.size() == 3, "a category keeps its values");

    SignalRow row(catalog, {"phase", "flight.velocity", "gear_down", "flight.speed"});
    Play play(library);
    play.environment.SelectSignals(row.Wanted(), row.Count());
    play.Reset();
    for (int step = 4; step < 40; ++step)
    {
        play.Read(row);
        double const at = step;
        std::vector<double> const expected{static_cast<double>(step % 3), at, -at, 1.0 / 3.0, step % 2 == 0 ? 1.0 : 0.0, 0.1 * at};
        Check(row.Values().size() == expected.size()
                && std::memcmp(row.Values().data(), expected.data(), expected.size() * sizeof(double)) == 0,
            "the row holds the bits of step " + std::to_string(step));
        play.Read(row);
        Check(row.Values() == expected, "written twice, a state gives the same values");
        play.Step();
    }
    long const before = allocations.load();
    for (int step = 0; step < 1000; ++step)
    {
        play.Step();
        play.Read(row);
    }
    // Read before Check, whose text allocates.
    long const added = allocations.load() - before;
    Check(added == 0, "writing and reading the signals allocates nothing");
}

void TestFaultsOfAGame()
{
    auto const library = EnvironmentLibrary::Open(PPOKIT_SIGNAL_GAME);
    auto const catalog = ppokit::schema::ParseSignalCatalog(library->DescribeSignals("."), "signals");
    struct Case final
    {
        char const* stage;
        std::vector<std::string> words;
    };
    for (Case const& fault : {Case{"forgets_one", {"flight.velocity", "did not write"}}, Case{"misspells", {"flight.sped", "Describe"}},
             Case{"shortens", {"flight.velocity", "2 values", "3"}}, Case{"confuses", {"gear_down", "number", "flag"}},
             Case{"invents", {"phase", "3"}}})
    {
        // Read or not, a signal badly written is a mistake; one that is left out only matters when it is read.
        for (bool const read : {true, false})
        {
            SignalRow row(catalog, read ? std::vector<std::string>{"flight.velocity", "gear_down", "phase", "flight.speed"}
                                        : std::vector<std::string>{"flight.speed"});
            Play play(library);
            play.environment.SelectSignals(row.Wanted(), row.Count());
            play.Reset();
            play.Read(row);
            play.environment.ApplyCurriculumStage(fault.stage, "{}");
            if (!read && std::string(fault.stage) == "forgets_one")
                play.Read(row);
            else
                CheckRefused([&] { play.Read(row); }, fault.words, std::string(fault.stage) + (read ? ", read" : ", not read"));
            play.environment.ApplyCurriculumStage("sound", "{}");
            play.Read(row);
        }
    }
    SignalRow row(catalog, {"costly", "flight.speed"});
    Play play(library, 99);
    play.Reset();
    CheckRefused([&] { play.Read(row); }, {"before they were selected"}, "written before the selection");
    CheckRefused([&] { play.environment.SelectSignals(row.Wanted(), 4); }, {"5", "4"}, "another number of signals");
    play.environment.SelectSignals(row.Wanted(), row.Count());
    play.environment.ApplyCurriculumStage("forgets", "{}");
    play.Read(row);
    Check(row.Values()[0] == 7.0, "a costly signal is computed when it is read");
    play.Step();
    play.Step();
    CheckRefused([&] { play.Read(row); }, {"flight.speed", "did not write"}, "a signal forgotten from the third step on");
    SignalRow other(catalog, {"gear_down"});
    CheckRefused([&] { play.Read(other); }, {"selected"}, "a row that was not the one selected");
}

/** @brief The host does not count on the SDK: a library that says all is well and wrote nothing is caught here. */
void TestHostSideChecks()
{
    auto const catalog = ppokit::schema::ParseSignalCatalog(R"({"schema": "ppokit.signals/1", "signals": [
        {"name": "n", "kind": "number"}, {"name": "v", "kind": "vector", "size": 2}, {"name": "f", "kind": "flag"},
        {"name": "c", "kind": "category", "names": ["a", "b"]}]})", "signals");
    for (std::size_t forgotten = 0; forgotten < 5; ++forgotten)
    {
        SignalRow row(catalog, {"n", "v", "f", "c"});
        for (int state = 0; state < 2; ++state)
        {
            row.Clear();
            PpokitSignalBufferV1 const* const buffers = row.Buffers();
            bool const all = state == 0;
            if (all || forgotten != 0) *static_cast<double*>(buffers[0].values) = 1.5;
            static_cast<double*>(buffers[1].values)[0] = 2.0;
            if (all || forgotten != 1) static_cast<double*>(buffers[1].values)[1] = 3.0;
            if (all || forgotten != 2) *static_cast<std::uint8_t*>(buffers[2].values) = 1;
            if (all || forgotten != 3) *static_cast<std::int32_t*>(buffers[3].values) = 1;
            if (all || forgotten == 4)
            {
                row.Collect();
                Check(row.Values() == std::vector<double>{1.5, 2.0, 3.0, 1.0, 1.0}, "a complete state is read");
            }
            else
            {
                CheckRefused([&] { row.Collect(); }, {catalog.signals[forgotten].name, "did not write"}, "forgotten without the SDK");
            }
        }
    }
    SignalRow row(catalog, {"f", "c"});
    *static_cast<std::uint8_t*>(row.Buffers()[2].values) = 2;
    *static_cast<std::int32_t*>(row.Buffers()[3].values) = 0;
    CheckRefused([&] { row.Collect(); }, {"'f'", "2"}, "a flag of 2");
    *static_cast<std::uint8_t*>(row.Buffers()[2].values) = 0;
    *static_cast<std::int32_t*>(row.Buffers()[3].values) = 2;
    CheckRefused([&] { row.Collect(); }, {"'c'", "2"}, "a category out of its values");
    CheckRefused([&] { SignalRow unknown(catalog, {"gone"}); }, {"gone"}, "a signal the game does not describe");
}

/** @brief A set as a library in C writes it: its values, and one byte for each entity. */
void TestHostSideSets()
{
    auto const catalog = ppokit::schema::ParseSignalCatalog(R"({"schema": "ppokit.signals/1", "signals": [
        {"name": "n", "kind": "number"}, {"name": "s", "kind": "set", "max": 3, "names": ["x", "y"]}]})", "signals");
    SignalRow row(catalog, {"s", "n"}, 2);
    std::uint8_t const both[]{1, 1};
    auto const write = [&](std::vector<std::uint8_t> const& present, std::vector<double> const& values) {
        row.Clear();
        PpokitSignalBufferV1 const* const buffers = row.Buffers();
        for (std::size_t agent = 0; agent < 2; ++agent)
        {
            auto const at = [&](PpokitSignalBufferV1 const& buffer) {
                return reinterpret_cast<double*>(static_cast<unsigned char*>(buffer.values) + agent * buffer.rowBytes);
            };
            *at(buffers[0]) = 0.5;
            std::copy(values.begin(), values.end(), at(buffers[1]));
            std::copy(present.begin(), present.end(), buffers[1].present + agent * buffers[1].presentStride);
        }
    };
    double const nan = std::numeric_limits<double>::quiet_NaN();
    write({1, 0, 1}, {1, 2, nan, 9, 5, 6});
    row.Collect(both);
    std::vector<double> const expected{1, 2, 0, 0, 5, 6, 1, 0, 1, 0.5};
    for (std::size_t agent = 0; agent < 2; ++agent)
        Check(std::equal(expected.begin(), expected.end(), row.Row(agent)), "an entity that is not there gives 0, whatever was written");
    write({1, 2, 0}, {1, 2, 3, 4});
    CheckRefused([&] { row.Collect(both); }, {"'s' of agent 0", "2 for the presence of entity 1"}, "a presence of 2");
    write({1, 0}, {1, 2});
    CheckRefused([&] { row.Collect(both); }, {"'s'", "did not write"}, "a presence forgotten");
    write({1, 1, 0}, {1, 2, 3});
    CheckRefused([&] { row.Collect(both); }, {"'s'", "'y' for entity 1", "did not write"}, "a value forgotten");
}

void TestLibrariesWithoutSignals()
{
    for (char const* path : {PPOKIT_PLAIN_C_GAME, PPOKIT_REACH_ENVIRONMENT})
    {
        auto const library = EnvironmentLibrary::Open(path);
        Check(library->DescribeSignals(".").empty(), std::string(path) + " describes no signal");
        Check(ppokit::schema::ParseSignalCatalog(library->DescribeSignals("."), "signals").signals.empty(), "no text, no signal");
    }
    Play plain(EnvironmentLibrary::Open(PPOKIT_PLAIN_C_GAME));
    plain.Reset();
    plain.Step();
    Check(plain.observation == 0.5F, "a library written before the signals plays as before");
    std::uint8_t const wanted = 1;
    CheckRefused([&] { plain.environment.SelectSignals(&wanted, 1); }, {"no signal"}, "select on a library without signals");
    CheckRefused([&] { plain.environment.WriteSignals(&wanted, nullptr, 0); }, {"no signal"}, "write on a library without signals");
    auto const partial = EnvironmentLibrary::Open(PPOKIT_PARTIAL_SIGNALS_GAME);
    CheckRefused([&] { (void)partial->DescribeSignals("."); }, {"together"}, "one function of the three");
}

void TestDescriptions()
{
    auto const refuse = [](std::string const& signals, std::vector<std::string> const& words) {
        CheckRefused([&] { (void)ppokit::schema::ParseSignalCatalog("{\"schema\": \"ppokit.signals/1\", \"signals\": " + signals + "}", "lib"); },
            words, signals);
    };
    for (char const* reserved : {"image", "series", "text"})
        refuse(R"([{"name": "camera", "kind": ")" + std::string(reserved) + R"(", "capacity": 3}])", {"camera", reserved, "this version"});
    refuse(R"([{"name": "a", "kind": "set", "names": ["x"]}])", {"signals[0].max", "missing"});
    refuse(R"([{"name": "a", "kind": "set", "max": 0, "names": ["x"]}])", {"signals[0].max"});
    refuse(R"([{"name": "a", "kind": "set", "max": 4097, "names": ["x"]}])", {"signals[0].max"});
    refuse(R"([{"name": "a", "kind": "set", "max": 2}])", {"signals[0].names", "missing"});
    refuse(R"([{"name": "a", "kind": "set", "max": 2, "names": ["x", "x"]}])", {"signals[0].names[1]"});
    refuse(R"([{"name": "a", "kind": "set", "max": 2, "names": ["x", "present"]}])", {"signals[0].names[1]", "take another name"});
    refuse(R"([{"name": "a", "kind": "set", "max": 2, "names": ["x.y"]}])", {"signals[0].names[0]", "identifiers"});
    refuse(R"([{"name": "a", "kind": "set", "max": 2, "names": ["x"], "unit": "m"}])", {"signals[0].unit"});
    refuse(R"([{"name": "a", "kind": "number", "max": 2}])", {"signals[0].max"});
    refuse(R"([{"name": "a", "kind": "matrix"}])", {"signals[0].kind", "matrix"});
    refuse(R"([{"name": "a", "kind": "number"}, {"name": "a", "kind": "flag"}])", {"signals[1].name", "twice"});
    refuse(R"([{"name": "a b", "kind": "number"}])", {"signals[0].name"});
    refuse(R"([{"name": "a.", "kind": "number"}])", {"signals[0].name"});
    refuse(R"([{"name": "a", "kind": "number", "colour": 3}])", {"signals[0].colour", "unknown key"});
    refuse(R"([{"name": "a", "kind": "flag", "unit": "m"}])", {"signals[0].unit"});
    for (char const* size : {"0", "-1", "1e300", "2.5", "4294967297", "\"3\"", "18446744073709551616"})
        refuse(R"([{"name": "a", "kind": "vector", "size": )" + std::string(size) + "}]", {"signals[0].size"});
    refuse(R"([{"name": "a", "kind": "vector"}])", {"signals[0].size"});
    refuse(R"([{"name": "a", "kind": "vector", "size": 2, "names": ["x"]}])", {"signals[0].names", "2"});
    refuse(R"([{"name": "a", "kind": "category"}])", {"signals[0].names"});
    refuse(R"([{"name": "a", "kind": "category", "names": ["x", "x"]}])", {"signals[0].names[1]"});
    refuse("{}", {"signals"});
    CheckRefused([] { (void)ppokit::schema::ParseSignalCatalog(R"({"schema": "ppokit.signals/2", "signals": []})", "lib"); }, {"schema"}, "another version");
    CheckRefused([] { (void)ppokit::schema::ParseSignalCatalog("[1", "lib"); }, {"JSON"}, "not JSON");
}

/** @brief From the class of the game to the observation: its description in compute.json, its signals, a plan. */
void TestComputationOnAGame()
{
    auto const library = EnvironmentLibrary::Open(PPOKIT_SIGNAL_GAME);
    std::string const described = library->DescribeSignals(".");
    auto const task = ppokit::schema::ParseTaskSchema(R"({"schema": "ppokit.task/1", "name": "signal_game",
        "observation": {"raw": {"size": 1}}, "actions": {"move": {"head": "gaussian", "names": ["x"], "bounds": [-1, 1]}},
        "rewards": {"Goal": {"weight": 1.0}}})", "task.json");
    auto const compute = ppokit::schema::ParseCompute(R"({"schema": "ppokit.compute/1", "signals": )" + described + R"(, "observation": {
        "nodes": {"speed": {"type": "input", "from": "signal.flight.speed"}, "gear": {"type": "input", "from": "signal.gear_down"},
            "velocity": {"type": "input", "from": "signal.flight.velocity"}, "size": {"type": "length"},
            "scaled": {"type": "range", "minimum": 0, "maximum": 50}, "safe": {"type": "if", "else": -1}},
        "edges": [["speed", "scaled"], ["velocity", "size"], ["gear", "safe.condition"], ["scaled", "safe.then"]],
        "groups": {"raw": "native", "seen": {"fields": {"speed": "safe", "size": "size"}}}}})", "compute.json", task);
    ppokit::schema::RequireSignals(compute, ppokit::schema::ParseSignalCatalog(described, "signals"), "game");
    auto const plan = ppokit::compute::Plan::Compile(ppokit::compute::Expand(compute));
    ppokit::compute::Runner runner(plan);
    SignalRow row(ppokit::schema::ParseSignalCatalog(described, "signals"), plan->SignalNames());
    Check(row.Values().size() == plan->SignalSize(), "the row is what the plan reads");
    Play play(library);
    play.environment.SelectSignals(row.Wanted(), row.Count());
    play.Reset();
    float seen[2]{};
    int wrong = 0;
    long const before = allocations.load();
    for (int step = 4; step < 1004; ++step)
    {
        play.Read(row);
        runner.Run(row.Values().data(), seen);
        double const at = step;
        double const speed = 2.0 * ((0.1 * at - 0.0) / (50.0 - 0.0)) - 1.0;
        double const size = std::sqrt(at * at + -at * -at + 1.0 / 3.0 * (1.0 / 3.0));
        wrong += seen[0] == static_cast<float>(step % 2 == 0 ? speed : -1.0) && seen[1] == static_cast<float>(size) ? 0 : 1;
        play.Step();
    }
    long const added = allocations.load() - before;
    Check(wrong == 0, "a computation on the signals of a game gives what the same C++ gives");
    Check(added == 0, "a step, its signals and its computation allocate nothing");
}

} // namespace

void* operator new(std::size_t size)
{
    ++allocations;
    if (void* const memory = std::malloc(size == 0 ? 1 : size)) return memory;
    throw std::bad_alloc();
}
void operator delete(void* memory) noexcept { std::free(memory); }
void operator delete(void* memory, std::size_t) noexcept { std::free(memory); }

int main()
{
    TestGameWithSignals();
    TestFaultsOfAGame();
    TestHostSideChecks();
    TestHostSideSets();
    TestLibrariesWithoutSignals();
    TestDescriptions();
    TestComputationOnAGame();
    std::cout << checks << " checks, " << failures << " failures\n";
    return failures == 0 ? 0 : 1;
}
