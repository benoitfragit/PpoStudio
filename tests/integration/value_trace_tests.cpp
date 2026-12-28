// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file tests/integration/value_trace_tests.cpp
 * @brief The signals and the values of the blocks recorded beside an X-ray: those the training used, to the bit.
 */
#include "value_recorder.hpp"

#include "ppokit/compute/computed_environment.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <iterator>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;
using ppokit::compute::ValueColumn;
using ppokit::compute::ValueKind;
using ppokit::view::ValueTraceReader;
using ppokit::view::ValueTraceRecord;

int failures = 0;

void Check(bool condition, std::string const& what)
{
    if (condition) return;
    std::cerr << "FAILED: " << what << '\n';
    ++failures;
}

/** @brief A reward that reads a signal the observation does not, both sides of a step, the action and the end. */
constexpr char Compute[] = R"({
  "schema": "ppokit.compute/1",
  "signals": { "schema": "ppokit.signals/1", "signals": [
    { "name": "place", "kind": "vector", "size": 2, "names": ["cart", "beacon"], "unit": "m" },
    { "name": "speed", "kind": "number", "unit": "m/s" }, { "name": "near", "kind": "flag" } ] },
  "observation": {
    "nodes": { "place": { "type": "input", "from": "signal.place" }, "speed": { "type": "input", "from": "signal.speed" },
      "scaled": { "type": "divide", "b": 3 }, "drift": { "type": "sin", "precision": "float" } },
    "edges": [ ["place", "scaled.a"], ["speed", "drift"] ],
    "groups": { "clock": "native", "motion": "native", "seen": { "fields": { "cart": "scaled.0", "beacon": "scaled.1", "bent": "drift" } } } },
  "rewards": {
    "nodes": { "was": { "type": "input", "from": "before.place" }, "is": { "type": "input", "from": "after.place" },
      "near": { "type": "input", "from": "after.near" }, "cut": { "type": "input", "from": "end.truncated" },
      "moved": { "type": "subtract" }, "far": { "type": "length" }, "bonus": { "type": "if", "then": 2, "else": 0 },
      "lost": { "type": "if", "then": -1 } },
    "edges": [ ["is", "moved.a"], ["was", "moved.b"], ["moved", "far"], ["near", "bonus.condition"], ["cut", "lost.condition"],
      ["bonus", "lost.else"] ],
    "channels": { "Moved": { "from": "far", "weight": 0.5 }, "Bonus": { "from": "lost" } } }
})";

ValueColumn const* Find(ValueTraceReader const& trace, ValueKind kind, std::string const& name, std::size_t& at)
{
    at = 0;
    for (ValueColumn const& column : trace.Columns())
    {
        if (column.kind == kind && column.name == name) return &column;
        at += column.size;
    }
    Check(false, "the recording holds " + name);
    return nullptr;
}

bool SameBits(float value, double recorded)
{
    float const rounded = static_cast<float>(recorded);
    return std::memcmp(&value, &rounded, sizeof value) == 0;
}

void WhatTheTrainingUsed(fs::path const& work)
{
    fs::path const root = work / "traced";
    fs::create_directories(root);
    fs::copy_file(fs::path(PPOKIT_COMPUTED_FIXTURE) / "task.json", root / "task.json");
    std::ofstream(root / "compute.json") << Compute;
    std::ofstream(root / "project.json") << R"({"schema": "ppokit.project/1", "name": "traced", "compute": "compute.json", "libraries": {"environment": ")"
        << fs::path(PPOKIT_BEACON_GAME).generic_string() << "\"}}";
    auto const project = ppokit::schema::LoadProject(root);
    auto const loaded = ppokit::compute::LoadProjectTask(project);
    auto const library = ppokit::compute::OpenEnvironment(project, loaded, project.environmentLibrary);
    ppokit::environment::Environment environment(library, root, 3);

    fs::path const file = ppokit::view::ValueTracePathFor(work / "validation.ppkr");
    Check(file.filename() == "validation.values", "the file goes with the replay");
    std::size_t const size = library->Info().observationSize;
    std::size_t const channelCount = library->Info().rewardChannels;
    std::vector<std::vector<float>> seen;
    std::vector<std::vector<double>> given;
    std::vector<float> row(size);
    std::vector<double> channels(channelCount);
    std::uint8_t available = 1;
    double reward = 0.0;
    {
        ppokit::tools::ValueRecorder recorder(file, *loaded.compute);
        for (std::uint32_t episode = 0; episode < 2; ++episode)
        {
            environment.Reset(row.data(), &available, nullptr);
            recorder.StartEpisode(episode);
            for (int step = 0;; ++step)
            {
                seen.push_back(row);
                recorder.Decide(environment);
                float const action = step % 7 < 4 ? 1.0F : -0.6F;
                bool const ended = ppokit::runtime::EndsEpisode(environment.Step(&action, row.data(), &available, nullptr, &reward, channels.data()));
                recorder.Close(environment, ended);
                given.push_back(channels);
                if (!ended) environment.BeginStep(row.data(), &available, nullptr);
                if (!ended) continue;
                seen.push_back(row);
                given.emplace_back();
                break;
            }
        }
        recorder.Finish();
    }

    ValueTraceReader trace(file);
    Check(trace.Records() == seen.size(), "one record per state");
    auto const& groups = loaded.effective.observation.groups;
    std::size_t const at = std::find_if(groups.begin(), groups.end(), [](auto const& group) { return group.name == "seen"; })->offset;
    std::size_t place = 0, near = 0, scaled = 0, drift = 0, far = 0, lost = 0;
    ValueColumn const* const signal = Find(trace, ValueKind::Signal, "place", place);
    Check(signal != nullptr && signal->size == 2 && signal->names == std::vector<std::string>{"cart", "beacon"} && signal->unit == "m",
        "a signal keeps its names and its unit");
    Find(trace, ValueKind::Signal, "near", near);
    Find(trace, ValueKind::Observation, "scaled", scaled);
    Find(trace, ValueKind::Observation, "drift", drift);
    Find(trace, ValueKind::Reward, "far", far);
    Find(trace, ValueKind::Reward, "lost", lost);
    std::vector<std::string> names;
    for (auto const& channel : loaded.effective.rewards) names.push_back(channel.name);
    auto const channelAt = [&names](char const* name) { return static_cast<std::size_t>(std::find(names.begin(), names.end(), name) - names.begin()); };
    bool observed = true, signals = true, rewarded = true, ends = true, order = true;
    ValueTraceRecord record;
    std::uint32_t episode = 0, step = 0;
    for (std::size_t index = 0; index < trace.Records(); ++index)
    {
        trace.Read(index, record);
        order = order && record.episode == episode && record.step == step++;
        auto const& values = record.row;
        observed = observed && SameBits(seen[index][at], values[scaled]) && SameBits(seen[index][at + 1], values[scaled + 1])
            && SameBits(seen[index][at + 2], values[drift]);
        signals = signals && values[scaled] == values[place] / 3.0 && values[near] == (std::abs(values[place + 1] - values[place]) < 0.5 ? 1.0 : 0.0);
        if (given[index].empty())
        {
            ends = ends && std::isnan(values[far]);
            ++episode;
            step = 0;
            continue;
        }
        rewarded = rewarded && given[index][channelAt("Moved")] == 0.5 * values[far] && given[index][channelAt("Bonus")] == values[lost];
    }
    Check(order, "the records are in the order of the replay");
    Check(observed, "the blocks give the values the networks read, to the bit");
    Check(signals, "the signals are those of the same state, those only a reward reads included");
    Check(rewarded, "the blocks of the rewards give the points, before their weight");
    Check(ends, "the last state of an episode has no reward");
}

void Refused(std::string const& what, fs::path const& file, std::string const& word)
{
    try
    {
        ValueTraceReader const trace(file);
    }
    catch (std::runtime_error const& error)
    {
        Check(std::string(error.what()).find(word) != std::string::npos, what + ": " + error.what());
        return;
    }
    Check(false, what + " is accepted");
}

void DamagedFiles(fs::path const& work)
{
    fs::path const good = work / "good.values";
    {
        ppokit::view::ValueTraceWriter writer(good, {{ValueKind::Signal, "speed", 1, {}, "m/s"}});
        writer.Write(0, 0, {1.5});
        writer.Finish();
    }
    std::ifstream stream(good, std::ios::binary);
    std::string const text(std::istreambuf_iterator<char>(stream), {});
    fs::path const file = work / "damaged.values";
    auto const write = [&file](std::string const& content) { std::ofstream(file, std::ios::binary) << content; };
    Refused("a missing file", work / "absent.values", "cannot open");
    write("PP");
    Refused("two bytes", file, "no recorded values");
    write(text.substr(0, 20));
    Refused("half a header", file, "cut in its header");
    write(text.substr(0, text.size() - 3));
    Refused("half a record", file, "cut in a record");
    std::string huge = text;
    huge.replace(huge.find("\"size\":1"), 8, "\"size\":0");
    write(huge);
    Refused("a column of no value", file, "wrong size");
    std::string later = text;
    later[4] = 2;
    write(later);
    Refused("a later version", file, "version 2");
}

} // namespace

int main()
{
    fs::path const work = fs::temp_directory_path() / "ppokit_value_trace_tests";
    fs::remove_all(work);
    fs::create_directories(work);
    try
    {
        WhatTheTrainingUsed(work);
        DamagedFiles(work);
    }
    catch (std::exception const& error)
    {
        std::cerr << "FAILED: " << error.what() << '\n';
        ++failures;
    }
    fs::remove_all(work);
    std::cout << (failures == 0 ? "value trace: ok" : "value trace: failed") << '\n';
    return failures == 0 ? 0 : 1;
}
