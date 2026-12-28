// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file tests/editor/set_document_tests.cpp
 * @brief A team and its sets of entities in the drawings of compute.json: opened, saved, drawn by gestures.
 */
#include "ppokit/compute/block_values.hpp"
#include "ppokit/compute/recipe.hpp"
#include "ppokit/editor/graph_document.hpp"
#include "ppokit/editor/observation_graph.hpp"

#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace editor = ppokit::editor;
namespace schema = ppokit::schema;
using editor::Network;
using schema::ComputeType;
using Json = nlohmann::ordered_json;

int failures = 0;

void Check(bool condition, std::string const& what)
{
    if (condition) return;
    std::cerr << "FAILED: " << what << '\n';
    ++failures;
}

std::string ReadText(std::filesystem::path const& file)
{
    std::ostringstream text;
    text << std::ifstream(file, std::ios::binary).rdbuf();
    return text.str();
}

std::filesystem::path const Folder = PPOKIT_COMPUTED_TEAM_FIXTURE;
std::string const TaskText = ReadText(Folder / "task.json");
schema::TaskSchema const Game = schema::ParseTaskSchema(TaskText, "task.json");
std::string const Signals = Json::parse(ReadText(Folder / "compute.json")).at("signals").dump();

editor::GraphDocument Open(std::string const& compute = {}, std::string const& layout = {}, std::string const& task = TaskText)
{
    editor::GraphDocument document = editor::GraphDocument::Open(ReadText(Folder / "network.json"));
    document.OpenObservation(task, schema::ParseTaskSchema(task, "task.json"), compute, layout);
    if (compute.empty()) document.SetSignals(Signals);
    return document;
}

/** @brief Runs what must be refused, and gives the reason. */
std::string Refusal(std::function<void()> const& action)
{
    try
    {
        action();
    }
    catch (std::invalid_argument const& error)
    {
        return error.what();
    }
    return {};
}

std::string const Compute = ReadText(Folder / "compute.json");

/** @brief What the file computes: two texts that say it another way have the same. */
std::string Meaning(std::string const& compute)
{
    auto const read = schema::ParseCompute(compute, "compute.json", Game);
    return std::to_string(ppokit::compute::ComputationHash(ppokit::compute::Expand(read)).value_or(0)) + " "
        + std::to_string(ppokit::compute::ComputationHash(ppokit::compute::ExpandRewards(read.rewards)).value_or(0));
}

void TheFileIsKept()
{
    editor::GraphDocument document = Open(Compute);
    editor::Validation const validation = document.Validate(Game);
    Check(validation.valid, "a team that computes on sets is ready: " + validation.message);
    Check(validation.observationSets.count("aside") != 0 && validation.observationSets.at("aside") == 5
            && validation.observationValues.at("rock_place") == std::vector<std::string>{"x", "y"} && validation.observationSets.count("nearest") == 0
            && validation.rewardSets.at("gap") == 3 && validation.rewardSets.count("crowd") == 0,
        "the drawing knows which blocks give a set");
    Check(Meaning(document.ObservationJson()) == Meaning(Compute), "saved, it computes the same");
    editor::GraphDocument const again = Open(document.ObservationJson());
    Check(again.ObservationJson() == document.ObservationJson(), "and it is stable");
}

void DrawnByGestures()
{
    editor::GraphDocument document = Open();
    Check(document.ComputationRefusal().empty(), "a team computes");
    std::string const rocks = document.AddSignal("rocks", {});
    std::string const place = document.AddSignal("place", {});
    std::string const columns = document.AddComputation(ComputeType::Select, {});
    document.Connect(Network::Observation, rocks, columns, "value");
    document.SetParameters(Network::Observation, columns, Json{{"indices", {0, 1}}});
    std::string const aside = document.AddComputation(ComputeType::Subtract, {});
    document.Connect(Network::Observation, columns, aside, "a");
    document.Connect(Network::Observation, place, aside, "b");
    std::string const group = document.AddGroup({});
    document.Connect(Network::Observation, aside, group, editor::MorePort);
    Json const fields = Json::parse(document.ObservationJson()).at("observation").at("groups").at(editor::GroupName(group)).at("fields");
    Check(fields == Json{{"x", aside + ".x"}, {"y", aside + ".y"}, {"present", aside + ".present"}}, "a set brings its columns, and who is there: " + fields.dump());
    std::string const drift = document.AddComputation(ComputeType::Select, {});
    document.Connect(Network::Observation, rocks, drift, "value");
    document.SetParameters(Network::Observation, drift, Json{{"indices", {2}}});
    document.Connect(Network::Observation, drift, group, editor::MorePort);
    editor::Validation const done = document.Validate(Game);
    Check(done.valid, "with one more value, it is a set of the networks: " + done.message);
    auto const& groups = done.computedTask->observation.groups;
    Check(groups.back().isSet && groups.back().capacity == 5 && groups.back().features == 4 && groups.back().maskFeature == 2U, "of five places, with its mask");

    // The group of the game: seen, dx, dy, close, bend.
    document.ComputeGroup("observation.rocks", true, Game);
    document.Connect(Network::Observation, rocks, "observation.rocks", "seen");
    document.Connect(Network::Observation, aside, "observation.rocks", "dx");
    auto const reads = [&document] { return Json::parse(document.ObservationJson()).at("observation").at("groups").at("rocks").at("fields"); };
    Check(reads().at("seen") == rocks + ".present" && reads().at("dx") == aside + ".x" && reads().at("dy") == aside + ".y" && reads().at("close") == "",
        "the presence goes to its place, the columns to theirs: " + reads().dump());
    document.ChooseColumn("observation.rocks", "dx", "y");
    Check(reads().at("dx") == aside + ".y", "another column is chosen");
    document.Undo();
    Check(reads().at("dx") == aside + ".x", "and undone");
    Check(Refusal([&] { document.Connect(Network::Observation, aside, "observation.rocks", "bend"); }).find("choose them") != std::string::npos, "too many columns are refused");

    // One number out of a set, for a reward.
    std::string const mates = document.AddSignal("after.mates", {}, Network::Rewards);
    std::string const reward = document.AddReward({});
    Check(Refusal([&] { document.Connect(Network::Rewards, mates, reward, editor::PointsPort); }).find("Sets") != std::string::npos, "a reward reads no set");
    std::string const count = document.AddComputation(ComputeType::SetCount, {}, Network::Rewards);
    document.Connect(Network::Rewards, mates, count, "value");
    document.Connect(Network::Rewards, count, reward, editor::PointsPort);
    document.ComputeGroup("observation.rocks", false, Game);
    editor::Validation const rewarded = document.Validate(Game);
    Check(rewarded.valid && rewarded.computedTask->rewards.size() == Game.rewards.size() + 1, "their number is a reward: " + rewarded.message);
}

/** @brief In a recording a block that gives a set has the values of every place. */
void RecordedPlaces()
{
    ppokit::compute::BlockValues const values(schema::ParseCompute(Compute, "compute.json", Game));
    std::size_t size = 0;
    std::size_t aside = 0;
    for (ppokit::compute::ValueColumn const& column : values.Columns())
    {
        if (column.kind == ppokit::compute::ValueKind::Observation && column.name == "aside")
        {
            aside = size;
            Check(column.size == 10 && column.names.size() == 10 && column.names[3] == "1.y", "five places of two values, with their names");
        }
        if (column.name == "rocks" && column.kind == ppokit::compute::ValueKind::Signal)
            Check(column.size == 20 && column.names[2] == "0.drift" && column.names[15] == "0.present", "a set has its columns, then who is there");
        size += column.size;
    }
    Check(size == values.Size(), "a row holds every column");
    std::vector<double> const signals(values.SignalSize(), 0.5);
    std::vector<double> row(values.Size() + 1, 7.0);
    values.Observe(signals, row.data());
    Check(row[aside] == 0.0 && row.back() == 7.0, "and nothing is written beyond");
}

/** @brief A name of the game with a dot is not a moment, and who is there goes in a group by itself. */
void NamesAndPresence()
{
    Json signals = Json::parse(Signals);
    signals["signals"].push_back({{"name", "flight.speed"}, {"kind", "number"}});
    editor::GraphDocument document = Open();
    document.SetSignals(signals.dump());
    std::string const speed = document.AddSignal("flight.speed", {});
    std::string const group = document.AddGroup({});
    document.Connect(Network::Observation, speed, group, editor::MorePort);
    editor::Validation const dotted = document.Validate(Game);
    Check(dotted.valid, "a signal whose name has a dot is read: " + dotted.message);
    Check(document.ObservationJson().find("\"signal.flight.speed\"") != std::string::npos, "by its whole name");
    std::string const calm = document.AddComputation(ComputeType::Smooth, {});
    document.Connect(Network::Observation, speed, calm, "value");
    document.Connect(Network::Observation, calm, group, editor::MorePort);
    editor::Validation const smooth = document.Validate(Game);
    Check(smooth.valid, "a block that remembers can be added as it is: " + smooth.message);

    std::string const rocks = document.AddSignal("rocks", {});
    std::string const present = document.AddComputation(ComputeType::SetPresent, {});
    document.Connect(Network::Observation, rocks, present, "value");
    std::string const there = document.AddGroup({});
    document.Connect(Network::Observation, present, there, editor::MorePort);
    editor::Validation const done = document.Validate(Game);
    Check(done.valid, "who is there makes a group: " + done.message);
    if (done.valid)
    {
        auto const& made = done.computedTask->observation.groups.back();
        Check(made.isSet && made.capacity == 5 && made.features == 1, "of five places of one value");
    }
}

} // namespace

int main()
{
    try
    {
        TheFileIsKept();
        DrawnByGestures();
        RecordedPlaces();
        NamesAndPresence();
    }
    catch (std::exception const& error)
    {
        std::cerr << "FAILED: " << error.what() << '\n';
        ++failures;
    }
    std::cout << (failures == 0 ? "set document: OK\n" : "set document: FAILED\n");
    return failures == 0 ? 0 : 1;
}
