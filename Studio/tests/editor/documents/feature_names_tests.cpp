// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The names of the values that reach a Select block, followed through the blocks that copy
 *        them, and the edits of the list it keeps.
 */
#include "ppokit/editor/feature_names.hpp"

#include <chrono>
#include <iostream>
#include <string>
#include <vector>

namespace {

using namespace ppokit;
using editor::GraphDocument;
using editor::Network;
using Json = nlohmann::ordered_json;
using Names = std::vector<std::string>;
using Indices = std::vector<std::size_t>;

int failures = 0;

void Check(bool condition, std::string const& description)
{
    if (!condition)
    {
        std::cerr << "FAILED: " << description << '\n';
        ++failures;
    }
}

schema::TaskSchema Task()
{
    return schema::ParseTaskSchema(R"({ "schema": "ppokit.task/1", "name": "names", "namespace": "ppokit::tests::names",
      "agents": { "min": 1, "max": 2 },
      "observation": {
        "flight": { "fields": ["airspeed", "altitude", "climb"] },
        "clock": { "fields": ["time"] },
        "lidar": { "size": 4 },
        "mates": { "set": { "capacity": 3, "fields": ["dx", "dy", "present"], "mask": "last" } },
        "rocks": { "set": { "capacity": 2, "fields": ["rx", "ry", "present"], "mask": "last" } }
      },
      "critic": { "world": { "fields": ["score", "wind"] } },
      "actions": { "stick": { "head": "gaussian", "names": ["pitch", "roll"], "bounds": [-1, 1], "map": "clip" } },
      "rewards": { "r": { "weight": 1 } } })", "task.json");
}

/** @brief "airspeed, altitude", the presence column followed by "*". */
std::string Text(std::vector<editor::FeatureName> const& names)
{
    std::string text;
    for (editor::FeatureName const& name : names)
    {
        text += (text.empty() ? "" : ", ") + name.name + (name.presence ? "*" : "");
    }
    return text;
}

/** @brief Adds an input block that reads `from`. */
std::string Input(GraphDocument& document, Network network, std::string const& from)
{
    std::string const name = document.AddNode(network, schema::BlockType::Input, {0, 0});
    document.SetParameter(network, name, "from", from);
    return name;
}

/** @brief The names a new Select block sees when it is wired to `source`. */
std::string SeenFrom(GraphDocument document, Network network, std::string const& source)
{
    std::string const select = document.AddNode(network, schema::BlockType::Select, {0, 0});
    document.Connect(network, source, select, "");
    return Text(InputFeatureNames(document, Task(), network, select));
}

void FollowsTheNames()
{
    GraphDocument document;
    std::string const flight = Input(document, Network::Actor, "observation.flight");
    std::string const clock = Input(document, Network::Actor, "observation.clock");
    std::string const lidar = Input(document, Network::Actor, "observation.lidar");
    std::string const mates = Input(document, Network::Actor, "observation.mates");
    std::string const rocks = Input(document, Network::Actor, "observation.rocks");
    auto const seen = [&document](std::string const& source) { return SeenFrom(document, Network::Actor, source); };
    Check(seen(flight) == "airspeed, altitude, climb", "one group: its names alone, got " + seen(flight));
    Check(seen(lidar).empty(), "a group without names is chosen by number");
    Check(seen(mates) == "dx, dy, present*", "a set gives its columns, and says which one is the presence");

    std::string const joined = document.AddNode(Network::Actor, schema::BlockType::Concat, {0, 0});
    // Wired out of order, with a tenth port: the order of the ports counts, not the one of the wires.
    document.Connect(Network::Actor, lidar, joined, "in2");
    document.Connect(Network::Actor, clock, joined, "in10");
    document.Connect(Network::Actor, flight, joined, "in1");
    Check(seen(joined) == "flight.airspeed, flight.altitude, flight.climb, lidar[0], lidar[1], lidar[2], lidar[3], clock.time",
        "several groups: each name with its group, in port order, got " + seen(joined));

    std::string const first = document.AddNode(Network::Actor, schema::BlockType::Select, {0, 0});
    document.Connect(Network::Actor, joined, first, "");
    document.SetParameter(Network::Actor, first, "indices", Json::array({7, 0}));
    Check(seen(first) == "clock.time, flight.airspeed", "a select gives what it keeps, in its order, got " + seen(first));
    document.SetParameter(Network::Actor, first, "indices", Json::array({2, 0}));
    Check(seen(first) == "climb, airspeed", "one group left: its names alone");
    document.SetParameter(Network::Actor, first, "indices", Json::array({99}));
    Check(seen(first).empty(), "an index outside the input gives no name");

    std::string const stacked = document.AddNode(Network::Actor, schema::BlockType::ConcatSets, {0, 0});
    document.Connect(Network::Actor, mates, stacked, "in1");
    document.Connect(Network::Actor, rocks, stacked, "in2");
    Check(seen(stacked) == "dx / rx, dy / ry, present*", "stacked sets show the name each gives a column, got " + seen(stacked));
    std::string const again = document.AddNode(Network::Actor, schema::BlockType::ConcatSets, {0, 0});
    document.Connect(Network::Actor, stacked, again, "in1");
    document.Connect(Network::Actor, mates, again, "in2");
    Check(seen(again) == "dx / rx, dy / ry, present*", "a name is said once, got " + seen(again));
    std::string const turned = document.AddNode(Network::Actor, schema::BlockType::Select, {0, 0});
    document.Connect(Network::Actor, rocks, turned, "");
    document.SetParameter(Network::Actor, turned, "indices", Json::array({2, 0, 1}));
    std::string const mixed = document.AddNode(Network::Actor, schema::BlockType::ConcatSets, {0, 0});
    document.Connect(Network::Actor, mates, mixed, "in1");
    document.Connect(Network::Actor, turned, mixed, "in2");
    Check(seen(mixed) == "dx / present, dy / rx, present / ry",
        "a column is the presence only when it is in every set, got " + seen(mixed));

    std::string const layer = document.AddNode(Network::Actor, schema::BlockType::Dense, {0, 0});
    document.Connect(Network::Actor, flight, layer, "");
    Check(seen(layer).empty(), "what a layer computes has no name");

    // A drawing in progress: a cycle, a missing wire, a block that is gone.
    std::string const second = document.AddNode(Network::Actor, schema::BlockType::Concat, {0, 0});
    document.Connect(Network::Actor, second, second, "in1");
    Check(seen(second).empty() && Text(InputFeatureNames(document, Task(), Network::Actor, "nobody")).empty(),
        "an unfinished drawing gives no name");

    // The block first: SeenFrom copies the document, and a compiler may do it before it evaluates the other arguments.
    GraphDocument critic;
    std::string const world = Input(critic, Network::Critic, "critic.world");
    std::string const action = Input(critic, Network::Critic, "action");
    Check(SeenFrom(critic, Network::Critic, world) == "score, wind", "the critic input has names too");
    Check(SeenFrom(critic, Network::Critic, action) == "pitch, roll",
        "and the action a critic judges");
}

/** @brief Two values never have the same name, and only those that would are longer. */
void TellsSameNamesApart()
{
    GraphDocument document;
    std::string const flight = Input(document, Network::Actor, "observation.flight");
    std::string const other = Input(document, Network::Actor, "observation.flight");
    std::string const clock = Input(document, Network::Actor, "observation.clock");
    auto const kept = [&document](std::string const& source, Json const& indices) {
        std::string const select = document.AddNode(Network::Actor, schema::BlockType::Select, {0, 0});
        document.Connect(Network::Actor, source, select, "");
        document.SetParameter(Network::Actor, select, "indices", indices);
        return select;
    };
    std::string const joined = document.AddNode(Network::Actor, schema::BlockType::Concat, {0, 0});
    document.Connect(Network::Actor, kept(flight, Json::array({0, 1})), joined, "in1");
    document.Connect(Network::Actor, kept(other, Json::array({0, 2})), joined, "in2");
    std::string seen = SeenFrom(document, Network::Actor, joined);
    Check(seen == flight + ".airspeed, altitude, " + other + ".airspeed, climb",
        "the same value read by two blocks is said with its block, got " + seen);
    std::string const copied = kept(clock, Json::array({0, 0}));
    seen = SeenFrom(document, Network::Actor, copied);
    Check(seen == "time, time (2)", "a value copied by one block is numbered, got " + seen);
}

/** @brief A block read twice by the next one, many times over: the time grows with the blocks, not with the paths. */
void FollowsALongDrawing()
{
    GraphDocument document;
    std::string last = Input(document, Network::Actor, "observation.clock");
    for (int depth = 0; depth < 20; ++depth)
    {
        std::string const joined = document.AddNode(Network::Actor, schema::BlockType::Concat, {0, 0});
        document.Connect(Network::Actor, last, joined, "in1");
        document.Connect(Network::Actor, last, joined, "in2");
        last = document.AddNode(Network::Actor, schema::BlockType::Select, {0, 0});
        document.Connect(Network::Actor, joined, last, "");
        document.SetParameter(Network::Actor, last, "indices", Json::array({1}));
    }
    auto const start = std::chrono::steady_clock::now();
    Check(SeenFrom(document, Network::Actor, last) == "time", "the name is followed to its input");
    double const seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    Check(seconds < 0.5, "40 blocks are followed at once, not in " + std::to_string(seconds) + " s");
}

/** @brief The names are those of the values the engine gives: index i of the block is name i. */
void NamesMatchTheObservation()
{
    schema::TaskSchema const task = Task();
    GraphDocument document;
    std::string const clock = Input(document, Network::Actor, "observation.clock");
    std::string const flight = Input(document, Network::Actor, "observation.flight");
    std::string const joined = document.AddNode(Network::Actor, schema::BlockType::Concat, {0, 0});
    document.Connect(Network::Actor, clock, joined, "in1");
    document.Connect(Network::Actor, flight, joined, "in2");
    std::string const select = document.AddNode(Network::Actor, schema::BlockType::Select, {0, 0});
    document.Connect(Network::Actor, joined, select, "");
    std::vector<editor::FeatureName> const names = InputFeatureNames(document, task, Network::Actor, select);
    Indices chosen;
    for (std::string const wanted : {"flight.climb", "clock.time"})
    {
        for (std::size_t index = 0; index < names.size(); ++index)
        {
            if (names[index].name == wanted) chosen.push_back(index);
        }
    }
    document.SetParameter(Network::Actor, select, "indices", chosen);
    std::string const head = document.AddNode(Network::Actor, schema::BlockType::GaussianHead, {0, 0});
    document.Connect(Network::Actor, select, head, "");
    std::string const world = Input(document, Network::Critic, "critic.world");
    document.Connect(Network::Critic, world, document.AddNode(Network::Critic, schema::BlockType::Value, {0, 0}), "");

    schema::BlockGraphSchema const graphs = schema::ParseBlockGraph(document.GraphJson(), "network.json", task);
    graph::Graph network = schema::BuildGraph(graphs.actor);
    network.Reserve(1);
    // flight = 1, 2, 3 and clock = 7.
    float const flightValues[] = {1.F, 2.F, 3.F};
    float const clockValues[] = {7.F};
    std::vector<graph::Signal> inputs;
    for (std::string const& name : graphs.actor.inputs) inputs.push_back({name == clock ? clockValues : flightValues, nullptr});
    network.Forward(inputs);
    float const* const kept = network.OutputOf(network.Find(select)).values;
    Check(kept[0] == 3.F && kept[1] == 7.F, "the values kept are the ones named, in the order chosen");
}

void EditsTheList()
{
    using editor::MovedFeature;
    using editor::ToggledFeature;
    Check(ToggledFeature({4, 0}, 2) == Indices{4, 0, 2}, "a value checked goes last: the order chosen stays");
    Check(ToggledFeature({4, 0, 2}, 0) == Indices{4, 2}, "a value unchecked goes, the others keep their order");
    Check(ToggledFeature({4, 0, 4}, 4) == Indices{0}, "a value kept twice goes twice");
    Check(MovedFeature({1, 2, 3, 4}, 0, 2) == Indices{2, 3, 1, 4}, "a value moves down");
    Check(MovedFeature({1, 2, 3, 4}, 3, 1) == Indices{1, 4, 2, 3}, "or up");
    Check(MovedFeature({1, 2}, 0, 2) == Indices{1, 2} && MovedFeature({1, 2}, 1, 1) == Indices{1, 2}, "or nowhere");
    editor::EditorNode node;
    Check(!SelectedIndices(node), "a block without a list has none");
    node.parameters["indices"] = Json::array({3, 1});
    Check(SelectedIndices(node) == Indices{3, 1}, "the list of a block is read");
    node.parameters["indices"] = Json::array({3, -1});
    Check(!SelectedIndices(node), "a list to repair is left to the field of numbers");
}

} // namespace

int main()
{
    try
    {
        FollowsTheNames();
        TellsSameNamesApart();
        FollowsALongDrawing();
        NamesMatchTheObservation();
        EditsTheList();
    }
    catch (std::exception const& error)
    {
        std::cerr << "FAILED: unexpected exception: " << error.what() << '\n';
        ++failures;
    }
    if (failures != 0)
    {
        std::cerr << failures << " feature name check(s) failed\n";
        return 1;
    }
    std::cout << "PPOKit feature name tests passed\n";
    return 0;
}
