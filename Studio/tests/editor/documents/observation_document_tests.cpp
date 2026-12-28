// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file tests/editor/observation_document_tests.cpp
 * @brief compute.json drawn by gestures: the same computation as the file written by hand, undo, refusals, renames.
 */
#include "ppokit/compute/project_task.hpp"
#include "ppokit/editor/graph_document.hpp"
#include "ppokit/editor/observation_graph.hpp"

#include <algorithm>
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

std::filesystem::path const Folder = PPOKIT_COMPUTED_FIXTURE;
std::string const TaskText = ReadText(Folder / "task.json");
std::string const ComputeText = ReadText(Folder / "compute.json");
schema::TaskSchema const Game = schema::ParseTaskSchema(TaskText, "task.json");

editor::GraphDocument Open(std::string const& compute, std::string const& layout = {})
{
    editor::GraphDocument document = editor::GraphDocument::Open(ReadText(Folder / "network.json"));
    document.OpenObservation(TaskText, Game, compute, layout);
    if (compute.empty()) document.SetSignals(Json::parse(ComputeText).at("signals").dump());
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

editor::EditorNode const* Node(editor::GraphDocument const& document, std::string const& name)
{
    for (editor::EditorNode const& node : document.At(Network::Observation).nodes)
        if (node.name == name) return &node;
    return nullptr;
}

void NothingComputed()
{
    editor::GraphDocument document = Open({});
    Check(document.ObservationJson().empty(), "a project that computes nothing has no compute.json");
    Check(document.At(Network::Observation).nodes.size() == 2 && Node(document, "observation.motion") != nullptr,
        "its groups are shown all the same");
    editor::Validation const validation = document.Validate(Game);
    Check(validation.valid && !validation.computedTask, "the networks read the game");
    Check(document.LayoutJson() == editor::GraphDocument::Open(ReadText(Folder / "network.json")).LayoutJson(),
        "the layout file does not change for it");
    std::string const kept = Refusal([&] { document.RemoveNode(Network::Observation, "observation.clock"); });
    Check(kept.find("The game writes clock") != std::string::npos, "a group of the game is not removed: " + kept);
    // The order of the groups alone is a computation; put back, it is none.
    document.MoveGroup("observation.clock", true);
    Check(!document.ObservationJson().empty() && document.Validate(Game).computedTask->observation.groups.front().name == "motion",
        "another order of the groups is read by the networks");
    document.MoveGroup("observation.clock", false);
    Check(document.ObservationJson().empty(), "and forgotten once put back");
}

/** @brief Every gesture of the page, from an empty project to the computation of the fixture. */
void DrawnByGestures()
{
    editor::GraphDocument document = Open({});
    document.ComputeGroup("observation.motion", true, Game);
    editor::Validation validation = document.Validate(Game);
    Check(!validation.valid && validation.network == Network::Observation && validation.node == "observation.motion"
            && validation.field == "gap" && validation.detail.find("reads nothing") != std::string::npos,
        "an unfinished group says which value lacks a wire: " + validation.message);

    std::string const place = document.AddSignal("place", {0.F, 0.F});
    std::string const speed = document.AddSignal("speed", {0.F, 0.F});
    Check(place == "place" && speed == "speed", "an input has the name of its signal");
    std::string const distance = document.AddComputation(schema::ComputeType::Subtract, {});
    std::string const gap = document.AddComputation(schema::ComputeType::Divide, {});
    std::string const drift = document.AddComputation(schema::ComputeType::Sine, {});
    std::string const cart = document.AddComputation(schema::ComputeType::Select, {});
    std::string const beacon = document.AddComputation(schema::ComputeType::Select, {});
    auto const connect = [&document](std::string const& source, std::string const& target, std::string const& port) {
        document.Connect(Network::Observation, source, target, port);
    };
    connect(place, cart, "value");
    connect(place, beacon, "value");
    document.SetParameter(Network::Observation, beacon, "indices", Json::array({1}));
    connect(beacon, distance, "a");
    connect(cart, distance, "b");
    connect(distance, gap, "a");
    document.SetParameter(Network::Observation, gap, "b", 3);
    connect(speed, drift, "value");
    connect(gap, "observation.motion", "gap");
    connect(drift, "observation.motion", "drift");
    validation = document.Validate(Game);
    Check(validation.valid, "the drawing is complete: " + validation.message);
    Check(validation.observationValues.at(cart) == std::vector<std::string>{"cart"}, "a select says the name of what it keeps");

    editor::Validation const byHand = Open(ComputeText).Validate(Game);
    Check(byHand.valid && byHand.computedTask && validation.computedTask
            && schema::SemanticHash(*byHand.computedTask) == schema::SemanticHash(*validation.computedTask),
        "drawn and written by hand are the same contract: a model of one is a model of the other");

    // A wire takes the place of a constant, and the constant can come back.
    connect(speed, gap, "b");
    Check(!Node(document, gap)->parameters.contains("b"), "a wire takes the place of a constant");
    document.Undo();
    Check(editor::ConstantText(*Node(document, gap), "b") == "3", "undo gives the constant back");
    while (document.CanUndo()) document.Undo();
    Check(document.ObservationJson().empty(), "everything can be undone");
    while (document.CanRedo()) document.Redo();
    Check(document.Validate(Game).valid, "and done again");
}

void SavedAndOpenedAgain()
{
    for (std::string const& text : {ComputeText, ReadText(PPOKIT_COMPUTE_FIXTURE)})
    {
        // The second fixture is for another task: only the text is compared here.
        Json const file = Json::parse(text);
        std::vector<std::string> groups;
        for (auto const& [group, value] : file.at("observation").at("groups").items())
            if (value.is_string()) groups.push_back(group);
        Json const written = editor::WriteObservation(editor::ReadObservation(text, groups), file.at("signals"));
        Check(written == editor::WriteObservation(editor::ReadObservation(written.dump(), groups), file.at("signals")),
            "a file saved is read back as it was drawn");
        // Only the port of an edge may be said another way: "gap" for "gap.a" when it is the only one left.
        auto const without = [](Json document) {
            for (Json& edge : document.at("observation").at("edges")) edge[1] = edge[1].get<std::string>().substr(0, edge[1].get<std::string>().find('.'));
            return document;
        };
        Check(without(written) == without(file), "a file opened and saved is the same file: " + Json::diff(file, written).dump());
    }
    editor::GraphDocument document = Open(ComputeText);
    document.MoveNode(Network::Observation, "gap", {123.F, 45.F});
    editor::GraphDocument const again = Open(document.ObservationJson(), document.LayoutJson());
    Check(Node(again, "gap")->position.x == 123.F, "the positions are kept in the layout file");
}

void Vectors()
{
    editor::GraphDocument document = Open({});
    std::string const place = document.AddSignal("place", {});
    std::string const speed = document.AddSignal("speed", {});
    std::string const group = document.AddGroup({});
    document.Connect(Network::Observation, place, group, editor::MorePort);
    document.Connect(Network::Observation, speed, group, editor::MorePort);
    Check(editor::FieldsOf(*Node(document, group)) == std::vector<std::string>{"cart", "beacon", "speed"},
        "a vector dropped on a group brings every value, by name");
    editor::Validation validation = document.Validate(Game);
    Check(validation.valid && validation.computedTask->observation.size == Game.observation.size + 3, "the group is complete: " + validation.message);
    std::size_t edge = 0;
    while (document.At(Network::Observation).edges[edge].target != group) ++edge;
    document.Grouped([&] {
        std::string const bent = document.AddComputation(schema::ComputeType::SoftSaturate, {});
        document.InsertOnWire(Network::Observation, edge, bent, "value");
    });
    validation = document.Validate(Game);
    Check(validation.valid && validation.observationValues.at("soft_saturate_1") == std::vector<std::string>{"cart", "beacon"},
        "a block put on a wire takes the whole vector: " + validation.message);
    auto const& edges = document.At(Network::Observation).edges;
    Check(std::count_if(edges.begin(), edges.end(), [&](editor::EditorEdge const& wire) { return wire.source == "soft_saturate_1"; }) == 2,
        "both values pass through it");

    document.RenameField(group, "beacon", "goal");
    document.MoveField(group, 1, 0);
    Check(editor::FieldsOf(*Node(document, group)) == std::vector<std::string>{"goal", "cart", "speed"} && document.Validate(Game).valid,
        "a value is renamed and moved with its wire");
    Check(!Refusal([&] { document.RenameField(group, "goal", "cart"); }).empty(), "two values do not share a name");
    std::string const wide = Refusal([&] { document.Connect(Network::Observation, "soft_saturate_1", group, "speed"); });
    Check(wide.find("gives 2 values and 1 is left") != std::string::npos, "a vector too long for the ports left is refused: " + wide);

    // One name is one value of the whole observation, those the game writes included.
    std::string const second = document.AddGroup({});
    document.RenameNode(Network::Observation, second, "echo");
    std::string const echo = editor::GroupNode("echo");
    document.Connect(Network::Observation, speed, echo, editor::MorePort);
    document.Connect(Network::Observation, speed, echo, editor::MorePort);
    Check(editor::FieldsOf(*Node(document, echo)) == std::vector<std::string>{"echo_speed", "echo_speed_2"},
        "a name of another group takes the name of its own group first");
    Check(document.Validate(Game).valid, "the two groups live together: " + document.Validate(Game).message);
    Check(!Refusal([&] { document.RenameField(echo, "echo_speed", "speed"); }).empty(), "nor two values of two groups");
    Check(!Refusal([&] { document.RenameField(echo, "echo_speed", Game.observation.groups.front().featureNames.front()); }).empty(),
        "nor a value of the game");
    document.RemoveNode(Network::Observation, echo);

    // The networks follow a group that is renamed.
    std::string const input = document.AddNode(Network::Actor, schema::BlockType::Input, {});
    document.SetParameter(Network::Actor, input, "from", group);
    document.RenameNode(Network::Observation, group, "radar");
    auto const& actor = document.At(Network::Actor).nodes;
    Check(actor.back().parameters.at("from") == "observation.radar", "the networks follow a group that is renamed");
    document.RemoveNode(Network::Observation, "observation.radar");
    Check(Node(document, "observation.radar") == nullptr, "a group added here is removed");
}

void Unfinished()
{
    editor::GraphDocument document = Open(ComputeText);
    document.Disconnect(Network::Observation, "distance", "a");
    editor::Validation validation = document.Validate(Game);
    Check(!validation.valid && validation.node == "distance" && validation.field == "a", "an open port is shown: " + validation.message);
    Check(validation.observationValues.count("distance") == 0 && validation.observationValues.count("drift") == 1,
        "the values known are still said");
    editor::GraphDocument const again = Open(document.ObservationJson());
    Check(!again.Validate(Game).valid && again.At(Network::Observation).edges.size() == document.At(Network::Observation).edges.size(),
        "an unfinished drawing is saved as it is");
    document.Undo();
    document.Connect(Network::Observation, "gap", "distance", "a");
    validation = document.Validate(Game);
    Check(!validation.valid && validation.message.find("cycle") != std::string::npos, "a loop is said, not followed: " + validation.message);
    document.Undo();
    document.ComputeGroup("observation.motion", false, Game);
    Check(Node(document, "observation.motion")->type == editor::GameGroupType, "a group goes back to the game");
    document.Undo();
    Check(document.Validate(Game).valid, "and comes back");
    Check(editor::ParseConstants("60, 480") == Json::array({60, 480}) && editor::ParseConstants(" 0.35 ") == Json(0.35)
            && !editor::ParseConstants("fast") && !editor::ParseConstants("1,,2") && !editor::ParseConstants("1e999"),
        "constants are numbers separated by commas");
}

/** @brief A task read again: what was computed stays and can be repaired, what was not is the game's. */
void AnotherTask()
{
    auto const changed = [](std::string text, std::string const& from, std::string const& to) {
        for (std::size_t at = text.find(from); at != std::string::npos; at = text.find(from, at + to.size())) text.replace(at, from.size(), to);
        return text;
    };
    std::string const renamedText = changed(TaskText, "\"motion\"", "\"moves\"");
    schema::TaskSchema const renamed = schema::ParseTaskSchema(renamedText, "task.json");

    // Nothing computed: an undo older than the new task does not bring its former groups back.
    editor::GraphDocument plain = Open({});
    plain.AddNode(Network::Actor, schema::BlockType::Dense, {});
    plain.FollowTask(renamedText, renamed);
    plain.Undo();
    Check(plain.ObservationJson().empty() && Node(plain, "observation.moves") != nullptr && Node(plain, "observation.motion") == nullptr,
        "undo keeps the groups of the task read last");
    plain.Redo();
    Check(plain.ObservationJson().empty(), "and redo too");

    editor::GraphDocument computed = Open(ComputeText);
    computed.FollowTask(renamedText, renamed);
    editor::Validation const lost = computed.Validate(renamed);
    Check(!lost.valid && lost.node == "observation.motion", "a computed group that the game lost is shown: " + lost.message);
    Check(!computed.OwnedByGame(*Node(computed, "observation.motion")), "it belongs to the project now");
    computed.RenameNode(Network::Observation, "observation.motion", "radar");
    computed.RenameField("observation.radar", "gap", "distance_left");
    computed.RenameField("observation.radar", "drift", "side");
    Check(computed.Validate(renamed).computedTask.has_value(), "under another name it is a group of its own: " + computed.Validate(renamed).message);
    computed.Undo();
    computed.Undo();
    computed.Undo();
    computed.RemoveNode(Network::Observation, "observation.motion");
    Check(Node(computed, "observation.motion") == nullptr, "or it is removed");
}

/** @brief The game changed the unit of a signal: the copy of compute.json has to be written again. */
void SignalsThatChange()
{
    editor::GraphDocument document = Open(ComputeText);
    Json signals = Json::parse(ComputeText).at("signals");
    document.SetSignals(signals.dump());
    Check(!document.SignalsChanged(), "the same description changes nothing");
    signals.at("signals")[2]["kind"] = "number";
    document.SetSignals(signals.dump());
    Check(!document.SignalsChanged(), "a signal that nothing reads changes nothing");
    signals.at("signals")[1]["unit"] = "km/h";
    document.SetSignals(signals.dump());
    Check(document.SignalsChanged(), "another unit for a signal that is read is a change to save");
    document.KeepObservationFile();
    Check(!document.SignalsChanged(), "once");
}

/** @brief The same signal wired twice by hand: a block put on one wire leaves the other. */
void OneWireOfTwo()
{
    editor::GraphDocument document = Open({});
    std::string const speed = document.AddSignal("speed", {});
    document.ComputeGroup("observation.motion", true, Game);
    document.Connect(Network::Observation, speed, "observation.motion", "gap");
    document.Connect(Network::Observation, speed, "observation.motion", "drift");
    std::string const sine = document.AddComputation(schema::ComputeType::Sine, {});
    document.InsertOnWire(Network::Observation, 0, sine, "value");
    for (editor::EditorEdge const& wire : document.At(Network::Observation).edges)
        if (wire.target == "observation.motion") Check(wire.source == (wire.port == "gap" ? sine : speed), wire.port + " reads " + wire.source);
}

void NamedInTheProject()
{
    std::filesystem::path const folder = std::filesystem::temp_directory_path() / "ppokit_observation_document";
    std::filesystem::remove_all(folder);
    std::filesystem::create_directories(folder);
    std::filesystem::path const manifest = folder / "project.json";
    std::ofstream(manifest, std::ios::binary) << "{\n  \"schema\": \"ppokit.project/1\",\n  \"libraries\": { \"environment\": \"game\" }\n}\n";
    editor::DeclareCompute(manifest, "compute.json");
    std::string const once = ReadText(manifest);
    Check(once == "{\n  \"schema\": \"ppokit.project/1\",\n  \"libraries\": { \"environment\": \"game\" },\n  \"compute\": \"compute.json\"\n}\n",
        "project.json gains one line: " + once);
    editor::DeclareCompute(manifest, "other.json");
    Check(ReadText(manifest) == once, "and is left alone when it names a file");
    std::ofstream(manifest, std::ios::binary) << "{\r\n  \"name\": \"a\"\r\n}\r\n";
    editor::DeclareCompute(manifest, "compute.json");
    Check(ReadText(manifest) == "{\r\n  \"name\": \"a\",\r\n  \"compute\": \"compute.json\"\r\n}\r\n", "its ends of line are kept");
    std::filesystem::remove_all(folder);
}

void SetsAreRefused()
{
    std::filesystem::path const team = PPOKIT_COMPUTED_TEAM_FIXTURE;
    std::string refusal;
    try
    {
        (void)editor::ReadObservation(ReadText(team / "compute.json"), {});
    }
    catch (schema::SchemaError const& error)
    {
        refusal = error.what();
    }
    Check(refusal.find("'mates' is a set") != std::string::npos, "a set is not drawn, nor lost by a Save: " + refusal);
}

} // namespace

int main()
{
    try
    {
        NothingComputed();
        DrawnByGestures();
        SavedAndOpenedAgain();
        Vectors();
        Unfinished();
        AnotherTask();
        SignalsThatChange();
        OneWireOfTwo();
        NamedInTheProject();
        SetsAreRefused();
    }
    catch (std::exception const& error)
    {
        std::cerr << "FAILED: " << error.what() << '\n';
        ++failures;
    }
    std::cout << (failures == 0 ? "observation document: OK\n" : "observation document: FAILED\n");
    return failures == 0 ? 0 : 1;
}
