// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file tests/editor/action_document_tests.cpp
 * @brief The actions of compute.json drawn by gestures: computed, given back, kept by the other drawings, refused.
 */
#include "ppokit/compute/project_task.hpp"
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

std::filesystem::path const Folder = PPOKIT_COMPUTED_FIXTURE;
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

editor::EditorNode const* Node(editor::GraphDocument const& document, std::string const& name)
{
    for (editor::EditorNode const& node : document.At(Network::Actions).nodes)
        if (node.name == name) return &node;
    return nullptr;
}

void NothingNew()
{
    editor::GraphDocument const document = Open();
    Check(document.OffersActions() && document.ObservationJson().empty() && document.LayoutJson().find("actions") == std::string::npos,
        "the actions are offered, and nothing is to save yet");
    editor::EditorNode const* const force = Node(document, "command.force");
    Check(document.At(Network::Actions).nodes.size() == 1 && force != nullptr && force->type == editor::GameCommandType && document.OwnedByGame(*force),
        "the action of the game is shown, sent as decided");
}

void AFilter()
{
    editor::GraphDocument document = Open();
    std::string const wanted = document.AddSignal("action.force", {}, Network::Actions);
    std::string const last = document.AddSignal("previous.force", {}, Network::Actions);
    std::string const speed = document.AddSignal("speed", {}, Network::Actions);
    Check(wanted == "force" && last == "force_before" && Node(document, speed)->parameters.at("from") == "signal.speed", "each input is named after what it reads");
    std::string const kept = document.AddComputation(ComputeType::Multiply, {}, Network::Actions);
    document.Connect(Network::Actions, last, kept, "a");
    document.SetParameter(Network::Actions, kept, "b", 0.75);
    std::string const mixed = document.AddComputation(ComputeType::Add, {}, Network::Actions);
    document.Connect(Network::Actions, kept, mixed, "a");
    document.Connect(Network::Actions, wanted, mixed, "b");
    document.ComputeCommand("command.force", true);
    editor::Validation const open = document.Validate(Game);
    Check(!open.valid && open.network == Network::Actions && open.node == "command.force" && open.field == editor::CommandPort,
        "an action that reads nothing is shown at its port: " + open.message);
    document.Connect(Network::Actions, mixed, "command.force", editor::CommandPort);
    document.RemoveNode(Network::Actions, speed);
    editor::Validation const done = document.Validate(Game);
    Check(done.valid && done.actionValues.count(mixed) == 1 && done.actionValues.at(mixed).size() == 1, "wired, it is sent: " + done.message);
    Json const written = Json::parse(document.ObservationJson()).at("actions");
    Check(written.at("commands") == Json{{"force", mixed}} && written.at("nodes").at(last).at("from") == "previous.force", "as in compute.json: " + written.dump());

    // Written, read, and written again by a change of another drawing: nothing is lost.
    std::string const text = document.ObservationJson();
    editor::GraphDocument again = Open(text, document.LayoutJson());
    Check(again.ObservationJson() == text && nlohmann::json::parse(again.LayoutJson()) == nlohmann::json::parse(document.LayoutJson()),
        "read back, it is the same file");
    (void)again.AddSignal("previous.force", {}, Network::Observation);
    Json const other = Json::parse(again.ObservationJson());
    Check(other.at("actions") == written && other.at("observation").at("nodes").at("force_before").at("from") == "previous.force",
        "the observation may read the action before, and leaves the actions as they are");
    again.Undo();

    std::string const place = document.AddSignal("place", {}, Network::Actions);
    Check(Refusal([&] { document.Connect(Network::Actions, place, "command.force", editor::CommandPort); }).find("an action is one number") != std::string::npos,
        "a vector is refused");
    Check(!Refusal([&] { document.RemoveNode(Network::Actions, "command.force"); }).empty()
            && !Refusal([&] { document.RenameNode(Network::Actions, "command.force", "push"); }).empty(),
        "an action of the game is neither removed nor renamed");
    document.Undo();
    document.ComputeCommand("command.force", false);
    Check(Node(document, "command.force")->type == editor::GameCommandType && Json::parse(document.ObservationJson()).at("actions").at("commands").empty(),
        "given back, it has no wire");
    document.Undo();
    Check(document.ObservationJson() == text, "and an undo computes it again");

    Json task = Json::parse(TaskText);
    for (auto& [name, group] : task.at("actions").items())
        group = Json{{"head", "categorical"}, {"categories", 3}, {"names", Json::array({"force"})}};
    std::string message;
    try
    {
        editor::GraphDocument const choices = Open({}, {}, task.dump());
        Check(!choices.OffersActions(), "a choice is not computed");
    }
    catch (std::exception const& error)
    {
        message = error.what();
    }
    Check(message.empty(), message);
}

} // namespace

int main()
{
    try
    {
        NothingNew();
        AFilter();
    }
    catch (std::exception const& error)
    {
        std::cerr << "FAILED: " << error.what() << '\n';
        ++failures;
    }
    std::cout << (failures == 0 ? "action document: OK\n" : "action document: FAILED\n");
    return failures == 0 ? 0 : 1;
}
