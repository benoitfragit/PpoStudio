// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file tests/editor/reward_document_tests.cpp
 * @brief The rewards of compute.json drawn by gestures: made, renamed, removed, refused, and their weights saved.
 */
#include "ppokit/compute/project_task.hpp"
#include "ppokit/editor/graph_document.hpp"
#include "ppokit/editor/observation_graph.hpp"
#include "ppokit/editor/task_rewards.hpp"

#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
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

void WriteText(std::filesystem::path const& file, std::string const& text)
{
    std::ofstream(file, std::ios::binary) << text;
}

std::filesystem::path const Folder = PPOKIT_COMPUTED_FIXTURE;
std::string const TaskText = ReadText(Folder / "task.json");
schema::TaskSchema const Game = schema::ParseTaskSchema(TaskText, "task.json");
std::string const Signals = Json::parse(ReadText(Folder / "compute.json")).at("signals").dump();

/** @brief A compute.json that keeps the observation of the game, with these rewards. */
std::string Compute(std::string const& rewards)
{
    return R"({"schema": "ppokit.compute/1", "signals": )" + Signals
        + R"(, "observation": {"nodes": {}, "edges": [], "groups": {"clock": "native", "motion": "native"}}, "rewards": )" + rewards + "}";
}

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
    for (editor::EditorNode const& node : document.At(Network::Rewards).nodes)
        if (node.name == name) return &node;
    return nullptr;
}

void NothingNew()
{
    editor::GraphDocument plain = editor::GraphDocument::Open(ReadText(Folder / "network.json"));
    std::string const layout = plain.LayoutJson();
    plain.OpenObservation(TaskText, Game, {});
    Check(!plain.OffersRewards() && plain.ObservationJson().empty() && plain.LayoutJson() == layout && plain.Validate(Game).valid,
        "a project without signals shows no rewards, and has no new file");
    Check(Refusal([&] { plain.AddReward({}); }).find("describes no signals") != std::string::npos, "nor can it make one");

    editor::GraphDocument const document = Open();
    Check(document.OffersRewards() && document.ObservationJson().empty() && document.LayoutJson() == layout,
        "with signals the rewards are offered, and nothing is to save yet");
    Check(document.At(Network::Rewards).nodes.size() == 1 && document.OwnedByGame(*Node(document, "reward.Near")), "the reward of the game is shown");

    schema::TaskSchema several = Game;
    several.maximumAgents = 2;
    editor::GraphDocument mates = Open();
    mates.FollowTask(TaskText, several);
    Check(Refusal([&] { mates.AddReward({}); }).find("not for a team") != std::string::npos, "a team is refused, with the reason");
    Check(Refusal([&] { mates.ComputeReward("reward.Near", true); }).find("not for a team") != std::string::npos, "for a reward of the game too");
    Check(mates.ObservationJson().empty(), "and nothing changed");
}

/** @brief Every gesture of the page: signals before and after the step, the action and the end, to rewards. */
void DrawnByGestures()
{
    editor::GraphDocument document = Open();
    auto const signal = [&document](char const* name) { return document.AddSignal(name, {}, Network::Rewards); };
    auto const block = [&document](ComputeType type) { return document.AddComputation(type, {}, Network::Rewards); };
    auto const connect = [&document](std::string const& source, std::string const& target, std::string const& port) {
        document.Connect(Network::Rewards, source, target, port);
    };
    std::string const reward = document.AddReward({});
    editor::Validation validation = document.Validate(Game);
    Check(!validation.valid && validation.network == Network::Rewards && validation.node == reward && validation.field == editor::PointsPort
            && validation.detail.find("reads nothing") != std::string::npos,
        "a new reward waits for its wire: " + validation.message);

    std::string const after = signal("after.speed");
    std::string const before = signal("before.speed");
    Check(after == "speed" && before == "speed_before", "an input says when it is read: " + after + ", " + before);
    std::string const gained = block(ComputeType::Subtract);
    connect(after, gained, "a");
    connect(before, gained, "b");
    connect(gained, reward, editor::PointsPort);
    document.RenameNode(Network::Rewards, reward, "Gained");
    document.SetParameters(Network::Rewards, "reward.Gained", Json{{"label", "Speed gained"}, {"weight", 2}});
    std::string const force = signal("action.force");
    std::string const effort = document.AddReward({});
    connect(force, effort, editor::PointsPort);
    std::string const lost = signal("end.terminated");
    std::string const end = document.AddReward({});
    connect(lost, end, editor::PointsPort);
    validation = document.Validate(Game);
    Check(validation.valid && validation.computedTask, "the drawing is complete: " + validation.message);
    auto const& rewards = validation.computedTask->rewards;
    Check(rewards.size() == 4 && rewards[0].name == "Near" && rewards[1].name == "Gained" && rewards[1].label == "Speed gained"
            && rewards[1].weight == 2.0 && rewards[2].weight == 1.0,
        "the new rewards follow those of the game, with their label and their weight");
    Json const zone = Json::parse(document.ObservationJson()).at("rewards");
    Check(zone.at("channels").at("Gained") == Json({{"from", "subtract_1"}, {"weight", 2}, {"label", "Speed gained"}})
            && !zone.at("channels").contains("Near"),
        "compute.json has the reward, and leaves out the one the game gives: " + zone.dump());

    // A wire takes the place of a constant.
    document.Disconnect(Network::Rewards, gained, "b");
    document.SetParameter(Network::Rewards, gained, "b", 3);
    connect(before, gained, "b");
    Check(!Node(document, gained)->parameters.contains("b"), "a wire takes the place of a constant");
    // A block put on the wire of a reward.
    std::size_t edge = 0;
    while (document.At(Network::Rewards).edges[edge].target != "reward.Gained") ++edge;
    document.Grouped([&] { document.InsertOnWire(Network::Rewards, edge, block(ComputeType::Absolute), "value"); });
    Check(document.Validate(Game).valid && Json::parse(document.ObservationJson()).at("rewards").at("channels").at("Gained").at("from") == "abs_1",
        "a block dropped on the wire of a reward goes between: " + document.Validate(Game).message);

    std::string const wide = signal("after.place");
    Check(Refusal([&] { connect(wide, "reward.Gained", editor::PointsPort); }).find("gives 2 values") != std::string::npos,
        "a vector is not a reward");
    document.RemoveNode(Network::Rewards, wide);

    Check(Refusal([&] { document.RenameNode(Network::Rewards, "reward.Gained", "Near"); }).find("already named") != std::string::npos,
        "two rewards do not share a name");
    Check(!Refusal([&] { document.RenameNode(Network::Rewards, "reward.Gained", "my reward"); }).empty(), "a name is an identifier");
    std::string const drawn = document.ObservationJson();
    editor::GraphDocument const again = Open(drawn, document.LayoutJson());
    Check(again.ObservationJson() == drawn && nlohmann::json::parse(again.LayoutJson()) == nlohmann::json::parse(document.LayoutJson()),
        "saved and opened again, it is the same drawing");
    while (document.CanUndo()) document.Undo();
    Check(document.ObservationJson().empty(), "everything can be undone");
    while (document.CanRedo()) document.Redo();
    Check(document.ObservationJson() == drawn, "and done again");
    document.RemoveNode(Network::Rewards, "reward.Gained");
    Check(Node(document, "reward.Gained") == nullptr, "a reward is removed");
}

/** @brief A reward of the game made here: its label and its weight stay in task.json. */
void MadeAgain()
{
    editor::GraphDocument document = Open();
    Check(!Refusal([&] { document.RemoveNode(Network::Rewards, "reward.Near"); }).empty(), "a reward of the game is not removed");
    document.ComputeReward("reward.Near", true);
    document.Connect(Network::Rewards, document.AddSignal("after.speed", {}, Network::Rewards), "reward.Near", editor::PointsPort);
    editor::Validation const validation = document.Validate(Game);
    Check(validation.valid && validation.computedTask->rewards.size() == 1, "the reward of the game is computed: " + validation.message);
    Check(Json::parse(document.ObservationJson()).at("rewards").at("channels").at("Near") == Json({{"from", "speed"}, {"replaces", true}}),
        "with nothing of task.json said twice");
    Check(!Refusal([&] { document.RenameNode(Network::Rewards, "reward.Near", "Close"); }).empty()
            && !Refusal([&] { document.RemoveNode(Network::Rewards, "reward.Near"); }).empty(),
        "it keeps the name of the game, and its settings give it back");
    document.ComputeReward("reward.Near", false);
    Check(Node(document, "reward.Near")->type == editor::GameRewardType && document.At(Network::Rewards).edges.empty(), "given back, its wire goes");
    document.RemoveNode(Network::Rewards, "speed");
    Check(document.ObservationJson().empty(), "and nothing is computed any more");

    // The game no longer gives it: the reward is the project's own, to rename or to remove.
    std::string other = TaskText;
    other.replace(other.find("\"Near\""), 6, "\"Close\"");
    schema::TaskSchema const game = schema::ParseTaskSchema(other, "task.json");
    editor::GraphDocument lost = Open(Compute(
        R"({"nodes": {"speed": {"type": "input", "from": "after.speed"}}, "edges": [], "channels": {"Near": {"from": "speed", "replaces": true}}})"));
    lost.FollowTask(other, game);
    Check(!lost.Validate(game).valid && lost.Validate(game).node == "reward.Near" && Node(lost, "reward.Close") != nullptr,
        "a reward the game lost is shown: " + lost.Validate(game).message);
    lost.RenameNode(Network::Rewards, "reward.Near", "Mine");
    Check(lost.Validate(game).valid, "renamed, it is a reward of the project: " + lost.Validate(game).message);

    // The game now gives a reward of a name taken here.
    editor::GraphDocument twice = Open(Compute(
        R"({"nodes": {"speed": {"type": "input", "from": "after.speed"}}, "edges": [], "channels": {"Close": {"from": "speed"}}})"));
    twice.FollowTask(other, game);
    Check(twice.Validate(game).node == "reward.Close", "the same name twice is shown: " + twice.Validate(game).message);
    twice.RemoveNode(Network::Rewards, "reward.Close");
    Check(Node(twice, "reward.Close") != nullptr && Node(twice, "reward.Close")->type == editor::GameRewardType, "removed, the one of the game is back");
}

/** @brief What compute.json gets wrong is said at the right block. */
void ErrorsAtTheirBlock()
{
    struct Case final
    {
        char const* nodes;
        char const* edges;
        char const* channels;
        char const* node;
        char const* field;
    };
    for (Case const& wrong : {
             Case{R"("odd": {"type": "input", "from": "after.nothing"})", "", R"("Odd": {"from": "odd"})", "odd", "from"},
             Case{R"("speed": {"type": "input", "from": "after.speed"}, "half": {"type": "divide", "a": 1})", "", R"("Odd": {"from": "speed"})", "half", "b"},
             Case{R"("place": {"type": "input", "from": "after.place"})", "", R"("Odd": {"from": "place"})", "reward.Odd", "points"},
             Case{R"("speed": {"type": "input", "from": "after.speed"})", "", R"("Odd": {"from": "speed", "weight": "big"})", "reward.Odd", "weight"},
             Case{R"("speed": {"type": "input", "from": "after.speed"}, "force": {"type": "input", "from": "action.force"})", "",
                 R"("Odd": {"from": "speed"})", "force", ""}})
    {
        editor::GraphDocument const document = Open(Compute(std::string(R"({"nodes": {)") + wrong.nodes + R"(}, "edges": [)" + wrong.edges
            + R"(], "channels": {)" + wrong.channels + "}}"));
        editor::Validation const validation = document.Validate(Game);
        Check(!validation.valid && validation.network == Network::Rewards && validation.node == wrong.node && validation.field == wrong.field,
            std::string(wrong.node) + "." + wrong.field + ": " + validation.node + "." + validation.field + ": " + validation.message);
    }
    editor::GraphDocument const wire = Open(Compute(
        R"({"nodes": {"speed": {"type": "input", "from": "after.speed"}, "bent": {"type": "tanh"}}, "edges": [["speed", "bent.wrong"]], "channels": {"Odd": {"from": "bent"}}})"));
    editor::Validation const validation = wire.Validate(Game);
    Check(validation.edge && wire.At(Network::Rewards).edges[*validation.edge].port == "wrong", "a wrong wire is shown, not that of the reward: " + validation.message);

    // One value of a vector, as a file may say it: a block put on this wire keeps the value, or gives one number.
    std::string const second = Compute(R"({"nodes": {"place": {"type": "input", "from": "after.place"}}, "edges": [], "channels": {"Far": {"from": "place.1"}}})");
    for (auto const& [type, from] : {std::pair<ComputeType, char const*>{ComputeType::Absolute, "abs_1.1"}, {ComputeType::Length, "length_1"}})
    {
        editor::GraphDocument vector = Open(second);
        vector.InsertOnWire(Network::Rewards, 0, vector.AddComputation(type, {}, Network::Rewards), "value");
        Check(vector.Validate(Game).valid && Json::parse(vector.ObservationJson()).at("rewards").at("channels").at("Far").at("from") == from,
            std::string("a block on one value of a vector: ") + vector.Validate(Game).message);
    }

    std::string quiet = TaskText;
    quiet.replace(quiet.find("\"rewards\""), std::string::npos, "\"rewards\": {} }");
    editor::GraphDocument none = Open({}, {}, quiet);
    schema::TaskSchema const game = schema::ParseTaskSchema(quiet, "task.json");
    Check(none.Validate(game).message.find("no reward") != std::string::npos, "a project without any reward cannot train");
    none.Connect(Network::Rewards, none.AddSignal("after.speed", {}, Network::Rewards), none.AddReward({}), editor::PointsPort);
    Check(none.Validate(game).valid, "until one is made: " + none.Validate(game).message);
}

/** @brief A signal read by a reward alone also makes its description worth saving. */
void SignalsThatChange()
{
    editor::GraphDocument document = Open(Compute(
        R"({"nodes": {"speed": {"type": "input", "from": "before.speed"}}, "edges": [], "channels": {"Fast": {"from": "speed"}}})"));
    Json signals = Json::parse(Signals);
    document.SetSignals(signals.dump());
    Check(!document.SignalsChanged(), "the same signals change nothing");
    signals.at("signals")[1]["unit"] = "km/h";
    document.SetSignals(signals.dump());
    Check(document.SignalsChanged(), "another unit for a signal that a reward reads is a change to save");
}

/** @brief The weight of a reward made here is in compute.json, that of a reward of the game in task.json. */
void Weights()
{
    std::filesystem::path const folder = std::filesystem::temp_directory_path() / "ppokit_reward_document";
    std::filesystem::remove_all(folder);
    std::filesystem::create_directories(folder / "checkpoints");
    schema::Project project;
    project.root = folder;
    project.compute = "compute.json";
    std::string const compute = Compute(R"({"nodes": {"speed": {"type": "input", "from": "after.speed"}, "force": {"type": "input", "from": "action.force"}},
        "edges": [], "channels": {"Fast": {"from": "speed", "label": "Fast", "weight": 2}, "Near": {"from": "force", "replaces": true}}})");
    WriteText(folder / "task.json", TaskText);
    WriteText(folder / "compute.json", compute);
    editor::GraphDocument page = Open(compute);
    page.RenameNode(Network::Rewards, "speed", "quick");

    editor::SaveRewardWeight(project, "Fast", 2.0);
    Check(ReadText(folder / "compute.json") == compute && ReadText(folder / "task.json") == TaskText, "the weight already there writes nothing");
    editor::SaveRewardWeight(project, "Near", 0.5);
    Check(ReadText(folder / "compute.json") == compute && Json::parse(ReadText(folder / "task.json")).at("rewards").at("Near").at("weight") == 0.5,
        "a reward of the game keeps its weight in task.json, computed or not");
    std::string const task = ReadText(folder / "task.json");
    editor::SaveRewardWeight(project, "Fast", 0.25);
    Json const written = Json::parse(ReadText(folder / "compute.json"));
    Json expected = Json::parse(compute);
    expected.at("rewards").at("channels").at("Fast").at("weight") = 0.25;
    Check(written == expected && ReadText(folder / "task.json") == task, "the other in compute.json, and nothing else changes: " + written.dump());
    auto const effective = ppokit::compute::LoadProjectTask(project).effective.rewards;
    Check(effective.size() == 2 && effective[0].weight == 0.5 && effective[1].weight == 0.25, "both are read back, those of the game first");

    // The drawing held by the other page takes the weight; an undo does not bring the former one back.
    page.TakeRewardWeight("Fast", 0.25);
    page.Undo();
    Check(Node(page, "reward.Fast")->parameters.at("weight") == 0.25 && Node(page, "speed") != nullptr, "undo gives the block back, not the weight");

    for (auto const& [reward, weight] : {std::pair<char const*, double>{"Nope", 1.0}, {"Fast", std::numeric_limits<double>::infinity()}})
    {
        std::string error;
        try
        {
            editor::SaveRewardWeight(project, reward, weight);
        }
        catch (std::exception const& refused)
        {
            error = refused.what();
        }
        Check(error.find(reward) != std::string::npos && Json::parse(ReadText(folder / "compute.json")) == written, "refused, and the file kept: " + error);
    }
    std::filesystem::remove_all(folder);
}

} // namespace

int main()
{
    try
    {
        NothingNew();
        DrawnByGestures();
        MadeAgain();
        ErrorsAtTheirBlock();
        SignalsThatChange();
        Weights();
    }
    catch (std::exception const& error)
    {
        std::cerr << "FAILED: " << error.what() << '\n';
        ++failures;
    }
    std::cout << (failures == 0 ? "reward document: OK\n" : "reward document: FAILED\n");
    return failures == 0 ? 0 : 1;
}
