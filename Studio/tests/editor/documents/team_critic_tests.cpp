// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The "team_critic" section made by choices: what is offered is what the parser accepts,
 *        and a section made this way is the one that was written by hand, to the same identity.
 */
#include "ppokit/editor/team_critic.hpp"
#include "ppokit/editor/task_edit.hpp"

#include "ppokit/schema/task_schema.hpp"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>

namespace {

using namespace ppokit;
using editor::GraphDocument;
using editor::Network;
using editor::TeamCriticForm;
using Json = nlohmann::ordered_json;

int failures = 0;

void Check(bool condition, std::string const& description)
{
    if (!condition)
    {
        std::cerr << "FAILED: " << description << '\n';
        ++failures;
    }
}

std::string ReadFile(std::filesystem::path const& path)
{
    std::ifstream file(path);
    std::stringstream text;
    text << file.rdbuf();
    return text.str();
}

std::filesystem::path const TeamGraph = PPOKIT_TEAM_GRAPH_PROJECT;

/** @brief The network of a file without its section. */
GraphDocument WithoutSection(std::string const& text)
{
    Json root = Json::parse(text);
    root.erase("team_critic");
    return GraphDocument::Open(root.dump());
}

bool Offers(TeamCriticForm const& form, std::string const& block)
{
    return std::any_of(form.blocks.begin(), form.blocks.end(),
        [&block](schema::TeamCriticBlock const& candidate) { return candidate.name == block; });
}

TeamCriticForm::Part const& PartOf(TeamCriticForm const& form, std::string const& key)
{
    return *std::find_if(form.parts.begin(), form.parts.end(),
        [&key](TeamCriticForm::Part const& part) { return key == part.part.key; });
}

/** @brief Chooses the block, then each group, as the panel does; every choice must be offered. */
void Choose(GraphDocument& document, schema::TaskSchema const& task, Json const& section, std::string const& what)
{
    std::string const features = section.at("features").get<std::string>();
    if (section.value("pad_features", false)) document.SetTeamCritic({{"pad_features", true}});
    Check(Offers(ReadTeamCriticForm(document, task), features), what + ": '" + features + "' is offered");
    document.SetTeamCritic({{"features", features}});
    for (schema::TeamCriticPart const& part : schema::TeamCriticParts())
    {
        TeamCriticForm const form = ReadTeamCriticForm(document, task);
        std::string const group = section.at(part.key).get<std::string>();
        auto const& choices = PartOf(form, part.key).choices;
        Check(std::find(choices.begin(), choices.end(), group) != choices.end(),
            what + ": " + group + " is offered for " + part.key);
        document.SetTeamCritic(TeamCriticGroupChange(form, part.key, group));
    }
}

/** @brief Made by choices, the section is the one of the file, key for key; each choice is one undo step. */
void MadeByChoices()
{
    auto const task = schema::LoadTaskSchema((TeamGraph / "task.json").string());
    std::string const text = ReadFile(TeamGraph / "network.json");
    GraphDocument const written = GraphDocument::Open(text);
    GraphDocument document = WithoutSection(text);
    document.SetTeamCriticRequired(true);
    std::string const before = document.GraphJson();
    Check(!document.Validate(task).valid && document.Validate(task).teamCritic,
        "without the section, the problem is said to be the team critic");
    Check(document.Validate(task).message.find("write it") == std::string::npos,
        "nobody is asked to write the file by hand: " + document.Validate(task).message);

    Choose(document, task, written.TeamCritic(), "team graph");
    Check(document.GraphJson() == written.GraphJson(), "the choices write the section of the file");
    Check(document.Validate(task).valid, "and it trains: " + document.Validate(task).message);

    std::string const made = document.GraphJson();
    for (int step = 0; step < 6; ++step) document.Undo();
    Check(document.GraphJson() == before && !document.CanUndo(), "six choices are six undo steps");
    for (int step = 0; step < 6; ++step) document.Redo();
    Check(document.GraphJson() == made, "redo makes them again");

    document.RenameNode(Network::Actor, "embed", "agent");
    Check(document.TeamCritic().at("features") == "agent" && document.Validate(task).valid,
        "a section made by choices follows the name of its block");
    document.SetTeamCritic({{"own", nullptr}});
    Check(!document.TeamCritic().contains("own") && document.Validate(task).field == "own",
        "a part taken away is the one reported: " + document.Validate(task).message);
    document.SetTeamCritic(nullptr);
    Check(document.TeamCritic().is_null(), "the whole section may go");
}

/** @brief What is offered, and what is not, is decided by the parser. */
void OffersWhatTheParserAccepts()
{
    auto const task = schema::LoadTaskSchema((TeamGraph / "task.json").string());
    std::string const text = ReadFile(TeamGraph / "network.json");
    GraphDocument document = GraphDocument::Open(text);
    TeamCriticForm const form = ReadTeamCriticForm(document, task);
    Check(form.team && form.written && form.problem.empty() && form.blocks.size() == 1 && Offers(form, "embed"),
        "the groups hold 4 values: only the block of 4 values is offered");
    Check(form.blocks.front().width == 4, "with its size");
    Check(PartOf(form, "mean").choices == std::vector<std::string>{"critic.own", "critic.team_mean", "critic.team_max"}
            && PartOf(form, "team_fraction").choices
                == std::vector<std::string>{"critic.living_fraction", "critic.team_fraction"},
        "a part is offered the groups of its size");
    Check(form.paddingMatters && !form.padding, "completing with zeros would offer the narrower input block");

    // Every offer trains; every block left out is refused by the parser when it is written.
    for (bool const padding : {false, true})
    {
        for (editor::EditorNode const& node : document.At(Network::Actor).nodes)
        {
            GraphDocument tried = GraphDocument::Open(text);
            tried.SetTeamCritic({{"features", node.name}, {"pad_features", padding ? Json(true) : Json()}});
            bool const offered = Offers(ReadTeamCriticForm(tried, task), node.name);
            Check(offered == tried.Validate(task).valid, "'" + node.name + "' is offered when it trains, and only then"
                    + (padding ? " (completed with zeros)" : ""));
        }
    }

    // A block only the critic reads is refused by the parser until it is chosen: it must be offered before.
    GraphDocument aside = WithoutSection(text);
    std::string const summary = aside.AddNode(Network::Actor, schema::BlockType::Dense, {0, 0});
    aside.SetParameter(Network::Actor, summary, "width", 4);
    aside.Connect(Network::Actor, "trunk", summary, "");
    Check(!aside.Validate(task).valid && Offers(ReadTeamCriticForm(aside, task), summary),
        "a block that nothing reads yet is offered");
    Choose(aside, task, Json{{"features", summary}, {"own", "critic.own"}, {"mean", "critic.team_mean"},
        {"max", "critic.team_max"}, {"living_fraction", "critic.living_fraction"},
        {"team_fraction", "critic.team_fraction"}}, "a block for the critic alone");
    Check(aside.Validate(task).valid, "and trains once chosen: " + aside.Validate(task).message);

    // A group already given changes places: a mistake takes one choice.
    document.SetTeamCritic(TeamCriticGroupChange(form, "mean", "critic.team_max"));
    Check(document.TeamCritic().at("mean") == "critic.team_max" && document.TeamCritic().at("max") == "critic.team_mean"
            && document.Validate(task).valid,
        "two parts exchange their groups");
    document.Undo();
    Check(document.GraphJson() == GraphDocument::Open(text).GraphJson(), "in one undo step");

    // An actor that cannot be read offers nothing, and says so.
    document.Disconnect(Network::Actor, "trunk", "");
    TeamCriticForm const broken = ReadTeamCriticForm(document, task);
    Check(broken.blocks.empty() && !broken.problem.empty() && broken.features == "embed",
        "an actor to repair comes first; what was chosen stays");

    // The parser wants one group for each part: otherwise no block can fit, and the reason is their number.
    for (std::size_t const count : {std::size_t{3}, std::size_t{6}})
    {
        auto other = task;
        other.critic->groups.resize(count, other.critic->groups.back());
        other.critic->groups.back().name = "last";
        TeamCriticForm const wrong = ReadTeamCriticForm(GraphDocument::Open(text), other);
        Check(wrong.blocks.empty() && !wrong.paddingMatters
                && wrong.problem == "task.json \"critic\" needs one group for each part: 5, not " + std::to_string(count) + ".",
            "the number of groups is the reason given: " + wrong.problem);
    }
    // Five groups, but only two of the size of the block.
    auto uneven = task;
    uneven.critic->groups[2] = uneven.critic->groups.back();
    uneven.critic->groups[2].name = "extra";
    TeamCriticForm const unfit = ReadTeamCriticForm(GraphDocument::Open(text), uneven);
    Check(unfit.blocks.empty() && unfit.problem.find("three") != std::string::npos,
        "a block needs three groups of its size: " + unfit.problem);

    // What no field can hold is listed, to be removed.
    GraphDocument odd = GraphDocument::Open(text);
    odd.SetTeamCritic({{"pad_features", "yes"}, {"colour", 1}});
    Check(ReadTeamCriticForm(odd, task).refused == std::vector<std::string>{"pad_features", "colour"},
        "a setting that does not read and one that is unknown are listed");
    odd.SetTeamCritic({{"pad_features", nullptr}, {"colour", nullptr}});
    Check(ReadTeamCriticForm(odd, task).refused.empty() && odd.Validate(task).valid, "without them the section trains");

    auto const alone = schema::LoadTaskSchema(PPOKIT_CORRIDOR_TASK);
    Check(!ReadTeamCriticForm(GraphDocument(), alone).team, "a task of one agent has no team critic to choose");
}

/**
 * @brief The proof on a whole network: without its section, then with the same
 *        choices made one by one, is the same file and the same identity (graph_hash).
 */
void SameIdentityAsWrittenByHand(std::string const& name, std::filesystem::path const& project)
{
    auto const task = schema::LoadTaskSchema((project / "task.json").string());
    std::string const text = ReadFile(project / "network.json");
    GraphDocument const written = GraphDocument::Open(text);
    GraphDocument document = WithoutSection(text);
    // Its observers come from a library of the game, not built here; they are no part of the identity.
    auto const identityOf = [&task](GraphDocument const& of) {
        Json root = Json::parse(of.GraphJson());
        root.erase("observers");
        root.erase("components");
        return schema::ArtifactIdentityOf(task, schema::ParseBlockGraph(root.dump(), "network.json", task)).graphHash;
    };
    std::uint64_t const without = identityOf(document);
    for (std::string const& reference : std::vector<std::string>(document.ComponentReferences()))
    {
        document.RemoveComponentLibrary(reference);
    }
    std::vector<editor::EditorNode> const observers = document.At(Network::Observers).nodes;
    document.Grouped([&]() {
        for (editor::EditorNode const& node : observers) document.RemoveNode(Network::Observers, node.name);
    });
    Choose(document, task, written.TeamCritic(), name);
    Check(document.Validate(task).valid, name + ": trains: " + document.Validate(task).message);
    std::uint64_t const expected = identityOf(written);
    Check(identityOf(document) == expected && expected != without, name + ": same graph_hash as the file");
    Json original = Json::parse(written.GraphJson());
    original.erase("observers");
    original.erase("components");
    Check(Json::parse(document.GraphJson()).dump() == original.dump(), name + ": same text as the file");
    std::cout << name << ": graph_hash " << std::hex << expected << std::dec << " made by choices\n";
}

/** @brief The same block editor can save and reopen independent actor and critic memories. */
void TeamMemories()
{
    auto const task = schema::LoadTaskSchema(TeamGraph / "task.json");
    for (auto const type : {schema::BlockType::Gru, schema::BlockType::Lstm})
    {
        auto document = GraphDocument::Open(ReadFile(TeamGraph / "network.json"));
        auto const memory = document.AddNode(Network::Critic, type, {240, 120});
        document.Connect(Network::Critic, "trunk", memory, "");
        document.Connect(Network::Critic, memory, "value", "");
        auto const saved = document.GraphJson();
        auto const reopened = GraphDocument::Open(saved, document.LayoutJson());
        Check(reopened.Validate(task).valid && reopened.GraphJson() == saved,
            "a recurrent critic reopens without changing the actor or team inputs: " + reopened.Validate(task).message);
    }
}

/** @brief An embedding needs raw category indices even when its task group has no action mask. */
void PreserveRawCategories()
{
    schema::Project project;
    project.root = std::filesystem::temp_directory_path() / "ppokit_team_raw_categories";
    std::filesystem::create_directories(project.root);
    auto const before = ReadFile(TeamGraph / "task.json");
    std::ofstream(project.Task()) << before;
    auto network = Json::parse(ReadFile(TeamGraph / "network.json"));
    network["actor"]["nodes"]["embed"] = {{"type", "embedding"}, {"categories", 3}, {"width", 2}};
    std::ofstream(project.Network()) << network.dump();
    auto const task = schema::LoadTaskSchema(project.Task());
    (void)schema::LoadBlockGraph(project.Network(), task);
    auto edit = editor::EditTaskEntry(task, editor::TaskSection::Observation, "line");
    edit.runningNormalization = true;
    for (bool const rename : {false, true})
    {
        if (rename) edit.names.at(0) = "newOffset";
        bool refused = false;
        try
        {
            editor::SaveTaskEdit(project, before, edit);
        }
        catch (schema::SchemaError const& error)
        {
            refused = std::string(error.what()).find("category numbers") != std::string::npos;
        }
        Check(refused && ReadFile(project.Task()) == before,
            rename ? "renaming a category does not make it safe to normalize" : "the editor leaves raw category indices intact");
    }
    std::filesystem::remove_all(project.root);
}

} // namespace

int main()
{
    try
    {
        MadeByChoices();
        TeamMemories();
        PreserveRawCategories();
        OffersWhatTheParserAccepts();
        SameIdentityAsWrittenByHand("team_graph", TeamGraph);
        SameIdentityAsWrittenByHand("starteam", PPOKIT_STARTEAM_PROJECT);
    }
    catch (std::exception const& error)
    {
        std::cerr << "FAILED: unexpected exception: " << error.what() << '\n';
        ++failures;
    }
    if (failures != 0)
    {
        std::cerr << failures << " team critic check(s) failed\n";
        return 1;
    }
    std::cout << "PPOKit team critic tests passed\n";
    return 0;
}
