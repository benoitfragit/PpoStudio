// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Looks for the agent a command of ppokit-run would load (documented in the header).
 */
#include "ppokit/editor/trained_agents.hpp"

#include "ppokit/eval/best_store.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <exception>
#include <filesystem>
#include <fstream>
#include <optional>
#include <stdexcept>
#include <system_error>

namespace ppokit::editor {
namespace {

/** @brief The role of models.json ppokit-run takes for BEST when no campaign promoted one. */
constexpr char HistoricalBestRole[] = "HISTORICAL_BEST";

bool Holds(std::vector<std::string> const& names, std::string const& name)
{
    return std::find(names.begin(), names.end(), name) != names.end();
}

/** @brief The value that follows `option` in `arguments`; empty without it. */
std::string ValueOf(std::vector<std::string> const& arguments, char const* option)
{
    auto const found = std::find(arguments.begin(), arguments.end(), option);
    return found != arguments.end() && std::next(found) != arguments.end() ? *std::next(found) : std::string();
}

bool IsFile(std::filesystem::path const& file)
{
    std::error_code error;
    return std::filesystem::is_regular_file(file, error);
}

/** @brief The agent a command selects: its arguments, completed by what project.json declares for it. */
struct AgentSelection final
{
    /** @brief BEST is asked (--best, --model BEST). */
    bool best = false;
    /** @brief Another role (LATEST, one of models.json); empty for BEST and without a role. */
    std::string role;
    std::string file;
    std::string suite;
};

/**
 * @brief Reads the selection of `command`; nothing for a declaration ppokit-run would refuse, nor for the teacher of the
 *        environment, which plays without an agent.
 */
std::optional<AgentSelection> SelectionOf(schema::Project const& project, schema::ProjectCommand command,
    std::vector<std::string> const& arguments)
{
    if (Holds(arguments, "--teacher")) return std::nullopt;
    AgentSelection selection;
    selection.best = Holds(arguments, "--best");
    selection.role = ValueOf(arguments, "--model");
    selection.file = ValueOf(arguments, "--policy");
    selection.suite = ValueOf(arguments, "--suite");
    bool const selected = selection.best || !selection.role.empty() || !selection.file.empty();
    try
    {
        // What the arguments leave open is as project.json declares it.
        schema::CommandPolicy const declared = schema::DeclaredPolicy(project, command);
        if (selection.suite.empty()) selection.suite = declared.suite;
        if (!selected)
        {
            selection.role = declared.role;
            selection.file = declared.file.u8string();
        }
    }
    catch (std::exception const&)
    {
        return std::nullopt;
    }
    if (selection.role == "BEST")
    {
        selection.best = true;
        selection.role.clear();
    }
    return selection;
}

} // namespace

std::vector<std::string> SuiteNames(schema::Project const& project, bool skipUnreadable)
{
    namespace fs = std::filesystem;
    std::vector<fs::path> files;
    std::error_code absent;
    for (fs::directory_entry const& entry : fs::directory_iterator(project.Evaluations(), absent))
    {
        if (entry.path().extension() == ".json") files.push_back(entry.path());
    }
    std::sort(files.begin(), files.end());
    std::vector<std::string> names;
    for (fs::path const& file : files)
    {
        try
        {
            std::ifstream in(file, std::ios::binary);
            nlohmann::json const suite = nlohmann::json::parse(in);
            if (suite.is_object() && suite.contains("suite") && suite.at("suite").is_string())
                names.push_back(suite.at("suite").get<std::string>());
        }
        catch (nlohmann::json::parse_error const& error)
        {
            if (!skipUnreadable) throw std::runtime_error(file.string() + ": " + error.what());
        }
    }
    return names;
}

TrainedAgents ReadTrainedAgents(schema::Project const& project, std::vector<std::string> const& suites,
    std::vector<schema::PolicyReference> const& references)
{
    TrainedAgents agents;
    agents.policy = IsFile(project.Policy());
    agents.latest = IsFile(project.TrainingPolicy());
    for (std::string const& suite : suites)
    {
        bool const historical = std::any_of(references.begin(), references.end(),
            [&](schema::PolicyReference const& reference) { return reference.role == HistoricalBestRole && reference.suite == suite; });
        if (historical || IsFile(eval::BestManifest(project.Checkpoints(), suite)))
        {
            agents.best.push_back(suite);
        }
    }
    return agents;
}

BestChoice ChooseBest(std::string const& suite, bool keepsBest, std::vector<std::string> const& withBest)
{
    if (suite.empty())
    {
        return withBest.empty() ? BestChoice{} : BestChoice{BestChoice::Kind::Found, withBest.front(), {}};
    }
    if (Holds(withBest, suite))
    {
        return {BestChoice::Kind::Found, suite, {}};
    }
    if (keepsBest || withBest.empty())
    {
        // Its own BEST is not there yet, or the project has none at all.
        return {};
    }
    if (withBest.size() == 1)
    {
        return {BestChoice::Kind::Found, withBest.front(), {}};
    }
    return {BestChoice::Kind::Several, {}, withBest};
}

MissingAgent MissingAgentOf(schema::Project const& project, schema::ProjectCommand command,
    std::vector<std::string> const& arguments, std::vector<std::string> const& suites,
    std::vector<std::string> const& keeping, TrainedAgents const& agents)
{
    if (command != schema::ProjectCommand::Evaluate && command != schema::ProjectCommand::Inference)
    {
        return {};
    }
    std::optional<AgentSelection> const selection = SelectionOf(project, command, arguments);
    if (!selection)
    {
        // The teacher needs none; a declaration ppokit-run would refuse, it says so itself.
        return {};
    }
    bool const best = selection->best;
    std::string const& role = selection->role;
    std::string const& file = selection->file;
    std::string const& suite = selection->suite;
    if (!suite.empty() && !Holds(suites, suite))
    {
        // A suite the project does not have: ppokit-run names it in its refusal.
        return {};
    }
    // The suites whose BEST may be loaded: the one named, else all of them.
    std::vector<std::string> const asked = suite.empty() ? suites : std::vector<std::string>{suite};
    bool const anyBest = std::any_of(asked.begin(), asked.end(), [&](std::string const& name) { return Holds(agents.best, name); });
    if (best && suite.empty() && command == schema::ProjectCommand::Inference)
    {
        // Play without a suite shows the first BEST of the project; without a suite to look at, the program decides.
        return anyBest || asked.empty() ? MissingAgent{} : MissingAgent{MissingAgent::Kind::NoBest, {}, {}};
    }
    if (best)
    {
        // Each suite played loads a BEST (ChooseBest); an evaluation stops at the first that has none.
        for (std::string const& name : asked)
        {
            BestChoice choice = ChooseBest(name, Holds(keeping, name), agents.best);
            if (choice.kind == BestChoice::Kind::None)
            {
                return {MissingAgent::Kind::NoBest, name, {}};
            }
            if (choice.kind == BestChoice::Kind::Several)
            {
                return {MissingAgent::Kind::SeveralBest, name, std::move(choice.candidates)};
            }
        }
        return {};
    }
    if (role == "LATEST")
    {
        return agents.latest ? MissingAgent{} : MissingAgent{MissingAgent::Kind::NotTrained, {}, {}};
    }
    if (!role.empty() || !file.empty())
    {
        return {};
    }
    // Play shows the BEST when there is one, and the policy of the project otherwise.
    bool const prefersBest = command == schema::ProjectCommand::Inference && anyBest;
    return agents.policy || prefersBest ? MissingAgent{} : MissingAgent{MissingAgent::Kind::NotTrained, {}, {}};
}

std::string BestPlayed(schema::Project const& project, std::vector<std::string> const& arguments,
    std::vector<std::string> const& keeping, TrainedAgents const& agents)
{
    std::optional<AgentSelection> const selection = SelectionOf(project, schema::ProjectCommand::Inference, arguments);
    if (!selection || !selection->role.empty() || !selection->file.empty())
    {
        return {};
    }
    if (selection->best)
    {
        BestChoice const choice = ChooseBest(selection->suite, Holds(keeping, selection->suite), agents.best);
        return choice.kind == BestChoice::Kind::Found ? choice.suite : std::string();
    }
    // Nothing selected: Play prefers the BEST of the suite it names, else the first of the project.
    if (selection->suite.empty())
    {
        return agents.best.empty() ? std::string() : agents.best.front();
    }
    return Holds(agents.best, selection->suite) ? selection->suite : std::string();
}

std::filesystem::path SelectedAgentFile(schema::Project const& project, schema::ProjectCommand command,
    std::vector<std::string> const& arguments, TrainedAgents const& agents, std::vector<schema::PolicyReference> const& references)
{
    std::optional<AgentSelection> const selection = SelectionOf(project, command, arguments);
    if (!selection || command == schema::ProjectCommand::Train) return {};
    if (!selection->file.empty()) return project.root / std::filesystem::u8path(selection->file);
    if (selection->role == "LATEST") return project.TrainingPolicy();
    if (!selection->role.empty())
    {
        auto const role = std::find_if(references.begin(), references.end(),
            [&](schema::PolicyReference const& reference) { return reference.role == selection->role; });
        return role == references.end() ? std::filesystem::path() : role->file;
    }
    // The suites whose BEST may be the one: the suite named, else the first that has one. Play takes it without being asked.
    std::vector<std::string> suites;
    if (selection->best || command == schema::ProjectCommand::Inference) suites = agents.best;
    if (!selection->suite.empty())
    {
        std::string const owner = selection->best ? ChooseBest(selection->suite, false, suites).suite : selection->suite;
        suites = Holds(suites, owner) ? std::vector<std::string>{owner} : std::vector<std::string>();
    }
    else if (command == schema::ProjectCommand::Evaluate && suites.size() > 1) return {}; // Each suite is played by its own.
    for (std::string const& suite : suites)
    {
        if (std::optional<eval::BestRecord> const best = eval::ReadBest(project.Checkpoints(), suite)) return best->policy;
    }
    for (schema::PolicyReference const& reference : references)
    {
        if (reference.role == HistoricalBestRole && Holds(suites, reference.suite)) return reference.file;
    }
    return selection->best ? std::filesystem::path() : project.Policy();
}

std::string QuotedNames(std::vector<std::string> const& names, char const* joint)
{
    std::string text;
    for (std::string const& name : names)
    {
        text += (text.empty() ? "'" : std::string(joint) + "'") + name + "'";
    }
    return text;
}

std::string NoBestText(std::string const& suite, std::vector<std::string> const& keeping)
{
    char const* const otherwise = "choose LATEST in Launch settings.";
    if (keeping.empty())
    {
        return (suite.empty() ? std::string("No test keeps a BEST agent: ") : "'" + suite + "' keeps no BEST agent: ") + otherwise;
    }
    return "No BEST agent yet: it is kept when " + QuotedNames(keeping) + " passes during training. Train, or " + otherwise;
}

std::string SeveralBestText(std::vector<std::string> const& candidates)
{
    return "Several tests have a BEST agent (" + QuotedNames(candidates, ", ") + "): choose LATEST in Launch settings.";
}

} // namespace ppokit::editor
