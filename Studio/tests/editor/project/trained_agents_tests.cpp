// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Whether Evaluate and Play have an agent to load, as ppokit-run chooses it: nothing
 *        before a first training, the BEST only where one was promoted, and no verdict on what
 *        only the program can check (a role of models.json, a custom file).
 */
#include "ppokit/editor/trained_agents.hpp"

#include "ppokit/artifacts/sha256.hpp"
#include "ppokit/editor/export_session.hpp"
#include "ppokit/eval/best_store.hpp"

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <string>
#include <vector>

namespace {

using namespace ppokit;
using editor::MissingAgent;
using Command = schema::ProjectCommand;

int failures = 0;

void Check(bool condition, std::string const& description)
{
    if (!condition)
    {
        std::cerr << "FAILED: " << description << '\n';
        ++failures;
    }
}

/** @brief A project of ppokit-run in `folder`, with the commands a new project has. */
schema::Project NewProject(std::filesystem::path const& folder)
{
    std::filesystem::remove_all(folder);
    std::filesystem::create_directories(folder);
    schema::Project project;
    project.root = folder;
    project.name = "agents";
    project.program.executable = "ppokit-run";
    project.program.train = schema::ProjectCommandLine{{}, {"train", "--project", "{project}"}};
    project.program.evaluate = schema::ProjectCommandLine{{}, {"eval", "--project", "{project}"}};
    project.program.inference = schema::ProjectCommandLine{{}, {"play", "--project", "{project}"}};
    schema::SaveProject(project);
    return schema::LoadProject(folder);
}

void Touch(std::filesystem::path const& file)
{
    std::filesystem::create_directories(file.parent_path());
    std::ofstream(file) << "x";
}

/** @brief What `command` misses in a project whose suites each keep a BEST of their own. */
MissingAgent::Kind KindOf(schema::Project const& project, Command command, std::vector<std::string> arguments,
    std::vector<std::string> const& suites, std::string* suite = nullptr)
{
    editor::TrainedAgents const agents = editor::ReadTrainedAgents(project, suites, schema::LoadPolicyReferences(project.root));
    MissingAgent const missing = editor::MissingAgentOf(project, command, arguments, suites, suites, agents);
    if (suite != nullptr) *suite = missing.suite;
    return missing.kind;
}

void NothingBeforeAFirstTraining(std::filesystem::path const& folder)
{
    schema::Project const project = NewProject(folder);
    std::vector<std::string> const suites{"validation", "confirmation"};
    Check(KindOf(project, Command::Evaluate, {"eval"}, suites) == MissingAgent::Kind::NotTrained
            && KindOf(project, Command::Inference, {"play"}, suites) == MissingAgent::Kind::NotTrained,
        "a project never trained has nothing to evaluate nor to play");
    Check(KindOf(project, Command::Train, {"train"}, suites) == MissingAgent::Kind::None, "Train never misses an agent");
    Check(KindOf(project, Command::Inference, {"play", "--model", "LATEST"}, suites) == MissingAgent::Kind::NotTrained,
        "LATEST is the policy of a training too");
    Check(KindOf(project, Command::Inference, {"play", "--policy", "elsewhere.ppokit"}, suites) == MissingAgent::Kind::None
            && KindOf(project, Command::Evaluate, {"eval", "--model", "RELEASED"}, suites) == MissingAgent::Kind::None,
        "a custom file or a role of models.json is for the program to check");
    Check(KindOf(project, Command::Inference, {"play", "--teacher"}, suites) == MissingAgent::Kind::None
            && KindOf(project, Command::Evaluate, {"eval", "--teacher"}, suites) == MissingAgent::Kind::None,
        "the teacher of the environment plays without any agent");

    // A training saved its policy: both come back.
    Touch(project.Policy());
    Check(KindOf(project, Command::Evaluate, {"eval"}, suites) == MissingAgent::Kind::None
            && KindOf(project, Command::Inference, {"play"}, suites) == MissingAgent::Kind::None
            && KindOf(project, Command::Inference, {"play", "--model", "LATEST"}, suites) == MissingAgent::Kind::None,
        "once a training saved its policy, there is an agent to evaluate and to play");
}

void BestOnlyWhereOneWasPromoted(std::filesystem::path const& folder)
{
    schema::Project const project = NewProject(folder);
    std::vector<std::string> const suites{"validation", "confirmation"};
    Touch(project.Policy());
    std::string suite;
    Check(KindOf(project, Command::Inference, {"play", "--best"}, suites, &suite) == MissingAgent::Kind::NoBest && suite.empty(),
        "BEST asked before any promotion: nothing to play, whatever the suite");
    Check(KindOf(project, Command::Evaluate, {"eval", "--model", "BEST"}, suites, &suite) == MissingAgent::Kind::NoBest
            && suite == "validation",
        "nor to evaluate: the first suite an evaluation would play is the one named: " + suite);
    Check(KindOf(project, Command::Inference, {"play"}, suites) == MissingAgent::Kind::None,
        "without a choice Play takes the policy of the project when there is no BEST");

    Touch(eval::BestManifest(project.Checkpoints(), "validation"));
    Check(KindOf(project, Command::Inference, {"play", "--best"}, suites) == MissingAgent::Kind::None,
        "one suite promoted a BEST: there is something to play");
    Check(KindOf(project, Command::Evaluate, {"eval", "--best"}, suites, &suite) == MissingAgent::Kind::NoBest
            && suite == "confirmation",
        "an evaluation of every suite needs the BEST of each: the one without is named: " + suite);
    Touch(eval::BestManifest(project.Checkpoints(), "confirmation"));
    Check(KindOf(project, Command::Evaluate, {"eval", "--best"}, suites) == MissingAgent::Kind::None,
        "every suite promoted a BEST: there is something to evaluate");
    std::filesystem::remove(eval::BestManifest(project.Checkpoints(), "confirmation"));
    Check(KindOf(project, Command::Evaluate, {"eval", "--best", "--suite", "confirmation"}, suites, &suite)
                == MissingAgent::Kind::NoBest
            && suite == "confirmation",
        "the BEST of a suite that has none is missing, and the suite is named");
    Check(KindOf(project, Command::Evaluate, {"eval", "--best", "--suite", "validation"}, suites) == MissingAgent::Kind::None,
        "the BEST of the suite that has one is there");
    Check(KindOf(project, Command::Evaluate, {"eval", "--best", "--suite", "renamed"}, suites) == MissingAgent::Kind::None,
        "a suite the project does not have is for ppokit-run to refuse");

    // The BEST alone is enough for Play: the policy of the project may be gone.
    std::filesystem::remove(project.Policy());
    Check(KindOf(project, Command::Inference, {"play"}, suites) == MissingAgent::Kind::None
            && KindOf(project, Command::Evaluate, {"eval"}, suites) == MissingAgent::Kind::NotTrained,
        "Play prefers the BEST; Evaluate takes the policy of the project unless told otherwise");
}

/** @brief A project that ships its trained agent: its commands choose it, and nothing is dimmed. */
void DeclaredAndVersionedAgents(std::filesystem::path const& folder)
{
    schema::Project project = NewProject(folder);
    project.program.inference = schema::ProjectCommandLine{{}, {"play", "--project", "{project}", "--best"}};
    schema::SaveProject(project);
    project = schema::LoadProject(folder);
    std::vector<std::string> const suites{"validation"};
    std::optional<std::vector<std::string>> const play = schema::CommandArguments(project, Command::Inference);
    Check(play && KindOf(project, Command::Inference, *play, suites) == MissingAgent::Kind::NoBest,
        "a command of project.json that asks for the BEST needs one");
    std::vector<std::string> latest = *play;
    latest.erase(std::find(latest.begin(), latest.end(), "--best"));
    latest.insert(latest.end(), {"--model", "LATEST"});
    Check(KindOf(project, Command::Inference, latest, suites) == MissingAgent::Kind::NotTrained,
        "the choice of the launch settings replaces the one of the project");

    editor::TrainedAgents shipped;
    shipped.policy = true;
    Check(editor::MissingAgentOf(project, Command::Evaluate, {"eval"}, suites, suites, shipped).kind == MissingAgent::Kind::None,
        "a project that comes with its policy is evaluated before any training here");
    schema::PolicyReference historical;
    historical.role = "HISTORICAL_BEST";
    historical.suite = "validation";
    Check(editor::ReadTrainedAgents(project, suites, {historical}).best == suites,
        "the HISTORICAL_BEST of models.json is the BEST of its suite until a campaign promotes one");
}

/**
 * @brief A suite that keeps no BEST of its own (a quick check beside the suite that ranks) is
 *        played with the BEST of the project when there is exactly one: the rule ppokit-run applies.
 */
void TheBestOfTheProjectForASuiteWithoutOne(std::filesystem::path const& folder)
{
    using editor::BestChoice;
    BestChoice const own = editor::ChooseBest("validation", true, {"validation", "other"});
    Check(own.kind == BestChoice::Kind::Found && own.suite == "validation", "a suite that has a BEST loads its own");
    BestChoice const borrowed = editor::ChooseBest("smoke", false, {"validation"});
    Check(borrowed.kind == BestChoice::Kind::Found && borrowed.suite == "validation",
        "a suite that keeps none loads the one BEST of the project: " + borrowed.suite);
    BestChoice const several = editor::ChooseBest("smoke", false, {"validation", "other"});
    Check(several.kind == BestChoice::Kind::Several && several.candidates == std::vector<std::string>{"validation", "other"},
        "several BEST and none of its own: none is chosen for it, and they are named");
    Check(editor::ChooseBest("validation", true, {"other"}).kind == BestChoice::Kind::None,
        "a suite that keeps a BEST but has none yet does not borrow another");
    Check(editor::ChooseBest("smoke", false, {}).kind == BestChoice::Kind::None, "no BEST in the project: nothing to load");
    BestChoice const first = editor::ChooseBest({}, false, {"other", "validation"});
    Check(first.kind == BestChoice::Kind::Found && first.suite == "other", "without a suite (Play): the first BEST of the project");

    // The same rule dims or lights Evaluate and Play in the Studio.
    schema::Project const project = NewProject(folder);
    std::vector<std::string> const suites{"validation", "smoke", "other"};
    std::vector<std::string> const keeping{"validation"};
    editor::TrainedAgents agents;
    agents.policy = true;
    auto const missing = [&](std::vector<std::string> const& arguments) {
        return editor::MissingAgentOf(project, Command::Evaluate, arguments, suites, keeping, agents);
    };
    Check(missing({"eval", "--best", "--suite", "smoke"}).kind == MissingAgent::Kind::NoBest,
        "no BEST anywhere: the quick check has none to load");
    agents.best = {"validation"};
    Check(missing({"eval", "--best", "--suite", "smoke"}).kind == MissingAgent::Kind::None,
        "the BEST of 'validation' is the one evaluated on 'smoke', which keeps none");
    Check(missing({"eval", "--model", "BEST"}).kind == MissingAgent::Kind::None,
        "an evaluation of every suite finds a BEST for each");
    agents.best = {"validation", "other"};
    MissingAgent const ambiguous = missing({"eval", "--best", "--suite", "smoke"});
    Check(ambiguous.kind == MissingAgent::Kind::SeveralBest && ambiguous.suite == "smoke"
            && ambiguous.candidates == std::vector<std::string>{"validation", "other"},
        "several BEST: the launch is refused before it starts, as ppokit-run would");
    Check(editor::SeveralBestText(ambiguous.candidates)
            == "Several tests have a BEST agent ('validation', 'other'): choose LATEST in Launch settings.",
        "and the dimmed button names them: " + editor::SeveralBestText(ambiguous.candidates));
    agents.best = {"other"};
    Check(missing({"eval", "--best", "--suite", "validation"}).kind == MissingAgent::Kind::NoBest,
        "'validation' keeps its own BEST and has none yet: the one of another suite is not taken for it");
}

/** @brief Which BEST Play shows, by the rule of ppokit-run: the Studio names it only when Play really loads it. */
void TheBestPlayShows(std::filesystem::path const& folder)
{
    schema::Project const project = NewProject(folder);
    std::vector<std::string> const keeping{"validation", "other"};
    editor::TrainedAgents agents;
    agents.policy = true;
    agents.latest = true;
    auto const played = [&](std::vector<std::string> const& arguments) {
        return editor::BestPlayed(project, arguments, keeping, agents);
    };
    Check(played({"play"}).empty() && played({"play", "--best"}).empty(), "no BEST in the project: Play shows none");
    agents.best = {"validation", "other"};
    Check(played({"play"}) == "validation", "nothing selected: Play prefers the first BEST of the project: " + played({"play"}));
    Check(played({"play", "--best"}) == "validation" && played({"play", "--model", "BEST"}) == "validation",
        "BEST asked without a suite: the first of the project");
    Check(played({"play", "--suite", "other"}) == "other" && played({"play", "--best", "--suite", "other"}) == "other",
        "a suite named: its own BEST");
    Check(played({"play", "--model", "LATEST"}).empty() && played({"play", "--model", "RELEASED"}).empty()
            && played({"play", "--policy", "elsewhere.ppokit"}).empty(),
        "LATEST, a role or a file chosen: Play does not show BEST");
    agents.best = {"other"};
    Check(played({"play", "--suite", "validation"}).empty() && played({"play", "--best", "--suite", "validation"}).empty(),
        "the suite named keeps a BEST and has none yet: the one of another suite is not shown for it");
    Check(played({"play", "--best", "--suite", "smoke"}) == "other",
        "BEST asked for a suite that keeps none: the one BEST of the project");
}

/** @brief A test of one episode passed by the policy in `file`: the BEST of `suite` then. */
void Promote(schema::Project const& project, std::string const& suite, std::filesystem::path const& file)
{
    schema::EpisodeMetric const passed{"passed", "passed", "", schema::MetricKind::Flag};
    eval::EvaluationSuite const test = eval::ParseEvaluationSuite(R"({"schema": "ppokit.eval/1", "suite": ")" + suite
            + R"(", "seeds": [1], "episodes": 1, "gates": {"passed.rate": ">= 0.5"}, "best": [{"metric": "passed.rate", "prefer": "higher"}]})",
        suite + ".json", {passed});
    eval::EvaluationReport report;
    report.suite = suite;
    report.policySha256 = artifacts::Sha256OfFile(file);
    eval::EpisodeResult episode;
    episode.seed = 1;
    episode.length = 1;
    episode.terminated = true;
    episode.metrics = {1.0};
    report.episodes.push_back(episode);
    eval::Summarize(test, report);
    eval::BestCandidate candidate;
    candidate.policy = candidate.training = file;
    candidate.trainingSha256 = report.policySha256;
    Check(eval::OfferBest(project.Checkpoints(), test, 1, candidate, report), "the BEST of '" + suite + "' is there");
}

/** @brief The agent the Studio exports: the one chosen while it is there, else BEST, else LATEST. */
void TheAgentToExport()
{
    using Source = editor::ExportSource;
    editor::TrainedAgents agents;
    Check(editor::AgentToExport(agents) == Source::Latest && !editor::HasAgent(agents, Source::Latest),
        "never trained: LATEST, which is missing");
    agents.latest = true;
    Check(editor::AgentToExport(agents) == Source::Latest && editor::AgentToExport(agents, Source::Best) == Source::Latest,
        "no BEST, or no longer: LATEST");
    agents.best = {"validation"};
    Check(editor::AgentToExport(agents) == Source::Best && editor::AgentToExport(agents, Source::Best) == Source::Best,
        "BEST comes first");
    Check(editor::AgentToExport(agents, Source::Latest) == Source::Latest, "the choice of the user is kept");
    agents.latest = false;
    Check(editor::AgentToExport(agents, Source::Latest) == Source::Best, "a project that only comes with its BEST exports it");
}

/** @brief The file a command loads, by the rule of ppokit-run: the Studio checks before a launch the one it will use. */
void TheFileACommandLoads(std::filesystem::path const& folder)
{
    schema::Project const project = NewProject(folder);
    std::vector<std::string> const suites{"smoke", "validation"};
    schema::PolicyReference kept;
    kept.role = "HISTORICAL_BEST";
    kept.suite = "smoke";
    kept.file = folder / "models" / "kept.ppokit";
    schema::PolicyReference released;
    released.role = "RELEASED";
    released.file = folder / "models" / "released.ppokit";
    std::vector<schema::PolicyReference> references{released};
    auto const file = [&](Command command, std::vector<std::string> const& arguments) {
        return editor::SelectedAgentFile(project, command, arguments, editor::ReadTrainedAgents(project, suites, references), references);
    };
    Touch(project.Policy());
    Check(file(Command::Inference, {"play"}) == project.Policy() && file(Command::Inference, {"play", "--best"}).empty(),
        "no BEST: Play takes the policy of the project");
    Check(file(Command::Inference, {"play", "--model", "LATEST"}) == project.TrainingPolicy()
            && file(Command::Evaluate, {"eval", "--model", "RELEASED"}) == released.file
            && file(Command::Evaluate, {"eval", "--model", "ABSENT"}).empty()
            && file(Command::Inference, {"play", "--policy", "models/mine.ppokit"}) == project.root / "models" / "mine.ppokit",
        "a choice is taken as it is");
    Check(file(Command::Inference, {"play", "--teacher"}).empty() && file(Command::Train, {"train"}).empty(),
        "the teacher and a training load no agent");

    references.push_back(kept);
    Check(file(Command::Inference, {"play"}) == kept.file && file(Command::Inference, {"play", "--best"}) == kept.file,
        "a kept model: Play takes it before the policy of the last training");
    Check(file(Command::Evaluate, {"eval"}) == project.Policy() && file(Command::Evaluate, {"eval", "--best"}) == kept.file,
        "an evaluation takes it when BEST is asked");
    Check(file(Command::Inference, {"play", "--suite", "validation"}) == project.Policy()
            && file(Command::Inference, {"play", "--best", "--suite", "validation"}) == kept.file,
        "for a suite without BEST, the only one of the project, and only when it is asked");

    std::filesystem::path const trained = folder / "trained.ppokit";
    Touch(trained);
    Promote(project, "validation", trained);
    std::filesystem::path const best = eval::ReadBest(project.Checkpoints(), "validation")->policy;
    Check(file(Command::Inference, {"play"}) == best && file(Command::Inference, {"play", "--suite", "smoke"}) == kept.file,
        "a promotion of this project comes before the kept model of another suite: " + file(Command::Inference, {"play"}).string());
    Check(file(Command::Evaluate, {"eval", "--best"}).empty() && file(Command::Evaluate, {"eval", "--best", "--suite", "validation"}) == best,
        "each suite evaluated has its own BEST");
}

void WhatTheDimmedButtonSays()
{
    Check(std::string(editor::TrainFirstHelp) == "Train first.", "a project not trained: two words");
    Check(editor::NoBestText({}, {}) == "No test keeps a BEST agent: choose LATEST in Launch settings.",
        "no suite keeps a BEST: " + editor::NoBestText({}, {}));
    Check(editor::NoBestText("confirmation", {}) == "'confirmation' keeps no BEST agent: choose LATEST in Launch settings.",
        "the suite asked keeps none: " + editor::NoBestText("confirmation", {}));
    Check(editor::NoBestText({}, {"validation"})
            == "No BEST agent yet: it is kept when 'validation' passes during training. Train, or choose LATEST in Launch settings.",
        "a BEST to come says how it comes: " + editor::NoBestText({}, {"validation"}));
}

} // namespace

int main()
{
    std::filesystem::path const root = std::filesystem::temp_directory_path() / "ppokit_trained_agents_tests";
    NothingBeforeAFirstTraining(root / "new");
    BestOnlyWhereOneWasPromoted(root / "best");
    DeclaredAndVersionedAgents(root / "declared");
    TheBestOfTheProjectForASuiteWithoutOne(root / "shared");
    TheBestPlayShows(root / "played");
    TheFileACommandLoads(root / "files");
    TheAgentToExport();
    WhatTheDimmedButtonSays();
    std::error_code ignored;
    std::filesystem::remove_all(root, ignored);
    if (failures != 0)
    {
        std::cerr << failures << " trained agents check(s) failed\n";
        return EXIT_FAILURE;
    }
    std::cout << "trained agents checks passed\n";
    return EXIT_SUCCESS;
}
