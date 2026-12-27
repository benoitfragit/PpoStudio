// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file tests/learning_guide_tests.cpp
 * @brief "How it learns" with the numbers of a project, team detection, the MAPPO texts, and
 *        "Where the time goes": the parts of an update, the run total, the steps per second and
 *        the hint that says what to speed up.
 */
#include "ppokit/editor/learning_guide.hpp"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <string>

namespace {

using namespace ppokit;

int failures = 0;

void Check(bool condition, std::string const& description)
{
    if (!condition)
    {
        std::cerr << "FAILED: " << description << '\n';
        ++failures;
    }
}

bool Has(std::string const& text, char const* part)
{
    return text.find(part) != std::string::npos;
}

/** @brief An update whose timing block holds the given seconds. */
runtime::UpdateRecord Timed(std::uint64_t update, double decide, double environment, double record, double collection,
    double optimize, double stepsPerSecond)
{
    runtime::UpdateRecord timed;
    timed.update = update;
    timed.timing = {{"decide_seconds", decide}, {"environment_seconds", environment}, {"record_seconds", record},
        {"collection_seconds", collection}, {"update_seconds", optimize},
        {"environment_steps_per_second", stepsPerSecond}};
    return timed;
}

void PipelineQuotesTheProject()
{
    core::PpoParameterValues values;
    values.Set(core::PpoParameter::RolloutSteps, 2048.0);
    values.Set(core::PpoParameter::Environments, 8.0);
    values.Set(core::PpoParameter::Epochs, 4.0);
    values.Set(core::PpoParameter::Minibatch, 64.0);
    values.Set(core::PpoParameter::Clip, 0.2);
    values.Set(core::PpoParameter::Gamma, 0.99);
    values.Set(core::PpoParameter::Lambda, 0.95);
    values.Set(core::PpoParameter::TargetKl, 0.02);
    editor::LearningNumbers const numbers = editor::NumbersOf(values);
    std::vector<editor::GuideBox> const boxes = editor::LearningPipeline(numbers, false);
    Check(boxes.size() == 5, "five steps: collect, advantages, policy, critic, repeat");
    Check(boxes[0].title == "Collect experience" && boxes[0].caption == "2048 steps \xC2\xB7 8 environments"
            && Has(boxes[0].explanation, "2048 steps, shared by 8 environments (256 steps each)"),
        "collection quotes the rollout and its environments: " + boxes[0].caption + " / " + boxes[0].explanation);
    Check(boxes[1].caption == "GAE \xC2\xB7 gamma 0.99 \xC2\xB7 lambda 0.95" && Has(boxes[1].explanation, "An advantage says")
            && Has(boxes[1].explanation, "about 100 steps"),
        "advantages say what an advantage is and the horizon of gamma: " + boxes[1].explanation);
    Check(boxes[2].caption == "clipped at 0.2 \xC2\xB7 4 epochs" && Has(boxes[2].explanation, "\xC2\xB1" "20 %")
            && Has(boxes[2].explanation, "target KL (0.02)") && Has(boxes[2].explanation, "64 samples at a time"),
        "the policy update says why it clips: " + boxes[2].explanation);
    Check(boxes[3].title == "Update the critic" && Has(boxes[3].explanation, "regression")
            && !Has(boxes[3].explanation, "team state"),
        "the critic is a regression on the returns");
    Check(Has(boxes[4].explanation, "on-policy")
            && Has(boxes[4].explanation, "Each update collects 2048 steps, then makes 4 passes over them in minibatches "
                                         "of 64: 128 optimizer steps."),
        "repeat sums an update up: " + boxes[4].explanation);

    Check(Has(boxes[2].explanation, "the way its advantage favours") && !Has(boxes[2].explanation, "beyond that, a sample"),
        "the clip stops only the samples that moved the favoured way: " + boxes[2].explanation);
    Check(Has(boxes[3].explanation, "GAE(lambda) returns") && !Has(boxes[3].explanation, "returns observed"),
        "the critic regresses on the bootstrapped value targets: " + boxes[3].explanation);

    // The engine trains on the partial last minibatch too: 2048 rows by 100 make 21 steps per pass, not 20.
    editor::LearningNumbers partial = numbers;
    partial.minibatch = 100;
    Check(Has(editor::UpdateSentence(partial), "in minibatches of 100: 84 optimizer steps."),
        "a partial last minibatch counts: " + editor::UpdateSentence(partial));
    partial.minibatch = 4096;
    Check(Has(editor::UpdateSentence(partial), ": 4 optimizer steps."), "a minibatch larger than the rollout is one step");
    // A team trains on one row per teammate that acted: the settings do not give the count.
    std::string const team = editor::UpdateSentence(numbers, true);
    Check(Has(team, "in minibatches of 64.") && !Has(team, "optimizer steps"), "a team sentence gives no count: " + team);
    Check(!Has(editor::LearningPipeline(numbers, true)[4].explanation, "optimizer steps"),
        "the team pipeline gives no count of optimizer steps");

    // A journal gives no rollout: nothing is invented.
    runtime::RunLog log;
    log.header.settings = {{"gamma", 0.995}, {"clip", 0.1}, {"epochs", 10.0}, {"minibatch", 256.0}, {"target_kl", 0.0}};
    editor::LearningNumbers const journal = editor::NumbersOf(log);
    Check(!journal.rolloutSteps && !journal.lambda && journal.epochs == std::optional<std::size_t>(10),
        "the journal gives what it recorded, nothing else");
    std::vector<editor::GuideBox> const fromJournal = editor::LearningPipeline(journal, false);
    Check(fromJournal[0].caption == "with the current policy" && editor::UpdateSentence(journal).empty()
            && !Has(fromJournal[2].explanation, "target KL") && Has(fromJournal[1].explanation, "about 200 steps"),
        "unknown values are not quoted; a target KL of 0 is not mentioned");
}

void AlgorithmsWithAMemory()
{
    std::vector<std::string> titles;
    for (editor::AlgorithmEntry const& algorithm : editor::AlgorithmCatalog())
    {
        std::vector<double> values;
        for (std::size_t index = 0; index < algorithm.count; ++index) values.push_back(algorithm.specs[index].defaultValue);
        std::vector<editor::GuideBox> const boxes = editor::ReplayPipeline(algorithm, values);
        std::string all = editor::ReplaySentence(algorithm, values);
        for (editor::GuideBox const& box : boxes) all += " " + box.title + " " + box.caption + " " + box.explanation;
        if (editor::CopiesATeacher(&algorithm))
        {
            Check(boxes.front().title == "The teacher shows" && boxes.back().title == "Repeat" && Has(all, "1 episode in 5 kept aside")
                    && Has(all, "256 decisions of the teacher") && !Has(all, "clip") && !Has(all, "GAE") && !Has(all, "optimizer step"),
                "imitation is explained by its teacher and the check of the copy: " + all);
            continue;
        }
        Check(boxes.front().title == "Collect experience" && boxes[1].title == "Remember" && boxes.back().title == "Repeat"
                && !Has(all, "clip") && !Has(all, "GAE") && !Has(all, "epoch"),
            std::string(algorithm.name) + " is explained by its memory, not with the words of PPO: " + all);
        titles.push_back(boxes[2].title + "/" + boxes[3].title);
        if (std::string(algorithm.name) == "sac")
            Check(Has(all, "Each update collects 256 steps, then makes 256 optimizer steps on 256 past steps each.")
                    && Has(all, "The first 5000 steps of a training are played at random") && Has(all, "temperature"),
                "SAC quotes its own numbers: " + all);
    }
    Check(titles == std::vector<std::string>{"Update the values/Repeat", "Update the critics/Update the policy"},
        "DQN learns values, SAC critics then a policy");

    runtime::RunLog log;
    log.updates.emplace_back();
    log.updates.back().ppo = {{"critic_loss", 0.1}, {"action_value_mean", 2.0}};
    std::optional<editor::TimeShares> const update = editor::TimeSharesOf(Timed(2, 0.5, 1.0, 0.5, 2.0, 8.0, 200.0));
    std::string const hint = editor::SpeedHint(*update, editor::LearnerOf(log));
    Check(Has(hint, "fewer optimizer steps") && !Has(hint, "PPO") && !Has(hint, "epochs"),
        "a slow update of DQN or SAC is not blamed on the epochs of PPO: " + hint);
    log.updates.back().ppo = {{"imitation_loss", 0.1}, {"agreement", 0.9}};
    std::string const copy = editor::SpeedHint(*update, editor::LearnerOf(log));
    Check(Has(copy, "nothing is played") && !Has(copy, "epochs"), "nor that of a copy: " + copy);
}

void TeamProjects()
{
    nlohmann::ordered_json const section = {{"features", "trunk"}};
    nlohmann::ordered_json const absent;
    Check(editor::IsTeamProject(4, true, &section), "several agents, a critic input and a team_critic: a team");
    Check(editor::IsTeamProject(4, true, nullptr), "a compiled network: the task decides");
    Check(!editor::IsTeamProject(4, true, &absent), "a graph without team_critic is not trained as a team");
    Check(!editor::IsTeamProject(1, true, &section) && !editor::IsTeamProject(4, false, &section),
        "one agent, or no critic input: not a team");

    std::vector<editor::GuideBox> const diagram = editor::TeamDiagram(3);
    Check(diagram.size() == 4 && diagram[0].title == "Agents 1 to 3" && diagram[1].title == "Shared policy"
            && diagram[2].title == "Team state" && diagram[3].title == "Centralized critic",
        "the diagram: agents, shared actor, team state, critic");
    Check(Has(diagram[3].explanation, "At play time") && Has(diagram[2].caption, "training only"),
        "the critic is said to run during training only");
    std::string const summary = editor::TeamSummary(3);
    Check(Has(summary, "MAPPO") && Has(summary, "One shared policy") && Has(summary, "up to 3")
            && Has(summary, "centralized critic") && Has(summary, "only the policy runs"),
        "the summary says what MAPPO changes: " + summary);
    std::vector<editor::GuideBox> const team = editor::LearningPipeline(editor::LearningNumbers{}, true);
    Check(Has(team[0].explanation, "Every teammate acts with the same policy") && Has(team[3].explanation, "team state"),
        "a team pipeline speaks of teammates and the team state");
}

void WhereTheTimeGoes()
{
    editor::HelpEntry const* const other = editor::TimePartHelp(editor::TimePart::OtherCollection);
    editor::HelpEntry const* const environment = editor::TimePartHelp(editor::TimePart::Environment);
    Check(other != nullptr && std::string(other->title) == "Other collection work"
            && !Has(other->what, "from the first step of the rollout"),
        "the rest of the collection has its own help, not the help of the whole collection");
    Check(environment != nullptr && environment == editor::FindHelp("environment_seconds"),
        "a measured part is explained by the help of its metric");

    // 10 s of collection, of which 1 decide, 6 environment, 1 record (2 s elsewhere), then 2 s of update.
    std::optional<editor::TimeShares> const shares = editor::TimeSharesOf(Timed(1, 1.0, 6.0, 1.0, 10.0, 2.0, 400.0));
    Check(shares && std::fabs(shares->Total() - 12.0) < 1e-9
            && std::fabs(shares->Seconds(editor::TimePart::OtherCollection) - 2.0) < 1e-9
            && shares->Largest() == editor::TimePart::Environment && editor::ShareText(shares->Share(editor::TimePart::Environment)) == "50 %",
        "the parts of an update sum to its collection and update time");
    Check(Has(editor::SpeedHint(*shares), "The environments take most of the time (50 %)")
            && Has(editor::SpeedHint(*shares), "Collection threads"),
        "environments first: more threads: " + editor::SpeedHint(*shares));

    std::optional<editor::TimeShares> const update = editor::TimeSharesOf(Timed(2, 0.5, 1.0, 0.5, 2.0, 8.0, 200.0));
    Check(update && update->Largest() == editor::TimePart::Update && Has(editor::SpeedHint(*update), "fewer epochs or larger minibatches"),
        "update first: fewer epochs or larger minibatches");
    std::optional<editor::TimeShares> const team = editor::TimeSharesOf(Timed(3, 0.5, 1.0, 6.0, 7.5, 0.0, 200.0));
    Check(team && Has(editor::SpeedHint(*team), "team (MAPPO) learner optimizes there"), "record first: a team optimizes there");
    Check(team && Has(editor::SpeedHint(*team, editor::LearnerKind::Team), "The team (MAPPO) learner optimizes there")
            && !Has(editor::SpeedHint(*team, editor::LearnerKind::Team), "single agent"),
        "a team run is not told about a single agent: " + editor::SpeedHint(*team, editor::LearnerKind::Team));
    Check(team && !Has(editor::SpeedHint(*team, editor::LearnerKind::SingleAgent), "MAPPO"),
        "a single agent is not told about a team");
    std::optional<editor::TimeShares> const even = editor::TimeSharesOf(Timed(4, 1.0, 1.0, 1.0, 4.0, 1.0, 200.0));
    Check(even && Has(editor::SpeedHint(*even), "No part dominates"), "balanced parts: no single advice");

    runtime::UpdateRecord untimed;
    untimed.update = 5;
    Check(!editor::TimeSharesOf(untimed), "an update without timing has no shares");
    Check(!editor::TimeSharesOf(Timed(6, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)), "an update timed at zero has no shares");
    Check(!editor::TimeSharesOf(Timed(7, std::numeric_limits<double>::quiet_NaN(), 0.0, 0.0, 0.0, 0.0, 0.0)),
        "a non-finite time is ignored");

    runtime::RunLog log;
    log.updates = {Timed(1, 1.0, 6.0, 1.0, 10.0, 2.0, 400.0), untimed, Timed(2, 0.5, 1.0, 0.5, 2.0, 8.0, 200.0)};
    std::optional<editor::TimeShares> const run = editor::RunTimeShares(log);
    Check(run && std::fabs(run->Total() - 22.0) < 1e-9 && std::fabs(run->Seconds(editor::TimePart::Update) - 10.0) < 1e-9,
        "the run sums the updates that have a timing");
    Check(!editor::RunTimeShares(runtime::RunLog{}), "a run without timing has no shares");
    editor::Series const speed = editor::StepsPerSecondSeries(log);
    Check(speed.values.size() == 2 && speed.values[1] == 200.0 && speed.updates[1] == 2.0,
        "the steps per second curve skips the updates without timing");
    for (editor::TimePart const part : editor::TimeParts)
    {
        Check(std::string(editor::TimePartLabel(part)).size() > 0 && std::string(editor::TimePartMetric(part)).find("_seconds") != std::string::npos,
            "every part has a label and a journal name");
    }
}

} // namespace

int main()
{
    PipelineQuotesTheProject();
    AlgorithmsWithAMemory();
    TeamProjects();
    WhereTheTimeGoes();
    if (failures != 0)
    {
        std::cerr << failures << " learning guide check(s) failed\n";
        return EXIT_FAILURE;
    }
    std::cout << "learning guide checks passed\n";
    return EXIT_SUCCESS;
}
