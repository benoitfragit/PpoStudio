// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file tests/imitation_run_tests.cpp
 * @brief A copy as the studio shows it: its settings, the demonstrations of a project, the journal of a run (one question,
 *        no verdict of an algorithm that plays) and its score beside that of its teacher.
 */
#include "ppokit/core/imitation_settings.hpp"
#include "ppokit/editor/algorithm_readiness.hpp"
#include "ppokit/editor/imitation_progress.hpp"
#include "ppokit/editor/ppo_help.hpp"
#include "ppokit/editor/run_assistant.hpp"
#include "ppokit/editor/run_health.hpp"
#include "ppokit/editor/run_report.hpp"
#include "ppokit/editor/train_settings_document.hpp"
#include "ppokit/schema/train_schema.hpp"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {

using namespace ppokit;
namespace fs = std::filesystem;

int failures = 0;

void Check(bool condition, std::string const& description)
{
    if (!condition)
    {
        std::cerr << "FAILED: " << description << '\n';
        ++failures;
    }
}

bool Contains(std::string const& text, std::string const& part)
{
    return text.find(part) != std::string::npos;
}

void Write(fs::path const& file, std::string const& text)
{
    fs::create_directories(file.parent_path());
    std::ofstream(file, std::ios::binary) << text;
}

constexpr char const* Task = R"({ "schema": "ppokit.task/1", "name": "car", "namespace": "car",
  "observation": { "road": { "fields": ["left", "right"] } },
  "actions": { "wheel": { "head": "gaussian", "names": ["turn"], "bounds": [-1, 1] },
    "gear": { "head": "categorical", "names": ["gear"], "categories": 3 } },
  "rewards": { "Error": { "label": "Error", "weight": 1.0 } } })";

editor::AlgorithmEntry const& Imitation()
{
    for (editor::AlgorithmEntry const& entry : editor::AlgorithmCatalog())
        if (editor::CopiesATeacher(&entry)) return entry;
    throw std::runtime_error("no imitation");
}

void Settings()
{
    editor::AlgorithmEntry const& imitation = Imitation();
    Check(imitation.help().size() == imitation.count, "one help for each setting");
    for (std::size_t index = 0; index < imitation.count; ++index)
        Check(std::string(imitation.help()[index].name) == imitation.specs[index].name, "the help follows the order of the settings");
    auto document = editor::TrainSettingsDocument::Open({}, "train.json");
    document.UseAlgorithm(&imitation);
    for (std::size_t index = 0; index < imitation.count; ++index) document.SetOwn(index, imitation.specs[index].defaultValue);
    schema::TrainingPlan const plan = schema::ParseTrainingPlan(document.Text(), "train.json");
    Check(plan.Imitates(), "what the page writes is a training by imitation: " + document.Text());
    auto const opened = editor::TrainSettingsDocument::Open(document.Text(), "train.json");
    Check(opened.Algorithm() == &imitation && !opened.Dirty(), "it is read back, unchanged");
    Check(imitation.check(opened.OwnValues()).empty(), "the defaults work together");
    for (double const every : {0.0, 1.0})
    {
        std::vector<double> values = opened.OwnValues();
        values[static_cast<std::size_t>(core::ImitationParameter::ValidationEvery)] = every;
        Check(!imitation.check(values).empty(), "keeping none, or all, of the episodes aside is said");
    }
}

void ProjectDemonstrations(fs::path const& root)
{
    schema::TaskSchema const task = schema::ParseTaskSchema(Task, "task.json");
    auto const problems = [&](editor::DemonstrationSummary const& shown) {
        return editor::ReadinessProblems(&Imitation(), task, Task, nullptr, &shown);
    };
    editor::DemonstrationSummary shown = editor::ReadDemonstrations(root, task, 5);
    Check(!shown.Ready() && shown.problem.empty(), "a project without demonstrations: nothing wrong, nothing to copy");
    Check(problems(shown).size() == 1 && problems(shown).front().fix == editor::ReadinessFix::RecordTeacher,
        "one problem, repaired by recording the teacher");

    std::string lines = "episode;observation.road.left;observation.road.right;action.wheel.turn;action.gear.gear\n";
    for (int episode = 1; episode <= 10; ++episode)
        for (int step = 0; step < 4; ++step) lines += std::to_string(episode) + ";0,5;1,5;0,25;" + std::to_string(step % 2) + "\n";
    std::string const empty = editor::DemonstrationStamp(root);
    Write(root / "demonstrations" / "machine.csv", lines);
    Check(editor::DemonstrationStamp(root) != empty, "a new file is noticed");
    shown = editor::ReadDemonstrations(root, task, 5);
    Check(shown.Ready() && shown.episodes == 10 && shown.decisions == 40 && shown.kept == 2 && shown.files.size() == 1,
        "the episodes, the decisions and those kept aside are counted: " + shown.problem);
    Check(shown.neverShown.size() == 1 && Contains(shown.neverShown.front(), "gear"), "a gear nobody uses is named");
    Check(problems(shown).empty(), "nothing is left to do before Train");
    Check(editor::ReadDemonstrations(root, task, 0).kept == 0, "none is kept aside when none is asked");

    Write(root / "demonstrations" / "other.csv", "episode,observation.road.left\n1,0.5\n");
    shown = editor::ReadDemonstrations(root, task, 5);
    Check(!shown.Ready() && Contains(shown.problem, "other.csv"), "a file that cannot be used is named: " + shown.problem);
    Check(problems(shown).size() == 1 && problems(shown).front().fix == editor::ReadinessFix::None
            && Contains(problems(shown).front().detail, "other.csv"),
        "and said before Train, with nothing to press: recording would not repair it");
}

/** @brief The journal of a copy: `learned` and `kept` are its two losses. */
runtime::RunLog Journal(std::size_t updates, double agreement, double learned, double kept, double slope = 0.0)
{
    runtime::RunLog log;
    log.header.task = "car";
    log.header.channels = {{"Error", "Error", 1.0}};
    log.header.settings = {{"learning_rate", 0.001}, {"validation_every", 5.0}};
    for (std::size_t update = 1; update <= updates; ++update)
    {
        runtime::UpdateRecord record;
        record.update = update;
        record.ppo = {{"imitation_loss", learned}, {"validation_loss", kept},
            {"agreement", agreement + slope * static_cast<double>(update)}, {"actor_gradient_norm", 0.1},
            {"effective_actor_learning_rate", 0.001}};
        log.updates.push_back(record);
    }
    return log;
}

void OneQuestion()
{
    runtime::RunLog const good = Journal(40, 0.96, 0.01, 0.012);
    Check(editor::IsImitationJournal(good), "a copy is known by its agreement");
    auto const cards = editor::RunHealth(good);
    Check(cards.size() == 1 && cards.front().metric == "agreement" && cards.front().health == editor::Health::Good,
        "one card: the agreement");
    auto const questions = editor::LearningQuestions(good);
    Check(questions.size() == 1 && questions.front().question == "Does it decide like its teacher?"
            && questions.front().figures.size() == 3,
        "one question, with its three figures");
    editor::RunSummary const summary = editor::SummariseRun(cards);
    Check(summary.health == editor::Health::Good && summary.sentence == cards.front().message, "the summary says the same");
    Check(editor::LearningAssistant(good, cards, questions).empty(), "no lead about rewards or exploration");
    for (std::string const& line : editor::AssistantText(good, {}, nullptr, {}))
        Check(!Contains(line, "episode ended"), "nothing about episodes that never end: " + line);

    auto const byHeart = editor::LearningQuestions(Journal(40, 0.6, 0.01, 0.2)).front();
    Check(byHeart.health == editor::Health::Watch && Contains(byHeart.verdict, "more demonstrations"),
        "much better on what it learned from: record more: " + byHeart.verdict);
    runtime::RunLog likelihood = Journal(40, 0.6, -2.4, -0.5);
    likelihood.header.settings.emplace_back("loss", static_cast<double>(core::ImitationLoss::Likelihood));
    Check(Contains(editor::LearningQuestions(likelihood).front().verdict, "more demonstrations"),
        "the same with the likelihood loss, below zero");
    runtime::RunLog alone = Journal(40, 0.99, 0.01, 0.01);
    for (runtime::UpdateRecord& update : alone.updates) update.ppo.erase(update.ppo.begin() + 1);
    editor::HealthCard const unchecked = editor::RunHealth(alone).front();
    Check(unchecked.health == editor::Health::Watch && Contains(unchecked.message, "record several episodes"),
        "nothing kept aside: the copy is not said to be good: " + unchecked.message);
    auto const blind = editor::LearningQuestions(Journal(40, 0.6, 0.2, 0.21)).front();
    Check(blind.health == editor::Health::Watch && Contains(blind.verdict, "may not see everything"),
        "bad on both: the agent may not see what its teacher uses: " + blind.verdict);
    Check(editor::LearningQuestions(Journal(3, 0.6, 0.2, 0.21)).front().tooEarly, "no verdict after three updates");
    Check(editor::LearningQuestions(Journal(40, 0.3, 0.2, 0.21, 0.01)).front().tooEarly, "nor while it still comes closer");
    // The first updates: closer is said of a copy that comes closer only.
    Check(editor::RunHealth(Journal(14, 0.3, 0.2, 0.21, 0.01)).front().message == "It still comes closer to its teacher.",
        "a short run that follows its teacher more and more says so");
    for (std::size_t const updates : {std::size_t{4}, std::size_t{14}})
    {
        editor::HealthCard const away = editor::RunHealth(Journal(updates, 0.8, 0.2, 0.21, -0.03)).front();
        Check(away.tooEarly && away.health == editor::Health::Unknown && away.message == "Needs about 15 updates to show a trend.",
            "a copy that goes away from its teacher is not said to come closer: " + away.message);
    }
    auto const lost = editor::RunHealth(Journal(40, std::nan(""), std::nan(""), std::nan("")));
    Check(!lost.empty() && lost.front().health == editor::Health::Problem, "values that are not numbers are a problem");

    editor::RunReportOptions const options;
    std::string const html = editor::RunReportHtml(good, options);
    Check(Contains(html, "copies a teacher") && Contains(html, "Agreement with the teacher") && !Contains(html, "Mean return of the episodes")
            && !Contains(html, "PPO run"),
        "the report tells a copy, without an empty curve of returns");
}

void BesideTheTeacher(fs::path const& root)
{
    runtime::RunLog log = Journal(20, 0.95, 0.01, 0.01);
    Check(!editor::ScoreOfCopy(log, root / "eval", root / "checkpoints"), "no score before the first test");
    for (auto const& [update, error] : {std::pair(5U, 1.2), std::pair(10U, 0.9), std::pair(15U, 1.0)})
    {
        runtime::EvaluationRecord campaign;
        campaign.update = update;
        campaign.suite = "validation";
        campaign.metrics = {{"mean_return", -error}, {"error_cm.mean", error}};
        log.evaluations.push_back(campaign);
    }
    auto score = editor::ScoreOfCopy(log, root / "eval", root / "checkpoints");
    Check(score && score->metric == "mean_return" && score->best == -0.9 && !score->teacher, "without a ranking: the return");
    Write(root / "eval" / "validation.json",
        R"({ "suite": "validation", "best": [ { "metric": "error_cm.mean", "prefer": "lower" } ] })");
    Write(root / "eval" / "broken.json", "{");
    Write(root / "checkpoints" / "teacher_validation.json", R"({ "metrics": { "mean_return": -1.0 }, "aggregates": { "error_cm.mean": 1.0 } })");
    score = editor::ScoreOfCopy(log, root / "eval", root / "checkpoints");
    Check(score && score->lowerIsBetter && score->best == 0.9 && score->copy.values.size() == 3 && score->teacher == 1.0,
        "with one: the metric that ranks, for the copy and its teacher");
    Check(Contains(score->Sentence(), "ahead by 10 %"), "lower is better: the copy is ahead: " + score->Sentence());
    score->best = 1.1;
    Check(Contains(score->Sentence(), "behind by 10 %"), "then behind: " + score->Sentence());
    score->best = 8.7;
    Check(Contains(score->Sentence(), "behind by 770 %"), "a large gap has no power of ten: " + score->Sentence());
    score->best = 1.042;
    Check(Contains(score->Sentence(), "behind by 4.2 %"), "a small one keeps a decimal: " + score->Sentence());
    score->best = 1.001;
    Check(Contains(score->Sentence(), "as good as"), "a gap too small to matter: " + score->Sentence());
}

} // namespace

int main()
{
    fs::path const root = fs::temp_directory_path() / "ppokit_imitation_run_tests";
    try
    {
        fs::remove_all(root);
        Settings();
        ProjectDemonstrations(root / "project");
        OneQuestion();
        BesideTheTeacher(root / "score");
        fs::remove_all(root);
    }
    catch (std::exception const& error)
    {
        std::cerr << "FAILED: " << error.what() << '\n';
        return 1;
    }
    return failures == 0 ? 0 : 1;
}
