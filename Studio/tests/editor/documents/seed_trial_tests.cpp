// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file seed_trial_tests.cpp
 * @brief "Try one change on several seeds" without a training: the sweep it writes, the
 *        numbered files, the verdict of a summary in plain words, the progress of a run.
 */
#include "ppokit/editor/seed_trial.hpp"

#include <nlohmann/json.hpp>

#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>

namespace {

namespace fs = std::filesystem;
using namespace ppokit;
using core::PpoParameter;
using State = editor::SeedTrialResult::State;
using Json = nlohmann::ordered_json;

int failures = 0;

void Check(bool condition, std::string const& description)
{
    if (condition) return;
    std::cerr << "FAILED: " << description << '\n';
    ++failures;
}

bool Has(std::string const& text, char const* part) { return text.find(part) != std::string::npos; }

void WriteText(fs::path const& file, std::string const& text)
{
    fs::create_directories(file.parent_path());
    std::ofstream(file, std::ios::binary) << text;
}

editor::SeedTrial Trial()
{
    editor::SeedTrial trial;
    trial.current = 0.0003;
    trial.tried = 0.0009;
    trial.suite = "pong_validation";
    return trial;
}

std::string Summary(Json const& row, int failedCurrent = 0, int failedTried = 0)
{
    return Json{{"rank_by", "success.rate"},
        {"configurations", Json::array({Json{{"settings", "current"}, {"failed", failedCurrent}}, Json{{"settings", "tried"}, {"failed", failedTried}}})},
        {"reference", Json{{"comparisons", Json::array({row})}}}}.dump();
}

void Problems()
{
    Check(editor::SeedTrialProblem(Trial()).empty(), "a valid trial can start");
    auto trial = Trial();
    trial.tried = trial.current;
    Check(Has(editor::SeedTrialProblem(trial), "differs from the current"), "the same value twice is refused");
    trial = Trial();
    trial.tried = 5.0;
    Check(Has(editor::SeedTrialProblem(trial), "range"), "a value out of range is refused");
    trial = Trial();
    trial.seeds = 5;
    Check(Has(editor::SeedTrialProblem(trial), "Fewer than 6 seeds"), "seeds that cannot conclude are refused");
    trial = Trial();
    Check(!editor::CanTry(PpoParameter::Seed) && !editor::CanTry(PpoParameter::RolloutSteps) && editor::CanTry(PpoParameter::Clip),
        "the seed and the data per update cannot be tried on equal terms");
    trial.suite.clear();
    Check(Has(editor::SeedTrialProblem(trial), "evaluation suite"), "a trial needs a suite");
}

void Specs()
{
    Json const spec = Json::parse(editor::SeedTrialSpec(Trial()));
    Check(spec.at("schema") == "ppokit.sweep/1" && spec.at("seeds").size() == 8 && spec.at("seeds").at(0) == 1
            && spec.at("settings").at(1).at("ppo").at("actor_learning_rate") == 0.0009
            && spec.at("reference").at("settings") == spec.at("settings").at(0).at("name"),
        "the sweep compares the tried value with the current one: " + spec.dump());
    auto choice = Trial();
    choice.parameter = PpoParameter::LearningRateSchedule;
    choice.current = 0.0;
    choice.tried = 1.0;
    Check(Json::parse(editor::SeedTrialSpec(choice)).at("settings").at(1).at("ppo").at("learning_rate_schedule") == "kl_adaptive",
        "a choice is written by its name");
    auto whole = Trial();
    whole.parameter = PpoParameter::Epochs;
    whole.current = 4;
    whole.tried = 8;
    Check(Json::parse(editor::SeedTrialSpec(whole)).at("settings").at(1).at("ppo").at("epochs").is_number_unsigned(),
        "a whole number is written as one");
}

void Results(fs::path const& checkpoints)
{
    Check(editor::ReadLastSeedTrial(checkpoints).state == State::None, "a project starts without a trial");
    fs::path const first = editor::NextSeedTrialPath(checkpoints);
    Check(first.filename() == "trial-1.json", "the first trial is number 1");
    WriteText(first, editor::SeedTrialSpec(Trial()));
    Check(editor::ReadLastSeedTrial(checkpoints).state == State::Unfinished, "a trial without a summary did not finish");
    fs::path const summary = first.parent_path() / "trial-1.sweep" / "summary.json";

    Json row{{"better", 8}, {"worse", 0}, {"equal", 0}, {"median_difference", 0.25}, {"p_value", 0.0078},
        {"adjusted_p_value", 0.0078}, {"verdict", "better"}};
    WriteText(summary, Summary(row));
    auto result = editor::ReadLastSeedTrial(checkpoints);
    auto text = editor::DescribeSeedTrial(result, "Learning rate");
    Check(result.state == State::Better && result.trial.tried == 0.0009 && result.trial.seeds == 8
            && text.headline == "Learning rate 0.0009 is better than 0.0003." && Has(text.detail, "Better on 8")
            && Has(text.detail, "p 0.0078"),
        "a clear gain is said: " + text.headline + " " + text.detail);
    row["verdict"] = "worse";
    WriteText(summary, Summary(row));
    text = editor::DescribeSeedTrial(editor::ReadLastSeedTrial(checkpoints), "Learning rate");
    Check(Has(text.headline, "is worse than") && Has(text.detail, "Keep 0.0003."), "a loss says to keep the value: " + text.detail);
    row["verdict"] = "no difference shown";
    row["median_difference"] = nullptr;
    WriteText(summary, Summary(row));
    text = editor::DescribeSeedTrial(editor::ReadLastSeedTrial(checkpoints), "Learning rate");
    Check(Has(text.headline, "No difference shown") && Has(text.detail, "does not mean that they are equal"),
        "an open question stays open: " + text.detail);
    WriteText(summary, Summary(Json{{"not_carried_out", 2}, {"verdict", "not compared"}}));
    result = editor::ReadLastSeedTrial(checkpoints);
    Check(result.state == State::NotCompared && Has(editor::DescribeSeedTrial(result, "Learning rate").headline, "2 trainings"),
        "trainings that did not end give no verdict");
    row = Json{{"better", 0}, {"worse", 3}, {"equal", 5}, {"median_difference", 0.0}, {"adjusted_p_value", 0.25}, {"verdict", "no difference shown"}};
    WriteText(summary, Summary(row, 0, 3));
    text = editor::DescribeSeedTrial(editor::ReadLastSeedTrial(checkpoints), "Learning rate");
    Check(Has(text.detail, "Trainings that failed: 3 with 0.0009, 0 with 0.0003."), "failed trainings are said: " + text.detail);
    // The same files for a trial of speed: other words, and the choice survives the file.
    auto speed = Trial();
    speed.speed = true;
    WriteText(first, editor::SeedTrialSpec(speed));
    Check(Json::parse(editor::SeedTrialSpec(speed)).at("rank_by") == "first_pass_update"
            && !Json::parse(editor::SeedTrialSpec(Trial())).contains("rank_by"),
        "a trial of speed ranks by the first pass, another one by the goal of the suite");
    WriteText(summary, Summary(Json{{"better", 7}, {"worse", 0}, {"equal", 1}, {"median_difference", -20.0},
        {"adjusted_p_value", 0.0156}, {"verdict", "better"}}));
    result = editor::ReadLastSeedTrial(checkpoints);
    text = editor::DescribeSeedTrial(result, "Learning rate");
    Check(result.trial.speed && text.headline == "Learning rate 0.0009 learns faster than 0.0003."
            && Has(text.detail, "first update at which 'pong_validation' passes") && Has(text.detail, "median difference -20"),
        "a faster training is said so: " + text.headline + " " + text.detail);
    Json timed = Json::parse(Summary(Json{{"better", 0}, {"worse", 0}, {"equal", 8}, {"median_difference", 0.0},
        {"adjusted_p_value", 1.0}, {"verdict", "no difference shown"}}));
    for (Json& configuration : timed.at("configurations")) configuration["never_passed"] = 8;
    WriteText(summary, timed.dump());
    text = editor::DescribeSeedTrial(editor::ReadLastSeedTrial(checkpoints), "Learning rate");
    Check(text.headline == "No verdict: no training passed 'pong_validation' within 150 updates.",
        "trainings that never pass are not as fast as each other: " + text.headline);
    timed.at("configurations").at(1)["never_passed"] = 3;
    WriteText(summary, timed.dump());
    text = editor::DescribeSeedTrial(editor::ReadLastSeedTrial(checkpoints), "Learning rate");
    Check(Has(text.detail, "It passed in 5 of 8 trainings with 0.0009, in 0 with 0.0003."),
        "the trainings that passed are counted: " + text.detail);
    WriteText(first, editor::SeedTrialSpec(Trial()));
    row["worse"] = 0;
    row["equal"] = 8;
    WriteText(summary, Summary(row));
    text = editor::DescribeSeedTrial(editor::ReadLastSeedTrial(checkpoints), "Learning rate");
    Check(Has(text.headline, "gave the same scores") && Has(text.detail, "More seeds will not help"),
        "a setting without effect is not an open question: " + text.detail);
    WriteText(summary, Summary(row, 8, 8));
    text = editor::DescribeSeedTrial(editor::ReadLastSeedTrial(checkpoints), "Learning rate");
    Check(Has(text.headline, "every training failed"), "no verdict when nothing trained: " + text.headline);

    // The project files are compared with the copy the trial was made from.
    fs::path const project = checkpoints.parent_path() / "task.json";
    std::vector<editor::SeedTrialInput> const inputs{{project, "task.json"}};
    WriteText(project, "one");
    WriteText(first.parent_path() / "trial-1.sweep" / "base" / "task.json", "one");
    Check(!editor::ReadLastSeedTrial(checkpoints, inputs).outdated, "an unchanged project keeps its verdict");
    WriteText(project, "two");
    Check(editor::ReadLastSeedTrial(checkpoints, inputs).outdated, "a changed project says that the verdict is older");

    WriteText(summary, "{");
    Check(editor::ReadLastSeedTrial(checkpoints).state == State::Unfinished, "a damaged summary gives no verdict");

    WriteText(first.parent_path() / "trial-10.json", R"({"settings": [{"ppo": {}}, {"ppo": {}}]})");
    Check(editor::ReadLastSeedTrial(checkpoints).state == State::Unfinished, "a damaged trial gives no verdict");
    WriteText(first.parent_path() / "trial-x.json", "{}");
    Check(editor::NextSeedTrialPath(checkpoints).filename() == "trial-11.json", "trials are numbered, 10 after 9");
}

/** @brief A gain is checked again on seeds no trial used, and the second verdict says what it did to the first. */
void Confirmation(fs::path const& checkpoints)
{
    fs::path const folder = checkpoints / editor::SeedTrialFolderName;
    auto const write = [&](int number, editor::SeedTrial const& trial, char const* verdict) {
        std::string const name = "trial-" + std::to_string(number);
        WriteText(folder / (name + ".json"), editor::SeedTrialSpec(trial));
        WriteText(folder / (name + ".sweep") / "base" / "task.json", "one");
        if (verdict != nullptr)
            WriteText(folder / (name + ".sweep") / "summary.json", Summary(Json{{"better", 8}, {"worse", 0}, {"equal", 0},
                {"median_difference", 0.2}, {"adjusted_p_value", 0.0078}, {"verdict", verdict}}));
    };
    WriteText(checkpoints.parent_path() / "task.json", "one");
    std::vector<editor::SeedTrialInput> const inputs{{checkpoints.parent_path() / "task.json", "task.json"}};
    auto const read = [&] { return editor::ReadLastSeedTrial(checkpoints, inputs); };
    auto const headline = [&] { return editor::DescribeSeedTrial(read(), "Learning rate").headline; };

    auto other = Trial();
    other.parameter = PpoParameter::Clip;
    other.current = 0.2;
    other.tried = 0.1;
    other.seeds = 12;
    write(1, other, "no difference shown");
    write(2, Trial(), "better");
    auto const next = editor::ConfirmationTrial(read());
    Check(next && next->firstSeed == 13 && next->seeds == 8 && next->tried == 0.0009,
        "a gain is confirmed on seeds that no trial of any setting used");
    Check(Has(editor::DescribeSeedTrial(read(), "Learning rate").detail, "confirm it on new seeds"), "a gain asks for its confirmation");
    if (!next) return;
    Check(Json::parse(editor::SeedTrialSpec(*next)).at("seeds") == Json::array({13, 14, 15, 16, 17, 18, 19, 20}),
        "the sweep gets the new seeds");

    write(3, *next, nullptr);
    Check(headline() == "The confirmation did not finish." && editor::ConfirmationTrial(read())
            && editor::ConfirmationTrial(read())->firstSeed == 21,
        "a stopped confirmation can start again: " + headline());
    write(3, *next, "better");
    Check(headline() == "Confirmed on 8 new seeds. Learning rate 0.0009 is better than 0.0003."
            && !editor::ConfirmationTrial(read()),
        "a second gain confirms the first: " + headline());
    write(3, *next, "no difference shown");
    auto const text = editor::DescribeSeedTrial(read(), "Learning rate");
    Check(Has(text.headline, "Not confirmed on 8 new seeds. No difference shown") && Has(text.detail, "may have been luck: keep 0.0003")
            && !editor::ConfirmationTrial(read()),
        "a gain that does not come back is not confirmed: " + text.headline + " " + text.detail);
    write(3, *next, "worse");
    Check(Has(headline(), "Not confirmed on 8 new seeds. Learning rate 0.0009 is worse"), "nor is one that turns into a loss");

    // A second try after a failed confirmation: new seeds, and the failure is not forgotten.
    write(3, *next, "no difference shown");
    auto larger = Trial();
    larger.firstSeed = read().unusedSeed;
    larger.seeds = 17;
    write(4, larger, "better");
    Check(Has(editor::DescribeSeedTrial(read(), "Learning rate").detail, "the trial before, on other seeds, did not show it")
            && editor::ConfirmationTrial(read()) && editor::ConfirmationTrial(read())->firstSeed == 38,
        "a gain after a failed confirmation says so and is confirmed in turn");
    write(4, Trial(), "better");
    Check(read().earlier == State::None, "older seeds asked again are no confirmation");
    fs::remove(folder / "trial-4.json");

    // Both values failed everywhere: neither confirmed nor refuted.
    WriteText(folder / "trial-3.sweep" / "summary.json", Summary(Json{{"better", 0}, {"worse", 0}, {"equal", 8},
        {"median_difference", nullptr}, {"adjusted_p_value", 1.0}, {"verdict", "no difference shown"}}, 8, 8));
    Check(read().state == State::NothingToCompare && Has(headline(), "No verdict: every training failed")
            && !Has(headline(), "onfirmed") && editor::ConfirmationTrial(read()),
        "a confirmation that failed everywhere can start again: " + headline());

    // The suite of the trial counts, another one does not.
    std::vector<editor::SeedTrialInput> const suites{{checkpoints.parent_path() / "eval", "eval"}};
    auto const suite = [](char const* name, int episodes) { return Json{{"suite", name}, {"episodes", episodes}}.dump(); };
    WriteText(checkpoints.parent_path() / "eval" / "a.json", suite("pong_validation", 4));
    WriteText(checkpoints.parent_path() / "eval" / "b.json", suite("pong_confirmation", 4));
    WriteText(folder / "trial-3.sweep" / "base" / "eval" / "a.json", suite("pong_validation", 4));
    Check(!editor::ReadLastSeedTrial(checkpoints, suites).outdated, "another suite does not make a verdict older");
    WriteText(checkpoints.parent_path() / "eval" / "a.json", suite("pong_validation", 8));
    Check(editor::ReadLastSeedTrial(checkpoints, suites).outdated, "a changed suite does");
    Check(editor::ReadLastSeedTrial(checkpoints, suites).earlier == State::None,
        "a trial scored on another version of the suite is not the first one of a confirmation");

    // Taking the value is not a change of the project that makes the verdict older.
    fs::path const training = checkpoints.parent_path() / "training.json";
    std::vector<editor::SeedTrialInput> const settings{{training, "training.json"}};
    WriteText(folder / "trial-3.sweep" / "base" / "training.json", R"({"ppo": {"actor_learning_rate": 0.0003, "epochs": 4}})");
    WriteText(training, R"({"ppo": {"epochs": 4, "actor_learning_rate": 0.0009}})");
    auto used = editor::ReadLastSeedTrial(checkpoints, settings);
    Check(used.inUse && !used.outdated, "the value tried is now in use");
    WriteText(training, R"({"ppo": {"epochs": 8, "actor_learning_rate": 0.0009}})");
    used = editor::ReadLastSeedTrial(checkpoints, settings);
    Check(!used.inUse && used.outdated, "another change with it makes the verdict older");

    write(3, *next, "better");
    WriteText(folder / "trial-3.sweep" / "base" / "task.json", "two");
    write(4, Trial(), "better");
    Check(read().earlier == State::None && editor::ConfirmationTrial(read())
            && editor::ConfirmationTrial(read())->firstSeed == 21,
        "trials of another state of the project, of another setting or on the same seeds do not count");
    fs::remove_all(folder);
}

void Progress()
{
    auto const progress = editor::ParseSeedTrialProgress({"Sweep: 16 runs (2 settings x 1 weight sets x 8 seeds), 16 to run",
        "  start current__base__seed1", "  done  current__base__seed1", "  failed tried__base__seed1: no"});
    Check(progress.total == 16 && progress.done == 2, "the progress counts the trainings that ended");
}

} // namespace

int main()
{
    fs::path const root = fs::temp_directory_path() / "ppokit_seed_trial_tests";
    std::error_code ignored;
    fs::remove_all(root, ignored);
    Problems();
    Specs();
    Results(root / "checkpoints");
    Confirmation(root / "confirmation" / "checkpoints");
    Progress();
    fs::remove_all(root, ignored);
    if (failures == 0) std::cout << "PPOKit seed trial tests passed\n";
    return failures == 0 ? 0 : 1;
}
