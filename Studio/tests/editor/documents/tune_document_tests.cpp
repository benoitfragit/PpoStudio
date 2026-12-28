// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file tests/tune_document_tests.cpp
 * @brief "Find good settings" without a training: the search space around a training.json
 *        (every candidate valid, nothing proposed at a bound), the rungs of the halving, the
 *        ranking, summary.json read back as it was written, the leaderboard and the changes
 *        in plain words, the noise a challenger must beat, the progress of a running search,
 *        and the one way a winner is applied (each refusal named, the former file kept, a
 *        search measured on other inputs refused).
 */
#include "ppokit/editor/tune_document.hpp"

#include "ppokit/schema/project.hpp"
#include "ppokit/schema/train_schema.hpp"

#include <nlohmann/json.hpp>

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;
using namespace ppokit;
using core::PpoParameter;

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

void WriteText(fs::path const& file, std::string const& text)
{
    fs::create_directories(file.parent_path());
    std::ofstream(file, std::ios::binary) << text;
}

std::string ReadText(fs::path const& file)
{
    std::ifstream input(file, std::ios::binary);
    return {std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
}

/** @brief A usual training.json: every rule of the search space has room on both sides. */
constexpr char UsualTraining[] = R"({
  "schema": "ppokit.train/1",
  "ppo": {
    "rollout_steps": 512, "minibatch": 64, "epochs": 4, "clip": 0.2, "gamma": 0.99, "lambda": 0.95,
    "actor_learning_rate": 0.0003, "critic_learning_rate": 0.001, "entropy_coefficient": 0.01, "seed": 7
  },
  "probes": {"every": 10}
})";

/** @brief Settings at the bounds of the search: several rules have nothing to propose. */
constexpr char BoundedTraining[] = R"({
  "schema": "ppokit.train/1",
  "ppo": {
    "rollout_steps": 64, "minibatch": 64, "epochs": 1, "clip": 0.5, "gamma": 0.99, "lambda": 0.99,
    "actor_learning_rate": 0.0003, "critic_learning_rate": 0.0003, "entropy_coefficient": 0.0, "seed": 1
  }
})";

editor::TuneCandidate const* Find(std::vector<editor::TuneCandidate> const& candidates, char const* name)
{
    for (editor::TuneCandidate const& candidate : candidates)
    {
        if (candidate.name == name)
        {
            return &candidate;
        }
    }
    return nullptr;
}

double ChangedTo(editor::TuneCandidate const* candidate, PpoParameter parameter)
{
    if (candidate != nullptr)
    {
        for (editor::TuneChange const& change : candidate->changes)
        {
            if (change.parameter == parameter)
            {
                return change.to;
            }
        }
    }
    return -1.0;
}

bool Near(double left, double right)
{
    double const difference = left - right;
    return difference < 1e-12 && difference > -1e-12;
}

bool EveryCandidateTrains(std::vector<editor::TuneCandidate> const& candidates, char const* training)
{
    try
    {
        for (editor::TuneCandidate const& candidate : candidates)
        {
            (void)schema::ParseTrainingPlan(editor::ApplyTuneChanges(training, candidate.changes, "training.json"),
                "training.json");
        }
        return true;
    }
    catch (std::exception const& error)
    {
        std::cerr << error.what() << '\n';
        return false;
    }
}

void SearchSpace()
{
    std::vector<editor::TuneCandidate> const candidates = editor::DefaultTuneCandidates(UsualTraining, "training.json");
    Check(candidates.size() == 15, "the usual search holds the current settings and fourteen candidates");
    Check(!candidates.empty() && candidates.front().name == editor::TuneBaselineName && candidates.front().changes.empty(),
        "the current settings come first and change nothing");
    Check(EveryCandidateTrains(candidates, UsualTraining), "every candidate is a valid training.json");
    Check(Near(ChangedTo(Find(candidates, "lr_low"), PpoParameter::ActorLearningRate), 0.00009)
            && Near(ChangedTo(Find(candidates, "lr_low"), PpoParameter::CriticLearningRate), 0.0003),
        "lr_low scales both learning rates by 0.3");
    Check(Near(ChangedTo(Find(candidates, "lr_high"), PpoParameter::ActorLearningRate), 0.0009)
            && Near(ChangedTo(Find(candidates, "lr_high"), PpoParameter::CriticLearningRate), 0.003),
        "lr_high scales both learning rates by 3");
    Check(Near(ChangedTo(Find(candidates, "entropy_low"), PpoParameter::EntropyCoefficient), 0.003)
            && Near(ChangedTo(Find(candidates, "entropy_high"), PpoParameter::EntropyCoefficient), 0.03),
        "the entropy coefficient is scaled by 0.3 and 3");
    Check(Near(ChangedTo(Find(candidates, "clip_low"), PpoParameter::Clip), 0.1)
            && Near(ChangedTo(Find(candidates, "clip_high"), PpoParameter::Clip), 0.3),
        "the clip is scaled by 0.5 and 1.5");
    Check(Near(ChangedTo(Find(candidates, "epochs_low"), PpoParameter::Epochs), 2.0)
            && Near(ChangedTo(Find(candidates, "epochs_high"), PpoParameter::Epochs), 8.0),
        "the epochs are halved and doubled");
    Check(Near(ChangedTo(Find(candidates, "minibatch_low"), PpoParameter::Minibatch), 32.0)
            && Near(ChangedTo(Find(candidates, "minibatch_high"), PpoParameter::Minibatch), 128.0),
        "the minibatch is halved and doubled");
    Check(Near(ChangedTo(Find(candidates, "gamma_short"), PpoParameter::Gamma), 0.97)
            && Near(ChangedTo(Find(candidates, "gamma_long"), PpoParameter::Gamma), 0.99667),
        "the horizon is divided and multiplied by 3");
    Check(Near(ChangedTo(Find(candidates, "lambda_low"), PpoParameter::Lambda), 0.9)
            && Near(ChangedTo(Find(candidates, "lambda_high"), PpoParameter::Lambda), 0.975),
        "one minus lambda is doubled and halved");
    Check(editor::TuneSettingsJson(candidates.front()) == "{}", "the current settings set nothing");
    Check(Has(editor::TuneSettingsJson(*Find(candidates, "epochs_high")), "\"epochs\":8"),
        "the settings of a candidate are its values of the ppo section, integers as integers");

    std::vector<editor::TuneCandidate> const again = editor::DefaultTuneCandidates(UsualTraining, "training.json");
    bool same = again.size() == candidates.size();
    for (std::size_t index = 0; same && index < again.size(); ++index)
    {
        same = again[index].name == candidates[index].name
            && editor::TuneSettingsJson(again[index]) == editor::TuneSettingsJson(candidates[index]);
    }
    Check(same, "the search space is the same each time");
}

void SearchSpaceAtBounds()
{
    std::vector<editor::TuneCandidate> const candidates = editor::DefaultTuneCandidates(BoundedTraining, "training.json");
    Check(Find(candidates, "epochs_low") == nullptr, "one epoch is not halved");
    Check(Find(candidates, "clip_high") == nullptr, "a clip at its bound is not raised");
    Check(Find(candidates, "minibatch_high") == nullptr, "a minibatch of the whole rollout is not doubled");
    Check(Find(candidates, "lambda_high") == nullptr, "a lambda at its bound is not raised");
    Check(Near(ChangedTo(Find(candidates, "entropy_high"), PpoParameter::EntropyCoefficient), 0.01),
        "an entropy coefficient of zero is tried at a small value");
    Check(Find(candidates, "lr_low") != nullptr && Find(candidates, "minibatch_low") != nullptr,
        "the rules with room still propose");
    Check(EveryCandidateTrains(candidates, BoundedTraining), "every candidate at the bounds is a valid training.json");
    bool distinct = true;
    for (std::size_t left = 0; left < candidates.size(); ++left)
    {
        for (std::size_t right = left + 1; right < candidates.size(); ++right)
        {
            distinct = distinct
                && editor::TuneSettingsJson(candidates[left]) != editor::TuneSettingsJson(candidates[right]);
        }
    }
    Check(distinct, "no two candidates hold the same settings");

    bool refused = false;
    try
    {
        (void)editor::DefaultTuneCandidates("{\"schema\": \"ppokit.train/1\", \"ppo\": {\"clip\": -1}}", "training.json");
    }
    catch (std::exception const&)
    {
        refused = true;
    }
    Check(refused, "a training.json that is not valid is refused, not searched");
}

void AppliedText()
{
    std::vector<editor::TuneCandidate> const candidates = editor::DefaultTuneCandidates(UsualTraining, "training.json");
    std::string const text = editor::ApplyTuneChanges(UsualTraining, Find(candidates, "lr_high")->changes, "training.json");
    core::PpoParameterValues const settings = schema::ParseTrainingPlan(text, "training.json").ppo;
    Check(Near(settings[PpoParameter::ActorLearningRate], 0.0009)
            && Near(settings[PpoParameter::CriticLearningRate], 0.003),
        "the applied text holds the values of the candidate");
    Check(Near(settings[PpoParameter::Seed], 7.0) && Near(settings[PpoParameter::Minibatch], 64.0), "the other settings are kept");
    Check(Has(text, "\"probes\"") && Has(text, "\"every\": 10"), "the other sections are kept");
}

void Schedule()
{
    Check(editor::TuneRungUpdates(90) == std::vector<std::uint64_t>({10, 30, 90}), "90 updates: rungs at 10, 30, 90");
    Check(editor::TuneRungUpdates(9) == std::vector<std::uint64_t>({1, 3, 9}), "9 updates: rungs at 1, 3, 9");
    Check(editor::TuneRungUpdates(3) == std::vector<std::uint64_t>({1, 2, 3}), "3 updates: rungs at 1, 2, 3");
    Check(editor::TuneRungUpdates(2) == std::vector<std::uint64_t>({1, 2}), "2 updates: two rungs");
    Check(editor::TuneRungUpdates(1) == std::vector<std::uint64_t>({1}), "1 update: one rung");
    Check(editor::TuneRungUpdates(editor::DefaultTuneBudgetUpdates).back() == editor::DefaultTuneBudgetUpdates,
        "the last rung is the budget");
    bool refused = false;
    try
    {
        (void)editor::TuneRungUpdates(0);
    }
    catch (std::invalid_argument const&)
    {
        refused = true;
    }
    Check(refused, "a budget of zero is refused");
    Check(editor::TuneKept(15) == 5 && editor::TuneKept(5) == 2 && editor::TuneKept(3) == 1 && editor::TuneKept(1) == 1
            && editor::TuneKept(0) == 1,
        "the best third continues, rounded up, at least one");
}

editor::TuneRungResult Result(std::size_t rung, std::uint64_t updates, std::vector<editor::TuneSeedScore> seeds)
{
    editor::TuneRungResult result;
    result.rung = rung;
    result.updates = updates;
    result.seeds = std::move(seeds);
    editor::SummarizeTuneRung(result);
    return result;
}

void Ranking()
{
    editor::TuneRungResult const mixed = Result(1, 10, {{1, 0.5, 2.0}, {2, std::nullopt, 0.0}, {3, 1.0, 4.0}});
    Check(mixed.evaluated == 2 && Near(mixed.mean, 0.75) && Near(mixed.meanReturn, 3.0),
        "the mean is over the evaluated seeds");
    std::vector<editor::TuneRungResult> const results{
        Result(1, 10, {{1, 0.5, 1.0}}),          // 0
        Result(1, 10, {{1, std::nullopt, 0.0}}), // 1: failed
        Result(1, 10, {{1, 0.9, 1.0}}),          // 2
        Result(1, 10, {{1, 0.5, 3.0}}),          // 3: ties with 0, better return
        Result(1, 10, {{1, 0.5, 1.0}}),          // 4: ties with 0 entirely
    };
    Check(editor::RankTune(results, true) == std::vector<std::size_t>({2, 3, 0, 4, 1}),
        "higher first, the return breaks ties, then the order given; a failed candidate is last");
    Check(editor::RankTune(results, false) == std::vector<std::size_t>({3, 0, 4, 2, 1}),
        "a metric to minimize ranks the lowest first, a failed candidate still last");
}

editor::TuneEntry Entry(std::string name, std::vector<editor::TuneChange> changes, std::vector<editor::TuneRungResult> rungs)
{
    editor::TuneEntry entry;
    entry.candidate.name = std::move(name);
    entry.candidate.intent = "what it tries";
    entry.candidate.changes = std::move(changes);
    entry.rungs = std::move(rungs);
    return entry;
}

editor::TuneRungResult Ranked(std::size_t rung, std::uint64_t updates, double score, std::size_t rank, bool kept)
{
    editor::TuneRungResult result = Result(rung, updates, {{7, score, score * 10.0}, {8, score, score * 10.0}});
    result.rank = rank;
    result.kept = kept;
    return result;
}

/** @brief A finished search of three candidates on two rungs over UsualTraining; `lr_high` wins unless `currentWins`. */
editor::TuneDocument FinishedSearch(bool currentWins)
{
    editor::TuneDocument document;
    document.present = true;
    document.suite = "main";
    document.rankBy = "success_rate";
    document.budgetUpdates = 6;
    document.seeds = {7, 8};
    document.rungUpdates = {2, 6};
    document.rungsDone = 2;
    document.complete = true;
    document.candidates.push_back(Entry("current", {},
        {Ranked(1, 2, 0.25, 2, true), Ranked(2, 6, currentWins ? 0.9 : 0.5, currentWins ? 1 : 2, false)}));
    document.candidates.push_back(Entry("lr_high",
        {{PpoParameter::ActorLearningRate, 0.0003, 0.0009}, {PpoParameter::CriticLearningRate, 0.001, 0.003}},
        {Ranked(1, 2, 0.5, 1, true), Ranked(2, 6, 0.75, currentWins ? 2 : 1, false)}));
    document.candidates.push_back(
        Entry("epochs_low", {{PpoParameter::Epochs, 4.0, 2.0}}, {Ranked(1, 2, 0.125, 3, false)}));
    editor::RankTuneDocument(document);
    return document;
}

void Document()
{
    editor::TuneDocument const document = FinishedSearch(false);
    Check(document.winner == "lr_high" && document.candidates.front().candidate.name == "lr_high",
        "the best finalist wins and comes first");
    Check(document.candidates[1].candidate.name == "current" && document.candidates[2].candidate.name == "epochs_low"
            && document.candidates[2].rank == 3,
        "a finalist ranks before a candidate eliminated earlier");
    Check(editor::TuneWinner(document) != nullptr && editor::TuneWinnerDiffers(document), "the winner changes something");
    Check(editor::TuneBaseline(document) != nullptr && editor::FindTuneEntry(document, "nobody") == nullptr,
        "the current settings are found, an unknown name is not");

    std::string const text = editor::TuneSummaryText(document);
    Check(Has(text, "\"schema\": \"ppokit.tune/1\"") && Has(text, "\"continuation\": \"resume\"")
            && Has(text, "\"state\": \"complete\""),
        "the summary names its schema, its state and how the survivors continue");
    editor::TuneDocument const read = editor::ParseTuneDocument(text);
    Check(read.present && read.problem.empty() && read.complete && read.winner == "lr_high", "the summary reads back");
    Check(editor::TuneSummaryText(read) == text, "a summary read and written again is the same text");
    Check(read.candidates.size() == 3 && read.candidates[0].rungs.size() == 2
            && read.candidates[0].rungs[1].seeds.size() == 2 && read.candidates[0].rungs[1].seeds[1].seed == 8
            && Near(*read.candidates[0].rungs[1].seeds[1].score, 0.75),
        "the scores per seed are read");
    Check(read.suite == "main" && read.rankBy == "success_rate" && read.higherIsBetter && read.budgetUpdates == 6
            && read.rungUpdates == std::vector<std::uint64_t>({2, 6}) && read.seeds == std::vector<std::uint64_t>({7, 8}),
        "the ranking, the budget, the rungs and the seeds are read");

    editor::TuneDocument const current = FinishedSearch(true);
    Check(current.winner == "current" && !editor::TuneWinnerDiffers(current), "the current settings can win");
    Check(Has(editor::DescribeTuneOutcome(current), "nothing to change"), "then there is nothing to change");

    editor::TuneDocument running = FinishedSearch(false);
    running.complete = false;
    running.rungsDone = 1;
    editor::RankTuneDocument(running);
    Check(running.winner.empty() && editor::TuneWinner(running) == nullptr, "a running search has no winner");
    Check(Has(editor::DescribeTuneOutcome(running), "not finished"), "a running search says so");

    editor::TuneDocument const garbage = editor::ParseTuneDocument("{\"schema\": \"something/1\"}");
    Check(garbage.present && !garbage.problem.empty(), "a file of another schema is a problem in plain words");
    Check(!editor::ParseTuneDocument("not json").problem.empty(), "a text that is not JSON is a problem, not a crash");
    Check(!editor::ReadTuneDocument("/nonexistent/checkpoints").present, "a project without a search reads as none");
}

void Words()
{
    editor::TuneDocument const document = FinishedSearch(false);
    std::string const board = editor::FormatTuneLeaderboard(document);
    Check(Has(board, "Ranked by success_rate on suite 'main'") && Has(board, "@2 upd") && Has(board, "@6 upd"),
        "the leaderboard names the ranking and the rungs");
    Check(board.find("lr_high") < board.find("current") && board.find("current") < board.find("epochs_low"),
        "the leaderboard lists the best first");
    Check(Has(board, "actor_learning_rate 0.0003 -> 0.0009"), "the leaderboard shows what a candidate changes");
    Check(editor::FormatTuneLeaderboard(editor::TuneDocument{}) == "No search yet.\n", "no search gives one sentence");

    std::string const outcome = editor::DescribeTuneOutcome(document);
    Check(Has(outcome, "Winner: lr_high") && Has(outcome, "0.75 after 6 updates") && Has(outcome, "against 0.5"),
        "the outcome names the winner, its score and the score of the current settings");

    editor::TuneDocument tied = FinishedSearch(false);
    // The current settings, second: the same score as the winner, a lower mean return.
    tied.candidates[1].rungs.back() = Result(2, 6, {{7, 0.75, 1.0}, {8, 0.75, 1.0}});
    tied.candidates[1].rungs.back().rank = 2;
    editor::RankTuneDocument(tied);
    Check(tied.candidates.front().candidate.name == "lr_high" && tied.winner == "current"
            && Has(editor::DescribeTuneOutcome(tied), "nothing to change"),
        "a challenger first by the tie-break alone does not replace the current settings: "
            + editor::DescribeTuneOutcome(tied));
    Check(Has(outcome, "more than the noise of the seeds"), "a winner says it leads by more than the noise: " + outcome);

    std::vector<std::string> const lines = editor::DescribeTuneChanges(editor::TuneWinner(document)->candidate.changes);
    Check(lines.size() == 2, "one line per changed setting");
    Check(!lines.empty() && Has(lines[0], "0.0003 -> 0.0009") && Has(lines[0], "3x larger"),
        "a change shows both values and how much larger");
    Check(!lines.empty() && lines[0].find("actor_learning_rate") == std::string::npos
            && lines[0].size() > std::string("Actor learning rate: 0.0003 -> 0.0009 (3x larger).").size(),
        "a change uses the title and the explanation of the setting, not its key");
    std::vector<std::string> const smaller = editor::DescribeTuneChanges({{PpoParameter::Epochs, 4.0, 2.0}});
    Check(smaller.size() == 1 && Has(smaller[0], "4 -> 2") && Has(smaller[0], "2x smaller"), "a smaller value says so");
}

using Scores = std::vector<std::optional<double>>;

/** @brief Seed scores 7, 8... of a rung, without mean return. */
std::vector<editor::TuneSeedScore> SeedScores(Scores const& scores)
{
    std::vector<editor::TuneSeedScore> seeds;
    for (std::size_t seed = 0; seed < scores.size(); ++seed) seeds.push_back({7 + seed, scores[seed], 0.0});
    return seeds;
}

/**
 * @brief FinishedSearch with other scores per seed at the last rung for `lr_high` and the
 *        current settings; a seed without score failed.
 * @param resolution Step of the ranking metric (TuneMetricResolution); nothing for a mean.
 * @param other Scores at the last rung of a third finalist, `clip_low`; none when empty.
 */
editor::TuneDocument SearchWithSeeds(Scores const& challenger, Scores const& current,
    std::optional<double> resolution = std::nullopt, Scores const& other = {}, bool higherIsBetter = true)
{
    editor::TuneDocument document = FinishedSearch(false);
    document.resolution = resolution;
    document.higherIsBetter = higherIsBetter;
    document.seeds.clear();
    for (auto const& seed : SeedScores(challenger)) document.seeds.push_back(seed.seed);
    if (!other.empty())
    {
        document.candidates.push_back(Entry("clip_low", {{PpoParameter::Clip, 0.2, 0.1}},
            {Ranked(1, 2, 0.375, 3, true), Result(2, 6, SeedScores(other))}));
    }
    for (editor::TuneEntry& entry : document.candidates)
    {
        if (entry.candidate.name == "epochs_low" || entry.candidate.name == "clip_low") continue;
        editor::TuneRungResult& last = entry.rungs.back();
        last.seeds = SeedScores(entry.candidate.name == "lr_high" ? challenger : current);
        editor::SummarizeTuneRung(last);
    }
    // Ranks of the last rung as CloseRung gives them.
    std::vector<editor::TuneEntry*> finalists;
    std::vector<editor::TuneRungResult> results;
    for (editor::TuneEntry& entry : document.candidates)
    {
        if (entry.rungs.size() != document.rungUpdates.size()) continue;
        finalists.push_back(&entry);
        results.push_back(entry.rungs.back());
    }
    std::vector<std::size_t> const order = editor::RankTune(results, higherIsBetter);
    for (std::size_t place = 0; place < order.size(); ++place) finalists[order[place]]->rungs.back().rank = place + 1;
    editor::RankTuneDocument(document);
    return document;
}

void ComparableSeedCohorts()
{
    auto const missing = std::nullopt;
    auto const retainsCurrent = [](editor::TuneDocument const& d) {
        return d.winner == "current" && d.challenger == "lr_high" && !d.difference && !d.margin
            && !editor::TuneWinnerDiffers(d)
            && Has(editor::DescribeTuneOutcome(d), "mean scores are not comparable");
    };
    Check(retainsCurrent(SearchWithSeeds({missing, missing, 1.0, 1.0}, {0.0, 0.0, missing, missing}, 1.0 / 64.0)),
        "an otherwise clear lead from disjoint scored seeds is not a win when maximizing");
    Check(retainsCurrent(SearchWithSeeds({missing, missing, 30.0, 30.0}, {100.0, 100.0, missing, missing},
              std::nullopt, {}, false)),
        "the same rule applies when minimizing");
    Check(retainsCurrent(SearchWithSeeds({missing, missing, missing, 0.5, 0.9, 0.9, 0.9},
              {0.1, 0.1, 0.1, 0.5, missing, missing, missing})),
        "one common seed with identical results does not make different cohorts comparable");

    auto aligned = SearchWithSeeds({1.0, 1.0, missing, missing}, {0.0, 0.0, missing, missing});
    auto& seedRows = aligned.candidates.front().rungs.back().seeds;
    std::reverse(seedRows.begin(), seedRows.end());
    editor::RankTuneDocument(aligned);
    Check(aligned.winner == "lr_high" && editor::TuneWinnerDiffers(aligned)
            && editor::ParseTuneDocument(editor::TuneSummaryText(aligned)).winner == "lr_high",
        "the same incomplete cohort in reverse order still supports a clear win, including after reload");
    auto& duplicate = aligned.candidates.front().rungs.back().seeds;
    duplicate[3].seed = duplicate[2].seed;
    editor::RankTuneDocument(aligned);
    Check(retainsCurrent(aligned), "duplicate scored IDs do not qualify as a matched cohort");

    auto const reliability = SearchWithSeeds({0.0, 0.0, 0.0, missing}, {1.0, 1.0, missing, missing});
    Check(reliability.winner == "lr_high" && !reliability.difference && !reliability.margin,
        "an unequal number of failures still decides before the score");
    Check(SearchWithSeeds({missing, missing}, {missing, missing}).winner.empty(),
        "all seeds missing still gives no winner");
}

/** @brief Whether two numbers agree within `tolerance`. */
bool Close(double left, double right, double tolerance)
{
    return std::abs(left - right) <= tolerance;
}

/**
 * @brief A challenger replaces the current settings only when it leads them by more than the
 *        noise of the seeds (the "Find good settings" that crowned noise): the seed spread
 *        pooled over the finalists, times a factor for the number of challengers tried, and
 *        never less than one episode of the suite for a rate.
 */
void Noise()
{
    Check(Close(editor::UpperStudentQuantile(0.025, 2), 4.303, 1e-3) && Close(editor::UpperStudentQuantile(0.05, 3), 2.353, 1e-3)
            && Close(editor::UpperStudentQuantile(0.01, 10), 2.764, 1e-3) && Close(editor::UpperStudentQuantile(0.05, 1), 6.314, 1e-3)
            && Close(editor::UpperStudentQuantile(0.05, 1000000), 1.6449, 1e-3)
            && Close(editor::UpperStudentQuantile(0.05 / 14.0, 100000), 2.6901, 1e-3),
        "the Student t quantiles agree with the tables, and tend to the normal ones as the freedom grows");
    auto const refuses = [](double tail, std::size_t freedom) {
        try
        {
            (void)editor::UpperStudentQuantile(tail, freedom);
        }
        catch (std::invalid_argument const&)
        {
            return true;
        }
        return false;
    };
    Check(refuses(0.5, 2) && refuses(0.0, 2) && refuses(0.05, 0), "a tail outside (0, 0.5) or no degree of freedom is refused");
    Check(Close(editor::TuneSelectionFactor(14, 3), 6.580, 1e-3) && Close(editor::TuneSelectionFactor(1, 2), 2.920, 1e-3)
            && Close(editor::TuneSelectionFactor(14, 100000), 2.690, 1e-3)
            && editor::TuneSelectionFactor(0, 3) == editor::TuneSelectionFactor(1, 3)
            && editor::TuneSelectionFactor(14, 2) > editor::TuneSelectionFactor(14, 3),
        "the factor is the one-sided t quantile of 5 % shared among the challengers, at the freedom of the spread");
    Check(editor::TuneMetricResolution("success_rate", 20) == std::optional<double>(0.05)
            && editor::TuneMetricResolution("truncation_rate", 4) == std::optional<double>(0.25)
            && editor::TuneMetricResolution("success.rate", 8) == std::optional<double>(0.125)
            && !editor::TuneMetricResolution("mean_return", 20) && !editor::TuneMetricResolution("distance.mean", 20)
            && !editor::TuneMetricResolution("success_rate", 0),
        "a rate moves by one episode of the suite at least; a mean has no step");

    // The case of the review: a suite of 20 episodes, two seeds each that agree. A lead of one
    // episode, 0.05, is not more than the step of the metric: the current settings stay.
    editor::TuneDocument const saturated = SearchWithSeeds({1.0, 1.0}, {0.95, 0.95}, 1.0 / 20.0);
    Check(saturated.winner == "current" && saturated.challenger == "lr_high" && saturated.difference
            && Near(*saturated.difference, 0.05) && saturated.margin && Near(*saturated.margin, 0.05)
            && !editor::TuneWinnerDiffers(saturated),
        "a lead of one episode in 20, seeds that agree, does not win");
    std::string const outcome = editor::DescribeTuneOutcome(saturated);
    Check(Has(outcome, "Your current settings stay") && Has(outcome, "lr_high")
            && Has(outcome, "not more than the noise of the seeds (0.05)") && Has(outcome, "nothing to change"),
        "the outcome says the current settings stay, and why: " + outcome);
    nlohmann::json const summary = nlohmann::json::parse(editor::TuneSummaryText(saturated));
    Check(summary.at("winner_is_current") == true && summary.at("winner").at("name") == "current"
            && summary.at("challenger") == "lr_high" && Near(summary.at("margin").get<double>(), 0.05)
            && Near(summary.at("difference").get<double>(), 0.05) && Near(summary.at("resolution").get<double>(), 0.05),
        "the summary says the winner is the current settings, the margin and the step: " + summary.dump());
    editor::TuneDocument const read = editor::ParseTuneDocument(editor::TuneSummaryText(saturated));
    Check(read.winner == "current" && read.challenger == "lr_high" && read.margin && Near(*read.margin, 0.05)
            && read.resolution && Near(*read.resolution, 0.05) && editor::DescribeTuneOutcome(read) == outcome,
        "the comparison reads back");

    // Two episodes ahead on every seed, or a lead far beyond the spread: the challenger wins.
    editor::TuneDocument const ahead = SearchWithSeeds({1.0, 1.0}, {0.5, 0.5}, 1.0 / 20.0);
    Check(ahead.winner == "lr_high" && ahead.margin && Near(*ahead.margin, 0.05)
            && Has(editor::DescribeTuneOutcome(ahead), "more than the noise of the seeds"),
        "a large lead still wins: " + editor::DescribeTuneOutcome(ahead));
    editor::TuneDocument const clear = SearchWithSeeds({0.8, 0.7}, {0.1, 0.2});
    nlohmann::json const won = nlohmann::json::parse(editor::TuneSummaryText(clear));
    Check(clear.winner == "lr_high" && editor::TuneWinnerDiffers(clear) && won.at("winner_is_current") == false
            && Near(won.at("margin").get<double>(), editor::TuneSelectionFactor(2, 2) * std::sqrt(0.005))
            && Near(won.at("difference").get<double>(), 0.6) && won.at("resolution").is_null(),
        "a challenger that leads by more than the noise wins: " + won.dump());

    // The best of two challengers, 0.075 ahead on seeds 0.15 apart: within the noise.
    editor::TuneDocument const noisy = SearchWithSeeds({0.15, 0.0}, {0.0, 0.0});
    Check(noisy.candidates.front().candidate.name == "lr_high" && noisy.winner == "current" && noisy.margin
            && Near(*noisy.margin, editor::TuneSelectionFactor(2, 2) * 0.075) && !editor::TuneWinnerDiffers(noisy),
        "a challenger first by less than the noise does not win");

    // The spread is pooled over every finalist: two that agree with themselves are not noise-free
    // when a third, on the same seeds, scores 0.9 and 0.1.
    editor::TuneDocument const pooled = SearchWithSeeds({0.8, 0.8}, {0.5, 0.5}, std::nullopt, {0.9, 0.1});
    Check(pooled.winner == "current" && pooled.margin
            && Near(*pooled.margin, editor::TuneSelectionFactor(3, 3) * std::sqrt(0.32 / 3.0)),
        "the seed spread of the other finalists counts");
    // A mean has no step: seeds that all agree leave only the minimum margin.
    Check(SearchWithSeeds({1.0, 1.0}, {0.95, 0.95}).winner == "lr_high",
        "without spread and without step, any lead of a mean wins");

    // One seed per candidate: the noise cannot be measured, so it is never beaten.
    editor::TuneDocument const single = SearchWithSeeds({0.9}, {0.1});
    Check(single.winner == "current" && single.difference && Near(*single.difference, 0.8) && !single.margin
            && Has(editor::DescribeTuneOutcome(single), "--seeds 2"),
        "with one seed the current settings stay, and the outcome says why: " + editor::DescribeTuneOutcome(single));
}

/** @brief A standard normal number (Box-Muller): the same sequence on every platform, unlike std::normal_distribution. */
double StandardNormal(std::mt19937_64& generator)
{
    constexpr double Unit = 1.0 / 9007199254740992.0;  // 2^-53: 53 random bits make a double in [0, 1)
    double const first = 1.0 - static_cast<double>(generator() >> 11) * Unit;
    double const second = static_cast<double>(generator() >> 11) * Unit;
    return std::sqrt(-2.0 * std::log(first)) * std::cos(6.283185307179586 * second);
}

/**
 * @brief One search of ppokit-run tune with the default settings (15 candidates, 2 seeds, 3
 *        rungs, the best third and the current settings continuing) in which every candidate
 *        is exactly as good as the current settings: whether it names a challenger anyway.
 * @param persistence Correlation of a seed's luck from rung to rung (a run is resumed: a lucky
 *        start stays lucky); its scores are normal around the common mean.
 */
bool NamesAWinnerByChance(std::mt19937_64& generator, double persistence)
{
    editor::TuneDocument document;
    document.present = true;
    document.suite = "main";
    document.rankBy = "mean_return";
    document.budgetUpdates = editor::DefaultTuneBudgetUpdates;
    document.seeds = {1, 2};
    document.rungUpdates = editor::TuneRungUpdates(document.budgetUpdates);
    std::vector<std::vector<double>> luck;
    for (editor::TuneCandidate const& candidate : editor::DefaultTuneCandidates(UsualTraining, "training.json"))
    {
        document.candidates.push_back({candidate, {}, 0});
        luck.push_back({StandardNormal(generator), StandardNormal(generator)});
    }
    std::vector<std::size_t> active(document.candidates.size());
    for (std::size_t index = 0; index < active.size(); ++index) active[index] = index;
    double const fresh = std::sqrt(1.0 - persistence * persistence);
    for (std::size_t rung = 0; rung < document.rungUpdates.size(); ++rung)
    {
        std::vector<editor::TuneRungResult> results;
        for (std::size_t const candidate : active)
        {
            std::vector<editor::TuneSeedScore> seeds;
            for (std::size_t seed = 0; seed < document.seeds.size(); ++seed)
            {
                double const score = persistence * luck[candidate][seed] + fresh * StandardNormal(generator);
                seeds.push_back({document.seeds[seed], score, score});
            }
            results.push_back(Result(rung + 1, document.rungUpdates[rung], seeds));
        }
        // As CloseRung does: the best third and the current settings continue.
        bool const last = rung + 1 == document.rungUpdates.size();
        std::vector<std::size_t> const order = editor::RankTune(results, true);
        std::size_t const kept = editor::TuneKept(active.size());
        std::vector<std::size_t> survivors;
        for (std::size_t place = 0; place < order.size(); ++place)
        {
            editor::TuneRungResult& result = results[order[place]];
            result.rank = place + 1;
            bool const current = document.candidates[active[order[place]]].candidate.name == "current";
            result.kept = !last && (place < kept || current);
        }
        for (std::size_t position = 0; position < active.size(); ++position)
        {
            document.candidates[active[position]].rungs.push_back(results[position]);
            if (results[position].kept) survivors.push_back(active[position]);
        }
        active = survivors;
    }
    document.rungsDone = document.rungUpdates.size();
    document.complete = true;
    editor::RankTuneDocument(document);
    return document.winner != "current";
}

/**
 * @brief The margin keeps its promise: searches in which no candidate is better than the
 *        current settings name a winner in at most one search in twenty (TuneFalseWinnerRate),
 *        luck carried across the rungs or not. The spread of two seeds is an estimate from 2
 *        or 3 degrees of freedom: a normal quantile named a winner in about 6 % (fresh luck)
 *        to 14 % (persistent luck) of them.
 */
void FalseWinners()
{
    constexpr int Searches = 2000;
    std::mt19937_64 generator(20261215);
    for (double const persistence : {0.0, 0.8})
    {
        int named = 0;
        for (int search = 0; search < Searches; ++search) named += NamesAWinnerByChance(generator, persistence) ? 1 : 0;
        double const rate = static_cast<double>(named) / Searches;
        Check(rate <= editor::TuneFalseWinnerRate,
            "with no candidate better than the current settings, at most one search in twenty names a winner (luck "
                + std::to_string(persistence) + " persistent): " + std::to_string(rate));
    }
}

/** @brief The entry named `name` of a summary.json. */
nlohmann::json const& SummaryEntry(nlohmann::json const& summary, std::string const& name)
{
    for (nlohmann::json const& entry : summary.at("candidates"))
    {
        if (entry.at("name") == name) return entry;
    }
    throw std::runtime_error("no candidate " + name + " in the summary");
}

/**
 * @brief A failed seed counts against its candidate: fewer failed seeds rank first, whatever
 *        the mean of the seeds that were evaluated, and only candidates with as many failed
 *        seeds are compared on their scores and the noise; the failures are reported.
 */
void FailedSeeds()
{
    // A: every seed evaluated, a moderate score. B: one seed failed, a better score on the other.
    editor::TuneRungResult const steady = Result(1, 10, {{1, 0.5, 1.0}, {2, 0.5, 1.0}});
    editor::TuneRungResult const broken = Result(1, 10, {{1, 0.9, 5.0}, {2, std::nullopt, 0.0}});
    Check(editor::TuneFailedSeeds(broken) == 1 && editor::TuneFailedSeeds(steady) == 0 && broken.evaluated == 1,
        "a seed without a score is a failed seed");
    Check(editor::RankTune({broken, steady}, true) == std::vector<std::size_t>({1, 0})
            && editor::RankTune({broken, steady}, false) == std::vector<std::size_t>({1, 0}),
        "a candidate with a failed seed ranks after one with every seed evaluated, whatever its mean");
    editor::TuneRungResult const worse = Result(1, 10, {{1, 0.4, 9.0}, {2, std::nullopt, 0.0}});
    Check(editor::RankTune({worse, broken, steady}, true) == std::vector<std::size_t>({2, 1, 0}),
        "among candidates with as many failed seeds, the mean of the evaluated seeds ranks");

    // B is the challenger, A the current settings: B does not win, whatever its mean.
    editor::TuneDocument const failing = SearchWithSeeds({0.9, std::nullopt}, {0.5, 0.5});
    Check(failing.candidates.front().candidate.name == "current" && failing.winner == "current"
            && failing.challenger == "lr_high" && !failing.difference && !failing.margin
            && !editor::TuneWinnerDiffers(failing),
        "a challenger with a failed seed does not replace current settings that evaluated every seed");
    Check(Has(editor::DescribeTuneOutcome(failing), "Your current settings stay")
            && Has(editor::DescribeTuneOutcome(failing), "lr_high, failed 1 of 2 seeds"),
        "the outcome says why the current settings stay: " + editor::DescribeTuneOutcome(failing));
    std::string const text = editor::TuneSummaryText(failing);
    nlohmann::json const summary = nlohmann::json::parse(text);
    Check(SummaryEntry(summary, "lr_high").at("rungs").back().at("failed") == 1
            && SummaryEntry(summary, "current").at("rungs").back().at("failed") == 0
            && summary.at("rank_order") == nlohmann::json::array({"failed", "mean", "mean_return"}),
        "the summary counts the failed seeds of every candidate at every rung and states the order: " + text);
    Check(Has(editor::TuneScoreText(editor::FindTuneEntry(failing, "lr_high")->rungs.back()), "0.9 (1 failed)")
            && Has(editor::FormatTuneLeaderboard(failing), "(1 failed)"),
        "the leaderboard shows the failed seeds beside the mean: " + editor::FormatTuneLeaderboard(failing));
    editor::TuneDocument const read = editor::ParseTuneDocument(text);
    Check(read.problem.empty() && editor::TuneSummaryText(read) == text, "the failures read back");

    // A summary written before the failures were counted reads the same: they follow from the scores.
    nlohmann::json older = summary;
    older.erase("rank_order");
    for (nlohmann::json& entry : older.at("candidates"))
    {
        for (nlohmann::json& rung : entry.at("rungs")) rung.erase("failed");
    }
    editor::TuneDocument const former = editor::ParseTuneDocument(older.dump(2));
    Check(former.problem.empty() && former.winner == "current"
            && editor::TuneFailedSeeds(editor::FindTuneEntry(former, "lr_high")->rungs.back()) == 1,
        "a summary without \"failed\" reads, its failures counted from the scores: " + former.problem);

    // The current settings failed a seed, the challenger none: it wins on that alone.
    editor::TuneDocument const unreliable = SearchWithSeeds({0.5, 0.5}, {0.9, std::nullopt});
    Check(unreliable.winner == "lr_high" && editor::TuneWinnerDiffers(unreliable) && !unreliable.difference
            && Has(editor::DescribeTuneOutcome(unreliable), "failed 1 of 2 seeds"),
        "a challenger with fewer failed seeds replaces the current settings: " + editor::DescribeTuneOutcome(unreliable));

    // As many failed seeds on both sides: the evaluated seeds and their noise decide; with one
    // evaluated seed each, that noise cannot be measured and the current settings stay.
    editor::TuneDocument const both = SearchWithSeeds({0.8, std::nullopt}, {0.1, std::nullopt});
    Check(both.winner == "current" && both.difference && Near(*both.difference, 0.7) && !both.margin,
        "with as many failed seeds, the lead over the evaluated seeds is weighed against their noise");
    editor::TuneDocument const spread = SearchWithSeeds({0.8, 0.7, std::nullopt}, {0.1, 0.2, std::nullopt});
    Check(spread.winner == "lr_high" && spread.margin
            && Near(*spread.margin, editor::TuneSelectionFactor(2, 2) * std::sqrt(0.005)),
        "with as many failed seeds, a lead beyond the noise of the evaluated seeds wins");
}

void Progress()
{
    Check(Near(editor::ParseTuneProgress({}).Fraction(), 0.0), "nothing printed: nothing done");
    std::vector<std::string> lines{"Searching around training.json", editor::TuneRungLine(1, 3, 15, 30, 10)};
    editor::TuneProgress progress = editor::ParseTuneProgress(lines);
    Check(progress.rung == 1 && progress.rungs == 3 && progress.done == 0 && progress.total == 30, "a rung that starts");
    lines.push_back(editor::TuneRunLine(15, 30, "lr_high", 7, 0.5));
    progress = editor::ParseTuneProgress(lines);
    Check(progress.done == 15 && Near(progress.Fraction(), 0.5 / 3.0), "half a rung of three is a sixth");
    lines.push_back(editor::TuneRunLine(30, 30, "lr_low", 8, std::nullopt));
    lines.push_back(editor::TuneRungLine(2, 3, 5, 10, 30));
    lines.push_back("some line of a training");
    progress = editor::ParseTuneProgress(lines);
    Check(progress.rung == 2 && progress.done == 0 && progress.total == 10 && Near(progress.Fraction(), 1.0 / 3.0),
        "the next rung starts at a third");
    Check(Has(editor::TuneRunLine(30, 30, "lr_low", 8, std::nullopt), "failed"), "a failed run says so");
}

/** @brief A project in `root` as ApplyTuneWinner sees it: only its folder matters. */
schema::Project ProjectAt(fs::path const& root)
{
    schema::Project project;
    project.root = root;
    return project;
}

std::string RefusalOf(schema::Project const& project)
{
    try
    {
        (void)editor::ApplyTuneWinner(project, {});
    }
    catch (std::runtime_error const& error)
    {
        return error.what();
    }
    return {};
}

void RefuseSavedUnpairedWinner(fs::path const& root)
{
    schema::Project const project = ProjectAt(root);
    WriteText(project.Training(), UsualTraining);
    auto const missing = std::nullopt;
    auto const document = SearchWithSeeds({missing, missing, 1.0, 1.0}, {0.0, 0.0, missing, missing}, 1.0 / 64.0);
    auto legacy = nlohmann::json::parse(editor::TuneSummaryText(document));
    legacy["winner"] = {{"name", "lr_high"}};
    legacy["winner_is_current"] = false;
    legacy["difference"] = 1.0;
    legacy["margin"] = 1.0 / 64.0;
    legacy.erase("challenger");
    auto const bytes = legacy.dump(2);
    auto const summary = editor::TuneSummaryPath(project.Checkpoints());
    WriteText(summary, bytes);
    auto const saved = editor::ReadTuneDocument(project.Checkpoints());
    Check(saved.problem.empty() && saved.winner == "current" && saved.challenger == "lr_high"
            && !saved.difference && !saved.margin && !editor::TuneWinnerDiffers(saved),
        "a formerly stored incomparable winner cannot offer Apply, even without a challenger field");
    Check(Has(RefusalOf(project), "same valid seeds"), "explicit apply also refuses the formerly stored winner");
    Check(ReadText(summary) == bytes && ReadText(project.Training()) == UsualTraining
            && !fs::exists(root / "training.json.before-tune"),
        "refusal changes neither the historical summary nor the training file and creates no backup");
}

void Apply(fs::path const& root)
{
    schema::Project const project = ProjectAt(root);
    fs::path const training = project.Training();
    fs::path const checkpoints = project.Checkpoints();
    fs::path const backup = root / "training.json.before-tune";
    WriteText(training, UsualTraining);

    Check(Has(RefusalOf(project), "no search yet"), "apply without a search is refused");

    editor::TuneDocument running = FinishedSearch(false);
    running.complete = false;
    running.rungsDone = 1;
    editor::RankTuneDocument(running);
    WriteText(editor::TuneSummaryPath(checkpoints), editor::TuneSummaryText(running));
    Check(Has(RefusalOf(project), "did not finish"), "apply of an unfinished search is refused");

    WriteText(editor::TuneSummaryPath(checkpoints), editor::TuneSummaryText(FinishedSearch(true)));
    Check(Has(RefusalOf(project), "nothing to apply"), "apply when the current settings won is refused");

    WriteText(editor::TuneSummaryPath(checkpoints), "not json");
    Check(!RefusalOf(project).empty(), "apply of a damaged summary is refused");
    Check(ReadText(training) == UsualTraining && !fs::exists(backup), "a refusal writes nothing");

    WriteText(editor::TuneSummaryPath(checkpoints), editor::TuneSummaryText(FinishedSearch(false)));
    editor::TuneApplied const applied = editor::ApplyTuneWinner(project, {});
    Check(applied.winner == "lr_high" && applied.changes.size() == 2 && applied.backup == backup,
        "apply reports the winner, its changes and the copy");
    Check(ReadText(backup) == UsualTraining, "the former training.json is kept beside it, byte for byte");
    core::PpoParameterValues const settings = schema::ParseTrainingPlan(ReadText(training), "training.json").ppo;
    Check(Near(settings[PpoParameter::ActorLearningRate], 0.0009)
            && Near(settings[PpoParameter::CriticLearningRate], 0.003) && Near(settings[PpoParameter::Epochs], 4.0)
            && Near(settings[PpoParameter::Seed], 7.0),
        "training.json holds the settings of the winner, the others unchanged");
    Check(Has(ReadText(training), "\"probes\""), "the other sections of training.json are kept");

    Check(Has(RefusalOf(project), "already holds"), "applying twice is refused");
    Check(ReadText(backup) == UsualTraining, "the refused second apply leaves the copy");

    // The same search applied again to the former settings: the first copy stays, the new one is numbered.
    WriteText(training, UsualTraining);
    editor::TuneApplied const again = editor::ApplyTuneWinner(project, {});
    Check(again.backup == root / "training.json.before-tune-2" && ReadText(backup) == UsualTraining
            && ReadText(again.backup) == UsualTraining,
        "a second apply never replaces the first copy of training.json");

    std::string edited = UsualTraining;
    edited.replace(edited.find("0.0003"), 6, "0.0005");
    WriteText(training, edited);
    Check(Has(RefusalOf(project), "changed since the search"),
        "a training.json edited since the search is refused");
    Check(ReadText(training) == edited, "and left as it is");
}

/** @brief Rewrites a file, runs `check`, then puts the former text back byte for byte. */
template <typename Check>
void WhileEdited(fs::path const& file, std::string const& edited, Check const& check)
{
    std::string const original = ReadText(file);
    WriteText(file, edited);
    check();
    WriteText(file, original);
}

/** @brief A task.json the schema reads, with reward weight `weight`. */
std::string TaskWithWeight(double weight)
{
    return R"({"schema": "ppokit.task/1", "name": "goal", "observation": {"state": {"fields": ["x"]}},
        "actions": {"move": {"head": "gaussian", "names": ["dx"]}}, "rewards": {"Goal": {"weight": )"
        + std::to_string(weight) + "}}}";
}

/**
 * @brief A summary with "inputs" is applied only to the project it was measured on: an edited
 *        task.json, network.json, ranking suite, project.json, curriculum, environment library,
 *        setting the search did not try, or setting another candidate tried is refused and
 *        named; a file only formatted again, or a suite only written with other words for the
 *        same seeds, is not. A summary written before some digests checks only those it has.
 */
void ApplyChecksTheInputs(fs::path const& root)
{
    schema::Project project = ProjectAt(root);
    project.externalCurriculum = "curriculum.json";
    project.environmentLibrary = "goal_environment.bin";
    project.compute = "compute.json";
    WriteText(root / "compute.json", R"({"schema": "ppokit.compute/1", "observation": {}})");
    WriteText(project.Training(), UsualTraining);
    WriteText(project.Task(), TaskWithWeight(1.0));
    WriteText(project.Network(), R"({"schema": "ppokit.network/1", "actor": {"hidden": [64, 64]}})");
    WriteText(project.Manifest(), R"({"schema": "ppokit.project/1", "name": "goal"})");
    WriteText(root / "curriculum.json", R"({"schema": "ppokit.curriculum/1", "stages": [{"name": "near"}]})");
    WriteText(root / "goal_environment.bin", "the bytes of the library");
    WriteText(project.Evaluations() / "main.json",
        R"({"schema": "ppokit.eval/1", "suite": "main", "seeds": [1, 2, 3], "episodes": 20})");
    WriteText(project.Evaluations() / "other.json",
        R"({"schema": "ppokit.eval/1", "suite": "other", "seeds": [4], "episodes": 5})");
    editor::TuneDocument search = FinishedSearch(false);
    search.inputs = editor::TuneInputsOf(project, search, {});
    Check(!search.inputs->training.empty() && !search.inputs->task.empty() && !search.inputs->network.empty()
            && !search.inputs->suite.empty() && search.inputs->project && !search.inputs->project->empty()
            && search.inputs->curriculum && !search.inputs->curriculum->empty() && search.inputs->environment
            && !search.inputs->environment->empty(),
        "the digests of every input are taken");
    std::string const text = editor::TuneSummaryText(search);
    WriteText(editor::TuneSummaryPath(project.Checkpoints()), text);
    editor::TuneDocument const read = editor::ParseTuneDocument(text);
    Check(read.inputs && read.inputs->training == search.inputs->training && read.inputs->suite == search.inputs->suite
            && read.inputs->project == search.inputs->project && read.inputs->environment == search.inputs->environment
            && editor::TuneSummaryText(read) == text,
        "the digests read back");

    std::string const usual = UsualTraining;
    auto const refused = [&](char const* named, char const* why) {
        std::string const refusal = RefusalOf(project);
        Check(Has(refusal, named) && Has(refusal, "changed since the search")
                && !fs::exists(root / "training.json.before-tune"),
            std::string(why) + ": " + refusal);
    };
    WhileEdited(project.Task(), TaskWithWeight(2.0), [&] { refused("task.json", "another reward weight is refused"); });
    WhileEdited(project.Network(), R"({"schema": "ppokit.network/1", "actor": {"hidden": [32]}})",
        [&] { refused("network.json", "another network is refused"); });
    WhileEdited(project.Evaluations() / "main.json",
        R"({"schema": "ppokit.eval/1", "suite": "main", "seeds": [1, 2, 3], "episodes": 40})",
        [&] { refused("the suite 'main'", "another ranking suite is refused"); });
    WhileEdited(project.Manifest(), R"({"schema": "ppokit.project/1", "name": "goal", "curriculumEnabled": false})",
        [&] { refused("project.json", "a project.json that switches the curriculum off is refused"); });
    WhileEdited(root / "curriculum.json", R"({"schema": "ppokit.curriculum/1", "stages": [{"name": "far"}]})",
        [&] { refused("the curriculum file", "another curriculum is refused"); });
    WhileEdited(root / "goal_environment.bin", "the bytes of a rebuilt library",
        [&] { refused("the environment library", "a rebuilt environment library is refused"); });
    WhileEdited(root / "compute.json", R"({"schema": "ppokit.compute/1", "observation": {"nodes": {}}})",
        [&] { refused("compute.json", "another computed observation is refused"); });
    std::string rollout = usual;
    rollout.replace(rollout.find("\"rollout_steps\": 512"), 20, "\"rollout_steps\": 1024");
    WhileEdited(project.Training(), rollout, [&] { refused("training.json", "a setting the search did not try is refused"); });
    std::string epochs = usual;
    epochs.replace(epochs.find("\"epochs\": 4"), 11, "\"epochs\": 6");
    WhileEdited(project.Training(), epochs, [&] { refused("epochs is no longer 4", "a setting another candidate tried is refused"); });
    // Formatted again, the same settings, the same seeds written as a range: the digests hold.
    nlohmann::json const reformatted = nlohmann::json::parse(usual);
    WriteText(project.Training(), reformatted.dump(4));
    WriteText(project.Evaluations() / "main.json",
        R"({"schema": "ppokit.eval/1", "suite": "main", "seeds": {"first": 1, "count": 3}, "episodes": 20})");
    WriteText(project.Evaluations() / "other.json",
        R"({"schema": "ppokit.eval/1", "suite": "other", "seeds": [4], "episodes": 9})");
    editor::TuneApplied const applied = editor::ApplyTuneWinner(project, {});
    Check(applied.winner == "lr_high",
        "a project only formatted again, its suite's seeds written as a range, or with another suite edited, is the same project");
    Check(Has(RefusalOf(project), "already holds"), "the applied winner keeps the digest of training.json");

    // A summary written before the digests of project.json, the curriculum and the library: the others are checked.
    nlohmann::json partial = nlohmann::json::parse(text);
    for (char const* key : {"project_sha256", "curriculum_sha256", "environment_sha256", "compute_sha256"}) partial["inputs"].erase(key);
    WriteText(editor::TuneSummaryPath(project.Checkpoints()), partial.dump(2));
    WriteText(project.Training(), UsualTraining);
    WriteText(root / "goal_environment.bin", "the bytes of a rebuilt library");
    Check(!editor::ParseTuneDocument(partial.dump(2)).inputs->project && RefusalOf(project).empty(),
        "a summary without the newer digests applies, checking the digests it has");

    // A summary written before the digests: only the winner's values are checked, as before.
    nlohmann::json older = nlohmann::json::parse(text);
    older.erase("inputs");
    WriteText(editor::TuneSummaryPath(project.Checkpoints()), older.dump(2));
    WriteText(project.Training(), UsualTraining);
    WriteText(project.Task(), TaskWithWeight(3.0));
    Check(RefusalOf(project).empty(), "a summary without digests applies as before");
}

} // namespace

int main()
{
    fs::path const root = fs::temp_directory_path() / "ppokit_tune_document_tests";
    fs::remove_all(root);
    fs::create_directories(root);
    try
    {
        SearchSpace();
        SearchSpaceAtBounds();
        AppliedText();
        Schedule();
        Ranking();
        ComparableSeedCohorts();
        Document();
        Words();
        Noise();
        FalseWinners();
        FailedSeeds();
        Progress();
        Apply(root);
        RefuseSavedUnpairedWinner(root / "unpaired");
        ApplyChecksTheInputs(root / "inputs");
    }
    catch (std::exception const& error)
    {
        std::cerr << "FAILED: unexpected exception: " << error.what() << '\n';
        ++failures;
    }
    fs::remove_all(root);
    if (failures != 0)
    {
        return EXIT_FAILURE;
    }
    std::cout << "tune document tests passed\n";
    return EXIT_SUCCESS;
}
