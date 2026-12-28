// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file src/editor/tune_document.cpp
 * @brief The search space, the halving schedule, the summary file and the apply step of
 *        `ppokit-run tune` (ppokit/editor/tune_document.hpp).
 */
#include "ppokit/editor/tune_document.hpp"

#include "ppokit/artifacts/atomic_file.hpp"
#include "ppokit/artifacts/sha256.hpp"
#include "ppokit/core/ppo_parameters.hpp"
#include "ppokit/editor/number_text.hpp"
#include "ppokit/editor/ppo_help.hpp"
#include "ppokit/eval/evaluation.hpp"
#include "ppokit/schema/json_count.hpp"
#include "ppokit/schema/task_schema.hpp"
#include "ppokit/schema/train_schema.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <set>
#include <sstream>
#include <stdexcept>

namespace ppokit::editor {

namespace {

using core::PpoParameter;
using Json = nlohmann::ordered_json;
using Values = core::PpoParameterValues;
using schema::detail::CountOf;

/** @brief Significant digits of the values a candidate proposes, and of the numbers shown. */
constexpr int ProposedDigits = 3;
constexpr int ShownDigits = 4;
/** @brief Number of the second copy of training.json kept by ApplyTuneWinner (training.json.before-tune-2). */
constexpr std::size_t FirstNumberedBackup = 2;
/** @brief A change is told as "Nx larger" or "Nx smaller" from this ratio on. */
constexpr double NotableRatio = 1.25;
/** @brief Decimals that clean 1 - h of its binary noise (gamma, lambda). */
constexpr double ComplementGrid = 1e6;
/**
 * @brief Relative rounding of a lead: scores are means of decimal steps (1 - 0.95 is
 *        0.0500000000000000444), so a lead equal to the margin but for this is not more than it.
 */
constexpr double LeadRounding = 1e-9;

/** @brief Factors of the search. */
constexpr double RateDown = 0.3;
constexpr double RateUp = 3.0;
constexpr double ClipDown = 0.5;
constexpr double ClipUp = 1.5;
constexpr double HorizonFactor = 3.0;
constexpr double LambdaFactor = 2.0;
/** @brief Bounds of the search, inside the ranges of core/ppo_parameter_specs.hpp. */
constexpr double MinimumClip = 0.05;
constexpr double MaximumClip = 0.5;
constexpr double MaximumEpochs = 30.0;
constexpr double MinimumMinibatch = 8.0;
constexpr double MaximumEntropy = 0.1;
/** @brief Entropy coefficients tried when the current one is zero. */
constexpr double EntropyFromZeroLow = 0.001;
constexpr double EntropyFromZeroHigh = 0.01;
constexpr double MinimumGamma = 0.8;
constexpr double MaximumGamma = 0.9997;
constexpr double MinimumLambda = 0.8;
constexpr double MaximumLambda = 0.99;

/** @brief A value a rule proposes for one parameter. */
struct Proposal final
{
    PpoParameter parameter;
    double value;
};

using Rule = std::vector<Proposal> (*)(Values const&);

double RoundSignificant(double value)
{
    return value == 0.0 ? 0.0 : std::stod(GeneralText(value, ProposedDigits));
}

double Clamped(double value, double minimum, double maximum) noexcept
{
    return value < minimum ? minimum : (value > maximum ? maximum : value);
}

/** @brief 1 - h with h rounded: 0.99 and a horizon three times longer give 0.99667, not 0.997. */
double ComplementOf(double distance)
{
    return std::round((1.0 - RoundSignificant(distance)) * ComplementGrid) / ComplementGrid;
}

std::vector<Proposal> ScaledRates(Values const& values, double factor)
{
    return {{PpoParameter::ActorLearningRate, RoundSignificant(values[PpoParameter::ActorLearningRate] * factor)},
        {PpoParameter::CriticLearningRate, RoundSignificant(values[PpoParameter::CriticLearningRate] * factor)}};
}

std::vector<Proposal> RatesLow(Values const& values) { return ScaledRates(values, RateDown); }
std::vector<Proposal> RatesHigh(Values const& values) { return ScaledRates(values, RateUp); }

std::vector<Proposal> EntropyLow(Values const& values)
{
    double const current = values[PpoParameter::EntropyCoefficient];
    return {{PpoParameter::EntropyCoefficient, current == 0.0 ? EntropyFromZeroLow : RoundSignificant(current * RateDown)}};
}

std::vector<Proposal> EntropyHigh(Values const& values)
{
    double const current = values[PpoParameter::EntropyCoefficient];
    double const raised = current == 0.0 ? EntropyFromZeroHigh : RoundSignificant(current * RateUp);
    return {{PpoParameter::EntropyCoefficient, std::max(current, std::min(raised, MaximumEntropy))}};
}

std::vector<Proposal> ClipLow(Values const& values)
{
    return {{PpoParameter::Clip, Clamped(RoundSignificant(values[PpoParameter::Clip] * ClipDown), MinimumClip, MaximumClip)}};
}

std::vector<Proposal> ClipHigh(Values const& values)
{
    return {{PpoParameter::Clip, Clamped(RoundSignificant(values[PpoParameter::Clip] * ClipUp), MinimumClip, MaximumClip)}};
}

std::vector<Proposal> EpochsLow(Values const& values)
{
    return {{PpoParameter::Epochs, std::max(1.0, std::round(values[PpoParameter::Epochs] / 2.0))}};
}

std::vector<Proposal> EpochsHigh(Values const& values)
{
    double const current = values[PpoParameter::Epochs];
    return {{PpoParameter::Epochs, std::max(current, std::min(MaximumEpochs, current * 2.0))}};
}

std::vector<Proposal> MinibatchLow(Values const& values)
{
    double const current = values[PpoParameter::Minibatch];
    double const floor = std::max(MinimumMinibatch, values[PpoParameter::SequenceLength]);
    return {{PpoParameter::Minibatch, std::min(current, std::max(floor, std::round(current / 2.0)))}};
}

std::vector<Proposal> MinibatchHigh(Values const& values)
{
    double const current = values[PpoParameter::Minibatch];
    return {{PpoParameter::Minibatch, std::max(current, std::min(values[PpoParameter::RolloutSteps], current * 2.0))}};
}

std::vector<Proposal> GammaShort(Values const& values)
{
    double const distance = (1.0 - values[PpoParameter::Gamma]) * HorizonFactor;
    return {{PpoParameter::Gamma, std::min(values[PpoParameter::Gamma], std::max(MinimumGamma, ComplementOf(distance)))}};
}

std::vector<Proposal> GammaLong(Values const& values)
{
    double const distance = (1.0 - values[PpoParameter::Gamma]) / HorizonFactor;
    return {{PpoParameter::Gamma, std::max(values[PpoParameter::Gamma], std::min(MaximumGamma, ComplementOf(distance)))}};
}

std::vector<Proposal> LambdaLow(Values const& values)
{
    double const distance = (1.0 - values[PpoParameter::Lambda]) * LambdaFactor;
    return {{PpoParameter::Lambda, std::min(values[PpoParameter::Lambda], std::max(MinimumLambda, ComplementOf(distance)))}};
}

std::vector<Proposal> LambdaHigh(Values const& values)
{
    double const distance = (1.0 - values[PpoParameter::Lambda]) / LambdaFactor;
    return {{PpoParameter::Lambda, std::max(values[PpoParameter::Lambda], std::min(MaximumLambda, ComplementOf(distance)))}};
}

/** @brief A named point of the search: what it tries and how its values follow from the current ones. */
struct CandidateRule final
{
    char const* name;
    char const* intent;
    Rule rule;
};

/** @brief The search space, in the order of the leaderboard's ties. */
constexpr CandidateRule SearchSpace[] = {
    {"lr_low", "Smaller learning steps: slower, steadier", RatesLow},
    {"lr_high", "Larger learning steps: faster, less stable", RatesHigh},
    {"entropy_low", "Less reward for exploring", EntropyLow},
    {"entropy_high", "More reward for exploring", EntropyHigh},
    {"clip_low", "Smaller policy change per update", ClipLow},
    {"clip_high", "Larger policy change per update", ClipHigh},
    {"epochs_low", "Fewer passes over each rollout", EpochsLow},
    {"epochs_high", "More passes over each rollout", EpochsHigh},
    {"minibatch_low", "Smaller minibatches: more, noisier steps", MinibatchLow},
    {"minibatch_high", "Larger minibatches: fewer, smoother steps", MinibatchHigh},
    {"gamma_short", "Shorter horizon: nearer rewards count more", GammaShort},
    {"gamma_long", "Longer horizon: later rewards count more", GammaLong},
    {"lambda_low", "Advantages lean on the critic: less noise", LambdaLow},
    {"lambda_high", "Advantages lean on the observed returns: less bias", LambdaHigh},
};

constexpr char BaselineIntent[] = "The settings of training.json, unchanged";

/** @brief The changes a rule makes to `values`: its proposals brought into range, those that differ kept. */
std::vector<TuneChange> ChangesOf(CandidateRule const& rule, Values const& values)
{
    std::vector<TuneChange> changes;
    for (Proposal const& proposal : rule.rule(values))
    {
        double const value = core::Constrain(proposal.parameter, proposal.value);
        if (value != values[proposal.parameter])
        {
            changes.push_back({proposal.parameter, values[proposal.parameter], value});
        }
    }
    return changes;
}

Json ValueJson(PpoParameter parameter, double value)
{
    if (core::SpecOf(parameter).integral)
    {
        return Json(static_cast<std::int64_t>(std::llround(value)));
    }
    return Json(value);
}

Json ParseJson(std::string_view text, std::string_view sourceName)
{
    try
    {
        return Json::parse(text.begin(), text.end());
    }
    catch (Json::parse_error const& error)
    {
        throw std::runtime_error(std::string(sourceName) + ": " + error.what());
    }
}

/** @brief Whether training.json with `changes` is one the learners accept. */
bool Trains(std::string_view trainingText, std::vector<TuneChange> const& changes, std::string_view sourceName)
{
    try
    {
        (void)ApplyTuneChanges(trainingText, changes, sourceName);
    }
    catch (schema::SchemaError const&)
    {
        return false;
    }
    return true;
}

bool SameChanges(std::vector<TuneChange> const& left, std::vector<TuneChange> const& right) noexcept
{
    if (left.size() != right.size())
    {
        return false;
    }
    for (std::size_t index = 0; index < left.size(); ++index)
    {
        if (left[index].parameter != right[index].parameter || left[index].to != right[index].to)
        {
            return false;
        }
    }
    return true;
}

bool AlreadyProposed(std::vector<TuneCandidate> const& candidates, std::vector<TuneChange> const& changes) noexcept
{
    for (TuneCandidate const& candidate : candidates)
    {
        if (SameChanges(candidate.changes, changes))
        {
            return true;
        }
    }
    return false;
}

std::string Shown(double value)
{
    return GeneralText(value, ShownDigits);
}

std::string ShownScore(TuneRungResult const& result)
{
    if (result.evaluated == 0) return "failed";
    std::size_t const failed = TuneFailedSeeds(result);
    return Shown(result.mean) + (failed == 0 ? std::string() : " (" + std::to_string(failed) + " failed)");
}

/** @brief "1 of 2 seeds": the failed seeds of a rung result among those it ran. */
std::string FailedOf(TuneRungResult const& result)
{
    return std::to_string(TuneFailedSeeds(result)) + " of " + std::to_string(result.seeds.size()) + " seeds";
}

/** @brief "actor_learning_rate 0.0003 -> 0.0009, critic_learning_rate ...": the changes on one line. */
std::string ChangesLine(std::vector<TuneChange> const& changes)
{
    std::string line;
    for (TuneChange const& change : changes)
    {
        line += (line.empty() ? "" : ", ") + std::string(core::SpecOf(change.parameter).name) + " " + Shown(change.from)
            + " -> " + Shown(change.to);
    }
    return line.empty() ? std::string("(no change)") : line;
}

/** @brief Steps after which a reward counts for about a third: the horizon of a discount. */
double HorizonOf(double gamma) noexcept
{
    return gamma >= 1.0 ? 0.0 : 1.0 / (1.0 - gamma);
}

/** @brief "(3x larger)", "(2x smaller)", or the horizon for gamma; empty when no ratio says anything. */
std::string Magnitude(TuneChange const& change)
{
    if (change.parameter == PpoParameter::Gamma && change.from < 1.0 && change.to < 1.0)
    {
        return " (looks about " + GeneralText(HorizonOf(change.from), 2) + " -> " + GeneralText(HorizonOf(change.to), 2)
            + " steps ahead)";
    }
    if (!(change.from > 0.0) || !(change.to > 0.0))
    {
        return {};
    }
    double const ratio = change.to / change.from;
    if (ratio < NotableRatio && ratio > 1.0 / NotableRatio)
    {
        return {};
    }
    return ratio > 1.0 ? " (" + GeneralText(ratio, 2) + "x larger)" : " (" + GeneralText(1.0 / ratio, 2) + "x smaller)";
}

Json ChangesJson(std::vector<TuneChange> const& changes)
{
    Json list = Json::array();
    for (TuneChange const& change : changes)
    {
        list.push_back(Json{{"parameter", core::SpecOf(change.parameter).name},
            {"from", ValueJson(change.parameter, change.from)}, {"to", ValueJson(change.parameter, change.to)}});
    }
    return list;
}

Json SettingsJson(TuneCandidate const& candidate)
{
    Json settings = Json::object();
    for (TuneChange const& change : candidate.changes)
    {
        settings[core::SpecOf(change.parameter).name] = ValueJson(change.parameter, change.to);
    }
    return settings;
}

Json RungJson(TuneRungResult const& result)
{
    Json scores = Json::array();
    for (TuneSeedScore const& seed : result.seeds)
    {
        Json score{{"seed", seed.seed}, {"score", seed.score ? Json(*seed.score) : Json(nullptr)},
            {"mean_return", seed.meanReturn}};
        if (seed.stoppedAt) score["stopped_at"] = *seed.stoppedAt;
        if (seed.curriculumCompletedAt) score["curriculum_completed_at"] = *seed.curriculumCompletedAt;
        scores.push_back(std::move(score));
    }
    return Json{{"rung", result.rung}, {"updates", result.updates}, {"scores", scores}, {"mean", result.mean},
        {"evaluated", result.evaluated}, {"failed", TuneFailedSeeds(result)}, {"mean_return", result.meanReturn},
        {"rank", result.rank},
        {"kept", result.kept}};
}

Json EntryJson(TuneEntry const& entry)
{
    Json rungs = Json::array();
    for (TuneRungResult const& result : entry.rungs)
    {
        rungs.push_back(RungJson(result));
    }
    return Json{{"name", entry.candidate.name}, {"intent", entry.candidate.intent}, {"rank", entry.rank},
        {"settings", SettingsJson(entry.candidate)}, {"changes", ChangesJson(entry.candidate.changes)}, {"rungs", rungs}};
}

/** @brief The keys RankTune orders the candidates of a rung by, as summary.json states them ("rank_order"). */
Json RankOrderJson()
{
    return Json::array({"failed", "mean", "mean_return"});
}

/** @brief Who took part in each rung and who continued, from the candidates' results. */
Json RungsJson(TuneDocument const& document)
{
    Json rungs = Json::array();
    for (std::size_t rung = 0; rung < document.rungsDone && rung < document.rungUpdates.size(); ++rung)
    {
        Json candidates = Json::array();
        Json kept = Json::array();
        for (TuneEntry const& entry : document.candidates)
        {
            if (rung < entry.rungs.size())
            {
                candidates.push_back(entry.candidate.name);
                if (entry.rungs[rung].kept)
                {
                    kept.push_back(entry.candidate.name);
                }
            }
        }
        rungs.push_back(Json{{"rung", rung + 1}, {"updates", document.rungUpdates[rung]}, {"candidates", candidates},
            {"kept", kept}});
    }
    return rungs;
}

Json WinnerJson(TuneDocument const& document)
{
    TuneEntry const* const winner = TuneWinner(document);
    if (winner == nullptr)
    {
        return Json(nullptr);
    }
    TuneEntry const* const baseline = TuneBaseline(document);
    Json result{{"name", winner->candidate.name}, {"score", winner->rungs.back().mean},
        {"updates", winner->rungs.back().updates}, {"changes", ChangesJson(winner->candidate.changes)}};
    if (baseline != nullptr && !baseline->rungs.empty() && baseline->rungs.back().evaluated != 0)
    {
        result["current_score"] = baseline->rungs.back().mean;
        result["current_updates"] = baseline->rungs.back().updates;
    }
    return result;
}

std::vector<TuneChange> ReadChanges(Json const& list)
{
    std::vector<TuneChange> changes;
    for (Json const& item : list)
    {
        std::optional<PpoParameter> const parameter = core::FindPpoParameter(item.at("parameter").get<std::string>());
        if (!parameter)
        {
            throw std::runtime_error("unknown PPO parameter '" + item.at("parameter").get<std::string>() + "'");
        }
        changes.push_back({*parameter, item.at("from").get<double>(), item.at("to").get<double>()});
    }
    return changes;
}

TuneRungResult ReadRung(Json const& item)
{
    TuneRungResult result;
    result.rung = CountOf<std::size_t>(item.at("rung"));
    result.updates = CountOf<std::uint64_t>(item.at("updates"));
    for (Json const& score : item.at("scores"))
    {
        TuneSeedScore seed;
        seed.seed = CountOf<std::uint64_t>(score.at("seed"));
        if (score.at("score").is_number())
        {
            seed.score = score.at("score").get<double>();
        }
        seed.meanReturn = score.value("mean_return", 0.0);
        if (score.contains("stopped_at")) seed.stoppedAt = CountOf<std::uint64_t>(score.at("stopped_at"));
        if (score.contains("curriculum_completed_at"))
            seed.curriculumCompletedAt = CountOf<std::uint64_t>(score.at("curriculum_completed_at"));
        result.seeds.push_back(seed);
    }
    result.mean = item.at("mean").get<double>();
    result.evaluated = CountOf<std::size_t>(item.at("evaluated"));
    result.meanReturn = item.value("mean_return", 0.0);
    result.rank = CountOf<std::size_t>(item.at("rank"));
    result.kept = item.at("kept").get<bool>();
    return result;
}

TuneEntry ReadEntry(Json const& item)
{
    TuneEntry entry;
    entry.candidate.name = item.at("name").get<std::string>();
    entry.candidate.intent = item.value("intent", std::string());
    entry.candidate.changes = ReadChanges(item.at("changes"));
    entry.rank = CountOf<std::size_t>(item.at("rank"));
    for (Json const& rung : item.at("rungs"))
    {
        entry.rungs.push_back(ReadRung(rung));
    }
    return entry;
}

/** @brief A number of the summary that may be null or absent. */
std::optional<double> OptionalNumber(Json const& root, char const* key)
{
    if (!root.contains(key) || !root.at(key).is_number()) return std::nullopt;
    return root.at(key).get<double>();
}

/** @brief A number of the summary, or null. */
Json NumberOrNull(std::optional<double> value)
{
    return value ? Json(*value) : Json(nullptr);
}

/** @brief Keys of TuneInputs in summary.json "inputs". */
constexpr char TrainingDigestKey[] = "training_sha256";
constexpr char TaskDigestKey[] = "task_sha256";
constexpr char NetworkDigestKey[] = "network_sha256";
constexpr char SuiteDigestKey[] = "suite_sha256";
constexpr char ProjectDigestKey[] = "project_sha256";
constexpr char CurriculumDigestKey[] = "curriculum_sha256";
constexpr char EnvironmentDigestKey[] = "environment_sha256";
constexpr char ComputeDigestKey[] = "compute_sha256";

Json InputsJson(std::optional<TuneInputs> const& inputs)
{
    if (!inputs) return Json(nullptr);
    Json json{{TrainingDigestKey, inputs->training}, {TaskDigestKey, inputs->task},
        {NetworkDigestKey, inputs->network}, {SuiteDigestKey, inputs->suite}};
    if (inputs->project) json[ProjectDigestKey] = *inputs->project;
    if (inputs->curriculum) json[CurriculumDigestKey] = *inputs->curriculum;
    if (inputs->environment) json[EnvironmentDigestKey] = *inputs->environment;
    if (inputs->compute) json[ComputeDigestKey] = *inputs->compute;
    return json;
}

/** @brief A digest of "inputs" that summaries written before it do not have. */
std::optional<std::string> OptionalDigest(Json const& inputs, char const* key)
{
    if (!inputs.contains(key)) return std::nullopt;
    return inputs.at(key).get<std::string>();
}

/** @brief "inputs" of a summary; nothing in one written before the digests. */
std::optional<TuneInputs> ReadInputs(Json const& root)
{
    if (!root.contains("inputs") || !root.at("inputs").is_object()) return std::nullopt;
    Json const& inputs = root.at("inputs");
    return TuneInputs{inputs.at(TrainingDigestKey).get<std::string>(), inputs.at(TaskDigestKey).get<std::string>(),
        inputs.at(NetworkDigestKey).get<std::string>(), inputs.at(SuiteDigestKey).get<std::string>(),
        OptionalDigest(inputs, ProjectDigestKey), OptionalDigest(inputs, CurriculumDigestKey),
        OptionalDigest(inputs, EnvironmentDigestKey), OptionalDigest(inputs, ComputeDigestKey)};
}

/** @brief The fields of a summary whose schema was checked; throws on a missing or mistyped one. */
TuneDocument ReadDocument(Json const& root)
{
    TuneDocument document;
    document.present = true;
    document.suite = root.at("suite").get<std::string>();
    document.rankBy = root.at("rank_by").get<std::string>();
    document.higherIsBetter = root.at("prefer").get<std::string>() != "lower";
    document.resolution = OptionalNumber(root, "resolution");
    document.inputs = ReadInputs(root);
    document.budgetUpdates = CountOf<std::uint64_t>(root.at("budget_updates"));
    for (Json const& seed : root.at("seeds")) document.seeds.push_back(CountOf<std::uint64_t>(seed));
    for (Json const& updates : root.at("rung_updates")) document.rungUpdates.push_back(CountOf<std::uint64_t>(updates));
    document.rungsDone = root.at("rungs").size();
    document.complete = root.at("state").get<std::string>() == "complete";
    for (Json const& item : root.at("candidates"))
    {
        document.candidates.push_back(ReadEntry(item));
    }
    Json const& winner = root.at("winner");
    document.winner = winner.is_object() ? winner.at("name").get<std::string>() : std::string();
    // Summaries written before the comparison with the current settings have none of these.
    document.challenger = root.value("challenger", Json(nullptr)).is_string() ? root.at("challenger").get<std::string>()
                                                                              : std::string();
    document.difference = OptionalNumber(root, "difference");
    document.margin = OptionalNumber(root, "margin");
    return document;
}

std::string ReadText(std::filesystem::path const& path)
{
    std::ifstream in(path, std::ios::binary);
    if (!in)
    {
        throw std::runtime_error("cannot read " + path.string());
    }
    return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

/** @brief Writes a text; the serialization step of an atomic write. */
struct TextWriter final
{
    std::string const* text;
    void operator()(std::ostream& out) const { out << *text; }
};

/** @brief Position of the last rung an entry reached (0 before any result). */
std::size_t LastRung(TuneEntry const& entry) noexcept
{
    return entry.rungs.size();
}

bool RanksBefore(TuneEntry const& left, TuneEntry const& right) noexcept
{
    if (LastRung(left) != LastRung(right))
    {
        return LastRung(left) > LastRung(right);
    }
    return LastRung(left) != 0 && left.rungs.back().rank < right.rungs.back().rank;
}

/** @brief Whether `left` is better than `right` at one rung (RankTune's order, positions breaking ties). */
struct BetterResult final
{
    std::vector<TuneRungResult> const* results;
    bool higherIsBetter;

    bool operator()(std::size_t left, std::size_t right) const noexcept
    {
        TuneRungResult const& a = (*results)[left];
        TuneRungResult const& b = (*results)[right];
        if ((a.evaluated != 0) != (b.evaluated != 0))
        {
            return a.evaluated != 0;
        }
        // A failed seed counts against its candidate: the mean of the seeds that ran cannot make up for it.
        std::size_t const aFailed = TuneFailedSeeds(a);
        std::size_t const bFailed = TuneFailedSeeds(b);
        if (aFailed != bFailed)
        {
            return aFailed < bFailed;
        }
        if (a.mean != b.mean)
        {
            return higherIsBetter ? a.mean > b.mean : a.mean < b.mean;
        }
        return a.meanReturn > b.meanReturn;
    }
};

/** @brief Sum of the squared deviations of the evaluated seeds of a rung result from their mean. */
double SquaredDeviations(TuneRungResult const& result) noexcept
{
    double sum = 0.0;
    for (TuneSeedScore const& seed : result.seeds)
    {
        if (seed.score) sum += (*seed.score - result.mean) * (*seed.score - result.mean);
    }
    return sum;
}

/** @brief A standard deviation of the seeds and the degrees of freedom it was estimated from. */
struct SeedSpread final
{
    double deviation = 0.0;
    std::size_t freedom = 0;
};

/**
 * @brief Standard deviation of the seeds pooled over the finalists of a complete search (the
 *        candidates that reached its last rung); nothing without a degree of freedom.
 */
std::optional<SeedSpread> PooledSeedSpread(TuneDocument const& document) noexcept
{
    double squares = 0.0;
    std::size_t freedom = 0;
    for (TuneEntry const& entry : document.candidates)
    {
        if (entry.rungs.size() != document.rungUpdates.size() || entry.rungs.empty()) continue;
        TuneRungResult const& last = entry.rungs.back();
        if (last.evaluated < 2) continue;
        squares += SquaredDeviations(last);
        freedom += last.evaluated - 1;
    }
    if (freedom == 0) return std::nullopt;
    return SeedSpread{std::sqrt(squares / static_cast<double>(freedom)), freedom};
}

/** @brief Terms of the continued fraction of IncompleteBeta, at most: enough for 10^6 degrees of freedom. */
constexpr int ContinuedFractionTerms = 10000;
/** @brief Relative change of the continued fraction below which it has converged, and its guard against 0. */
constexpr double FractionPrecision = 1e-15;
constexpr double FractionTiny = 1e-300;

/**
 * @brief The continued fraction of the regularized incomplete beta function I_x(a, b)
 *        (modified Lentz method, as in Numerical Recipes "betacf"); converges quickly for
 *        x < (a + 1) / (a + b + 2).
 */
double BetaContinuedFraction(double a, double b, double x) noexcept
{
    double c = 1.0;
    double d = 1.0 - (a + b) * x / (a + 1.0);
    d = 1.0 / (std::abs(d) < FractionTiny ? FractionTiny : d);
    double fraction = d;
    for (int m = 1; m <= ContinuedFractionTerms; ++m)
    {
        // Two steps per m: the even term, then the odd one.
        double const even = m * (b - m) * x / ((a + 2.0 * m - 1.0) * (a + 2.0 * m));
        double const odd = -(a + m) * (a + b + m) * x / ((a + 2.0 * m) * (a + 2.0 * m + 1.0));
        double step = 1.0;
        for (double const term : {even, odd})
        {
            d = 1.0 + term * d;
            d = 1.0 / (std::abs(d) < FractionTiny ? FractionTiny : d);
            c = 1.0 + term / c;
            c = std::abs(c) < FractionTiny ? FractionTiny : c;
            step = c * d;
            fraction *= step;
        }
        if (std::abs(step - 1.0) < FractionPrecision) break;
    }
    return fraction;
}

/** @brief The regularized incomplete beta function I_x(a, b), for a, b > 0 and x in [0, 1]. */
double IncompleteBeta(double a, double b, double x) noexcept
{
    if (x <= 0.0) return 0.0;
    if (x >= 1.0) return 1.0;
    double const front = std::exp(std::lgamma(a + b) - std::lgamma(a) - std::lgamma(b) + a * std::log(x)
        + b * std::log1p(-x));
    // The fraction converges on one side of the mean; the symmetry I_x(a, b) = 1 - I_1-x(b, a) gives the other.
    if (x < (a + 1.0) / (a + b + 2.0)) return front * BetaContinuedFraction(a, b, x) / a;
    return 1.0 - front * BetaContinuedFraction(b, a, 1.0 - x) / b;
}

/** @brief P(T > t) for a Student t variable with `freedom` degrees of freedom and t >= 0. */
double UpperStudentTail(double t, double freedom) noexcept
{
    return 0.5 * IncompleteBeta(0.5 * freedom, 0.5, freedom / (freedom + t * t));
}

/** @brief Whether a ranking metric is a share of the episodes: a built-in rate, or a task's "m.rate". */
bool IsRate(std::string_view metric) noexcept
{
    constexpr std::string_view TaskRate = ".rate";
    return metric == "success_rate" || metric == "truncation_rate"
        || (metric.size() > TaskRate.size() && metric.substr(metric.size() - TaskRate.size()) == TaskRate);
}

/** @brief The best finalist other than the current settings (candidates sorted), or null. */
TuneEntry const* BestChallenger(TuneDocument const& document)
{
    for (TuneEntry const& entry : document.candidates)
    {
        if (entry.candidate.name != TuneBaselineName) return &entry;
    }
    return nullptr;
}

/** @brief Whether two entries both have a result at the last rung of the search, at the same updates. */
bool ComparableAtTheEnd(TuneDocument const& document, TuneEntry const& left, TuneEntry const& right) noexcept
{
    std::size_t const rungs = document.rungUpdates.size();
    return left.rungs.size() == rungs && right.rungs.size() == rungs && rungs != 0
        && left.rungs.back().updates == right.rungs.back().updates;
}

/** @brief Finite evaluated seed IDs, or no usable cohort when IDs are duplicated. */
std::optional<std::set<std::uint64_t>> EvaluatedSeeds(TuneRungResult const& result)
{
    std::set<std::uint64_t> seen;
    std::set<std::uint64_t> evaluated;
    for (auto const& seed : result.seeds)
    {
        if (!seen.insert(seed.seed).second || (seed.score && !std::isfinite(*seed.score)))
        {
            return std::nullopt;
        }
        if (seed.score)
        {
            evaluated.insert(seed.seed);
        }
    }
    return evaluated;
}

/** @brief When failure counts are tied, a difference of means requires the same evaluated seeds. */
bool IncomparableEvaluatedSeeds(TuneDocument const& document, TuneEntry const& left, TuneEntry const& right)
{
    if (!ComparableAtTheEnd(document, left, right))
    {
        return false;
    }
    auto const& a = left.rungs.back();
    auto const& b = right.rungs.back();
    if (TuneFailedSeeds(a) != TuneFailedSeeds(b))
    {
        return false;
    }
    auto const theirs = EvaluatedSeeds(a);
    auto const ours = EvaluatedSeeds(b);
    return !theirs || !ours || *theirs != *ours;
}

/**
 * @brief Compares the best challenger with the current settings (RankTuneDocument): the one
 *        with fewer failed seeds wins; with as many, the current ones stay unless the
 *        challenger has the same evaluated seeds and leads by more than TuneMargin.
 */
void KeepCurrentWithinTheNoise(TuneDocument& document)
{
    TuneEntry const* const current = TuneBaseline(document);
    TuneEntry const* const challenger = BestChallenger(document);
    if (current == nullptr || challenger == nullptr || !ComparableAtTheEnd(document, *challenger, *current))
    {
        return;
    }
    TuneRungResult const& theirs = challenger->rungs.back();
    TuneRungResult const& ours = current->rungs.back();
    document.challenger = challenger->candidate.name;
    std::size_t const theirFailures = TuneFailedSeeds(theirs);
    std::size_t const ourFailures = TuneFailedSeeds(ours);
    if (theirFailures != ourFailures)
    {
        // Their means are over different seeds: the failures decide, as they rank (RankTune).
        document.winner = theirFailures < ourFailures ? challenger->candidate.name : std::string(TuneBaselineName);
        return;
    }
    if (IncomparableEvaluatedSeeds(document, *challenger, *current))
    {
        document.winner = TuneBaselineName;
        return;
    }
    double const lead = document.higherIsBetter ? theirs.mean - ours.mean : ours.mean - theirs.mean;
    document.difference = lead;
    document.margin = TuneMargin(document, theirs, ours);
    // A noise that cannot be measured cannot be beaten: the current settings stay.
    bool const clear = document.margin && lead > *document.margin * (1.0 + LeadRounding);
    document.winner = clear ? challenger->candidate.name : std::string(TuneBaselineName);
}

/** @brief Do not recommend a previously stored winner supported by incomparable means. */
void GuardSavedWinner(TuneDocument& document)
{
    auto const* winner = TuneWinner(document);
    auto const* baseline = TuneBaseline(document);
    if (winner != nullptr && baseline != nullptr && winner != baseline
        && IncomparableEvaluatedSeeds(document, *winner, *baseline))
    {
        // Old summaries may lack the challenger field. The recorded winner is
        // the candidate that would have been applied, so compare that entry.
        document.challenger = winner->candidate.name;
        document.winner = TuneBaselineName;
        document.difference.reset();
        document.margin.reset();
    }
}

/** @brief What a change's `from` says about the training.json it is applied to. */
enum class ApplyState
{
    Fresh,
    AlreadyApplied,
    Changed,
};

ApplyState StateOf(Values const& current, std::vector<TuneChange> const& changes) noexcept
{
    bool allFrom = true;
    bool allTo = true;
    for (TuneChange const& change : changes)
    {
        allFrom = allFrom && current[change.parameter] == change.from;
        allTo = allTo && current[change.parameter] == change.to;
    }
    return allFrom ? ApplyState::Fresh : (allTo ? ApplyState::AlreadyApplied : ApplyState::Changed);
}

/** @brief Whether `changes` changes `parameter`. */
bool Changes(std::vector<TuneChange> const& changes, PpoParameter parameter) noexcept
{
    return std::any_of(changes.begin(), changes.end(),
        [parameter](TuneChange const& change) { return change.parameter == parameter; });
}

/**
 * @brief The first setting a candidate of `document` changes, other than those of `winner`,
 *        whose value in training.json is no longer the one the search started from; null when none.
 */
TuneChange const* MovedSetting(TuneDocument const& document, TuneEntry const& winner, Values const& current) noexcept
{
    for (TuneEntry const& entry : document.candidates)
    {
        for (TuneChange const& change : entry.candidate.changes)
        {
            if (!Changes(winner.candidate.changes, change.parameter) && current[change.parameter] != change.from)
                return &change;
        }
    }
    return nullptr;
}

/** @brief SHA-256 of a JSON value as canonical text: keys sorted, no spaces. */
std::string CanonicalDigest(nlohmann::json const& value)
{
    return artifacts::Sha256Hex(value.dump());
}

/**
 * @brief SHA-256 of a file read as canonical JSON (`erase` removes what the digest leaves out);
 *        a text that is not JSON is digested as it is, an absent file gives an empty digest.
 */
template <typename Erase>
std::string FileDigest(std::filesystem::path const& file, Erase const& erase)
{
    std::error_code missing;
    if (!std::filesystem::is_regular_file(file, missing)) return {};
    std::string const text = ReadText(file);
    nlohmann::json value = nlohmann::json::parse(text, nullptr, false);
    if (value.is_discarded()) return artifacts::Sha256Hex(text);
    erase(value);
    return CanonicalDigest(value);
}

/** @brief Leaves a JSON value whole (FileDigest). */
void KeepAll(nlohmann::json const&) noexcept {}

/** @brief The file of eval/ whose "suite" is `name`; an empty path when none is. */
std::filesystem::path SuiteFile(schema::Project const& project, std::string const& name)
{
    std::error_code ignored;
    if (!std::filesystem::is_directory(project.Evaluations(), ignored)) return {};
    std::set<std::filesystem::path> files;
    for (std::filesystem::directory_entry const& entry : std::filesystem::directory_iterator(project.Evaluations()))
    {
        if (entry.path().extension() == ".json") files.insert(entry.path());
    }
    for (std::filesystem::path const& file : files)
    {
        nlohmann::json const suite = nlohmann::json::parse(ReadText(file), nullptr, false);
        if (suite.is_object() && suite.value("suite", std::string()) == name) return file;
    }
    return {};
}

/**
 * @brief The identity of the suite of eval/ named `name` as ppokit-run plays it
 *        (eval::SuiteSha256, read with the episode metrics of task.json); empty when none is.
 */
std::string SuiteIdentity(schema::Project const& project, std::string const& name)
{
    std::filesystem::path const file = SuiteFile(project, name);
    if (file.empty()) return {};
    return eval::SuiteSha256(eval::LoadEvaluationSuite(file, schema::LoadTaskSchema(project.Task()).metrics));
}

/** @brief SHA-256 of the bytes of the environment library the project loads; empty when it is not found. */
std::string EnvironmentDigest(schema::Project const& project, std::vector<std::filesystem::path> const& knownPrograms)
{
    std::filesystem::path const library = schema::FindLibrary(project, project.environmentLibrary, knownPrograms);
    return library.empty() ? std::string() : artifacts::Sha256OfFile(library);
}

/** @brief Whether a digest recorded by a search (nothing in older summaries) differs from the one taken now. */
bool Changed(std::optional<std::string> const& then, std::optional<std::string> const& now) noexcept
{
    return then && then != now;
}

/** @brief Refuses, naming the file, when an input of the search changed since (TuneInputsOf). */
void RequireSameInputs(schema::Project const& project, TuneDocument const& document,
    std::vector<std::filesystem::path> const& knownPrograms)
{
    TuneInputs const now = TuneInputsOf(project, document, knownPrograms);
    TuneInputs const& then = *document.inputs;
    std::string const changed = now.training != then.training ? "training.json (a setting the search did not try)"
        : now.task != then.task                                ? "task.json"
        : now.network != then.network                          ? "network.json"
        : now.suite != then.suite                              ? "the suite '" + document.suite + "' of eval/"
        : Changed(then.project, now.project)                   ? "project.json"
        : Changed(then.curriculum, now.curriculum)             ? "the curriculum file"
        : Changed(then.environment, now.environment)           ? "the environment library"
        : Changed(then.compute, now.compute)                   ? project.compute
                                                               : std::string();
    if (!changed.empty())
    {
        throw std::runtime_error(changed + " changed since the search: its candidates were compared on the former "
                                           "one, run ppokit-run tune again");
    }
}

/** @brief The winner of a document that can be applied; throws in plain words otherwise. */
TuneEntry const& RequireWinner(TuneDocument const& document, std::filesystem::path const& summary)
{
    if (!document.present)
    {
        throw std::runtime_error("no search yet (" + summary.string() + " does not exist): run ppokit-run tune first");
    }
    if (!document.problem.empty())
    {
        throw std::runtime_error(document.problem);
    }
    if (!document.complete)
    {
        throw std::runtime_error("the search did not finish (" + std::to_string(document.rungsDone) + " of "
            + std::to_string(document.rungUpdates.size()) + " rungs): run ppokit-run tune again");
    }
    TuneEntry const* const winner = TuneWinner(document);
    if (winner == nullptr)
    {
        throw std::runtime_error("the search has no winner: no candidate could be evaluated");
    }
    if (winner->candidate.changes.empty())
    {
        auto const* challenger = FindTuneEntry(document, document.challenger);
        if (challenger != nullptr && IncomparableEvaluatedSeeds(document, *challenger, *winner))
        {
            throw std::runtime_error("the finalists did not evaluate the same valid seeds: there is nothing to apply");
        }
        throw std::runtime_error("the current settings won the search: there is nothing to apply");
    }
    return *winner;
}

} // namespace

std::vector<TuneCandidate> DefaultTuneCandidates(std::string_view trainingText, std::string_view sourceName)
{
    Values const values = schema::ParseTrainingPlan(trainingText, sourceName).ppo;
    std::vector<TuneCandidate> candidates;
    candidates.push_back({TuneBaselineName, BaselineIntent, {}});
    for (CandidateRule const& rule : SearchSpace)
    {
        std::vector<TuneChange> changes = ChangesOf(rule, values);
        if (changes.empty() || AlreadyProposed(candidates, changes) || !Trains(trainingText, changes, sourceName))
        {
            continue;
        }
        candidates.push_back({rule.name, rule.intent, std::move(changes)});
    }
    return candidates;
}

std::string TuneSettingsJson(TuneCandidate const& candidate)
{
    return SettingsJson(candidate).dump();
}

std::string ApplyTuneChanges(std::string_view trainingText, std::vector<TuneChange> const& changes,
    std::string_view sourceName)
{
    Json root = ParseJson(trainingText, sourceName);
    if (!root.is_object())
    {
        throw std::runtime_error(std::string(sourceName) + ": expected a JSON object");
    }
    for (TuneChange const& change : changes)
    {
        root["ppo"][core::SpecOf(change.parameter).name] = ValueJson(change.parameter, change.to);
    }
    std::string text = root.dump(2) + "\n";
    // The validation of the learners, relationships between the settings included.
    (void)schema::ParseTrainingPlan(text, sourceName);
    return text;
}

std::vector<std::uint64_t> TuneRungUpdates(std::uint64_t budget)
{
    if (budget == 0)
    {
        throw std::invalid_argument("tune: the budget is at least one update");
    }
    std::size_t const rungs = static_cast<std::size_t>(std::min<std::uint64_t>(TuneRungCount, budget));
    std::vector<std::uint64_t> updates(rungs, budget);
    // From the last rung down: a third of the rung above, and always fewer updates than it.
    for (std::size_t rung = rungs - 1; rung-- > 0;)
    {
        std::uint64_t const above = updates[rung + 1];
        std::uint64_t const third = (above + TuneReduction / 2) / TuneReduction;
        updates[rung] = std::max<std::uint64_t>(rung + 1, std::min(third, above - 1));
    }
    return updates;
}

std::size_t TuneKept(std::size_t candidates) noexcept
{
    return std::max<std::size_t>(1, (candidates + TuneReduction - 1) / TuneReduction);
}

void SummarizeTuneRung(TuneRungResult& result) noexcept
{
    double scores = 0.0;
    double returns = 0.0;
    result.evaluated = 0;
    for (TuneSeedScore const& seed : result.seeds)
    {
        if (seed.score)
        {
            scores += *seed.score;
            returns += seed.meanReturn;
            ++result.evaluated;
        }
    }
    result.mean = result.evaluated == 0 ? 0.0 : scores / static_cast<double>(result.evaluated);
    result.meanReturn = result.evaluated == 0 ? 0.0 : returns / static_cast<double>(result.evaluated);
}

std::size_t TuneFailedSeeds(TuneRungResult const& result) noexcept
{
    return static_cast<std::size_t>(std::count_if(result.seeds.begin(), result.seeds.end(),
        [](TuneSeedScore const& seed) { return !seed.score.has_value(); }));
}

std::vector<std::size_t> RankTune(std::vector<TuneRungResult> const& results, bool higherIsBetter)
{
    std::vector<std::size_t> order(results.size());
    for (std::size_t index = 0; index < order.size(); ++index)
    {
        order[index] = index;
    }
    std::stable_sort(order.begin(), order.end(), BetterResult{&results, higherIsBetter});
    return order;
}

std::filesystem::path TuneFolder(std::filesystem::path const& checkpoints)
{
    return checkpoints / TuneFolderName;
}

std::filesystem::path TuneSummaryPath(std::filesystem::path const& checkpoints)
{
    return TuneFolder(checkpoints) / TuneSummaryName;
}

void RankTuneDocument(TuneDocument& document)
{
    std::stable_sort(document.candidates.begin(), document.candidates.end(), RanksBefore);
    for (std::size_t index = 0; index < document.candidates.size(); ++index)
    {
        document.candidates[index].rank = document.candidates[index].rungs.empty() ? 0 : index + 1;
    }
    document.winner.clear();
    document.challenger.clear();
    document.difference.reset();
    document.margin.reset();
    bool const ranked = document.complete && !document.candidates.empty() && !document.candidates.front().rungs.empty()
        && document.candidates.front().rungs.back().evaluated != 0;
    if (ranked)
    {
        document.winner = document.candidates.front().candidate.name;
        KeepCurrentWithinTheNoise(document);
    }
}

double UpperStudentQuantile(double tail, std::size_t freedom)
{
    if (!(tail > 0.0 && tail < 0.5) || freedom == 0)
    {
        throw std::invalid_argument("UpperStudentQuantile: the tail is in (0, 0.5) and the degrees of freedom at least 1");
    }
    double const degrees = static_cast<double>(freedom);
    // The tail falls from 0.5 at 0: double the upper end until it is passed, then halve the interval.
    double low = 0.0;
    double high = 1.0;
    while (UpperStudentTail(high, degrees) > tail) high *= 2.0;
    for (int step = 0; step < 200 && low < high; ++step)
    {
        double const middle = 0.5 * (low + high);
        if (middle == low || middle == high) break;
        if (UpperStudentTail(middle, degrees) > tail) low = middle;
        else high = middle;
    }
    return 0.5 * (low + high);
}

double TuneSelectionFactor(std::size_t challengers, std::size_t freedom)
{
    return UpperStudentQuantile(
        TuneFalseWinnerRate / static_cast<double>(std::max<std::size_t>(1, challengers)), freedom);
}

std::optional<double> TuneMetricResolution(std::string_view metric, std::size_t episodes)
{
    if (episodes == 0 || !IsRate(metric)) return std::nullopt;
    return 1.0 / static_cast<double>(episodes);
}

std::optional<double> TuneMargin(TuneDocument const& document, TuneRungResult const& challenger,
    TuneRungResult const& current)
{
    std::optional<SeedSpread> const spread = PooledSeedSpread(document);
    if (!spread || challenger.evaluated == 0 || current.evaluated == 0) return std::nullopt;
    double const error = spread->deviation
        * std::sqrt(1.0 / static_cast<double>(challenger.evaluated) + 1.0 / static_cast<double>(current.evaluated));
    std::size_t const challengers = document.candidates.empty() ? 0 : document.candidates.size() - 1;
    return std::max({TuneSelectionFactor(challengers, spread->freedom) * error, document.resolution.value_or(0.0),
        TuneMinimumMargin});
}

TuneInputs TuneInputsOf(schema::Project const& project, TuneDocument const& document,
    std::vector<std::filesystem::path> const& knownPrograms)
{
    // Without the settings the candidates change: a winner applied, or a value its search tried, keeps the digest.
    auto const searched = [&document](nlohmann::json& training) {
        if (!training.is_object() || !training.contains("ppo") || !training.at("ppo").is_object()) return;
        for (TuneEntry const& entry : document.candidates)
        {
            for (TuneChange const& change : entry.candidate.changes)
                training.at("ppo").erase(core::SpecOf(change.parameter).name);
        }
    };
    std::string const curriculum =
        project.externalCurriculum.empty() ? std::string() : FileDigest(project.root / project.externalCurriculum, KeepAll);
    std::optional<std::string> compute;
    if (!project.compute.empty()) compute = FileDigest(project.root / project.compute, KeepAll);
    return TuneInputs{FileDigest(project.Training(), searched), FileDigest(project.Task(), KeepAll),
        FileDigest(project.Network(), KeepAll), SuiteIdentity(project, document.suite),
        FileDigest(project.Manifest(), KeepAll), curriculum, EnvironmentDigest(project, knownPrograms), compute};
}

std::string TuneSummaryText(TuneDocument const& document)
{
    Json candidates = Json::array();
    for (TuneEntry const& entry : document.candidates)
    {
        candidates.push_back(EntryJson(entry));
    }
    Json root{{"schema", TuneSchema}, {"suite", document.suite}, {"rank_by", document.rankBy},
        {"prefer", document.higherIsBetter ? "higher" : "lower"}, {"rank_order", RankOrderJson()},
        {"resolution", NumberOrNull(document.resolution)}, {"budget_updates", document.budgetUpdates},
        {"seeds", document.seeds}, {"rung_updates", document.rungUpdates}, {"continuation", TuneContinuation},
        {"state", document.complete ? "complete" : "running"}, {"rungs", RungsJson(document)},
        {"candidates", candidates}, {"winner", WinnerJson(document)},
        {"winner_is_current", document.winner == TuneBaselineName},
        {"challenger", document.challenger.empty() ? Json(nullptr) : Json(document.challenger)},
        {"difference", NumberOrNull(document.difference)}, {"margin", NumberOrNull(document.margin)}};
    if (document.inputs) root["inputs"] = InputsJson(document.inputs);
    return root.dump(2) + "\n";
}

TuneDocument ParseTuneDocument(std::string_view text)
{
    TuneDocument document;
    document.present = true;
    try
    {
        Json const root = Json::parse(text.begin(), text.end());
        if (!root.is_object() || root.value("schema", std::string()) != TuneSchema)
        {
            document.problem = std::string("The summary of the search is not a ") + TuneSchema + " file.";
            return document;
        }
        document = ReadDocument(root);
        GuardSavedWinner(document);
        return document;
    }
    catch (std::exception const& error)
    {
        document = TuneDocument{};
        document.present = true;
        document.problem = std::string("The summary of the search does not read: ") + error.what();
    }
    return document;
}

TuneDocument ReadTuneDocument(std::filesystem::path const& checkpoints)
{
    std::filesystem::path const summary = TuneSummaryPath(checkpoints);
    std::error_code ignored;
    if (!std::filesystem::is_regular_file(summary, ignored))
    {
        return {};
    }
    try
    {
        return ParseTuneDocument(ReadText(summary));
    }
    catch (std::exception const& error)
    {
        TuneDocument document;
        document.present = true;
        document.problem = error.what();
        return document;
    }
}

TuneEntry const* FindTuneEntry(TuneDocument const& document, std::string_view name)
{
    for (TuneEntry const& entry : document.candidates)
    {
        if (entry.candidate.name == name)
        {
            return &entry;
        }
    }
    return nullptr;
}

TuneEntry const* TuneWinner(TuneDocument const& document)
{
    if (!document.complete || document.winner.empty())
    {
        return nullptr;
    }
    TuneEntry const* const winner = FindTuneEntry(document, document.winner);
    return winner != nullptr && !winner->rungs.empty() ? winner : nullptr;
}

TuneEntry const* TuneBaseline(TuneDocument const& document)
{
    return FindTuneEntry(document, TuneBaselineName);
}

bool TuneWinnerDiffers(TuneDocument const& document)
{
    TuneEntry const* const winner = TuneWinner(document);
    return winner != nullptr && !winner->candidate.changes.empty();
}

std::string TuneScoreText(TuneRungResult const& result)
{
    return ShownScore(result);
}

std::string TuneChangesLine(std::vector<TuneChange> const& changes)
{
    return ChangesLine(changes);
}

std::string FormatTuneLeaderboard(TuneDocument const& document)
{
    if (!document.present || document.candidates.empty())
    {
        return "No search yet.\n";
    }
    std::ostringstream text;
    text << "Ranked by " << document.rankBy << " on suite '" << document.suite << "' ("
         << (document.higherIsBetter ? "higher" : "lower") << " is better; mean over " << document.seeds.size()
         << (document.seeds.size() == 1 ? " seed" : " seeds") << "):\n";
    char cell[96];
    std::snprintf(cell, sizeof(cell), "  %-4s %-15s", "rank", "candidate");
    text << cell;
    for (std::size_t rung = 0; rung < document.rungUpdates.size(); ++rung)
    {
        std::snprintf(cell, sizeof(cell), " %12s", ("@" + std::to_string(document.rungUpdates[rung]) + " upd").c_str());
        text << cell;
    }
    text << "  changes\n";
    for (TuneEntry const& entry : document.candidates)
    {
        std::snprintf(cell, sizeof(cell), "  %-4s %-15.15s", entry.rank == 0 ? "-" : std::to_string(entry.rank).c_str(),
            entry.candidate.name.c_str());
        text << cell;
        for (std::size_t rung = 0; rung < document.rungUpdates.size(); ++rung)
        {
            std::snprintf(cell, sizeof(cell), " %12s",
                rung < entry.rungs.size() ? ShownScore(entry.rungs[rung]).c_str() : "-");
            text << cell;
        }
        text << "  " << ChangesLine(entry.candidate.changes) << '\n';
    }
    return text.str();
}

namespace {

/** @brief The outcome when the current settings won or stay: why, and that nothing changes. */
std::string CurrentStays(TuneDocument const& document, TuneRungResult const& current)
{
    std::string const score = document.rankBy + " " + Shown(current.mean) + " after " + std::to_string(current.updates)
        + " updates";
    TuneEntry const* const challenger = document.challenger.empty() ? nullptr : FindTuneEntry(document, document.challenger);
    if (challenger != nullptr && !challenger->rungs.empty()
        && TuneFailedSeeds(challenger->rungs.back()) > TuneFailedSeeds(current))
    {
        return "Your current settings stay (" + score + "): the best other candidate, " + challenger->candidate.name
            + ", failed " + FailedOf(challenger->rungs.back())
            + ", and a failed seed counts against it: nothing to change.";
    }
    auto const* baseline = TuneBaseline(document);
    if (baseline != nullptr && challenger != nullptr && IncomparableEvaluatedSeeds(document, *challenger, *baseline))
    {
        return "Your current settings stay (" + score + "): the best other candidate, " + challenger->candidate.name
            + ", did not evaluate the same valid seeds. Their mean scores are not comparable: nothing to change.";
    }
    bool const ahead = challenger != nullptr && document.difference && *document.difference > 0.0;
    if (!ahead)
    {
        return "Your current settings are the best of this search (" + score + "): nothing to change.";
    }
    std::string const lead = "Your current settings stay (" + score + "): the best other candidate, "
        + challenger->candidate.name + " (" + Shown(challenger->rungs.back().mean) + "), leads by "
        + Shown(*document.difference);
    if (!document.margin)
    {
        return lead + ", but the noise of the seeds cannot be measured with one evaluated seed per candidate: "
                      "search with --seeds 2 or more: nothing to change.";
    }
    return lead + ", not more than the noise of the seeds (" + Shown(*document.margin) + "): nothing to change.";
}

} // namespace

std::string DescribeTuneOutcome(TuneDocument const& document)
{
    if (!document.present)
    {
        return "No search yet.";
    }
    if (!document.problem.empty())
    {
        return document.problem;
    }
    if (!document.complete)
    {
        return "The search is not finished: " + std::to_string(document.rungsDone) + " of "
            + std::to_string(document.rungUpdates.size()) + " rungs are ranked.";
    }
    TuneEntry const* const winner = TuneWinner(document);
    if (winner == nullptr)
    {
        return "No candidate could be evaluated: see the logs of the runs in checkpoints/tune/runs.";
    }
    TuneRungResult const& last = winner->rungs.back();
    if (winner->candidate.changes.empty())
    {
        return CurrentStays(document, last);
    }
    std::string text = "Winner: " + winner->candidate.name + ", " + document.rankBy + " " + Shown(last.mean) + " after "
        + std::to_string(last.updates) + " updates";
    TuneEntry const* const baseline = TuneBaseline(document);
    if (baseline != nullptr && !baseline->rungs.empty() && baseline->rungs.back().evaluated != 0)
    {
        text += ", against " + Shown(baseline->rungs.back().mean) + " for the current settings";
        if (document.margin)
        {
            text += " (a lead of " + Shown(document.difference.value_or(0.0)) + ", more than the noise of the seeds, "
                + Shown(*document.margin) + ")";
        }
    }
    if (baseline != nullptr && !baseline->rungs.empty() && TuneFailedSeeds(baseline->rungs.back()) > TuneFailedSeeds(last))
    {
        text += "; the current settings failed " + FailedOf(baseline->rungs.back()) + ", the winner "
            + std::to_string(TuneFailedSeeds(last)) + ", and a failed seed counts against its candidate";
    }
    return text + ".";
}

std::vector<std::string> DescribeTuneChanges(std::vector<TuneChange> const& changes)
{
    std::vector<std::string> lines;
    for (TuneChange const& change : changes)
    {
        char const* const name = core::SpecOf(change.parameter).name;
        HelpEntry const* const help = FindHelp(name);
        std::string line = std::string(help != nullptr ? help->title : name) + ": " + Shown(change.from) + " -> "
            + Shown(change.to) + Magnitude(change) + ".";
        if (help != nullptr)
        {
            line += std::string(" ") + help->what;
        }
        lines.push_back(std::move(line));
    }
    return lines;
}

double TuneProgress::Fraction() const noexcept
{
    if (rungs == 0 || rung == 0)
    {
        return 0.0;
    }
    double const within = total == 0 ? 0.0 : static_cast<double>(std::min(done, total)) / static_cast<double>(total);
    return (static_cast<double>(rung - 1) + within) / static_cast<double>(rungs);
}

std::string TuneRungLine(std::size_t rung, std::size_t rungs, std::size_t candidates, std::size_t runs,
    std::uint64_t updates)
{
    return "Rung " + std::to_string(rung) + "/" + std::to_string(rungs) + ": " + std::to_string(candidates)
        + " candidates, " + std::to_string(runs) + " runs, to update " + std::to_string(updates);
}

std::string TuneRunLine(std::size_t done, std::size_t total, std::string const& candidate, std::uint64_t seed,
    std::optional<double> score)
{
    return "  run " + std::to_string(done) + "/" + std::to_string(total) + " " + candidate + " seed "
        + std::to_string(seed) + ": " + (score ? Shown(*score) : std::string("failed"));
}

TuneProgress ParseTuneProgress(std::vector<std::string> const& lines)
{
    TuneProgress progress;
    for (std::string const& line : lines)
    {
        unsigned long long first = 0;
        unsigned long long second = 0;
        unsigned long long candidates = 0;
        unsigned long long runs = 0;
        if (std::sscanf(line.c_str(), "Rung %llu/%llu: %llu candidates, %llu runs", &first, &second, &candidates, &runs) == 4)
        {
            progress.rung = static_cast<std::size_t>(first);
            progress.rungs = static_cast<std::size_t>(second);
            progress.done = 0;
            progress.total = static_cast<std::size_t>(runs);
        }
        else if (std::sscanf(line.c_str(), " run %llu/%llu ", &first, &second) == 2 && progress.rung != 0)
        {
            progress.done = static_cast<std::size_t>(first);
            progress.total = static_cast<std::size_t>(second);
        }
    }
    return progress;
}

std::filesystem::path TuneBackupPath(std::filesystem::path const& training)
{
    std::filesystem::path backup = artifacts::SuffixedPath(training, TuneBackupSuffix);
    for (std::size_t number = FirstNumberedBackup; std::filesystem::exists(backup); ++number)
    {
        backup = artifacts::SuffixedPath(training, (std::string(TuneBackupSuffix) + "-" + std::to_string(number)).c_str());
    }
    return backup;
}

TuneApplied ApplyTuneWinner(schema::Project const& project, std::vector<std::filesystem::path> const& knownPrograms)
{
    std::filesystem::path const training = project.Training();
    TuneDocument const document = ReadTuneDocument(project.Checkpoints());
    TuneEntry const& winner = RequireWinner(document, TuneSummaryPath(project.Checkpoints()));
    std::string const name = training.filename().string();
    std::string const text = ReadText(training);
    Values const current = schema::ParseTrainingPlan(text, name).ppo;
    // A summary written before the digests: only the values of the winner tie it to training.json.
    if (document.inputs)
    {
        RequireSameInputs(project, document, knownPrograms);
        if (TuneChange const* const moved = MovedSetting(document, winner, current))
        {
            throw std::runtime_error(name + " changed since the search (" + core::SpecOf(moved->parameter).name
                + " is no longer " + Shown(moved->from) + "): run ppokit-run tune again");
        }
    }
    switch (StateOf(current, winner.candidate.changes))
    {
    case ApplyState::AlreadyApplied:
        throw std::runtime_error(name + " already holds the settings of the winner '" + winner.candidate.name + "'");
    case ApplyState::Changed:
        throw std::runtime_error(name + " changed since the search (its values are no longer those the candidates "
                                 "were compared with): run ppokit-run tune again");
    case ApplyState::Fresh:
        break;
    }
    std::string const applied = ApplyTuneChanges(text, winner.candidate.changes, name);
    TuneApplied result;
    result.winner = winner.candidate.name;
    result.changes = winner.candidate.changes;
    result.backup = TuneBackupPath(training);
    std::filesystem::copy_file(training, result.backup);
    artifacts::WriteFileAtomically(training, TextWriter{&applied}, artifacts::AtomicWriteOptions{}, "PPOKit training.json");
    return result;
}

} // namespace ppokit::editor
