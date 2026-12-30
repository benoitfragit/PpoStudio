// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file src/runtime/run_log.cpp
 * @brief Writing and reading of the run journal (ppokit.run/1, one JSON object per line).
 */
#include "ppokit/runtime/run_log.hpp"

#include "ppokit/artifacts/atomic_file.hpp"
#include "ppokit/schema/json_count.hpp"
#include "team_report_json.hpp"
#include "ppokit/schema/task_schema.hpp"

#include <nlohmann/json.hpp>

#include <cmath>
#include <fstream>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>

namespace ppokit::runtime {
namespace {

using Json = nlohmann::ordered_json;
using schema::detail::CountOf;

constexpr char const* RunLogSchemaVersion = "ppokit.run/1";

/** @brief JSON has no NaN or infinity: such values are written as null. */
Json Number(double value)
{
    return std::isfinite(value) ? Json(value) : Json(nullptr);
}

double ReadNumber(Json const& value)
{
    return value.is_number() ? value.get<double>() : std::numeric_limits<double>::quiet_NaN();
}

Json Values(NamedValues const& values)
{
    Json object = Json::object();
    for (auto const& [name, value] : values)
    {
        object[name] = Number(value);
    }
    return object;
}

NamedValues ReadValues(Json const& object)
{
    NamedValues values;
    for (auto const& [name, value] : object.items())
    {
        values.emplace_back(name, ReadNumber(value));
    }
    return values;
}

Json Numbers(std::vector<double> const& values)
{
    Json array = Json::array();
    for (double const value : values)
    {
        array.push_back(Number(value));
    }
    return array;
}

std::vector<double> ReadNumbers(Json const& array)
{
    std::vector<double> values;
    for (Json const& value : array)
    {
        values.push_back(ReadNumber(value));
    }
    return values;
}

/** @brief Gates or goal conditions of an `evaluation` event. */
std::vector<EvaluationGate> ReadConditions(Json const& array)
{
    std::vector<EvaluationGate> conditions;
    for (Json const& entry : array)
    {
        conditions.push_back({entry.at("metric").get<std::string>(), entry.at("comparison").get<std::string>(),
            ReadNumber(entry.at("threshold")), ReadNumber(entry.at("value")), entry.at("passed").get<bool>()});
    }
    return conditions;
}

Json Conditions(std::vector<EvaluationGate> const& conditions)
{
    Json array = Json::array();
    for (EvaluationGate const& gate : conditions)
    {
        array.push_back(Json{{"metric", gate.metric}, {"comparison", gate.comparison},
            {"threshold", Number(gate.threshold)}, {"value", Number(gate.value)}, {"passed", gate.passed}});
    }
    return array;
}

/** @brief Reads one event into the journal; throws nlohmann or std exceptions on bad content. */
void ReadEvent(Json const& event, RunLog& log, bool first)
{
    std::string const kind = event.at("event").get<std::string>();
    if (first != (kind == "start"))
    {
        throw std::invalid_argument(first ? "the journal must begin with a start event" : "a second start event");
    }
    if (kind == "start")
    {
        if (event.at("schema") != RunLogSchemaVersion)
        {
            throw std::invalid_argument(std::string("expected schema \"") + RunLogSchemaVersion + "\"");
        }
        log.header.task = event.at("task").get<std::string>();
        for (Json const& channel : event.at("channels"))
        {
            log.header.channels.push_back({channel.at("name").get<std::string>(),
                channel.at("label").get<std::string>(), ReadNumber(channel.at("weight"))});
        }
        log.header.settings = ReadValues(event.at("settings"));
        return;
    }
    if (kind == "update")
    {
        UpdateRecord record;
        record.update = CountOf<std::uint64_t>(event.at("update"));
        record.elapsedSeconds = ReadNumber(event.at("elapsed_s"));
        record.ppo = ReadValues(event.at("ppo"));
        if (event.contains("timing")) record.timing = ReadValues(event.at("timing"));
        record.rewards.steps = CountOf<std::size_t>(event.at("steps"));
        record.rewards.episodes = CountOf<std::size_t>(event.at("episodes"));
        record.rewards.episodeReturnMean = ReadNumber(event.at("episode_return_mean"));
        Json const& rewards = event.at("rewards");
        for (RunChannel const& channel : log.header.channels)
        {
            Json const& entry = rewards.at(channel.name);
            ChannelSummary summary;
            summary.stepMean = ReadNumber(entry.at("step_mean"));
            summary.weightedStepMean = ReadNumber(entry.at("weighted_step_mean"));
            summary.episodeMean = ReadNumber(entry.at("episode_mean"));
            summary.cumulative = ReadNumber(entry.at("cumulative"));
            // Journals written before the reward analyzer have none of the following.
            auto const optional = [&entry](char const* key, double& value) {
                if (entry.contains(key)) value = ReadNumber(entry.at(key));
            };
            optional("step_variance", summary.stepVariance);
            optional("step_min", summary.stepMinimum);
            optional("step_max", summary.stepMaximum);
            optional("active_share", summary.activeShare);
            optional("abs_step_mean", summary.absoluteStepMean);
            optional("discounted_episode_mean", summary.discountedEpisodeMean);
            optional("return_correlation", summary.returnCorrelation);
            if (entry.contains("non_finite")) summary.nonFinite = CountOf<std::size_t>(entry.at("non_finite"));
            record.rewards.analyzed = record.rewards.analyzed && entry.contains("active_share");
            record.rewards.channels.push_back(summary);
        }
        if (event.contains("stage")) record.stage = event.at("stage").get<std::string>();
        if (event.contains("computers")) record.computers = event.at("computers").get<std::vector<std::string>>();
        if (event.contains("team")) record.team = std::make_shared<TeamReport>(ReadTeamReport(event.at("team")));
        log.updates.push_back(std::move(record));
        return;
    }
    if (kind == "weights")
    {
        WeightChange change;
        change.fromUpdate = CountOf<std::uint64_t>(event.at("from_update"));
        change.previous = ReadNumbers(event.at("previous"));
        change.weights = ReadNumbers(event.at("weights"));
        if (change.weights.size() != log.header.channels.size())
        {
            throw std::invalid_argument("one weight per reward channel is required");
        }
        log.weightChanges.push_back(std::move(change));
        return;
    }
    if (kind == "probes")
    {
        ProbeRecord record;
        record.update = CountOf<std::uint64_t>(event.at("update"));
        record.network = event.at("network").get<std::string>();
        for (Json const& entry : event.at("blocks"))
        {
            BlockProbe probe;
            probe.block = entry.at("block").get<std::string>();
            probe.type = entry.at("type").get<std::string>();
            probe.samples = CountOf<std::size_t>(entry.at("samples"));
            probe.mean = ReadNumber(entry.at("mean"));
            probe.deviation = ReadNumber(entry.at("std"));
            probe.minimum = ReadNumber(entry.at("min"));
            probe.maximum = ReadNumber(entry.at("max"));
            probe.deadShare = ReadNumber(entry.at("dead"));
            probe.saturatedShare = ReadNumber(entry.at("saturated"));
            probe.hasGradient = entry.contains("gradient_norm");
            probe.gradientNorm = probe.hasGradient ? ReadNumber(entry.at("gradient_norm")) : 0.0;
            record.blocks.push_back(std::move(probe));
        }
        log.probes.push_back(std::move(record));
        return;
    }
    if (kind == "evaluation")
    {
        EvaluationRecord record;
        record.update = CountOf<std::uint64_t>(event.at("update"));
        record.suite = event.at("suite").get<std::string>();
        record.episodes = CountOf<std::size_t>(event.at("episodes"));
        record.passed = event.at("passed").get<bool>();
        record.promoted = event.at("promoted").get<bool>();
        record.goalReached = event.value("goal_reached", record.passed);
        record.metrics = ReadValues(event.at("metrics"));
        record.gates = ReadConditions(event.at("gates"));
        record.goal = ReadConditions(event.value("goal", Json::array()));
        log.evaluations.push_back(std::move(record));
        return;
    }
    throw std::invalid_argument("unknown event '" + kind + "'");
}

/** @brief Whether an event says something of the updates up to `update`: a resume from there keeps it. */
bool KeptByResume(Json const& event, std::uint64_t update)
{
    std::string const kind = event.at("event").get<std::string>();
    if (kind == "start") return true;
    if (kind == "weights") return CountOf<std::uint64_t>(event.at("from_update")) <= update + 1;
    return CountOf<std::uint64_t>(event.at("update")) <= update;
}

/**
 * @brief Reads the complete lines of a journal.
 * @param kept Receives, when it is not null, the lines a resume from update `resumed` keeps.
 * @throws schema::SchemaError naming the line that cannot be read.
 */
RunLog ParseEvents(std::string_view text, std::string_view sourceName, std::uint64_t resumed, std::string* kept)
{
    RunLog log;
    std::size_t position = 0;
    std::size_t lineNumber = 0;
    while (position < text.size())
    {
        std::size_t const end = text.find('\n', position);
        ++lineNumber;
        if (end == std::string_view::npos)
        {
            break; // The run is still writing this event.
        }
        std::string_view const line = text.substr(position, end - position);
        position = end + 1;
        if (line.empty())
        {
            continue;
        }
        try
        {
            Json const event = Json::parse(line);
            ReadEvent(event, log, lineNumber == 1);
            if (kept != nullptr && KeptByResume(event, resumed)) kept->append(line).push_back('\n');
        }
        catch (std::exception const& error)
        {
            throw schema::SchemaError(std::string(sourceName), "line " + std::to_string(lineNumber), error.what());
        }
    }
    if (lineNumber == 0 || log.header.task.empty())
    {
        throw schema::SchemaError(std::string(sourceName), "", "empty journal (no start event yet)");
    }
    return log;
}

/** @brief The bytes of the journal; nothing when there is none. */
std::optional<std::string> ReadJournal(std::filesystem::path const& path)
{
    std::ifstream file(path, std::ios::binary);
    if (!file) return std::nullopt;
    std::stringstream content;
    content << file.rdbuf();
    return content.str();
}

/** @brief Renames a journal that a resume cannot continue to the first free `<name>.kept-<n><extension>`. */
std::filesystem::path KeepAside(std::filesystem::path const& path)
{
    for (std::size_t number = 1;; ++number)
    {
        std::filesystem::path kept = path;
        kept.replace_extension(".kept-" + std::to_string(number));
        kept += path.extension();
        if (std::filesystem::exists(std::filesystem::symlink_status(kept))) continue;
        artifacts::RenameWhileHeld(path, kept);
        return kept;
    }
}

} // namespace

NamedValues PpoMetrics(core::UpdateStatistics const& statistics)
{
    return {{"policy_loss", statistics.policyLoss}, {"value_loss", statistics.valueLoss},
        {"entropy", statistics.entropy}, {"approx_kl", statistics.approximateKl},
        {"clip_fraction", statistics.clipFraction}, {"explained_variance", statistics.explainedVariance},
        {"actor_kl_skips", static_cast<double>(statistics.actorKlSkips)},
        {"actor_gradient_norm", statistics.actorGradientNorm},
        {"critic_gradient_norm", statistics.criticGradientNorm},
        {"effective_actor_learning_rate", statistics.actorLearningRate},
        {"effective_critic_learning_rate", statistics.criticLearningRate},
        {"effective_entropy_coefficient", statistics.entropyCoefficient},
        {"value_clip_fraction", statistics.valueClipFraction}, {"value_mean", statistics.valueMean},
        {"value_deviation", statistics.valueDeviation}, {"normalization_kl", statistics.normalizationKl}};
}

NamedValues PpoMetrics(TeamUpdateStatistics const& statistics)
{
    return {{"policy_loss", statistics.policyLoss}, {"value_loss", statistics.valueLoss},
        {"entropy", statistics.entropy}, {"approx_kl", statistics.approximateKl},
        {"clip_fraction", statistics.clipFraction}, {"explained_variance", statistics.explainedVariance},
        {"advantage_abs_mean", statistics.advantageAbsMean}, {"action_std_mean", statistics.actionStdMean},
        {"actor_kl_skips", static_cast<double>(statistics.actorKlSkips)},
        {"learnable_rows", static_cast<double>(statistics.learnableRows)},
        {"critic_rows", static_cast<double>(statistics.criticRows)},
        {"effective_entropy_coefficient", statistics.entropyCoefficient},
        {"value_clip_fraction", statistics.valueClipFraction}, {"value_mean", statistics.valueMean},
        {"value_deviation", statistics.valueDeviation}, {"normalization_kl", statistics.normalizationKl}};
}

NamedValues DqnMetrics(core::UpdateStatistics const& statistics)
{
    return {{"value_loss", statistics.valueLoss}, {"explained_variance", statistics.explainedVariance},
        {"actor_gradient_norm", statistics.actorGradientNorm},
        {"effective_actor_learning_rate", statistics.actorLearningRate}, {"action_value_mean", statistics.valueMean},
        {"exploration", statistics.entropyCoefficient}};
}

NamedValues SacMetrics(core::UpdateStatistics const& statistics)
{
    return {{"critic_loss", statistics.valueLoss}, {"actor_loss", statistics.policyLoss},
        {"entropy", statistics.entropy}, {"temperature", statistics.entropyCoefficient},
        {"explained_variance", statistics.explainedVariance}, {"actor_gradient_norm", statistics.actorGradientNorm},
        {"critic_gradient_norm", statistics.criticGradientNorm},
        {"effective_actor_learning_rate", statistics.actorLearningRate},
        {"effective_critic_learning_rate", statistics.criticLearningRate}, {"action_value_mean", statistics.valueMean}};
}

NamedValues ImitationMetrics(core::UpdateStatistics const& statistics)
{
    NamedValues metrics{{"imitation_loss", statistics.policyLoss}, {"agreement", statistics.explainedVariance},
        {"actor_gradient_norm", statistics.actorGradientNorm}, {"effective_actor_learning_rate", statistics.actorLearningRate}};
    // Not a number: no episode was kept aside, so there is nothing to say of unseen ones.
    if (!std::isnan(statistics.valueLoss)) metrics.insert(metrics.begin() + 1, {"validation_loss", statistics.valueLoss});
    return metrics;
}

NamedValues UpdateMetrics(schema::TrainingPlan const& plan, core::UpdateStatistics const& statistics)
{
    if (plan.Imitates()) return ImitationMetrics(statistics);
    return plan.Dqn() ? DqnMetrics(statistics) : plan.Sac() ? SacMetrics(statistics) : PpoMetrics(statistics);
}

NamedValues OptimizerMetrics(double actorGradientNorm, double criticGradientNorm, double actorLearningRate,
    double criticLearningRate)
{
    return {{"actor_gradient_norm", actorGradientNorm}, {"critic_gradient_norm", criticGradientNorm},
        {"effective_actor_learning_rate", actorLearningRate},
        {"effective_critic_learning_rate", criticLearningRate}};
}

NamedValues PpoSettingsValues(core::PpoSettings const& settings)
{
    return {{"gamma", settings.gamma}, {"lambda", settings.lambda}, {"clip", settings.clip},
        {"actor_learning_rate", settings.actorLearningRate}, {"critic_learning_rate", settings.criticLearningRate},
        {"entropy_coefficient", settings.entropyCoefficient}, {"value_coefficient", settings.valueCoefficient},
        {"max_gradient_norm", settings.maxGradientNorm},
        {"epochs", static_cast<double>(settings.epochs)},
        {"minibatch", static_cast<double>(settings.minibatch)}, {"initial_log_std", settings.initialLogStd},
        {"minimum_log_std", settings.minimumLogStd}, {"maximum_log_std", settings.maximumLogStd},
        {"target_kl", settings.targetKl},
        {"seed", static_cast<double>(settings.seed)},
        {"learning_rate_schedule", static_cast<double>(settings.learningRateSchedule)},
        {"minimum_actor_learning_rate", settings.minimumActorLearningRate},
        {"maximum_actor_learning_rate", settings.maximumActorLearningRate},
        {"entropy_schedule", static_cast<double>(settings.entropySchedule)},
        {"final_entropy_coefficient", settings.finalEntropyCoefficient},
        {"entropy_schedule_updates", static_cast<double>(settings.entropyScheduleUpdates)},
        {"value_normalization", static_cast<double>(settings.valueNormalization)},
        {"value_clip", settings.valueClip}};
}

NamedValues SettingsValues(schema::TrainingPlan const& plan)
{
    schema::Improvement const& improvement = plan.improvement;
    if (improvement.Asked())
    {
        schema::TrainingPlan alone = plan;
        alone.improvement = schema::Improvement{};
        NamedValues values = SettingsValues(alone);
        values.emplace_back("improve_policy", improvement.policy.empty() ? 0.0 : 1.0);
        values.emplace_back("improve_demonstrations", improvement.demonstrations ? 1.0 : 0.0);
        values.emplace_back("improve_deviation", improvement.deviation);
        values.emplace_back("improve_critic_updates", static_cast<double>(improvement.criticUpdates));
        return values;
    }
    NamedValues values;
    if (plan.Sac())
    {
        for (std::size_t index = 0; index < core::SacParameterCount; ++index)
        {
            auto const parameter = static_cast<core::SacParameter>(index);
            // As for PPO, the runner writes the number of environments when there are several.
            if (parameter == core::SacParameter::Environments) continue;
            values.emplace_back(core::SacParameterSpecs[index].name, plan.sac[parameter]);
        }
        return values;
    }
    if (plan.Imitates())
    {
        for (std::size_t index = 0; index < core::ImitationParameterCount; ++index)
        {
            values.emplace_back(core::ImitationParameterSpecs[index].name,
                plan.imitation[static_cast<core::ImitationParameter>(index)]);
        }
        return values;
    }
    if (!plan.Dqn()) return PpoSettingsValues(plan.Settings());
    for (std::size_t index = 0; index < core::DqnParameterCount; ++index)
    {
        // As for PPO, the runner writes the number of environments when there are several.
        auto const parameter = static_cast<core::DqnParameter>(index);
        if (parameter == core::DqnParameter::Environments) continue;
        // Added after 2.2: a training that does not use it keeps the journal it had.
        if (parameter == core::DqnParameter::Loss && plan.dqn.Loss() == core::DqnLoss::Huber) continue;
        values.emplace_back(core::DqnParameterSpecs[index].name, plan.dqn[parameter]);
    }
    return values;
}

NamedValues PpoSettingsValues(TeamPpoSettings const& settings)
{
    return {{"gamma", settings.gamma}, {"lambda", settings.lambda}, {"clip", settings.clip},
        {"entropy_coefficient", settings.entropyCoefficient}, {"epochs", static_cast<double>(settings.epochs)},
        {"minibatch", static_cast<double>(settings.minibatch)},
        {"entropy_schedule", static_cast<double>(settings.entropySchedule)},
        {"final_entropy_coefficient", settings.finalEntropyCoefficient},
        {"entropy_schedule_updates", static_cast<double>(settings.entropyScheduleUpdates)},
        {"value_normalization", static_cast<double>(settings.valueNormalization)},
        {"value_clip", settings.valueClip}};
}

RunLogWriter::RunLogWriter(std::filesystem::path path, RunHeader const& header) : path_(std::move(path))
{
    if (!std::ofstream(path_, std::ios::binary | std::ios::trunc))
    {
        throw std::runtime_error("PPOKit run journal: cannot write " + path_.string());
    }
    Json channels = Json::array();
    for (RunChannel const& channel : header.channels)
    {
        channels.push_back(Json{{"name", channel.name}, {"label", channel.label}, {"weight", Number(channel.weight)}});
    }
    Json event = Json::object();
    event["schema"] = RunLogSchemaVersion;
    event["event"] = "start";
    event["task"] = header.task;
    event["channels"] = std::move(channels);
    event["settings"] = Values(header.settings);
    WriteLine(event.dump());
    channelNames_.reserve(header.channels.size());
    for (RunChannel const& channel : header.channels)
    {
        channelNames_.push_back(channel.name);
    }
}

RunLogWriter::RunLogWriter(std::filesystem::path path, std::vector<std::string> channelNames)
    : path_(std::move(path)), channelNames_(std::move(channelNames))
{
    if (!std::ofstream(path_, std::ios::binary | std::ios::app))
    {
        throw std::runtime_error("PPOKit run journal: cannot append to " + path_.string());
    }
}

namespace {

bool SameChannels(RunHeader const& a, RunHeader const& b)
{
    if (a.task != b.task || a.channels.size() != b.channels.size())
    {
        return false;
    }
    for (std::size_t channel = 0; channel < a.channels.size(); ++channel)
    {
        if (a.channels[channel].name != b.channels[channel].name)
        {
            return false;
        }
    }
    return true;
}

/** @brief Weights in force after update `update` of a journal. */
std::vector<double> WeightsAfter(RunLog const& log, std::uint64_t update)
{
    std::vector<double> weights;
    for (RunChannel const& channel : log.header.channels)
    {
        weights.push_back(channel.weight);
    }
    for (WeightChange const& change : log.weightChanges)
    {
        if (change.fromUpdate <= update + 1)
        {
            weights = change.weights;
        }
    }
    return weights;
}

/** @brief The header setting that says how many environments collect the updates that follow. */
constexpr char const* EnvironmentsSetting = "environments";

/**
 * @brief The kept history, its header saying how many environments the resumed run steps.
 * @details The other settings of the header stay those of the run that started the journal.
 * A header without the setting is a run of one environment, and stays without it for one.
 */
std::string WithEnvironmentsOf(RunHeader const& header, std::string history)
{
    std::size_t const end = history.find('\n');
    if (end == std::string::npos)
    {
        return history;
    }
    Json start = Json::parse(history.substr(0, end));
    Json& settings = start.at("settings");
    Json resumed;
    for (auto const& [name, value] : header.settings)
    {
        if (name == EnvironmentsSetting) resumed = Number(value);
    }
    Json const kept = settings.contains(EnvironmentsSetting) ? settings.at(EnvironmentsSetting) : Json();
    if (kept == resumed)
    {
        return history;
    }
    if (resumed.is_null()) settings.erase(EnvironmentsSetting);
    else settings[EnvironmentsSetting] = resumed;
    return start.dump() + history.substr(end);
}

} // namespace

RunLogWriter RunLogWriter::Resume(std::filesystem::path path, RunHeader const& header, std::uint64_t resumedUpdates,
    RewardLedger* ledger)
{
    std::optional<RunLog> previous;
    std::optional<std::string> const content = ReadJournal(path);
    // Never erase what could not be read: the caller stops before anything is written.
    if (!content && std::filesystem::exists(path))
        throw std::runtime_error("cannot read the run journal " + path.string() + ": check its access rights, or rename it");
    std::string const text = content.value_or(std::string());
    std::string history;
    std::string obstacle;
    try
    {
        previous = ParseEvents(text, path.filename().string(), resumedUpdates, &history);
        if (!SameChannels(previous->header, header)) obstacle = "it is of another task or of other reward channels";
    }
    catch (std::exception const& error)
    {
        obstacle = error.what();
    }
    bool const sameHistory = previous && obstacle.empty();
    if (ledger && resumedUpdates != 0)
    {
        RewardSummary const* checkpoint = nullptr;
        if (sameHistory)
        {
            for (auto const& update : previous->updates)
                if (update.update == resumedUpdates) checkpoint = &update.rewards;
        }
        ledger->RestoreCumulative(checkpoint);
    }
    if (!sameHistory)
    {
        // A journal without one complete event (a run killed at its first write) holds nothing to keep.
        std::optional<KeptJournal> kept;
        if (text.find('\n') != std::string::npos) kept = KeptJournal{KeepAside(path), obstacle};
        RunLogWriter writer(std::move(path), header);
        writer.kept_ = std::move(kept);
        return writer;
    }
    history = WithEnvironmentsOf(header, std::move(history));
    // Rewritten only when something is dropped or the environments changed: Windows cannot
    // replace a file another process (or a session not yet closed) has open.
    if (history != text)
    {
        artifacts::WriteFileAtomically(
            path, [&history](std::ostream& out) { out << history; }, artifacts::AtomicWriteOptions::Binary(),
            "PPOKit run journal");
    }
    std::vector<std::string> names;
    std::vector<double> weights;
    for (RunChannel const& channel : header.channels)
    {
        names.push_back(channel.name);
        weights.push_back(channel.weight);
    }
    RunLogWriter writer(std::move(path), std::move(names));
    for (UpdateRecord const& update : previous->updates)
    {
        if (update.update <= resumedUpdates && std::isfinite(update.elapsedSeconds))
        {
            writer.elapsedOffset_ = update.elapsedSeconds;
        }
    }
    std::vector<double> const inForce = WeightsAfter(*previous, resumedUpdates);
    if (inForce != weights)
    {
        writer.WriteWeights({resumedUpdates + 1, inForce, weights});
    }
    return writer;
}

void RunLogWriter::WriteUpdate(UpdateRecord const& record)
{
    if (record.rewards.channels.size() != channelNames_.size())
    {
        throw std::invalid_argument("PPOKit run journal: one reward summary per channel is required");
    }
    Json rewards = Json::object();
    for (std::size_t channel = 0; channel < channelNames_.size(); ++channel)
    {
        ChannelSummary const& summary = record.rewards.channels[channel];
        rewards[channelNames_[channel]] = Json{{"step_mean", Number(summary.stepMean)},
            {"weighted_step_mean", Number(summary.weightedStepMean)}, {"episode_mean", Number(summary.episodeMean)},
            {"cumulative", Number(summary.cumulative)}, {"step_variance", Number(summary.stepVariance)},
            {"step_min", Number(summary.stepMinimum)}, {"step_max", Number(summary.stepMaximum)},
            {"active_share", Number(summary.activeShare)}, {"abs_step_mean", Number(summary.absoluteStepMean)},
            {"non_finite", summary.nonFinite}, {"discounted_episode_mean", Number(summary.discountedEpisodeMean)},
            {"return_correlation", Number(summary.returnCorrelation)}};
    }
    Json event = Json::object();
    event["event"] = "update";
    event["update"] = record.update;
    event["elapsed_s"] = Number(elapsedOffset_ + record.elapsedSeconds);
    event["steps"] = record.rewards.steps;
    event["episodes"] = record.rewards.episodes;
    event["episode_return_mean"] = Number(record.rewards.episodeReturnMean);
    event["ppo"] = Values(record.ppo);
    event["rewards"] = std::move(rewards);
    if (!record.timing.empty()) event["timing"] = Values(record.timing);
    if (!record.stage.empty()) event["stage"] = record.stage;
    if (record.team) event["team"] = TeamReportJson(*record.team);
    if (!record.computers.empty()) event["computers"] = record.computers;
    WriteLine(event.dump());
}

void RunLogWriter::WriteProbes(ProbeRecord const& record)
{
    Json blocks = Json::array();
    for (BlockProbe const& probe : record.blocks)
    {
        Json entry = Json{{"block", probe.block}, {"type", probe.type}, {"samples", probe.samples},
            {"mean", Number(probe.mean)}, {"std", Number(probe.deviation)}, {"min", Number(probe.minimum)},
            {"max", Number(probe.maximum)}, {"dead", Number(probe.deadShare)},
            {"saturated", Number(probe.saturatedShare)}};
        if (probe.hasGradient)
        {
            entry["gradient_norm"] = Number(probe.gradientNorm);
        }
        blocks.push_back(std::move(entry));
    }
    Json event = Json::object();
    event["event"] = "probes";
    event["update"] = record.update;
    event["network"] = record.network;
    event["blocks"] = std::move(blocks);
    WriteLine(event.dump());
}

void RunLogWriter::WriteEvaluation(EvaluationRecord const& record)
{
    Json event = Json::object();
    event["event"] = "evaluation";
    event["update"] = record.update;
    event["suite"] = record.suite;
    event["episodes"] = record.episodes;
    event["passed"] = record.passed;
    event["promoted"] = record.promoted;
    event["goal_reached"] = record.goalReached;
    event["metrics"] = Values(record.metrics);
    event["gates"] = Conditions(record.gates);
    event["goal"] = Conditions(record.goal);
    WriteLine(event.dump());
}

void RunLogWriter::WriteWeights(WeightChange const& change)
{
    Json event = Json::object();
    event["event"] = "weights";
    event["from_update"] = change.fromUpdate;
    event["previous"] = Numbers(change.previous);
    event["weights"] = Numbers(change.weights);
    WriteLine(event.dump());
}

void RunLogWriter::WriteLine(std::string const& line)
{
    // One write per event, and the file is closed between events: a reader never sees
    // half an event as complete, and nothing holds the file open while training runs.
    std::ofstream stream(path_, std::ios::binary | std::ios::app);
    stream << line << '\n';
    stream.close();
    if (!stream)
    {
        throw std::runtime_error("PPOKit run journal: write failed on " + path_.string());
    }
}

RunLog ParseRunLog(std::string_view text, std::string_view sourceName)
{
    return ParseEvents(text, sourceName, 0, nullptr);
}

void AppendRunLogLine(RunLog& log, std::string_view line)
{
    Json const event = Json::parse(line);
    if (event.value("event", std::string()) == "start")
    {
        RunLog restarted;
        ReadEvent(event, restarted, true);
        log = std::move(restarted);
        return;
    }
    RunLog next = log;
    ReadEvent(event, next, log.header.task.empty());
    log = std::move(next);
}

RunLog LoadRunLog(std::filesystem::path const& path)
{
    std::optional<std::string> const text = ReadJournal(path);
    if (!text)
    {
        throw schema::SchemaError(path.filename().string(), "", "cannot open the journal");
    }
    return ParseRunLog(*text, path.filename().string());
}

} // namespace ppokit::runtime
