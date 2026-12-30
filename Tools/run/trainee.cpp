// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#include "trainee.hpp"

#include "ppokit/network/network_library.hpp"
#include "ppokit/runtime/team_diagnostics.hpp"
#include <algorithm>
#include <optional>
#include <stdexcept>
#include <utility>

namespace ppokit::tools {
namespace {

namespace fs = std::filesystem;

/** @brief A single agent's update, in the journal's names. */
runtime::NamedValues Metrics(PpokitUpdateStatistics const& statistics, schema::TrainingPlan const& plan)
{
    core::UpdateStatistics converted;
    converted.updates = statistics.updates;
    converted.policyLoss = statistics.policyLoss;
    converted.valueLoss = statistics.valueLoss;
    converted.entropy = statistics.entropy;
    converted.approximateKl = statistics.approximateKl;
    converted.clipFraction = statistics.clipFraction;
    converted.explainedVariance = statistics.explainedVariance;
    converted.actorKlSkips = static_cast<std::size_t>(statistics.actorKlSkips);
    converted.actorGradientNorm = statistics.actorGradientNorm;
    converted.criticGradientNorm = statistics.criticGradientNorm;
    converted.actorLearningRate = statistics.actorLearningRate;
    converted.criticLearningRate = statistics.criticLearningRate;
    converted.entropyCoefficient = statistics.entropyCoefficient;
    converted.valueClipFraction = statistics.valueClipFraction;
    converted.valueMean = statistics.valueMean;
    converted.valueDeviation = statistics.valueDeviation;
    converted.normalizationKl = statistics.normalizationKl;
    return runtime::UpdateMetrics(plan, converted);
}

/** @brief A team learner's update, in the journal's names (those of an in-process team learner). */
runtime::NamedValues TeamMetrics(PpokitUpdateStatistics const& statistics)
{
    runtime::TeamUpdateStatistics converted;
    converted.update = statistics.updates;
    converted.policyLoss = static_cast<float>(statistics.policyLoss);
    converted.valueLoss = static_cast<float>(statistics.valueLoss);
    converted.entropy = static_cast<float>(statistics.entropy);
    converted.approximateKl = static_cast<float>(statistics.approximateKl);
    converted.clipFraction = static_cast<float>(statistics.clipFraction);
    converted.explainedVariance = static_cast<float>(statistics.explainedVariance);
    converted.actorKlSkips = static_cast<std::size_t>(statistics.actorKlSkips);
    converted.advantageAbsMean = static_cast<float>(statistics.advantageAbsMean);
    converted.actionStdMean = static_cast<float>(statistics.actionStdMean);
    converted.learnableRows = static_cast<std::size_t>(statistics.learnableRows);
    converted.criticRows = static_cast<std::size_t>(statistics.criticRows);
    converted.entropyCoefficient = static_cast<float>(statistics.entropyCoefficient);
    converted.valueClipFraction = static_cast<float>(statistics.valueClipFraction);
    converted.valueMean = static_cast<float>(statistics.valueMean);
    converted.valueDeviation = static_cast<float>(statistics.valueDeviation);
    converted.normalizationKl = static_cast<float>(statistics.normalizationKl);
    runtime::NamedValues metrics = runtime::PpoMetrics(converted);
    runtime::NamedValues const optimizer = runtime::OptimizerMetrics(statistics.actorGradientNorm,
        statistics.criticGradientNorm, statistics.actorLearningRate, statistics.criticLearningRate);
    metrics.insert(metrics.end(), optimizer.begin(), optimizer.end());
    return metrics;
}

/** @brief A team learner's settings, in the journal's names. */
runtime::NamedValues TeamSettingsValues(PpokitTeamSettings const& settings)
{
    runtime::TeamPpoSettings converted;
    converted.gamma = static_cast<float>(settings.gamma);
    converted.lambda = static_cast<float>(settings.lambda);
    converted.clip = static_cast<float>(settings.clip);
    converted.entropyCoefficient = static_cast<float>(settings.entropyCoefficient);
    converted.epochs = settings.epochs;
    converted.minibatch = settings.minibatch;
    converted.entropySchedule = static_cast<core::EntropySchedule>(settings.entropySchedule);
    converted.valueNormalization = static_cast<core::ValueNormalization>(settings.valueNormalization);
    converted.finalEntropyCoefficient = static_cast<float>(settings.finalEntropyCoefficient);
    converted.entropyScheduleUpdates = static_cast<std::size_t>(settings.entropyScheduleUpdates);
    converted.valueClip = static_cast<float>(settings.valueClip);
    runtime::NamedValues values = runtime::PpoSettingsValues(converted);
    // The actor rate schedule belongs to the team learner, not to the hosted trainer.
    values.emplace_back("learning_rate_schedule", static_cast<double>(settings.learningRateSchedule));
    values.emplace_back("minimum_actor_learning_rate", settings.minimumActorLearningRate);
    values.emplace_back("maximum_actor_learning_rate", settings.maximumActorLearningRate);
    return values;
}

/** @brief Probes of an update grouped by network, as `probes` events (actor first). */
std::vector<runtime::ProbeRecord> ProbeRecords(std::uint64_t update, std::vector<PpokitBlockProbe> const& probes)
{
    std::vector<runtime::ProbeRecord> records;
    for (PpokitBlockProbe const& probe : probes)
    {
        if (records.empty() || records.back().network != probe.network)
        {
            records.push_back({update, probe.network, {}});
        }
        runtime::BlockProbe block;
        block.block = probe.block;
        block.type = probe.type;
        block.samples = static_cast<std::size_t>(probe.samples);
        block.mean = probe.mean;
        block.deviation = probe.deviation;
        block.minimum = probe.minimum;
        block.maximum = probe.maximum;
        block.deadShare = probe.deadShare;
        block.saturatedShare = probe.saturatedShare;
        block.hasGradient = probe.hasGradient != 0;
        block.gradientNorm = probe.gradientNorm;
        records.back().blocks.push_back(std::move(block));
    }
    return records;
}

class SingleTrainee final : public Trainee
{
public:
    SingleTrainee(RunSetupNetwork const& network, fs::path const& project, std::uint32_t probeEvery,
        schema::TrainingPlan const& plan)
        : learner_(network, project), probeEvery_(probeEvery), plan_(plan),
          undoesFailedUpdates_(network::UndoesFailedUpdates(network->Info().backend)),
          logProbabilities_(learner_.Environments()), values_(learner_.Environments()),
          nextValues_(learner_.Environments()), observations_(learner_.Environments()),
          actions_(learner_.Environments()), valued_(learner_.Environments())
    {
        if (probeEvery_ != 0) learner_.SetProbeInterval(probeEvery_);
    }

    std::size_t Environments() const override { return values_.size(); }

    /**
     * @brief Every environment's decision from one call: the learner runs its networks once
     *        over all of them and draws the actions in environment order, which gives what
     *        deciding for each in turn gives, bit for bit (network_abi.h). A library without
     *        ppokit_learner_decide_all sees what it always saw: Decide for each environment in turn.
     */
    void Decide(TrainingEnvironments& environments) override
    {
        // The buffers of an environment swap at each step: their addresses are read again.
        for (std::size_t index = 0; index < values_.size(); ++index)
        {
            StepSignals& signals = environments.At(index).signals;
            observations_[index] = signals.current.data();
            actions_[index] = signals.action.data();
        }
        learner_.DecideAll(observations_.data(), actions_.data(), logProbabilities_.data(), values_.data());
    }

    /**
     * @brief Stores each environment's transition as the in-process collector does.
     * @details A library that values several observations in one call (Learner::ValuesAtOnce)
     * is asked once; another sees the calls it always saw, environment after environment.
     */
    void Record(TrainingEnvironments& environments) override
    {
        if (learner_.ValuesAtOnce())
        {
            RecordValuedAtOnce(environments);
        }
        else
        {
            RecordInTurn(environments);
        }
    }
    /**
     * @brief Between two rollouts a single agent's learner holds no step of the episode; only
     *        networks with a memory (a gru block) have something to forget.
     */
    void RestartEpisode() override { learner_.RestartEpisode(); }
    bool Ready() const override { return learner_.Full(); }
    PpokitUpdateStatistics Update() override { return learner_.Update(); }
    void Save(fs::path const& training, fs::path const& policy) override { learner_.Save(training, policy); }
    bool UndoesFailedUpdates() const override { return undoesFailedUpdates_; }
    void Load(fs::path const& trainingFile) override { learner_.Load(trainingFile); }
    std::uint64_t Updates() const override { return learner_.Updates(); }
    runtime::NamedValues SettingsValues(schema::TrainingPlan const& plan) const override
    {
        return runtime::SettingsValues(plan);
    }
    runtime::NamedValues UpdateMetrics(PpokitUpdateStatistics const& statistics) const override
    {
        return Metrics(statistics, plan_);
    }
    std::vector<runtime::ProbeRecord> UpdateProbes(std::uint64_t update) const override
    {
        if (probeEvery_ == 0 || update % probeEvery_ != 0) return {};
        return ProbeRecords(update, learner_.Probes());
    }
    bool SetUpdateThreads(std::size_t threads) override { return learner_.SetUpdateThreads(threads); }
    std::string_view Snapshot(std::size_t first, std::size_t count) override { return learner_.Snapshot(first, count); }
    void Merge(std::vector<std::string_view> const& segments) override { learner_.Merge(segments); }

private:
    /** @brief The transition of environment `index`'s step, but for its next value. */
    PpokitTransition TransitionOf(TrainedEnvironment const& entry, std::size_t index) const noexcept
    {
        StepSignals const& signals = entry.signals;
        PpokitTransition transition{};
        transition.observation = signals.current.data();
        transition.action = signals.action.data();
        transition.logProbability = logProbabilities_[index];
        transition.value = values_[index];
        transition.reward = signals.rewards[0];
        transition.end = static_cast<std::uint32_t>(entry.end);
        return transition;
    }

    /**
     * @brief For each environment in turn, environment 0 first: Value of the step it is
     *        bootstrapped on (a step that did not terminate), then Append.
     * @details The calls, and their order, of the libraries written before ValueAll: a
     * library that keeps a state between them sees what it always saw.
     */
    void RecordInTurn(TrainingEnvironments& environments)
    {
        for (std::size_t index = 0; index < values_.size(); ++index)
        {
            TrainedEnvironment const& entry = environments.At(index);
            auto const environment = static_cast<std::uint32_t>(index);
            PpokitTransition transition = TransitionOf(entry, index);
            if (entry.end != runtime::StepEnd::Terminated)
            {
                transition.nextValue = learner_.Value(entry.signals.observation.data(), environment);
            }
            learner_.Append(transition, environment);
        }
    }

    /** @brief One ValueAll for every step that did not terminate, then Append for each environment in turn. */
    void RecordValuedAtOnce(TrainingEnvironments& environments)
    {
        std::size_t bootstrapped = 0;
        for (std::size_t index = 0; index < values_.size(); ++index)
        {
            TrainedEnvironment const& entry = environments.At(index);
            if (entry.end != runtime::StepEnd::Terminated)
            {
                valued_[bootstrapped] = static_cast<std::uint32_t>(index);
                observations_[bootstrapped] = entry.signals.observation.data();
                ++bootstrapped;
            }
        }
        learner_.ValueAll(valued_.data(), observations_.data(), nextValues_.data(), bootstrapped);
        bootstrapped = 0;
        for (std::size_t index = 0; index < values_.size(); ++index)
        {
            TrainedEnvironment const& entry = environments.At(index);
            PpokitTransition transition = TransitionOf(entry, index);
            if (entry.end != runtime::StepEnd::Terminated)
            {
                transition.nextValue = nextValues_[bootstrapped++];
            }
            learner_.Append(transition, static_cast<std::uint32_t>(index));
        }
    }

    network::Learner learner_;
    std::uint32_t const probeEvery_;
    /** @brief Names the metrics of its algorithm. */
    schema::TrainingPlan const plan_;
    /** @brief The backend undoes a failed update (network::UndoesFailedUpdates). */
    bool undoesFailedUpdates_ = false;
    /** @brief What the learner decided for each environment, kept until its step is recorded. */
    std::vector<double> logProbabilities_;
    std::vector<double> values_;
    /** @brief The values the steps being recorded are bootstrapped on, in the order of `valued_`. */
    std::vector<double> nextValues_;
    /** @brief One buffer per environment, as the learner takes them (network_abi.h). */
    std::vector<float const*> observations_;
    std::vector<float*> actions_;
    /** @brief The environments whose step being recorded did not terminate. */
    std::vector<std::uint32_t> valued_;
};

class TeamTrainee final : public Trainee
{
public:
    /**
     * @param network The team's network library.
     * @param project Folder of the project.
     * @param rolloutSteps training.json "rollout_steps": with the PPOKit graph backend, the
     *        steps of all environments together that fill a rollout (the step that fills it
     *        runs the update).
     */
    TeamTrainee(RunSetupNetwork const& network, fs::path const& project, std::size_t rolloutSteps,
        TraineeMeasures const& measures)
        : learner_(network, project), graphBackend_(network->Info().backend != nullptr
              && std::string(network->Info().backend) == PPOKIT_GRAPH_DYNAMIC_BACKEND),
          undoesFailedUpdates_(network::UndoesFailedUpdates(network->Info().backend)),
          stepsPerUpdate_(rolloutSteps / std::max<std::size_t>(learner_.Environments(), 1)),
          observations_(learner_.Environments()), available_(learner_.Environments()),
          actions_(learner_.Environments()), rewards_(learner_.Environments()), ends_(learner_.Environments())
    {
        if (measures.teamEvery)
            learner_.SetDiagnostics(measures.teamEvery, measures.teamRoles, measures.teamIdentities);
    }

    std::shared_ptr<runtime::TeamReport const> TeamSample() const override
    {
        auto const json = learner_.Diagnostics();
        if (json.empty()) throw std::runtime_error("Missing scheduled MAPPO diagnostic sample.");
        return std::make_shared<runtime::TeamReport>(runtime::DecodeTeamReport(json));
    }

    std::size_t Environments() const override { return ends_.size(); }

    void Decide(TrainingEnvironments& environments) override
    {
        // The buffers of an environment swap at each step: their addresses are read again.
        for (std::size_t index = 0; index < ends_.size(); ++index)
        {
            StepSignals& signals = environments.At(index).signals;
            observations_[index] = signals.current.data();
            available_[index] = signals.currentAvailable.data();
            actions_[index] = signals.action.data();
        }
        learner_.Act(observations_.data(), available_.data(), actions_.data(), false);
    }

    void Record(TrainingEnvironments& environments) override
    {
        for (std::size_t index = 0; index < ends_.size(); ++index)
        {
            TrainedEnvironment const& entry = environments.At(index);
            observations_[index] = entry.signals.observation.data();
            available_[index] = entry.signals.available.data();
            rewards_[index] = entry.signals.rewards.data();
            ends_[index] = static_cast<std::uint32_t>(entry.end);
        }
        try
        {
            updated_ = learner_.Observe(observations_.data(), available_.data(), rewards_.data(), ends_.data());
        }
        catch (std::exception const& failure)
        {
            // A native team learner says nothing of the state a failure leaves it in: the run ends on it.
            if (!undoesFailedUpdates_) throw;
            if (!FillsRollout()) throw std::runtime_error(RefusedStep(failure.what()));
            KeepFailure(failure.what());
        }
        observedSteps_ = updated_ ? 0 : observedSteps_ + 1;
    }
    void RestartEpisode() override { learner_.RestartEpisode(); }
    bool Ready() const override { return updated_; }
    /**
     * @brief The statistics of the update the learner made at its last step, or makes now of a merged rollout.
     * @throws std::runtime_error with the learner's message when that step failed (KeepFailure).
     */
    PpokitUpdateStatistics Update() override
    {
        updated_ = false;
        if (std::exchange(merged_, false)) learner_.Update();
        if (failure_) throw std::runtime_error(*failure_);
        return learner_.Statistics();
    }
    void Save(fs::path const& training, fs::path const& policy) override { learner_.Save(training, policy); }
    bool UndoesFailedUpdates() const override { return undoesFailedUpdates_; }
    void Load(fs::path const& trainingFile) override { learner_.Load(trainingFile); }
    std::uint64_t Updates() const override { return learner_.Updates(); }
    runtime::NamedValues SettingsValues(schema::TrainingPlan const& plan) const override
    {
        auto values = TeamSettingsValues(learner_.Settings());
        core::PpoSettings const settings = plan.Settings();
        if (graphBackend_)
        {
            // These graph optimizer and distribution settings come from training.json;
            // native team backends may instead own their settings independently.
            values.emplace_back("target_kl", settings.targetKl);
            values.emplace_back("max_gradient_norm", settings.maxGradientNorm);
            values.emplace_back("actor_learning_rate", settings.actorLearningRate);
            values.emplace_back("critic_learning_rate", settings.criticLearningRate);
            values.emplace_back("initial_log_std", settings.initialLogStd);
            values.emplace_back("minimum_log_std", settings.minimumLogStd);
            values.emplace_back("maximum_log_std", settings.maximumLogStd);
        }
        return values;
    }
    runtime::NamedValues UpdateMetrics(PpokitUpdateStatistics const& statistics) const override
    {
        return TeamMetrics(statistics);
    }
    std::vector<runtime::ProbeRecord> UpdateProbes(std::uint64_t update) const override
    {
        return ProbeRecords(update, learner_.Probes());
    }
    bool SetUpdateThreads(std::size_t threads) override { return learner_.SetUpdateThreads(threads); }
    std::string_view Snapshot(std::size_t first, std::size_t count) override { return learner_.Snapshot(first, count); }
    void Merge(std::vector<std::string_view> const& segments) override
    {
        learner_.Merge(segments);
        merged_ = true;
        updated_ = true;
    }

private:
    /**
     * @brief A team learner updates inside its last Record: a failure there is kept and
     *        thrown by Update, where the run handles an update its learner could not make
     *        (EndAfterFailedUpdate), as for a single agent.
     * @details The PPOKit team learner undid a failed update and then accepts to save the
     * state of the last completed one; after any other failure (a step it refused during the
     * rollout) it refuses the save, and the run ends without one, as it did.
     */
    void KeepFailure(std::string cause)
    {
        failure_ = std::move(cause);
        updated_ = true;
    }

    /**
     * @brief Whether the step being recorded is the one that fills the rollout, so the one
     *        that runs the update: a failure of any other step is a step the learner refused.
     * @details Without a known rollout length every failure is taken for the update's, as before.
     */
    bool FillsRollout() const noexcept { return stepsPerUpdate_ == 0 || observedSteps_ + 1 == stepsPerUpdate_; }

    /** @brief The message of a step the learner refused during a rollout: no update was made nor undone. */
    std::string RefusedStep(std::string const& cause) const
    {
        return "the team learner refused step " + std::to_string(observedSteps_ + 1) + " of the rollout of update "
            + std::to_string(learner_.Updates() + 1) + " (nothing of that rollout is saved): " + cause;
    }

    network::TeamLearner learner_;
    /** @brief The shared graph module: its settings come from training.json (SettingsValues). */
    bool graphBackend_ = false;
    /** @brief The backend undoes a failed update (network::UndoesFailedUpdates). */
    bool undoesFailedUpdates_ = false;
    /** @brief Steps recorded per update (Record calls), 0 when unknown; and those since the last update. */
    std::size_t stepsPerUpdate_ = 0;
    std::size_t observedSteps_ = 0;
    /** @brief What the learner reported when its last Record failed; reported by Update. */
    std::optional<std::string> failure_;
    /** @brief One buffer per environment, as the learner takes them (network_abi.h). */
    std::vector<float const*> observations_;
    std::vector<std::uint8_t const*> available_;
    std::vector<float*> actions_;
    std::vector<double const*> rewards_;
    std::vector<std::uint32_t> ends_;
    bool updated_ = false;
    /** @brief The rollout was played elsewhere (Merge): Update makes the update itself. */
    bool merged_ = false;
};

} // namespace

std::unique_ptr<Trainee> CreateTrainee(RunSetup const& setup, TraineeMeasures const& measures)
{
    RunSetupNetwork const& network = setup.network;
    fs::path const& project = setup.project.root;
    if (network->Info().agentCapacity > 1)
    {
        return std::make_unique<TeamTrainee>(network, project, setup.rolloutSteps, measures);
    }
    return std::make_unique<SingleTrainee>(network, project, measures.probeEvery, setup.plan);
}

} // namespace ppokit::tools
