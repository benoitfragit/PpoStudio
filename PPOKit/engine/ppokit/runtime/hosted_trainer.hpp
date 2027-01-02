// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Hosted MAPPO: the client's simulation drives the loop and calls PPOKit each step.
 * @details In the Owned mode PPOKit calls the task (Reset, Step). Here the client keeps its
 * own loop (an ECS, a renderer, synchronized agents) and calls the trainer:
 *
 * @code
 * trainer.ChooseActions(observations, critics, presence, actions); // whole team
 * // ... the simulation advances one step ...
 * bool const updated = trainer.Observe(nextCritics, rewards, ends);  // update when full
 * @endcode
 *
 * The trainer owns the rollout (TeamRollout) and the PPO algorithm: critic baselines on
 * the full rollout, per-agent GAE, advantage normalization over the available agents,
 * then epochs of shuffled minibatches; each trains the actor on its available rows (mean
 * over them) and the critic on all its member rows, with one optimizer step per network.
 * Rows of agents absent from the episode (AgentPresence::Absent) are skipped. The
 * centralized critic input is the client's: it may see the whole team.
 *
 * The networks stay the client's too, behind the Models interface (rl_tools, PPOKit
 * graphs...). Models must provide, for float rows of the sizes they declare:
 *
 * @code
 * std::size_t ObservationSize() const, CriticSize() const, ActionSize() const;
 * float LogStd(std::size_t component) const;                      // of each Gaussian component
 * void ActorMeans(float const* const* observations, std::size_t rows, float* outputs);
 * void CriticValues(float const* const* inputs, std::size_t rows, float* values); // a value depends on its row alone
 * // Training: forward rows (null rows are padding), then backward and one optimizer step.
 * void ActorForward(float const* const* observations, std::size_t rows, float* outputs);
 * void ActorBackwardAndStep(float const* outputGradients, float const* logStdGradients);
 * void CriticForward(float const* const* inputs, std::size_t rows, float* values);
 * void CriticBackwardAndStep(float const* valueGradients);
 * @endcode
 *
 * Optional stabilizations of the settings (off by default, the update is then the historical
 * one): value normalization and value clipping of the critic (core::ValueNormalizer: the
 * baselines are read in the environment's scale, the critic learns in its normalized scale)
 * and an entropy schedule (core::ScheduledEntropyCoefficient), shared with the single-agent
 * learner. The actor learning rate belongs to the models: their owner adapts it.
 *
 * Models may also provide `void BeginUpdate()` and `void RollbackUpdate() noexcept`
 * (TeamGraphModels does): the trainer then calls the first before an update and the second
 * when the update throws, so that a failed update changes no weight (see Observe).
 *
 * The actions follow a heads::ActionDistribution (Gaussian, Bernoulli and categorical
 * components): the trainer samples, scores and differentiates through it and holds no
 * formula of any family. By default every action is Gaussian and an actor row is one mean
 * per action, as the historical trainers. With other heads (the constructor's `heads`) an
 * actor row holds OutputSize() values: the Gaussian means, then the Bernoulli logits, then
 * the categorical logits.
 *
 * Actors with a memory (a recurrent block): Models that also provide
 *
 * @code
 * // Rows in time order: a row with a state starts from it, a row with a null state
 * // continues the row before it; padding (null observations) comes last.
 * void ActorForwardSequences(float const* const* observations, float const* const* states,
 *     std::size_t rows, float* outputs);
 * @endcode
 *
 * may be trained on sequences (UseActorSequences): an update then cuts the steps of each agent
 * into sequences of consecutive steps, shuffles the sequences and makes each minibatch of whole
 * sequences, so that the gradient of the actor goes back in time inside a sequence. Without
 * a memory on either side, rows are shuffled one by one. A recurrent critic also provides
 * CriticValuesFromStates(inputs, states, rows, values, nextStates) for independent streams
 * and CriticForwardSequences(inputs, states, rows, values) for truncated backpropagation.
 *
 * Random must provide `void Shuffle(std::vector<std::size_t>&)` and
 * `float Normal(float mean, float deviation)`, so that a client keeps its own generator
 * (and its saved state); Bernoulli and categorical heads also need `float Uniform()`
 * (a draw in [0, 1)). A generator with `void SelectRow(std::size_t row, std::size_t rows)` is told
 * the row before its draws, so that several teams stepped together may draw from generators of
 * their own. Rows are passed as one pointer per agent; actions are written
 * agent after agent. Every buffer is allocated at construction: a team step never
 * allocates.
 */
#pragma once

#include "ppokit/core/ppo_surrogate.hpp"
#include "ppokit/core/kl.hpp"
#include "ppokit/core/ppo_schedules.hpp"
#include "ppokit/core/value_normalizer.hpp"
#include "ppokit/heads/action_distribution.hpp"
#include "ppokit/runtime/team_rollout.hpp"
#include "ppokit/runtime/team_diagnostics.hpp"
#include "ppokit/runtime/team_ppo_settings.hpp"
#include "ppokit/runtime/ppo_update_engine.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace ppokit::runtime {

/** @brief Whether a client generator exposes `Uniform()`, needed by non-Gaussian heads. */
template<typename Random, typename = void>
struct HasUniformDraw : std::false_type
{
};

template<typename Random>
struct HasUniformDraw<Random, std::void_t<decltype(std::declval<Random&>().Uniform())>> : std::true_type
{
};

/**
 * @brief Whether the client's models can undo an update: `BeginUpdate()` before the first
 *        minibatch and `RollbackUpdate()` when the update fails (TeamGraphModels has both).
 */
template<typename Models, typename = void>
struct HasUpdateRollback : std::false_type
{
};

template<typename Models>
struct HasUpdateRollback<Models,
    std::void_t<decltype(std::declval<Models&>().BeginUpdate()), decltype(std::declval<Models&>().RollbackUpdate())>>
    : std::true_type
{
};

/**
 * @brief Whether the client's models normalize the actor's observations with running
 *        statistics published at update boundaries (graph::TeamGraphModels): the trainer then
 *        publishes them after each update and measures the policy shift they cause.
 */
template<typename Models, typename = void>
struct HasObservationStatistics : std::false_type
{
};

template<typename Models>
struct HasObservationStatistics<Models,
    std::void_t<decltype(std::declval<Models&>().PublishObservationStatistics(
                    std::declval<float const* const*>(), std::size_t{})),
        decltype(std::declval<Models&>().ObservationStatistics().Running())>> : std::true_type
{
};

/**
 * @brief Whether the client's actor can run sequences from given states:
 *        `ActorForwardSequences(observations, states, rows, outputs)` (see the file comment).
 */
template<typename Models, typename = void>
struct HasSequenceActor : std::false_type
{
};

template<typename Models>
struct HasSequenceActor<Models,
    std::void_t<decltype(std::declval<Models&>().ActorForwardSequences(std::declval<float const* const*>(),
        std::declval<float const* const*>(), std::size_t{}, std::declval<float*>()))>>
    : std::true_type
{
};

/** @brief A critic can evaluate one step per stream and train on whole sequences. */
template<typename Models, typename = void>
struct HasSequenceCritic : std::false_type
{
};

template<typename Models>
struct HasSequenceCritic<Models, std::void_t<decltype(&Models::CriticValuesFromStates),
    decltype(&Models::CriticForwardSequences)>> : std::true_type
{
};

/** @brief Whether the models can ask for a null observation in place of an agent that does not act (`SkipsInactiveRows()`). */
template<typename Models, typename = void>
struct HasInactiveRows : std::false_type
{
};

template<typename Models>
struct HasInactiveRows<Models, std::void_t<decltype(std::declval<Models const&>().SkipsInactiveRows())>> : std::true_type
{
};

/** @brief Whether the client's generator wants to know the row it draws for: `SelectRow(row, rows)`. */
template<typename Random, typename = void>
struct HasRowSelection : std::false_type
{
};

template<typename Random>
struct HasRowSelection<Random,
    std::void_t<decltype(std::declval<Random&>().SelectRow(std::size_t{}, std::size_t{}))>> : std::true_type
{
};

/** @brief What a row of the team holds at a step. */
enum class AgentPresence : std::uint8_t
{
    /** @brief No agent of this episode: the row takes no part in sampling or in the update. */
    Absent,
    /** @brief An agent of the episode that was destroyed: it shares the return (critic only). */
    Destroyed,
    /** @brief An agent that acts: it trains the actor and the critic. */
    Active,
};

/**
 * @brief Optional notifications of the phases of an update (progress logs, timings).
 * @details Called synchronously from Observe; an empty function is skipped.
 */
struct HostedUpdateHooks final
{
    /** @brief Before the critic baselines; `update` counts from 1, `rows` = member rows of the rollout. */
    std::function<void(std::uint64_t update, std::size_t rows)> began;
    /** @brief After V and V' of every row. */
    std::function<void()> baselinesDone;
    /** @brief After the GAE and the normalization, before the first epoch. */
    std::function<void()> advantagesDone;
    /** @brief After each epoch; `epoch` counts from 1. */
    std::function<void(std::size_t epoch)> epochDone;
    /** @brief After the last epoch, with the update statistics. */
    std::function<void(TeamUpdateStatistics const& statistics)> finished;
};

/**
 * @brief Team-synchronized PPO driven by the client's loop.
 * @tparam Models Actor and critic of the client (see the file comment).
 * @tparam Random Random generator of the client (see the file comment).
 */
template<typename Models, typename Random>
class HostedTrainer final
{
public:
    using Rollout = TeamRollout<float>;

    /**
     * @param models Actor and critic; must outlive the trainer.
     * @param random Generator for sampling and shuffling; must outlive the trainer.
     * @param agents Team size, fixed for the trainer's life.
     * @param teamSteps Team steps collected per update.
     * @param settings PPO settings of the updates.
     * @throws std::invalid_argument for zero sizes or inconsistent settings.
     */
    HostedTrainer(Models& models, Random& random, std::size_t agents, std::size_t teamSteps,
        TeamPpoSettings const& settings)
        : HostedTrainer(models, random, agents, teamSteps, settings, heads::GaussianActionHeads(models.ActionSize()))
    {
    }

    /**
     * @param models, random, agents, teamSteps, settings As in the constructor above.
     * @param heads Component of each actor output, for actions that are not all Gaussian.
     * @throws std::invalid_argument also when the heads do not cover the models' actions, or
     *         need a `Uniform()` draw the generator does not provide.
     */
    HostedTrainer(Models& models, Random& random, std::size_t agents, std::size_t teamSteps,
        TeamPpoSettings const& settings, heads::ActionHeads heads)
        : models_(models), random_(random), settings_(Checked(settings)), observationSize_(models.ObservationSize()),
          actionSize_(models.ActionSize()), distribution_(std::move(heads), actionSize_, observationSize_),
          outputSize_(distribution_.OutputSize()),
          rollout_(agents, teamSteps, observationSize_, models.CriticSize(), actionSize_),
          updateEngine_(rollout_.Size()), batchInputs_(settings.minibatch, nullptr),
          batchCritics_(settings.minibatch, nullptr), batchRows_(settings.minibatch, nullptr),
          batchOutputs_(settings.minibatch * outputSize_), outputGradients_(settings.minibatch * outputSize_),
          logStd_(distribution_.GaussianSize()), logStdGradients_(distribution_.GaussianSize()),
          batchValues_(settings.minibatch), valueGradients_(settings.minibatch), teamOutputs_(agents * outputSize_),
          valueNormalizer_(settings.valueNormalization), entropyCoefficient_(settings.entropyCoefficient)
    {
        bool const drawsUniform = distribution_.BernoulliSize() != 0 || distribution_.CategoricalLogits() != 0;
        if (drawsUniform && !HasUniformDraw<Random>::value)
        {
            throw std::invalid_argument("PPOKit hosted trainer: Bernoulli and categorical actions need a "
                                        "generator with Uniform()");
        }
    }

    std::size_t ObservationSize() const noexcept { return observationSize_; }
    std::size_t ActionSize() const noexcept { return actionSize_; }
    /** @brief Values of one actor row: means, Bernoulli logits and categorical logits. */
    std::size_t OutputSize() const noexcept { return outputSize_; }

    std::size_t Agents() const noexcept { return rollout_.Agents(); }
    std::size_t TeamSteps() const noexcept { return rollout_.TeamSteps(); }
    bool HasPendingAction() const noexcept { return pending_; }
    std::size_t CollectedTeamSteps() const noexcept { return rollout_.Collected(); }
    /** @brief True between updates: no team step collected, none pending (safe to save or evaluate). */
    bool AtUpdateBoundary() const noexcept { return !pending_ && rollout_.Collected() == 0; }
    /**
     * @brief True from an update that failed until the next one that succeeds.
     * @details With models that can undo an update (HasUpdateRollback) the weights, optimizers
     * and value statistics are then those of the last completed update, and the rollout the
     * update could not learn from is still held: it is not part of that state, which a client
     * may save before it gives up (it restores its own generator, see Observe).
     */
    bool UpdateFailed() const noexcept { return updateFailed_; }
    std::uint64_t CompletedUpdates() const noexcept { return updates_; }
    /**
     * @brief Continues the schedules (entropy) of a run resumed at `completed` updates: the
     *        coefficient then follows the run's update count, not this trainer's.
     */
    void ResumeSchedules(std::uint64_t completed) noexcept { scheduleOffset_ = static_cast<std::int64_t>(completed - updates_); }
    TeamUpdateStatistics const& LastUpdate() const noexcept { return statistics_; }
    TeamPpoSettings const& Settings() const noexcept { return settings_; }
    void SetDiagnostics(TeamDiagnostics* diagnostics) noexcept { diagnostics_ = diagnostics; }
    /** @brief Phase notifications of the following updates. */
    void SetHooks(HostedUpdateHooks hooks) { hooks_ = std::move(hooks); }
    /** @brief Statistics of the value targets, for the owner's checkpoint. */
    core::ValueNormalizer& ValueStatistics() noexcept { return valueNormalizer_; }
    core::ValueNormalizer const& ValueStatistics() const noexcept { return valueNormalizer_; }

    /**
     * @brief Actors with a memory: the following updates train on sequences of `length`
     *        consecutive steps of each agent instead of rows shuffled one by one.
     * @details A minibatch then holds whole sequences (`minibatch / length` of them, about
     * `minibatch` rows) in time order. The first member row of a sequence, the first row of
     * an episode inside it and the first row of an agent that acts again after an absence
     * start from the state recorded for them; the others continue the row before them. The
     * critic trains on the same rows.
     * @param length Steps of a sequence, from 1 to the minibatch.
     * @param states The actor state each row of the rollout started from, `stateSize` values
     *        per row in rollout order (team step x Agents() + agent); the client fills the rows
     *        of a step before its ChooseActions and keeps the storage alive.
     * @param stateSize Values of the actor state of one row.
     * @throws std::logic_error when the models have no ActorForwardSequences.
     * @throws std::invalid_argument for a length of zero or above the minibatch, or no states.
     */
    void UseActorSequences(std::size_t length, float const* states, std::size_t stateSize)
    {
        if (!HasSequenceActor<Models>::value)
        {
            throw std::logic_error("PPOKit hosted trainer: these models cannot run sequences of an actor with memory");
        }
        if (states == nullptr || stateSize == 0)
        {
            throw std::invalid_argument("PPOKit hosted trainer: sequences need the recorded actor states");
        }
        ReserveSequences(length);
        actorStates_ = states;
        actorStateSize_ = stateSize;
        batchStates_.assign(settings_.minibatch, nullptr);
        if constexpr (HasObservationStatistics<Models>::value && HasUpdateRollback<Models>::value)
        {
            if (models_.ObservationStatistics().Running()) ReserveNormalization();
        }
    }

    /** @brief The critic keeps one state per environment and team slot, independently of the actor. */
    void UseCriticSequences(std::size_t length, std::size_t stateSize)
    {
        if (!HasSequenceCritic<Models>::value || stateSize == 0)
        {
            throw std::invalid_argument("PPOKit hosted trainer: sequences need a recurrent critic");
        }
        ReserveSequences(length);
        if (stateSize > criticStates_.max_size() / rollout_.Size())
        {
            throw std::length_error("PPOKit hosted trainer: too many critic state values");
        }
        criticStateSize_ = stateSize;
        criticStates_.resize(rollout_.Size() * stateSize);
        criticStart_.assign(Agents() * stateSize, 0.F);
        criticEnd_.resize(criticStart_.size());
        criticPeek_.resize(criticStart_.size());
        criticPeekNext_.resize(criticStart_.size());
        criticStepInputs_.resize(Agents());
        criticStepStates_.resize(Agents());
        criticStepValues_.resize(Agents());
        batchCriticStates_.resize(settings_.minibatch);
    }

    void ClearCriticMemory() noexcept { ClearCriticMemory(0, Agents()); }

    /** @brief A collector may start fresh for just its share of the environments. */
    void ClearCriticMemory(std::size_t first, std::size_t count) noexcept
    {
        if (criticStateSize_ != 0)
        {
            std::fill_n(criticStart_.data() + first * criticStateSize_, count * criticStateSize_, 0.F);
        }
    }

    /** @brief A diagnostic query replays only the observed prefix, never the pending decision. */
    void PeekCriticValues(float const* const* inputs, float* values)
    {
        if constexpr (HasSequenceCritic<Models>::value)
        {
            if (criticStateSize_ != 0)
            {
                // Keep this occasional diagnostic independent even of the update's staging buffers.
                std::copy(criticStart_.begin(), criticStart_.end(), criticPeek_.begin());
                for (std::size_t step = 0; step < CollectedTeamSteps(); ++step)
                {
                    AdvanceCritic(step * Agents(), criticPeek_.data(), criticPeekNext_.data(), false);
                    criticPeek_.swap(criticPeekNext_);
                }
                BindCriticStates(criticPeek_.data());
                models_.CriticValuesFromStates(inputs, criticStepStates_.data(), Agents(), values, nullptr);
                return;
            }
        }
        models_.CriticValues(inputs, Agents(), values);
    }

    /**
     * @brief Samples one action per agent from actor outputs the client already computed.
     * @param observations One row per agent (stored for training); may be null for an absent row.
     * @param means Actor outputs of those observations, `Agents() * OutputSize()` values (one
     *        mean per action when every action is Gaussian).
     * @param critics Centralized critic input of each agent at this step; may be null for an absent row.
     * @param presence Of each row. A destroyed agent does not act (its actions are zero, its
     *        observation and outputs may hold anything) and does not train the actor, but shares
     *        the return; it still makes the random draws of an action, so that its loss does not
     *        shift those of the others (as many as its row asks for when an action has an "active" condition). An absent row draws nothing (its actions are zero) and
     *        is left out of the update.
     * @param actions Receives one sampled action per agent, `Agents() * ActionSize()` values.
     * @throws std::logic_error when the previous step has no feedback yet.
     * @throws std::runtime_error for a non-finite actor output, deviation or sample of an agent
     *         that acts (agent named).
     */
    void ChooseActionsFromMeans(float const* const* observations, float const* means, float const* const* critics,
        AgentPresence const* presence, float* actions)
    {
        if (pending_)
        {
            throw std::logic_error("PPOKit hosted trainer: ChooseActions needs the previous Observe");
        }
        ReadLogStd();
        DistributionRandom draws{random_};
        for (std::size_t agent = 0; agent < Agents(); ++agent)
        {
            auto& row = rollout_.Current(agent);
            row.member = presence[agent] != AgentPresence::Absent;
            row.learnable = presence[agent] == AgentPresence::Active;
            row.logProbability = 0.F;
            float* const agentActions = actions + agent * actionSize_;
            if (!row.member)
            {
                std::fill_n(agentActions, actionSize_, 0.F);
                continue;
            }
            if constexpr (HasRowSelection<Random>::value)
            {
                random_.SelectRow(agent, Agents());
            }
            std::copy_n(critics[agent], row.critic.size(), row.critic.begin());
            float const* const outputs = means + agent * outputSize_;
            if (!row.learnable)
            {
                RecordDestroyed(row, observations[agent], outputs, draws);
                std::fill_n(agentActions, actionSize_, 0.F);
                continue;
            }
            std::copy_n(observations[agent], observationSize_, row.observation.begin());
            RequireValidOutputs(outputs, agent);
            distribution_.Bind(distribution_.RowOutputs(outputs, logStd_.data()), row.observation.data());
            row.logProbability = distribution_.Sample(draws, row.action.data());
            if (diagnostics_) diagnostics_->Decision(agent, distribution_, row);
            for (std::size_t component = 0; component < actionSize_; ++component)
            {
                if (!std::isfinite(row.action[component]))
                {
                    throw std::runtime_error(
                        "PPOKit hosted trainer: non-finite action for agent " + std::to_string(agent));
                }
                agentActions[component] = row.action[component];
            }
        }
        pending_ = true;
    }

    /** @brief Same as ChooseActionsFromMeans, the actor outputs computed by the models. */
    void ChooseActions(float const* const* observations, float const* const* critics,
        AgentPresence const* presence, float* actions)
    {
        models_.ActorMeans(observations, Agents(), teamOutputs_.data());
        ChooseActionsFromMeans(observations, teamOutputs_.data(), critics, presence, actions);
    }

    /**
     * @brief Deterministic action of each agent (evaluation, inference): Gaussian means, the
     *        likelier Bernoulli decision, the most likely category.
     * @param observations One row per agent; a null row gives a zero action.
     * @param actions Receives `Agents() * ActionSize()` values. Nothing is recorded.
     */
    void ChooseDeterministicActions(float const* const* observations, float* actions)
    {
        models_.ActorMeans(observations, Agents(), teamOutputs_.data());
        ChooseDeterministicActionsFromMeans(observations, teamOutputs_.data(), actions);
    }

    /**
     * @brief Same as ChooseDeterministicActions, from actor outputs the client already
     *        computed (`Agents() * OutputSize()` values), e.g. those of an actor with memory.
     */
    void ChooseDeterministicActionsFromMeans(float const* const* observations, float const* means, float* actions)
    {
        ReadLogStd();
        for (std::size_t agent = 0; agent < Agents(); ++agent)
        {
            float* const agentActions = actions + agent * actionSize_;
            if (observations[agent] == nullptr)
            {
                std::fill_n(agentActions, actionSize_, 0.F);
                continue;
            }
            float const* const outputs = means + agent * outputSize_;
            distribution_.Bind(distribution_.RowOutputs(outputs, logStd_.data()), observations[agent]);
            distribution_.Mode(agentActions);
        }
    }

    /**
     * @brief Feedback of the step: next critic inputs, rewards and episode ends. Absent rows'
     *        critic inputs (may be null) and rewards are ignored.
     * @return True when this step filled the rollout and an update ran (see LastUpdate).
     * @throws std::logic_error without a pending ChooseActions.
     * @throws std::runtime_error when the update meets a non-finite objective, actor gradient
     *         or value error; the minibatch that met it sends nothing to the models.
     * @details An update that throws (a non-finite value, a hook, memory), wherever it fails,
     * is not counted, its statistics are cleared and the value statistics and schedules are
     * those of before it. With models that can undo an update (HasUpdateRollback), the
     * minibatches already applied are undone too: weights and optimizers are those of before
     * the update, so the host may still save or serve the last good policy. Other models keep
     * the steps already applied. Either way the rollout stays full, UpdateFailed() tells so,
     * and the client's random generator has advanced (the client may put it back): the trainer
     * is not meant to collect again after such a failure.
     */
    bool Observe(float const* const* nextCritics, float const* rewards, StepEnd const* ends)
    {
        if (!pending_)
        {
            throw std::logic_error("PPOKit hosted trainer: Observe needs ChooseActions first");
        }
        for (std::size_t agent = 0; agent < Agents(); ++agent)
        {
            auto& row = rollout_.Current(agent);
            row.end = ends[agent];
            if (!row.member)
            {
                row.reward = 0.F;
                continue;
            }
            std::copy_n(nextCritics[agent], row.nextCritic.size(), row.nextCritic.begin());
            row.reward = rewards[agent];
        }
        rollout_.EndTeamStep();
        pending_ = false;
        if (!rollout_.Full() || held_)
        {
            return false;
        }
        UpdateFull();
        return true;
    }

    /**
     * @brief From now on Observe only records: a full rollout waits (RolloutFull) for UpdateFull or
     *        ClearRollout. For a trainer that plays for another one, and learns nothing.
     */
    void HoldRollout() noexcept { held_ = true; }
    bool HoldsRollout() const noexcept { return held_; }
    bool RolloutFull() const noexcept { return rollout_.Full(); }

    /** @brief Forgets the steps collected, and an action without feedback. */
    void ClearRollout() noexcept
    {
        pending_ = false;
        rollout_.Clear();
    }

    /**
     * @brief The rollout, for a client that has the steps from elsewhere: it fills the rows of each
     *        step and closes it (TeamRollout::EndTeamStep); UpdateFull then learns from them.
     * @throws std::logic_error outside an update boundary.
     */
    Rollout& RolloutToFill()
    {
        if (!AtUpdateBoundary())
        {
            throw std::logic_error("PPOKit hosted trainer: steps from elsewhere need an empty rollout");
        }
        return rollout_;
    }

    /**
     * @brief The update Observe runs when the rollout is full, with its guarantees when it fails.
     * @throws std::logic_error when the rollout is not full.
     */
    void UpdateFull()
    {
        if (!rollout_.Full())
        {
            throw std::logic_error("PPOKit hosted trainer: an update requires a full rollout");
        }
        Update();
        rollout_.Clear();
    }

    /**
     * @brief Tells the diagnostics the decisions of a step that was collected elsewhere, as
     *        ChooseActionsFromMeans tells them those it makes.
     * @param teamStep A step of the full rollout.
     * @param means The actor outputs of its learnable rows, `Agents() * OutputSize()` values.
     */
    void ReplayDecisions(std::size_t teamStep, float const* means)
    {
        ReadLogStd();
        for (std::size_t agent = 0; diagnostics_ != nullptr && agent < Agents(); ++agent)
        {
            auto const& row = rollout_[teamStep * Agents() + agent];
            if (row.learnable)
            {
                distribution_.Bind(distribution_.RowOutputs(means + agent * outputSize_, logStd_.data()), row.observation.data());
                diagnostics_->Decision(agent, distribution_, row);
            }
        }
    }

    /** @brief The distribution of the actions, to check one that was drawn elsewhere (CanGive). */
    heads::ActionDistribution<float> const& Distribution() const noexcept { return distribution_; }

    /** @brief Rows of the rollout, for a client's diagnostics or tests. */
    Rollout const& RolloutRows() const noexcept { return rollout_; }

private:
    /** @brief The snapshot of UpdatedValues an update is undone with (shared with the PPO learner). */
    using UpdatedState = UpdateSnapshot<core::ValueNormalizer, float, std::uint64_t>;

    void ReserveSequences(std::size_t length)
    {
        if (length == 0 || length > settings_.minibatch)
        {
            throw std::invalid_argument("PPOKit hosted trainer: a sequence of " + std::to_string(length)
                + " steps does not fit a minibatch of " + std::to_string(settings_.minibatch)
                + " rows (sequence_length must be from 1 to minibatch)");
        }
        if (sequenceLength_ != 0 && sequenceLength_ != length)
        {
            throw std::invalid_argument("PPOKit hosted trainer: both networks use the same sequence_length");
        }
        sequenceLength_ = length;
        sequences_.reserve(Agents() * (1 + (TeamSteps() - 1) / length));
    }

    static TeamPpoSettings Checked(TeamPpoSettings const& settings)
    {
        // Comparisons are written so that a NaN fails them.
        bool const valid = settings.gamma >= 0.F && settings.gamma <= 1.F && settings.lambda >= 0.F
            && settings.lambda <= 1.F && settings.clip > 0.F && std::isfinite(settings.clip)
            && settings.entropyCoefficient >= 0.F && std::isfinite(settings.entropyCoefficient)
            && std::isfinite(settings.targetKl) && settings.targetKl >= 0.F && settings.epochs > 0
            && settings.minibatch > 0 && settings.finalEntropyCoefficient >= 0.F
            && std::isfinite(settings.finalEntropyCoefficient) && settings.valueClip >= 0.F
            && std::isfinite(settings.valueClip) && settings.entropyScheduleUpdates > 0
            && (settings.entropySchedule != core::EntropySchedule::Exponential
                || (settings.entropyCoefficient > 0.F && settings.finalEntropyCoefficient > 0.F));
        if (!valid)
        {
            throw std::invalid_argument("PPOKit hosted trainer: invalid PPO settings");
        }
        return settings;
    }

    /**
     * @brief Runs one update as a transaction: a failure, wherever it happens (the models'
     *        BeginUpdate, a phase, a hook, the publication of the observation statistics),
     *        leaves no counted update, no statistics, the value statistics and the entropy
     *        coefficient of before and, when the models allow it, no weight change.
     */
    void Update()
    {
        try
        {
            BeginUpdate();
            RunUpdate();
        }
        catch (...)
        {
            RollbackUpdate();
            throw;
        }
        // The last collection state becomes live only after all steps and hooks succeeded.
        if (criticStateSize_ != 0) criticStart_.swap(criticEnd_);
        beforeUpdate_.Release();
        updateFailed_ = false;
    }

    /** @brief The trainer's own values an update changes, in the order of UpdatedState. */
    UpdatedState::References UpdatedValues() noexcept
    {
        return {valueNormalizer_, entropyCoefficient_, updates_};
    }

    /**
     * @brief Takes what an update may change, before its first change: the models' weights
     *        and optimizers (HasUpdateRollback), then UpdatedValues.
     * @throws std::bad_alloc at the first update (the copies take their size): nothing has
     *         changed, and RollbackUpdate puts nothing back.
     */
    void BeginUpdate()
    {
        if constexpr (HasUpdateRollback<Models>::value)
        {
            models_.BeginUpdate();
        }
        // Last: a snapshot that is restorable is complete, the models' included.
        beforeUpdate_.Capture(UpdatedValues());
    }

    /** @brief Undoes the update in progress: what BeginUpdate took is put back, the failure remembered. */
    void RollbackUpdate() noexcept
    {
        statistics_ = {};
        updateFailed_ = true;
        if (!beforeUpdate_.Restore(UpdatedValues()))
        {
            return;
        }
        if constexpr (HasUpdateRollback<Models>::value)
        {
            models_.RollbackUpdate();
        }
    }

    /** @brief Critic baselines, advantages, then the PPO epochs. */
    void RunUpdate()
    {
        statistics_ = {};
        approximateKlSum_ = 0.0;
        std::size_t const members = rollout_.CollectMembers();
        if (members == 0)
        {
            throw std::logic_error("PPOKit hosted trainer: a rollout without any agent of an episode");
        }
        Notify(hooks_.began, updates_ + 1, members);
        EvaluateBaselines();
        Notify(hooks_.baselinesDone);
        statistics_.explainedVariance = PpoUpdateEngine::Prepare(rollout_, settings_.gamma, settings_.lambda,
            [this](std::size_t learnable) {
                if (diagnostics_) diagnostics_->Advantages(rollout_);
                statistics_.advantageAbsMean = rollout_.MeanAbsoluteLearnableAdvantage();
                statistics_.learnableRows = learnable;
                statistics_.criticRows = rollout_.MemberCount();
            });
        entropyCoefficient_ = static_cast<float>(core::ScheduledEntropyCoefficient(settings_.entropySchedule,
            settings_.entropyCoefficient, settings_.finalEntropyCoefficient, settings_.entropyScheduleUpdates,
            static_cast<std::uint64_t>(static_cast<std::int64_t>(updates_) + scheduleOffset_)));
        PublishValueTargets();
        clippedValues_ = 0;
        Notify(hooks_.advantagesDone);
        PpoSampleCounts const counts = sequenceLength_ != 0
            ? RunSequenceEpochs()
            : updateEngine_.RunEpochs(settings_.epochs, settings_.minibatch,
                  [this](auto& order) { random_.Shuffle(order); },
                  [](std::size_t) {},
                  [this](std::size_t start, std::size_t end) { return TrainMinibatch(start, end); },
                  [this](std::size_t epoch) { Notify(hooks_.epochDone, epoch); });
        PpoUpdateEngine::Finalize(statistics_, counts);
        ReportApproximateKl(counts.actor);
        MeasureActionStd();
        statistics_.entropyCoefficient = entropyCoefficient_;
        statistics_.valueClipFraction =
            counts.critic == 0 ? 0.F : static_cast<float>(clippedValues_) / static_cast<float>(counts.critic);
        statistics_.valueMean = static_cast<float>(valueNormalizer_.Mean());
        statistics_.valueDeviation = static_cast<float>(valueNormalizer_.Deviation());
        if constexpr (HasObservationStatistics<Models>::value && HasUpdateRollback<Models>::value)
        {
            if (models_.ObservationStatistics().Running())
            {
                statistics_.normalizationKl = static_cast<float>(PublishObservationStatistics());
            }
        }
        statistics_.update = ++updates_;
        Notify(hooks_.finished, statistics_);
    }

    /** @brief Recurrent passes reuse the minibatch buffers. Only a stateless actor scores all rows at once. */
    void ReserveNormalization()
    {
        std::size_t const rows = rollout_.Size();
        if (actorStates_ == nullptr)
        {
            if (rows > normalizationOutputs_.max_size() / outputSize_)
            {
                throw std::length_error("PPOKit hosted trainer: too many actor outputs for normalization");
            }
            normalizationOutputs_.resize(rows * outputSize_);
        }
        normalizationLogProbabilities_.resize(rows);
        normalizationRows_.resize(rows);
    }

    /**
     * @brief After the epochs: adds the observations of the learnable rows to the models'
     *        running statistics and publishes them (HasObservationStatistics).
     * @return The approximate KL, over the learnable rows, between the updated policy reading
     *         the statistics of the collection and the same policy reading the new ones (the
     *         estimator of approx_kl, on the actions taken).
     */
    double PublishObservationStatistics()
    {
        std::size_t const rows = rollout_.Size();
        if (normalizationRows_.size() != rows) ReserveNormalization();
        for (std::size_t row = 0; row < rows; ++row)
        {
            normalizationRows_[row] = rollout_[row].learnable ? rollout_[row].observation.data() : nullptr;
        }
        ReadLogStd();
        ScoreNormalizationRows([this](std::size_t row, double logProbability) {
            normalizationLogProbabilities_[row] = logProbability;
        });
        models_.PublishObservationStatistics(normalizationRows_.data(), rows);
        double shift = 0.0;
        std::size_t samples = 0;
        ScoreNormalizationRows([&](std::size_t row, double logProbability) {
            double const change = logProbability - normalizationLogProbabilities_[row];
            shift += std::expm1(change) - change;
            ++samples;
        });
        double const kl = samples == 0 ? 0.0 : shift / static_cast<double>(samples);
        if (!std::isfinite(kl) || kl > std::numeric_limits<float>::max())
        {
            throw std::runtime_error("PPOKit hosted trainer: non-finite policy shift of the observation statistics");
        }
        return kl;
    }

    /**
     * @brief Score each collected action at the current weights and published moments.
     * @details Each memory row is a sequence of one, starting from its own collection state
     * (including the cell for LSTM). Neither pass advances a live state or replays history
     * with the updated weights. Compact missing rows out of the batch, preserving order.
     */
    template<typename Score>
    void ScoreNormalizationRows(Score score)
    {
        if (actorStates_ == nullptr)
        {
            models_.ActorMeans(normalizationRows_.data(), rollout_.Size(), normalizationOutputs_.data());
            for (std::size_t row = 0; row < rollout_.Size(); ++row)
            {
                if (normalizationRows_[row] != nullptr)
                {
                    score(row, RowLogProbability(row, normalizationOutputs_.data() + row * outputSize_));
                }
            }
            return;
        }
        if constexpr (HasSequenceActor<Models>::value)
        {
            for (std::size_t next = 0; next < rollout_.Size();)
            {
                std::size_t batch = 0;
                for (; next < rollout_.Size() && batch < settings_.minibatch; ++next)
                {
                    if (normalizationRows_[next] == nullptr) continue;
                    batchRows_[batch] = &rollout_[next];
                    batchInputs_[batch] = normalizationRows_[next];
                    batchStates_[batch] = actorStates_ + next * actorStateSize_;
                    ++batch;
                }
                if (batch == 0) break;
                models_.ActorForwardSequences(batchInputs_.data(), batchStates_.data(), batch, batchOutputs_.data());
                for (std::size_t index = 0; index < batch; ++index)
                {
                    auto const row = static_cast<std::size_t>(batchRows_[index] - &rollout_[0]);
                    score(row, RowLogProbability(row, batchOutputs_.data() + index * outputSize_));
                }
            }
        }
    }

    /** @brief The mask and activity conditions always read the raw observation. */
    double RowLogProbability(std::size_t row, float const* outputs)
    {
        auto const& transition = rollout_[row];
        RequireValidOutputs(outputs, row % Agents());
        distribution_.Bind(distribution_.RowOutputs(outputs, logStd_.data()), transition.observation.data());
        return static_cast<double>(distribution_.LogProbability(transition.action.data()));
    }

    /**
     * @brief The client's generator as the action distribution draws from it.
     * @details A Bernoulli decision compares one uniform draw with its probability. Uniform is
     * only reached with Bernoulli or categorical heads, which the constructor accepts only
     * when the generator provides it.
     */
    struct DistributionRandom final
    {
        Random& random;

        float Normal(float mean, float deviation) { return random.Normal(mean, deviation); }
        bool Bernoulli(float probability) { return Uniform() < probability; }
        float Uniform()
        {
            if constexpr (HasUniformDraw<Random>::value)
            {
                return random.Uniform();
            }
            else
            {
                throw std::logic_error("PPOKit hosted trainer: the generator has no Uniform()");
            }
        }
    };

    /**
     * @brief The row of a destroyed agent: no action, the draws of one, and zeros as its observation.
     * @details The row goes through the actor with the others in the update, without a gradient, unless the
     * models leave it out (SkipsInactiveRows). What the environment left in it may not be finite, or overflow in a layer.
     */
    void RecordDestroyed(typename Rollout::Row& row, float const* observation, float const* outputs,
        DistributionRandom& draws)
    {
        distribution_.Bind(distribution_.RowOutputs(outputs, logStd_.data()), observation);
        distribution_.SkipSample(draws);
        std::fill(row.action.begin(), row.action.end(), 0.F);
        std::fill(row.observation.begin(), row.observation.end(), 0.F);
    }

    /** @brief Log standard deviations of the Gaussian components, as the models hold them now. */
    void ReadLogStd()
    {
        for (std::size_t component = 0; component < logStd_.size(); ++component)
        {
            logStd_[component] = models_.LogStd(component);
        }
    }

    /** @brief Refuses a row of actor outputs that cannot define a distribution (agent named). */
    void RequireValidOutputs(float const* outputs, std::size_t agent) const
    {
        for (std::size_t component = 0; component < logStd_.size(); ++component)
        {
            float const deviation = std::exp(logStd_[component]);
            if (!std::isfinite(outputs[component]) || !std::isfinite(deviation) || deviation <= 0.F)
            {
                throw std::runtime_error(
                    "PPOKit hosted trainer: invalid Gaussian distribution for agent " + std::to_string(agent));
            }
        }
        for (std::size_t output = logStd_.size(); output < outputSize_; ++output)
        {
            if (!std::isfinite(outputs[output]))
            {
                throw std::runtime_error(
                    "PPOKit hosted trainer: non-finite actor logit for agent " + std::to_string(agent));
            }
        }
    }

    template<typename Hook, typename... Arguments>
    static void Notify(Hook const& hook, Arguments const&... arguments)
    {
        if (hook)
        {
            hook(arguments...);
        }
    }

    /** @brief Train available actor rows and all critic rows, preserving the fixed padded model batch. */
    std::size_t TrainMinibatch(std::size_t start, std::size_t end)
    {
        SelectBatch(start);
        std::size_t const learnable = CountLearnable();
        if (learnable != 0)
        {
            TrainActor(learnable);
        }
        TrainCritic(end - start);
        return learnable;
    }

    /**
     * @brief The epochs of a team with memory: shuffled sequences instead of shuffled rows,
     *        minibatches of whole sequences (UseActorSequences).
     */
    PpoSampleCounts RunSequenceEpochs()
    {
        ListSequences();
        updateEngine_.ResetOrder(sequences_.size());
        sequenceRowsTrained_ = 0;
        PpoSampleCounts counts = updateEngine_.RunEpochs(settings_.epochs, settings_.minibatch / sequenceLength_,
            [this](auto& order) { random_.Shuffle(order); },
            [](std::size_t) {},
            [this](std::size_t start, std::size_t end) { return TrainSequenceMinibatch(start, end); },
            [this](std::size_t epoch) { Notify(hooks_.epochDone, epoch); });
        // The engine counted sequences: the value loss is a mean over rows.
        counts.critic = sequenceRowsTrained_;
        return counts;
    }

    /**
     * @brief Lists the sequences of the full rollout that hold a member row: sequence
     *        `chunk * Agents() + agent` is the steps `chunk * length ..` of that agent.
     */
    void ListSequences()
    {
        sequences_.clear();
        std::size_t const chunks = (TeamSteps() + sequenceLength_ - 1) / sequenceLength_;
        for (std::size_t sequence = 0; sequence < chunks * Agents(); ++sequence)
        {
            std::size_t const agent = sequence % Agents();
            std::size_t const first = (sequence / Agents()) * sequenceLength_;
            std::size_t const last = std::min(first + sequenceLength_, TeamSteps());
            bool member = false;
            for (std::size_t step = first; step < last && !member; ++step)
            {
                member = rollout_[step * Agents() + agent].member;
            }
            if (member)
            {
                sequences_.push_back(sequence);
            }
        }
    }

    /**
     * @brief One actor step and one critic step on the sequences at positions `start .. end`
     *        of the shuffled order; returns the number of actor samples.
     */
    std::size_t TrainSequenceMinibatch(std::size_t start, std::size_t end)
    {
        std::size_t const rows = SelectSequences(start, end);
        std::size_t const learnable = CountLearnable();
        if (learnable != 0)
        {
            if (actorStates_) TrainActorSequences(learnable);
            else TrainActor(learnable);
        }
        TrainCritic(rows);
        sequenceRowsTrained_ += rows;
        return learnable;
    }

    /**
     * @brief Gathers the member rows of the sequences at positions `start .. end`, one
     *        sequence after the other, each in time order, with the state each row starts from
     *        (null: it continues the row before it); pads the minibatch with null rows.
     * @return The rows gathered, at least one per sequence and at most the minibatch.
     */
    std::size_t SelectSequences(std::size_t start, std::size_t end)
    {
        std::size_t rows = 0;
        for (std::size_t position = start; position < end; ++position)
        {
            std::size_t const sequence = sequences_[updateEngine_.IndexAt(position)];
            std::size_t const agent = sequence % Agents();
            std::size_t const first = (sequence / Agents()) * sequenceLength_;
            std::size_t const last = std::min(first + sequenceLength_, TeamSteps());
            bool continues = false;
            for (std::size_t step = first; step < last; ++step)
            {
                std::size_t const index = step * Agents() + agent;
                auto* const transition = &rollout_[index];
                if (!transition->member)
                {
                    // The agent is not of this episode: the memory of the next one starts afresh.
                    continues = false;
                    continue;
                }
                // `continues` holds only after an earlier step of the sequence: `index - Agents()` exists.
                bool const starts = !continues || EndsEpisode(rollout_[index - Agents()].end);
                batchRows_[rows] = transition;
                batchInputs_[rows] = ActorInput(*transition);
                batchCritics_[rows] = transition->critic.data();
                if (actorStates_)
                {
                    bool const reset = starts || batchInputs_[rows] == nullptr
                        || (transition->learnable && !rollout_[index - Agents()].learnable);
                    batchStates_[rows] = reset ? actorStates_ + index * actorStateSize_ : nullptr;
                }
                // A destroyed member still receives the team return, even if it later acts again.
                if (criticStateSize_ != 0)
                    batchCriticStates_[rows] = starts ? criticStates_.data() + index * criticStateSize_ : nullptr;
                continues = true;
                ++rows;
            }
        }
        for (std::size_t row = rows; row < settings_.minibatch; ++row)
        {
            batchRows_[row] = nullptr;
            batchInputs_[row] = nullptr;
            batchCritics_[row] = nullptr;
            if (actorStates_) batchStates_[row] = nullptr;
            if (criticStateSize_ != 0) batchCriticStates_[row] = nullptr;
        }
        return rows;
    }

    /** @brief TrainActor on the sequences gathered by SelectSequences: the actor runs them in time order. */
    void TrainActorSequences(std::size_t batchLearnable)
    {
        if constexpr (HasSequenceActor<Models>::value)
        {
            models_.ActorForwardSequences(batchInputs_.data(), batchStates_.data(), settings_.minibatch,
                batchOutputs_.data());
        }
        StepActor(batchLearnable);
    }

    /**
     * @brief V(critic) and V(nextCritic) of every member row, with this update's critic.
     * @details What follows a step is most often the next step of the same agent, the same critic input bit for bit:
     * its value is then already known. An episode that ends, a rollout that ends or a member that leaves has its own.
     */
    void EvaluateBaselines()
    {
        if constexpr (HasSequenceCritic<Models>::value)
        {
            if (criticStateSize_ != 0)
            {
                std::copy(criticStart_.begin(), criticStart_.end(), criticStates_.begin());
                for (std::size_t first = 0; first < rollout_.Size(); first += Agents())
                {
                    float* const state = criticStates_.data() + first * criticStateSize_;
                    float* const next = first + Agents() == rollout_.Size()
                        ? criticEnd_.data() : state + criticStart_.size();
                    AdvanceCritic(first, state, next, true);
                }
                return;
            }
        }
        updateEngine_.ResetOrder(rollout_.MemberCount());
        for (std::size_t offset = 0; offset < updateEngine_.Size(); offset += settings_.minibatch)
        {
            SelectBatch(offset);
            EvaluateBatch(false);
        }
        std::size_t rows = 0;
        for (std::size_t member = 0; member < rollout_.MemberCount(); ++member)
        {
            std::size_t const index = rollout_.Member(member);
            auto& transition = rollout_[index];
            std::size_t const following = index + Agents();
            if (following < rollout_.Size() && rollout_[following].member
                && std::memcmp(transition.nextCritic.data(), rollout_[following].critic.data(),
                       transition.nextCritic.size() * sizeof(float)) == 0)
            {
                transition.nextValue = rollout_[following].value;
                continue;
            }
            batchRows_[rows] = &transition;
            batchCritics_[rows] = transition.nextCritic.data();
            if (++rows == settings_.minibatch)
            {
                EvaluateBatch(true);
                rows = 0;
            }
        }
        if (rows != 0)
        {
            std::fill(batchRows_.begin() + static_cast<std::ptrdiff_t>(rows), batchRows_.end(), nullptr);
            std::fill(batchCritics_.begin() + static_cast<std::ptrdiff_t>(rows), batchCritics_.end(), nullptr);
            EvaluateBatch(true);
        }
    }

    void BindCriticStates(float const* state) noexcept
    {
        for (std::size_t slot = 0; slot < Agents(); ++slot)
            criticStepStates_[slot] = state + slot * criticStateSize_;
    }

    /** @brief Reuse requires the same history as well as bit-identical input. */
    bool ReuseNext(std::size_t index) const noexcept
    {
        auto const& row = rollout_[index];
        std::size_t const following = index + Agents();
        return !EndsEpisode(row.end) && following < rollout_.Size() && rollout_[following].member
            && std::memcmp(row.nextCritic.data(), rollout_[following].critic.data(),
                   row.nextCritic.size() * sizeof(float)) == 0;
    }

    /** @brief Advance once, peek at a distinct bootstrap from the output state, then reset ended streams. */
    void AdvanceCritic(std::size_t first, float const* state, float* next, bool record)
    {
        BindCriticStates(state);
        for (std::size_t slot = 0; slot < Agents(); ++slot)
        {
            auto const& row = rollout_[first + slot];
            criticStepInputs_[slot] = row.member ? row.critic.data() : nullptr;
        }
        models_.CriticValuesFromStates(criticStepInputs_.data(), criticStepStates_.data(), Agents(),
            criticStepValues_.data(), next);
        bool bootstrap = false;
        for (std::size_t slot = 0; slot < Agents(); ++slot)
        {
            std::size_t const index = first + slot;
            auto& row = rollout_[index];
            criticStepInputs_[slot] = nullptr;
            if (!row.member) continue;
            float const* const output = next + slot * criticStateSize_;
            if (!std::all_of(output, output + criticStateSize_, [](float v) { return std::isfinite(v); }))
                throw std::runtime_error("PPOKit hosted trainer: non-finite critic state");
            if (!record) continue;
            row.value = CriticValue(slot);
            if (first != 0 && rollout_[index - Agents()].member && ReuseNext(index - Agents()))
                rollout_[index - Agents()].nextValue = row.value;
            row.nextValue = 0.F;
            if (row.end != StepEnd::Terminated && !ReuseNext(index))
            {
                criticStepInputs_[slot] = row.nextCritic.data();
                bootstrap = true;
            }
        }
        if (bootstrap)
        {
            BindCriticStates(next);
            models_.CriticValuesFromStates(criticStepInputs_.data(), criticStepStates_.data(), Agents(),
                criticStepValues_.data(), nullptr);
            for (std::size_t slot = 0; slot < Agents(); ++slot)
                if (criticStepInputs_[slot]) rollout_[first + slot].nextValue = CriticValue(slot);
        }
        for (std::size_t slot = 0; slot < Agents(); ++slot)
        {
            auto const& row = rollout_[first + slot];
            if (!row.member || EndsEpisode(row.end))
                std::fill_n(next + slot * criticStateSize_, criticStateSize_, 0.F);
        }
    }

    float CriticValue(std::size_t slot) const
    {
        double const value = valueNormalizer_.Denormalize(criticStepValues_[slot]);
        if (!std::isfinite(value) || std::abs(value) > std::numeric_limits<float>::max())
            throw std::runtime_error("PPOKit hosted trainer: non-finite critic value");
        return static_cast<float>(value);
    }

    /** @brief Values of the critic inputs in batchCritics_, for the rows in batchRows_: `next` or their own. */
    void EvaluateBatch(bool next)
    {
        models_.CriticValues(batchCritics_.data(), settings_.minibatch, batchValues_.data());
        for (std::size_t row = 0; row < settings_.minibatch; ++row)
        {
            auto* const transition = batchRows_[row];
            if (transition != nullptr)
            {
                // The GAE and the bootstrap read values in the environment's scale.
                (next ? transition->nextValue : transition->value) =
                    static_cast<float>(valueNormalizer_.Denormalize(batchValues_[row]));
            }
        }
    }

    /** @brief What the actor reads for a row of the update: its observation, or null when the models leave it out. */
    float const* ActorInput(typename Rollout::Row const& row) const noexcept
    {
        if constexpr (HasInactiveRows<Models>::value)
        {
            if (!row.learnable && models_.SkipsInactiveRows())
            {
                return nullptr;
            }
        }
        return row.observation.data();
    }

    /** @brief Member rows `offset .. offset + minibatch` of the current order; null past the end. */
    void SelectBatch(std::size_t offset)
    {
        for (std::size_t row = 0; row < settings_.minibatch; ++row)
        {
            std::size_t const position = offset + row;
            auto* const transition =
                position < updateEngine_.Size() ? &rollout_[rollout_.Member(updateEngine_.IndexAt(position))] : nullptr;
            batchRows_[row] = transition;
            batchInputs_[row] = transition == nullptr ? nullptr : ActorInput(*transition);
            batchCritics_[row] = transition == nullptr ? nullptr : transition->critic.data();
        }
    }

    std::size_t CountLearnable() const noexcept
    {
        std::size_t count = 0;
        for (auto const* const transition : batchRows_)
        {
            count += transition != nullptr && transition->learnable ? 1 : 0;
        }
        return count;
    }

    /** @brief Clipped surrogate on the available rows, mean over them, then one actor step. */
    void TrainActor(std::size_t batchLearnable)
    {
        models_.ActorForward(batchInputs_.data(), settings_.minibatch, batchOutputs_.data());
        StepActor(batchLearnable);
    }

    /**
     * @brief The clipped surrogate of the learnable rows of the batch whose actor outputs were
     *        just computed (batchOutputs_), mean over them, then one actor step.
     */
    void StepActor(std::size_t batchLearnable)
    {
        std::fill(outputGradients_.begin(), outputGradients_.end(), 0.F);
        std::fill(logStdGradients_.begin(), logStdGradients_.end(), 0.F);
        ReadLogStd();
        // Mean over the learnable samples of the minibatch, for the surrogate and the entropy bonus.
        float const entropyWeight = entropyCoefficient_ / static_cast<float>(batchLearnable);
        float sampledKl = 0.F;
        if (diagnostics_) diagnostics_->StartBatch();
        for (std::size_t row = 0; row < settings_.minibatch; ++row)
        {
            auto const* const transition = batchRows_[row];
            if (transition == nullptr || !transition->learnable)
            {
                continue;
            }
            distribution_.Bind(distribution_.RowOutputs(&batchOutputs_[row * outputSize_], logStd_.data()),
                transition->observation.data());
            float const logProbability = distribution_.LogProbability(transition->action.data());
            auto const surrogate = core::EvaluateClippedSurrogate(
                logProbability, transition->logProbability, transition->advantage, settings_.clip);
            if (!std::isfinite(surrogate.objective))
            {
                // Refused before any gradient reaches the models: a NaN would corrupt their weights.
                throw std::runtime_error("PPOKit hosted trainer: non-finite PPO objective");
            }
            statistics_.policyLoss -= surrogate.objective;
            // The objective is finite, so the log-ratio is a number within its bound: the term
            // is finite and its sum cannot overflow a double.
            approximateKlSum_ += core::ApproximateKl(static_cast<double>(surrogate.logRatio));
            if (settings_.targetKl > 0.F)
            {
                sampledKl += core::SampledKl(surrogate.guardLogRatio) / static_cast<float>(batchLearnable);
            }
            statistics_.clipFraction += surrogate.outsideClipRange ? 1.F : 0.F;
            float const logProbabilityGradient =
                surrogate.logProbabilityGradient / static_cast<float>(batchLearnable);
            distribution_.Differentiate(transition->action.data(), logProbabilityGradient, entropyWeight, 1.F,
                statistics_.entropy);
            CollectActorGradients(row);
            if (diagnostics_)
                diagnostics_->Row(row, static_cast<std::size_t>(transition - &rollout_[0]), distribution_.LogStdGradients());
        }
        // The sums of |gradient| are finite only when every gradient is: a head output the
        // objective did not catch (an infinite mean, whose bounded ratio is finite) stops here.
        if (!std::isfinite(statistics_.actorDerivativeL1) || !std::isfinite(statistics_.logStdGradientL1))
        {
            throw std::runtime_error("PPOKit hosted trainer: non-finite actor gradient");
        }
        // The critic still learns when the policy has moved beyond the target KL.
        if (!core::ActorStepAllowed(sampledKl, settings_.targetKl))
        {
            ++statistics_.actorKlSkips;
            return;
        }
        if (diagnostics_) diagnostics_->AcceptedBatch(outputGradients_.data());
        models_.ActorBackwardAndStep(outputGradients_.data(), logStdGradients_.data());
    }

    /**
     * @brief Stores the gradients the action distribution just computed for batch row `row`.
     * @details The actor outputs take the row's gradients (means, then logits); the learned
     * log standard deviations are shared by every row, so theirs accumulate.
     */
    void CollectActorGradients(std::size_t row)
    {
        float* const rowGradients = &outputGradients_[row * outputSize_];
        std::size_t const gaussian = distribution_.GaussianSize();
        std::size_t const bernoulli = distribution_.BernoulliSize();
        for (std::size_t component = 0; component < gaussian; ++component)
        {
            float const meanGradient = distribution_.MeanGradients()[component];
            rowGradients[component] = meanGradient;
            statistics_.actorDerivativeL1 += std::abs(meanGradient);
            float const logStdGradient = distribution_.LogStdGradients()[component];
            logStdGradients_[component] += logStdGradient;
            statistics_.logStdGradientL1 += std::abs(logStdGradient);
        }
        for (std::size_t component = 0; component < bernoulli; ++component)
        {
            float const logitGradient = distribution_.BernoulliGradients()[component];
            rowGradients[gaussian + component] = logitGradient;
            statistics_.actorDerivativeL1 += std::abs(logitGradient);
        }
        for (std::size_t logit = 0; logit < distribution_.CategoricalLogits(); ++logit)
        {
            float const logitGradient = distribution_.CategoricalGradients()[logit];
            rowGradients[gaussian + bernoulli + logit] = logitGradient;
            statistics_.actorDerivativeL1 += std::abs(logitGradient);
        }
    }

    void ForwardCritic()
    {
        if constexpr (HasSequenceCritic<Models>::value)
        {
            if (criticStateSize_ != 0)
            {
                models_.CriticForwardSequences(batchCritics_.data(), batchCriticStates_.data(),
                    settings_.minibatch, batchValues_.data());
                return;
            }
        }
        models_.CriticForward(batchCritics_.data(), settings_.minibatch, batchValues_.data());
    }

    /** @brief Squared error to the value target on every row, mean over them, one critic step. */
    void TrainCritic(std::size_t criticRows)
    {
        ForwardCritic();
        std::fill(valueGradients_.begin(), valueGradients_.end(), 0.F);
        for (std::size_t row = 0; row < settings_.minibatch; ++row)
        {
            auto const* const transition = batchRows_[row];
            if (transition == nullptr)
            {
                continue;
            }
            // The output, the target and the baseline, all in the critic's scale.
            core::ValueError<float> const error = core::EvaluateValueError(batchValues_[row],
                CriticScale(transition->valueTarget), static_cast<float>(collectionScale_.Normalize(transition->value)), settings_.valueClip);
            // A finite error can still overflow once doubled or squared: refused before the models see it.
            if (!std::isfinite(error.error) || !std::isfinite(error.loss) || !std::isfinite(error.gradient))
            {
                throw std::runtime_error("PPOKit hosted trainer: non-finite value error");
            }
            statistics_.valueLoss += error.loss;
            clippedValues_ += error.clipped ? 1 : 0;
            float const gradient = error.gradient / static_cast<float>(criticRows);
            valueGradients_[row] = gradient;
            statistics_.criticDerivativeL1 += std::abs(gradient);
        }
        models_.CriticBackwardAndStep(valueGradients_.data());
    }

    /** @brief A value of the environment's scale in the critic's (itself without value normalization). */
    float CriticScale(float value) const noexcept
    {
        return static_cast<float>(valueNormalizer_.Normalize(value));
    }

    /**
     * @brief Value normalization: the targets of the member rows join the statistics before
     *        the first epoch, so that the critic learns, and the next baselines read, one scale.
     */
    void PublishValueTargets()
    {
        if (!valueNormalizer_.Enabled())
        {
            return;
        }
        collectionScale_ = valueNormalizer_;
        for (std::size_t member = 0; member < rollout_.MemberCount(); ++member)
        {
            valueNormalizer_.Observe(rollout_[rollout_.Member(member)].valueTarget);
        }
        valueNormalizer_.Publish();
    }

    /**
     * @brief Reports the approximate KL of the update: the mean of its terms over the actor samples.
     * @details Each term is the common estimate r - 1 - log r (core::ApproximateKl), computed
     * and summed in double: in float, r - 1 - log r loses every digit near r = 1, where a
     * healthy update lives. Only the reported statistic uses it; the KL guard compares the
     * sampled KL, which is unchanged.
     * @param actorSamples Learnable rows the update trained the actor on (0: nothing to report).
     */
    void ReportApproximateKl(std::size_t actorSamples) noexcept
    {
        if (actorSamples != 0)
        {
            statistics_.approximateKl = static_cast<float>(approximateKlSum_ / static_cast<double>(actorSamples));
        }
    }

    /** @brief Mean deviation of the Gaussian actions after the common update has finished (0 without any). */
    void MeasureActionStd()
    {
        std::size_t const gaussian = distribution_.GaussianSize();
        if (gaussian == 0)
        {
            return;
        }
        float deviation = 0.F;
        for (std::size_t component = 0; component < gaussian; ++component)
        {
            deviation += std::exp(models_.LogStd(component));
        }
        statistics_.actionStdMean = deviation / static_cast<float>(gaussian);
    }

    Models& models_;
    Random& random_;
    TeamPpoSettings settings_;
    std::size_t observationSize_;
    std::size_t actionSize_;
    /** @brief Joint distribution of one agent's action, bound row by row. */
    heads::ActionDistribution<float> distribution_;
    std::size_t outputSize_;
    Rollout rollout_;
    PpoUpdateEngine updateEngine_;
    std::vector<float const*> batchInputs_;
    std::vector<float const*> batchCritics_;
    std::vector<typename Rollout::Row*> batchRows_;
    std::vector<float> batchOutputs_;
    std::vector<float> outputGradients_;
    /** @brief Log standard deviation of each Gaussian component, read from the models before use. */
    std::vector<float> logStd_;
    std::vector<float> logStdGradients_;
    std::vector<float> batchValues_;
    std::vector<float> valueGradients_;
    std::vector<float> teamOutputs_;
    /** @brief Rows, actor outputs and log-probabilities of PublishObservationStatistics. */
    std::vector<float const*> normalizationRows_;
    std::vector<float> normalizationOutputs_;
    std::vector<double> normalizationLogProbabilities_;
    TeamUpdateStatistics statistics_;
    /** @brief Sum of the approximate KL terms of the update in progress (ReportApproximateKl). */
    double approximateKlSum_ = 0.0;
    HostedUpdateHooks hooks_;
    TeamDiagnostics* diagnostics_ = nullptr;
    std::uint64_t updates_ = 0;
    /** @brief Run update count minus this trainer's (ResumeSchedules): the schedules follow the run. */
    std::int64_t scheduleOffset_ = 0;
    bool pending_ = false;
    /** @brief HoldRollout. */
    bool held_ = false;
    /** @brief The last update threw and was undone; its rollout is still held (UpdateFailed). */
    bool updateFailed_ = false;
    /** @brief UpdatedValues before the update in progress (BeginUpdate), restorable until it completes. */
    UpdatedState beforeUpdate_;
    /** @brief Steps of a sequence of a team with memory; 0: rows are shuffled one by one. */
    std::size_t sequenceLength_ = 0;
    /** @brief The client's recorded actor states, `actorStateSize_` values per row of the rollout. */
    float const* actorStates_ = nullptr;
    std::size_t actorStateSize_ = 0;
    /** @brief Per row of the minibatch: the state it starts from, or null when it continues the row before. */
    std::vector<float const*> batchStates_;
    /** @brief Critic state at the last committed boundary, the next boundary and every row in between. */
    std::size_t criticStateSize_ = 0;
    std::vector<float> criticStart_, criticEnd_, criticStates_;
    std::vector<float> criticPeek_, criticPeekNext_;
    std::vector<float const*> criticStepInputs_, criticStepStates_, batchCriticStates_;
    std::vector<float> criticStepValues_;
    /** @brief The sequences of the rollout that hold a member row (ListSequences). */
    std::vector<std::size_t> sequences_;
    /** @brief Rows of the sequence minibatches trained by the update in progress. */
    std::size_t sequenceRowsTrained_ = 0;
    /** @brief Statistics of the critic's targets (TeamPpoSettings::valueNormalization). */
    core::ValueNormalizer valueNormalizer_;
    /** @brief The scale the critic had when it gave the values of the rollout: valueClip measures its move from them. */
    core::ValueNormalizer collectionScale_;
    /** @brief Entropy coefficient of the update in progress (the schedule's). */
    float entropyCoefficient_;
    /** @brief Critic rows whose value clipping held them, in the update in progress. */
    std::size_t clippedValues_ = 0;
};

} // namespace ppokit::runtime
