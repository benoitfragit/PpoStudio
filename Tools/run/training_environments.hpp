// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Tools/run/training_environments.hpp
 * @brief The environments a training steps together, their seeds and their threads.
 */
#pragma once

#include "opponents.hpp"
#include "run_setup.hpp"
#include "step_signals.hpp"
#include "training_state.hpp"
#include "ppokit/environment/python_game.hpp"
#include "ppokit/environment/python_requests.hpp"
#include "ppokit/runtime/observers.hpp"
#include "ppokit/runtime/potential_shaping.hpp"
#include "ppokit/runtime/reward_ledger.hpp"
#include "ppokit/runtime/step_pool.hpp"
#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace ppokit::tools {

/**
 * @brief Seed of environment `index` of a training run.
 * @details Environment 0 keeps the run's seed: a run of one environment is the run it always
 * was. The others take a seed derived from it and their index (the SplitMix64 finalizer), so
 * that environments of neighbouring seeds do not replay each other's episodes.
 */
inline std::uint64_t EnvironmentSeed(std::uint64_t seed, std::size_t index) noexcept
{
    if (index == 0)
    {
        return seed;
    }
    std::uint64_t mixed = seed + 0x9E3779B97F4A7C15ULL * static_cast<std::uint64_t>(index);
    mixed = (mixed ^ (mixed >> 30)) * 0xBF58476D1CE4E5B9ULL;
    mixed = (mixed ^ (mixed >> 27)) * 0x94D049BB133111EBULL;
    return mixed ^ (mixed >> 31);
}

/**
 * @brief Seed of the environments of a run resumed at update `update` (0: a fresh run, whose
 *        environments start from `seed`).
 * @details An environment starts its episodes again from its seed: a resume with the seed of
 * the first start would collect the first episodes of the run again. Two mixes, so that no
 * resume takes the seed of another environment of the run; 32 bits, as every game accepts.
 */
inline std::uint64_t ResumedSeed(std::uint64_t seed, std::uint64_t update) noexcept
{
    constexpr std::size_t remix = 1;
    constexpr unsigned kept = 32;
    return update == 0 ? seed : EnvironmentSeed(EnvironmentSeed(seed, static_cast<std::size_t>(update)), remix) >> kept;
}

/** @brief One environment of a training run: its instance, the buffers of its steps and where its episode stands. */
struct TrainedEnvironment final
{
    TrainedEnvironment(RunSetup const& setup, std::uint64_t seed)
        : environment(setup.environment, setup.project.root, seed), signals(setup.environment->Info(), setup.task),
          acted(setup.environment->Info().agentCapacity, 0),
          shaping(PotentialChannels(setup.task), setup.environment->Info().agentCapacity, setup.settings.gamma)
    {
    }

    /** @brief Per reward channel: whether task.json makes it a potential (runtime/potential_shaping.hpp). */
    static std::vector<bool> PotentialChannels(schema::TaskSchema const& task)
    {
        std::vector<bool> potential;
        for (schema::RewardChannel const& channel : task.rewards) potential.push_back(channel.potential);
        return potential;
    }

    environment::Environment environment;
    StepSignals signals;
    /** @brief Agents that acted in the episode in progress: the reward ledger closes their episodes at its end. */
    std::vector<std::uint8_t> acted;
    /** @brief The next step starts an episode (JSBSim resumes at a new episode: the reset waits for that step). */
    bool needsReset = true;
    /** @brief How the last step ended. */
    runtime::StepEnd end = runtime::StepEnd::Running;
    /** @brief A curriculum stage chosen while the episode was running waits for its end. */
    bool stagePending = false;
    /** @brief Number of the curriculum stage change the episode in progress began under. */
    std::uint64_t episodeStage = 0;
    /** @brief The curriculum stage last given to the instance (ApplyCurriculumStage), empty before any. */
    std::string appliedStage;
    /** @brief The curriculum stage the episode in progress is played at: appliedStage when it began. */
    std::string playedStage;
    /** @brief Potential-based shaping of the channels task.json marks as potentials (none: nothing). */
    runtime::PotentialShaping shaping;
};

/** @brief The environments of a training as its loop sees them between two rollouts, whoever steps them. */
class TrainedEnvironments
{
public:
    TrainedEnvironments() = default;
    TrainedEnvironments(TrainedEnvironments const&) = delete;
    TrainedEnvironments& operator=(TrainedEnvironments const&) = delete;
    virtual ~TrainedEnvironments() = default;

    virtual std::size_t Count() const noexcept = 0;
    /** @brief The training state of every environment, environment 0 first. */
    virtual std::vector<std::string> TrainingStates() const = 0;
    /**
     * @brief Weights of the reward channels of every environment.
     * @param previous Weights in force: put back in the environments already changed when one refuses.
     */
    virtual void SetWeights(std::vector<double> const& weights, std::vector<double> const& previous) = 0;
    /**
     * @brief The curriculum stage of every environment, at once: the caller starts new episodes
     *        everywhere before the next step (an update boundary, a campaign's promotion).
     */
    virtual void ApplyStage(std::string const& name, std::string const& payload) = 0;
    /** @brief Forgets the episodes in progress, abandoned between two rollouts: `ledger` adds their rewards to no episode. */
    virtual void AbandonEpisodes(runtime::RewardLedger& ledger) = 0;

    /** @brief The opponents of a self-play training; none otherwise. */
    std::unique_ptr<tools::Competition> competition;
};

/**
 * @brief The environments a training run steps together, and the threads that step them.
 * @details Every environment has its own instance and buffers; a reset or a step of one
 * touches nothing of another, so they may run on several threads (StepPool) without any lock.
 * What reads or changes several of them (the learner, the journal, the curriculum, the
 * observers) runs on the caller's thread, between two steps, in environment order.
 * Environments are created and destroyed one at a time, on the caller's thread.
 *
 * Threads: a given number of them step the environments from the first step on. When the
 * number is left to the run ("auto"), the first steps run on the caller's thread and are
 * timed: the threads are created only if they would save more than they cost (ChooseThreads).
 * The choice changes the speed and no result.
 *
 * The environments of a Python game each have a process that works for them: "auto" keeps them on
 * the caller's thread, which asks all of them before it waits for the first (python_requests.hpp).
 *
 * Environments of a library that does not declare parallel instances may share state: they
 * take turns on the caller's thread, in an order that does not depend on the environment the
 * observers watch (every step, the observers, then every begin_step).
 *
 * Curriculum: a stage always applies between two episodes. A change decided at an update
 * boundary applies to every environment at once (the caller abandons the episodes in
 * progress); a change decided when an episode ends applies at once to the environments
 * between two episodes, and to each other one when its own episode ends. An episode that
 * began under an earlier stage does not count for the promotion of the new one
 * (CountsForStage).
 */
class TrainingEnvironments final : public TrainedEnvironments
{
public:
    /**
     * @param seed Seed of environment 0; the others derive theirs (EnvironmentSeed).
     * @param threads Threads that step the environments, the caller's included; one when the
     *        library does not declare parallel instances.
     * @param measured The threads are used only if the first steps show that they pay ("auto").
     * @param first Number in the training of the first of these environments.
     */
    TrainingEnvironments(RunSetup const& setup, std::uint64_t seed, std::size_t count, std::size_t threads,
        bool measured, std::size_t first = 0)
        : threads_(std::min(threads, count)), takeTurns_(setup.environment->Info().parallelInstances == 0)
    {
        if (takeTurns_ && threads_ != 1)
        {
            throw std::logic_error("environments that may share state step on one thread");
        }
        bool const python = environment::IsPythonGame(setup.environment->Path());
        measuring_ = measured && threads_ > 1 && !python;
        asksFirst_ = python && count > 1 && (measured || threads_ == 1);
        if (threads_ > 1 && !measuring_ && !asksFirst_)
        {
            pool_ = std::make_unique<runtime::StepPool>(count, threads_);
        }
        environments_.reserve(count);
        for (std::size_t index = 0; index < count; ++index)
        {
            environments_.push_back(std::make_unique<TrainedEnvironment>(setup, EnvironmentSeed(seed, first + index)));
        }
    }

    std::size_t Count() const noexcept override { return environments_.size(); }
    /** @brief Threads that step the environments now, the caller's included. */
    std::size_t Threads() const noexcept { return pool_ ? pool_->Threads() : 1; }
    /** @brief Threads the run takes if the first steps show that they pay; 0 when nothing is left to choose. */
    std::size_t ThreadsConsidered() const noexcept { return measuring_ ? threads_ : 0; }
    TrainedEnvironment& At(std::size_t index) { return *environments_[index]; }
    TrainedEnvironment const& At(std::size_t index) const { return *environments_[index]; }

    void SetLearning(bool learning)
    {
        for (auto const& entry : environments_) entry->environment.SetLearning(learning);
    }

    std::vector<std::string> TrainingStates() const override
    {
        std::vector<std::string> states;
        states.reserve(environments_.size());
        for (auto const& entry : environments_) states.push_back(entry->environment.TrainingState());
        return states;
    }

    /**
     * @brief Gives every environment the state saved for it; an environment the saved run did
     *        not have starts from the empty state, as in a fresh run.
     */
    void RestoreTrainingStates(TrainingStateEnvelope const& state)
    {
        environments_[0]->environment.RestoreTrainingState(state.environment);
        for (std::size_t index = 1; index < environments_.size(); ++index)
        {
            bool const saved = index - 1 < state.otherEnvironments.size();
            environments_[index]->environment.RestoreTrainingState(
                saved ? state.otherEnvironments[index - 1] : std::string{});
        }
    }

    /** @brief A fresh run: every environment forgets what it may have read of an earlier one. */
    void ForgetTrainingStates()
    {
        for (auto const& entry : environments_) entry->environment.RestoreTrainingState({});
    }

    void SetWeights(std::vector<double> const& weights, std::vector<double> const& previous) override
    {
        for (std::size_t index = 0; index < environments_.size(); ++index)
        {
            try
            {
                environments_[index]->environment.SetWeights(weights.data());
            }
            catch (...)
            {
                for (std::size_t changed = 0; changed < index; ++changed)
                {
                    environments_[changed]->environment.SetWeights(previous.data());
                }
                throw;
            }
        }
        // The last potential was reported with the old weight: shaping starts again from the
        // next state, as at the start of an episode (a term that depends on that state alone).
        for (auto& entry : environments_)
        {
            entry->shaping.Reset();
        }
    }

    void ApplyStage(std::string const& name, std::string const& payload) override
    {
        ++stage_;
        for (auto const& entry : environments_)
        {
            entry->environment.ApplyCurriculumStage(name, payload);
            entry->appliedStage = name;
            entry->stagePending = false;
        }
    }

    /**
     * @brief A stage decided when an episode ended: at once for the environments between two
     *        episodes, at the end of its own episode for each other one (ApplyPendingStage).
     */
    void ChangeStage(std::string const& name, std::string const& payload)
    {
        ++stage_;
        for (auto const& entry : environments_)
        {
            entry->stagePending = !entry->needsReset;
            if (entry->needsReset)
            {
                entry->environment.ApplyCurriculumStage(name, payload);
                entry->appliedStage = name;
            }
        }
    }

    /** @brief Gives an environment whose episode just ended the stage that was waiting for it. */
    void ApplyPendingStage(TrainedEnvironment& entry, std::string const& name, std::string const& payload)
    {
        if (entry.stagePending && entry.needsReset)
        {
            entry.environment.ApplyCurriculumStage(name, payload);
            entry.appliedStage = name;
            entry.stagePending = false;
        }
    }

    /** @brief Whether the episode an environment just ended began under the stage now in force. */
    bool CountsForStage(TrainedEnvironment const& entry) const noexcept { return entry.episodeStage == stage_; }

    /** @brief Every environment starts an episode at its next step (the episodes in progress are abandoned). */
    void RestartEpisodes() noexcept
    {
        for (auto const& entry : environments_)
        {
            std::fill(entry->acted.begin(), entry->acted.end(), std::uint8_t{0});
            entry->shaping.Reset();
            entry->needsReset = true;
        }
    }

    void AbandonEpisodes(runtime::RewardLedger& ledger) override
    {
        std::size_t stream = 0;
        for (auto const& entry : environments_)
            for (std::size_t agent = 0; agent < entry->acted.size(); ++agent) ledger.AbandonEpisode(stream++);
        RestartEpisodes();
    }

    /**
     * @brief Potential channels become gamma Phi(s') - Phi(s), after a step and before the learner and the ledger read them.
     */
    void ShapeRewards()
    {
        for (auto const& entry : environments_)
        {
            if (!entry->shaping.Enabled()) return;
            StepSignals& signals = entry->signals;
            entry->shaping.Apply(signals.rewards.data(), signals.channels.data(), signals.currentAvailable.data(),
                signals.available.data(), entry->end);
        }
    }

    /** @brief Starts an episode in every environment whose last one ended, or that has none yet. */
    void ResetEnded()
    {
        bool any = false;
        for (auto const& entry : environments_)
        {
            if (entry->needsReset)
            {
                entry->episodeStage = stage_;
                entry->playedStage = entry->appliedStage;
                any = true;
            }
        }
        if (any)
        {
            if (asksFirst_)
            {
                for (auto const& entry : environments_)
                {
                    if (entry->needsReset) environment::AskReset(entry->environment);
                }
            }
            RunOnEach(&ResetOne);
        }
    }

    /**
     * @brief One step of every environment from its `signals.action`, then what each one acts
     *        on next (begin_step) when its episode goes on.
     * @param observers Called with the step of environment `observed`, between its step and its
     *        begin_step, on the caller's thread.
     * @param observed The environment the observers watch; none when it is not below Count().
     */
    void Step(runtime::ObserverSet& observers, std::size_t observed)
    {
        bool const watching = observed < environments_.size();
        // Environments that take turns prepare their next step after the observers, whichever is watched.
        observed_ = takeTurns_ ? AllWait : observed;
        if (measuring_)
        {
            MeasureStep();
        }
        else
        {
            if (asksFirst_)
            {
                for (auto const& entry : environments_)
                {
                    environment::AskStep(entry->environment, entry->signals.Commands());
                }
            }
            RunOnEach(&StepOne);
        }
        for (auto const& entry : environments_)
        {
            entry->needsReset = runtime::EndsEpisode(entry->end);
        }
        if (watching)
        {
            observers.Notify(environments_[observed]->signals.Observed());
        }
        for (std::size_t index = 0; index < environments_.size(); ++index)
        {
            TrainedEnvironment& entry = *environments_[index];
            if ((takeTurns_ || index == observed) && !entry.needsReset)
            {
                BeginNextStep(entry);
            }
        }
    }

private:
    /** @brief StepPool job: the reset of environment `index`, when it needs one. */
    static void ResetOne(void* context, std::size_t index)
    {
        TrainedEnvironment& entry = *static_cast<TrainingEnvironments*>(context)->environments_[index];
        if (entry.needsReset)
        {
            entry.signals.Reset(entry.environment);
        }
    }

    /**
     * @brief StepPool job: the step of environment `index`, then its begin_step. An environment
     *        that waits (the watched one, or all of them: observed_) stops after its step: the
     *        observers see it first (Step).
     */
    static void StepOne(void* context, std::size_t index)
    {
        TrainingEnvironments& self = *static_cast<TrainingEnvironments*>(context);
        TrainedEnvironment& entry = *self.environments_[index];
        StepSignals& signals = entry.signals;
        entry.end = entry.environment.Step(signals.Commands(), signals.observation.data(), signals.available.data(),
            signals.World(), signals.rewards.data(), signals.channels.data());
        bool const waits = self.observed_ == AllWait || index == self.observed_;
        if (!waits && !runtime::EndsEpisode(entry.end))
        {
            BeginNextStep(entry);
        }
    }

    /** @brief Runs a job on every environment: a plain loop on one thread, the pool on several. */
    void RunOnEach(runtime::StepPool::Job job)
    {
        if (pool_)
        {
            pool_->Run(job, this);
            return;
        }
        for (std::size_t index = 0; index < environments_.size(); ++index)
        {
            job(this, index);
        }
    }

    /** @brief One of the first steps of a run that chooses its threads: on the caller's thread, timed. */
    void MeasureStep()
    {
        auto const start = std::chrono::steady_clock::now();
        RunOnEach(&StepOne);
        fastestStep_ = std::min(fastestStep_, std::chrono::steady_clock::now() - start);
        if (++measuredSteps_ == MeasuredSteps)
        {
            ChooseThreads();
        }
    }

    /**
     * @brief Takes the threads when they would save more than they cost.
     * @details On `threads_` threads the steps of the environments take about 1/threads_ of the
     * time they take one after the other. The fastest of the measured steps is the one that
     * counts: it is not lengthened by whatever else the machine was doing, and a step that
     * pays at its fastest always pays.
     */
    void ChooseThreads()
    {
        measuring_ = false;
        auto const saved = fastestStep_ - fastestStep_ / static_cast<std::int64_t>(threads_);
        // In tenths of a microsecond: the steps of a small environment take less than one.
        std::ostringstream shown;
        shown << std::fixed << std::setprecision(1)
              << std::chrono::duration<double, std::micro>(fastestStep_).count();
        std::string const microseconds = shown.str();
        if (saved < WorthThreads)
        {
            std::cout << "Collection stays on one thread: a step of the " << environments_.size()
                      << " environments takes " << microseconds << " us, too little for threads to pay." << std::endl;
            return;
        }
        pool_ = std::make_unique<runtime::StepPool>(environments_.size(), threads_);
        std::cout << "Collection goes on on " << threads_ << " threads: a step of the " << environments_.size()
                  << " environments takes " << microseconds << " us." << std::endl;
    }

    /** @brief The state the agents of a continuing episode act on next (see StepSignals::Step). */
    static void BeginNextStep(TrainedEnvironment& entry)
    {
        StepSignals& signals = entry.signals;
        entry.environment.BeginStep(signals.observation.data(), signals.available.data(), signals.World());
    }

    /** @brief Value of observed_ when every environment waits for the observers before its begin_step. */
    static constexpr std::size_t AllWait = std::numeric_limits<std::size_t>::max();

    /** @brief Steps timed before a run chooses its threads. */
    static constexpr std::size_t MeasuredSteps = 64;
    /**
     * @brief What threads must save at each step to be taken: well above what handing the
     *        steps to them costs (about a microsecond when they are awake, tens when asleep).
     */
    static constexpr std::chrono::microseconds WorthThreads{25};

    std::vector<std::unique_ptr<TrainedEnvironment>> environments_;
    /** @brief Threads the environments step on when there are several of them (the size of the pool). */
    std::size_t threads_;
    /** @brief The threads beyond the caller's; none while the environments step on the caller's thread. */
    std::unique_ptr<runtime::StepPool> pool_;
    /** @brief The first steps are being timed to choose the threads (MeasureStep). */
    bool measuring_ = false;
    std::size_t measuredSteps_ = 0;
    std::chrono::steady_clock::duration fastestStep_ = std::chrono::steady_clock::duration::max();
    /** @brief Python games on the caller's thread: every request is sent before the first answer is read. */
    bool asksFirst_ = false;
    /** @brief The environments may share state (no parallel instances declared): see the class comment. */
    bool takeTurns_;
    /** @brief Environment watched during the step in progress, or AllWait (read by the step jobs). */
    std::size_t observed_ = 0;
    /** @brief Number of curriculum stage changes so far (see CountsForStage). */
    std::uint64_t stage_ = 0;
};

} // namespace ppokit::tools
