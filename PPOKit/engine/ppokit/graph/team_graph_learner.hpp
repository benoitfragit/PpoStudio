// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief MAPPO team learner of declarative projects: task.json and network.json, no client code.
 * @details One rollout of agentCapacity rows (task.json "agents" max): the shared actor acts
 * for every agent of the episode, the centralized critic reads what network.json's
 * "team_critic" section builds from one actor block of the whole team (ppokit/schema:
 * TeamCriticSpec). HostedTrainer runs the PPO update; TeamGraphModels holds the graphs and
 * their Adam optimizers.
 *
 * The members of an episode are the agents present at its first step: an agent that is not
 * available afterwards was destroyed (it still shares the return and trains the critic), a
 * row that was never present is absent (left out of everything). The team may change size
 * from one episode to the next (a curriculum stage), not within one. An episode ends with
 * the step that Observe reports as terminated or truncated; a host that resets its
 * simulation without such a step (between two rollouts) calls RestartEpisode.
 *
 * @code
 * TeamGraphLearner learner(task, graphs, plan.ppo.Settings(), plan.ppo.RolloutSteps());
 * learner.Act(observations, available, actions, false);        // agentCapacity rows
 * // ... environment step ...
 * bool const updated = learner.Observe(observations, available, rewards, end);
 * @endcode
 *
 * Several environments stepped together (the constructor's `environments`): each holds its
 * own team and its own episode, and the rollout keeps one row per environment, agent and
 * step (environments x agentCapacity trajectories of teamSteps / environments steps), so an
 * update trains on as many rows as with one environment. Act and Observe then take one
 * buffer per environment, in environment order. Sampling draws in that order, and no
 * advantage trace crosses two environments.
 *
 * Actor memory (GRU or LSTM, Recurrent()): the learner holds the state of the actor
 * for every agent of every environment. An episode starts from cleared states; each sampled
 * step starts from the states the previous one left, which are recorded with it; the critic
 * input of the next observations is computed from the states after the step without moving
 * them. An update then trains the actor on sequences of `sequenceLength` consecutive steps of
 * each agent (HostedTrainer::UseActorSequences): with unchanged weights it recomputes the
 * log-probabilities of the collection bit for bit. An agent that is absent for some steps loses
 * its memory: it acts again from a cleared state. The deterministic actions (a policy) keep
 * their own states: StartEpisodes clears them, and an agent that appears starts from a cleared
 * one. The centralized critic reads the actor block named by "team_critic", which may follow
 * the memory of the actor. Its optional memory (CriticRecurrent) follows every member through
 * the steps of the episode, including steps when that member does not act. HostedTrainer
 * computes the critic states in order before an update and carries them across rollouts.
 * Neither memory is saved: the host opens new episodes after a load.
 *
 * Every buffer is allocated at construction: a team step never allocates. Not thread-safe.
 */
#pragma once

#include "ppokit/artifacts/artifact.hpp"
#include "ppokit/core/ppo_settings.hpp"
#include "ppokit/graph/dynamic_range_node.hpp"
#include "ppokit/graph/team_graph_models.hpp"
#include "ppokit/runtime/hosted_trainer.hpp"
#include "ppokit/schema/block_graph_schema.hpp"
#include "ppokit/schema/task_schema.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <iosfwd>
#include <optional>
#include <string>
#include <vector>

namespace ppokit::collection {
class TeamExchange;
}

namespace ppokit::graph {

/** @brief The PPO settings of a hosted MAPPO update, from a learner's settings. */
runtime::TeamPpoSettings TeamSettingsOf(core::PpoSettings const& settings) noexcept;

/**
 * @brief Builds the critic input of every member of the team from one actor block of each.
 * @details Own row (zero once destroyed), mean and maximum over the living members (0 when
 * none lives), living members and members over the agent capacity, as TeamCriticSpec says.
 */
class TeamCriticBuilder final
{
public:
    TeamCriticBuilder(schema::TeamCriticSpec const& spec, schema::InputLayout const& critic, std::size_t capacity);

    /**
     * @param features `capacity` rows of `width` values (the actor block of each row).
     * @param members, alive Of each row; alive implies member.
     * @param critics Receives `capacity` rows of the critic input; rows of non-members are zero.
     * @param first Row of `members` and `alive` that holds the team's first agent, when they
     *        list the teams of several environments one after the other.
     */
    void Build(float const* features, std::vector<bool> const& members, std::vector<bool> const& alive,
        float* critics, std::size_t first = 0);

    /** @brief Where a row of the critic input holds the actor block of its own agent. */
    std::size_t OwnOffset() const noexcept { return ownOffset_; }

private:
    static float InverseOf(std::size_t living) noexcept;

    std::size_t width_;
    std::size_t capacity_;
    std::size_t criticSize_;
    std::size_t ownOffset_;
    std::size_t meanOffset_;
    std::size_t maxOffset_;
    std::size_t livingOffset_;
    std::size_t teamOffset_;
    std::vector<float> mean_;
    std::vector<float> maximum_;
};

/** @brief Shared-actor MAPPO of a team task built from its schemas; see the file comment. */
class TeamGraphLearner final
{
public:
    /**
     * @param task Validated task.json of a team task.
     * @param graphs Validated network.json, with its "team_critic" section.
     * @param settings Learner settings (train.json); its seed seeds the weights and sampling.
     * @param teamSteps Team steps collected per update, all environments together.
     * @param environments Environments stepped together (1: a single environment).
     * @param sequenceLength Consecutive steps either network learns through (training.json
     *        "sequence_length"), from 1 to the minibatch, unused without memory.
     * @throws std::invalid_argument for a task that is not a team task, graphs without
     *         a "team_critic" section, team steps that the environments do not share equally,
     *         or a sequence longer than the minibatch.
     */
    TeamGraphLearner(schema::TaskSchema const& task, schema::BlockGraphSchema const& graphs,
        core::PpoSettings const& settings, std::size_t teamSteps, std::size_t environments = 1,
        std::size_t sequenceLength = DefaultSequenceLength);

    /** @brief Steps of a sequence unless the caller says otherwise: enough to learn a short memory. */
    static constexpr std::size_t DefaultSequenceLength = 16;

    /** @brief True when the actor has a memory. This determines how a policy plays. */
    bool Recurrent() const noexcept { return stateSize_ != 0; }
    /** @brief True when the centralized critic has its own memory. */
    bool CriticRecurrent() const noexcept { return models_.CriticStateSize() != 0; }

    /**
     * @brief The deterministic actions start an episode: the memory they carry is cleared for
     *        every agent. Nothing to do for an actor without memory.
     */
    void StartEpisodes() noexcept;

    /** @brief The trainer refers to the models and the generator: the learner stays in place. */
    TeamGraphLearner(TeamGraphLearner const&) = delete;
    TeamGraphLearner& operator=(TeamGraphLearner const&) = delete;
    TeamGraphLearner(TeamGraphLearner&&) = delete;
    TeamGraphLearner& operator=(TeamGraphLearner&&) = delete;

    std::uint64_t Updates() const noexcept { return updates_; }

    /**
     * @brief The actions of each environment are drawn from a generator of its own from now on, made
     *        from the seed, the updates and the environment (ppokit/graph/environment_random.hpp).
     *        Before the first decision.
     */
    void DrawPerEnvironment() { random_.Environments().Derive(seed_, updates_, environments_); }
    /** @brief The generators of the environments; none without DrawPerEnvironment. */
    EnvironmentGenerators const& EnvironmentRandom() const noexcept { return random_.Environments(); }

    /**
     * @brief Threads the passes of the following updates may share their rows between
     *        (ppokit/graph/parallel.hpp); null, as after construction, for the calling thread alone.
     * @details They change the time an update takes and nothing it computes. They start at
     * the first pass large enough for them: a start-up that throws (memory) fails that update,
     * which is undone as any failed update. `threads` must outlive the learner or be
     * withdrawn (null) first.
     */
    void SetParallel(Parallel* threads) noexcept { parallel_ = threads; }
    /** @brief Environments stepped together. */
    std::size_t Environments() const noexcept { return environments_; }
    runtime::TeamUpdateStatistics const& LastUpdate() const noexcept { return trainer_.LastUpdate(); }
    /** @brief Learning rates and gradient norms of the last update (the models' side of its statistics). */
    TeamOptimizerReport const& LastOptimization() const noexcept { return lastOptimization_; }
    /** @brief Statistics of the value targets (identity while fewer than two were seen). */
    core::ValueNormalizer const& ValueStatistics() const noexcept { return trainer_.ValueStatistics(); }

    /** @brief The observation normalization the actor reads through (task.json "normalize"). */
    core::ObservationNormalizer const& ObservationStatistics() const noexcept { return models_.ObservationStatistics(); }
    runtime::TeamPpoSettings const& Settings() const noexcept { return trainer_.Settings(); }
    /** @brief The settings of the actor learning rate schedule (learning_rate_schedule and its bounds). */
    core::PpoSettings const& ScheduleSettings() const noexcept { return schedule_; }
    TeamGraphModels& Models() noexcept { return models_; }
    /** The caller owns the observer until it is withdrawn at another update boundary. */
    void SetDiagnostics(runtime::TeamDiagnostics* diagnostics);
    /** @brief Observe only records from now on, and a full rollout waits: for a learner that plays for another one. */
    void HoldRollout() noexcept { trainer_.HoldRollout(); }
    bool RolloutFull() const noexcept { return trainer_.RolloutFull(); }
    /** @brief True between two rollouts: nothing collected, nothing pending (save, evaluate). */
    bool AtUpdateBoundary() const noexcept { return trainer_.AtUpdateBoundary(); }
    /**
     * @brief True after an update that failed (a non-finite objective, gradient or value error).
     * @details The learner undid it: in memory, weights, optimizers, statistics and generator
     * are as before the call (the generator after the draws of the rollout, which stays
     * full), and Updates() still counts the last completed update, N. SaveTraining then
     * accepts to write and publishes update N, byte for byte what a save at N wrote (the
     * generator kept at N, before the draws of the failed rollout): a host saves it before
     * it gives up, as it does for a single agent.
     */
    bool UpdateFailed() const noexcept { return trainer_.UpdateFailed(); }
    /**
     * @brief Rows of the rollout being collected, for diagnostics and tests: one stream per
     *        environment and agent (stream = environment x agentCapacity + agent).
     */
    runtime::TeamRollout<float> const& Rollout() const noexcept { return trainer_.RolloutRows(); }

    /**
     * @brief Actions of the agents of the episode, sampled (and recorded) or their means.
     * @param observations agentCapacity rows; rows of absent agents are ignored.
     * @param available Of each row: an agent that acts now.
     * @param actions Receives agentCapacity rows; rows of agents that do not act are zero.
     * @param deterministic True for the means, nothing recorded (between two rollouts only).
     * @throws std::logic_error for a learner of several environments (see the other Act).
     */
    void Act(float const* observations, std::uint8_t const* available, float* actions, bool deterministic);

    /**
     * @brief Actions of the agents of every environment's episode.
     * @param observations, available, actions One buffer per environment, in environment order,
     *        each as the single-environment Act takes it.
     * @param deterministic True for the means (nothing recorded), false to sample.
     */
    void Act(float const* const* observations, std::uint8_t const* const* available, float* const* actions,
        bool deterministic);

    /**
     * @brief Records the step after the sampled actions; updates when the rollout is full.
     * @param observations, available The next decision observations and the agents present.
     * @param rewards Each row's reward (agentCapacity values; ignored for absent rows).
     * @param end The team's episode end.
     * @return True when an update was made.
     * @throws std::logic_error for a learner of several environments (see the other Observe).
     */
    bool Observe(float const* observations, std::uint8_t const* available, double const* rewards,
        runtime::StepEnd end);

    /**
     * @brief Records the step every environment made after the sampled actions.
     * @param observations, available, rewards One buffer per environment, in environment order.
     * @param ends The episode end of each environment's team.
     * @return True when an update was made.
     * @throws std::runtime_error when the update this step triggers fails; it is then undone
     *         (UpdateFailed).
     */
    bool Observe(float const* const* observations, std::uint8_t const* const* available,
        double const* const* rewards, runtime::StepEnd const* ends);

    /**
     * @brief The update of a rollout whose steps were collected elsewhere
     *        (ppokit/collection/team_exchange.hpp): what Observe does once the last step fills it.
     * @throws std::logic_error when the rollout is not full; std::runtime_error when the update
     *         fails: it is then undone (UpdateFailed).
     */
    void Update();

    /**
     * @brief Forgets the episodes in progress: the host reset its simulations between two
     *        rollouts (a curriculum stage). The agents present at the next Act are the members
     *        of new episodes, which may be other teams.
     *        The deterministic actions start new episodes too (StartEpisodes).
     * @throws std::logic_error during a rollout: the steps already collected would then join
     *         two episodes without an end between them.
     */
    void RestartEpisode();

    /**
     * @brief Actor outputs of the last actor pass this learner ran, one row of
     *        Models().OutputSize() values per agent row (Gaussian means, then Bernoulli
     *        logits, then categorical logits: heads::ActionDistribution::RowOutputs).
     * @details Read-only, for inspection tools (the decision X-ray). The rows are those of the
     * last sampled Act, Observe or PeekCritic, and of the last deterministic Act of an actor
     * with memory. The deterministic Act of an actor without memory computes its outputs
     * inside the trainer and leaves these rows as they were: call PeekCritic on the same
     * observations to read them. Rows of agents that were not given are zero.
     * @return Environments() x agentCapacity rows, in environment then agent order.
     */
    float const* Means() const noexcept { return means_.data(); }

    /**
     * @brief Values of the centralized critic for one state of the team, in the unit of the
     *        returns, without recording anything: no rollout row, no random number, no memory
     *        and no episode of the learner changes.
     * @details The team comes from the caller. A recurrent critic sees the history of the
     * sampled steps already observed, excluding any pending action. If the actor also has
     * memory, its features start from the same point. The output is de-normalized (ValueStatistics): with
     * training.json "value_normalization" the critic learns normalized targets, and its raw
     * output is not a return. Means() then holds the actor outputs of these observations.
     * @param observations agentCapacity rows of observations.
     * @param available Per agent row: non-zero when the agent is alive in this state.
     * @param members Per agent row: non-zero for the members of the episode (the agents
     *        present at its first step), which a destroyed agent remains; null when the
     *        available agents are the whole team.
     * @param values Receives agentCapacity values; 0 for a row that is not a member.
     * @param inputs Receives agentCapacity rows of the critic input (task.json "critic"), zero
     *        for a row that is not a member; null to leave them out.
     * @throws std::logic_error for a learner of several environments or a feed-forward critic
     *         with a recurrent actor (the original single-state inspection path).
     * @throws std::invalid_argument for an available agent that is not a member.
     */
    void PeekCritic(float const* observations, std::uint8_t const* available, std::uint8_t const* members,
        float* values, float* inputs);

    /**
     * @brief Writes the training state (resumable): networks, both Adams, generator, updates.
     * @throws std::logic_error during a rollout. After a failed update (UpdateFailed) it writes
     *         update N, the last completed one, byte for byte what a save at N wrote: the
     *         rollout that update could not learn from, and the draws it made, are not part of it.
     */
    void SaveTraining(std::filesystem::path const& path, artifacts::ArtifactIdentity const& identity);

    /** @brief Writes the actor alone, for evaluation and inference. */
    void SavePolicy(std::filesystem::path const& path, artifacts::ArtifactIdentity const& identity);

    /**
     * @brief Resumes from a training state of the same networks; unchanged on failure.
     * @return The header of the checkpoint, read with the bytes loaded (one opening of the file).
     * @throws artifacts::ArtifactMismatch for other networks; std::runtime_error for a
     *         policy or a damaged file.
     */
    artifacts::ArtifactHeader LoadTraining(
        std::filesystem::path const& path, artifacts::ArtifactIdentity const& expected);

    /**
     * @brief Loads the actor of a policy or training checkpoint.
     * @return The header of the checkpoint, read with the bytes loaded (one opening of the file).
     */
    artifacts::ArtifactHeader LoadPolicy(
        std::filesystem::path const& path, artifacts::ArtifactIdentity const& expected);

private:
    /** @brief Shares the environments of a rollout between learners: it reads and fills what follows. */
    friend class collection::TeamExchange;

    /** @brief The agent capacity of a team task whose graphs build the critic input. */
    static std::size_t RequireTeam(schema::TaskSchema const& task, schema::BlockGraphSchema const& graphs);

    /** @brief The environments share the team steps of a rollout equally. */
    static std::size_t RequireEnvironments(std::size_t teamSteps, std::size_t environments);

    /**
     * @brief The settings of the models: they reserve a whole minibatch, which never holds more than the `rows` of a
     *        rollout. A learner that only plays has a rollout of one step.
     */
    static core::PpoSettings ModelSettings(core::PpoSettings settings, std::size_t rows) noexcept;

    void RequireSingleEnvironment() const;

    /** @brief " of environment e" when several environments step together, for error messages. */
    std::string EnvironmentName(std::size_t environment) const;

    /** @brief The members of an environment's episode are the agents present at its first step. */
    void BeginEpisode(std::size_t environment, std::uint8_t const* available);

    /** @brief Row pointers and the living members of one environment; an agent cannot join a running episode. */
    void ReadTeam(std::size_t environment, float const* observations, std::uint8_t const* available);

    /** @brief Actor outputs of every row read by ReadTeam, then the critic input of each environment's team. */
    void BuildCritics(runtime::StepEnd const* ends = nullptr, float const* const* actorStates = nullptr);

    /**
     * @brief The observations the actor reads: those of the team or, with SkipsInactiveRows, of its living members.
     * @param ends How the step of each environment ended, after a step; null before one.
     */
    float const* const* ActorRows(runtime::StepEnd const* ends) noexcept;

    /** @brief Actor outputs and features of these rows, one for each agent of each environment. */
    void RunActor(float const* const* observations, float const* const* actorStates);

    /** @brief Names the agent, and its environment when there are several, whose observation a block refuses. */
    [[noreturn]] void RefuseAgent(RefusedRow const& refused) const;

    /** @brief PeekCritic once members_ names the team: critic inputs, then de-normalized values. */
    void PeekTeam(float const* observations, std::uint8_t const* available, float* values, float* inputs);

    /** @brief Gives the step to the trainer, which updates when it fills the rollout. @return True when it did. */
    bool ObserveStep();

    /**
     * @brief Runs an update of the trainer (`update`): its passes may share their rows between the learner's threads.
     * @details The update shuffles with the learner's generator. When it fails, the trainer
     * undoes the models and this puts the generator back where the update found it, so that
     * the learner in memory is as before the call (consistent with the rollout it keeps).
     * After an update, it keeps a copy of the generators for the save after a failure.
     */
    template<typename Body>
    void UpdateGuarded(Body&& update)
    {
        std::mt19937 const generatorBefore = random_.Engine();
        ParallelScope const threads(parallel_);
        try
        {
            update();
            randomAtLastUpdate_ = random_.Engine();
            random_.Environments().MarkUpdate();
        }
        catch (...)
        {
            if (trainer_.UpdateFailed())
            {
                random_.Engine() = generatorBefore;
            }
            throw;
        }
    }

    /** @brief After an update: its number, and the learning rate of the next one. */
    void CountUpdate();

    /** @brief Before the first step of a rollout: whether the diagnostics follow it. */
    void ScheduleDiagnostics();

    /**
     * @brief For the diagnostics, when they are due: the decisions of a rollout collected elsewhere, with
     *        the actor outputs they were drawn from, computed again step after step (an actor with
     *        memory from the states the first step started from).
     */
    void ReplayDecisions();

    /** @brief Rewards and episode end of one environment's rows, as the trainer takes them. */
    void ReadRewards(std::size_t environment, double const* rewards, runtime::StepEnd end);

    runtime::AgentPresence PresenceOf(std::size_t row) const noexcept;

    /**
     * @brief Where the trainer writes the actions of every row: the caller's buffer of a single
     *        environment, or the learner's own rows, delivered afterwards (DeliverActions).
     */
    float* ActionStorage(float* const* actions) noexcept;

    /** @brief Copies each environment's rows of actions into its buffer; nothing to do for a single one. */
    void DeliverActions(float* const* actions) const noexcept;

    /** @brief Means of the available agents, zero elsewhere; nothing recorded or drawn. */
    void ActMeans(float const* const* observations, std::uint8_t const* const* available, float* const* actions);

    /** @brief Storage of an actor with memory: the states of every row, those of the rollout, the sequences. */
    void ReserveMemory(std::size_t stepsPerEnvironment, std::size_t sequenceLength);

    /**
     * @brief After the actor pass of a sampled step (BuildCritics): records the states the
     *        step started from, in the rows of the rollout being filled, then moves the state
     *        of every agent that acts to the one after the step. The memory of the others is
     *        cleared: one that returns starts afresh, as with the deterministic actions
     *        (PlayWithMemory).
     */
    void AdvanceMemory() noexcept;

    /**
     * @brief Deterministic actions of an actor with memory, from the states of the policy:
     *        an agent that was not there at the previous step starts from a cleared state.
     */
    void PlayWithMemory(float* actions);

    /** @brief Clears every memory, after a load: the host opens new episodes. */
    void ClearMemory() noexcept;

    void RequireBoundary(char const* operation) const;

    /**
     * @brief The generator a training checkpoint holds: the one in memory, or after a failed
     *        update the copy kept at the last completed update (randomAtLastUpdate_).
     */
    std::mt19937 const& SavedGenerator() noexcept;

    /** @brief Writes a checkpoint of `kind` atomically; a training one holds SavedGenerator(). */
    void Write(std::filesystem::path const& path, artifacts::ArtifactIdentity const& identity,
        artifacts::ArtifactKind kind);

    /** @brief Loads a checkpoint (all or nothing) and returns its header, read from the same stream. */
    artifacts::ArtifactHeader Read(
        std::filesystem::path const& path, artifacts::ArtifactIdentity const& expected, bool training);

    /** @brief Statistics read with a model (nothing without running normalization). */
    void RestoreObservationStatistics(std::vector<core::RunningMoments> const& statistics, std::string const& source);

    /**
     * @brief The KL-adaptive schedule (core/ppo_schedules.hpp): the actor rate of the next
     *        update from the mean approximate KL of the one just made; the critic's is kept.
     */
    void AdaptActorLearningRate();

    /** @brief The sections after the generator: written only for what is in use. */
    void WriteStabilization(std::ostream& out) const;

    /** @brief What the optional sections of a training checkpoint hold, staged before anything is applied. */
    struct Stabilization final
    {
        std::optional<core::RunningMoments> valueStatistics;
        std::optional<double> actorLearningRate;
        std::vector<std::mt19937> environmentRandom;
    };

    /**
     * @brief Reads the optional sections that end a training checkpoint, then its end (see
     *        GraphLearnerCore: the same sections, the same rules).
     */
    Stabilization ReadStabilization(std::istream& in, std::string const& source) const;

    void ApplyStabilization(Stabilization const& read);

    std::size_t capacity_;
    std::size_t environments_;
    /** @brief Rows of every buffer: environments x capacity, the rows of one environment together. */
    std::size_t rows_;
    std::size_t observationSize_;
    std::size_t criticSize_;
    std::size_t actionSize_;
    std::uint64_t seed_;
    /** @brief The settings of the learning rate schedule (training.json). */
    core::PpoSettings schedule_;
    TeamGraphModels models_;
    runtime::TeamDiagnostics* diagnostics_ = nullptr;
    StandardTeamRandom random_;
    /**
     * @brief The generator as the last completed update (or the construction, or the
     *        checkpoint read) left it. Never used to train: SaveTraining writes it after a
     *        failed update, so that what is published then is update N, byte for byte.
     */
    std::mt19937 randomAtLastUpdate_;
    runtime::HostedTrainer<TeamGraphModels, StandardTeamRandom> trainer_;
    TeamCriticBuilder critics_;
    NodeId featureNode_;
    std::size_t featureWidth_;
    std::vector<bool> members_;
    std::vector<bool> alive_;
    /** @brief Scratch for single-environment inspection without changing the learner's episode. */
    std::vector<bool> peekMembers_;
    std::vector<bool> peekAlive_;
    std::vector<float const*> peekStates_;
    std::vector<float> zeroState_;
    std::vector<runtime::AgentPresence> presence_;
    std::vector<float const*> observationRows_;
    /** @brief ActorRows() of an actor that must not run the agents that do not act. */
    std::vector<float const*> actingRows_;
    std::vector<float const*> criticRows_;
    std::vector<float> means_;
    std::vector<float> features_;
    std::vector<float> criticValues_;
    std::vector<float> rewards_;
    std::vector<runtime::StepEnd> ends_;
    /** @brief Actions of every row when several environments step together (empty for one). */
    std::vector<float> actions_;
    /** @brief Per environment: its next Act opens an episode. */
    std::vector<bool> episodeStarts_;
    /** @brief Values of the state of the actor (0: no memory; the buffers below are then empty). */
    std::size_t stateSize_ = 0;
    /** @brief Steps of a sequence of either network (0: no memory). */
    std::size_t sequenceLength_ = 0;
    /** @brief Per row: the state its next sampled step starts from, and the one the last actor pass gave. */
    std::vector<float> actorState_;
    std::vector<float> nextState_;
    /** @brief Per row: the state of the deterministic actions (a policy), and whether the agent acted last. */
    std::vector<float> playState_;
    std::vector<std::uint8_t> playing_;
    /** @brief Per row of the rollout (team step x rows + row): the state its step started from. */
    std::vector<float> rolloutStates_;
    /** @brief Per row: where its state is in actorState_ and in playState_. */
    std::vector<float const*> stateRows_;
    std::vector<float const*> playRows_;
    std::uint64_t updates_ = 0;
    /** @brief Threads offered to the passes of an update (SetParallel); null for none. */
    Parallel* parallel_ = nullptr;
    TeamOptimizerReport lastOptimization_;
};

} // namespace ppokit::graph
