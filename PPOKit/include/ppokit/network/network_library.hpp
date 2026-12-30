// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file include/ppokit/network/network_library.hpp
 * @brief C++ side of a network DLL (ppokit/network/network_abi.h): load it, then use its
 *        policy or learner as RAII objects. The client never sees the backend.
 *
 * @code
 * // task is the validated schema::TaskSchema of the project.
 * auto const library = ppokit::network::NetworkLibrary::Open("ppokit_graph_network", {}, &task);
 * ppokit::network::Policy policy(library, "projects/T6", "projects/T6/checkpoints/policy.ppokit");
 * policy.StartEpisode();   // at the start of each episode
 * policy.Act(observation, action, true);
 * @endcode
 */
#pragma once

#include "ppokit/network/network_abi.h"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace ppokit::schema { struct TaskSchema; }

namespace ppokit::network {

/**
 * @brief The optional functions that collect apart from learning (network_abi.h), for the agent
 *        count of the task: all of them, or none.
 */
struct CollectionFunctions final
{
    PpokitGraphCollectorCreate create = nullptr;
    decltype(&ppokit_collector_load) load = nullptr;
    decltype(&ppokit_collector_restart_episode) restartEpisode = nullptr;
    decltype(&ppokit_collector_act) act = nullptr;
    decltype(&ppokit_collector_observe) observe = nullptr;
    decltype(&ppokit_collector_full) full = nullptr;
    decltype(&ppokit_collector_segment) segment = nullptr;
    decltype(&ppokit_collector_error) error = nullptr;
    decltype(&ppokit_collector_destroy) destroy = nullptr;
    /** @brief Of a learner of one agent. */
    decltype(&ppokit_learner_snapshot) snapshot = nullptr;
    decltype(&ppokit_learner_merge) merge = nullptr;
    /** @brief Of the learner of a team. */
    decltype(&ppokit_team_learner_snapshot) teamSnapshot = nullptr;
    decltype(&ppokit_team_learner_merge) teamMerge = nullptr;
    decltype(&ppokit_team_learner_update) teamUpdate = nullptr;
};

/** @brief Function table of a loaded network DLL. */
struct NetworkFunctions final
{
    decltype(&ppokit_network_info) info = nullptr;
    decltype(&ppokit_policy_open) policyOpen = nullptr;
    PpokitGraphPolicyOpen graphPolicyOpen = nullptr;
    decltype(&ppokit_policy_act) policyAct = nullptr;
    decltype(&ppokit_policy_reset) policyReset = nullptr;
    decltype(&ppokit_policy_error) policyError = nullptr;
    decltype(&ppokit_policy_close) policyClose = nullptr;
    decltype(&ppokit_learner_create) learnerCreate = nullptr;
    PpokitGraphLearnerCreate graphLearnerCreate = nullptr;
    decltype(&ppokit_learner_environments) learnerEnvironments = nullptr;
    decltype(&ppokit_learner_decide) learnerDecide = nullptr;
    decltype(&ppokit_learner_value) learnerValue = nullptr;
    decltype(&ppokit_learner_append) learnerAppend = nullptr;
    decltype(&ppokit_learner_restart_episode) learnerRestartEpisode = nullptr;
    decltype(&ppokit_learner_full) learnerFull = nullptr;
    decltype(&ppokit_learner_update) learnerUpdate = nullptr;
    decltype(&ppokit_learner_save) learnerSave = nullptr;
    decltype(&ppokit_learner_load) learnerLoad = nullptr;
    decltype(&ppokit_learner_updates) learnerUpdates = nullptr;
    decltype(&ppokit_learner_error) learnerError = nullptr;
    decltype(&ppokit_learner_destroy) learnerDestroy = nullptr;
    decltype(&ppokit_team_policy_open) teamPolicyOpen = nullptr;
    PpokitGraphTeamPolicyOpen graphTeamPolicyOpen = nullptr;
    decltype(&ppokit_team_policy_act) teamPolicyAct = nullptr;
    decltype(&ppokit_team_policy_reset) teamPolicyReset = nullptr;
    decltype(&ppokit_team_policy_error) teamPolicyError = nullptr;
    decltype(&ppokit_team_policy_close) teamPolicyClose = nullptr;
    decltype(&ppokit_team_learner_create) teamLearnerCreate = nullptr;
    PpokitGraphTeamLearnerCreate graphTeamLearnerCreate = nullptr;
    decltype(&ppokit_team_learner_environments) teamLearnerEnvironments = nullptr;
    decltype(&ppokit_team_learner_act) teamLearnerAct = nullptr;
    decltype(&ppokit_team_learner_observe) teamLearnerObserve = nullptr;
    decltype(&ppokit_team_learner_restart_episode) teamLearnerRestartEpisode = nullptr;
    decltype(&ppokit_team_learner_statistics) teamLearnerStatistics = nullptr;
    decltype(&ppokit_team_learner_settings) teamLearnerSettings = nullptr;
    decltype(&ppokit_team_learner_probe_count) teamLearnerProbeCount = nullptr;
    decltype(&ppokit_team_learner_probe) teamLearnerProbe = nullptr;
    decltype(&ppokit_team_learner_save) teamLearnerSave = nullptr;
    decltype(&ppokit_team_learner_load) teamLearnerLoad = nullptr;
    decltype(&ppokit_team_learner_updates) teamLearnerUpdates = nullptr;
    decltype(&ppokit_team_learner_error) teamLearnerError = nullptr;
    decltype(&ppokit_team_learner_destroy) teamLearnerDestroy = nullptr;
    /* Optional functions: null when the library does not have them. */
    decltype(&ppokit_learner_set_threads) learnerSetThreads = nullptr;
    decltype(&ppokit_learner_decide_all) learnerDecideAll = nullptr;
    decltype(&ppokit_learner_value_all) learnerValueAll = nullptr;
    decltype(&ppokit_team_learner_set_threads) teamLearnerSetThreads = nullptr;
    /** @brief Read them only when NetworkLibrary::CollectsApart. */
    CollectionFunctions collection;
};

/** @brief Backend name of a graph network DLL built for one task. */
inline constexpr char FixedGraphBackend[] = "graph";

/**
 * @brief Whether a learner of this backend (PpokitNetworkInfo::backend) is known to undo an
 *        update that fails: weights, optimizers, generator and statistics are then those of
 *        the last completed update, which may be saved and published.
 * @details True for the PPOKit graph backends (FixedGraphBackend, PPOKIT_GRAPH_DYNAMIC_BACKEND).
 * The ABI lets any other library fail after some minibatches: its state after a failure is
 * not the one of a completed update, and must not be published.
 * @param backend The backend name; null for none.
 */
bool UndoesFailedUpdates(char const* backend) noexcept;

/** @brief A loaded network DLL; it stays loaded while a policy or a learner uses it. */
class NetworkLibrary final
{
public:
    /**
     * @brief Loads a network DLL.
     * @param reference A path, or a bare name looked up in `directory` with the platform's
     *        suffix (.dll, .so, .dylib).
     * @param directory Folder searched for a bare name.
     * @throws std::runtime_error when it is missing, is not a network DLL, or was built for
     *         another ABI. A single-agent DLL (agentCapacity 1) has the policy and learner
     *         functions bound, a team DLL the team functions.
     * @param task Required for the shared graph backend; its validated contract and dimensions
     *        are bound to this library instance, never to mutable DLL-wide state.
     */
    static std::shared_ptr<NetworkLibrary const> Open(std::string const& reference,
        std::filesystem::path const& directory = {}, schema::TaskSchema const* task = nullptr);

    /** @brief Check the immutable semantic identity of the loaded module against task.json. */
    void VerifyTaskContract(std::uint64_t expected) const;

    ~NetworkLibrary();
    NetworkLibrary(NetworkLibrary const&) = delete;
    NetworkLibrary& operator=(NetworkLibrary const&) = delete;

    PpokitNetworkInfo const& Info() const noexcept { return info_; }
    /** @brief Check the optional v1 interface before creating a learner. */
    bool SupportsSingleAgentProbes() const;
    /**
     * @brief Whether the library collects apart from learning: Collector, and the Snapshot and Merge of
     *        its learners. Without it, each of them throws std::runtime_error.
     */
    bool CollectsApart() const noexcept;
    NetworkFunctions const& Functions() const noexcept { return functions_; }
    std::filesystem::path const& Path() const noexcept { return path_; }

private:
    friend class Policy;
    friend class Learner;
    friend class TeamPolicy;
    friend class TeamLearner;
    friend class Collector;
    NetworkLibrary() = default;

    std::filesystem::path path_;
    void* handle_ = nullptr;
    NetworkFunctions functions_;
    PpokitNetworkInfo info_{};
    std::string taskName_;
    std::optional<std::uint64_t> graphContract_;
};

/** @brief A policy for inference. */
class Policy final
{
public:
    /** @throws std::runtime_error with the DLL's reason. */
    Policy(std::shared_ptr<NetworkLibrary const> library, std::filesystem::path const& project,
        std::filesystem::path const& policyFile);
    ~Policy();
    Policy(Policy const&) = delete;
    Policy& operator=(Policy const&) = delete;

    /** @brief Writes the action for `observation`; the mean when `deterministic`. @throws std::runtime_error. */
    void Act(float const* observation, float* action, bool deterministic);
    /**
     * @brief An episode starts: a policy with a memory forgets the previous episode. Call it
     *        before the first Act of every episode. @throws std::runtime_error.
     */
    void StartEpisode();

private:
    std::shared_ptr<NetworkLibrary const> library_;
    PpokitPolicy* policy_ = nullptr;
};

/**
 * @brief A learner: decide, append, update, save, resume. Every call throws the DLL's reason.
 * @details `environment` names the environment a state or a step comes from, for a learner
 * that collects from several (Environments(); see network_abi.h): they decide, then append,
 * in turn at each step, environment 0 first.
 */
class Learner final
{
public:
    Learner(std::shared_ptr<NetworkLibrary const> library, std::filesystem::path const& project, std::uint64_t seed = 0);
    ~Learner();
    Learner(Learner const&) = delete;
    Learner& operator=(Learner const&) = delete;

    /** @brief Environments the learner collects from at each step (1 for a single one). */
    std::size_t Environments() const;
    /** @brief Samples an action; writes its log-probability and the critic value. */
    void Decide(float const* observation, float* action, double& logProbability, double& value,
        std::uint32_t environment = 0);
    double Value(float const* observation, std::uint32_t environment = 0);
    /**
     * @brief Decide for every environment (Environments() buffers and values, environment 0
     *        first): the results of the calls in turn, bit for bit, from one pass of the
     *        networks when the library has one (in turn otherwise).
     */
    void DecideAll(float const* const* observations, float* const* actions, double* logProbabilities,
        double* values);
    /**
     * @brief Whether the library values several observations in one call
     *        (ppokit_learner_value_all). Without it ValueAll values them in turn, all before the
     *        next call: a host that must keep the order such a library always saw (Value then
     *        Append, environment after environment) calls Value itself.
     */
    bool ValuesAtOnce() const noexcept;
    /** @brief Value for `count` observations, each of another environment: as the calls in turn, bit for bit. */
    void ValueAll(std::uint32_t const* environments, float const* const* observations, double* values,
        std::size_t count);
    void Append(PpokitTransition const& transition, std::uint32_t environment = 0);
    /**
     * @brief The episodes in progress were abandoned (the environments are about to be reset
     *        without their episodes having ended): networks with a memory forget them.
     */
    void RestartEpisode();
    bool Full() const;
    PpokitUpdateStatistics Update();
    /** @brief Sample single-agent graph updates divisible by every. Off by default.
     *  Zero disables probing. A positive interval requires the optional v1 extension.
     */
    void SetProbeInterval(std::uint32_t every);
    /** @brief Last update's probes, or empty when unavailable. Strings belong to the learner
     *  until update, successful load, reconfiguration or destruction.
     */
    std::vector<PpokitBlockProbe> Probes() const;
    /** @brief Empty paths skip a file. */
    void Save(std::filesystem::path const& trainingFile, std::filesystem::path const& policyFile);
    void Load(std::filesystem::path const& trainingFile);
    std::uint64_t Updates() const;
    /**
     * @brief Threads the following updates may compute on, the caller's included (0: one per
     *        processor). They change no result.
     * @return False when the library has no such option: its updates stay as they are.
     */
    bool SetUpdateThreads(std::size_t threads);
    /**
     * @brief What a Collector needs to play environments `first` to `first + count - 1` for the next
     *        rollout. Between two rollouts only.
     * @return Bytes of the learner, valid until its next call.
     * @throws std::runtime_error with the DLL's reason, or without NetworkLibrary::CollectsApart.
     */
    std::string_view Snapshot(std::size_t first, std::size_t count);
    /**
     * @brief Takes the segments of collectors that hold, together, every environment once, in any
     *        order: Full, then Update.
     * @throws std::runtime_error, the learner unchanged, when one of them is refused.
     */
    void Merge(std::vector<std::string_view> const& segments);
    PpokitNetworkInfo const& Info() const noexcept { return library_->Info(); }

private:
    /** @brief Throws the learner's error when `code` is not 0. */
    void Require(int code, char const* call) const;

    std::shared_ptr<NetworkLibrary const> library_;
    PpokitLearner* learner_ = nullptr;
};

/** @brief A team policy for inference: deterministic actions of the present agents. */
class TeamPolicy final
{
public:
    /** @throws std::runtime_error with the DLL's reason. */
    TeamPolicy(std::shared_ptr<NetworkLibrary const> library, std::filesystem::path const& project,
        std::filesystem::path const& policyFile);
    ~TeamPolicy();
    TeamPolicy(TeamPolicy const&) = delete;
    TeamPolicy& operator=(TeamPolicy const&) = delete;

    /** @brief agentCapacity rows of observations and actions. @throws std::runtime_error. */
    void Act(float const* observations, std::uint8_t const* available, float* actions);
    /**
     * @brief An episode starts: a team policy with a memory forgets the previous episode.
     *        Call it before the first Act of every episode. @throws std::runtime_error.
     */
    void StartEpisode();

private:
    std::shared_ptr<NetworkLibrary const> library_;
    PpokitTeamPolicy* policy_ = nullptr;
};

/**
 * @brief A team learner: act, observe (updates by itself), save, resume. Every call throws the DLL's reason.
 * @details A learner that collects from several environments (Environments(); see
 * network_abi.h) takes one buffer per environment, in environment order.
 */
class TeamLearner final
{
public:
    TeamLearner(std::shared_ptr<NetworkLibrary const> library, std::filesystem::path const& project,
        std::uint64_t seed = 0);
    ~TeamLearner();
    TeamLearner(TeamLearner const&) = delete;
    TeamLearner& operator=(TeamLearner const&) = delete;

    /** @brief Environments the learner collects from at each step (1 for a single one). */
    std::size_t Environments() const;
    /** @brief Sampled actions (recorded) or, when `deterministic`, the means (nothing recorded). */
    void Act(float const* observations, std::uint8_t const* available, float* actions, bool deterministic);
    /** @brief Act with one buffer per environment. */
    void Act(float const* const* observations, std::uint8_t const* const* available, float* const* actions,
        bool deterministic);
    /** @return True when the step completed the rollout and an update was made. */
    bool Observe(float const* observations, std::uint8_t const* available, double const* rewards,
        std::uint32_t end);
    /** @brief Observe with one buffer and one end per environment. */
    bool Observe(float const* const* observations, std::uint8_t const* const* available,
        double const* const* rewards, std::uint32_t const* ends);
    /**
     * @brief Tells the learner that the episodes in progress were abandoned (the environments
     *        were reset between two rollouts): the next Act opens new episodes.
     */
    void RestartEpisode();
    PpokitUpdateStatistics Statistics() const;
    PpokitTeamSettings Settings() const;
    /** Absolute update interval. Static slot labels are optional comma-separated lists. */
    void SetDiagnostics(std::uint32_t every, std::string const& roles = {}, std::string const& identities = {});
    /** The last sampled update as JSON, empty before a sample or on an unsampled update. */
    std::string Diagnostics() const;
    /** @brief Probes of the last update, actor's then critic's (empty when it was not probed). */
    std::vector<PpokitBlockProbe> Probes() const;
    /** @brief Empty paths skip a file. */
    void Save(std::filesystem::path const& trainingFile, std::filesystem::path const& policyFile);
    void Load(std::filesystem::path const& trainingFile);
    std::uint64_t Updates() const;
    /** @brief As Learner::SetUpdateThreads. */
    bool SetUpdateThreads(std::size_t threads);
    /** @brief As Learner::Snapshot. */
    std::string_view Snapshot(std::size_t first, std::size_t count);
    /** @brief As Learner::Merge; Update follows. */
    void Merge(std::vector<std::string_view> const& segments);
    /** @brief The update of a merged rollout; read it as an update of Observe (Statistics, Probes, Diagnostics). */
    void Update();
    PpokitNetworkInfo const& Info() const noexcept { return library_->Info(); }

private:
    void Require(int code, char const* call) const;
    /** @brief The single-buffer Act and Observe are for a learner of one environment. */
    void RequireSingleEnvironment() const;

    std::shared_ptr<NetworkLibrary const> library_;
    PpokitTeamLearner* learner_ = nullptr;
};

/**
 * @brief Plays some environments of a learner's rollout, for one agent or a team, maybe on another
 *        computer. Every call throws the DLL's reason.
 * @details The networks come from the same project files as the learner's; what they know, from a
 * snapshot. Collectors share nothing: each may run on its own thread.
 *
 * @code
 * collector.Load(learner.Snapshot(first, collector.Environments()));
 * while (!collector.Full())
 * {
 *     collector.Act(observations, available, actions);
 *     // ... every environment steps ...
 *     collector.Observe(observations, available, rewards, ends);
 * }
 * learner.Merge({collector.Segment(), another.Segment()});
 * @endcode
 */
class Collector final
{
public:
    /** @throws std::runtime_error without NetworkLibrary::CollectsApart, or with the DLL's reason. */
    Collector(std::shared_ptr<NetworkLibrary const> library, std::filesystem::path const& project,
        std::size_t environments);
    ~Collector();
    Collector(Collector const&) = delete;
    Collector& operator=(Collector const&) = delete;

    /** @brief Environments played together. */
    std::size_t Environments() const noexcept { return environments_; }
    /** @brief Starts a collection; what was being collected is forgotten. Unchanged when it throws. */
    void Load(std::string_view snapshot);
    /** @brief The environments were reset: every episode starts at the next Act. After Load, before its first Act. */
    void RestartEpisode();
    /** @brief One buffer per environment, as TeamLearner::Act; `available` is unused (null) for a single agent. */
    void Act(float const* const* observations, std::uint8_t const* const* available, float* const* actions);
    /** @brief One buffer and one end per environment, as TeamLearner::Observe. */
    void Observe(float const* const* observations, std::uint8_t const* const* available,
        double const* const* rewards, std::uint32_t const* ends);
    /** @brief Every environment has played its steps. */
    bool Full() const;
    /** @brief The steps collected, for the Merge of the learner. @return Bytes valid until the next call. */
    std::string_view Segment();
    PpokitNetworkInfo const& Info() const noexcept { return library_->Info(); }

private:
    void Require(int code, char const* call) const;

    std::shared_ptr<NetworkLibrary const> library_;
    PpokitCollector* collector_ = nullptr;
    std::size_t environments_ = 0;
};

} // namespace ppokit::network
