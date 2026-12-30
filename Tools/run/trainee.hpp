// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Tools/run/trainee.hpp
 * @brief What learns in a training run or a bench: the learner of one agent or of a team, behind one interface.
 */
#pragma once

#include "run_setup.hpp"
#include "training_environments.hpp"
#include "ppokit/runtime/run_log.hpp"
#include "ppokit/schema/train_schema.hpp"
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace ppokit::tools {

/**
 * @brief What learns in a training run: a single-agent learner (decide, append, update when
 *        full) or a team learner (act, observe; it updates by itself).
 */
class Trainee
{
public:
    virtual ~Trainee() = default;
    /** @brief Environments the learner collects from at each step (network_abi.h). */
    virtual std::size_t Environments() const = 0;
    /**
     * @brief The actions of every environment from its `signals.current`, into its
     *        `signals.action`, environment 0 first (the sampling draws in that order).
     */
    virtual void Decide(TrainingEnvironments& environments) = 0;
    /** @brief Records the step every environment just made (TrainingEnvironments::Step), in the same order. */
    virtual void Record(TrainingEnvironments& environments) = 0;
    /**
     * @brief The episodes in progress were abandoned between two rollouts (the environments
     *        are about to be reset): the next Decide opens new episodes.
     */
    virtual void RestartEpisode() = 0;
    /** @brief Whether the rollout is complete: time for Update. */
    virtual bool Ready() const = 0;
    /** @brief The update (made now, or by the team learner at its last step). */
    virtual PpokitUpdateStatistics Update() = 0;
    /** @brief Write both members of a completed update into the unpublished staging directory. */
    virtual void Save(std::filesystem::path const& training, std::filesystem::path const& policy) = 0;
    /**
     * @brief Whether the learner undoes an update that fails (network::UndoesFailedUpdates):
     *        only then is its state after a failure the one of the last completed update.
     */
    virtual bool UndoesFailedUpdates() const = 0;
    virtual void Load(std::filesystem::path const& trainingFile) = 0;
    virtual std::uint64_t Updates() const = 0;
    /** @brief The PPO settings of the journal header (`plan`: training.json's). */
    virtual runtime::NamedValues SettingsValues(schema::TrainingPlan const& plan) const = 0;
    /** @brief The update's metrics, in the journal's names. */
    virtual runtime::NamedValues UpdateMetrics(PpokitUpdateStatistics const& statistics) const = 0;
    /** @brief Probes of the last update, when the learner made some. */
    virtual std::vector<runtime::ProbeRecord> UpdateProbes(std::uint64_t update) const = 0;
    virtual std::shared_ptr<runtime::TeamReport const> TeamSample() const { return {}; }
    /**
     * @brief Threads the updates may compute on, the caller's included (0: one per processor).
     * @return False when the network library has no such option (its updates stay as they are).
     */
    virtual bool SetUpdateThreads(std::size_t threads) = 0;
    /**
     * @brief What plays environments `first` to `first + count - 1` of the next rollout elsewhere (network::Learner::Snapshot).
     * @return Bytes of the learner, valid until its next call.
     */
    virtual std::string_view Snapshot(std::size_t first, std::size_t count) = 0;
    /**
     * @brief Takes a rollout played elsewhere, every environment once: Update follows.
     * @throws std::runtime_error, the learner unchanged, when a segment is refused.
     */
    virtual void Merge(std::vector<std::string_view> const& segments) = 0;
};

/** @brief What a run asks its learner to measure besides learning. */
struct TraineeMeasures final
{
    /** @brief Single agent: updates between two probe records, 0 for none. */
    std::uint32_t probeEvery = 0;
    /** @brief Team: updates between two diagnostic samples, 0 for none, and the labels of its slots. */
    std::uint32_t teamEvery = 0;
    std::string teamRoles, teamIdentities;
};

/** @brief The learner of the project, for its agent count. */
std::unique_ptr<Trainee> CreateTrainee(RunSetup const& setup, TraineeMeasures const& measures = {});

} // namespace ppokit::tools
