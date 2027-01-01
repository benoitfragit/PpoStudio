// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief What a training writes at the end of an update: its generation, its history, and the last good
 *        state after a failure.
 */
#pragma once

#include "trainee.hpp"
#include "ppokit/runtime/history.hpp"
#include "ppokit/schema/project.hpp"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace ppokit::tools {

/**
 * @brief Writes the curriculum status the Studio reads (stage, window, last decision), atomically.
 * @param text CurriculumEngine::StatusJson.
 */
void WriteCurriculumStatus(schema::Project const& project, std::string const& text);

/**
 * @brief What a generation publishes besides the learner, as it stands at an update boundary.
 * @details Read at every update where a save would read it, saved or not: after a failed
 * update the environments, the reward weights and the curriculum have played its rollout,
 * and the generation of the last completed update is published from this record, exactly
 * as a save at that update would have published it (EndAfterFailedUpdate). An environment's
 * training state is a few counters (environment_abi.h): reading it at each update costs
 * little next to a rollout.
 */
struct UpdateBoundary final
{
    /** @brief EncodeTrainingState of the environments and of the curriculum. */
    std::string state;
    /** @brief Reward weights in force. */
    std::vector<double> weights;
    /** @brief CurriculumEngine::StatusJson of the running curriculum; nothing without one. */
    std::optional<std::string> curriculumStatus;
};

/**
 * @brief Stages both artifacts of the learner and publishes them with the state of `boundary`.
 * @param trainee The learner, at the update of `boundary` (or back at it after a failed update).
 * @param campaigns Suites to play on this generation (runtime::PublishedGeneration::pendingCampaigns).
 */
void PublishBoundary(Trainee& trainee, schema::Project const& project, UpdateBoundary const& boundary,
    std::vector<std::string> const& campaigns = {});

/**
 * @brief Keeps the policy of the current update in the learning history of the run
 *        (--history-every): the policy alone, with the state and the reward weights an
 *        evaluation of it needs, as PublishBoundary publishes them.
 * @details Outside the publication protocol: nothing of the published generation is read or
 * written, and the learner only writes its actor. The history is a convenience: a snapshot
 * that cannot be kept is reported and the training goes on.
 * @param trainee The learner, at the update of `boundary`.
 * @param checkpoints Checkpoints folder of the project.
 * @param boundary State and reward weights of that update.
 * @param settings Period and size of the history.
 */
void SnapshotHistory(Trainee& trainee, std::filesystem::path const& checkpoints, UpdateBoundary const& boundary,
    runtime::HistorySettings const& settings);

/**
 * @brief Drops the snapshots of a resumed run beyond its checkpoint: they belong to a
 *        trajectory that no longer exists (a run killed after them).
 * @details The history is a convenience: a history that cannot be tidied now (a folder held on
 * Windows) is reported and the run goes on. A snapshot left beyond the checkpoint is replaced
 * when the run keeps that update again, and the Time machine tells a timeline built on it from
 * the new one by its policy digest.
 * @param checkpoints Checkpoints folder of the project.
 * @param update Update the run resumes at.
 */
void DropAbandonedSnapshots(std::filesystem::path const& checkpoints, std::uint64_t update);

/**
 * @brief Ends a training whose learner failed an update (a non-finite loss, gradient or value).
 * @details What is published is exactly the generation of the last completed update, as a
 * save at that update publishes it: the learner undid the failed update (weights, optimizers,
 * statistics, and its generator as that update left it), and the environments' states, the
 * reward weights and the curriculum, which played the failed rollout, are published as
 * `boundary` recorded them at that update. Nothing of the failed update is published nor
 * journaled. A learner that refuses to save in that situation leaves the last published
 * generation as it is, and the message says so. Only the PPOKit graph backends promise that
 * undo (Trainee::UndoesFailedUpdates): the state of any other library after a failure may be
 * half an update, and nothing is saved.
 * @param trainee The learner, after its failed update.
 * @param project Project whose generation is published.
 * @param boundary What the last completed update publishes besides the learner.
 * @param published Update of the generation already published by this run, if any.
 * @param cause What the learner reported.
 * @return FailedUpdateExitCode.
 */
int EndAfterFailedUpdate(Trainee& trainee, schema::Project const& project, UpdateBoundary const& boundary,
    std::optional<std::uint64_t> published, std::string const& cause);

} // namespace ppokit::tools
