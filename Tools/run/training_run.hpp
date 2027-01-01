// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The loop of `train`: collect, learn, write, publish and evaluate, update after update.
 */
#pragma once

#include "collection_training.hpp"
#include "run_options.hpp"
#include "run_setup.hpp"
#include "stop_request.hpp"
#include "trainee.hpp"
#include "training_environments.hpp"
#include "training_publication.hpp"
#include "training_state.hpp"
#include "ppokit/eval/evaluation.hpp"
#include "ppokit/ipc/control.hpp"
#include "ppokit/network/network_abi.h"
#include "ppokit/runtime/curriculum.hpp"
#include "ppokit/runtime/history.hpp"
#include "ppokit/runtime/observers.hpp"
#include "ppokit/runtime/reward_ledger.hpp"
#include "ppokit/runtime/run_log.hpp"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace ppokit::tools {

/** @brief What the campaigns of an update changed for the training. */
struct CampaignOutcome final
{
    /** @brief The suite of --until-passed reached its goal. */
    bool goalReached = false;
    /** @brief A promotion gave the training environments another stage: their episodes cannot go on. */
    bool trainingStageChanged = false;
};

/** @brief How far a training goes, and how often it saves. */
struct TrainingBudget final
{
    /** @brief Its last update. */
    std::uint64_t target = 0;
    /** @brief It has no last update: it goes on until its curriculum is completed. */
    bool unlimited = false;
    /** @brief Updates between two checkpoints. */
    std::uint64_t saveEvery = 0;
};

/** @brief One update of a training, as its steps hand it on. */
struct MadeUpdate final
{
    CollectionTimes times;
    PpokitUpdateStatistics statistics{};
    runtime::RewardSummary rewards;
    /** @brief The curriculum stage it trained in (and collected its rewards in), before any promotion; empty without. */
    std::string stage;
    /** @brief An episode of a merged rollout decided another stage: applied after the update. */
    bool stageDecided = false;
    /** @brief Seconds since the training started. */
    double elapsed = 0.0;
};

/**
 * @brief A training from its first update to its last: what its loop carries, and what it does with it.
 * @details Train opened the parts it refers to, and closes them in the reverse order.
 */
struct TrainingRun final
{
    RunSetup const& setup;
    Options const& options;
    /** @brief Null without the Studio. */
    ipc::Worker* control;
    TrainingBudget const& budget;
    Trainee& trainee;
    /** @brief Null when no curriculum runs, and when none waits to be switched on again. */
    runtime::CurriculumEngine* curriculum;
    PausedCurriculum const* paused;
    /** @brief The computers that share the training; null without. */
    RolloutHelpers* helpers;
    TrainedEnvironments& environments;
    /** @brief The same environments as what they are, the other one null: played apart from the learner, or stepped with it. */
    MergedRollouts* merged;
    TrainingEnvironments* stepped;
    runtime::RewardLedger& ledger;
    std::unique_ptr<runtime::ObserverSet>& observers;
    runtime::RunLogWriter& journal;

    StopGate<ipc::Worker> stopGate{control};
    runtime::HistorySettings const history{options.historyEvery,
        static_cast<std::size_t>(options.historyKeep.value_or(runtime::DefaultHistoryKeep))};
    /** @brief The environment the observers watch: the first, until the Studio chooses another. */
    std::size_t observed = 0;
    std::uint64_t updates = trainee.Updates();
    /** @brief The update of the last checkpoint, resumed or saved by this run. */
    std::optional<std::uint64_t> published{};
    /** @brief The generation a failed update publishes: the one of the last completed update. */
    UpdateBoundary boundary{};
    /** @brief When the training started, and the curriculum stage it is at. */
    std::chrono::steady_clock::time_point started{}, stageStarted{};
    std::size_t const initialStage = curriculum ? curriculum->Stage() : 0;
    /** @brief Every stage was already passed: the loop trains nothing, and the run says so. */
    bool const nothingLeft = curriculum && curriculum->Completed();
    /** @brief Where the curriculum stands in the status the Studio reads. */
    std::size_t statusStage = initialStage;
    bool statusCompleted = nothingLeft;
    /** @brief The training is over, and said why. */
    bool ended = false;

    UpdateBoundary Boundary() const;
    /** @brief Publishes both artifacts of the learner with the state they are in; `campaigns` are still to play on them. */
    void Save(std::vector<std::string> const& campaigns = {}) { PublishBoundary(trainee, setup.project, Boundary(), campaigns); }
    void StartHistory(bool resumed);
    void Announce(std::uint64_t environmentSeed, std::filesystem::path const& curriculumFile) const;

    bool CurriculumCompleted() const { return curriculum && curriculum->Completed(); }
    bool GoesOn() const { return !ended && updates < budget.target && !CurriculumCompleted(); }
    /** @brief Whether a run of one stage passed it (--one-curriculum-stage). */
    bool StagePassed() const { return options.oneCurriculumStage && curriculum && curriculum->Stage() != initialStage; }
    std::optional<int> MakeUpdate();
    RolloutReaders Readers();
    bool Collect(CollectionTimes& times);
    std::optional<int> CollectAndLearn(MadeUpdate& made);
    void AdvanceCurriculum(bool stageDecided);
    void WriteJournal(MadeUpdate& made);
    void Print(MadeUpdate const& made) const;
    void PublishIfDue(std::vector<std::string> const& due, bool stop, bool last);
    bool TellCurriculum(eval::EvaluationReport const& report, CampaignOutcome& outcome);
    CampaignOutcome RunDueCampaigns(std::vector<std::string> due, bool resumed);
    std::optional<int> PlayCampaigns(std::vector<std::string> const& due, bool resumed);
    std::optional<int> FinishCampaigns(std::vector<std::string> const& pending);
    bool EndsWithStage() const;
    int Stop(char const* saved);
    int End() const;
};

} // namespace ppokit::tools
