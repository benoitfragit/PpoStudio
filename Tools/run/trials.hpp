// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Tools/run/trials.hpp
 * @brief One trial of `sweep` or `tune`: a copy of the project trained with other settings, then evaluated.
 * @details A trial needs the base snapshot of its sweep and a TrialOrder, nothing else, and writes in its own folder only: it
 * gives the same figures on any computer that holds the snapshot, if its processor is of the same kind. Which trials are made,
 * and how they are ranked, is the business of ppokit_run_tools.cpp; who carries them out, that of trial_sharing.hpp.
 */
#pragma once

#include "json_files.hpp"
#include "ppokit/editor/seed_comparison.hpp"
#include "ppokit/editor/tune_document.hpp"
#include "ppokit/schema/project.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>

namespace ppokit::tools {

/** @brief A named set of overrides: training.json "ppo" (or "dqn", "sac") values, or task.json reward weights. */
struct Variant final
{
    std::string name;
    Json values = Json::object();
};

/** @brief The section of training.json that holds the settings and the seed of its algorithm. */
char const* SettingsSection(Json const& training);

/** @brief training.json of a trial, but for its seed: `training` with these settings in the section of its algorithm. */
Json WithSettings(Json training, Variant const& settings);

/**
 * @brief task.json of a trial: `task` with these weights.
 * @throws std::runtime_error for a name that is no reward channel of the task, or a weight that is no number.
 */
Json WithWeights(Json task, Variant const& weights);

/** @brief What the trials of a sweep, or of a rung of a search, have in common. */
struct TrialRules
{
    std::uint64_t updates = 0;
    /** @brief The section of training.json the settings go to (SettingsSection). */
    std::string section = "ppo";
    std::string suite;
    /** @brief "rank_by": a metric the suite reports (built-in or of the task) or editor::FirstPassUpdate; empty for the
               suite's own goal (ChooseRanking). */
    std::string rankBy;
    /** @brief Threads of a training. */
    std::size_t threads = 1;

    /** @brief True to rank by learning speed ("rank_by": editor::FirstPassUpdate): the runs evaluate during training. */
    bool RanksSpeed() const { return rankBy == editor::FirstPassUpdate; }
};

/** @brief One training run of a sweep or of a search: a settings variant, a weight variant, a seed. */
struct SweepRun final
{
    Variant const* settings = nullptr;
    Variant const* weights = nullptr;
    std::uint64_t seed = 0;
    std::string name;
    std::filesystem::path folder;

    /** @brief Folder of the copy the run trains: the project itself, or the project and its companions (ProjectIn). */
    std::filesystem::path Copy() const { return folder / "project"; }
    std::filesystem::path Result() const { return folder / "result.json"; }
    std::filesystem::path Log() const { return folder / "run.log"; }
};

/** @brief A run of a sweep; or of a search, whose first rung starts from the snapshot and the next ones from the folder of the trial. */
enum class TrialKind : std::uint8_t
{
    Sweep,
    FirstRung,
    NextRung,
};

/** @brief All that a trial is asked. */
struct TrialOrder final
{
    TrialKind kind = TrialKind::Sweep;
    TrialRules rules;
    Variant settings;
    Variant weights;
    std::uint64_t seed = 0;
    /** @brief SweepRun::name. */
    std::string name;
};

/** @brief How this computer runs the programs of its trials. */
struct TrialProgram final
{
    /** @brief ppokit-run (SelfPath). */
    std::filesystem::path self;
    /** @brief The most threads of a training and of an evaluation; nothing: those of the rules, and those `eval` takes by itself. */
    std::optional<std::size_t> threads;
    /** @brief Once true, a running program is ended and its trial fails; may be null. */
    std::atomic<bool> const* stopping = nullptr;
};

/** @brief This program, to start it again for each run of a sweep. */
std::filesystem::path SelfPath(char const* argv0);

/**
 * @brief Whether the trainings of a trial play the evaluations of the project: a ranking by speed reads them, and a
 *        curriculum that waits for one to reach a next stage would otherwise not train the stages that `train` trains.
 * @param project The project of the base snapshot, or a copy of it.
 * @throws std::exception when its curriculum cannot be read.
 */
bool EvaluatesDuringTraining(TrialRules const& rules, schema::Project const& project);

/**
 * @brief What a run was asked, kept in its result.json: a later --resume compares only like with like.
 * @param evaluates EvaluatesDuringTraining.
 */
Json RunRequest(TrialRules const& rules, SweepRun const& run, bool evaluates);

/** @brief The key of a request whose run evaluated during training (EvaluatesDuringTraining); absent otherwise. */
inline constexpr char const* EvaluatesKey = "evaluates_during_training";

/**
 * @brief Whether the result of a sweep run is of a training that ended with exit code 0 before
 *        the `budget` and whose curriculum did not complete (a time limit): its "updates" fall
 *        short, and it has no "curriculum_completed".
 */
bool StoppedBeforeTheBudget(Json const& result, std::uint64_t budget);

/**
 * @brief Carries out a trial in `folder`: Copy(), Log() and, for a sweep, Result() of its SweepRun.
 * @param base The project in the base snapshot (StagedSnapshot, ProjectIn).
 * @return What a run of a search scored; for a sweep its result is in the folder, and this holds the seed only.
 * @throws std::runtime_error when it cannot be carried out for a reason outside its training: that is no result of its settings.
 */
editor::TuneSeedScore ExecuteTrial(TrialProgram const& program, std::filesystem::path const& base, TrialOrder const& order,
    std::filesystem::path const& folder);

} // namespace ppokit::tools
