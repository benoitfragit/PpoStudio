// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Where the next Train starts from, in one sentence: the latest checkpoint and what
 *        the launch command does with it.
 * @details ppokit-run continues from checkpoints/latest.ppokit when it exists, `--resume`
 * requires it and `--fresh` archives the run and starts over. The studio says which of these
 * the next Train is, next to its buttons, from the command it is about to launch and the
 * checkpoint on disk. No GUI.
 *
 * @code
 * auto const checkpoint = ReadTrainCheckpoint(project.LatestCheckpoint());
 * std::string const line = DescribeTrainStart(checkpoint, TrainStartOf(arguments));
 * // "Latest checkpoint: update 870. Train resumes from it."
 * @endcode
 */
#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace ppokit::editor {

/** @brief What the launch command asks of the training checkpoint. */
enum class TrainStart
{
    /** @brief No option: ppokit-run continues from the checkpoint when there is one. */
    Default,
    /** @brief `--resume`: the checkpoint is required. */
    Resume,
    /** @brief `--fresh`: the previous run is archived and training starts over. */
    Fresh,
    /** @brief No option, in a project whose environment decides ("runProfile"): what it answers is not known here. */
    Environment,
};

/** @brief The training checkpoint found on disk. */
struct TrainCheckpoint final
{
    /** @brief Its update, or nothing when the file is not a readable PPOKit artifact. */
    std::optional<std::uint64_t> update;
};

/**
 * @brief The algorithm that trained a checkpoint, as training.json names it: "ppo" (MAPPO included), "dqn", "sac" or "imitation".
 * @return Empty for a file that does not say it: another format, or one being replaced.
 */
std::string AlgorithmOfCheckpoint(std::filesystem::path const& file);

/**
 * @brief The start the arguments of a train command ask for (`--fresh` wins over `--resume`, as in ppokit-run).
 * @param environmentDecides The project has a run profile (schema::Project::environmentRunProfile): without an option
 *        ppokit-run asks its environment.
 */
TrainStart TrainStartOf(std::vector<std::string> const& arguments, bool environmentDecides = false);

/**
 * @brief Reads the training checkpoint of a project.
 * @param file checkpoints/latest.ppokit of the project.
 * @return Nothing when the file does not exist.
 */
std::optional<TrainCheckpoint> ReadTrainCheckpoint(std::filesystem::path const& file);

/**
 * @brief One sentence or two: the checkpoint, then what Train does with it.
 * @param curriculumCompleted The checkpoint passed every stage of the curriculum the next Train
 *        would continue: nothing is left to train, so no resume is promised.
 * @param improves The training starts from a copy (training.json "improve").
 */
std::string DescribeTrainStart(std::optional<TrainCheckpoint> const& checkpoint, TrainStart start,
    bool curriculumCompleted = false, bool improves = false);

/**
 * @brief The update a train command trains up to (`--until-update N`); nothing when it trains
 *        a number of updates more (`--updates N`, or nothing said).
 */
std::optional<std::uint64_t> TrainLimitOf(std::vector<std::string> const& arguments);

/** @brief The suite a train command stops at when it passes (`--until-passed SUITE`); empty without one. */
std::string TrainGoalOf(std::vector<std::string> const& arguments);

/**
 * @brief What the next Train needs to train further, after a training that ended short of its goal:
 *        "Press Train to continue", or the choice of the launch settings that stands in the way.
 * @param start What the next Train asks of the checkpoint.
 * @param limit The update the next Train trains up to (TrainLimitOf).
 * @param reached The update of the checkpoint on disk, when it is known.
 * @return A sentence without its period, for GoalNotReachedText.
 */
std::string TrainFurtherStep(TrainStart start, std::optional<std::uint64_t> limit, std::optional<std::uint64_t> reached);

/**
 * @brief The end of a training that missed its goal, in one line:
 *        "Goal not reached: 'pong_validation' at 75 % of 95 %. Press Train to continue, or Play to watch BEST (update 150)."
 * @param shortfall How far the last test was (GoalShortfall); empty when it is not known.
 * @param step What to do to train further (TrainFurtherStep).
 * @param best The BEST agent Play would show ("BEST (update 150)"); empty when Play shows another agent, or none is kept.
 */
std::string GoalNotReachedText(std::string const& shortfall, std::string const& step, std::string const& best = {});

/**
 * @brief What to say of a Train that ended at once because its length was already reached.
 * @param limit The update it was to train up to (TrainLimitOf); nothing when the length comes from elsewhere.
 * @param setInLaunchSettings The limit is the "Up to update" of the launch settings, not one of project.json.
 */
std::string NothingTrainedText(std::optional<std::uint64_t> limit, bool setInLaunchSettings);

/**
 * @brief What Train does after a training that was killed: "Press Train to continue from update 40.",
 *        or "Press Train to start again." when nothing was saved or the next Train starts from scratch.
 */
std::string TrainAgainStep(TrainStart start, std::optional<TrainCheckpoint> const& checkpoint);

} // namespace ppokit::editor
