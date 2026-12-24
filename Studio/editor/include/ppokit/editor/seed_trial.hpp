// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file include/ppokit/editor/seed_trial.hpp
 * @brief "Try one change on several seeds": one setting of training.json at its current value
 *        and at another one, trained on the same seeds by `ppokit-run sweep`, and its verdict.
 * @details Everything here is pure and has no GUI. A trial is an ordinary sweep whose
 * reference is the current value; its files stay in the checkpoints folder, one numbered
 * trial after the other:
 *
 *     checkpoints/seed-trials/trial-1.json          the sweep (ppokit.sweep/1)
 *     checkpoints/seed-trials/trial-1.sweep/        its runs, summary.json and summary.txt
 */
#pragma once

#include "ppokit/core/ppo_parameter_specs.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace ppokit::editor {

/** @brief Folder of the trials in the checkpoints folder. */
inline constexpr char SeedTrialFolderName[] = "seed-trials";
/** @brief Training seeds a trial starts with: two more than the fewest that can conclude. */
inline constexpr std::size_t DefaultSeedTrialSeeds = 8;
/** @brief Updates of each training of a trial, unless the user asks for others. */
inline constexpr std::uint64_t DefaultSeedTrialUpdates = 150;

/** @brief One setting, its two values, and what they are compared on. */
struct SeedTrial final
{
    core::PpoParameter parameter = core::PpoParameter::ActorLearningRate;
    double current = 0.0;
    double tried = 0.0;
    std::uint64_t updates = DefaultSeedTrialUpdates;
    /** @brief Training seeds `firstSeed` to `firstSeed + seeds - 1`: each trial starts after those already used. */
    std::size_t seeds = DefaultSeedTrialSeeds;
    std::uint64_t firstSeed = 1;
    /** @brief Evaluation suite that gives the scores. */
    std::string suite;
    /** @brief Compares when the suite first passes during training (FirstPassUpdate) instead of the score at the end. */
    bool speed = false;
    /** @brief Updates between two runs of the suite during training; 0 when unknown. Not written in the spec. */
    std::uint64_t suiteInterval = 0;
};

/**
 * @brief Whether a trial of this setting means something: the seed is what a trial varies, and
 *        with other data per update the same number of updates is another amount of experience.
 */
bool CanTry(core::PpoParameter parameter) noexcept;

/** @brief Why the trial would be refused or could not conclude, in one sentence; empty when it can start. */
std::string SeedTrialProblem(SeedTrial const& trial);

/** @brief The trial as the file `ppokit-run sweep --spec` reads. */
std::string SeedTrialSpec(SeedTrial const& trial);

/** @brief Spec file of the next trial: the first number after those already there. */
std::filesystem::path NextSeedTrialPath(std::filesystem::path const& checkpoints);

/** @brief The last trial of a project and what it says. */
struct SeedTrialResult final
{
    enum class State
    {
        /** @brief No trial yet. */
        None,
        /** @brief Stopped before its end, or files that do not read. */
        Unfinished,
        /** @brief Some trainings did not end as planned: no verdict. */
        NotCompared,
        /** @brief With both values, every training failed or never passed the suite: no verdict. */
        NothingToCompare,
        Better,
        Worse,
        NoDifference,
    };
    State state = State::None;
    SeedTrial trial;
    /** @brief Seeds on which the tried value is better, worse, or the same. */
    std::size_t better = 0;
    std::size_t worse = 0;
    std::size_t equal = 0;
    /** @brief Metric of the suite the scores are, and their median difference (tried - current) when there is one. */
    std::string metric;
    std::optional<double> medianDifference;
    double pValue = 1.0;
    std::size_t notCarriedOut = 0;
    /** @brief Trainings that failed by themselves (a divergence), with each value. */
    std::size_t failedCurrent = 0;
    std::size_t failedTried = 0;
    /** @brief Of a trial of speed: trainings in which the suite never passed, with each value. */
    std::size_t neverCurrent = 0;
    std::size_t neverTried = 0;
    /**
     * @brief Verdict of the last earlier trial that asked the same question of the same project on
     *        older seeds: Better, Worse or NoDifference; None without one. After Better, this trial
     *        is its confirmation.
     */
    State earlier = State::None;
    /** @brief First training seed that no trial of the project used. */
    std::uint64_t unusedSeed = 1;
    /** @brief Whether the settings, the task, the network or the suite of the project changed since the trial. */
    bool outdated = false;
    /** @brief Whether the settings of the project are now those of the trial with the value it tried. */
    bool inUse = false;
    /** @brief Folder of its runs. */
    std::filesystem::path folder;
};

/**
 * @brief A file of the project a verdict depends on: where it is, and its path in the copies of the project.
 *        For the folder of the evaluation suites, only the suite of the trial counts.
 */
struct SeedTrialInput final
{
    std::filesystem::path file;
    std::filesystem::path inCopy;
};

/**
 * @brief Reads the trial with the highest number. Never throws: what does not read is Unfinished.
 * @param inputs Files compared with the copy the trial was made from (SeedTrialResult::outdated).
 */
SeedTrialResult ReadLastSeedTrial(std::filesystem::path const& checkpoints, std::vector<SeedTrialInput> const& inputs = {});

/**
 * @brief The trial that checks a gain again on seeds no trial used, when that is the next step: after a
 *        gain that the trial before did not show, or after a confirmation without a verdict. Else nothing.
 */
std::optional<SeedTrial> ConfirmationTrial(SeedTrialResult const& result);

/** @brief A value of a setting as the user reads it: the name of a choice, else the number. */
std::string SeedTrialValue(core::PpoParameter parameter, double value);

/** @brief The verdict in one sentence, then what it rests on and what to do about it. */
struct SeedTrialText final
{
    std::string headline;
    std::string detail;
};
/** @param name The setting as the user knows it ("Learning rate"). */
SeedTrialText DescribeSeedTrial(SeedTrialResult const& result, std::string const& name);

/** @brief How many of its trainings a running sweep has ended, read from the lines it prints. */
struct SeedTrialProgress final
{
    std::size_t done = 0;
    std::size_t total = 0;
};
SeedTrialProgress ParseSeedTrialProgress(std::vector<std::string> const& lines);

} // namespace ppokit::editor
