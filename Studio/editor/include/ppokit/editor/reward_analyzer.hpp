// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file include/ppokit/editor/reward_analyzer.hpp
 * @brief "What does each reward channel do?": per-channel figures and verdicts read from a
 *        run journal, per curriculum stage.
 * @details The figures come from the reward ledger (runtime/reward_ledger.hpp), journaled at
 * every update: mean, variance, extremes and activity of each weighted channel per step, its
 * signed and absolute contribution, its discounted sum per episode and the correlation of its
 * episode sum with the episode return. The analyzer adds the updates of each curriculum stage
 * (all of them without curriculum, or the last ones asked for) and says, in plain words,
 * what deserves a look:
 *
 * | verdict       | rule (constants below)                                                       |
 * |---------------|------------------------------------------------------------------------------|
 * | non-finite    | at least one NaN or infinite value                                           |
 * | never active  | weighted value 0 at every step                                               |
 * | dominant      | above DominantShare of the absolute contribution of all channels             |
 * | saturated     | active at almost every step (SaturatedActivity) with one constant value      |
 * | high variance | above NoisyVarianceShare of the summed variances, below NoisySignalShare of  |
 * |               | the absolute contribution                                                    |
 * | contradictory | episode sum correlated below ContradictoryCorrelation with the episode return |
 *
 * The correlation with the return stands for the correlation with success, which training
 * does not know (only an evaluation suite decides success). The rules say where to look; they
 * never change a weight: task.json stays the only source of the weights.
 */
#pragma once

#include "ppokit/runtime/run_log.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace ppokit::editor {

/** @brief Share of the absolute contribution above which a channel dominates the reward. */
inline constexpr double DominantShare = 0.8;
/** @brief Share of active steps above which a constant channel is saturated. */
inline constexpr double SaturatedActivity = 0.99;
/** @brief A channel is noisy above this share of the summed channel variances... */
inline constexpr double NoisyVarianceShare = 0.9;
/** @brief ...while bringing less than this share of the absolute contribution. */
inline constexpr double NoisySignalShare = 0.5;
/** @brief Correlation with the episode return below which a channel works against the others. */
inline constexpr double ContradictoryCorrelation = -0.5;
/** @brief Fewer steps or episodes give no verdict but non-finite: too early to say. */
inline constexpr std::size_t AnalyzerMinimumSteps = 100;
inline constexpr std::size_t AnalyzerMinimumEpisodes = 10;

enum class RewardVerdict : std::uint8_t
{
    NonFinite,
    NeverActive,
    Dominant,
    Saturated,
    HighVariance,
    Contradictory,
};

/** @brief "non-finite", "never active", "dominant", "saturated", "high variance", "contradictory". */
char const* RewardVerdictName(RewardVerdict verdict) noexcept;

/** @brief One channel over the updates of a stage. */
struct ChannelAnalysis final
{
    std::string name;
    std::string label;
    /** @brief Weight in force at the last update of the stage. */
    double weight = 0.0;
    /** @brief Signed and absolute contribution per step (weighted). */
    double stepMean = 0.0;
    double absoluteStepMean = 0.0;
    /** @brief Share of the absolute contribution of all channels. */
    double share = 0.0;
    double stepVariance = 0.0;
    double stepMinimum = 0.0;
    double stepMaximum = 0.0;
    double activeShare = 0.0;
    double episodeMean = 0.0;
    double discountedEpisodeMean = 0.0;
    /** @brief Mean of the updates' correlations, weighted by their episodes. */
    double returnCorrelation = 0.0;
    std::size_t nonFinite = 0;
    std::vector<RewardVerdict> verdicts;
    /** @brief One sentence per verdict, in the order of `verdicts`. */
    std::vector<std::string> messages;
};

/** @brief The channels over the updates of one curriculum stage. */
struct StageAnalysis final
{
    /** @brief Curriculum stage, empty without curriculum. */
    std::string stage;
    std::uint64_t firstUpdate = 0;
    std::uint64_t lastUpdate = 0;
    /** @brief How many they are: with rehearsals, updates of other stages come between the first and the last. */
    std::size_t updates = 0;
    std::size_t steps = 0;
    std::size_t episodes = 0;
    /** @brief Updates of the stage journaled before the analyzer's figures: left out of everything. */
    std::size_t unanalyzedUpdates = 0;
    /** @brief Per channel, over the analyzed updates; empty when none of the stage's updates is. */
    std::vector<ChannelAnalysis> channels;
};

/**
 * @brief Analysis of each stage, in the order in which the journal names them first.
 * @param lastUpdates Only the last updates of the journal (0: all).
 */
std::vector<StageAnalysis> AnalyzeRewards(runtime::RunLog const& log, std::size_t lastUpdates = 0);

/** @brief The analysis as a text table with its verdicts (ppokit-run rewards). */
std::string FormatRewardAnalysis(std::vector<StageAnalysis> const& stages);

} // namespace ppokit::editor
