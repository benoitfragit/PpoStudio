// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file include/ppokit/editor/seed_comparison.hpp
 * @brief Whether one training setting beats another over the same training seeds.
 * @details The Wilcoxon signed-rank test (Wilcoxon, "Individual comparisons by ranking
 * methods", Biometrics Bulletin 1(6), 1945), two-sided, with its exact distribution: pairs
 * without a difference are dropped, equal differences share their mean rank (both within the
 * rounding of the scores, or 0.3 - 0.2 and 0.2 - 0.1 would rank apart). Several settings
 * compared with one reference take the step-down correction of Holm ("A simple sequentially
 * rejective multiple test procedure", Scandinavian Journal of Statistics 6(2), 1979).
 */
#pragma once

#include <cstddef>
#include <optional>
#include <string>
#include <vector>

namespace ppokit::editor {

/**
 * @brief "rank_by" of a sweep that compares learning speed: the first update at which the suite
 *        passes during training, one more than the budget when it never does. Lower is better.
 */
inline constexpr char FirstPassUpdate[] = "first_pass_update";

/** @brief Probability of naming at least one difference by chance over the comparisons of a sweep. */
inline constexpr double SeedComparisonRisk = 0.05;

/** @brief The scores of one training seed; a score is empty when the training failed. */
struct SeedPair final
{
    std::optional<double> reference;
    std::optional<double> candidate;
};

/** @brief One setting against the reference, seed by seed. */
struct SeedComparison final
{
    /** @brief Seeds on which the candidate is better, worse, or the same (two failures included). */
    std::size_t better = 0;
    std::size_t worse = 0;
    std::size_t equal = 0;
    /** @brief Median of candidate - reference over the seeds both scored; empty when there is none. */
    std::optional<double> medianDifference;
    /** @brief True when the ranks lean to the candidate, false when to the reference or to neither. */
    bool leansToCandidate = false;
    /** @brief Exact two-sided p-value of this comparison alone. */
    double pValue = 1.0;
    /** @brief p-value corrected for the other comparisons (AdjustForComparisons); pValue before. */
    double adjustedPValue = 1.0;
};

/**
 * @brief Compares two settings over the seeds both were trained on.
 * @details A failed seed is worse than any score, as in the ranking of a sweep.
 * @param pairs One pair per training seed, with finite scores.
 * @param higherIsBetter Direction of the score.
 */
SeedComparison CompareSeeds(std::vector<SeedPair> const& pairs, bool higherIsBetter);

/** @brief Fills adjustedPValue of the comparisons made with one reference (Holm). */
void AdjustForComparisons(std::vector<SeedComparison>& comparisons);

/**
 * @brief Fewest seeds with which one of `comparisons` comparisons can reach
 *        SeedComparisonRisk whatever the others give: every seed must then agree.
 */
std::size_t FewestSeedsToConclude(std::size_t comparisons);

/** @brief "better", "worse" or "no difference shown", at SeedComparisonRisk. */
std::string SeedVerdict(SeedComparison const& comparison);

} // namespace ppokit::editor
