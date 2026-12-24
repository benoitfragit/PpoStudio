// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#include "ppokit/editor/seed_comparison.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>

namespace ppokit::editor {
namespace {

/** @brief Rounding of a score, relative to the largest one compared: averages of decimals such as 0.1 are not exact. */
constexpr double ScoreRounding = 1e-12;

/** @brief Gain of the candidate on one seed: 0 within rounding, infinite when only one training failed. */
double Gain(SeedPair const& pair, bool higherIsBetter, double rounding)
{
    constexpr double decisive = std::numeric_limits<double>::infinity();
    if (!pair.reference && !pair.candidate) return 0.0;
    if (!pair.reference) return decisive;
    if (!pair.candidate) return -decisive;
    double const difference = *pair.candidate - *pair.reference;
    if (std::abs(difference) <= rounding) return 0.0;
    return higherIsBetter ? difference : -difference;
}

/** @brief Largest error that rounding explains in a difference of these scores. */
double Rounding(std::vector<SeedPair> const& pairs)
{
    double largest = 0.0;
    for (SeedPair const& pair : pairs)
    {
        largest = std::max({largest, std::abs(pair.reference.value_or(0.0)), std::abs(pair.candidate.value_or(0.0))});
    }
    return ScoreRounding * largest;
}

/** @brief Twice the rank of each magnitude, sorted: whole numbers even when equal ones share a rank. */
std::vector<std::size_t> DoubledRanks(std::vector<double> const& sorted, double rounding)
{
    std::vector<std::size_t> ranks(sorted.size());
    for (std::size_t first = 0; first < sorted.size();)
    {
        std::size_t end = first + 1;
        // Equal first: the difference of two infinite magnitudes is not a number.
        while (end < sorted.size() && (sorted[end] == sorted[end - 1] || sorted[end] - sorted[end - 1] <= rounding)) ++end;
        std::fill(ranks.begin() + static_cast<std::ptrdiff_t>(first), ranks.begin() + static_cast<std::ptrdiff_t>(end),
            first + 1 + end);
        first = end;
    }
    return ranks;
}

/** @brief Probability of every sum of ranks when each rank counts or not with equal chances. */
std::vector<double> SumDistribution(std::vector<std::size_t> const& ranks, std::size_t total)
{
    std::vector<double> chances(total + 1, 0.0);
    chances[0] = 1.0;
    std::size_t reached = 0;
    for (std::size_t const rank : ranks)
    {
        reached += rank;
        for (std::size_t sum = reached + 1; sum-- > 0;)
        {
            chances[sum] = 0.5 * (chances[sum] + (sum >= rank ? chances[sum - rank] : 0.0));
        }
    }
    return chances;
}

double Median(std::vector<double> values)
{
    std::sort(values.begin(), values.end());
    std::size_t const middle = values.size() / 2;
    return values.size() % 2 == 1 ? values[middle] : values[middle - 1] / 2 + values[middle] / 2;
}

} // namespace

SeedComparison CompareSeeds(std::vector<SeedPair> const& pairs, bool higherIsBetter)
{
    SeedComparison comparison;
    double const rounding = Rounding(pairs);
    std::vector<double> scored;
    std::vector<double> gains;
    for (SeedPair const& pair : pairs)
    {
        double const gain = Gain(pair, higherIsBetter, rounding);
        if (pair.reference && pair.candidate) scored.push_back(gain == 0.0 ? 0.0 : *pair.candidate - *pair.reference);
        if (gain == 0.0) ++comparison.equal;
        else gains.push_back(gain);
    }
    if (!scored.empty()) comparison.medianDifference = Median(scored);
    if (gains.empty()) return comparison;

    std::sort(gains.begin(), gains.end(), [](double left, double right) { return std::abs(left) < std::abs(right); });
    std::vector<double> magnitudes;
    for (double const gain : gains) magnitudes.push_back(std::abs(gain));
    std::vector<std::size_t> const ranks = DoubledRanks(magnitudes, rounding);
    std::size_t const total = std::accumulate(ranks.begin(), ranks.end(), std::size_t{0});
    std::size_t candidateSum = 0;
    for (std::size_t index = 0; index < gains.size(); ++index)
    {
        if (gains[index] > 0.0)
        {
            ++comparison.better;
            candidateSum += ranks[index];
        }
        else
        {
            ++comparison.worse;
        }
    }
    comparison.leansToCandidate = candidateSum > total - candidateSum;

    // The distribution is symmetric: twice the tail beyond the smaller of the two sums.
    std::size_t const tail = std::min(candidateSum, total - candidateSum);
    std::vector<double> const chances = SumDistribution(ranks, total);
    double beyond = 0.0;
    for (std::size_t sum = 0; sum <= tail; ++sum) beyond += chances[sum];
    comparison.pValue = std::min(1.0, 2.0 * beyond);
    comparison.adjustedPValue = comparison.pValue;
    return comparison;
}

void AdjustForComparisons(std::vector<SeedComparison>& comparisons)
{
    std::vector<std::size_t> order(comparisons.size());
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::stable_sort(order.begin(), order.end(),
        [&](std::size_t left, std::size_t right) { return comparisons[left].pValue < comparisons[right].pValue; });
    double floor = 0.0;
    for (std::size_t position = 0; position < order.size(); ++position)
    {
        SeedComparison& comparison = comparisons[order[position]];
        floor = std::max(floor, std::min(1.0, comparison.pValue * static_cast<double>(order.size() - position)));
        comparison.adjustedPValue = floor;
    }
}

std::size_t FewestSeedsToConclude(std::size_t comparisons)
{
    std::size_t seeds = 1;
    // With every seed agreeing, the two-sided p-value is 2 / 2^seeds.
    for (double smallest = static_cast<double>(std::max<std::size_t>(comparisons, 1)); smallest >= SeedComparisonRisk;
         smallest *= 0.5)
    {
        ++seeds;
    }
    return seeds;
}

std::string SeedVerdict(SeedComparison const& comparison)
{
    if (comparison.adjustedPValue >= SeedComparisonRisk) return "no difference shown";
    return comparison.leansToCandidate ? "better" : "worse";
}

} // namespace ppokit::editor
