// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#include "ppokit/editor/seed_comparison.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <optional>
#include <random>
#include <string>
#include <vector>

namespace {
namespace editor = ppokit::editor;

int failures = 0;

void Check(bool condition, std::string const& what)
{
    if (condition) return;
    ++failures;
    std::cerr << "FAILED: " << what << '\n';
}

bool Close(double left, double right) { return std::abs(left - right) <= 1e-12; }

/** @brief Pairs whose reference scores 0 and whose candidate scores the given gains. */
std::vector<editor::SeedPair> Gains(std::vector<double> const& gains)
{
    std::vector<editor::SeedPair> pairs;
    for (double const gain : gains) pairs.push_back({0.0, gain});
    return pairs;
}

/** @brief The same p-value by trying every assignment of signs. */
double EnumeratedPValue(std::vector<double> gains)
{
    gains.erase(std::remove(gains.begin(), gains.end(), 0.0), gains.end());
    std::vector<double> ranks;
    double total = 0.0;
    double positive = 0.0;
    for (double const gain : gains)
    {
        double smaller = 0.0;
        double same = 0.0;
        for (double const other : gains)
        {
            smaller += std::abs(other) < std::abs(gain) ? 1.0 : 0.0;
            same += std::abs(other) == std::abs(gain) ? 1.0 : 0.0;
        }
        ranks.push_back(smaller + 0.5 * (same + 1.0));
        total += ranks.back();
        positive += gain > 0.0 ? ranks.back() : 0.0;
    }
    std::uint32_t const assignments = std::uint32_t{1} << gains.size();
    std::uint32_t extreme = 0;
    for (std::uint32_t signs = 0; signs < assignments; ++signs)
    {
        double sum = 0.0;
        for (std::size_t index = 0; index < ranks.size(); ++index) sum += (signs >> index & 1U) != 0 ? ranks[index] : 0.0;
        extreme += std::abs(2.0 * sum - total) >= std::abs(2.0 * positive - total) ? 1 : 0;
    }
    return static_cast<double>(extreme) / static_cast<double>(assignments);
}

void ExactPValues()
{
    // Six seeds out of six: 2 / 2^6. Published table: n = 8, smaller sum 3, two-sided 0.0390625.
    Check(Close(editor::CompareSeeds(Gains({1, 2, 3, 4, 5, 6}), true).pValue, 0.03125), "six agreeing seeds");
    Check(Close(editor::CompareSeeds(Gains({1, 2, -3, 4, 5, 6, 7, 8}), true).pValue, 0.0390625), "n = 8, W = 3");
    std::mt19937 random(7);
    for (int trial = 0; trial < 300; ++trial)
    {
        std::vector<double> gains(1 + random() % 10);
        for (double& gain : gains) gain = static_cast<double>(static_cast<int>(random() % 9) - 4);
        double const expected = EnumeratedPValue(gains);
        double const actual = editor::CompareSeeds(Gains(gains), true).pValue;
        Check(Close(actual, expected), "enumeration, trial " + std::to_string(trial));
    }
}

/** @brief Scores in tenths and hundredths give the p-value of the same scores as whole numbers. */
void DecimalScores()
{
    std::vector<editor::SeedPair> const tenths = {{.1, .8}, {.7, 1.9}, {0.0, 1.4}, {.5, 1.5}, {.8, 1.2}, {1.2, .8}, {.6, 1.0}, {.9, .9}};
    editor::SeedComparison const shared = editor::CompareSeeds(tenths, true);
    Check(Close(shared.pValue, 0.0625) && editor::SeedVerdict(shared) == "no difference shown", "ties hidden by rounding");
    std::mt19937 random(11);
    for (int trial = 0; trial < 2000; ++trial)
    {
        double const scale = trial % 2 == 0 ? 10.0 : 100.0;
        std::vector<editor::SeedPair> decimal;
        std::vector<double> whole;
        for (std::size_t seed = 2 + random() % 7; seed-- > 0;)
        {
            double const reference = static_cast<double>(random() % 20);
            double const candidate = static_cast<double>(random() % 20);
            decimal.push_back({reference / scale, candidate / scale});
            whole.push_back(candidate - reference);
        }
        Check(Close(editor::CompareSeeds(decimal, true).pValue, EnumeratedPValue(whole)), "decimals, trial " + std::to_string(trial));
    }
}

void DirectionAndCounts()
{
    editor::SeedComparison const up = editor::CompareSeeds(Gains({1, 2, 3, 4, 5, 6, 0}), true);
    Check(up.better == 6 && up.worse == 0 && up.equal == 1 && Close(*up.medianDifference, 3.0), "counts of a higher score");
    Check(editor::SeedVerdict(up) == "better", "a higher score is better");
    editor::SeedComparison const down = editor::CompareSeeds(Gains({1, 2, 3, 4, 5, 6, 0}), false);
    Check(down.better == 0 && down.worse == 6 && Close(*down.medianDifference, 3.0) && editor::SeedVerdict(down) == "worse",
        "lower is better: the same scores are worse, the difference keeps its sign");
    Check(editor::SeedVerdict(editor::CompareSeeds(Gains({1, 2, 3, 4, 5}), true)) == "no difference shown",
        "five seeds cannot conclude");
    editor::SeedComparison const nothing = editor::CompareSeeds({}, true);
    Check(nothing.pValue == 1.0 && !nothing.medianDifference && editor::SeedVerdict(nothing) == "no difference shown",
        "no seed, no verdict");
    editor::SeedComparison const rounded = editor::CompareSeeds({{0.1 + 0.2, 0.3}}, true);
    Check(rounded.equal == 1 && *rounded.medianDifference == 0.0, "the same average rounded differently is equal");
    editor::SeedComparison const cancelled = editor::CompareSeeds({{0.0, 1.85e-17}, {1.0, 1.0}}, true);
    Check(cancelled.equal == 2, "a mean that cancels to nearly 0 is equal to 0 at the scale of the scores");
}

void FailedSeeds()
{
    std::optional<double> const failed;
    editor::SeedComparison const mixed = editor::CompareSeeds({{failed, failed}, {failed, -9.0}, {9.0, failed}, {1.0, 2.0}}, true);
    Check(mixed.equal == 1 && mixed.better == 2 && mixed.worse == 1 && Close(*mixed.medianDifference, 1.0),
        "a failure is worse than any score, two failures are equal, neither enters the median");
    std::vector<editor::SeedPair> const failing(6, {-5.0, failed});
    editor::SeedComparison const all = editor::CompareSeeds(failing, true);
    Check(editor::SeedVerdict(all) == "worse" && !all.medianDifference, "a setting that always fails is worse");
    Check(editor::SeedVerdict(editor::CompareSeeds(failing, false)) == "worse", "also when lower is better");
}

void SeveralComparisons()
{
    std::vector<editor::SeedComparison> comparisons(3);
    comparisons[0].pValue = 0.04;
    comparisons[1].pValue = 0.01;
    comparisons[2].pValue = 0.03;
    editor::AdjustForComparisons(comparisons);
    Check(Close(comparisons[1].adjustedPValue, 0.03) && Close(comparisons[2].adjustedPValue, 0.06)
            && Close(comparisons[0].adjustedPValue, 0.06),
        "Holm: 3 x 0.01, 2 x 0.03, then no less than the one before");
    Check(editor::FewestSeedsToConclude(1) == 6 && editor::FewestSeedsToConclude(2) == 7
            && editor::FewestSeedsToConclude(14) == 10,
        "fewest seeds: the first n with 2 x comparisons / 2^n below 5 %");
    // Hundreds of seeds: the distribution stays finite and symmetric.
    std::vector<double> balanced;
    for (int index = 1; index <= 400; ++index) balanced.push_back(index % 4 < 2 ? index : -index);
    double const large = editor::CompareSeeds(Gains(balanced), true).pValue;
    Check(large > 0.5 && large <= 1.0, "four hundred balanced seeds: " + std::to_string(large));
}
} // namespace

int main()
{
    ExactPValues();
    DecimalScores();
    DirectionAndCounts();
    FailedSeeds();
    SeveralComparisons();
    if (failures == 0) std::cout << "seed comparison: all checks passed\n";
    return failures == 0 ? 0 : 1;
}
