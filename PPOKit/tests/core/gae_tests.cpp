// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Semantics and bit-exactness of the shared GAE helpers.
 */
#include "ppokit/core/gae.hpp"
#include "ppokit/runtime/advantages.hpp"
#include "ppokit/runtime/rollout.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace {

using ppokit::core::GaeStep;
using ppokit::core::TemporalDifference;

int failures = 0;

void Check(bool condition, std::string const& description)
{
    if (!condition)
    {
        std::cerr << "FAILED: " << description << '\n';
        ++failures;
    }
}

template<typename Scalar>
bool SameBits(Scalar left, Scalar right) noexcept
{
    return std::memcmp(&left, &right, sizeof(Scalar)) == 0;
}

/** @brief The same advantage as a team learner wrote it before the engine had one, in float. */
float TeamReference(float reward, float value, float nextValue, float followingAdvantage, float gamma,
    float lambda, bool terminated, bool truncated) noexcept
{
    float const bootstrap = terminated ? 0.F : nextValue;
    float const trace = terminated || truncated ? 0.F : followingAdvantage;
    return reward + gamma * bootstrap - value + gamma * lambda * trace;
}

/** @brief The same advantage as a learner of one agent wrote it before the engine had one, in double. */
double SingleReference(double reward, double value, double nextValue, double followingAdvantage, double gamma,
    double lambda, bool terminated, bool truncated) noexcept
{
    double const delta = reward + (terminated ? 0 : gamma * nextValue) - value;
    return delta + ((terminated || truncated) ? 0 : gamma * lambda * followingAdvantage);
}

void EpisodeEndSemantics()
{
    constexpr double Gamma = 0.9;
    constexpr double Lambda = 0.5;
    // Running transition: bootstrap and trace both used.
    double const running = GaeStep(1.0, 2.0, 3.0, 4.0, Gamma, Lambda, false, false);
    Check(std::abs(running - (1.0 + Gamma * 3.0 - 2.0 + Gamma * Lambda * 4.0)) < 1e-12,
        "running transition bootstraps and continues the trace");
    // Truncation (time limit): bootstrap kept, trace cut.
    double const truncated = GaeStep(1.0, 2.0, 3.0, 4.0, Gamma, Lambda, false, true);
    Check(std::abs(truncated - (1.0 + Gamma * 3.0 - 2.0)) < 1e-12,
        "truncation keeps the bootstrap but stops the trace");
    // Termination: no bootstrap, no trace.
    double const terminated = GaeStep(1.0, 2.0, 3.0, 4.0, Gamma, Lambda, true, false);
    Check(std::abs(terminated - (1.0 - 2.0)) < 1e-12, "termination drops bootstrap and trace");
    Check(TemporalDifference(1.0, 2.0, 1e300, true, Gamma) == -1.0,
        "a terminal next value is never read");
    // A non-finite advantage of the next episode must not leak across a reset.
    double const isolated = GaeStep(1.0, 2.0, 3.0, std::nan(""), Gamma, Lambda, false, true);
    Check(std::isfinite(isolated), "next-episode advantage cannot cross a truncation");
}

void ExtremeAdvantageNormalization()
{
    struct Row final
    {
        using ScalarType [[maybe_unused]] = float;
        float advantage{};
        float value{};
        float valueTarget{};
        bool learnable = true;
    };
    float const huge = std::numeric_limits<float>::max() / 2.F;
    std::array<Row, 4> rows{{{huge}, {huge}, {-huge}, {-huge}}};
    Check(ppokit::runtime::NormalizeLearnableAdvantages(rows.data(), rows.size()) == rows.size()
            && std::isfinite(rows[0].advantage) && std::isfinite(rows[3].advantage)
            && rows[0].advantage > 0.F && rows[3].advantage < 0.F,
        "advantage normalization survives overflowing sum and squares");

    ppokit::runtime::DynamicRolloutBuffer rollout(1, 2, 1);
    ppokit::runtime::DynamicTransition transition;
    transition.observation = {0.F, std::numeric_limits<float>::quiet_NaN()};
    transition.action = {0.F};
    bool refused = false;
    try { rollout.Append(transition); }
    catch (std::invalid_argument const&) { refused = true; }
    Check(refused, "a non-finite observation is refused before GAE");
}

struct FloatRow final
{
    using ScalarType = float;
    float advantage{};
    float value{};
    float valueTarget{};
    bool learnable = true;
};

/** @brief Values that differ by little, far from zero: a sum in float loses more than their difference. */
void NearlyConstantAdvantages()
{
    for (auto const& [low, high] : {std::pair<float, float>{10.1F, 10.1F}, {10.1F, 10.1002F}, {-10.1002F, -10.1F}})
    {
        std::vector<FloatRow> rows(2048);
        for (std::size_t row = 0; row < rows.size(); ++row) rows[row].advantage = row % 2 == 0 ? low : high;
        // A row that no agent played, far from the others: left out of the sums, and left as it is.
        rows.push_back({-5000.F, 0.F, 0.F, false});
        Check(ppokit::runtime::NormalizeLearnableAdvantages(rows.data(), rows.size()) == 2048, "every learnable row is counted");
        double const half = 0.5 * (static_cast<double>(high) - low);
        double const expected = half / std::sqrt(half * half + 1e-8);
        Check(std::abs(rows[0].advantage + expected) < 1e-4 && std::abs(rows[1].advantage - expected) < 1e-4,
            "advantages of " + std::to_string(low) + " and " + std::to_string(high) + ": " + std::to_string(rows[0].advantage) + " and "
                + std::to_string(rows[1].advantage) + ", expected -/+ " + std::to_string(expected));
        Check(rows.back().advantage == -5000.F, "a row that is not learnable keeps its advantage");
    }
}

/** @brief Values whose sum overflows a float, close to each other; and the same rows in another order. */
void LargeAndShuffledAdvantages()
{
    std::vector<FloatRow> rows(2048);
    for (std::size_t row = 0; row < rows.size(); ++row) rows[row].advantage = row % 2 == 0 ? 10.1e24F : 10.1002e24F;
    (void)ppokit::runtime::NormalizeLearnableAdvantages(rows.data(), rows.size());
    Check(std::abs(rows[0].advantage + 1.F) < 1e-3F && std::abs(rows[1].advantage - 1.F) < 1e-3F,
        "large advantages: " + std::to_string(rows[0].advantage) + " and " + std::to_string(rows[1].advantage));

    std::mt19937 generator(11);
    std::normal_distribution<float> draw(700.F, 1.F);
    for (FloatRow& row : rows) row.advantage = draw(generator);
    std::vector<FloatRow> reversed(rows.rbegin(), rows.rend());
    (void)ppokit::runtime::NormalizeLearnableAdvantages(rows.data(), rows.size());
    (void)ppokit::runtime::NormalizeLearnableAdvantages(reversed.data(), reversed.size());
    double worst = 0;
    for (std::size_t row = 0; row < rows.size(); ++row)
        worst = std::max(worst, std::abs(static_cast<double>(rows[row].advantage) - reversed[rows.size() - 1 - row].advantage));
    Check(worst < 1e-2, "the order of the rows hardly matters: " + std::to_string(worst));
}

/** @brief Ordinary advantages keep, bit for bit, the arithmetic that trained the models of before. */
void OrdinaryAdvantagesKeepTheirBits()
{
    std::mt19937 generator(5);
    for (float const center : {0.F, 0.5F, -3.F})
    {
        std::normal_distribution<float> draw(center, 1.F);
        std::vector<FloatRow> rows(4096);
        std::vector<float> expected(rows.size());
        float mean = 0.F;
        for (FloatRow& row : rows) mean += row.advantage = draw(generator);
        mean /= static_cast<float>(rows.size());
        float variance = 0.F;
        for (FloatRow const& row : rows) variance += (row.advantage - mean) * (row.advantage - mean);
        float const scale = 1.F / std::sqrt(variance / static_cast<float>(rows.size()) + 1e-8F);
        for (std::size_t row = 0; row < rows.size(); ++row) expected[row] = (rows[row].advantage - mean) * scale;
        (void)ppokit::runtime::NormalizeLearnableAdvantages(rows.data(), rows.size());
        bool same = true;
        for (std::size_t row = 0; row < rows.size(); ++row) same = same && rows[row].advantage == expected[row];
        Check(same, "the same bits as before around " + std::to_string(center));
    }
}

void ConstantTargetsExplainNothing()
{
    std::vector<FloatRow> rows(2048);
    for (std::size_t row = 0; row < rows.size(); ++row)
    {
        rows[row].valueTarget = 10.1F;
        rows[row].value = static_cast<float>(row % 2);
    }
    float const explained = ppokit::runtime::ExplainedVarianceOf(rows.data(), rows.size());
    Check(explained == 0.F, "targets that do not vary: nothing to explain, not " + std::to_string(explained));
}

template<typename Scalar, typename Reference>
void MatchesReferenceBitForBit(Reference reference, char const* description)
{
    std::mt19937 rng(20261121U);
    std::uniform_real_distribution<Scalar> magnitude(Scalar{-50}, Scalar{50});
    std::array<Scalar, 3> const gammas{Scalar(0.99), Scalar(0.995), Scalar(1)};
    std::array<Scalar, 3> const lambdas{Scalar(0.9), Scalar(0.95), Scalar(0)};
    bool identical = true;
    for (int sample = 0; sample < 200000; ++sample)
    {
        Scalar const reward = magnitude(rng);
        Scalar const value = magnitude(rng);
        Scalar const nextValue = magnitude(rng);
        Scalar const following = magnitude(rng);
        Scalar const gamma = gammas[static_cast<std::size_t>(sample) % gammas.size()];
        Scalar const lambda = lambdas[static_cast<std::size_t>(sample / 3) % lambdas.size()];
        bool const terminated = sample % 7 == 0;
        bool const truncated = sample % 5 == 0;
        Scalar const expected = reference(reward, value, nextValue, following, gamma, lambda, terminated, truncated);
        Scalar const actual = GaeStep(reward, value, nextValue, following, gamma, lambda, terminated, truncated);
        identical = identical && SameBits(expected, actual);
    }
    // Signed zeros are the classic place where a reordered expression diverges.
    for (Scalar const zero : {Scalar(0), -Scalar(0)})
    {
        for (bool const terminated : {false, true})
        {
            for (bool const truncated : {false, true})
            {
                Scalar const expected = reference(zero, zero, zero, zero, Scalar(0.99), Scalar(0.95), terminated, truncated);
                Scalar const actual = GaeStep(zero, zero, zero, zero, Scalar(0.99), Scalar(0.95), terminated, truncated);
                identical = identical && SameBits(expected, actual);
            }
        }
    }
    Check(identical, description);
}

} // namespace

int main()
{
    EpisodeEndSemantics();
    ExtremeAdvantageNormalization();
    LargeAndShuffledAdvantages();
        NearlyConstantAdvantages();
    OrdinaryAdvantagesKeepTheirBits();
    ConstantTargetsExplainNothing();
    MatchesReferenceBitForBit<float>(TeamReference, "GaeStep<float> reproduces the former team formula bit for bit");
    MatchesReferenceBitForBit<double>(SingleReference, "GaeStep<double> reproduces the former formula of one agent bit for bit");
    if (failures != 0)
    {
        std::cerr << failures << " GAE check(s) failed\n";
        return EXIT_FAILURE;
    }
    std::cout << "PPOKit GAE tests passed\n";
    return EXIT_SUCCESS;
}
