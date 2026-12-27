// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file pi_controller.cpp
 * @brief The opponent of the AI: two PI or PID loops, one per pump, tuned by a search on training seeds.
 * @details It loads tanks_environment, the very library that ppokit-run plays, so plant, seeds and metrics are the
 * same. The controller itself is in pid.hpp.
 * Three variants are searched one after the other: PI, PI with feedforward, PID with feedforward.
 *
 *   pi_controller <project folder> [episodes.csv]     search, then score on the confirmation episodes;
 *                                                     the file takes the second controller, episode by episode
 */
#include "pid.hpp"

#include "ppokit/environment/environment_library.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <random>
#include <vector>

namespace {

using plant::Gains;
constexpr int Parameters = 9;
constexpr Gains Lowest{1.0, 20.0, 1.0, 20.0, 0.0, 0.05, 0.0, 0.0, 0.0};
constexpr Gains Highest{1000.0, 2000.0, 1000.0, 2000.0, 2.0, 1.0, 1.2, 100.0, 100.0};
constexpr std::array<bool, Parameters> Logarithmic{true, true, true, true, false, false, false, false, false};

struct Score
{
    double error = 0.0;       // cm
    double errorDeviation = 0.0;
    double overflows = 0.0;
    double energy = 0.0;      // Wh
    int episodes = 0;
};

// Episodes of an evaluation campaign: `seeds` seeds from `first`, `perSeed` episodes each.
struct Campaign
{
    std::uint32_t first;
    std::uint32_t seeds;
    std::uint32_t perSeed;
};

constexpr Campaign Tuning{101, 8, 8};          // training seeds: neither validation (5001..) nor confirmation
constexpr Campaign Confirmation{9001, 8, 25};  // eval/tanks_confirmation.json

Score Play(std::shared_ptr<ppokit::environment::EnvironmentLibrary const> const& library,
    std::filesystem::path const& project, Campaign const& campaign, Gains const& gains, std::FILE* each = nullptr)
{
    auto const& info = library->Info();
    std::vector<float> observation(info.observationSize);
    std::vector<float> world(info.worldSize);
    std::vector<double> rewards(1);
    std::vector<double> channels(info.rewardChannels);
    std::array<std::uint8_t, 1> available{};
    std::vector<double> errors;
    Score score;
    std::uint32_t index = 0;
    for (std::uint32_t seed = campaign.first; seed < campaign.first + campaign.seeds; ++seed)
    {
        ppokit::environment::Environment environment(library, project, seed);
        for (std::uint32_t repeat = 0; repeat < campaign.perSeed; ++repeat, ++index)
        {
            environment.ResetEvaluation(seed, index, campaign.seeds * campaign.perSeed, observation.data(),
                available.data(), world.data());
            plant::Controller controller(gains);
            controller.Start(observation.data());
            ppokit::runtime::StepEnd end = ppokit::runtime::StepEnd::Running;
            while (end == ppokit::runtime::StepEnd::Running)
            {
                std::array<float, 2> action{};
                controller.Decide(observation.data(), action.data());
                end = environment.Step(action.data(), observation.data(), available.data(), world.data(),
                    rewards.data(), channels.data());
            }
            std::array<double, 3> metrics{};
            environment.EpisodeMetrics(metrics.data());
            errors.push_back(metrics[0]);
            if (each != nullptr)
            {
                std::fprintf(each, "%u,%u,%.6f,%.0f,%.3f\n", seed, index, metrics[0], metrics[1], metrics[2]);
            }
            score.error += metrics[0];
            score.overflows += metrics[1];
            score.energy += metrics[2];
        }
    }
    score.episodes = static_cast<int>(errors.size());
    score.error /= score.episodes;
    score.overflows /= score.episodes;
    score.energy /= score.episodes;
    for (double const error : errors) score.errorDeviation += (error - score.error) * (error - score.error);
    score.errorDeviation = std::sqrt(score.errorDeviation / (score.episodes - 1));
    return score;
}

// What the search minimises: the metric of the comparison, with half a centimetre for each overflow.
double Cost(Score const& score) { return score.error + 0.5 * score.overflows; }

double Value(double unit, int i)
{
    return Logarithmic[i] ? Lowest[i] * std::pow(Highest[i] / Lowest[i], unit)
                          : Lowest[i] + unit * (Highest[i] - Lowest[i]);
}

// What a variant may use beyond the plain PI.
struct Variant
{
    char const* name;
    bool feedforward;
    bool derivative;
};

// Random search then a pattern search, in the unit box.
Gains Search(std::shared_ptr<ppokit::environment::EnvironmentLibrary const> const& library,
    std::filesystem::path const& project, Variant const& variant)
{
    std::mt19937 random(1);
    auto const draw = [&random]() { return static_cast<double>(random()) / 4294967296.0; };
    auto const gains = [&variant](Gains const& unit) {
        Gains value{};
        for (int i = 0; i < Parameters; ++i) value[i] = Value(unit[i], i);
        if (!variant.feedforward) value[6] = 0.0;
        if (!variant.derivative) value[7] = value[8] = 0.0;
        return value;
    };
    Gains best{};
    double bestCost = 1e9;
    for (int candidate = 0; candidate < 3000; ++candidate)
    {
        Gains unit{};
        for (double& x : unit) x = draw();
        double const cost = Cost(Play(library, project, Tuning, gains(unit)));
        if (cost < bestCost)
        {
            bestCost = cost;
            best = unit;
        }
    }
    for (double step = 0.1; step > 0.004; )
    {
        bool moved = false;
        for (int i = 0; i < Parameters; ++i)
        {
            for (double const direction : {step, -step})
            {
                Gains unit = best;
                unit[i] = std::clamp(unit[i] + direction, 0.0, 1.0);
                double const cost = Cost(Play(library, project, Tuning, gains(unit)));
                if (cost < bestCost - 1e-6)
                {
                    bestCost = cost;
                    best = unit;
                    moved = true;
                }
            }
        }
        if (!moved) step *= 0.5;
    }
    return gains(best);
}

void Report(char const* name, Gains const& g, Score const& tuning, Score const& score)
{
    std::printf("%s\n  pump 1 -> tank 2: Kp %.3g V/m, Ti %.3g s; pump 2 -> tank 1: Kp %.3g V/m, Ti %.3g s\n"
                "  set-point weight %.3g, filter share %.3g, feedforward share %.3g, Td %.3g s and %.3g s\n",
        name, g[0], g[1], g[2], g[3], g[4], g[5], g[6], g[7], g[8]);
    std::printf("  tuning (%d episodes):       error %.3f cm, overflows %.3f\n", tuning.episodes, tuning.error,
        tuning.overflows);
    std::printf("  confirmation (%d episodes): level_error_cm %.3f +- %.3f (95 %%), overflows %.3f, pump_energy_wh %.1f\n",
        score.episodes, score.error, 1.96 * score.errorDeviation / std::sqrt(score.episodes), score.overflows,
        score.energy);
}

} // namespace

int main(int argc, char** argv)
{
    try
    {
        std::filesystem::path const project = argc > 1 ? argv[1] : ".";
        auto const library = ppokit::environment::EnvironmentLibrary::Open("tanks_environment", project);
        std::printf("Relative gain (pump 1, tank 1) = %.3f: pump 1 is paired with tank 2.\n",
            1.0 / (1.0 - (1.0 - plant::Split1) * (1.0 - plant::Split2) / (plant::Split1 * plant::Split2)));
        constexpr std::array<Variant, 3> Variants{{{"Decentralised PI", false, false},
            {"PI with static decoupling feedforward", true, false},
            {"PID with static decoupling feedforward", true, true}}};
        for (std::size_t v = 0; v < Variants.size(); ++v)
        {
            Gains const gains = Search(library, project, Variants[v]);
            // One line per confirmation episode of the last one, to compare episode by episode with ppokit-run.
            std::FILE* const each = argc > 2 && v + 1 == Variants.size() ? std::fopen(argv[2], "w") : nullptr;
            if (each != nullptr) std::fprintf(each, "seed,episode,level_error_cm,overflows,pump_energy_wh\n");
            Report(Variants[v].name, gains, Play(library, project, Tuning, gains),
                Play(library, project, Confirmation, gains, each));
            if (each != nullptr) std::fclose(each);
        }
        return 0;
    }
    catch (std::exception const& failure)
    {
        std::fprintf(stderr, "%s\n", failure.what());
        return 1;
    }
}
