// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file environment.cpp
 * @brief @NAME@ simulation adapter for the common ppokit-run learner.
 */
#include "task.hpp"
#include "world.hpp"

#include "ppokit/environment/sdk.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <filesystem>
#include <random>
#include <vector>

namespace {
using namespace @NAME@_example;

/**
 * @brief Writes the world of a host that asked for one (the viewer, a replay): the court as
 *        world.hpp lays it out. The world is read from the task and changes nothing in it:
 *        observations, rewards and dynamics are the same with or without a viewer.
 */
void WriteWorld(@TYPE@Task const& task, float* world)
{
    if (world == nullptr) return;
    world[@NAME@_world::BallOffset + @NAME@_world::BallX] = static_cast<float>(task.BallX());
    world[@NAME@_world::BallOffset + @NAME@_world::BallY] = static_cast<float>(task.BallY());
    world[@NAME@_world::PaddleOffset + @NAME@_world::PaddleX] = static_cast<float>(task.PaddleX());
    world[@NAME@_world::PaddleOffset + @NAME@_world::PaddleHalfWidth] =
        static_cast<float>(@TYPE@Task::PaddleHalfWidth);
    world[@NAME@_world::ScoreOffset + @NAME@_world::Hits] = static_cast<float>(task.Hits());
    world[@NAME@_world::ScoreOffset + @NAME@_world::GoalHits] = static_cast<float>(@TYPE@Task::GoalHits);
    world[@NAME@_world::ScoreOffset + @NAME@_world::Missed] = task.Missed() ? 1.F : 0.F;
}

class @TYPE@Environment final
{
public:
    static constexpr std::size_t MetricCount = 1;
    /** @brief Two games share nothing, so they may run on two threads. */
    static constexpr bool ParallelInstances = true;

    @TYPE@Environment(std::filesystem::path const& /*project*/, std::uint64_t seed)
        : task_(static_cast<std::uint32_t>(seed)), scenarioRng_(static_cast<std::uint32_t>(seed ^ 0x9e3779b9U))
    {
    }

    /** @brief Start an episode and publish its first observation. */
    void Reset(float* observation, float* world)
    {
        task_.Configure({std::uniform_real_distribution<double>(minimumSpeed_, maximumSpeed_)(scenarioRng_)});
        Observation const value = task_.Reset();
        std::copy(value.begin(), value.end(), observation);
        WriteWorld(task_, world);
    }

    /** @brief Report the stage promotion metric declared by task.json. */
    void EpisodeMetrics(double* metrics) const { metrics[0] = task_.Succeeded() ? 1.0 : 0.0; }

    /** @brief Apply the ball speed range selected by PPOKit's common curriculum. */
    void ApplyCurriculumStage(std::string const& name, std::string const& payload)
    {
        auto const stage = nlohmann::json::parse(payload);
        if (!stage.contains("ball_speed") || !stage.at("ball_speed").is_array()
            || stage.at("ball_speed").size() != 2)
            throw std::invalid_argument("curriculum stage '" + name + "' requires ball_speed [min,max]");
        double const minimum = stage.at("ball_speed").at(0).get<double>();
        double const maximum = stage.at("ball_speed").at(1).get<double>();
        if (!std::isfinite(minimum) || !std::isfinite(maximum) || minimum <= 0.0 || minimum > maximum)
            throw std::invalid_argument("curriculum stage '" + name + "' has an invalid ball speed range");
        minimumSpeed_ = minimum;
        maximumSpeed_ = maximum;
    }

    /** @brief Apply one action through the task without owning any PPO logic. */
    ppokit::runtime::StepEnd Step(float const* action, float* observation, float* world,
        double* rewardChannels)
    {
        Action applied{};
        std::copy_n(action, applied.size(), applied.begin());
        Observation next{};
        auto const outcome = task_.Step(applied, next);
        std::copy(next.begin(), next.end(), observation);
        WriteWorld(task_, world);
        std::copy_n(task_.LastRewardChannels(), Layout::Reward::Count, rewardChannels);
        return outcome.end;
    }

    /** @brief Apply task.json reward-channel weights. */
    void SetWeights(double const* weights)
    {
        task_.SetRewardWeights(std::vector<double>(weights, weights + Layout::Reward::Count));
    }

    /** @brief Return task.json reward-channel weights. */
    void Weights(double* weights) const
    {
        std::vector<double> const values = task_.RewardWeights();
        std::copy(values.begin(), values.end(), weights);
    }

private:
    @TYPE@Task task_;
    std::mt19937 scenarioRng_;
    double minimumSpeed_ = @TYPE@Task::DefaultBallSpeed;
    double maximumSpeed_ = @TYPE@Task::DefaultBallSpeed;
};
} // namespace

PPOKIT_ENVIRONMENT(@TYPE@Environment, "@NAME@", ObservationSize, ActionSize, Layout::Reward::Count, @NAME@_world::Size)
