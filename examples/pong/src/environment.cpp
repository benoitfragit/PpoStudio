// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file environment.cpp
 * @brief pong simulation adapter for the common ppokit-run learner.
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
using namespace pong_game;

/**
 * @brief World floats published for the viewer and the replays: the court as world.hpp lays
 *        it out (ball, paddle, score). The variant the tests build with PONG_TEST_WORLD
 *        publishes the observation instead (ball and paddle as the policy sees them).
 */
#if defined(PONG_TEST_WORLD)
constexpr std::size_t WorldSize = ObservationSize;
#else
constexpr std::size_t WorldSize = pong_world::Size;
#endif

/**
 * @brief Writes the world of a host that asked for one. The world is read from the task and
 *        changes nothing in it: observations, rewards and dynamics are the same with or
 *        without a viewer.
 */
void WriteWorld(PongTask const& task, Observation const& observation, float* world)
{
    if (world == nullptr) return;
#if defined(PONG_TEST_WORLD)
    (void)task;
    std::copy(observation.begin(), observation.end(), world);
#else
    (void)observation;
    world[pong_world::BallOffset + pong_world::BallX] = static_cast<float>(task.BallX());
    world[pong_world::BallOffset + pong_world::BallY] = static_cast<float>(task.BallY());
    world[pong_world::PaddleOffset + pong_world::PaddleX] = static_cast<float>(task.PaddleX());
    world[pong_world::PaddleOffset + pong_world::PaddleHalfWidth] = static_cast<float>(PongTask::PaddleHalfWidth);
    world[pong_world::ScoreOffset + pong_world::Hits] = static_cast<float>(task.Hits());
    world[pong_world::ScoreOffset + pong_world::GoalHits] = static_cast<float>(PongTask::GoalHits);
    world[pong_world::ScoreOffset + pong_world::Missed] = task.Missed() ? 1.F : 0.F;
#endif
}

class PongEnvironment final
{
public:
    static constexpr std::size_t MetricCount = 1;

    PongEnvironment(std::filesystem::path const& /*project*/, std::uint64_t seed)
        : task_(static_cast<std::uint32_t>(seed)), scenarioRng_(static_cast<std::uint32_t>(seed ^ 0x9e3779b9U))
    {
    }

    /** @brief Start an episode and publish its first observation. */
    void Reset(float* observation, float* world)
    {
        task_.Configure({std::uniform_real_distribution<double>(minimumSpeed_, maximumSpeed_)(scenarioRng_)});
        Observation const value = task_.Reset();
        std::copy(value.begin(), value.end(), observation);
        WriteWorld(task_, value, world);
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
        WriteWorld(task_, next, world);
        std::copy_n(task_.LastRewardChannels(), Layout::Reward::Count, rewardChannels);
        return outcome.end;
    }

    /** @brief What the game knows, in its own units: Studio can draw an observation from it. */
    static void Describe(ppokit::signals::Catalog& signals)
    {
        signals.Vector("ball.position", 2).Names({"x", "y"});
        signals.Vector("ball.speed", 2, "per step").Names({"x", "y"});
        signals.Number("paddle.x");
    }

    void Write(ppokit::signals::Writer& out) const
    {
        double const position[]{task_.BallX(), task_.BallY()};
        double const speed[]{task_.BallSpeedX(), task_.BallSpeedY()};
        out.Vector("ball.position", position, 2);
        out.Vector("ball.speed", speed, 2);
        out.Number("paddle.x", task_.PaddleX());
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
    PongTask task_;
    std::mt19937 scenarioRng_;
    double minimumSpeed_ = PongTask::DefaultBallSpeed;
    double maximumSpeed_ = PongTask::DefaultBallSpeed;
};
} // namespace

PPOKIT_ENVIRONMENT(PongEnvironment, "pong", ObservationSize, ActionSize, Layout::Reward::Count, WorldSize)
