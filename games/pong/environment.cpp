/**
 * @file environment.cpp
 * @brief pong simulation adapter for the common ppokit-run learner.
 */
#include "task.hpp"

#include "ppokit/environment/sdk.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <filesystem>
#include <random>
#include <vector>

namespace {
using namespace pong_game;

class PongEnvironment final
{
public:
    static constexpr std::size_t MetricCount = 1;

    PongEnvironment(std::filesystem::path const& /*project*/, std::uint64_t seed)
        : task_(static_cast<std::uint32_t>(seed)), scenarioRng_(static_cast<std::uint32_t>(seed ^ 0x9e3779b9U))
    {
    }

    /** @brief Start an episode and publish its first observation. */
    void Reset(float* observation, float* /*world*/)
    {
        task_.Configure({std::uniform_real_distribution<double>(minimumSpeed_, maximumSpeed_)(scenarioRng_)});
        Observation const value = task_.Reset();
        std::copy(value.begin(), value.end(), observation);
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
    ppokit::runtime::StepEnd Step(float const* action, float* observation, float* /*world*/,
        double* rewardChannels)
    {
        Action applied{};
        std::copy_n(action, applied.size(), applied.begin());
        Observation next{};
        auto const outcome = task_.Step(applied, next);
        std::copy(next.begin(), next.end(), observation);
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
    PongTask task_;
    std::mt19937 scenarioRng_;
    double minimumSpeed_ = PongTask::DefaultBallSpeed;
    double maximumSpeed_ = PongTask::DefaultBallSpeed;
};
} // namespace

PPOKIT_ENVIRONMENT(PongEnvironment, "pong", ObservationSize, ActionSize, Layout::Reward::Count, 0)
