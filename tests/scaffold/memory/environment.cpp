/**
 * @file environment.cpp
 * @brief memory simulation adapter for the common ppokit-run learner.
 */
#include "task.hpp"
#include "world.hpp"

#include "ppokit/environment/sdk.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <filesystem>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace memory_example;

/** @brief A side as the world writes it. */
float WorldSide(Side side) noexcept
{
    return side == Side::Left ? memory_world::LeftSide : memory_world::RightSide;
}

/**
 * @brief Writes the world of a host that asked for one (the viewer, a replay) as world.hpp
 *        lays it out. The world is read from the task and changes nothing in it:
 *        observations, rewards and dynamics are the same with or without a viewer.
 */
void WriteWorld(MemoryTask const& task, float* world)
{
    if (world == nullptr) return;
    float* const runner = world + memory_world::RunnerOffset;
    runner[memory_world::RunnerCell] = static_cast<float>(task.Cell());
    runner[memory_world::CorridorCells] = static_cast<float>(task.CorridorCells());
    runner[memory_world::LampSide] = WorldSide(task.Lamp());
    runner[memory_world::LampLit] = task.LampLit() ? 1.F : 0.F;
    runner[memory_world::DoorTaken] = task.DoorTaken() ? WorldSide(task.Door()) : memory_world::NoSide;
    runner[memory_world::DoorCorrect] = task.Succeeded() ? 1.F : 0.F;
}

class MemoryEnvironment final
{
public:
    static constexpr std::size_t MetricCount = 1;

    MemoryEnvironment(std::filesystem::path const& /*project*/, std::uint64_t seed)
        : task_(static_cast<std::uint32_t>(seed)), scenarioRng_(static_cast<std::uint32_t>(seed ^ 0x9e3779b9U))
    {
    }

    /** @brief Start an episode and publish its first observation: the only one with the lamp lit. */
    void Reset(float* observation, float* world)
    {
        task_.Configure(
            {static_cast<double>(std::uniform_int_distribution<int>(minimumLength_, maximumLength_)(scenarioRng_))});
        Observation const value = task_.Reset();
        std::copy(value.begin(), value.end(), observation);
        WriteWorld(task_, world);
    }

    /** @brief Report the stage promotion metric declared by task.json. */
    void EpisodeMetrics(double* metrics) const { metrics[0] = task_.Succeeded() ? 1.0 : 0.0; }

    /** @brief Apply the corridor lengths selected by PPOKit's common curriculum: {"corridor_length": [min, max]}. */
    void ApplyCurriculumStage(std::string const& name, std::string const& payload)
    {
        auto const stage = nlohmann::json::parse(payload);
        if (!stage.contains("corridor_length") || !stage.at("corridor_length").is_array()
            || stage.at("corridor_length").size() != 2 || !stage.at("corridor_length").at(0).is_number_integer()
            || !stage.at("corridor_length").at(1).is_number_integer())
            throw std::invalid_argument("curriculum stage '" + name + "' requires corridor_length [min,max]");
        int const minimum = stage.at("corridor_length").at(0).get<int>();
        int const maximum = stage.at("corridor_length").at(1).get<int>();
        if (minimum < 1 || minimum > maximum)
            throw std::invalid_argument("curriculum stage '" + name + "' has an invalid corridor length range");
        minimumLength_ = minimum;
        maximumLength_ = maximum;
    }

    /** @brief Apply one action through the task without owning any PPO logic. */
    ppokit::runtime::StepEnd Step(float const* action, float* observation, float* world, double* rewardChannels)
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
    MemoryTask task_;
    std::mt19937 scenarioRng_;
    int minimumLength_ = MemoryTask::DefaultCorridorLength;
    int maximumLength_ = MemoryTask::DefaultCorridorLength;
};
} // namespace

PPOKIT_ENVIRONMENT(MemoryEnvironment, "memory", ObservationSize, ActionSize, Layout::Reward::Count, memory_world::Size)
