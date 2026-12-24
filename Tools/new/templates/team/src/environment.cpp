// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file environment.cpp
 * @brief @NAME@ simulation adapter for the common ppokit-run learner: a team of agents.
 * @details A team environment works on rows of agents (Agents rows in every buffer) and says
 * which agents are present. ppokit-run owns PPO: the shared actor, the centralized critic
 * and the update are in the network library of project.json.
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
using namespace @NAME@_example;

/**
 * @brief Writes the world of a host that asked for one (the viewer, a replay), one row per
 *        agent as world.hpp lays it out. The world is read from the task and changes nothing
 *        in it: observations, rewards and dynamics are the same with or without a viewer.
 */
void WriteWorld(@TYPE@Task const& task, float* world)
{
    if (world == nullptr) return;
    std::fill(world, world + @TYPE@Task::Capacity * @NAME@_world::Size, 0.F);
    for (std::size_t agent = 0; agent < @TYPE@Task::Capacity; ++agent)
    {
        float* const row = world + agent * @NAME@_world::Size;
        if (agent < task.Count())
        {
            float* const own = row + @NAME@_world::AgentOffset;
            own[@NAME@_world::AgentX] = static_cast<float>(task.Agent(agent).x);
            own[@NAME@_world::AgentY] = static_cast<float>(task.Agent(agent).y);
            own[@NAME@_world::AgentPresent] = 1.F;
            own[@NAME@_world::AgentCrowded] = task.Crowded(agent) ? 1.F : 0.F;
        }
        for (std::size_t target = 0; target < task.Count(); ++target)
        {
            float* const entity = row + @NAME@_world::TargetsOffset + target * @NAME@_world::TargetValues;
            entity[@NAME@_world::TargetX] = static_cast<float>(task.Target(target).x);
            entity[@NAME@_world::TargetY] = static_cast<float>(task.Target(target).y);
            entity[@NAME@_world::TargetCovered] = task.Covered(target) ? 1.F : 0.F;
            entity[@NAME@_world::TargetShown] = 1.F;
        }
        float* const score = row + @NAME@_world::ScoreOffset;
        score[@NAME@_world::CoveredCount] = static_cast<float>(task.CoveredCount());
        score[@NAME@_world::TargetCount] = static_cast<float>(task.Count());
        score[@NAME@_world::Step] = static_cast<float>(task.Steps());
        score[@NAME@_world::StepLimit] = static_cast<float>(@TYPE@Task::StepLimit);
        score[@NAME@_world::CoverRadius] = static_cast<float>(@TYPE@Task::CoverRadius);
    }
}

class @TYPE@Environment final
{
public:
    /** @brief Rows of agents of every buffer: a team. */
    static constexpr std::size_t Agents = @TYPE@Task::Capacity;
    static constexpr std::size_t MetricCount = 2;
    /** @brief Every state is in the object: the environments of a run may step on several threads. */
    static constexpr bool ParallelInstances = true;

    @TYPE@Environment(std::filesystem::path const& /*project*/, std::uint64_t seed)
        : task_(static_cast<std::uint32_t>(seed)), scenarioRng_(static_cast<std::uint32_t>(seed ^ 0x9e3779b9U))
    {
    }

    /** @brief Start an episode and publish what each agent observes. */
    void Reset(float* observations, std::uint8_t* available, float* world)
    {
        task_.SetTeamSize(std::uniform_int_distribution<std::size_t>(minimumTeam_, maximumTeam_)(scenarioRng_));
        task_.Reset();
        task_.Observe(observations, available);
        WriteWorld(task_, world);
    }

    /** @brief Report the metrics declared by task.json: success, share of the targets covered. */
    void EpisodeMetrics(double* metrics) const
    {
        metrics[0] = task_.Succeeded() ? 1.0 : 0.0;
        metrics[1] = task_.CoveredShare();
    }

    /** @brief Apply the team sizes selected by PPOKit's common curriculum: {"team_size": [min, max]}. */
    void ApplyCurriculumStage(std::string const& name, std::string const& payload)
    {
        auto const stage = nlohmann::json::parse(payload);
        if (!stage.contains("team_size") || !stage.at("team_size").is_array() || stage.at("team_size").size() != 2
            || !stage.at("team_size").at(0).is_number_unsigned() || !stage.at("team_size").at(1).is_number_unsigned())
            throw std::invalid_argument("curriculum stage '" + name + "' requires team_size [min,max]");
        std::size_t const minimum = stage.at("team_size").at(0).get<std::size_t>();
        std::size_t const maximum = stage.at("team_size").at(1).get<std::size_t>();
        if (minimum < Layout::MinimumAgents || maximum > @TYPE@Task::Capacity || minimum > maximum)
            throw std::invalid_argument("curriculum stage '" + name + "' has an invalid team size range");
        minimumTeam_ = minimum;
        maximumTeam_ = maximum;
    }

    /** @brief Apply every agent's action through the task without owning any PPO logic. */
    ppokit::runtime::StepEnd Step(float const* actions, float* observations, std::uint8_t* available, float* world,
        double* rewards, double* rewardChannels)
    {
        ppokit::runtime::StepEnd const end = task_.Step(actions, rewards, rewardChannels);
        task_.Observe(observations, available);
        WriteWorld(task_, world);
        return end;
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
    std::size_t minimumTeam_ = @TYPE@Task::DefaultTeamSize;
    std::size_t maximumTeam_ = @TYPE@Task::DefaultTeamSize;
};
} // namespace

PPOKIT_ENVIRONMENT(@TYPE@Environment, "@NAME@", ObservationSize, ActionSize, Layout::Reward::Count, @NAME@_world::Size)
