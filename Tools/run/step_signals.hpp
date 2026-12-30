// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Tools/run/step_signals.hpp
 * @brief The buffers of one environment step, and the step itself.
 */
#pragma once

#include "ppokit/environment/environment_library.hpp"
#include "ppokit/runtime/observers.hpp"
#include "ppokit/schema/action_commands.hpp"
#include "ppokit/schema/task_schema.hpp"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace ppokit::tools {

/**
 * @brief The buffers of the run loop, agentCapacity rows each: the state the agents act on
 *        (`current`), and what the step returns.
 */
struct StepSignals final
{
    std::size_t agents;
    std::size_t channelCount;
    std::vector<float> current;
    std::vector<std::uint8_t> currentAvailable;
    std::vector<float> observation;
    std::vector<std::uint8_t> available;
    std::vector<float> world;
    std::vector<float> action;
    std::vector<double> rewards;
    std::vector<double> channels;
    /** @brief The channels in float, as the observers read them. */
    std::vector<float> channelValues;
    /** @brief What the environment receives instead of `action` with "map": "tanh" (Commands). */
    schema::ActionCommands mapping;
    std::vector<float> commands;

    StepSignals(PpokitEnvironmentInfo const& info, schema::TaskSchema const& task)
        : agents(info.agentCapacity), channelCount(info.rewardChannels),
          current(agents * info.observationSize), currentAvailable(agents),
          observation(agents * info.observationSize), available(agents), world(agents * info.worldSize),
          action(agents * info.actionSize), rewards(agents), channels(agents * info.rewardChannels),
          channelValues(agents * info.rewardChannels), mapping(task)
    {
        if (mapping.Needed()) commands.reserve(action.size());
    }

    /** @brief The actions as the environment and the observers receive them. */
    float const* Commands() { return mapping.Of(action.data(), agents, commands); }
    /** @brief `action` holds commands already, not what a policy writes: Commands gives them as they are. */
    void TakeCommands() { mapping = schema::ActionCommands(); }

    float* World() noexcept { return world.empty() ? nullptr : world.data(); }

    /** @brief Starts an episode into `current`. */
    void Reset(environment::Environment& environment)
    {
        environment.Reset(current.data(), currentAvailable.data(), World());
    }

    /**
     * @brief Publish the physical step to observers, then prepare the state used by the next decision.
     * A truncation bootstraps on the final observation returned by Step. Only a continuing episode
     * has a BeginStep, whose observation and availability must also be the learner's bootstrap inputs.
     */
    runtime::StepEnd Step(environment::Environment& environment, runtime::ObserverSet& observers)
    {
        auto const end = environment.Step(Commands(), observation.data(), available.data(), World(), rewards.data(),
            channels.data());
        observers.Notify(Observed());
        if (!runtime::EndsEpisode(end))
        {
            environment.BeginStep(observation.data(), available.data(), World());
        }
        return end;
    }

    /** @brief The step's reward for the team: the mean over the agents that acted (the reward of one agent). */
    double TeamReward() const noexcept
    {
        double sum = 0.0;
        std::size_t acted = 0;
        for (std::size_t agent = 0; agent < agents; ++agent)
        {
            if (currentAvailable[agent] != 0)
            {
                sum += rewards[agent];
                ++acted;
            }
        }
        return acted == 0 ? 0.0 : sum / static_cast<double>(acted);
    }

    /** @brief Once the learner and reward ledger have consumed the acting rows, rotate the decision buffers. */
    void Advance() noexcept
    {
        current.swap(observation);
        currentAvailable.swap(available);
    }

    /** @brief The step as the observers see it. */
    runtime::ObservedStep Observed()
    {
        std::transform(channels.begin(), channels.end(), channelValues.begin(),
            [](double value) { return static_cast<float>(value); });
        runtime::ObservedStep step;
        step.agents = agents;
        step.observation = observation.data();
        step.world = world.empty() ? nullptr : world.data();
        step.actions = Commands();
        step.rewards = channelValues.data();
        return step;
    }
};

} // namespace ppokit::tools
