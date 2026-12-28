// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file reward_probe.cpp
 * @brief Random play that measures the points of each reward (reward_probe.hpp).
 */
#include "reward_probe.hpp"

#include "ppokit_run_tools.hpp"

#include "ppokit/compute/computed_environment.hpp"
#include "ppokit/environment/environment_library.hpp"
#include "ppokit/runtime/curriculum.hpp"
#include "ppokit/schema/action_commands.hpp"
#include "ppokit/schema/network_schema.hpp"
#include "ppokit/schema/task_schema.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <vector>

namespace ppokit::tools {
namespace {

constexpr auto PlayingTime = std::chrono::seconds(2);
constexpr std::size_t MaximumEpisodes = 50000;
constexpr std::uint64_t Seed = 1;
/** @brief Longest time an action is held, in steps. */
constexpr int LongestHold = 32;

/** @brief Whether an action component may be used in the state `observation`. */
bool Active(schema::TaskSchema const& task, std::size_t axis, float const* observation)
{
    for (schema::ActionActivity const& activity : task.activities)
    {
        if (activity.axis != axis) continue;
        bool const above = observation[activity.feature] > activity.threshold;
        if (above != (activity.test == schema::ActivityTest::Above)) return false;
    }
    return true;
}

/** @brief Draws the action of one agent. */
void DrawAction(schema::TaskSchema const& task, std::mt19937_64& random, float* action)
{
    for (schema::ActionGroup const& group : task.actions)
    {
        for (std::size_t component = 0; component < group.Size(); ++component)
        {
            float& value = action[group.offset + component];
            switch (group.head)
            {
            case schema::ActionHead::Gaussian:
                value = static_cast<float>(std::uniform_real_distribution<double>(group.lowerBound, group.upperBound)(random));
                break;
            case schema::ActionHead::Bernoulli:
                value = std::bernoulli_distribution(0.5)(random) ? 1.F : 0.F;
                break;
            case schema::ActionHead::Categorical:
                value = static_cast<float>(std::uniform_int_distribution<std::size_t>(0, group.categories - 1)(random));
                break;
            }
        }
    }
}

/** @brief The drawn action made legal in this state: masked categories and inactive components. */
void Allow(schema::TaskSchema const& task, std::mt19937_64& random, float const* observation, float* action)
{
    for (schema::ActionGroup const& group : task.actions)
    {
        for (std::size_t component = 0; component < group.Size(); ++component)
        {
            float& value = action[group.offset + component];
            if (group.maskOffset)
            {
                float const* const allowed = observation + *group.maskOffset + component * group.categories;
                if (!(allowed[static_cast<std::size_t>(value)] > 0.5F))
                {
                    std::vector<std::size_t> choices;
                    for (std::size_t choice = 0; choice < group.categories; ++choice)
                        if (allowed[choice] > 0.5F) choices.push_back(choice);
                    if (!choices.empty())
                    {
                        std::uniform_int_distribution<std::size_t> pick(0, choices.size() - 1);
                        value = static_cast<float>(choices[pick(random)]);
                    }
                }
            }
            if (!Active(task, group.offset + component, observation))
            {
                // What the environment receives when the policy leaves the component out.
                value = group.mapping == schema::ActionMapping::Tanh
                    ? schema::TanhCommand(0.F, static_cast<float>(group.lowerBound), static_cast<float>(group.upperBound))
                    : 0.F;
            }
        }
    }
}

} // namespace

editor::RewardProbe ProbeRewards(schema::Project const& project)
{
    RequireBuilt(project);
    compute::ProjectTask const projectTask = compute::LoadProjectTask(project);
    schema::TaskSchema const& task = projectTask.effective;
    std::filesystem::path const file = schema::FindLibrary(
        project, project.environmentLibrary, schema::ReadProgramRegistry(PPOKIT_PROGRAM_REGISTRY));
    if (file.empty()) throw std::runtime_error("environment library '" + project.environmentLibrary + "' not found");
    auto const library = compute::OpenEnvironment(project, projectTask, file);
    library->VerifyTaskContract(schema::SemanticHash(projectTask.native));
    PpokitEnvironmentInfo const& info = library->Info();
    if (info.observationSize != task.observation.size || info.actionSize != task.actionSize
        || library->WrittenObservationSize() != projectTask.native.observation.size
        || library->WrittenRewardChannels() != projectTask.native.rewards.size() || info.rewardChannels != task.rewards.size() || info.agentCapacity != task.maximumAgents)
    {
        throw std::runtime_error("the environment and task.json do not have the same sizes: rebuild the environment");
    }

    environment::Environment game(library, project.root, Seed);
    game.SetLearning(false);
    if (project.RunsCommonCurriculum())
    {
        runtime::OrchestrationPlan const plan = runtime::LoadOrchestrationPlan(project.root / project.externalCurriculum);
        if (!plan.stages.empty()) game.ApplyCurriculumStage(plan.stages.front().name, plan.stages.front().payload);
    }
    // The points themselves: the page multiplies them by the weight it shows, 0 included.
    game.SetWeights(std::vector<double>(info.rewardChannels, 1.0).data());

    std::size_t const agents = info.agentCapacity;
    std::vector<float> observation(agents * info.observationSize);
    std::vector<std::uint8_t> available(agents);
    std::vector<float> world(agents * info.worldSize);
    std::vector<float> drawn(agents * info.actionSize);
    std::vector<float> action(agents * info.actionSize);
    std::vector<double> rewards(agents);
    std::vector<double> channels(agents * info.rewardChannels);
    float* const worldRows = world.empty() ? nullptr : world.data();

    editor::RewardProbe probe;
    for (schema::RewardChannel const& channel : task.rewards)
    {
        editor::RewardSample sample;
        sample.name = channel.name;
        sample.potential = channel.potential;
        probe.channels.push_back(std::move(sample));
    }
    // Steps of the episode that gave each reward to each agent.
    std::vector<std::size_t> times(agents * info.rewardChannels);
    // Whether each agent took part in the episode, and the points of its last step: the episode ends there for
    // an agent that is lost before its team; one that only leaves for a while plays on.
    std::vector<std::uint8_t> played(agents);
    std::vector<double> lastPoints(agents * info.rewardChannels);
    std::mt19937_64 random(Seed);
    auto const end = std::chrono::steady_clock::now() + PlayingTime;
    std::size_t unfinished = 0;
    bool playing = true;
    while (playing && probe.episodes < MaximumEpisodes)
    {
        std::vector<editor::RewardSample> const finished = probe.channels;
        game.Reset(observation.data(), available.data(), worldRows);
        std::size_t const hold = static_cast<std::size_t>(std::uniform_int_distribution<int>(1, LongestHold)(random));
        std::size_t steps = 0;
        std::fill(times.begin(), times.end(), std::size_t{0});
        std::fill(played.begin(), played.end(), std::uint8_t{0});
        runtime::StepEnd ended = runtime::StepEnd::Running;
        while (!runtime::EndsEpisode(ended))
        {
            if (std::chrono::steady_clock::now() >= end)
            {
                playing = false;
                unfinished = steps;
                break;
            }
            if (steps != 0) game.BeginStep(observation.data(), available.data(), worldRows);
            std::vector<std::uint8_t> const acting = available;
            for (std::size_t agent = 0; agent < agents; ++agent)
            {
                float* const choice = drawn.data() + agent * info.actionSize;
                if (steps % hold == 0) DrawAction(task, random, choice);
                std::copy_n(choice, info.actionSize, action.data() + agent * info.actionSize);
                if (acting[agent] != 0)
                    Allow(task, random, observation.data() + agent * info.observationSize, action.data() + agent * info.actionSize);
            }
            ended = game.Step(action.data(), observation.data(), available.data(), worldRows, rewards.data(), channels.data());
            ++steps;
            for (std::size_t agent = 0; agent < agents; ++agent)
            {
                if (acting[agent] == 0) continue;
                played[agent] = 1;
                for (std::size_t channel = 0; channel < info.rewardChannels; ++channel)
                {
                    editor::RewardSample& sample = probe.channels[channel];
                    double const points = channels[agent * info.rewardChannels + channel];
                    ++sample.steps;
                    double& latest = lastPoints[agent * info.rewardChannels + channel];
                    latest = 0.0;
                    if (!std::isfinite(points)) ++sample.notFinite;
                    if (points == 0.0 || !std::isfinite(points)) continue;
                    std::size_t& given = times[agent * info.rewardChannels + channel];
                    sample.mostTimes = std::max(sample.mostTimes, ++given);
                    sample.least = sample.given == 0 ? points : std::min(sample.least, points);
                    sample.most = sample.given == 0 ? points : std::max(sample.most, points);
                    ++sample.given;
                    sample.points += points;
                    latest = points;
                }
            }
        }
        if (!runtime::EndsEpisode(ended))
        {
            // Half an episode says nothing of its end: it only counts when there is no whole one.
            if (probe.episodes != 0) probe.channels = finished;
            break;
        }
        ++probe.episodes;
        for (std::size_t channel = 0; channel < info.rewardChannels; ++channel)
        {
            editor::RewardSample& sample = probe.channels[channel];
            bool given = false;
            for (std::size_t agent = 0; agent < agents; ++agent)
            {
                if (played[agent] == 0) continue;
                given = given || times[agent * info.rewardChannels + channel] != 0;
                ++sample.endSteps;
                double const points = lastPoints[agent * info.rewardChannels + channel];
                if (points == 0.0) continue;
                ++sample.givenAtTheEnd;
                sample.pointsAtTheEnd += points;
            }
            if (given) ++sample.episodes;
        }
        if (steps >= probe.longestEpisode)
        {
            bool const cut = ended == runtime::StepEnd::Truncated;
            probe.reachedTimeLimit = cut || (steps == probe.longestEpisode && probe.reachedTimeLimit);
            probe.longestEpisode = steps;
        }
    }
    if (probe.episodes == 0) probe.longestEpisode = unfinished;
    return probe;
}

} // namespace ppokit::tools
