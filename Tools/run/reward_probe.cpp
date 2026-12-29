// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file reward_probe.cpp
 * @brief Random play that measures the points of each reward (reward_probe.hpp).
 */
#include "reward_probe.hpp"

#include "ppokit_run_tools.hpp"

#include "ppokit/editor/environment_samples.hpp"
#include "ppokit/environment/environment_library.hpp"
#include "ppokit/environment/python_requests.hpp"
#include "ppokit/runtime/curriculum.hpp"
#include "ppokit/schema/action_commands.hpp"
#include "ppokit/schema/network_schema.hpp"
#include "ppokit/schema/task_schema.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <memory>
#include <optional>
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

/** @brief Change one legal command for one present agent. Leave the generator of random play alone. */
void ChangeAction(editor::EnvironmentSamples& check, schema::TaskSchema const& task, editor::PlayRows const& rows,
    std::size_t step, std::vector<float>& action)
{
    for (schema::ActionGroup const& group : task.actions)
    {
        for (std::size_t i = 0; i < group.Size(); ++i)
        {
            std::size_t const axis = group.offset + i;
            if (!check.TryChange(step, axis)) continue;
            for (std::size_t seat = 0; seat < task.maximumAgents; ++seat)
            {
                std::size_t const agent = (check.FirstSeat() + seat) % task.maximumAgents;
                float const* const seen = rows.observation.data() + agent * task.observation.size;
                if (!rows.available[agent] || !Active(task, axis, seen)) continue;
                float& value = action[agent * task.actionSize + axis];
                float const original = value;
                if (group.head == schema::ActionHead::Categorical)
                {
                    for (std::size_t offset = 1; offset < group.categories; ++offset)
                    {
                        std::size_t const pick = (static_cast<std::size_t>(original) + offset) % group.categories;
                        if (group.maskOffset && !(seen[*group.maskOffset + i * group.categories + pick] > 0.5F)) continue;
                        value = static_cast<float>(pick);
                        break;
                    }
                }
                else if (group.head == schema::ActionHead::Bernoulli) value = 1.F - original;
                else value = static_cast<float>(original > (group.lowerBound + group.upperBound) / 2.0
                        ? group.lowerBound : group.upperBound);
                if (value == original) continue;
                check.Changed(axis);
                return;
            }
        }
    }
}

/** @brief Both commands play this loop. Only check needs a second instance of the game. */
editor::RewardProbe Play(schema::Project const& project, schema::TaskSchema const& task, editor::EnvironmentSamples* check,
    std::filesystem::path const& playingMarker = {})
{
    std::filesystem::path const file = schema::FindLibrary(
        project, project.environmentLibrary, schema::ReadProgramRegistry(PPOKIT_PROGRAM_REGISTRY));
    if (file.empty()) throw std::runtime_error("environment library '" + project.environmentLibrary + "' not found");
    auto const library = environment::EnvironmentLibrary::OpenFor(project, file);
    library->VerifyTaskContract(schema::SemanticHash(task));
    PpokitEnvironmentInfo const& info = library->Info();
    if (info.observationSize != task.observation.size || info.actionSize != task.actionSize
        || info.rewardChannels != task.rewards.size() || info.agentCapacity != task.maximumAgents)
    {
        throw std::runtime_error("the environment and task.json do not have the same sizes: rebuild the environment");
    }

    runtime::OrchestrationPlan plan;
    if (project.RunsCommonCurriculum())
        plan = runtime::LoadOrchestrationPlan(project.root / project.externalCurriculum);
    // The points themselves: the page multiplies them by the weight it shows, 0 included.
    std::vector<double> const weights(info.rewardChannels, 1.0);
    auto const create = [&](std::uint64_t seed) {
        auto game = std::make_unique<environment::Environment>(library, project.root, seed);
        game->SetLearning(false);
        if (!plan.stages.empty()) game->ApplyCurriculumStage(plan.stages.front().name, plan.stages.front().payload);
        game->SetWeights(weights.data());
        return game;
    };

    std::size_t const agents = info.agentCapacity;
    auto game = create(Seed);
    editor::PlayRows rows(task, info.worldSize);
    std::vector<float> drawn(agents * info.actionSize);
    std::vector<float> action(agents * info.actionSize);
    std::vector<std::uint8_t> acting(agents);
    std::unique_ptr<environment::Environment> twin;
    std::optional<editor::PlayRows> other;
    if (check)
    {
        other.emplace(task, info.worldSize);
        twin = create(Seed);
        std::filesystem::create_directory(playingMarker);
    }
    std::vector<float> alternative;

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
        // Two full episodes per seed: first reproduce the game, then vary just one action.
        // Recreate both after the trial, as the changed game may have consumed different random draws.
        bool comparing = check && check->CompareEpisode(probe.episodes);
        if (comparing && probe.episodes != 0 && probe.episodes % 2 == 0)
        {
            std::uint64_t const seed = Seed + probe.episodes / 2;
            // Return both interpreters to the Python worker pool before opening the next pair.
            game.reset();
            twin.reset();
            game = create(seed);
            twin = create(seed);
        }
        game->Reset(rows.observation.data(), rows.available.data(), rows.World());
        if (comparing) twin->Reset(other->observation.data(), other->available.data(), other->World());
        if (check)
        {
            check->BeginEpisode(probe.episodes);
            comparing = check->Observe(rows, comparing ? &*other : nullptr);
            if (check->Failed()) break;
        }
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
            if (steps != 0)
            {
                game->BeginStep(rows.observation.data(), rows.available.data(), rows.World());
                if (comparing) twin->BeginStep(other->observation.data(), other->available.data(), other->World());
                if (check) comparing = check->Observe(rows, comparing ? &*other : nullptr);
                if (check && check->Failed()) break;
            }
            acting = rows.available;
            for (std::size_t agent = 0; agent < agents; ++agent)
            {
                float* const choice = drawn.data() + agent * info.actionSize;
                if (steps % hold == 0) DrawAction(task, random, choice);
                std::copy_n(choice, info.actionSize, action.data() + agent * info.actionSize);
                if (acting[agent] != 0)
                    Allow(task, random, rows.observation.data() + agent * info.observationSize, action.data() + agent * info.actionSize);
            }
            if (comparing)
            {
                alternative = action;
                ChangeAction(*check, task, rows, steps, alternative);
            }
            ended = game->Step(action.data(), rows.observation.data(), rows.available.data(), rows.World(),
                rows.rewards.data(), rows.channels.data());
            if (check)
            {
                bool const differentEnd = comparing && ended != twin->Step(alternative.data(), other->observation.data(),
                    other->available.data(), other->World(), other->rewards.data(), other->channels.data());
                comparing = check->Observe(rows, comparing ? &*other : nullptr, &acting, differentEnd);
                if (check->Failed()) break;
            }
            ++steps;
            for (std::size_t agent = 0; agent < agents; ++agent)
            {
                if (acting[agent] == 0) continue;
                played[agent] = 1;
                for (std::size_t channel = 0; channel < info.rewardChannels; ++channel)
                {
                    editor::RewardSample& sample = probe.channels[channel];
                    double const points = rows.channels[agent * info.rewardChannels + channel];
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
        if (check && check->Failed()) break;
        if (!runtime::EndsEpisode(ended))
        {
            // Half an episode says nothing of its end: it only counts when there is no whole one.
            if (probe.episodes != 0) probe.channels = finished;
            break;
        }
        if (check) check->FinishEpisode();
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

} // namespace

editor::RewardProbe ProbeRewards(schema::Project const& project)
{
    RequireBuilt(project);
    return Play(project, schema::LoadTaskSchema(project.Task()), nullptr);
}

editor::EnvironmentReport CheckEnvironment(schema::Project const& project, std::filesystem::path const& playingMarker)
{
    RequireBuilt(project);
    schema::TaskSchema const task = schema::LoadTaskSchema(project.Task());
    environment::InspectPythonSignals const inspect;
    editor::EnvironmentSamples check(task);
    return check.Result(Play(project, task, &check, playingMarker));
}

} // namespace ppokit::tools
