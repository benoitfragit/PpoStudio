// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file src/editor/algorithm_catalog.cpp
 * @brief The algorithms offered beside PPO: DQN, SAC and imitation.
 */
#include "ppokit/editor/algorithm_catalog.hpp"

#include "ppokit/core/dqn_settings.hpp"
#include "ppokit/core/imitation_settings.hpp"
#include "ppokit/core/sac_settings.hpp"

#include <cmath>
#include <iomanip>
#include <sstream>
#include <string_view>

namespace ppokit::editor {
namespace {

using core::DqnParameter;
using core::ImitationParameter;
using core::SacParameter;

std::string Shown(double value)
{
    std::ostringstream text;
    text << std::setprecision(10) << value;
    return text.str();
}

constexpr std::size_t At(DqnParameter parameter) noexcept { return static_cast<std::size_t>(parameter); }
constexpr std::size_t At(ImitationParameter parameter) noexcept { return static_cast<std::size_t>(parameter); }
constexpr std::size_t At(SacParameter parameter) noexcept { return static_cast<std::size_t>(parameter); }

std::string CheckDqn(std::vector<double> const& values)
{
    double const steps = values[At(DqnParameter::RolloutSteps)];
    double const memory = values[At(DqnParameter::ReplaySteps)];
    std::string const unequal = UnequalShare(steps, values[At(DqnParameter::Environments)]);
    if (!unequal.empty()) return unequal;
    if (memory < steps)
    {
        return "The replay memory (" + Shown(memory) + " steps) is smaller than the steps of an update (" + Shown(steps)
            + "): the first ones are forgotten before they teach anything.";
    }
    return {};
}

std::string CheckSac(std::vector<double> const& values)
{
    double const steps = values[At(SacParameter::RolloutSteps)];
    double const memory = values[At(SacParameter::ReplaySteps)];
    double const random = values[At(SacParameter::RandomSteps)];
    double const minibatch = values[At(SacParameter::Minibatch)];
    std::string const unequal = UnequalShare(steps, values[At(SacParameter::Environments)]);
    if (!unequal.empty()) return unequal;
    if (memory < steps)
    {
        return "The replay memory (" + Shown(memory) + " steps) is smaller than the steps of an update (" + Shown(steps)
            + "): the first ones are forgotten before they teach anything.";
    }
    if (minibatch > memory)
    {
        return "The replay memory (" + Shown(memory) + " steps) never holds a minibatch (" + Shown(minibatch)
            + "): the training would never learn. Raise the first or lower the second.";
    }
    if (random > memory)
    {
        return "The random steps at the start (" + Shown(random) + ") are more than the replay memory holds (" + Shown(memory)
            + "): most are forgotten before they teach anything.";
    }
    return {};
}

/** @brief One agent, one action of one kind, and nothing the replay memory cannot take. */
std::string SingleAgentOffPolicy(schema::TaskSchema const& task, char const* name)
{
    if (task.maximumAgents > 1)
    {
        return std::string(name) + " learns one agent; this task has " + Shown(static_cast<double>(task.maximumAgents)) + ".";
    }
    for (schema::ObservationGroup const& group : task.observation.groups)
    {
        if (group.normalization.mode == core::ObservationNormalization::Running)
        {
            return std::string(name) + " does not learn with \"normalize\": \"running\" (group " + group.name + ").";
        }
    }
    return {};
}

std::string RefuseDqn(schema::TaskSchema const& task)
{
    std::string const shared = SingleAgentOffPolicy(task, "DQN");
    if (!shared.empty()) return shared;
    bool const one = task.actions.size() == 1 && task.actions.front().head == schema::ActionHead::Categorical
        && task.actions.front().Size() == 1;
    return one ? std::string() : "DQN learns one choice in a list, such as left or right: the task needs one categorical action and nothing "
                                 "else.";
}

std::string CheckImitation(std::vector<double> const& values)
{
    double const every = values[At(ImitationParameter::ValidationEvery)];
    if (every == 1.0) return "Every episode is kept aside and none is left to learn from: write 5 for one in five.";
    return every == 0.0
        ? "No episode is kept aside: nothing will say whether the copy also holds in situations it did not learn from."
        : std::string();
}

std::string RefuseImitation(schema::TaskSchema const& task)
{
    return task.maximumAgents > 1
        ? "Imitation learns one agent; this task has " + Shown(static_cast<double>(task.maximumAgents)) + "."
        : std::string();
}

std::string RefuseSac(schema::TaskSchema const& task)
{
    std::string const shared = SingleAgentOffPolicy(task, "SAC");
    if (!shared.empty()) return shared;
    for (schema::ActionGroup const& group : task.actions)
    {
        if (group.head != schema::ActionHead::Gaussian)
        {
            return "SAC learns continuous actions only (an amount, such as a speed); '" + group.name + "' is a choice. "
                   "Choose PPO.";
        }
    }
    if (!task.activities.empty())
    {
        return "SAC cannot learn an action that is off in some situations (\"active\" in task.json). Choose PPO.";
    }
    return {};
}

} // namespace

std::string UnequalShare(double rolloutSteps, double environments)
{
    double const remainder = std::fmod(rolloutSteps, environments);
    if (remainder == 0.0) return {};
    double const below = rolloutSteps - remainder;
    std::string const proposal = below > 0.0 ? Shown(below) + " or " + Shown(below + environments)
                                             : Shown(below + environments);
    return Shown(environments) + " environments cannot share " + Shown(rolloutSteps)
        + " rollout steps equally: the training will not start. Use rollout_steps " + proposal
        + ", or a number of environments that divides the rollout.";
}

std::vector<AlgorithmEntry> const& AlgorithmCatalog()
{
    static std::vector<AlgorithmEntry> const entries{
        {"dqn", "DQN",
            "DQN: one agent that picks one choice in a list, such as left, right or stay. It learns many times from each "
            "step it remembers, which helps when the environment is slow. No network with a memory (gru, lstm).",
            core::DqnParameterSpecs.data(), core::DqnParameterCount, &DqnParameterHelp,
            {At(DqnParameter::LearningRate), At(DqnParameter::Gamma), At(DqnParameter::RolloutSteps),
                At(DqnParameter::GradientSteps), At(DqnParameter::ReplaySteps), At(DqnParameter::ExplorationUpdates)},
            &CheckDqn, &RefuseDqn},
        {"sac", "SAC",
            "SAC: one agent that sets amounts, such as a speed or the opening of a valve. It learns many times from each "
            "step it remembers, which helps when the environment is slow; when steps cost nothing, PPO may end better. "
            "No network with a memory (gru, lstm).",
            core::SacParameterSpecs.data(), core::SacParameterCount, &SacParameterHelp,
            {At(SacParameter::LearningRate), At(SacParameter::Gamma), At(SacParameter::RolloutSteps),
                At(SacParameter::GradientSteps), At(SacParameter::ReplaySteps), At(SacParameter::RandomSteps)},
            &CheckSac, &RefuseSac},
        {"imitation", "Imitation",
            "Imitation: the agent copies a teacher, such as a controller you already have or a person. It learns from recorded "
            "episodes (demonstrations), in seconds or minutes, and needs no reward. It does not become better than its "
            "teacher. One agent; no network with a memory (gru, lstm).",
            core::ImitationParameterSpecs.data(), core::ImitationParameterCount, &ImitationParameterHelp,
            {At(ImitationParameter::LearningRate), At(ImitationParameter::GradientSteps), At(ImitationParameter::Minibatch)},
            &CheckImitation, &RefuseImitation},
    };
    return entries;
}

bool CopiesATeacher(AlgorithmEntry const* algorithm)
{
    return algorithm != nullptr && std::string_view(algorithm->name) == "imitation";
}

} // namespace ppokit::editor
