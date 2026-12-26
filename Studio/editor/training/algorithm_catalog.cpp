// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file src/editor/algorithm_catalog.cpp
 * @brief The algorithms offered beside PPO: DQN.
 */
#include "ppokit/editor/algorithm_catalog.hpp"

#include "ppokit/core/dqn_settings.hpp"

#include <cmath>
#include <iomanip>
#include <sstream>

namespace ppokit::editor {
namespace {

using core::DqnParameter;

std::string Shown(double value)
{
    std::ostringstream text;
    text << std::setprecision(10) << value;
    return text.str();
}

constexpr std::size_t At(DqnParameter parameter) noexcept { return static_cast<std::size_t>(parameter); }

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
            "DQN learns from a memory of past steps: it needs fewer steps of a slow environment, for one agent that makes one "
            "choice in a list (a categorical action), without gru or lstm.",
            core::DqnParameterSpecs.data(), core::DqnParameterCount, &DqnParameterHelp,
            {At(DqnParameter::LearningRate), At(DqnParameter::Gamma), At(DqnParameter::RolloutSteps),
                At(DqnParameter::GradientSteps), At(DqnParameter::ReplaySteps), At(DqnParameter::ExplorationUpdates)},
            &CheckDqn},
    };
    return entries;
}

} // namespace ppokit::editor
