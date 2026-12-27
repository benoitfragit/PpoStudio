// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file PPOKit/engine/ppokit/core/dqn_settings.hpp
 * @brief Parameters of the DQN algorithm: the "dqn" section of training.json.
 */
#pragma once

#include "ppokit/core/ppo_parameter_specs.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

namespace ppokit::core {

/** @brief The parameters, in catalog order. */
enum class DqnParameter : std::size_t
{
    Gamma,
    RolloutSteps,
    Environments,
    ReplaySteps,
    Minibatch,
    GradientSteps,
    LearningRate,
    TargetEvery,
    DoubleTargets,
    Loss,
    MaxGradientNorm,
    InitialExploration,
    FinalExploration,
    ExplorationUpdates,
    Seed,
    Count
};

inline constexpr std::size_t DqnParameterCount = static_cast<std::size_t>(DqnParameter::Count);

/** @brief double_targets, off then on. */
inline constexpr char const* DoubleTargetsChoices[] = {"off", "on"};

/** @brief loss, in core::DqnLoss order. */
inline constexpr char const* DqnLossChoices[] = {"huber", "squared"};

/** @brief What an error of the network costs: the same up to 1; beyond, Huber grows straight and squared as its square. */
enum class DqnLoss : std::size_t
{
    Huber,
    Squared
};

/** @brief The catalog, in DqnParameter order. */
inline constexpr std::array<PpoParameterSpec, DqnParameterCount> DqnParameterSpecs{{
    {"gamma", "Returns", 0.0, 1.0, 0.99, false, false},
    {"rollout_steps", "Data per update", 1.0, 1048576.0, 1024.0, true, false},
    {"environments", "Data per update", 1.0, 256.0, 1.0, true, false},
    {"replay_steps", "Data per update", 1.0, 16777216.0, 50000.0, true, false},
    {"minibatch", "Data per update", 1.0, 65536.0, 64.0, true, false},
    {"gradient_steps", "Data per update", 1.0, 1048576.0, 256.0, true, false},
    {"learning_rate", "Step size", 1e-7, 1e-1, 1e-3, false, true},
    {"target_every", "Critic", 1.0, 10000000.0, 500.0, true, false},
    {"double_targets", "Critic", 0.0, 1.0, 1.0, true, false, DoubleTargetsChoices, 2},
    {"loss", "Critic", 0.0, 1.0, 0.0, true, false, DqnLossChoices, 2},
    {"max_gradient_norm", "Step size", 0.0, 100.0, 10.0, false, false},
    {"initial_exploration", "Exploration", 0.0, 1.0, 1.0, false, false},
    {"final_exploration", "Exploration", 0.0, 1.0, 0.05, false, false},
    {"exploration_updates", "Exploration", 1.0, 10000000.0, 20.0, true, false},
    {"seed", "Reproducibility", 0.0, 4294967295.0, 1.0, true, false},
}};

constexpr PpoParameterSpec const& SpecOf(DqnParameter parameter) noexcept
{
    return DqnParameterSpecs[static_cast<std::size_t>(parameter)];
}

/** @brief One value per parameter, the defaults after construction. */
class DqnSettings final
{
public:
    DqnSettings() noexcept
    {
        for (std::size_t index = 0; index < DqnParameterCount; ++index) values_[index] = DqnParameterSpecs[index].defaultValue;
    }

    double operator[](DqnParameter parameter) const noexcept { return values_[static_cast<std::size_t>(parameter)]; }
    std::size_t Whole(DqnParameter parameter) const noexcept { return static_cast<std::size_t>((*this)[parameter]); }
    /** @brief Sets a value, constrained to the parameter's range. */
    void Set(DqnParameter parameter, double value) noexcept
    {
        values_[static_cast<std::size_t>(parameter)] = Constrain(SpecOf(parameter), value);
    }

    DqnLoss Loss() const noexcept { return static_cast<DqnLoss>(Whole(DqnParameter::Loss)); }

    /**
     * @brief Share of the actions drawn at random during the collection that follows `updates`
     *        updates: a line from initial_exploration to final_exploration.
     */
    double Exploration(std::uint64_t updates) const noexcept
    {
        double const done = std::min(1.0, static_cast<double>(updates) / (*this)[DqnParameter::ExplorationUpdates]);
        double const first = (*this)[DqnParameter::InitialExploration];
        return first + done * ((*this)[DqnParameter::FinalExploration] - first);
    }

private:
    std::array<double, DqnParameterCount> values_{};
};

} // namespace ppokit::core
