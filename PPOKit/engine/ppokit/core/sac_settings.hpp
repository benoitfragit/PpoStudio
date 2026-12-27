// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file PPOKit/engine/ppokit/core/sac_settings.hpp
 * @brief The parameters of SAC (ppokit/algorithms/sac_algorithm.hpp): their catalog and their values.
 * @details training.json holds them in its "sac" object; the reading, the ranges and the messages come from
 * SacParameterSpecs, as those of DQN come from DqnParameterSpecs.
 */
#pragma once

#include "ppokit/core/ppo_parameter_specs.hpp"

#include <algorithm>
#include <array>
#include <cstddef>

namespace ppokit::core {

/** @brief The parameters, in catalog order. */
enum class SacParameter : std::size_t
{
    Gamma,
    RolloutSteps,
    Environments,
    ReplaySteps,
    RandomSteps,
    Minibatch,
    GradientSteps,
    LearningRate,
    CriticLearningRate,
    TargetRate,
    MaxGradientNorm,
    Temperature,
    InitialTemperature,
    EntropyPerAction,
    Seed,
    Count
};

inline constexpr std::size_t SacParameterCount = static_cast<std::size_t>(SacParameter::Count);

/** @brief temperature, in core::SacTemperature order. */
inline constexpr char const* SacTemperatureChoices[] = {"fixed", "automatic"};

/** @brief Whether the weight of the entropy stays at initial_temperature, or is learned to hold the target entropy. */
enum class SacTemperature : std::size_t
{
    Fixed,
    Automatic
};

/** @brief The catalog, in SacParameter order. */
inline constexpr std::array<PpoParameterSpec, SacParameterCount> SacParameterSpecs{{
    {"gamma", "Returns", 0.0, 1.0, 0.99, false, false},
    {"rollout_steps", "Data per update", 1.0, 1048576.0, 256.0, true, false},
    {"environments", "Data per update", 1.0, 256.0, 1.0, true, false},
    {"replay_steps", "Data per update", 1.0, 16777216.0, 1000000.0, true, false},
    {"random_steps", "Exploration", 0.0, 16777216.0, 5000.0, true, false},
    {"minibatch", "Data per update", 1.0, 65536.0, 256.0, true, false},
    {"gradient_steps", "Data per update", 1.0, 1048576.0, 256.0, true, false},
    {"learning_rate", "Step size", 1e-7, 1e-1, 3e-4, false, true},
    {"critic_learning_rate", "Step size", 1e-7, 1e-1, 1e-3, false, true},
    {"target_rate", "Critic", 1e-6, 1.0, 0.005, false, true},
    {"max_gradient_norm", "Step size", 0.0, 100.0, 0.0, false, false},
    {"temperature", "Exploration", 0.0, 1.0, 1.0, true, false, SacTemperatureChoices, 2},
    {"initial_temperature", "Exploration", 1e-6, 100.0, 1.0, false, true},
    {"entropy_per_action", "Exploration", -10.0, 2.0, -1.0, false, false},
    {"seed", "Reproducibility", 0.0, 4294967295.0, 1.0, true, false},
}};

constexpr PpoParameterSpec const& SpecOf(SacParameter parameter) noexcept
{
    return SacParameterSpecs[static_cast<std::size_t>(parameter)];
}

/** @brief One value per parameter, the defaults after construction. */
class SacSettings final
{
public:
    SacSettings() noexcept
    {
        for (std::size_t index = 0; index < SacParameterCount; ++index) values_[index] = SacParameterSpecs[index].defaultValue;
    }

    double operator[](SacParameter parameter) const noexcept { return values_[static_cast<std::size_t>(parameter)]; }
    std::size_t Whole(SacParameter parameter) const noexcept { return static_cast<std::size_t>((*this)[parameter]); }
    /** @brief Sets a value, constrained to the parameter's range. */
    void Set(SacParameter parameter, double value) noexcept
    {
        values_[static_cast<std::size_t>(parameter)] = Constrain(SpecOf(parameter), value);
    }

    bool AutomaticTemperature() const noexcept
    {
        return static_cast<SacTemperature>(Whole(SacParameter::Temperature)) == SacTemperature::Automatic;
    }

    /** @brief Steps the replay memory holds before the first gradient step. */
    std::size_t StepsBeforeLearning() const noexcept
    {
        return std::max(Whole(SacParameter::Minibatch),
            std::min(Whole(SacParameter::RandomSteps), Whole(SacParameter::ReplaySteps)));
    }

private:
    std::array<double, SacParameterCount> values_{};
};

} // namespace ppokit::core
