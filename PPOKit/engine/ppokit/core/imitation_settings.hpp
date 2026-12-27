// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file PPOKit/engine/ppokit/core/imitation_settings.hpp
 * @brief The parameters of the learning by imitation (ppokit/algorithms/imitation_algorithm.hpp): their catalog and
 *        their values.
 * @details training.json holds them in its "imitation" object; the reading, the ranges and the messages come from
 * ImitationParameterSpecs, as those of DQN come from DqnParameterSpecs.
 */
#pragma once

#include "ppokit/core/ppo_parameter_specs.hpp"

#include <array>
#include <cstddef>

namespace ppokit::core {

/** @brief The parameters, in catalog order. */
enum class ImitationParameter : std::size_t
{
    LearningRate,
    Minibatch,
    GradientSteps,
    MaxGradientNorm,
    Loss,
    ValidationEvery,
    Seed,
    Count
};

inline constexpr std::size_t ImitationParameterCount = static_cast<std::size_t>(ImitationParameter::Count);

/** @brief loss, in core::ImitationLoss order. */
inline constexpr char const* ImitationLossChoices[] = {"squared", "likelihood"};

/** @brief How far a continuous command is from the one of the teacher. A choice or a yes/no always takes its likelihood. */
enum class ImitationLoss : std::size_t
{
    /** @brief The square of the difference of the commands. The exploration of the policy is left as it is. */
    Squared,
    /** @brief The likelihood of the action of the teacher: the policy also learns how much the teacher varies. */
    Likelihood
};

/** @brief The catalog, in ImitationParameter order. */
inline constexpr std::array<PpoParameterSpec, ImitationParameterCount> ImitationParameterSpecs{{
    {"learning_rate", "Step size", 1e-7, 1e-1, 1e-3, false, true},
    {"minibatch", "Data per update", 1.0, 65536.0, 256.0, true, false},
    {"gradient_steps", "Data per update", 1.0, 1048576.0, 100.0, true, false},
    {"max_gradient_norm", "Step size", 0.0, 100.0, 0.0, false, false},
    {"loss", "Copy", 0.0, 1.0, 0.0, true, false, ImitationLossChoices, 2},
    {"validation_every", "Copy", 0.0, 1000.0, 5.0, true, false},
    {"seed", "Reproducibility", 0.0, 4294967295.0, 1.0, true, false},
}};

constexpr PpoParameterSpec const& SpecOf(ImitationParameter parameter) noexcept
{
    return ImitationParameterSpecs[static_cast<std::size_t>(parameter)];
}

/** @brief One value per parameter, the defaults after construction. */
class ImitationSettings final
{
public:
    ImitationSettings() noexcept
    {
        for (std::size_t index = 0; index < ImitationParameterCount; ++index)
            values_[index] = ImitationParameterSpecs[index].defaultValue;
    }

    double operator[](ImitationParameter parameter) const noexcept { return values_[static_cast<std::size_t>(parameter)]; }
    std::size_t Whole(ImitationParameter parameter) const noexcept { return static_cast<std::size_t>((*this)[parameter]); }
    /** @brief Sets a value, constrained to the parameter's range. */
    void Set(ImitationParameter parameter, double value) noexcept
    {
        values_[static_cast<std::size_t>(parameter)] = Constrain(SpecOf(parameter), value);
    }
    ImitationLoss Loss() const noexcept { return static_cast<ImitationLoss>(Whole(ImitationParameter::Loss)); }

private:
    std::array<double, ImitationParameterCount> values_{};
};

} // namespace ppokit::core
