// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file ppo_parameter_specs.hpp
 * @brief Numerical domain shared by the editor, JSON parser and native learners.
 */
#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <optional>
#include <string_view>

namespace ppokit::core {

/** @brief The parameters, in catalog (and display) order. */
enum class PpoParameter : std::size_t
{
    Gamma,
    Lambda,
    RolloutSteps,
    Environments,
    Minibatch,
    Epochs,
    SequenceLength,
    ActorLearningRate,
    CriticLearningRate,
    Clip,
    TargetKl,
    LearningRateSchedule,
    MinimumActorLearningRate,
    MaximumActorLearningRate,
    EntropyCoefficient,
    EntropySchedule,
    FinalEntropyCoefficient,
    EntropyScheduleUpdates,
    ValueCoefficient,
    ValueNormalization,
    ValueClip,
    MaxGradientNorm,
    InitialLogStd,
    MinimumLogStd,
    MaximumLogStd,
    Seed,
    Count
};

inline constexpr std::size_t PpoParameterCount = static_cast<std::size_t>(PpoParameter::Count);

/** @brief Name, group, range and default of one parameter. */
struct PpoParameterSpec final
{
    /** @brief Key in train.json and in the run journal. */
    char const* name;
    /** @brief Section of the editor that shows it. */
    char const* group;
    double minimum;
    double maximum;
    double defaultValue;
    /** @brief Whole numbers only. */
    bool integral;
    /** @brief Edited on a logarithmic scale (learning rates). */
    bool logarithmic;
    /**
     * @brief Names of the choices of a parameter that is one of a few modes, null for a number.
     *        Its value is the index of the choice (0 .. choiceCount - 1); train.json holds the name.
     */
    char const* const* choices = nullptr;
    std::size_t choiceCount = 0;
};

/** @brief learning_rate_schedule, in core::LearningRateSchedule order. */
inline constexpr char const* LearningRateScheduleChoices[] = {"constant", "kl_adaptive"};
/** @brief entropy_schedule, in core::EntropySchedule order. */
inline constexpr char const* EntropyScheduleChoices[] = {"constant", "linear", "exponential"};
/** @brief value_normalization, in core::ValueNormalization order. */
inline constexpr char const* ValueNormalizationChoices[] = {"none", "running"};

/** @brief The catalog, in PpoParameter order; defaults are those of PpoSettings. */
inline constexpr std::array<PpoParameterSpec, PpoParameterCount> PpoParameterSpecs{{
    {"gamma", "Returns", 0.0, 1.0, 0.99, false, false},
    {"lambda", "Returns", 0.0, 1.0, 0.95, false, false},
    {"rollout_steps", "Data per update", 1.0, 1048576.0, 2048.0, true, false},
    {"environments", "Data per update", 1.0, 256.0, 1.0, true, false},
    {"minibatch", "Data per update", 1.0, 65536.0, 64.0, true, false},
    {"epochs", "Data per update", 1.0, 100.0, 4.0, true, false},
    {"sequence_length", "Data per update", 1.0, 4096.0, 16.0, true, false},
    {"actor_learning_rate", "Step size", 1e-7, 1e-1, 3e-4, false, true},
    {"critic_learning_rate", "Step size", 1e-7, 1e-1, 1e-3, false, true},
    {"clip", "Step size", 0.01, 1.0, 0.2, false, false},
    {"target_kl", "Step size", 0.0, 1.0, 0.0, false, false},
    {"learning_rate_schedule", "Step size", 0.0, 1.0, 0.0, true, false, LearningRateScheduleChoices, 2},
    {"minimum_actor_learning_rate", "Step size", 1e-7, 1e-1, 1e-6, false, true},
    {"maximum_actor_learning_rate", "Step size", 1e-7, 1e-1, 1e-2, false, true},
    {"entropy_coefficient", "Exploration", 0.0, 0.5, 0.0, false, false},
    {"entropy_schedule", "Exploration", 0.0, 2.0, 0.0, true, false, EntropyScheduleChoices, 3},
    {"final_entropy_coefficient", "Exploration", 0.0, 0.5, 0.0, false, false},
    {"entropy_schedule_updates", "Exploration", 1.0, 10000000.0, 1000.0, true, false},
    {"value_coefficient", "Step size", 0.01, 10.0, 0.5, false, false},
    {"value_normalization", "Critic", 0.0, 1.0, 0.0, true, false, ValueNormalizationChoices, 2},
    {"value_clip", "Critic", 0.0, 100.0, 0.0, false, false},
    {"max_gradient_norm", "Step size", 0.0, 100.0, 0.0, false, false},
    {"initial_log_std", "Exploration", -5.0, 2.0, -0.5, false, false},
    {"minimum_log_std", "Exploration", -10.0, 2.0, -5.0, false, false},
    {"maximum_log_std", "Exploration", -10.0, 5.0, 2.0, false, false},
    {"seed", "Reproducibility", 0.0, 4294967295.0, 1.0, true, false},
}};

/** @brief Spec of a parameter. */
constexpr PpoParameterSpec const& SpecOf(PpoParameter parameter) noexcept
{
    return PpoParameterSpecs[static_cast<std::size_t>(parameter)];
}

/** @brief The parameter named `name` in train.json, if any. */
inline std::optional<PpoParameter> FindPpoParameter(std::string_view name) noexcept
{
    for (std::size_t index = 0; index < PpoParameterCount; ++index)
    {
        if (name == PpoParameterSpecs[index].name)
        {
            return static_cast<PpoParameter>(index);
        }
    }
    return std::nullopt;
}

/** @brief Whether `value` is accepted for `parameter` (finite, in range, whole when integral). */
inline bool AcceptsValue(PpoParameter parameter, double value) noexcept
{
    PpoParameterSpec const& spec = SpecOf(parameter);
    return std::isfinite(value) && value >= spec.minimum && value <= spec.maximum
        && (!spec.integral || std::floor(value) == value);
}

/** @brief Index of the choice named `name` of a parameter with choices, if any. */
inline std::optional<std::size_t> FindChoice(PpoParameter parameter, std::string_view name) noexcept
{
    PpoParameterSpec const& spec = SpecOf(parameter);
    for (std::size_t index = 0; index < spec.choiceCount; ++index)
    {
        if (name == spec.choices[index])
        {
            return index;
        }
    }
    return std::nullopt;
}

/** @brief Name of the choice a value stands for; null for a parameter without choices or out of range. */
inline char const* ChoiceName(PpoParameterSpec const& spec, double value) noexcept
{
    if (spec.choices == nullptr || !(value >= 0.0) || value >= static_cast<double>(spec.choiceCount))
    {
        return nullptr;
    }
    return spec.choices[static_cast<std::size_t>(value)];
}
inline char const* ChoiceName(PpoParameter parameter, double value) noexcept
{
    return ChoiceName(SpecOf(parameter), value);
}

/** @brief `value` brought into the range of the parameter, rounded when integral. */
inline double Constrain(PpoParameterSpec const& spec, double value) noexcept
{
    if (!std::isfinite(value))
    {
        return spec.defaultValue;
    }
    double const rounded = spec.integral ? std::round(value) : value;
    return rounded < spec.minimum ? spec.minimum : (rounded > spec.maximum ? spec.maximum : rounded);
}
inline double Constrain(PpoParameter parameter, double value) noexcept
{
    return Constrain(SpecOf(parameter), value);
}

} // namespace ppokit::core
