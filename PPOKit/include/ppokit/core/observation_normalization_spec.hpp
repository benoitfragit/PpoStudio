// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file include/ppokit/core/observation_normalization_spec.hpp
 * @brief What task.json asks for with "normalize": which observation values, and how.
 * @details The description only. The learner applies it (ppokit/core/observation_normalizer.hpp).
 */
#pragma once

#include <algorithm>
#include <cstddef>
#include <limits>
#include <vector>

namespace ppokit::core {

/** @brief How a group of the observation is normalized (task.json "normalize"). */
enum class ObservationNormalization
{
    None,
    Fixed,
    Running,
};

/** @brief One normalized feature: of a plain group, one value; of a set, one feature of every entity. */
struct NormalizedFeature final
{
    ObservationNormalization mode = ObservationNormalization::Running;
    /** @brief Fixed: the center and the (positive) scale. */
    double center = 0.0;
    double scale = 1.0;
    /** @brief Bound of the normalized value. */
    double clip = 10.0;
    /** @brief Running: added to the variance before its square root. */
    double epsilon = 1e-8;
};

/** @brief Which observation values are normalized, and how; built once from task.json. */
struct ObservationNormalizationSpec final
{
    static constexpr std::size_t Raw = std::numeric_limits<std::size_t>::max();

    /** @brief Per value of the observation: index of its feature in `features`, or Raw. */
    std::vector<std::size_t> featureOf;
    /** @brief Per value: index of the presence flag of its entity, or Raw outside a masked set. */
    std::vector<std::size_t> presenceOf;
    std::vector<NormalizedFeature> features;

    bool Enabled() const noexcept { return !features.empty(); }

    /** @brief Number of features whose statistics are learned (and saved with the model). */
    std::size_t RunningFeatures() const noexcept
    {
        return static_cast<std::size_t>(std::count_if(features.begin(), features.end(),
            [](NormalizedFeature const& feature) { return feature.mode == ObservationNormalization::Running; }));
    }
};

} // namespace ppokit::core
