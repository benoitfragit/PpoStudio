// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file include/ppokit/core/observation_normalizer.hpp
 * @brief Optional normalization of the observation the networks read (task.json "normalize").
 * @details A task may ask, per observation group, for its values to be centered and scaled
 * before they enter the actor and the critic:
 *
 * - "none" (the default, and every task written before): the networks read the raw values;
 * - "fixed": the task gives the center and the scale of each feature;
 * - "running": the statistics are learned from the collected observations (RunningMoments,
 *   in double), then saved with the model.
 *
 * A normalized value is clamp((x - center) / scale, -clip, clip). In a set, the entities
 * share the statistics of each feature (the same transformation for every entity keeps the
 * set encoder invariant to their order); the presence flag of the set and the values of
 * absent entities are left as they are and never enter the statistics. Only the network
 * input is normalized: the action distribution, the action masks and the activity rules
 * read the raw observation.
 *
 * Running statistics only change at an update boundary. During a collection and the update
 * that follows, every forward pass reads one published snapshot, so the update optimizes the
 * very inputs that produced the log-probabilities of the rollout. After the update, the
 * learner adds the observations of the rollout (Observe) and publishes the merged
 * statistics (Publish): the next collection reads them. Evaluation and inference never
 * observe: their statistics are those of the loaded model.
 *
 * @code
 * ObservationNormalizer normalizer(spec);      // spec built from task.json (schema::ObservationNormalization)
 * normalizer.Normalize(raw, input);            // what the networks read
 * normalizer.Observe(raw);                     // after the update, for each row of the rollout
 * normalizer.Publish();                        // the next collection reads the new statistics
 * @endcode
 */
#pragma once

#include "ppokit/core/running_moments.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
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

/** @brief Applies an ObservationNormalizationSpec; holds the published and pending running statistics. */
class ObservationNormalizer final
{
public:
    ObservationNormalizer() = default;

    /** @throws std::invalid_argument for an inconsistent spec. */
    explicit ObservationNormalizer(ObservationNormalizationSpec spec) : spec_(std::move(spec))
    {
        if (spec_.presenceOf.size() != spec_.featureOf.size())
        {
            throw std::invalid_argument("PPOKit observation normalization: one presence index per value");
        }
        for (std::size_t value = 0; value < spec_.featureOf.size(); ++value)
        {
            std::size_t const feature = spec_.featureOf[value];
            std::size_t const presence = spec_.presenceOf[value];
            if ((feature != ObservationNormalizationSpec::Raw && feature >= spec_.features.size())
                || (presence != ObservationNormalizationSpec::Raw && presence >= spec_.featureOf.size()))
            {
                throw std::invalid_argument("PPOKit observation normalization: index out of range");
            }
        }
        for (NormalizedFeature const& feature : spec_.features)
        {
            bool const fixed = feature.mode == ObservationNormalization::Fixed;
            if (feature.mode == ObservationNormalization::None || !std::isfinite(feature.clip) || feature.clip <= 0.0
                || !std::isfinite(feature.epsilon) || feature.epsilon <= 0.0
                || (fixed && (!std::isfinite(feature.center) || !std::isfinite(feature.scale) || feature.scale <= 0.0)))
            {
                throw std::invalid_argument("PPOKit observation normalization: invalid feature settings");
            }
            if (feature.mode == ObservationNormalization::Running)
            {
                runningIndex_.push_back(moments_.size());
                moments_.emplace_back();
            }
            else
            {
                runningIndex_.push_back(ObservationNormalizationSpec::Raw);
            }
        }
        pending_.assign(moments_.size(), RunningMoments{});
        center_.assign(spec_.features.size(), 0.0);
        known_.assign(spec_.features.size(), 1);
        scale_.assign(spec_.features.size(), 1.0);
        Refresh();
    }

    bool Enabled() const noexcept { return spec_.Enabled(); }
    /** @brief True when some statistics are learned: they are saved with the model. */
    bool Running() const noexcept { return !moments_.empty(); }
    std::size_t Size() const noexcept { return spec_.featureOf.size(); }

    /**
     * @brief What the networks read for observation `raw` (Size() values), with the published
     *        statistics. Allocates nothing.
     */
    void Normalize(float const* raw, float* normalized) const noexcept
    {
        for (std::size_t value = 0; value < spec_.featureOf.size(); ++value)
        {
            std::size_t const feature = spec_.featureOf[value];
            if (feature == ObservationNormalizationSpec::Raw || !known_[feature] || !Present(raw, value))
            {
                normalized[value] = raw[value];
                continue;
            }
            double const clip = spec_.features[feature].clip;
            double const scaled = (static_cast<double>(raw[value]) - center_[feature]) / scale_[feature];
            normalized[value] = static_cast<float>(std::clamp(scaled, -clip, clip));
        }
    }

    /** @brief Adds an observation to the pending statistics (published by the next Publish). */
    void Observe(float const* raw) noexcept
    {
        for (std::size_t value = 0; value < spec_.featureOf.size(); ++value)
        {
            std::size_t const feature = spec_.featureOf[value];
            if (feature == ObservationNormalizationSpec::Raw || runningIndex_[feature] == ObservationNormalizationSpec::Raw
                || !Present(raw, value))
            {
                continue;
            }
            pending_[runningIndex_[feature]].Add(static_cast<double>(raw[value]));
        }
    }

    /** @brief Merges the pending statistics into the published ones: the next Normalize reads them. */
    void Publish() noexcept
    {
        for (std::size_t index = 0; index < moments_.size(); ++index)
        {
            moments_[index].Merge(pending_[index]);
            pending_[index] = RunningMoments{};
        }
        Refresh();
    }

    /** @brief Forgets what was observed since the last Publish. */
    void DiscardPending() noexcept { std::fill(pending_.begin(), pending_.end(), RunningMoments{}); }

    /** @brief What is normalized and how, as given at construction. */
    ObservationNormalizationSpec const& Spec() const noexcept { return spec_; }

    /**
     * @brief Whether Normalize transforms the values of feature `feature` of Spec().features
     *        (false while a running feature has fewer than two observed values: they pass raw).
     */
    bool Known(std::size_t feature) const { return known_.at(feature) != 0; }
    /** @brief Center subtracted by Normalize for `feature`, from the published statistics. */
    double Center(std::size_t feature) const { return center_.at(feature); }
    /** @brief Scale Normalize divides by for `feature`, from the published statistics. */
    double Scale(std::size_t feature) const { return scale_.at(feature); }

    /** @brief Published statistics of the running features, in feature order (saved with the model). */
    std::vector<RunningMoments> const& Moments() const noexcept { return moments_; }

    /**
     * @brief Statistics loaded with a model; pending ones are discarded.
     * @throws std::invalid_argument for another count of features or impossible statistics.
     */
    void Restore(std::vector<RunningMoments> const& moments)
    {
        if (moments.size() != moments_.size())
        {
            throw std::invalid_argument("PPOKit observation normalization: " + std::to_string(moments.size())
                + " saved statistics for " + std::to_string(moments_.size()) + " normalized features");
        }
        for (RunningMoments const& item : moments)
        {
            if (!item.Valid())
            {
                throw std::invalid_argument("PPOKit observation normalization: impossible saved statistics");
            }
        }
        moments_ = moments;
        DiscardPending();
        Refresh();
    }

private:
    bool Present(float const* raw, std::size_t value) const noexcept
    {
        std::size_t const presence = spec_.presenceOf[value];
        return presence == ObservationNormalizationSpec::Raw || raw[presence] > 0.5F;
    }

    /**
     * @brief Center and scale of every feature from the published statistics. Running features
     *        with fewer than two values leave their observations as they are (not even clipped).
     */
    void Refresh() noexcept
    {
        for (std::size_t feature = 0; feature < spec_.features.size(); ++feature)
        {
            NormalizedFeature const& settings = spec_.features[feature];
            if (settings.mode == ObservationNormalization::Fixed)
            {
                center_[feature] = settings.center;
                scale_[feature] = settings.scale;
                continue;
            }
            RunningMoments const& moments = moments_[runningIndex_[feature]];
            bool const known = moments.count >= 2.0;
            known_[feature] = known ? 1 : 0;
            center_[feature] = known ? moments.mean : 0.0;
            scale_[feature] = known ? std::sqrt(moments.Variance() + settings.epsilon) : 1.0;
        }
    }

    ObservationNormalizationSpec spec_;
    /** @brief Per feature: index in moments_ of a running one, or Raw. */
    std::vector<std::size_t> runningIndex_;
    std::vector<RunningMoments> moments_;
    std::vector<RunningMoments> pending_;
    /** @brief Snapshot the networks read until the next Publish or Restore. */
    std::vector<double> center_;
    std::vector<double> scale_;
    /** @brief Per feature: 0 while a running one has fewer than two values (its values pass as they are). */
    std::vector<unsigned char> known_;
};

} // namespace ppokit::core
