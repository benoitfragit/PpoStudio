// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file PPOKit/engine/ppokit/runtime/potential_shaping.hpp
 * @brief Potential-based reward shaping of the channels task.json marks `"potential": true`.
 * @details For such a channel the environment reports, at each step, the weighted potential
 * w Phi(s') of the state the step reached (its usual weighted channel value). The training
 * host replaces it, in the reward and in the channel, by the shaping term of Ng, Harada and
 * Russell (1999):
 *
 *     F = gamma w Phi(s') - w Phi(s)
 *
 * where w Phi(s) is the value the same agent reported at its previous step, gamma the
 * training discount. Shaping of this form changes no optimal policy: along an episode the
 * terms telescope, so every return from a state moves by a quantity that depends on that
 * state only. The boundaries keep that property:
 *
 * - an episode starts with Phi(s0) taken as 0: the first term misses -w Phi(s0), which
 *   depends on the initial state alone (the environment reports no potential at a reset);
 * - a termination ends in an absorbing state of potential 0: F = -w Phi(s);
 * - a truncation is not an end of the task: F = gamma w Phi(s'), as the critic bootstraps
 *   from s', and the next episode starts again from 0;
 * - an agent that leaves the episode (no longer available) ends like a termination;
 * - abandoned episodes (curriculum change, restart) start again from 0 (Reset), and so do
 *   running episodes when the weights change (the last value was weighted by the old weight).
 *
 * The reward must be the plain sum of the weighted channels (no bound or other reshaping by
 * the task): Apply checks it and refuses otherwise. The invariance needs gamma to be the
 * training discount, and the potential to depend on the state alone (never on the action or on time unless time is in the state). Only
 * training shapes: evaluation and play report what the environment computes, and so does
 * the live view of a training run (its observers see the step before the shaping).
 */
#pragma once

#include "ppokit/runtime/rollout.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace ppokit::runtime {

class PotentialShaping final
{
public:
    PotentialShaping() = default;

    /**
     * @param potential Per reward channel (task.json order): true when it is a potential.
     * @param agents Rows of the step buffers.
     * @param gamma Training discount, within [0, 1].
     */
    PotentialShaping(std::vector<bool> potential, std::size_t agents, double gamma)
        : channels_(potential.size()), agents_(agents), gamma_(gamma)
    {
        if (!(gamma >= 0.0 && gamma <= 1.0))
        {
            throw std::invalid_argument("PPOKit potential shaping: gamma is within [0, 1]");
        }
        for (std::size_t channel = 0; channel < potential.size(); ++channel)
        {
            if (potential[channel]) potentials_.push_back(channel);
        }
        previous_.assign(potentials_.empty() ? 0 : agents * potentials_.size(), 0.0);
    }

    bool Enabled() const noexcept { return !potentials_.empty(); }

    /**
     * @brief Shapes one step of `agents` rows in place.
     * @param rewards Each agent's reward (the weighted potential replaced by F).
     * @param channels Weighted channels, `agents * channels` values (the potential replaced by F).
     * @param acted Agents that acted at this step (the others are left as they are).
     * @param next Agents available after it (an agent no longer available has left).
     * @param end How the step ended for the team.
     * @throws std::runtime_error when an agent's reward is not the sum of its weighted channels
     *         (a task that bounds or reshapes its reward): the potential could not be replaced.
     */
    void Apply(double* rewards, double* channels, std::uint8_t const* acted, std::uint8_t const* next,
        StepEnd end)
    {
        bool const ended = EndsEpisode(end);
        for (std::size_t agent = 0; agent < agents_; ++agent)
        {
            if (acted[agent] == 0)
            {
                continue;
            }
            RequireChannelSum(rewards[agent], channels + agent * channels_);
            bool const left = end == StepEnd::Terminated || next[agent] == 0;
            for (std::size_t index = 0; index < potentials_.size(); ++index)
            {
                double& value = channels[agent * channels_ + potentials_[index]];
                double& previous = previous_[agent * potentials_.size() + index];
                double const reached = value;
                double const shaping = (left ? 0.0 : gamma_ * reached) - previous;
                rewards[agent] += shaping - reached;
                value = shaping;
                previous = ended || left ? 0.0 : reached;
            }
        }
    }

    /** @brief Every agent starts its next episode from a potential of 0. */
    void Reset() noexcept { std::fill(previous_.begin(), previous_.end(), 0.0); }

    /** @brief Relative tolerance between a reward and the sum of its channels (float environments). */
    static constexpr double ChannelSumTolerance = 1e-5;

private:
    /** @brief Shaping replaces the potential inside the reward: it must be the plain sum of the channels. */
    void RequireChannelSum(double reward, double const* channels) const
    {
        double sum = 0.0;
        double magnitude = 1.0;
        for (std::size_t channel = 0; channel < channels_; ++channel)
        {
            sum += channels[channel];
            magnitude += std::abs(channels[channel]);
        }
        if (!(std::abs(reward - sum) <= ChannelSumTolerance * magnitude))
        {
            throw std::runtime_error("PPOKit potential shaping: a reward differs from the sum of its weighted channels "
                                     "(the task bounds or reshapes it); \"potential\" channels need the plain sum");
        }
    }

    std::size_t channels_ = 0;
    std::size_t agents_ = 0;
    double gamma_ = 1.0;
    std::vector<std::size_t> potentials_;
    /** @brief Per agent and potential channel: the weighted potential of its last step. */
    std::vector<double> previous_;
};

} // namespace ppokit::runtime
