// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file environment.cpp
 * @brief The cart: it rolls on a line, the agent pushes it left or right, it must stop on the mark.
 * @details The whole game is this class. task.json declares the same values, in the same order.
 */
#include "cart_layout.hpp"

#include "ppokit/environment/sdk.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <random>

namespace {

using Layout = cart::TaskLayout;
using ppokit::runtime::StepEnd;

class Cart final
{
public:
    /** @brief Number of "metrics" in task.json: stopped, steps. */
    static constexpr std::size_t MetricCount = 2;
    /** @brief Two carts share nothing, so they may run on two threads. */
    static constexpr bool ParallelInstances = true;

    Cart(std::filesystem::path const& /*project*/, std::uint64_t seed)
        : random_(static_cast<std::uint32_t>(seed)), weights_(Layout::Reward::DefaultWeights)
    {
    }

    /** @brief Starts a game: the cart stands somewhere on the line, the mark is at 0. */
    void Reset(float* /*observation*/, float* /*world*/)
    {
        position_ = std::uniform_real_distribution<double>(-1.0, 1.0)(random_);
        speed_ = 0.0;
        stopped_ = false;
        steps_ = 0;
    }

    /** @brief Plays one step: apply the action, move the world, give the rewards, say if it is over. */
    StepEnd Step(float const* action, float* /*observation*/, float* /*world*/, double* rewards)
    {
        // A gaussian action can go a little past its bounds: always clamp it.
        double const push = std::clamp(static_cast<double>(action[0]), -1.0, 1.0);
        speed_ += PushPower * push;
        position_ += speed_;
        if (std::abs(position_) > Wall)
        {
            position_ = std::clamp(position_, -Wall, Wall);
            speed_ = 0.0;
        }
        ++steps_;
        stopped_ = std::abs(position_) < MarkSize && std::abs(speed_) < StoppedSpeed;

        // One value per "rewards" channel of task.json, in its order, times its weight.
        rewards[0] = weights_[0] * (stopped_ ? 1.0 : 0.0);
        rewards[1] = weights_[1] * -0.02 * std::abs(position_);

        if (stopped_)
        {
            return StepEnd::Terminated; // The game is over: won.
        }
        return steps_ == StepLimit ? StepEnd::Truncated : StepEnd::Running; // Truncated: out of time.
    }

    /** @brief Measures of the game that just ended, in the order of "metrics": evaluations read them. */
    void EpisodeMetrics(double* metrics) const
    {
        metrics[0] = stopped_ ? 1.0 : 0.0;
        metrics[1] = static_cast<double>(steps_);
    }

    /** @brief What the game knows, in its own units. compute.json makes what the agent sees from it: draw it in Studio. */
    static void Describe(ppokit::signals::Catalog& signals)
    {
        signals.Number("position", "m").Help("From the mark, at 0");
        signals.Number("speed", "m/step");
    }

    void Write(ppokit::signals::Writer& out) const
    {
        out.Number("position", position_);
        out.Number("speed", speed_);
    }

    /** @brief The weights of the rewards: PPOStudio reads and changes them. */
    void SetWeights(double const* weights) { std::copy_n(weights, weights_.size(), weights_.begin()); }
    void Weights(double* weights) const { std::copy(weights_.begin(), weights_.end(), weights); }

private:
    static constexpr double PushPower = 0.005;
    static constexpr double Wall = 1.2;
    static constexpr double MarkSize = 0.05;
    static constexpr double StoppedSpeed = 0.01;
    static constexpr int StepLimit = 200;

    std::mt19937 random_;
    std::array<double, Layout::Reward::Count> weights_;
    double position_ = 0.0;
    double speed_ = 0.0;
    bool stopped_ = false;
    int steps_ = 0;
};

/** @brief No picture: nothing to show. */
constexpr std::size_t WorldSize = 0;

} // namespace

// Exports the class: its task's name and sizes.
PPOKIT_ENVIRONMENT(Cart, "cart", Layout::Observation::Size, Layout::Action::Size, Layout::Reward::Count, WorldSize)
