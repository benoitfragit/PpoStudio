// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file environment.cpp
 * @brief The lander: a ship falls, one motor slows it down, it must touch the ground softly.
 * @details The whole game is this class. task.json declares the same values, in the same order.
 */
#include "lander_layout.hpp"

#include "ppokit/environment/sdk.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <random>

namespace {

using Layout = lander::TaskLayout;
using ppokit::runtime::StepEnd;

class Lander final
{
public:
    /** @brief Number of "metrics" in task.json: landed, touchdown_speed. */
    static constexpr std::size_t MetricCount = 2;
    /** @brief Two landers share nothing, so they may run on two threads. */
    static constexpr bool ParallelInstances = true;

    Lander(std::filesystem::path const& /*project*/, std::uint64_t seed)
        : random_(static_cast<std::uint32_t>(seed)), weights_(Layout::Reward::DefaultWeights)
    {
    }

    /** @brief Starts a game: a random height and a random speed. */
    void Reset(float* /*observation*/, float* world)
    {
        height_ = std::uniform_real_distribution<double>(0.6, 1.0)(random_);
        speed_ = std::uniform_real_distribution<double>(-0.015, 0.0)(random_);
        fuel_ = 1.0;
        motor_ = false;
        landed_ = false;
        steps_ = 0;
        Show(world);
    }

    /** @brief Plays one step: apply the action, move the world, give the rewards, say if it is over. */
    StepEnd Step(float const* action, float* /*observation*/, float* world, double* rewards)
    {
        motor_ = action[0] > 0.5F && fuel_ > 0.0;
        speed_ += motor_ ? MotorPower - Gravity : -Gravity;
        fuel_ = motor_ ? std::max(0.0, fuel_ - FuelPerStep) : fuel_;
        height_ += speed_;
        ++steps_;

        bool const touched = height_ <= 0.0;
        bool const lost = height_ > Ceiling;
        landed_ = touched && -speed_ <= SafeSpeed;
        height_ = std::max(0.0, height_);

        // One value per "rewards" channel of task.json, in its order, times its weight.
        // A crash costs more when it is harder: the agent feels each small progress.
        rewards[0] = weights_[0] * (landed_ ? 1.0 : 0.0);
        rewards[1] = weights_[1] * (lost ? -1.0 : (touched && !landed_ ? speed_ / HardestImpact : 0.0));
        rewards[2] = weights_[2] * (motor_ ? -0.002 : 0.0);

        Show(world);
        if (touched || lost)
        {
            return StepEnd::Terminated; // The game is over: won or lost.
        }
        return steps_ == StepLimit ? StepEnd::Truncated : StepEnd::Running; // Truncated: out of time.
    }

    /** @brief Measures of the game that just ended, in the order of "metrics": evaluations read them. */
    void EpisodeMetrics(double* metrics) const
    {
        metrics[0] = landed_ ? 1.0 : 0.0;
        metrics[1] = std::abs(speed_);
    }

    /** @brief What the game knows, in its own units. compute.json makes what the agent sees from it: draw it in Studio. */
    static void Describe(ppokit::signals::Catalog& signals)
    {
        signals.Number("height").Help("0 on the ground, 1 at the top of the picture");
        signals.Number("speed", "per step").Help("Negative when it falls");
        signals.Number("fuel").Help("1 for a full tank");
        signals.Flag("motor");
    }

    void Write(ppokit::signals::Writer& out) const
    {
        out.Number("height", height_);
        out.Number("speed", speed_);
        out.Number("fuel", fuel_);
        out.Flag("motor", motor_);
    }

    /** @brief The weights of the rewards: PPOStudio reads and changes them. */
    void SetWeights(double const* weights) { std::copy_n(weights, weights_.size(), weights_.begin()); }
    void Weights(double* weights) const { std::copy(weights_.begin(), weights_.end(), weights); }

private:
    static constexpr double Gravity = 0.001;
    static constexpr double MotorPower = 0.0025;
    static constexpr double FuelPerStep = 0.01;
    static constexpr double SafeSpeed = 0.01;
    static constexpr double HardestImpact = 0.05; // About the speed of a fall without motor.
    static constexpr double Ceiling = 1.2;
    static constexpr int StepLimit = 400;

    /** @brief What the picture shows. */
    void Show(float* world) const
    {
        if (world != nullptr) // Null when nobody watches.
        {
            world[0] = static_cast<float>(height_);
            world[1] = static_cast<float>(speed_);
            world[2] = static_cast<float>(fuel_);
            world[3] = motor_ ? 1.F : 0.F;
        }
    }

    std::mt19937 random_;
    std::array<double, Layout::Reward::Count> weights_;
    double height_ = 1.0;
    double speed_ = 0.0;
    double fuel_ = 1.0;
    bool motor_ = false;
    bool landed_ = false;
    int steps_ = 0;
};

constexpr std::size_t WorldSize = 4;

} // namespace

// Exports the class: its task's name and sizes.
PPOKIT_ENVIRONMENT(Lander, "lander", Layout::Observation::Size, Layout::Action::Size, Layout::Reward::Count, WorldSize)
