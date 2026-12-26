// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#include "storm_layout.hpp"

#include "ppokit/environment/sdk.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <random>

using Layout = storm::TaskLayout;
using ppokit::runtime::StepEnd;

class Storm final
{
public:
    static constexpr std::size_t MetricCount = 2;

    Storm(std::filesystem::path const& /*project*/, std::uint64_t seed)
        : random_(static_cast<std::uint32_t>(seed)), weights_(Layout::Reward::DefaultWeights)
    {
    }

    void Reset(float* observation, float* world)
    {
        std::uniform_real_distribution<double> anywhere(-0.7, 0.7);
        for (double& gap : gaps_) gap = anywhere(random_);
        place_ = 0.0;
        speed_ = 0.0;
        steps_ = 0;
        crashed_ = false;
        Show(observation, world);
    }

    StepEnd Step(float const* action, float* observation, float* world, double* rewards)
    {
        int const direction = static_cast<int>(action[0]) - 1;
        int const wall = steps_ / StepsPerWall;
        double const before = std::abs(place_ - gaps_[wall]);
        speed_ = 0.6 * speed_ + 0.11 * direction;
        place_ = std::clamp(place_ + speed_, -1.0, 1.0);
        double const miss = std::abs(place_ - gaps_[wall]);
        ++steps_;
        bool const reached = steps_ % StepsPerWall == 0;
        crashed_ = reached && miss > HalfGap;

        rewards[0] = weights_[0] * (reached && !crashed_ ? 1.0 : 0.0);
        rewards[1] = weights_[1] * (crashed_ ? -1.0 : 0.0);
        rewards[2] = weights_[2] * (before - miss);

        Show(observation, world);
        return crashed_ || Arrived() ? StepEnd::Terminated : StepEnd::Running;
    }

    void EpisodeMetrics(double* metrics) const
    {
        metrics[0] = Arrived() ? 1.0 : 0.0;
        metrics[1] = static_cast<double>(steps_ / StepsPerWall - (crashed_ ? 1 : 0));
    }

    void SetWeights(double const* weights) { std::copy_n(weights, weights_.size(), weights_.begin()); }
    void Weights(double* weights) const { std::copy(weights_.begin(), weights_.end(), weights); }

private:
    static constexpr int Walls = 12;
    static constexpr int WallsPerFlash = 3;
    static constexpr int StepsPerWall = 6;
    static constexpr double HalfGap = 0.25;

    // Every number an AI sees should stay around -1 to 1: this brings the speed there.
    static constexpr double SpeedScale = 4.0;

    bool Arrived() const { return !crashed_ && steps_ == Walls * StepsPerWall; }

    void Show(float* observation, float* world) const
    {
        int const wall = steps_ / StepsPerWall;
        bool const light = steps_ % (WallsPerFlash * StepsPerWall) == 0 && wall < Walls;

        observation[0] = static_cast<float>(place_);
        observation[1] = static_cast<float>(speed_ * SpeedScale);
        observation[2] = 1.0F - static_cast<float>(steps_ % StepsPerWall) / StepsPerWall;
        observation[3] = light ? 1.0F : 0.0F;
        for (int i = 0; i < WallsPerFlash; ++i)
        {
            observation[4 + i] = light ? static_cast<float>(gaps_[wall + i]) : 0.0F;
        }

        if (world == nullptr) return;
        world[0] = static_cast<float>(place_);
        world[1] = static_cast<float>(speed_);
        world[2] = static_cast<float>(steps_) / StepsPerWall;
        world[3] = light ? 1.0F : 0.0F;
        world[4] = crashed_ ? -1.0F : Arrived() ? 1.0F : 0.0F;
        for (int i = 0; i < Walls; ++i) world[5 + i] = static_cast<float>(gaps_[i]);
    }

    std::mt19937 random_;
    std::array<double, Layout::Reward::Count> weights_;
    std::array<double, Walls> gaps_{};
    double place_ = 0.0;
    double speed_ = 0.0;
    int steps_ = 0;
    bool crashed_ = false;
};

constexpr std::size_t WorldSize = 17;

PPOKIT_ENVIRONMENT(Storm, "storm", Layout::Observation::Size, Layout::Action::Size, Layout::Reward::Count, WorldSize)
