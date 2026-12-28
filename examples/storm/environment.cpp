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

    void Reset(float* /*observation*/, float* world)
    {
        std::uniform_real_distribution<double> anywhere(-0.7, 0.7);
        for (double& gap : gaps_) gap = anywhere(random_);
        place_ = 0.0;
        speed_ = 0.0;
        steps_ = 0;
        crashed_ = false;
        Show(world);
    }

    StepEnd Step(float const* action, float* /*observation*/, float* world, double* rewards)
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

        Show(world);
        return crashed_ || Arrived() ? StepEnd::Terminated : StepEnd::Running;
    }

    void EpisodeMetrics(double* metrics) const
    {
        metrics[0] = Arrived() ? 1.0 : 0.0;
        metrics[1] = static_cast<double>(steps_ / StepsPerWall - (crashed_ ? 1 : 0));
    }

    /** @brief What the game knows, in its own units. compute.json makes what the agent sees from it: draw it in Studio. */
    static void Describe(ppokit::signals::Catalog& signals)
    {
        signals.Number("place");
        signals.Number("speed", "per step");
        signals.Number("next_wall", "steps").Help("Steps left before the next wall");
        signals.Flag("light").Help("The flash that shows the next gaps");
        signals.Vector("gaps", WallsPerFlash).Names({"gap_1", "gap_2", "gap_3"}).Help("0 in the dark");
    }

    void Write(ppokit::signals::Writer& out) const
    {
        std::array<double, WallsPerFlash> gaps{};
        if (Light()) std::copy_n(gaps_.begin() + steps_ / StepsPerWall, WallsPerFlash, gaps.begin());
        out.Number("place", place_);
        out.Number("speed", speed_);
        out.Number("next_wall", StepsPerWall - steps_ % StepsPerWall);
        out.Flag("light", Light());
        out.Vector("gaps", gaps.data(), gaps.size());
    }

    void SetWeights(double const* weights) { std::copy_n(weights, weights_.size(), weights_.begin()); }
    void Weights(double* weights) const { std::copy(weights_.begin(), weights_.end(), weights); }

private:
    static constexpr int Walls = 12;
    static constexpr int WallsPerFlash = 3;
    static constexpr int StepsPerWall = 6;
    static constexpr double HalfGap = 0.25;

    bool Light() const { return steps_ % (WallsPerFlash * StepsPerWall) == 0 && steps_ < Walls * StepsPerWall; }
    bool Arrived() const { return !crashed_ && steps_ == Walls * StepsPerWall; }

    void Show(float* world) const
    {
        if (world == nullptr) return;
        world[0] = static_cast<float>(place_);
        world[1] = static_cast<float>(speed_);
        world[2] = static_cast<float>(steps_) / StepsPerWall;
        world[3] = Light() ? 1.0F : 0.0F;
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
