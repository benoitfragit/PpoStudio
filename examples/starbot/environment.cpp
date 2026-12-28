// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#include "starbot_layout.hpp"

#include "ppokit/environment/sdk.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <random>
#include <stdexcept>
#include <string>

using Layout = starbot::TaskLayout;
using ppokit::runtime::StepEnd;

class Starbot final
{
public:
    static constexpr std::size_t MetricCount = 2;

    Starbot(std::filesystem::path const& /*project*/, std::uint64_t seed)
        : random_(static_cast<std::uint32_t>(seed)), weights_(Layout::Reward::DefaultWeights)
    {
    }

    void Reset(float* /*observation*/, float* world)
    {
        robotX_ = Between(-0.9, -0.3);
        robotY_ = Between(-0.9, 0.9);
        starX_ = Between(0.3, 0.9);
        starY_ = Between(-0.9, 0.9);
        doorWidth_ = Between(narrowest_, widest_);
        doorY_ = Between(-1.0 + doorWidth_ / 2.0, 1.0 - doorWidth_ / 2.0);
        steps_ = 0;
        caught_ = false;
        Show(world);
    }

    StepEnd Step(float const* action, float* /*observation*/, float* world, double* rewards)
    {
        double const previousX = robotX_;
        int const direction = static_cast<int>(action[0]);
        if (direction == 0) robotX_ -= Stride;
        if (direction == 1) robotX_ += Stride;
        if (direction == 2) robotY_ -= Stride;
        if (direction == 3) robotY_ += Stride;
        ++steps_;

        caught_ = std::hypot(starX_ - robotX_, starY_ - robotY_) < CatchDistance;
        bool const outside = std::abs(robotX_) > 1.0 || std::abs(robotY_) > 1.0;
        bool const crossed = (previousX < 0.0) != (robotX_ < 0.0);
        bool const hitWall = crossed && std::abs(robotY_ - doorY_) > doorWidth_ / 2.0;
        bool const crashed = outside || hitWall;

        rewards[0] = weights_[0] * (caught_ ? 1.0 : 0.0);
        rewards[1] = weights_[1] * (crashed ? -1.0 : 0.0);
        rewards[2] = weights_[2] * -0.005;

        Show(world);
        if (caught_ || crashed) return StepEnd::Terminated;
        return steps_ == StepLimit ? StepEnd::Truncated : StepEnd::Running;
    }

    void EpisodeMetrics(double* metrics) const
    {
        metrics[0] = caught_ ? 1.0 : 0.0;
        metrics[1] = static_cast<double>(steps_);
    }

    void SetWeights(double const* weights) { std::copy_n(weights, weights_.size(), weights_.begin()); }
    void Weights(double* weights) const { std::copy(weights_.begin(), weights_.end(), weights); }

    static void Describe(ppokit::signals::Catalog& signals)
    {
        signals.Vector("robot", 2).Names({"x", "y"});
        signals.Vector("star", 2).Names({"x", "y"});
        signals.Number("door.y").Help("The middle of the door");
        signals.Number("door.width");
    }

    void Write(ppokit::signals::Writer& out) const
    {
        double const robot[]{robotX_, robotY_};
        double const star[]{starX_, starY_};
        out.Vector("robot", robot, 2);
        out.Vector("star", star, 2);
        out.Number("door.y", doorY_);
        out.Number("door.width", doorWidth_);
    }

    void ApplyCurriculumStage(std::string const& name, std::string const& payload)
    {
        nlohmann::json const stage = nlohmann::json::parse(payload);
        nlohmann::json const width = stage.value("door_width", nlohmann::json());
        bool const pair = width.is_array() && width.size() == 2 && width[0].is_number() && width[1].is_number();
        double const low = pair ? width[0].get<double>() : 0.0;
        double const high = pair ? width[1].get<double>() : 0.0;
        if (low < 0.2 || high < low || high > 2.0)
        {
            throw std::invalid_argument("stage " + name + ": door_width must be two numbers between 0.2 and 2.0, "
                "the smaller one first, such as [0.3, 0.3]");
        }
        narrowest_ = low;
        widest_ = high;
    }

private:
    static constexpr double Stride = 0.05;
    static constexpr double CatchDistance = 0.1;
    static constexpr int StepLimit = 100;

    double Between(double low, double high) { return std::uniform_real_distribution<double>(low, high)(random_); }

    void Show(float* world) const
    {
        if (world == nullptr) return;
        world[0] = static_cast<float>(robotX_);
        world[1] = static_cast<float>(robotY_);
        world[2] = static_cast<float>(starX_);
        world[3] = static_cast<float>(starY_);
        world[4] = static_cast<float>(doorY_);
        world[5] = static_cast<float>(doorWidth_);
    }

    std::mt19937 random_;
    std::array<double, Layout::Reward::Count> weights_;
    double narrowest_ = 0.3;
    double widest_ = 0.3;
    double robotX_ = 0.0;
    double robotY_ = 0.0;
    double starX_ = 0.0;
    double starY_ = 0.0;
    double doorY_ = 0.0;
    double doorWidth_ = 0.0;
    int steps_ = 0;
    bool caught_ = false;
};

constexpr std::size_t WorldSize = 6;

PPOKIT_ENVIRONMENT(Starbot, "starbot", Layout::Observation::Size, Layout::Action::Size, Layout::Reward::Count, WorldSize)
