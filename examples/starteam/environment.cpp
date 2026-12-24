// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#include "starteam_layout.hpp"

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

using Layout = starteam::TaskLayout;
using ppokit::runtime::StepEnd;

constexpr std::size_t WorldSize = 10;

struct Robot
{
    double x = 0.0;
    double y = 0.0;
};

class Starteam final
{
public:
    static constexpr std::size_t Agents = 2;
    static constexpr std::size_t MetricCount = 2;

    Starteam(std::filesystem::path const& /*project*/, std::uint64_t seed)
        : random_(static_cast<std::uint32_t>(seed)), weights_(Layout::Reward::DefaultWeights)
    {
    }

    void Reset(float* observations, std::uint8_t* available, float* world)
    {
        for (Robot& robot : robots_)
        {
            robot.x = Between(-0.9, -0.3);
            robot.y = Between(-0.9, 0.9);
        }
        starX_ = Between(0.3, 0.9);
        starY_ = Between(-0.9, 0.9);
        buttonX_ = Between(-0.8, -0.6);
        buttonY_ = Between(-0.8, 0.8);
        doorWidth_ = Between(narrowest_, widest_);
        doorY_ = Between(-1.0 + doorWidth_ / 2.0, 1.0 - doorWidth_ / 2.0);
        steps_ = 0;
        caught_ = false;
        doorOpen_ = SomeoneOnButton();
        Show(observations, available, world);
    }

    StepEnd Step(float const* actions, float* observations, std::uint8_t* available, float* world,
        double* rewards, double* channels)
    {
        bool crashed = false;
        for (std::size_t i = 0; i < Agents; ++i)
        {
            if (Move(robots_[i], static_cast<int>(actions[i]))) crashed = true;
            if (Distance(robots_[i], starX_, starY_) < CatchDistance) caught_ = true;
        }
        doorOpen_ = SomeoneOnButton();
        ++steps_;

        for (std::size_t i = 0; i < Agents; ++i)
        {
            double* const mine = channels + i * Layout::Reward::Count;
            mine[0] = weights_[0] * (caught_ ? 1.0 : 0.0);
            mine[1] = weights_[1] * (crashed ? -1.0 : 0.0);
            mine[2] = weights_[2] * -0.005;
            rewards[i] = mine[0] + mine[1] + mine[2];
        }

        Show(observations, available, world);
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

    void ApplyCurriculumStage(std::string const& name, std::string const& payload)
    {
        nlohmann::json const stage = nlohmann::json::parse(payload);
        nlohmann::json const width = stage.value("door_width", nlohmann::json());
        nlohmann::json const size = stage.value("button_size", nlohmann::json());
        bool const pair = width.is_array() && width.size() == 2 && width[0].is_number() && width[1].is_number();
        double const low = pair ? width[0].get<double>() : 0.0;
        double const high = pair ? width[1].get<double>() : 0.0;
        double const button = size.is_number() ? size.get<double>() : 0.0;
        if (low < 0.2 || high < low || high > 2.0 || button < 0.1 || button > 3.0)
        {
            throw std::invalid_argument("stage " + name + ": door_width must be two numbers between 0.2 and 2.0, "
                "the smaller one first, and button_size one number between 0.1 and 3.0");
        }
        narrowest_ = low;
        widest_ = high;
        buttonSize_ = button;
    }

private:
    static constexpr double Stride = 0.05;
    static constexpr double CatchDistance = 0.1;
    static constexpr int StepLimit = 100;

    double Between(double low, double high) { return std::uniform_real_distribution<double>(low, high)(random_); }

    static double Distance(Robot const& robot, double x, double y) { return std::hypot(x - robot.x, y - robot.y); }

    bool SomeoneOnButton() const
    {
        return Distance(robots_[0], buttonX_, buttonY_) < buttonSize_
            || Distance(robots_[1], buttonX_, buttonY_) < buttonSize_;
    }

    bool Move(Robot& robot, int direction) const
    {
        double const previousX = robot.x;
        if (direction == 0) robot.x -= Stride;
        if (direction == 1) robot.x += Stride;
        if (direction == 2) robot.y -= Stride;
        if (direction == 3) robot.y += Stride;
        bool const outside = std::abs(robot.x) > 1.0 || std::abs(robot.y) > 1.0;
        bool const crossed = (previousX < 0.0) != (robot.x < 0.0);
        bool const throughDoor = doorOpen_ && std::abs(robot.y - doorY_) <= doorWidth_ / 2.0;
        return outside || (crossed && !throughDoor);
    }

    void Show(float* observations, std::uint8_t* available, float* world) const
    {
        for (std::size_t i = 0; i < Agents; ++i)
        {
            Robot const& me = robots_[i];
            Robot const& mate = robots_[1 - i];
            available[i] = 1;
            float* const seen = observations + i * Layout::Observation::Size;
            seen[0] = static_cast<float>(me.x);
            seen[1] = static_cast<float>(me.y);
            seen[2] = static_cast<float>(mate.x - me.x);
            seen[3] = static_cast<float>(mate.y - me.y);
            seen[4] = static_cast<float>(starX_ - me.x);
            seen[5] = static_cast<float>(starY_ - me.y);
            seen[6] = static_cast<float>(doorY_ - me.y);
            seen[7] = doorOpen_ ? 1.0F : 0.0F;
            seen[8] = static_cast<float>(buttonX_ - me.x);
            seen[9] = static_cast<float>(buttonY_ - me.y);
            if (world == nullptr) continue;
            float* const drawn = world + i * WorldSize;
            drawn[0] = static_cast<float>(me.x);
            drawn[1] = static_cast<float>(me.y);
            drawn[2] = static_cast<float>(starX_);
            drawn[3] = static_cast<float>(starY_);
            drawn[4] = static_cast<float>(doorY_);
            drawn[5] = static_cast<float>(doorWidth_);
            drawn[6] = doorOpen_ ? 1.0F : 0.0F;
            drawn[7] = static_cast<float>(buttonX_);
            drawn[8] = static_cast<float>(buttonY_);
            drawn[9] = static_cast<float>(buttonSize_);
        }
    }

    std::mt19937 random_;
    std::array<double, Layout::Reward::Count> weights_;
    std::array<Robot, Agents> robots_;
    double narrowest_ = 0.4;
    double widest_ = 0.4;
    double buttonSize_ = 0.15;
    double starX_ = 0.0;
    double starY_ = 0.0;
    double buttonX_ = 0.0;
    double buttonY_ = 0.0;
    double doorY_ = 0.0;
    double doorWidth_ = 0.0;
    bool doorOpen_ = false;
    int steps_ = 0;
    bool caught_ = false;
};

PPOKIT_ENVIRONMENT(Starteam, "starteam", Layout::Observation::Size, Layout::Action::Size, Layout::Reward::Count,
    WorldSize)
