// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file task.hpp
 * @brief The pong task: a paddle at the bottom of a court returns a bouncing ball.
 * @details Started from `ppokit-new pong`. The court is the unit square; the ball bounces
 * on the left, right and top walls; the paddle slides along the bottom edge. Each return
 * earns the Hit channel; a missed ball ends the episode with the Miss channel. The episode
 * succeeds after GoalHits returns. task.json describes the same observation, action and
 * reward channels: the layout header pong_layout.hpp is generated from it.
 */
#pragma once

#include "pong_layout.hpp"

#include "ppokit/runtime/step_outcome.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace pong_game {

using Layout = TaskLayout;
inline constexpr std::size_t ObservationSize = Layout::Observation::Size;
inline constexpr std::size_t ActionSize = Layout::Action::Size;
using Observation = std::array<float, ObservationSize>;
using Action = std::array<float, ActionSize>;
using Channel = Layout::Reward::Channel;

/** @brief The three choices of the categorical "move" action. */
enum class Move : int
{
    Left = 0,
    Stay = 1,
    Right = 2
};

/** @brief One paddle, one ball, in the unit square. */
class PongTask final
{
public:
    /** @brief Half the width of the paddle. */
    static constexpr double PaddleHalfWidth = 0.1;
    /** @brief Distance the paddle slides in one step. */
    static constexpr double PaddleSpeed = 0.04;
    /** @brief Radius of the ball: it touches a wall or the paddle at this distance. */
    static constexpr double BallRadius = 0.02;
    /** @brief Returns that make an episode a success (and end it). */
    static constexpr int GoalHits = 5;
    /** @brief Steps after which an episode is truncated. */
    static constexpr int StepLimit = 1000;
    /** @brief Raw Hit channel of a return. */
    static constexpr double HitReward = 1.0;
    /** @brief Raw Miss channel of a missed ball. */
    static constexpr double MissPenalty = -1.0;
    /** @brief Ball speed without curriculum: the task.json "default". */
    static constexpr double DefaultBallSpeed = 0.025;
    /** @brief Largest share of the speed along x after a return. */
    static constexpr double MaximumSideShare = 0.7;
    /** @brief Largest random change of that share at each return (spin). */
    static constexpr double SpinShare = 0.4;

    explicit PongTask(std::uint32_t seed) : rng_(seed), weights_(Layout::Reward::DefaultWeights)
    {
        scenario_.ballSpeed = DefaultBallSpeed;
    }

    /** @brief Starts an episode: the paddle centred, the ball served downwards from the top half. */
    Observation Reset()
    {
        paddleX_ = 0.5;
        ballX_ = Uniform(0.1, 0.9);
        ballY_ = Uniform(0.6, 0.9);
        double const side = Uniform(-0.5, 0.5);
        SetVelocity(side, -1.0);
        steps_ = 0;
        hits_ = 0;
        missed_ = false;
        channels_.fill(0.0);
        return Observe();
    }

    /** @brief Moves the paddle, then the ball; terminates on a miss or at GoalHits returns. */
    ppokit::runtime::StepOutcome<double> Step(Action const& action, Observation& next)
    {
        MovePaddle(ToMove(action[0]));
        bool hit = false;
        bool missed = false;
        MoveBall(hit, missed);
        ++steps_;
        if (hit)
        {
            ++hits_;
        }
        missed_ = missed;

        SetChannel(Channel::Hit, hit ? HitReward : 0.0);
        SetChannel(Channel::Miss, missed ? MissPenalty : 0.0);
        double reward = 0.0;
        for (double const value : channels_)
        {
            reward += value;
        }

        next = Observe();
        if (missed || Succeeded())
        {
            return {reward, ppokit::runtime::StepEnd::Terminated};
        }
        if (steps_ == StepLimit)
        {
            return {reward, ppokit::runtime::StepEnd::Truncated};
        }
        return {reward, ppokit::runtime::StepEnd::Running};
    }

    /** @brief Scenario of the next episodes, values in task.json "scenario" order. */
    void Configure(std::vector<double> const& scenario) { scenario_ = Layout::Scenario::From(scenario); }

    /** @brief Whether the episode returned the ball GoalHits times. */
    bool Succeeded() const noexcept { return hits_ >= GoalHits; }

    /** @brief Centre of the ball in the court (the unit square, y upwards), for the world. */
    double BallX() const noexcept { return ballX_; }
    double BallY() const noexcept { return ballY_; }
    /** @brief Speed of the ball, per step. */
    double BallSpeedX() const noexcept { return ballVx_; }
    double BallSpeedY() const noexcept { return ballVy_; }

    /** @brief Centre of the paddle along the bottom edge, for the world. */
    double PaddleX() const noexcept { return paddleX_; }

    /** @brief Returns of the episode so far. */
    int Hits() const noexcept { return hits_; }

    /** @brief Whether the last step lost the ball. */
    bool Missed() const noexcept { return missed_; }

    /** @brief Weighted value of every reward channel for the last step, in task.json order. */
    double const* LastRewardChannels() const noexcept { return channels_.data(); }

    std::vector<double> RewardWeights() const { return {weights_.begin(), weights_.end()}; }

    /** @throws std::invalid_argument for a wrong count or a non-finite weight; nothing changes then. */
    void SetRewardWeights(std::vector<double> const& weights)
    {
        if (weights.size() != weights_.size())
        {
            throw std::invalid_argument(std::to_string(weights_.size()) + " weights expected");
        }
        for (double const weight : weights)
        {
            if (!std::isfinite(weight))
            {
                throw std::invalid_argument("weights must be finite numbers");
            }
        }
        std::copy(weights.begin(), weights.end(), weights_.begin());
    }

private:
    /** @brief The category the categorical head chose (0, 1 or 2), Stay for anything else. */
    static Move ToMove(float value) noexcept
    {
        int const index = static_cast<int>(std::lround(value));
        if (index == static_cast<int>(Move::Left))
        {
            return Move::Left;
        }
        if (index == static_cast<int>(Move::Right))
        {
            return Move::Right;
        }
        return Move::Stay;
    }

    void SetChannel(Channel channel, double raw) noexcept
    {
        auto const index = static_cast<std::size_t>(channel);
        channels_[index] = weights_[index] * raw;
    }

    double Uniform(double low, double high) { return std::uniform_real_distribution<double>(low, high)(rng_); }

    /** @brief Velocity of the scenario's speed along (side, down), normalized. */
    void SetVelocity(double side, double vertical) noexcept
    {
        double const length = std::hypot(side, vertical);
        ballVx_ = scenario_.ballSpeed * side / length;
        ballVy_ = scenario_.ballSpeed * vertical / length;
    }

    void MovePaddle(Move move) noexcept
    {
        double const direction = move == Move::Left ? -1.0 : (move == Move::Right ? 1.0 : 0.0);
        paddleX_ = std::clamp(paddleX_ + direction * PaddleSpeed, PaddleHalfWidth, 1.0 - PaddleHalfWidth);
    }

    /**
     * @brief Advances the ball one step, bouncing on the walls and on the paddle.
     * @param hit set when the paddle returns the ball in this step.
     * @param missed set when the ball passes the bottom edge beside the paddle.
     */
    void MoveBall(bool& hit, bool& missed) noexcept
    {
        ballX_ += ballVx_;
        ballY_ += ballVy_;
        // Side walls and ceiling: reflect the position and the velocity.
        if (ballX_ < BallRadius)
        {
            ballX_ = 2.0 * BallRadius - ballX_;
            ballVx_ = -ballVx_;
        }
        else if (ballX_ > 1.0 - BallRadius)
        {
            ballX_ = 2.0 * (1.0 - BallRadius) - ballX_;
            ballVx_ = -ballVx_;
        }
        if (ballY_ > 1.0 - BallRadius)
        {
            ballY_ = 2.0 * (1.0 - BallRadius) - ballY_;
            ballVy_ = -ballVy_;
        }
        if (ballY_ > BallRadius || ballVy_ > 0.0)
        {
            return;
        }
        // At the bottom edge: the paddle returns the ball, or the ball is lost.
        double const offset = ballX_ - paddleX_;
        if (std::abs(offset) > PaddleHalfWidth + BallRadius)
        {
            missed = true;
            return;
        }
        hit = true;
        ballY_ = 2.0 * BallRadius - ballY_;
        // The further from the centre the ball meets the paddle, the more it leaves sideways;
        // a random spin keeps a still paddle from returning the same ball forever.
        double const aimed = std::clamp(offset / (PaddleHalfWidth + BallRadius), -1.0, 1.0) * MaximumSideShare;
        double const share = std::clamp(aimed + Uniform(-SpinShare, SpinShare), -MaximumSideShare, MaximumSideShare);
        SetVelocity(share, std::sqrt(1.0 - share * share));
    }

    Observation Observe() const noexcept
    {
        Observation observation{};
        // Positions in [-1, 1], velocities in units of the default speed.
        observation[Layout::Observation::Ball::Offset] = static_cast<float>(2.0 * ballX_ - 1.0);
        observation[Layout::Observation::Ball::Offset + 1] = static_cast<float>(2.0 * ballY_ - 1.0);
        observation[Layout::Observation::Ball::Offset + 2] = static_cast<float>(ballVx_ / DefaultBallSpeed);
        observation[Layout::Observation::Ball::Offset + 3] = static_cast<float>(ballVy_ / DefaultBallSpeed);
        observation[Layout::Observation::Paddle::Offset] = static_cast<float>(2.0 * paddleX_ - 1.0);
        return observation;
    }

    std::mt19937 rng_;
    std::array<double, Layout::Reward::Count> weights_;
    std::array<double, Layout::Reward::Count> channels_{};
    Layout::Scenario scenario_{};
    double paddleX_ = 0.5;
    double ballX_ = 0.5;
    double ballY_ = 0.5;
    double ballVx_ = 0.0;
    double ballVy_ = 0.0;
    int steps_ = 0;
    int hits_ = 0;
    bool missed_ = false;
};

} // namespace pong_game
