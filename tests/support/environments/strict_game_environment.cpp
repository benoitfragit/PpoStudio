// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file tests/support/environments/strict_game_environment.cpp
 * @brief A team game of two agents that refuses to be played wrongly, for `ppokit-run rewards --probe`.
 * @details It throws at a masked choice, a brake used off the ground, a throttle out of its bounds, a step
 * without its BeginStep, an episode started before the stage of its curriculum or while learning. It prints a dot
 * at each step and never ends the line. Episodes last 30 steps (won) and 40 steps (cut), in turn;
 * the second agent is lost at step 10, the first one is away at steps 16 and 21 and comes back.
 * Episode 1001 stops for longer than the probe plays, once the second agent is lost: it is never finished.
 */
#include "ppokit/environment/sdk.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>

namespace {

constexpr std::size_t ObservationSize = 4;
constexpr std::size_t ActionSize = 3;
constexpr std::size_t Channels = 6;

class StrictGame final
{
public:
    static constexpr std::size_t Agents = 2;

    StrictGame(std::filesystem::path const& /*project*/, std::uint64_t /*seed*/) {}

    void SetLearning(bool learning) { learning_ = learning; }

    void ApplyCurriculumStage(std::string const& name, std::string const& /*payload*/) { staged_ = name == "first"; }

    void Reset(float* observations, std::uint8_t* available, float* /*world*/)
    {
        if (!staged_) throw std::logic_error("strict_game: played before its first stage");
        if (learning_) throw std::logic_error("strict_game: random play is no training");
        ++episode_;
        step_ = 0;
        begun_ = true;
        Write(observations, available);
    }

    void BeginStep(float* observations, std::uint8_t* available, float* /*world*/)
    {
        begun_ = true;
        Write(observations, available);
    }

    ppokit::runtime::StepEnd Step(float const* actions, float* observations, std::uint8_t* available, float* /*world*/,
        double* rewards, double* channels)
    {
        if (!std::exchange(begun_, false)) throw std::logic_error("strict_game: a step without BeginStep");
        std::cout << '.';
        if (episode_ == 1001 && step_ == 20) std::this_thread::sleep_for(std::chrono::milliseconds(2100));
        for (std::size_t agent = 0; agent < Agents; ++agent)
        {
            if (!Present(agent)) continue;
            float const* const action = actions + agent * ActionSize;
            if (static_cast<std::size_t>(action[0]) == step_ % 3) throw std::logic_error("strict_game: a masked choice");
            if (action[1] < 0.F || action[1] > 2.F) throw std::logic_error("strict_game: throttle out of bounds");
            if (step_ % 2 == 0 && action[2] != 0.F) throw std::logic_error("strict_game: brake off the ground");
        }
        bool const lost = step_ == LostStep;
        std::array<bool, Agents> const acted{Present(0), Present(1)};
        ++step_;
        bool const won = episode_ % 2 == 1 && step_ == 30;
        bool const cut = step_ == 40;
        for (std::size_t agent = 0; agent < Agents; ++agent)
        {
            std::array<double, Channels> const points{!acted[agent] ? 1000.0 : agent == 1 && lost ? -5.0 : won ? -10.0 : -0.5,
                agent == 1 && lost ? -1.0 : 0.0, won ? 2.0 : 0.0, 0.0, std::numeric_limits<double>::quiet_NaN(),
                agent == 0 && (step_ == 15 || step_ == 20) ? -1.0 : 0.0};
            for (std::size_t channel = 0; channel < Channels; ++channel)
                channels[agent * Channels + channel] = weights_[channel] * points[channel];
            rewards[agent] = 0.0;
        }
        Write(observations, available);
        if (won) return ppokit::runtime::StepEnd::Terminated;
        return cut ? ppokit::runtime::StepEnd::Truncated : ppokit::runtime::StepEnd::Running;
    }

    void SetWeights(double const* weights) { std::copy_n(weights, Channels, weights_.begin()); }
    void Weights(double* weights) const { std::copy(weights_.begin(), weights_.end(), weights); }

private:
    static constexpr std::size_t LostStep = 9;

    bool Present(std::size_t agent) const noexcept { return agent == 0 ? step_ != 15 && step_ != 20 : step_ <= LostStep; }

    void Write(float* observations, std::uint8_t* available) const
    {
        for (std::size_t agent = 0; agent < Agents; ++agent)
        {
            float* const row = observations + agent * ObservationSize;
            for (std::size_t choice = 0; choice < 3; ++choice) row[choice] = choice == step_ % 3 ? 0.F : 1.F;
            row[3] = step_ % 2 == 0 ? 0.F : 1.F;
            available[agent] = Present(agent) ? 1 : 0;
        }
    }

    std::array<double, Channels> weights_{3.0, 3.0, 3.0, 3.0, 3.0, 3.0};
    std::size_t episode_ = 0;
    std::size_t step_ = 0;
    bool begun_ = false;
    bool staged_ = false;
    bool learning_ = true;
};

} // namespace

PPOKIT_ENVIRONMENT(StrictGame, "strict_game", ObservationSize, ActionSize, Channels, 0)
