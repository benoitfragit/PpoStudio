// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file pid.hpp
 * @brief The classical controller of the plant: two PI or PID loops, one per pump.
 * @details Pairing: with g1 + g2 < 1 the relative gain of (pump 1, tank 1) is negative, so pump 1 holds tank 2 and
 * pump 2 holds tank 1. Each loop: v = Kp (b r - y - Td dy/dt) + I, back-calculation anti-windup, a first-order filter
 * on y and an optional share f of the static decoupling feedforward (the voltages that hold the set points at rest).
 * It reads what the agent reads, and is used twice: pi_controller.cpp tunes it and scores it, environment.cpp offers it
 * as the teacher of the agent.
 */
#pragma once

#include "plant.hpp"

#include <algorithm>
#include <array>

namespace plant {

// Kp1, Ti1 (pump 1, tank 2), Kp2, Ti2 (pump 2, tank 1), b, filter share a, feedforward share f, Td1, Td2.
using Gains = std::array<double, 9>;

// What the search of pi_controller.cpp finds for the PID with feedforward: 0.935 cm on the confirmation episodes.
constexpr Gains BestPid{81.805394131817764, 113.16869267407887, 84.526208060217769, 134.87381546655169,
    0.86340843085199592, 0.61403552492614877, 0.066890379097312741, 24.648205409757797, 21.332361628301445};

class Controller final
{
public:
    explicit Controller(Gains const& gains) : gains_(gains) {}

    // The first observation of an episode.
    void Start(float const* observation)
    {
        for (int tank = 0; tank < 2; ++tank) before_[tank] = filtered_[tank] = Metres(observation[tank]);
        for (int pump = 0; pump < 2; ++pump)
        {
            rest_[pump] = 0.5 * MaximumVoltage * (observation[10 + pump] + 1.0);
            integral_[pump] = rest_[pump] + gains_[2 * pump] * (1.0 - gains_[4]) * filtered_[1 - pump];  // bumpless start
        }
    }

    // The two commands, in [-1, 1], for the observation of each decision, the first included.
    void Decide(float const* observation, float* action)
    {
        for (int tank = 0; tank < 2; ++tank) filtered_[tank] += gains_[5] * (Metres(observation[tank]) - filtered_[tank]);
        std::array<double, 2> const targets{Metres(observation[4]), Metres(observation[5])};
        auto const ideal = RestVoltages(targets[0], targets[1]);
        for (int pump = 0; pump < 2; ++pump)
        {
            int const tank = 1 - pump;
            double const kp = gains_[2 * pump];
            integral_[pump] += gains_[6] * (ideal[pump] - rest_[pump]);
            rest_[pump] = ideal[pump];
            double const slope = (filtered_[tank] - before_[tank]) / DecisionSeconds;
            before_[tank] = filtered_[tank];
            double const wanted
                = kp * (gains_[4] * targets[tank] - filtered_[tank] - gains_[7 + pump] * slope) + integral_[pump];
            double const volts = std::clamp(wanted, 0.0, MaximumVoltage);
            integral_[pump] += kp / gains_[2 * pump + 1] * (targets[tank] - filtered_[tank]) * DecisionSeconds + (volts - wanted);
            action[pump] = static_cast<float>(volts / (0.5 * MaximumVoltage) - 1.0);
        }
    }

private:
    // Levels and set points are observed as (h - 0.15) / 0.15.
    static double Metres(float observed) { return 0.15 * observed + 0.15; }

    Gains gains_;
    std::array<double, 2> filtered_{};
    std::array<double, 2> before_{};    // for the derivative, taken on the measurement
    std::array<double, 2> integral_{};
    std::array<double, 2> rest_{};
};

} // namespace plant
