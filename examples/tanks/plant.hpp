// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file plant.hpp
 * @brief The quadruple-tank process: the constants and the physics, shared by the game and its picture.
 * @details Equations of the model "four_tank" of PC-Gym (MIT licence, arXiv:2410.22093), after
 * K. H. Johansson, "The quadruple-tank process", IEEE TCST 8(3), 2000. No code of PC-Gym is used.
 */
#pragma once

#include <algorithm>
#include <array>
#include <cmath>

namespace plant {

constexpr double Gravity = 9.81;
constexpr double Area = 1.0;                                        // m^2, the four tanks
constexpr std::array<double, 4> Outlet{0.0035, 0.0030, 0.0020, 0.0025};   // m^2, a1 to a4
constexpr double Gain1 = 0.00085;                                   // k1, m^3/s per volt
constexpr double Gain2 = 0.00095;                                   // k2
constexpr double Split1 = 0.2;                                      // g1: share of pump 1 sent to tank 1
constexpr double Split2 = 0.2;                                      // g2: share of pump 2 sent to tank 2
constexpr double TankHeight = 0.6;                                  // m, above it the water spills
constexpr double MaximumVoltage = 10.0;
constexpr double PumpWatts = 370.0;                                 // electric power of a pump at full voltage (assumed)
constexpr double Substep = 1.0;                                     // s, integration step (RK4)
constexpr int Substeps = 15;
constexpr double DecisionSeconds = Substep * Substeps;              // s
constexpr int EpisodeSteps = 132;                                   // 1980 s

using Levels = std::array<double, 4>;

// dh/dt for the levels h (m) and the flow factors k1 v1, k2 v2 (m^3/s).
inline Levels Slope(Levels const& h, double flow1, double flow2)
{
    Levels out{};
    for (int i = 0; i < 4; ++i)
        out[i] = Outlet[i] / Area * std::sqrt(2.0 * Gravity * std::max(h[i], 0.0));
    return {-out[0] + out[2] + Split1 * flow1 / Area,
        -out[1] + out[3] + Split2 * flow2 / Area,
        -out[2] + (1.0 - Split2) * flow2 / Area,
        -out[3] + (1.0 - Split1) * flow1 / Area};
}

// One RK4 step of Substep seconds. Returns the tanks that spill, one bit each.
inline unsigned Integrate(Levels& h, double flow1, double flow2)
{
    auto const shifted = [&h](Levels const& k, double dt) {
        Levels x{};
        for (int i = 0; i < 4; ++i) x[i] = h[i] + dt * k[i];
        return x;
    };
    Levels const k1 = Slope(h, flow1, flow2);
    Levels const k2 = Slope(shifted(k1, 0.5 * Substep), flow1, flow2);
    Levels const k3 = Slope(shifted(k2, 0.5 * Substep), flow1, flow2);
    Levels const k4 = Slope(shifted(k3, Substep), flow1, flow2);
    unsigned spilling = 0;
    for (int i = 0; i < 4; ++i)
    {
        h[i] += Substep / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
        if (h[i] > TankHeight) spilling |= 1U << i;
        h[i] = std::clamp(h[i], 0.0, TankHeight);
    }
    return spilling;
}

// Levels of the four tanks at rest under constant voltages and healthy pumps.
inline Levels Rest(double v1, double v2)
{
    double const f1 = Gain1 * v1;
    double const f2 = Gain2 * v2;
    std::array<double, 4> const outflow{Split1 * f1 + (1.0 - Split2) * f2, Split2 * f2 + (1.0 - Split1) * f1,
        (1.0 - Split2) * f2, (1.0 - Split1) * f1};
    Levels h{};
    for (int i = 0; i < 4; ++i)
    {
        double const speed = outflow[i] / Outlet[i];
        h[i] = speed * speed / (2.0 * Gravity);
    }
    return h;
}

// The voltages that hold the two lower tanks at (h1, h2) with healthy pumps (static decoupling).
inline std::array<double, 2> RestVoltages(double h1, double h2)
{
    double const s1 = Outlet[0] * std::sqrt(2.0 * Gravity * std::max(h1, 0.0));
    double const s2 = Outlet[1] * std::sqrt(2.0 * Gravity * std::max(h2, 0.0));
    double const a = Split1 * Gain1;
    double const b = (1.0 - Split2) * Gain2;
    double const c = (1.0 - Split1) * Gain1;
    double const d = Split2 * Gain2;
    double const determinant = a * d - b * c;
    return {(d * s1 - b * s2) / determinant, (a * s2 - c * s1) / determinant};
}

} // namespace plant
