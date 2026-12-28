// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file PPOKit/tests/compute/compute_formula_tests.cpp
 * @brief The 17 observations of a harbour crane: tests/fixtures/compute/compute.json against the same formulas in C++,
 *        bit for bit, in `double` then in `float`.
 * @details The states are drawn from a fixed seed, in and out of the usual ranges, with the edges put in on purpose.
 */
#include "ppokit/compute/plan.hpp"
#include "ppokit/schema/compute_schema.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace ppokit;

constexpr std::size_t Observations = 17;
constexpr std::size_t SignalSize = 4 + 3 + 3 + 3 + 1 + 1 + 4 + 4;

int failures = 0;

void Check(bool condition, std::string const& what)
{
    if (condition) return;
    std::cerr << "FAILED: " << what << '\n';
    ++failures;
}

std::string Read(char const* path)
{
    std::ifstream file(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
}

/** @brief How often each side of a choice was played: an identity proves nothing of a side never seen. */
struct Seen final
{
    std::array<std::uint64_t, 2> saturated{}, moving{}, there{}, halfTurn{};
};

/** @brief The formulas as a game writes them. */
template<typename T>
struct Reference final
{
    Seen& seen;

    static T Centre(T x, T low, T high) { return T(2) * ((x - low) / (high - low)) - T(1); }
    T Bend(T z)
    {
        T const magnitude = std::abs(z);
        ++seen.saturated[magnitude <= T(1) ? 0 : 1];
        if (magnitude <= T(1)) return z;
        return std::copysign(T(1) + std::tanh(magnitude - T(1)), z);
    }

    std::array<float, Observations> operator()(std::array<double, SignalSize> const& given)
    {
        std::array<T, SignalSize> s{};
        for (std::size_t k = 0; k < SignalSize; ++k) s[k] = static_cast<T>(given[k]);
        T const* const axes = s.data();
        T const roll = s[4], pitch = s[5], heading = s[6];
        T const* const v = &s[7];
        T const* const place = &s[10];
        T const goalHeading = s[13], wind = s[14];
        T const* const least = &s[15];
        T const* const most = &s[19];
        T const pi = static_cast<T>(3.141592653589793);

        std::array<float, Observations> out{};
        std::size_t at = 0;
        auto const put = [&](T value) { out[at++] = static_cast<float>(value); };
        for (std::size_t k = 0; k < 4; ++k) put(Bend(Centre(axes[k], least[k], most[k])));
        T const sr = std::sin(roll), cr = std::cos(roll), sp = std::sin(pitch), cp = std::cos(pitch);
        T const sh = std::sin(heading), ch = std::cos(heading);
        put(sr), put(cr);
        T const speed = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
        T swing = T(0);
        ++seen.moving[speed > T(0) ? 1 : 0];
        if (speed > T(0)) swing = std::asin(std::min(std::max(v[2] / speed, T(-1)), T(1)));
        put(Bend(swing / static_cast<T>(0.4)));
        T turn = std::remainder(goalHeading - heading, T(2) * pi);
        ++seen.halfTurn[turn <= -pi ? 1 : 0];
        if (turn <= -pi) turn = pi;
        put(std::sin(turn)), put(std::cos(turn));
        T const away = std::sqrt(place[0] * place[0] + place[1] * place[1] + place[2] * place[2]);
        put(Bend(away / T(40)));
        std::array<std::array<T, 3>, 3> const body{{{cp * ch, cp * sh, sp},
            {sr * sp * ch - cr * sh, sr * sp * sh + cr * ch, -sr * cp}, {-(cr * sp * ch + sr * sh), -(cr * sp * sh - sr * ch), cr * cp}}};
        auto const seenFrom = [&body](std::array<T, 3> const& w, std::size_t axis) {
            return body[axis][0] * w[0] + body[axis][1] * w[1] + body[axis][2] * w[2];
        };
        std::array<T, 3> way{T(1), T(0), T(0)};
        bool const there = away < static_cast<T>(0.001);
        ++seen.there[there ? 1 : 0];
        T const inverse = T(1) / away;
        if (!there) way = {place[0] * inverse, place[1] * inverse, place[2] * inverse};
        for (std::size_t axis = 0; axis < 3; ++axis) put(seenFrom(way, axis));
        put(Centre(wind, T(0), T(25)));
        std::array<T, 3> const push{wind * std::cos(goalHeading), wind * std::sin(goalHeading), v[2]};
        for (std::size_t axis = 0; axis < 3; ++axis) put(seenFrom(push, axis));
        return out;
    }
};

/** @brief The same numbers on every machine: the distributions of the C++ library are not. */
class Draw final
{
public:
    double operator()(double from, double to) { return from + (to - from) * (static_cast<double>(random_() >> 11U) * 0x1p-53); }
    std::uint64_t Whole(std::uint64_t below) { return random_() % below; }

private:
    std::mt19937_64 random_{20261228U};
};

std::array<double, SignalSize> State(Draw& draw)
{
    constexpr double Pi = 3.141592653589793;
    constexpr std::array<double, 4> Least{-3, 0.2, 5, -0.6};
    constexpr std::array<double, 4> Most{3, 1.3, 60, 0.6};
    std::array<double, SignalSize> s{};
    double const stretch = draw.Whole(4) == 0 ? 3.0 : 1.0;
    for (std::size_t k = 0; k < 4; ++k)
    {
        s[15 + k] = Least[k];
        s[19 + k] = Most[k];
        double const middle = 0.5 * (Least[k] + Most[k]);
        s[k] = middle + stretch * (draw(Least[k], Most[k]) - middle);
    }
    s[4] = draw(-Pi, Pi), s[5] = draw(-0.5 * Pi, 0.5 * Pi), s[6] = draw(-Pi, Pi);
    for (std::size_t k = 0; k < 3; ++k) s[7 + k] = draw(-4, 4);
    for (std::size_t k = 0; k < 3; ++k) s[10 + k] = draw(-90, 90);
    s[13] = draw(-2 * Pi, 2 * Pi), s[14] = draw(-5, 40);
    switch (draw.Whole(24))
    {
    case 0:
        s[7] = s[8] = s[9] = 0.0;
        break;
    case 1:
        s[10] = 1e-13, s[11] = -0.0, s[12] = 1e-13;
        break;
    case 2:
        s[6] = 0.0, s[13] = -Pi;
        break;
    case 3:
        s[6] = Pi, s[13] = 0.0;
        break;
    case 4:
        s[7] = s[8] = 0.0;
        break;
    case 5:
        s[0] = Least[0], s[1] = Most[1], s[14] = 0.0;
        break;
    case 6:
        for (std::size_t k = 0; k < 4; ++k) s[k] = -0.0;
        break;
    default:
        break;
    }
    return s;
}

template<typename T>
void Compare(schema::ComputeSchema const& compute, std::string const& title, std::size_t states)
{
    auto const plan = compute::Plan::Compile(compute::Expand(compute));
    Check(plan->SignalSize() == SignalSize && plan->OutputSize() == Observations, title + ": sizes");
    compute::Runner runner(plan);
    Seen seen;
    Reference<T> reference{seen};
    Draw draw;
    std::array<std::uint64_t, Observations> different{};
    std::array<float, Observations> got{};
    for (std::size_t state = 0; state < states; ++state)
    {
        std::array<double, SignalSize> const signals = State(draw);
        std::array<float, Observations> const expected = reference(signals);
        runner.Run(signals.data(), got.data());
        for (std::size_t k = 0; k < Observations; ++k)
            if (std::memcmp(&expected[k], &got[k], sizeof(float)) != 0) ++different[k];
    }
    std::uint64_t total = 0;
    for (std::size_t k = 0; k < Observations; ++k)
    {
        total += different[k];
        Check(different[k] == 0, title + ": " + plan->Source().outputs[k].name + " differs on " + std::to_string(different[k]) + " states");
    }
    for (auto const& [side, name] : {std::pair{seen.saturated, "saturation"}, std::pair{seen.moving, "moving"}, std::pair{seen.there, "arrival"},
             std::pair{seen.halfTurn, "half turn"}})
        Check(side[0] > 0 && side[1] > 0, title + ": both sides of " + name + " are played");
    std::cout << title << ": " << states << " states, " << states * Observations << " values, " << total << " differ, "
              << plan->Source().terms.size() << " terms, " << plan->InstructionCount() << " instructions\n";
}

} // namespace

int main()
{
    schema::TaskSchema const task = schema::LoadTaskSchema(PPOKIT_COMPUTE_FIXTURE "/task.json");
    schema::ComputeSchema compute = schema::ParseCompute(Read(PPOKIT_COMPUTE_FIXTURE "/compute.json"), "compute.json", task);
    Compare<double>(compute, "double", 200000);
    for (schema::ComputeBlock& block : compute.blocks)
        block.single = block.type != schema::ComputeType::Input && block.type != schema::ComputeType::Concat && block.type != schema::ComputeType::Select;
    Compare<float>(compute, "float", 200000);
    std::cout << failures << " failures\n";
    return failures == 0 ? 0 : 1;
}
