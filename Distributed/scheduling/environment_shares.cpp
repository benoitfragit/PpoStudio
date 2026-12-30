// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Distributed/scheduling/environment_shares.cpp
 * @brief Sharing the environments of a training between computers of unequal speeds.
 */
#include "ppokit/distributed/environment_shares.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace ppokit::distributed::scheduling {
namespace {

struct Counts final
{
    std::vector<std::size_t> of;
    double seconds = 0.0;
};

/**
 * @brief One environment at a time to the computer that would end it first. The time of a computer never decreases
 * with its environments, so no other sharing between the computers `used` has a slowest one that ends earlier.
 */
Counts Share(std::size_t environments, std::vector<ComputerSpeed> const& computers, std::vector<bool> const& used)
{
    Counts counts{std::vector<std::size_t>(computers.size(), 0), 0.0};
    for (std::size_t given = 0; given < environments; ++given)
    {
        std::size_t best = 0;
        double earliest = std::numeric_limits<double>::infinity();
        for (std::size_t index = 0; index < computers.size(); ++index)
        {
            if (!used[index]) continue;
            double const end = CollectionSeconds(computers[index], counts.of[index] + 1);
            if (end < earliest)
            {
                earliest = end;
                best = index;
            }
        }
        ++counts.of[best];
        counts.seconds = std::max(counts.seconds, earliest);
    }
    return counts;
}

bool Positive(double value) noexcept { return std::isfinite(value) && value > 0.0; }
bool PositiveOrZero(double value) noexcept { return std::isfinite(value) && value >= 0.0; }

} // namespace

double CollectionSeconds(ComputerSpeed const& speed, std::size_t environments) noexcept
{
    if (environments == 0) return 0.0;
    std::size_t const threads = std::max<std::size_t>(speed.threads, 1);
    std::size_t const rounds = (environments + threads - 1) / threads;
    return speed.fixedSeconds + static_cast<double>(environments) * speed.transferSecondsPerEnvironment
        + static_cast<double>(rounds) * speed.secondsPerEnvironment;
}

EnvironmentShares ShareEnvironments(std::size_t environments, std::vector<ComputerSpeed> const& computers)
{
    if (computers.empty()) throw std::invalid_argument("no computer to share the environments between");
    for (ComputerSpeed const& computer : computers)
        if (!Positive(computer.secondsPerEnvironment) || computer.threads == 0 || !PositiveOrZero(computer.fixedSeconds)
            || !PositiveOrZero(computer.transferSecondsPerEnvironment))
            throw std::invalid_argument("the speed of a computer must be a positive finite number");

    std::vector<bool> used(computers.size(), true);
    Counts best = Share(environments, computers, used);
    // A computer that brings nothing would only be one more that can break: the last ones are tried first.
    for (std::size_t index = computers.size(); index-- > 1;)
    {
        used[index] = false;
        Counts without = best.of[index] == 0 ? best : Share(environments, computers, used);
        if (without.seconds <= best.seconds) best = std::move(without);
        else used[index] = true;
    }

    EnvironmentShares shares;
    shares.seconds = best.seconds;
    std::size_t first = 0;
    for (std::size_t const count : best.of)
    {
        shares.ranges.push_back({first, count});
        first += count;
    }
    return shares;
}

} // namespace ppokit::distributed::scheduling
