// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Distributed/include/ppokit/distributed/environment_shares.hpp
 * @brief Which environments of a training each computer plays, from what a short measure said of each.
 * @details The learner waits for the slowest computer at each update: the sharing makes the last one end as early as
 * possible. Pure computation, the same everywhere.
 */
#pragma once

#include <cstddef>
#include <vector>

namespace ppokit::distributed::scheduling {

/** @brief What a computer takes to collect one rollout. */
struct ComputerSpeed final
{
    /** @brief One environment played for the whole rollout, on one thread. */
    double secondsPerEnvironment = 0.0;
    /** @brief Environments played at the same time. The threads take turns with them, so that they end together. */
    std::size_t threads = 1;
    /** @brief What it costs to use this computer at all: snapshot sent, segment received. 0 for the main computer. */
    double fixedSeconds = 0.0;
    /** @brief What each environment adds to that: its rows on the network. */
    double transferSecondsPerEnvironment = 0.0;
};

/** @brief Environments `first` to `first + count - 1`; none when `count` is 0. */
struct EnvironmentRange final
{
    std::size_t first = 0;
    std::size_t count = 0;
};

struct EnvironmentShares final
{
    /** @brief One range for each computer, in their order: they follow each other and hold every environment. */
    std::vector<EnvironmentRange> ranges;
    /** @brief Expected time of the slowest. */
    double seconds = 0.0;
};

/** @brief Expected time of a computer that plays `environments`; 0 for none. */
double CollectionSeconds(ComputerSpeed const& speed, std::size_t environments) noexcept;

/**
 * @brief The sharing whose slowest computer ends first, with as few computers as that allows.
 * @details A computer that would not make the whole end earlier gets nothing. The first computer is the main one: it
 * is preferred when two are as good.
 * @throws std::invalid_argument without a computer, or for a speed that is not a positive finite number.
 */
EnvironmentShares ShareEnvironments(std::size_t environments, std::vector<ComputerSpeed> const& computers);

} // namespace ppokit::distributed::scheduling
