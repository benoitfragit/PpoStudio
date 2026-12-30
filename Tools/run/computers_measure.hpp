// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Tools/run/computers_measure.hpp
 * @brief What other computers bring to a training: `bench --computers` times it, `computers estimate` foresees it.
 * @details Both train a new learner through the code of `train --computers` (MergedRollouts, TrainingComputers), without
 * journal, evaluation, self-play pool nor save: nothing is written into the project.
 */
#pragma once

#include "collection.hpp"
#include "collection_computers.hpp"
#include "run_setup.hpp"
#include "trainee.hpp"
#include "ppokit/distributed/progress_listener.hpp"
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace ppokit::tools {

/** @brief The training that is measured. */
struct MeasuredProject final
{
    RunSetup const& setup;
    /** @brief A new learner of `setup`: the measure trains it. */
    Trainee& trainee;
    std::uint64_t seed = 0;
    /** @brief The first stage of its curriculum, if it runs one. */
    std::optional<StageToPlay> stage;
    /** @brief Of this computer, for the collection. */
    std::size_t threads = 1;
};

/**
 * @brief Trains `updates` updates with this computer alone, then with one more computer each time, and prints where the time goes.
 * @param json File written with the same figures (`ppokit.bench-computers/1`); none when empty.
 * @throws RunStopped when a stop is requested.
 */
void BenchComputers(MeasuredProject const& project, std::uint64_t updates, std::filesystem::path const& json,
    distributed::ProgressListener const& listener);

/** @brief The answer of `computers estimate`. */
struct ComputersEstimate final
{
    /** @brief How many times faster an update is with every computer. */
    double speedup = 1.0;
    std::string sentence;
    /** @brief training.json lacks "random": "per_environment", without which nothing is shared. */
    bool needsRandomKey = false;
    /** @brief Why this project cannot be shared; empty when it can. */
    std::string refused;
    std::vector<ComputersForecast::Computer> computers;
};

/**
 * @brief Plays a little on each computer and learns once here.
 * @throws RunStopped when a stop is requested.
 */
ComputersEstimate EstimateComputers(MeasuredProject const& project, distributed::ProgressListener const& listener);

/** @brief One line of JSON: `ppokit.computers-estimate/1`. */
std::string EstimateJson(ComputersEstimate const& estimate);

} // namespace ppokit::tools
