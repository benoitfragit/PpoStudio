// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The reward weights a command plays with: those of the environment library, or of --reward-weights.
 */
#pragma once

#include "run_setup.hpp"
#include "ppokit/environment/environment_library.hpp"

#include <filesystem>
#include <vector>

namespace ppokit::tools {

/** @brief The reward weights of the environment library, as an environment of the run reports them. */
std::vector<double> LibraryWeights(RunSetup const& setup, environment::Environment& environment);

/**
 * @brief The weights --reward-weights FILE asks for: those the run would have without it, with
 *        the ones the file names replaced.
 * @param weights The weights of the resumed run, or the library's (LibraryWeights) for a new one.
 * @param file A JSON object {"Channel": weight}: channels of task.json, finite numbers.
 * @throws std::runtime_error for a file that is not such an object.
 */
std::vector<double> RequestedWeights(RunSetup const& setup, std::vector<double> weights, std::filesystem::path const& file);

} // namespace ppokit::tools
