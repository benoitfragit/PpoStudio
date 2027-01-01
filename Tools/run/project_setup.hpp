// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief What every command starts with: the project and its two libraries, opened and checked together.
 */
#pragma once

#include "run_options.hpp"
#include "run_setup.hpp"
#include "ppokit/eval/evaluation.hpp"

#include <string>
#include <vector>

namespace ppokit::tools {

/** @brief The suite named `name`, or null. */
eval::EvaluationSuite const* FindSuite(std::vector<eval::EvaluationSuite> const& suites, std::string const& name);

/**
 * @brief Opens the project of `options` with its schemas, its suites and its two libraries, and checks that they fit together.
 * @param options Completed with the policy and the suite that the project chooses, where the command line names none.
 * @throws UsageError, std::exception with a sentence for the user.
 */
RunSetup Prepare(Options& options);

} // namespace ppokit::tools
