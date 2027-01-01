// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief `ppokit-run eval`, which `train` also calls for the teacher it copies.
 */
#pragma once

#include "run_options.hpp"
#include "run_setup.hpp"
#include "ppokit/ipc/control.hpp"

#include <filesystem>
#include <string>

namespace ppokit::tools {

/** @brief The report of a suite; the one of the teacher has a name of its own, beside the one of the agent. */
std::filesystem::path ReportPath(RunSetup const& setup, Options const& options, std::string const& suite);

/**
 * @brief Runs the suites (or the one of --suite) on the policy, prints each verdict and
 *        writes checkpoints/evaluation_<suite>.json (teacher_<suite>.json for the teacher).
 * @return 0 when every gate passed, NotPassedExitCode otherwise.
 */
int Evaluate(RunSetup const& setup, Options const& options, ipc::Worker* control);

} // namespace ppokit::tools
