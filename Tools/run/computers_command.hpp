// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file tools/computers_command.hpp
 * @brief `ppokit-run computers`: the computers that help this one, for a person and for Studio.
 */
#pragma once

#include <iosfwd>

namespace ppokit::tools {

/** @brief The lines of the usage of ppokit-run. */
void PrintComputersUsage(std::ostream& stream);

/**
 * @brief Runs `ppokit-run computers ...` (docs/reference/computers.md).
 * @return The exit code.
 * @throws std::runtime_error, std::invalid_argument with a sentence for the user.
 */
int RunComputers(int argc, char** argv);

} // namespace ppokit::tools
