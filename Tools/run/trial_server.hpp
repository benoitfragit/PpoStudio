// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Tools/run/trial_server.hpp
 * @brief The trials that another computer asks this one to carry out: `ppokit-run serve-trial`.
 */
#pragma once

namespace ppokit::tools {

/**
 * @brief Carries out what the main program asks (trial_messages.hpp) until it is gone, each trial on a thread of its own.
 * @details The main program decides how many run at once. Their folders are in the working folder, and removed once sent back.
 * @return The exit code. @throws ToolUsageError; std::runtime_error for a message that is damaged or not expected.
 */
int ServeTrials(int argc, char** argv);

} // namespace ppokit::tools
