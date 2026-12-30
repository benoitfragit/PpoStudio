// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Distributed/coordinator/assessment.hpp
 * @brief Whether a computer can help this one, and what its user can do when it cannot.
 */
#pragma once

#include "ppokit/distributed/computer_watch.hpp"
#include "protocol/greeting.hpp"

#include <string>

namespace ppokit::distributed::coordinator {

struct Assessment final
{
    ComputerState state = ComputerState::Offline;
    std::string advice;
};

/**
 * @param paired What this computer knows of it; null when it was not added.
 * @param self What it says of itself; null when it is not heard.
 */
Assessment Assess(PairedComputer const* paired, protocol::Announcement const* self);

/** @brief The part of Assess about the programs: Ready when both computers have the same. */
Assessment AssessProgram(std::string const& variant, std::string const& version);

} // namespace ppokit::distributed::coordinator
