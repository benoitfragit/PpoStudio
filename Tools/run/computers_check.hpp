// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Tools/run/computers_check.hpp
 * @brief `ppokit-run computers check`: tries the other computers with a project, and writes one report a person can read or send.
 * @details It does what a user does, with the commands a user types, on throw-away copies of the project: the same evaluation and
 * the same training alone then with the others, compared byte for byte; the bench; a computer that is unplugged in the middle.
 */
#pragma once

#include "ppokit/schema/project.hpp"

#include <filesystem>

namespace ppokit::tools {

struct ComputersCheck final
{
    /** @brief The project to try, which is never written. */
    std::filesystem::path project;
    /** @brief `project` is the Pong example, whose training is given more to play. */
    bool example = false;
    /** @brief Written again after each part, without a code, an address or a folder of this computer. */
    std::filesystem::path report;
    /** @brief The evaluation and the training are made longer until they last this long on this computer alone. */
    double seconds = 10.0;
};

/**
 * @brief Runs the check; asks for the code of a computer when none that was added is there.
 * @param self ppokit-run (SelfPath).
 * @return 0 when every part that was tried did what it must, else 1.
 * @throws std::runtime_error when nothing can be tried, or on Ctrl+C.
 */
int CheckComputers(std::filesystem::path const& self, ComputersCheck const& check);

/** @brief Gives a copy of a project the key that sharing its training needs. */
void AddRandomKey(schema::Project const& copy);

} // namespace ppokit::tools
