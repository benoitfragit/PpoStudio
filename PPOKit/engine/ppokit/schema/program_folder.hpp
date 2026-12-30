// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file PPOKit/engine/ppokit/schema/program_folder.hpp
 * @brief Where the running program is: the others of an installation are beside it.
 */
#pragma once

#include <filesystem>

namespace ppokit::schema {

/** @brief The folder of the running program, or an empty path when the system does not tell. */
std::filesystem::path ProgramFolder();

} // namespace ppokit::schema
