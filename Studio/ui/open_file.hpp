// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file studio/open_file.hpp
 * @brief Opens a file with the program the user chose for its type (a page in the browser).
 */
#pragma once

#include <filesystem>

namespace ppokit::studio {

/**
 * @brief Opens `file` and returns at once. The program opened is not a child of the Studio:
 *        it stays when the Studio closes.
 * @return False when the system has nothing to open files with. True does not prove that a window
 *         appeared: outside Windows the opener runs on its own and may still fail.
 */
bool OpenWithDefaultProgram(std::filesystem::path const& file);

} // namespace ppokit::studio
