// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file PPOKit/engine/ppokit/runtime/user_folders.hpp
 * @brief Where PPOStudio keeps what belongs to its user and to no project.
 */
#pragma once

#include <filesystem>
#include <string>

namespace ppokit::runtime {

/** @brief %APPDATA%/PPOKit on Windows, $XDG_CONFIG_HOME/ppokit or ~/.config/ppokit elsewhere. Not created. */
std::filesystem::path UserConfigurationFolder();

/**
 * @brief Creates `folder` for the user alone, or closes it to the others: it holds secrets.
 * @details On Windows %APPDATA% is already closed to the other users.
 * @throws std::filesystem::filesystem_error
 */
void CreatePrivateFolder(std::filesystem::path const& folder);

/** @brief Replaces `file` by `text`, whole or not at all, readable by the user alone, in a folder made private. @throws std::exception */
void WritePrivateFile(std::filesystem::path const& file, std::string const& text);

} // namespace ppokit::runtime
