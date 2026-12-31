// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file include/ppokit/editor/recent_projects.hpp
 * @brief The project folders the user opened in the studio, most recent first (and only
 *        those: the studio never searches the disk for projects).
 */
#pragma once

#include <cstddef>
#include <filesystem>
#include <string>
#include <vector>

namespace ppokit::editor {

/** @brief Folders remembered at most. */
inline constexpr std::size_t MaximumRecentProjects = 8;

/** @brief %APPDATA%/PPOKit/recent_projects.txt on Windows, ~/.config/ppokit/recent_projects.txt elsewhere. */
std::filesystem::path DefaultRecentProjectsFile();

/**
 * @brief Where new projects go unless the user chooses another folder: PPOStudio in the home folder.
 * @return An empty path when the account has no home folder.
 */
std::filesystem::path DefaultProjectsFolder();

/**
 * @brief The path a user typed (UTF-8): "~" and "~/games" are in the home folder, as in a terminal.
 * @return Any other text as it was typed, "~ana/games" included; so is "~" without a home folder.
 */
std::filesystem::path TypedPath(std::string const& typed);

/** @brief The remembered folders that still exist, most recent first (none when the file is missing). */
std::vector<std::filesystem::path> LoadRecentProjects(std::filesystem::path const& file);

/** @brief Puts `folder` first (once) and atomically keeps MaximumRecentProjects. Best-effort errors preserve the old file. */
void RememberProject(std::filesystem::path const& file, std::filesystem::path const& folder);

/** @brief Forgets `folder`. Best effort. */
void ForgetProject(std::filesystem::path const& file, std::filesystem::path const& folder);

} // namespace ppokit::editor
