// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#pragma once
/**
 * @file ppokit/editor/file_texts.hpp
 * @brief What the files of a page hold on disk, to see that another program changed them.
 *
 * A page keeps the texts it read or wrote last. When the files hold something else, it reads
 * them again if it has nothing unsaved, and otherwise keeps its changes and refuses to write
 * over the file:
 * @code
 * FileTexts const read = TextsOnDisk({project.Training()});
 * if (TextsOnDisk({project.Training()}) != read) { ... }
 * @endcode
 * No GUI.
 */
#include <filesystem>
#include <map>
#include <string>
#include <vector>

namespace ppokit::editor {

/** @brief The text of each file that is there, by path. */
using FileTexts = std::map<std::filesystem::path, std::string>;

/** @brief The texts of `files`; a file that is missing or cannot be opened is left out. */
FileTexts TextsOnDisk(std::vector<std::filesystem::path> const& files);

/** @brief The texts of the .json files of `folder` (not of its subfolders); none when there is no such folder. */
FileTexts JsonTextsOf(std::filesystem::path const& folder);

/**
 * @brief Adds a key and its text to project.json, whose text stays as it was written; nothing when the key is there.
 * @throws std::runtime_error when the file cannot be read or written.
 */
void NameInProject(std::filesystem::path const& manifest, std::string const& key, std::string const& value);

/** @brief Why a page with unsaved changes does not write over a file another program changed. */
inline constexpr char ChangedOnDiskText[] = "the file changed on disk. Press Revert, then change it again.";

} // namespace ppokit::editor
