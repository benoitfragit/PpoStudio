// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief How a new project reaches the disk, whatever writes it: its name and its folder are checked, its texts are
 *        filled in, and all its files are written or none.
 */
#pragma once

#include <filesystem>
#include <string>
#include <vector>

namespace ppokit::tools::detail {

/** @brief One file of a new project. */
struct ProjectFile final
{
    /** @brief Its path in the folder of the project. */
    std::string path;
    /** @brief What it holds, byte for byte. */
    std::string text;
};

/** @throws std::invalid_argument, with the rule, for a name that is not one (ValidProjectName) or that is reserved. */
void RequireProjectName(std::string const& name);

/** @brief `text` with every `placeholder` replaced by `value`. */
std::string Replace(std::string text, std::string const& placeholder, std::string const& value);

/**
 * @brief A text of a template for the project `name`: \@NAME\@, \@TYPE\@ (ProjectTypeName) and \@PREFIX\@ (the
 *        installation this program runs from) filled in, the same bytes on every platform.
 */
std::string Filled(std::string text, std::string const& name);

/**
 * @brief Writes `files` in `into`/`name` and returns that folder.
 * @throws std::runtime_error when the folder exists and is not empty (nothing is written then) or a file cannot be
 *         written whole (what was written is removed).
 */
std::filesystem::path WriteProjectFiles(std::string const& name, std::filesystem::path const& into,
    std::vector<ProjectFile> const& files);

} // namespace ppokit::tools::detail
