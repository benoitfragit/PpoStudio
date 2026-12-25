// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file include/ppokit/tools/project_build.hpp
 * @brief How a project made by ppokit-new is built: the lines to copy into a terminal.
 * @details One answer for the three programs that give it: ppokit-new prints the lines after
 * "Created", ppokit-run gives them for a project that is not built yet, and the studio shows
 * them on the Overview with a Copy button. They are the commands of each project's README.md
 * ("Build it once").
 */
#pragma once

#include <filesystem>
#include <string>
#include <vector>

namespace ppokit::tools {

/** @brief What stands for the installation folder in a command when it is not known. */
inline constexpr char InstalledPrefixPlaceholder[] = "<where PPOStudio is installed>";

/**
 * @brief `path` as a command takes it: always between double quotes, which bash, PowerShell
 *        and cmd all read the same way (a space, a parenthesis, an &); between single quotes
 *        when it holds a `$`, a backquote or a double quote, which a shell would replace.
 */
std::string QuotedPath(std::filesystem::path const& path);

/**
 * @brief `prefix` as the configure line and a project's README.md write it: with forward
 *        slashes, which CMake reads on every system and no shell takes for an escape;
 *        InstalledPrefixPlaceholder when it is empty.
 */
std::string PrefixText(std::filesystem::path const& prefix);

/**
 * @brief `text` with its cmake lines, written for Release and the size of this machine, changed for the PPOStudio
 *        that runs: a download package may be a Debug one or a 32-bit one (cmake/Package.cmake). The same text in
 *        an ordinary build.
 */
std::string LinesForThisInstallation(std::string text);

/** @brief How the project of a folder is built. Nothing is set for a folder without CMakeLists.txt. */
struct ProjectBuild final
{
    /**
     * @brief The lines to copy into a terminal, in order: `cd "<folder>"`,
     *        `cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="<prefix>"` and
     *        `cmake --build build --config Release` (`--config` is for Visual Studio; harmless
     *        elsewhere). Empty when the project is not built from its own folder.
     */
    std::vector<std::string> lines;
    /**
     * @brief Instead of the lines, for a CMakeLists.txt that declares no CMake project (written
     *        by an older ppokit-new): where the project is built from, in one sentence.
     */
    std::string hint;

    /** @brief The lines, one per line, each after `indent`; what a terminal prints or a clipboard receives. */
    std::string Text(std::string const& indent = {}) const;
};

/**
 * @brief How to build the project of `folder`.
 * @param folder The project folder, written as the `cd` line must name it (ppokit-new gives
 *        the folder it was asked for, ppokit-run and the studio the full path).
 * @param prefix Where PPOStudio is installed; empty: InstalledPrefixPlaceholder stands for it.
 */
ProjectBuild HowToBuild(std::filesystem::path const& folder, std::filesystem::path const& prefix);

/**
 * @brief Whether `cmakeLists` builds from its own folder: it declares its CMake project, i.e.
 *        has a line that starts with a call of `project` (`project(`, `project (`,
 *        `PROJECT(`: CMake reads them all). A CMakeLists.txt without one (written by an older
 *        ppokit-new) is built through add_subdirectory from the folder above.
 */
bool BuildsAlone(std::filesystem::path const& cmakeLists);

/**
 * @brief The installation `program` belongs to: `<prefix>/bin/<program>` beside
 *        `<prefix>/lib/cmake/PPOStudio`; empty when it is not installed (a build tree).
 */
std::filesystem::path InstalledPrefixOf(std::filesystem::path const& program);

/** @brief InstalledPrefixOf the running program; empty when it cannot tell. */
std::filesystem::path InstalledPrefix();

} // namespace ppokit::tools
