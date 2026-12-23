/**
 * @file include/ppokit/tools/project_build.hpp
 * @brief How a project made by ppokit-new is built: the two commands to run in its folder.
 * @details ppokit-new prints them after "Created", and ppokit-run gives them for a project
 * that is not built yet. They are the commands of each project's README.md ("Build it once").
 */
#pragma once

#include <filesystem>
#include <string>

namespace ppokit::tools {

/** @brief The two commands that build a project, to run in its folder. */
struct BuildCommands final
{
    /** @brief `cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="<prefix>"`. */
    std::string configure;
    /** @brief `cmake --build build --config Release` (`--config` is for Visual Studio; harmless elsewhere). */
    std::string build;
};

/** @brief What stands for the installation folder in a command when it is not known. */
inline constexpr char InstalledPrefixPlaceholder[] = "<where PPOStudio is installed>";

/**
 * @brief The commands that build a project from its own folder.
 * @param prefix Where PPOStudio is installed; empty: InstalledPrefixPlaceholder stands for it.
 */
BuildCommands ProjectBuildCommands(std::filesystem::path const& prefix);

/**
 * @brief Whether `cmakeLists` builds from its own folder: it declares its CMake project, i.e.
 *        has a line that starts with `project(`. A CMakeLists.txt without one (written by
 *        an older ppokit-new) is built through add_subdirectory from the folder above.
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
