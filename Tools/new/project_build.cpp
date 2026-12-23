/**
 * @file new/project_build.cpp
 * @brief The commands that build a project made by ppokit-new (ppokit/tools/project_build.hpp).
 */
#include "ppokit/tools/project_build.hpp"

#include <fstream>
#include <system_error>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace ppokit::tools {

BuildCommands ProjectBuildCommands(std::filesystem::path const& prefix)
{
    // Forward slashes: CMake reads them on every system, and no shell takes them for an escape.
    std::string const where = prefix.empty() ? std::string(InstalledPrefixPlaceholder) : prefix.generic_string();
    return {"cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=\"" + where + "\"",
        "cmake --build build --config Release"};
}

bool BuildsAlone(std::filesystem::path const& cmakeLists)
{
    std::ifstream file(cmakeLists);
    for (std::string line; std::getline(file, line);)
    {
        if (line.rfind("project(", 0) == 0)
        {
            return true;
        }
    }
    return false;
}

std::filesystem::path InstalledPrefixOf(std::filesystem::path const& program)
{
    std::filesystem::path const prefix = program.parent_path().parent_path();
    std::error_code error;
    for (char const* library : {"lib", "lib64"})
    {
        if (!prefix.empty()
            && std::filesystem::is_regular_file(prefix / library / "cmake" / "PPOStudio" / "PPOStudioConfig.cmake", error))
        {
            return prefix;
        }
    }
    return {};
}

std::filesystem::path InstalledPrefix()
{
#if defined(_WIN32)
    std::wstring buffer(32768, L'\0');
    DWORD const length = GetModuleFileNameW(nullptr, buffer.data(), static_cast<DWORD>(buffer.size()));
    if (length == 0 || length >= buffer.size())
    {
        return {};
    }
    buffer.resize(length);
    return InstalledPrefixOf(std::filesystem::path(buffer));
#else
    std::error_code error;
    std::filesystem::path const program = std::filesystem::read_symlink("/proc/self/exe", error);
    return error ? std::filesystem::path() : InstalledPrefixOf(program);
#endif
}

} // namespace ppokit::tools
