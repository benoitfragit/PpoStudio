// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file new/project_build.cpp
 * @brief The lines that build a project made by ppokit-new (ppokit/tools/project_build.hpp).
 */
#include "ppokit/tools/project_build.hpp"

#include <cctype>
#include <cstddef>
#include <fstream>
#include <string_view>
#include <system_error>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace ppokit::tools {

std::string QuotedPath(std::filesystem::path const& path)
{
    std::string const text = path.string();
    if (text.find_first_of("$`\"") == std::string::npos)
    {
        return "\"" + text + "\"";
    }
    // A shell replaces $NAME and `...` between double quotes, not between single ones.
#if defined(_WIN32)
    constexpr char Apostrophe[] = "''";
#else
    constexpr char Apostrophe[] = "'\\''";
#endif
    std::string quoted = "'";
    for (char const character : text)
    {
        if (character == '\'')
        {
            quoted += Apostrophe;
        }
        else
        {
            quoted += character;
        }
    }
    return quoted + "'";
}

std::string PrefixText(std::filesystem::path const& prefix)
{
    return prefix.empty() ? std::string(InstalledPrefixPlaceholder) : prefix.generic_string();
}

std::string LinesForThisInstallation(std::string text)
{
    [[maybe_unused]] auto const replace = [&text](std::string const& from, std::string const& to) {
        for (std::size_t at = 0; (at = text.find(from, at)) != std::string::npos; at += to.size())
        {
            text.replace(at, from.size(), to);
        }
    };
#if defined(PPOKIT_PROJECT_CONFIGURATION)
    replace("-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_BUILD_TYPE=" PPOKIT_PROJECT_CONFIGURATION);
    replace("--config Release", "--config " PPOKIT_PROJECT_CONFIGURATION);
#endif
#if defined(PPOKIT_PROJECT_32_BITS) && defined(_WIN32)
    replace("cmake -S . -B build ", "cmake -S . -B build -A Win32 ");
#elif defined(PPOKIT_PROJECT_32_BITS)
    replace("cmake -S . -B build ", "cmake -S . -B build -DCMAKE_CXX_FLAGS=\"-m32 -msse2 -mfpmath=sse\" ");
#endif
    return text;
}

std::string ProjectBuild::Text(std::string const& indent) const
{
    std::string text;
    for (std::string const& line : lines)
    {
        text += indent + line + "\n";
    }
    return text;
}

ProjectBuild HowToBuild(std::filesystem::path const& folder, std::filesystem::path const& prefix)
{
    ProjectBuild build;
    // "my_game", not "my_game/": the folder has a name, and no quote follows a backslash.
    std::filesystem::path named = folder.lexically_normal();
    if (!named.has_filename() && named.has_parent_path())
    {
        named = named.parent_path();
    }
    std::filesystem::path const lists = named / "CMakeLists.txt";
    std::error_code error;
    if (!std::filesystem::is_regular_file(lists, error))
    {
        return build;
    }
    if (!BuildsAlone(lists))
    {
        std::string const name = named.filename().string();
        build.hint = "Build it from the folder above, with a CMakeLists.txt that has add_subdirectory(" + name
            + "): see \"Build it once\" in its README.md.";
        return build;
    }
    build.lines = {"cd " + QuotedPath(named),
        LinesForThisInstallation("cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=")
            + QuotedPath(PrefixText(prefix)),
        LinesForThisInstallation("cmake --build build --config Release")};
    return build;
}

bool BuildsAlone(std::filesystem::path const& cmakeLists)
{
    constexpr std::string_view Command = "project";
    std::ifstream file(cmakeLists);
    for (std::string line; std::getline(file, line);)
    {
        std::size_t at = line.find_first_not_of(" \t");
        if (at == std::string::npos || line.size() - at <= Command.size())
        {
            continue;
        }
        bool named = true;
        for (std::size_t index = 0; index < Command.size(); ++index)
        {
            named = named && std::tolower(static_cast<unsigned char>(line[at + index])) == Command[index];
        }
        // CMake allows spaces between the name of a command and its parenthesis.
        at = line.find_first_not_of(" \t", at + Command.size());
        if (named && at != std::string::npos && line[at] == '(')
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
