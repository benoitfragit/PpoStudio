// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file studio/open_file.cpp
 * @brief ShellExecuteW on Windows, `open` on macOS, `xdg-open` elsewhere.
 */
#include "open_file.hpp"

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <shellapi.h>

#include <cstdint>
#else
#include <spawn.h>
#include <sys/wait.h>

#include <cerrno>
#include <string>

extern char** environ;
#endif

namespace ppokit::studio {

bool OpenWithDefaultProgram(std::filesystem::path const& file)
{
#if defined(_WIN32)
    // Above 32 is success (documentation of ShellExecute).
    constexpr std::intptr_t LastFailure = 32;
    return reinterpret_cast<std::intptr_t>(
               ShellExecuteW(nullptr, L"open", file.c_str(), nullptr, nullptr, SW_SHOWNORMAL))
        > LastFailure;
#else
#if defined(__APPLE__)
    std::string opener = "open";
#else
    std::string opener = "xdg-open";
#endif
    // xdg-open may last as long as the browser it starts: the shell leaves it in the background
    // and exits at once. The path is an argument, never a part of the script.
    std::string shell = "sh";
    std::string option = "-c";
    std::string script = "command -v \"$1\" >/dev/null 2>&1 || exit 1; \"$1\" \"$2\" </dev/null >/dev/null 2>&1 &";
    std::string path = std::filesystem::absolute(file).string();
    char* const arguments[] = {shell.data(), option.data(), script.data(), shell.data(), opener.data(), path.data(), nullptr};
    pid_t child = 0;
    if (posix_spawn(&child, "/bin/sh", nullptr, nullptr, arguments, environ) != 0)
    {
        return false;
    }
    int status = 0;
    while (waitpid(child, &status, 0) < 0)
    {
        if (errno != EINTR)
        {
            return false;
        }
    }
    return WIFEXITED(status) && WEXITSTATUS(status) == 0;
#endif
}

} // namespace ppokit::studio
