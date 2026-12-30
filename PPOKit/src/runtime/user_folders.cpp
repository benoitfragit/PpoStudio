// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file src/runtime/user_folders.cpp
 * @brief The folder of the user, and files nobody else reads.
 */
#include "ppokit/runtime/user_folders.hpp"

#include "ppokit/artifacts/atomic_file.hpp"

#include <cstdlib>

namespace ppokit::runtime {

namespace fs = std::filesystem;

fs::path UserConfigurationFolder()
{
#if defined(_WIN32)
    wchar_t const* const appData = _wgetenv(L"APPDATA");
    return (appData != nullptr ? fs::path(appData) : fs::path(".")) / "PPOKit";
#else
    char const* const config = std::getenv("XDG_CONFIG_HOME");
    char const* const home = std::getenv("HOME");
    fs::path base = ".";
    if (config != nullptr && config[0] != '\0') base = config;
    else if (home != nullptr) base = fs::path(home) / ".config";
    return base / "ppokit";
#endif
}

void CreatePrivateFolder(fs::path const& folder)
{
    fs::create_directories(folder);
#if !defined(_WIN32)
    fs::permissions(folder, fs::perms::owner_all, fs::perm_options::replace);
#endif
}

void WritePrivateFile(fs::path const& file, std::string const& text)
{
    // The folder is closed first: the file is never readable, not even while it is written.
    CreatePrivateFolder(file.parent_path());
    artifacts::AtomicWriteOptions options = artifacts::AtomicWriteOptions::Binary();
    options.backupPolicy = artifacts::BackupPolicy::LeaveBackupAlone;
    artifacts::WriteFileAtomically(file, [&text](std::ostream& stream) { stream << text; }, options, "PPOStudio settings");
#if !defined(_WIN32)
    fs::permissions(file, fs::perms::owner_read | fs::perms::owner_write, fs::perm_options::replace);
#endif
}

} // namespace ppokit::runtime
