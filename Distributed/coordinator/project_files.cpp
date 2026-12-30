// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Distributed/coordinator/project_files.cpp
 * @brief Listing a project before it is sent.
 */
#include "coordinator/project_files.hpp"

#include "ppokit/artifacts/sha256.hpp"

#include <algorithm>

namespace ppokit::distributed::coordinator {

namespace fs = std::filesystem;

protocol::Manifest ListFiles(fs::path const& folder)
{
    protocol::Manifest manifest;
    for (fs::directory_entry const& entry : fs::recursive_directory_iterator(folder))
    {
        std::string const path = entry.path().lexically_relative(folder).generic_u8string();
        if (entry.is_directory() && !entry.is_symlink()) continue;
        if (!entry.is_regular_file()) throw protocol::ManifestRefused("'" + path + "' is neither a file nor a folder: it cannot be sent to another computer");
        protocol::ManifestFile file;
        file.path = path;
        file.size = entry.file_size();
        protocol::FromHex(artifacts::Sha256OfFile(entry.path()), file.digest);
#if !defined(_WIN32)
        file.executable = (entry.status().permissions() & fs::perms::owner_exec) != fs::perms::none;
#endif
        manifest.files.push_back(std::move(file));
    }
    std::sort(manifest.files.begin(), manifest.files.end(), [](auto const& a, auto const& b) { return a.path < b.path; });
    protocol::CheckManifest(manifest, {});
    return manifest;
}

} // namespace ppokit::distributed::coordinator
