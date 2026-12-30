// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Distributed/worker/code_digest.cpp
 * @brief The programs of a project in one digest.
 */
#include "worker/code_digest.hpp"

#include "host/program_files.hpp"
#include "ppokit/artifacts/sha256.hpp"

namespace ppokit::distributed::worker {

std::string CodeDigest(protocol::Manifest const& manifest, std::filesystem::path const& files)
{
    protocol::Manifest code;
    for (protocol::ManifestFile const& file : manifest.files)
        if (!host::IsData(files / std::filesystem::u8path(file.path), file.executable)) code.files.push_back(file);
    protocol::WireWriter writer;
    protocol::Write(writer, code);
    Bytes const bytes = writer.Take();
    return artifacts::Sha256Hex({reinterpret_cast<char const*>(bytes.data()), bytes.size()});
}

} // namespace ppokit::distributed::worker
