// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#include "json_files.hpp"

#include "ppokit/artifacts/atomic_file.hpp"

#include <fstream>
#include <stdexcept>

namespace ppokit::tools {

namespace fs = std::filesystem;

void WriteText(std::filesystem::path const& path, std::string const& text, char const* what)
{
    // Binary: the bytes are the file. A `.bak` beside an exported header or a report is the user's.
    artifacts::AtomicWriteOptions options = artifacts::AtomicWriteOptions::Binary();
    options.backupPolicy = artifacts::BackupPolicy::LeaveBackupAlone;
    artifacts::WriteFileAtomically(path, [&text](std::ostream& out) { out << text; }, options, what);
}

Json ReadJson(fs::path const& path)
{
    std::ifstream in(path, std::ios::binary);
    if (!in)
    {
        throw std::runtime_error("cannot read " + path.string());
    }
    try
    {
        return Json::parse(in);
    }
    catch (Json::parse_error const& error)
    {
        throw std::runtime_error(path.string() + ": " + error.what());
    }
}

void WriteJson(fs::path const& path, Json const& value, char const* what)
{
    WriteText(path, value.dump(2) + "\n", what);
}

} // namespace ppokit::tools
