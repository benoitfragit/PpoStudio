// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#include "json_files.hpp"
#include "ppokit_run_tools.hpp"

#include <fstream>
#include <stdexcept>

namespace ppokit::tools {

namespace fs = std::filesystem;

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
