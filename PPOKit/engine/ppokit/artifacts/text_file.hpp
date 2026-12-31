// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Reading a whole text file that must be there. The files are written by ppokit/artifacts/atomic_file.hpp.
 */
#pragma once

#include <filesystem>
#include <fstream>
#include <ios>
#include <iterator>
#include <stdexcept>
#include <string>

namespace ppokit::artifacts {

/**
 * @brief The content of `file`, byte for byte: Windows converts no end of line.
 * @throws std::runtime_error naming a file that cannot be read, which never passes for an empty one.
 */
inline std::string ReadTextFile(std::filesystem::path const& file)
{
    std::ifstream in(file, std::ios::binary);
    in.peek(); // Linux opens a folder: only its first read fails.
    if (!in) throw std::runtime_error("cannot read " + file.u8string());
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

} // namespace ppokit::artifacts
