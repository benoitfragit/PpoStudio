// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Distributed/host/program_files.cpp
 * @brief The names of data files, and how programs begin.
 */
#include "host/program_files.hpp"

#include <algorithm>
#include <array>
#include <fstream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace ppokit::distributed::host {
namespace {

constexpr std::array<std::string_view, 18> DataEndings{".json", ".jsonl", ".csv", ".tsv", ".txt", ".md", ".ppokit", ".onnx", ".png", ".jpg", ".jpeg", ".bmp",
    ".wav", ".ogg", ".ttf", ".sha256", ".log", ".lock"};

/** @brief How the libraries and the programs of Linux, Windows and macOS begin. */
bool StartsAsProgram(std::filesystem::path const& file)
{
    std::ifstream stream(file, std::ios::binary);
    if (!stream) throw std::runtime_error("cannot read " + file.u8string());
    std::array<char, 4> head{};
    stream.read(head.data(), head.size());
    std::string_view const begin(head.data(), static_cast<std::size_t>(stream.gcount()));
    auto const starts = [&](std::string_view with) { return begin.substr(0, with.size()) == with; };
    return starts("\x7f" "ELF") || starts("MZ") || starts("#!") || starts("\xcf\xfa\xed\xfe") || starts("\xce\xfa\xed\xfe") || starts("\xca\xfe\xba\xbe");
}

} // namespace

bool IsData(std::filesystem::path const& file, bool executable)
{
    std::string ending = file.extension().u8string();
    for (char& character : ending)
        if (character >= 'A' && character <= 'Z') character = static_cast<char>(character - 'A' + 'a');
    return !executable && std::find(DataEndings.begin(), DataEndings.end(), ending) != DataEndings.end() && !StartsAsProgram(file);
}

} // namespace ppokit::distributed::host
