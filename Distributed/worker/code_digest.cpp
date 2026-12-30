// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Distributed/worker/code_digest.cpp
 * @brief Telling programs from data.
 */
#include "worker/code_digest.hpp"

#include "ppokit/artifacts/sha256.hpp"

#include <algorithm>
#include <array>
#include <fstream>
#include <string_view>

namespace ppokit::distributed::worker {
namespace {

constexpr std::array<std::string_view, 17> DataEndings{".json", ".jsonl", ".csv", ".tsv", ".txt", ".md", ".ppokit", ".onnx", ".png", ".jpg", ".jpeg", ".bmp",
    ".wav", ".ogg", ".ttf", ".sha256", ".log"};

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

bool IsData(protocol::ManifestFile const& file, std::filesystem::path const& files)
{
    std::string ending = std::filesystem::u8path(file.path).extension().u8string();
    for (char& character : ending)
        if (character >= 'A' && character <= 'Z') character = static_cast<char>(character - 'A' + 'a');
    return !file.executable && std::find(DataEndings.begin(), DataEndings.end(), ending) != DataEndings.end()
        && !StartsAsProgram(files / std::filesystem::u8path(file.path));
}

} // namespace

std::string CodeDigest(protocol::Manifest const& manifest, std::filesystem::path const& files)
{
    protocol::Manifest code;
    for (protocol::ManifestFile const& file : manifest.files)
        if (!IsData(file, files)) code.files.push_back(file);
    protocol::WireWriter writer;
    protocol::Write(writer, code);
    Bytes const bytes = writer.Take();
    return artifacts::Sha256Hex({reinterpret_cast<char const*>(bytes.data()), bytes.size()});
}

} // namespace ppokit::distributed::worker
