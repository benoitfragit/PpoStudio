// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Distributed/protocol/manifest.cpp
 * @brief Which files another computer may write here.
 */
#include "protocol/manifest.hpp"

#include <algorithm>
#include <map>

namespace ppokit::distributed::protocol {
namespace {

/** @brief `text` as Windows compares names, for the alphabets that have capitals in its first planes. */
std::string Folded(std::string_view text)
{
    std::string folded;
    for (std::size_t at = 0; at < text.size();)
    {
        std::uint32_t character = 0;
        if (!NextCharacter(text, at, character)) return std::string(text);
        if (character >= 'a' && character <= 'z') character -= 32;
        else if ((character >= 0xE0U && character <= 0xFEU && character != 0xF7U) || (character >= 0x3B1U && character <= 0x3C9U && character != 0x3C2U)
            || (character >= 0x430U && character <= 0x44FU))
            character -= 32;
        else if (character >= 0x450U && character <= 0x45FU) character -= 80;
        // Capitals and small letters follow each other there: é with macron, breve, caron...
        else if ((character >= 0x100U && character <= 0x137U) || (character >= 0x14AU && character <= 0x177U) || (character >= 0x1E00U && character <= 0x1EFFU)
            || (character >= 0x460U && character <= 0x52FU))
            character &= ~1U;
        // One byte for most characters: a list of files may hold a million names of folders.
        if (character >= 0x80U)
            for (unsigned const shift : {16U, 8U, 0U}) folded += static_cast<char>(shift == 16U ? 0x80U | (character >> shift) : (character >> shift) & 0xFFU);
        else folded += static_cast<char>(character);
    }
    return folded;
}

/** @brief CON, NUL, COM1..., that Windows opens as a device whatever follows the first dot. */
bool IsDevice(std::string_view part)
{
    std::string name;
    for (char const character : part.substr(0, part.find('.')))
        name += character >= 'a' && character <= 'z' ? static_cast<char>(character - 32) : character;
    while (!name.empty() && name.back() == ' ') name.pop_back();
    for (std::string_view const device : {"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$", "CLOCK$"})
        if (name == device) return true;
    if (name.compare(0, 3, "COM") != 0 && name.compare(0, 3, "LPT") != 0) return false;
    std::string_view const number = std::string_view(name).substr(3);
    // The digits in superscript count too.
    return (number.size() == 1 && number[0] >= '0' && number[0] <= '9') || number == "\xC2\xB9" || number == "\xC2\xB2" || number == "\xC2\xB3";
}

/** @brief GAMELI~1.DLL: the other name that Windows may give to gamelibrary.dll. */
bool IsShortName(std::string_view part)
{
    std::size_t const dot = part.find('.');
    std::string_view const name = part.substr(0, dot);
    std::size_t const mark = name.rfind('~');
    if (name.size() > 8 || mark == std::string_view::npos || mark == 0 || mark + 1 == name.size() || (dot != std::string_view::npos && part.size() - dot > 4)) return false;
    return std::all_of(name.begin() + static_cast<std::ptrdiff_t>(mark) + 1, name.end(), [](char digit) { return digit >= '0' && digit <= '9'; });
}

std::string PartProblem(std::string_view part)
{
    if (part.empty()) return "has an empty part";
    if (part == "." || part == "..") return "holds '.' or '..'";
    if (part.back() == '.' || part.back() == ' ') return "has a part that ends with a dot or a space";
    if (IsDevice(part)) return "holds a name that Windows reserves";
    if (IsShortName(part)) return "holds a name such as NAME~1, which is another file for Windows";
    return {};
}

} // namespace

std::string PathProblem(std::string_view path)
{
    if (path.empty()) return "is empty";
    if (path.size() > MaximumPath) return "is longer than " + std::to_string(MaximumPath) + " bytes";
    for (std::size_t at = 0; at < path.size();)
    {
        std::uint32_t character = 0;
        if (!NextCharacter(path, at, character)) return "is not UTF-8";
        if (character < 0x20U || character == 0x7FU) return "holds a control character";
        if (character < 0x80U && std::string_view("\\:*?\"<>|").find(static_cast<char>(character)) != std::string_view::npos)
            return std::string("holds the character ") + static_cast<char>(character) + ", which is not allowed in a file name everywhere";
    }
    if (static_cast<std::size_t>(std::count(path.begin(), path.end(), '/')) > MaximumDepth) return "is in more than " + std::to_string(MaximumDepth) + " folders";
    for (std::size_t start = 0;;)
    {
        std::size_t const end = path.find('/', start);
        std::string problem = PartProblem(path.substr(start, end == std::string_view::npos ? end : end - start));
        if (!problem.empty()) return problem;
        if (end == std::string_view::npos) return {};
        start = end + 1;
    }
}

void CheckManifest(Manifest const& manifest, ManifestLimits const& limits)
{
    if (manifest.files.empty()) throw ManifestRefused("the project holds no file");
    if (manifest.files.size() > limits.files)
        throw ManifestRefused("the project holds " + std::to_string(manifest.files.size()) + " files: " + std::to_string(limits.files) + " at most");
    std::uint64_t left = limits.totalBytes;
    // Each file and each folder on the way to it, by its folded path: how it is written, and whether it is a folder.
    std::map<std::string, std::pair<std::string_view, bool>> names;
    for (std::size_t index = 0; index < manifest.files.size(); ++index)
    {
        ManifestFile const& file = manifest.files[index];
        std::string const shown = "the file '" + Shown(file.path) + "'";
        if (std::string const problem = PathProblem(file.path); !problem.empty()) throw ManifestRefused("the path of " + shown + " " + problem);
        if (index != 0 && !(manifest.files[index - 1].path < file.path)) throw ManifestRefused(shown + " is not at its place in the list");
        if (file.size > limits.fileBytes) throw ManifestRefused(shown + " is larger than " + std::to_string(limits.fileBytes >> 20U) + " MiB");
        if (file.size > left) throw ManifestRefused("the project is larger than " + std::to_string(limits.totalBytes >> 20U) + " MiB");
        left -= file.size;
        std::string_view const path = file.path;
        for (std::size_t end = path.find('/');; end = path.find('/', end + 1))
        {
            std::string_view const written = path.substr(0, end);
            bool const folder = end != std::string_view::npos;
            auto const [known, added] = names.emplace(Folded(written), std::make_pair(written, folder));
            if (!added && (!folder || !known->second.second || known->second.first != written))
                throw ManifestRefused(shown + " and '" + Shown(known->second.first) + "' have the same name for Windows");
            if (!folder) break;
        }
    }
}

void Write(WireWriter& writer, Manifest const& manifest)
{
    writer.Number(static_cast<std::uint32_t>(manifest.files.size()));
    for (ManifestFile const& file : manifest.files)
        writer.Text(file.path).Number(file.size).Raw(file.digest).Number(static_cast<std::uint8_t>(file.executable));
}

Manifest ReadManifest(WireReader& reader)
{
    Manifest manifest;
    std::size_t const count = reader.Number<std::uint32_t>();
    // The shortest file takes 44 bytes: a count that the message cannot hold asks for no memory.
    if (count > reader.Left() / 44) throw MalformedMessage("a list of files of the other computer is cut");
    manifest.files.reserve(count);
    for (std::size_t index = 0; index < count; ++index)
    {
        ManifestFile file;
        file.path = reader.Text(MaximumPath);
        file.size = reader.Number<std::uint64_t>();
        file.digest = reader.Raw<32>();
        file.executable = reader.Flag();
        manifest.files.push_back(std::move(file));
    }
    return manifest;
}

} // namespace ppokit::distributed::protocol
