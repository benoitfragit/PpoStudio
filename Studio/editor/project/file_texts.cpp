// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file editor/project/file_texts.cpp
 * @brief What the files of a page hold on disk (ppokit/editor/file_texts.hpp).
 */
#include "ppokit/editor/file_texts.hpp"

#include "ppokit/artifacts/atomic_file.hpp"

#include <nlohmann/json.hpp>

#include <fstream>
#include <sstream>
#include <stdexcept>
#include <system_error>

namespace ppokit::editor {

FileTexts TextsOnDisk(std::vector<std::filesystem::path> const& files)
{
    FileTexts texts;
    for (std::filesystem::path const& file : files)
    {
        std::ifstream in(file, std::ios::binary);
        if (!in)
        {
            continue;
        }
        std::ostringstream text;
        text << in.rdbuf();
        texts[file] = text.str();
    }
    return texts;
}

FileTexts JsonTextsOf(std::filesystem::path const& folder)
{
    std::vector<std::filesystem::path> files;
    std::error_code error;
    for (std::filesystem::directory_iterator entry(folder, error), end; !error && entry != end; entry.increment(error))
    {
        std::error_code ignored;
        if (entry->path().extension() == ".json" && entry->is_regular_file(ignored))
        {
            files.push_back(entry->path());
        }
    }
    return TextsOnDisk(files);
}

void NameInProject(std::filesystem::path const& manifest, std::string const& key, std::string const& value)
{
    using Json = nlohmann::ordered_json;
    FileTexts const texts = TextsOnDisk({manifest});
    if (texts.empty()) throw std::runtime_error(manifest.filename().string() + " cannot be read");
    std::string const& text = texts.begin()->second;
    Json project = Json::parse(text, nullptr, false);
    if (!project.is_object()) throw std::runtime_error(manifest.filename().string() + " is not a JSON object");
    if (project.contains(key)) return;
    project[key] = value;
    // One line more before the last brace; the whole file is written again only if that does not read as it should.
    std::size_t const brace = text.rfind('}');
    std::size_t const last = text.find_last_not_of(" \t\r\n", brace - 1);
    std::string const line = std::string(text.find("\r\n") != std::string::npos ? "\r\n" : "\n");
    std::string written = text.substr(0, last + 1) + "," + line + "  " + Json(key).dump() + ": " + Json(value).dump() + line + text.substr(brace);
    if (Json::parse(written, nullptr, false) != project) written = project.dump(2) + "\n";
    artifacts::WriteFileAtomically(manifest, [&written](std::ostream& out) { out << written; }, artifacts::AtomicWriteOptions::Binary(),
        "PPOKit studio project");
}

} // namespace ppokit::editor
