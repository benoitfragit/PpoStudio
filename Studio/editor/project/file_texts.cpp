// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file editor/project/file_texts.cpp
 * @brief What the files of a page hold on disk (ppokit/editor/file_texts.hpp).
 */
#include "ppokit/editor/file_texts.hpp"

#include <fstream>
#include <sstream>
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

} // namespace ppokit::editor
