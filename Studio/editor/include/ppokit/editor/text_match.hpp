// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Whether a text starts with another one, or contains it.
 */
#pragma once

#include <algorithm>
#include <cctype>
#include <string_view>

namespace ppokit::editor {

/** @brief Whether `text` starts with `start`. */
inline bool StartsWith(std::string_view text, std::string_view start) noexcept
{
    return text.substr(0, start.size()) == start;
}

/** @brief Whether `text` contains `part`, whatever the case of the letters. */
inline bool ContainsIgnoringCase(std::string_view text, std::string_view part) noexcept
{
    auto const sameLetter = [](char first, char second) {
        return std::tolower(static_cast<unsigned char>(first)) == std::tolower(static_cast<unsigned char>(second));
    };
    return std::search(text.begin(), text.end(), part.begin(), part.end(), sameLetter) != text.end();
}

} // namespace ppokit::editor
