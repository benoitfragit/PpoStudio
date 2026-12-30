// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Distributed/include/ppokit/distributed/bytes.hpp
 * @brief The bytes of a message between two programs.
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>

namespace ppokit::distributed {

using Bytes = std::vector<std::uint8_t>;

/** @brief The longest message a program may send or receive: checked before any memory is asked for. */
inline constexpr std::size_t MaximumProgramMessage = std::size_t{256} << 20U;

/** @brief Whether a text is UTF-8, as JSON files must be. */
inline bool IsUtf8(std::string_view text) noexcept
{
    for (std::size_t at = 0; at < text.size();)
    {
        auto const byte = [&](std::size_t index) { return static_cast<std::uint32_t>(static_cast<unsigned char>(text[index])); };
        std::uint32_t const first = byte(at);
        std::size_t const size = first < 0x80U ? 1 : (first & 0xE0U) == 0xC0U ? 2 : (first & 0xF0U) == 0xE0U ? 3 : (first & 0xF8U) == 0xF0U ? 4 : 0;
        if (size == 0 || size > text.size() - at) return false;
        std::uint32_t character = size == 1 ? first : first & (0x7FU >> size);
        for (std::size_t index = 1; index < size; ++index)
        {
            if ((byte(at + index) & 0xC0U) != 0x80U) return false;
            character = (character << 6U) | (byte(at + index) & 0x3FU);
        }
        bool const tooLong = (size == 2 && character < 0x80U) || (size == 3 && character < 0x800U) || (size == 4 && character < 0x10000U);
        if (tooLong || character > 0x10FFFFU || (character >= 0xD800U && character < 0xE000U)) return false;
        at += size;
    }
    return true;
}

} // namespace ppokit::distributed
