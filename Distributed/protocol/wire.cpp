// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Distributed/protocol/wire.cpp
 * @brief Texts of another computer.
 */
#include "protocol/wire.hpp"

namespace ppokit::distributed::protocol {

bool NextCharacter(std::string_view text, std::size_t& at, std::uint32_t& character) noexcept
{
    auto const byte = [&](std::size_t index) { return static_cast<std::uint32_t>(static_cast<unsigned char>(text[index])); };
    if (at >= text.size()) return false;
    std::uint32_t const first = byte(at);
    std::size_t const size = first < 0x80U ? 1 : first >= 0xC2U && first < 0xE0U ? 2 : (first & 0xF0U) == 0xE0U ? 3 : first >= 0xF0U && first < 0xF5U ? 4 : 0;
    if (size == 0 || size > text.size() - at) return false;
    std::uint32_t value = size == 1 ? first : first & (0x7FU >> size);
    for (std::size_t index = 1; index < size; ++index)
    {
        if ((byte(at + index) & 0xC0U) != 0x80U) return false;
        value = (value << 6U) | (byte(at + index) & 0x3FU);
    }
    bool const tooLong = (size == 3 && value < 0x800U) || (size == 4 && value < 0x10000U);
    if (tooLong || value > 0x10FFFFU || (value >= 0xD800U && value < 0xE000U)) return false;
    at += size;
    character = value;
    return true;
}

std::string Shown(std::string_view text, std::size_t most)
{
    std::string shown;
    for (std::size_t at = 0; at < text.size();)
    {
        std::size_t const start = at;
        std::uint32_t character = 0;
        bool const sound = NextCharacter(text, at, character);
        bool const control = character < 0x20U || (character >= 0x7FU && character < 0xA0U) || character == 0x2028U || character == 0x2029U;
        bool const direction = character == 0x061CU || character == 0x200EU || character == 0x200FU || (character >= 0x202AU && character <= 0x202EU)
            || (character >= 0x2066U && character <= 0x2069U);
        // Spaces without a width and the like: two names that look the same would not be.
        bool const unseen = character == 0xADU || (character >= 0x200BU && character <= 0x200DU) || (character >= 0x2060U && character <= 0x2064U)
            || character == 0xFEFFU || (character >= 0xE0000U && character <= 0xE007FU);
        if (!sound) at = start + 1;
        std::string_view const written = sound && !control && !direction && !unseen ? text.substr(start, at - start) : std::string_view("?");
        if (shown.size() + written.size() > most) break;
        shown += written;
    }
    return shown;
}

std::string Hex(std::uint8_t const* bytes, std::size_t size)
{
    constexpr char Digits[] = "0123456789abcdef";
    std::string text;
    text.reserve(2 * size);
    for (std::size_t index = 0; index < size; ++index)
    {
        text += Digits[bytes[index] >> 4U];
        text += Digits[bytes[index] & 15U];
    }
    return text;
}

bool FromHex(std::string_view text, std::uint8_t* bytes, std::size_t size) noexcept
{
    if (text.size() != 2 * size) return false;
    for (std::size_t index = 0; index < text.size(); ++index)
    {
        char const digit = text[index];
        int const value = digit >= '0' && digit <= '9' ? digit - '0' : digit >= 'a' && digit <= 'f' ? digit - 'a' + 10 : -1;
        if (value < 0) return false;
        bytes[index / 2] = static_cast<std::uint8_t>(index % 2 == 0 ? value << 4 : bytes[index / 2] | value);
    }
    return true;
}

} // namespace ppokit::distributed::protocol
