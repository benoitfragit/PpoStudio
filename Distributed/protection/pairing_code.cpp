// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Distributed/protection/pairing_code.cpp
 * @brief Writing and reading the code of a worker.
 */
#include "protection/pairing_code.hpp"

#include <stdexcept>

namespace ppokit::distributed::protection {
namespace {

/** @brief 32 characters that nobody mistakes for another: no 0, 1, I nor O. */
constexpr std::string_view Alphabet = "23456789ABCDEFGHJKLMNPQRSTUVWXYZ";
static_assert(Alphabet.size() == 32, "five bits for each character");

} // namespace

PairingCode::PairingCode(std::array<std::uint8_t, RandomBytes> const& random) noexcept
{
    unsigned bits = 0;
    unsigned held = 0;
    for (std::uint8_t const byte : random)
    {
        bits = (bits << 8U) | byte;
        for (held += 8; held >= 5; held -= 5) text_ += Alphabet[(bits >> (held - 5U)) & 31U];
    }
}

PairingCode PairingCode::Parse(std::string_view typed)
{
    std::string text;
    for (char character : typed)
    {
        if (character == ' ' || character == '-' || character == '\t' || character == '\r' || character == '\n') continue;
        if (character >= 'a' && character <= 'z') character = static_cast<char>(character - 'a' + 'A');
        if (character == '0' || character == 'O' || character == '1' || character == 'I')
            throw std::invalid_argument("a code holds no 0, 1, I nor O: read it again on the other computer");
        if (Alphabet.find(character) == std::string_view::npos)
            throw std::invalid_argument("a code holds letters and digits only, such as K7QM-4TXB-9RWD-2HPC");
        if (text.size() == Characters) throw std::invalid_argument("this code is too long: it has 16 characters");
        text += character;
    }
    if (text.size() != Characters)
        throw std::invalid_argument("this code has " + std::to_string(text.size()) + " characters instead of 16");
    return PairingCode(std::move(text));
}

std::string PairingCode::Shown() const
{
    std::string shown;
    for (std::size_t index = 0; index < text_.size(); ++index)
    {
        if (index != 0 && index % 4 == 0) shown += '-';
        shown += text_[index];
    }
    return shown;
}

} // namespace ppokit::distributed::protection
