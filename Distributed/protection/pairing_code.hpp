// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Distributed/protection/pairing_code.hpp
 * @brief The code a worker shows and a person types once: 16 characters, 80 random bits.
 */
#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <string_view>

namespace ppokit::distributed::protection {

/** @brief A sound code. It is a secret: it never goes on the network nor in a message. */
class PairingCode final
{
public:
    static constexpr std::size_t Characters = 16;
    static constexpr std::size_t RandomBytes = 10;

    /** @brief The code that spells 80 bits, five for each character. */
    explicit PairingCode(std::array<std::uint8_t, RandomBytes> const& random) noexcept;

    /**
     * @brief Reads what a person typed: capitals or not, with or without spaces and dashes.
     * @throws std::invalid_argument in words for that person: too short, too long, or a character no code holds.
     */
    static PairingCode Parse(std::string_view typed);

    /** @brief The 16 characters, without a dash: the shared key. */
    std::string const& Text() const noexcept { return text_; }
    /** @brief As it is shown: K7QM-4TXB-9RWD-2HPC. */
    std::string Shown() const;

    bool operator==(PairingCode const& other) const noexcept { return text_ == other.text_; }
    bool operator!=(PairingCode const& other) const noexcept { return !(*this == other); }

private:
    explicit PairingCode(std::string text) noexcept : text_(std::move(text)) {}

    std::string text_;
};

} // namespace ppokit::distributed::protection
