// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Distributed/protocol/wire.hpp
 * @brief Numbers and texts in the bytes of a message: least significant byte first, on every computer.
 * @details What is read comes from another computer: a WireReader never reads past the end, and each length is compared
 * with what is left before any memory is asked for.
 */
#pragma once

#include "ppokit/distributed/bytes.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>

namespace ppokit::distributed::protocol {

/** @brief Bytes that are not a message of this protocol. */
class MalformedMessage final : public std::runtime_error
{
public:
    using std::runtime_error::runtime_error;
};

class WireWriter final
{
public:
    template<typename Unsigned>
    WireWriter& Number(Unsigned value)
    {
        static_assert(std::is_unsigned_v<Unsigned>, "a number of the protocol is unsigned");
        for (std::size_t byte = 0; byte < sizeof value; ++byte) bytes_.push_back(static_cast<std::uint8_t>(static_cast<std::uint64_t>(value) >> (8 * byte)));
        return *this;
    }

    WireWriter& Raw(std::uint8_t const* bytes, std::size_t size)
    {
        bytes_.insert(bytes_.end(), bytes, bytes + size);
        return *this;
    }

    template<std::size_t Size>
    WireWriter& Raw(std::array<std::uint8_t, Size> const& bytes) { return Raw(bytes.data(), Size); }

    /** @brief Its length on two bytes, then the text, cut at `most` bytes between two characters of UTF-8. */
    WireWriter& Text(std::string_view text, std::size_t most = 65535)
    {
        std::size_t size = std::min(text.size(), std::min<std::size_t>(most, 65535));
        if (size < text.size())
            while (size > 0 && (static_cast<unsigned char>(text[size]) & 0xC0U) == 0x80U) --size;
        Number(static_cast<std::uint16_t>(size));
        return Raw(reinterpret_cast<std::uint8_t const*>(text.data()), size);
    }

    Bytes Take() { return std::move(bytes_); }

private:
    Bytes bytes_;
};

class WireReader final
{
public:
    WireReader(std::uint8_t const* bytes, std::size_t size) noexcept : next_(bytes), left_(size) {}
    explicit WireReader(Bytes const& bytes) noexcept : WireReader(bytes.data(), bytes.size()) {}

    template<typename Unsigned>
    Unsigned Number()
    {
        static_assert(std::is_unsigned_v<Unsigned>, "a number of the protocol is unsigned");
        std::uint8_t const* const bytes = Raw(sizeof(Unsigned));
        std::uint64_t value = 0;
        for (std::size_t byte = 0; byte < sizeof(Unsigned); ++byte) value |= static_cast<std::uint64_t>(bytes[byte]) << (8 * byte);
        return static_cast<Unsigned>(value);
    }

    std::uint8_t const* Raw(std::size_t size)
    {
        if (size > left_) throw MalformedMessage("a message of the other computer is cut");
        std::uint8_t const* const bytes = next_;
        next_ += size;
        left_ -= size;
        return bytes;
    }

    template<std::size_t Size>
    std::array<std::uint8_t, Size> Raw()
    {
        std::array<std::uint8_t, Size> bytes;
        std::memcpy(bytes.data(), Raw(Size), Size);
        return bytes;
    }

    std::string Text(std::size_t most = 65535)
    {
        std::size_t const size = Number<std::uint16_t>();
        if (size > most) throw MalformedMessage("a text of the other computer is too long");
        return {reinterpret_cast<char const*>(Raw(size)), size};
    }

    bool Flag()
    {
        std::uint8_t const value = Number<std::uint8_t>();
        if (value > 1) throw MalformedMessage("a message of the other computer holds neither yes nor no");
        return value == 1;
    }

    std::size_t Left() const noexcept { return left_; }

    /** @brief Nothing may follow a message. */
    void End() const
    {
        if (left_ != 0) throw MalformedMessage("a message of the other computer is too long");
    }

private:
    std::uint8_t const* next_;
    std::size_t left_;
};

/**
 * @brief A text of another computer, fit to be shown: sound UTF-8, one line, no control character, no mark that reverses
 * the direction of what follows, no character that nobody sees, at most `most` bytes. What is not is replaced by '?'.
 */
std::string Shown(std::string_view text, std::size_t most = 100);

/** @brief The next character of sound UTF-8 at `at`, which moves after it; nothing otherwise. */
bool NextCharacter(std::string_view text, std::size_t& at, std::uint32_t& character) noexcept;

/** @brief Lowercase hexadecimal. */
std::string Hex(std::uint8_t const* bytes, std::size_t size);
template<std::size_t Size>
std::string Hex(std::array<std::uint8_t, Size> const& bytes) { return Hex(bytes.data(), Size); }

/** @return False unless `text` is exactly the lowercase hexadecimal of `size` bytes. */
bool FromHex(std::string_view text, std::uint8_t* bytes, std::size_t size) noexcept;
template<std::size_t Size>
bool FromHex(std::string_view text, std::array<std::uint8_t, Size>& bytes) noexcept { return FromHex(text, bytes.data(), Size); }

} // namespace ppokit::distributed::protocol
