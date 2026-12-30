// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file PPOKit/engine/ppokit/collection/byte_stream.hpp
 * @brief Numbers to bytes and back, little-endian on every processor, for bytes that come from another computer.
 * @details The reader never goes past the end and never allocates: whoever fills a buffer knows its
 * size from its own networks, not from the bytes. A number that is not finite is refused where
 * it is read, so nothing further has to check it.
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>

namespace ppokit::collection {

static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559, "PPOKit collection: 32-bit IEEE floats");
static_assert(sizeof(double) == 8 && std::numeric_limits<double>::is_iec559, "PPOKit collection: 64-bit IEEE doubles");

namespace detail {

/** @brief The processor stores the low byte first: its numbers are copied as they are. */
inline bool LittleEndian() noexcept
{
    std::uint16_t const one = 1;
    unsigned char first = 0;
    std::memcpy(&first, &one, 1);
    return first == 1;
}

/** @brief Copies `size` bytes in the reverse order. */
inline void CopyReversed(void* destination, void const* source, std::size_t size) noexcept
{
    auto const* const from = static_cast<unsigned char const*>(source);
    auto* const to = static_cast<unsigned char*>(destination);
    for (std::size_t byte = 0; byte < size; ++byte)
    {
        to[byte] = from[size - 1 - byte];
    }
}

/** @brief Copies `count` numbers of `size` bytes between the memory of this processor and little-endian bytes. */
inline void CopyNumbers(void* destination, void const* source, std::size_t count, std::size_t size) noexcept
{
    if (count == 0)
    {
        return; // The buffers may then be null, which memcpy does not take.
    }
    if (LittleEndian())
    {
        std::memcpy(destination, source, count * size);
        return;
    }
    for (std::size_t index = 0; index < count; ++index)
    {
        CopyReversed(static_cast<unsigned char*>(destination) + index * size,
            static_cast<unsigned char const*>(source) + index * size, size);
    }
}

} // namespace detail

/** @brief Appends numbers to a string of bytes, whose storage is kept from one message to the next. */
class ByteWriter final
{
public:
    /** @param out Emptied, then filled. */
    explicit ByteWriter(std::string& out) : out_(out) { out_.clear(); }

    void Reserve(std::size_t size) { out_.reserve(size); }
    std::size_t Size() const noexcept { return out_.size(); }
    char const* Data() const noexcept { return out_.data(); }

    void U8(std::uint8_t value) { out_.push_back(static_cast<char>(value)); }
    void U32(std::uint32_t value) { Numbers(&value, 1); }
    void U64(std::uint64_t value) { Numbers(&value, 1); }
    void F64(double value) { Numbers(&value, 1); }
    void F32(float value) { Numbers(&value, 1); }
    void Floats(float const* values, std::size_t count) { Numbers(values, count); }
    void Words(std::uint32_t const* values, std::size_t count) { Numbers(values, count); }
    void Text(std::string_view text)
    {
        U64(text.size());
        out_.append(text);
    }

private:
    template<typename Number>
    void Numbers(Number const* values, std::size_t count)
    {
        std::size_t const at = out_.size();
        out_.resize(at + count * sizeof(Number));
        detail::CopyNumbers(&out_[at], values, count, sizeof(Number));
    }

    std::string& out_;
};

/** @brief Reads numbers in order. @throws std::runtime_error at the end of the bytes and for a number that is not finite. */
class ByteReader final
{
public:
    ByteReader(void const* data, std::size_t size) noexcept : next_(static_cast<unsigned char const*>(data)), left_(size) {}

    std::size_t Left() const noexcept { return left_; }

    std::uint8_t U8()
    {
        std::uint8_t value = 0;
        Numbers(&value, 1);
        return value;
    }
    std::uint32_t U32()
    {
        std::uint32_t value = 0;
        Numbers(&value, 1);
        return value;
    }
    std::uint64_t U64()
    {
        std::uint64_t value = 0;
        Numbers(&value, 1);
        return value;
    }
    double F64()
    {
        double value = 0.0;
        Numbers(&value, 1);
        constexpr std::uint64_t Exponent = 0x7FF0000000000000ULL;
        std::uint64_t bits = 0;
        std::memcpy(&bits, &value, sizeof bits);
        RequireFinite((bits & Exponent) != Exponent);
        return value;
    }
    float F32()
    {
        float value = 0.F;
        Floats(&value, 1);
        return value;
    }
    void Floats(float* values, std::size_t count)
    {
        Numbers(values, count);
        constexpr std::uint32_t Exponent = 0x7F800000U;
        std::uint32_t special = 0;
        for (std::size_t index = 0; index < count; ++index)
        {
            std::uint32_t bits = 0;
            std::memcpy(&bits, values + index, sizeof bits);
            special |= (bits & Exponent) == Exponent ? 1U : 0U;
        }
        RequireFinite(special == 0);
    }
    void Words(std::uint32_t* values, std::size_t count) { Numbers(values, count); }

    /** @brief The next `size` bytes as they are, valid as long as those that are read. */
    std::string_view Take(std::uint64_t size)
    {
        if (size > left_)
        {
            throw std::runtime_error("cut short");
        }
        auto const count = static_cast<std::size_t>(size);
        std::string_view const taken(reinterpret_cast<char const*>(next_), count);
        next_ += count;
        left_ -= count;
        return taken;
    }
    /** @brief A text as ByteWriter::Text wrote it. */
    std::string_view Text() { return Take(U64()); }

    /** @brief Every byte was read. @throws std::runtime_error when some are left. */
    void RequireEnd() const
    {
        if (left_ != 0)
        {
            throw std::runtime_error(std::to_string(left_) + " bytes too many");
        }
    }

private:
    template<typename Number>
    void Numbers(Number* values, std::size_t count)
    {
        // Compared by division: a product could overflow.
        if (count > left_ / sizeof(Number))
        {
            throw std::runtime_error("cut short");
        }
        detail::CopyNumbers(values, next_, count, sizeof(Number));
        next_ += count * sizeof(Number);
        left_ -= count * sizeof(Number);
    }

    static void RequireFinite(bool finite)
    {
        if (!finite)
        {
            throw std::runtime_error("a number is not finite");
        }
    }

    unsigned char const* next_;
    std::size_t left_;
};

/**
 * @brief A 64-bit digest of `size` bytes, the same on every computer.
 * @details Against accidents, not against a forger (the channel authenticates its messages). Each
 * step is a bijection of the state for a given word and of the word for a given state: two
 * contents of the same size that differ in one word always have different digests.
 */
inline std::uint64_t Digest(void const* data, std::size_t size) noexcept
{
    constexpr std::uint64_t Multiplier = 0x9E3779B97F4A7C15ULL;
    constexpr unsigned Shift = 32U;
    auto const* next = static_cast<unsigned char const*>(data);
    std::uint64_t state = static_cast<std::uint64_t>(size);
    auto const mix = [&state](std::uint64_t word) {
        state = (state ^ word) * Multiplier;
        state ^= state >> Shift;
    };
    std::size_t left = size;
    for (; left >= sizeof(std::uint64_t); left -= sizeof(std::uint64_t), next += sizeof(std::uint64_t))
    {
        std::uint64_t word = 0;
        detail::CopyNumbers(&word, next, 1, sizeof word);
        mix(word);
    }
    if (left != 0)
    {
        unsigned char last[sizeof(std::uint64_t)] = {};
        std::memcpy(last, next, left);
        std::uint64_t word = 0;
        detail::CopyNumbers(&word, last, 1, sizeof word);
        mix(word);
    }
    mix(static_cast<std::uint64_t>(size));
    return state;
}

} // namespace ppokit::collection
