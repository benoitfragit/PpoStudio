// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file ppokit/environment/media.hpp
 * @brief Decoded images, stacks of frames and UTF-8 as flat observation groups.
 * @details Write floats into a native observation or doubles into a buffer for signals::Writer::Vector.
 * Input and output buffers must be disjoint. All sizes are checked before changing the output.
 */
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <vector>

namespace ppokit::media {

/** @brief Borrowed, top row first, pixels left to right. Channels are grey (1) or interleaved RGB (3). */
struct ImageView final
{
    std::uint8_t const* data = nullptr;
    std::size_t bytes = 0;
    std::size_t width = 0;
    std::size_t height = 0;
    std::size_t channels = 1;
    /** @brief Bytes between row starts. Zero means tightly packed. */
    std::size_t rowStride = 0;
};

namespace detail {

inline std::size_t Product(std::size_t a, std::size_t b)
{
    if (a == 0 || b == 0 || a > (std::numeric_limits<std::size_t>::max)() / b)
        throw std::invalid_argument("media: zero or overflowing dimension");
    return a * b;
}

inline std::size_t RowSize(std::size_t width, std::size_t channels)
{
    if (channels != 1 && channels != 3) throw std::invalid_argument("media: expected grey or RGB pixels");
    return Product(width, channels);
}

template<typename Value>
void CheckOutput(Value* out, std::size_t count)
{
    static_assert(std::is_same_v<Value, float> || std::is_same_v<Value, double>);
    if (!out || count == 0 || count > (std::numeric_limits<std::size_t>::max)() / sizeof(Value))
        throw std::invalid_argument("media: missing output or invalid buffer size");
}

/** @brief The last row need not be padded. Check its end without overflowing the offset. */
inline void CheckImage(ImageView& image, std::size_t count)
{
    std::size_t const row = RowSize(image.width, image.channels);
    if (Product(row, image.height) != count) throw std::invalid_argument("media: wrong image size");
    if (image.rowStride == 0) image.rowStride = row;
    if (!image.data || image.rowStride < row || image.bytes < row || image.height - 1 > (image.bytes - row) / image.rowStride)
        throw std::invalid_argument("media: missing pixels or invalid row stride");
}

template<typename Value>
void WritePlanes(ImageView image, Value* out)
{
    static_assert(std::is_same_v<Value, float> || std::is_same_v<Value, double>);
    for (std::size_t channel = 0; channel < image.channels; ++channel)
        for (std::size_t y = 0; y < image.height; ++y)
        {
            auto const* row = image.data + y * image.rowStride;
            for (std::size_t x = 0; x < image.width; ++x)
                *out++ = static_cast<Value>(row[x * image.channels + channel]) / Value{255};
        }
}

} // namespace detail

/** @brief Write exactly channels × height × width values, one plane per channel, scaled to [0,1]. */
template<typename Value>
void WriteImage(ImageView image, Value* out, std::size_t count)
{
    detail::CheckOutput(out, count);
    detail::CheckImage(image, count);
    detail::WritePlanes(image, out);
}

/**
 * @brief One stack per environment. Reset at every episode start, Push once per new frame.
 * @details The first frame fills the entire history. No allocation on Reset or Push.
 * Values are oldest first, then channel, row and column. A conv2d reads frames × channels planes.
 */
template<typename Value>
class FrameStack final
{
public:
    FrameStack(std::size_t frames, std::size_t width, std::size_t height, std::size_t channels = 1)
        : width_(width), height_(height), channels_(channels), frame_(detail::Product(detail::RowSize(width, channels), height)),
          values_(detail::Product(frames, frame_))
    {
    }

    void Reset(ImageView image)
    {
        Check(image);
        detail::WritePlanes(image, values_.data());
        for (std::size_t offset = frame_; offset < values_.size(); offset += frame_)
            std::copy_n(values_.data(), frame_, values_.data() + offset);
        ready_ = true;
    }

    void Push(ImageView image)
    {
        if (!ready_) throw std::invalid_argument("media: reset the frame stack before pushing");
        Check(image);
        auto* const first = values_.data();
        auto* const end = first + values_.size();
        std::copy(first + frame_, end, first);
        detail::WritePlanes(image, end - frame_);
    }

    std::vector<Value> const& Values() const noexcept { return values_; }

private:
    void Check(ImageView& image) const
    {
        if (values_.empty() || image.width != width_ || image.height != height_ || image.channels != channels_)
            throw std::invalid_argument("media: frame shape differs from the stack");
        detail::CheckImage(image, frame_);
    }

    std::size_t width_, height_, channels_, frame_;
    std::vector<Value> values_;
    bool ready_ = false;
};

/** @brief Embedding categories. Zero fills unused positions and is learned like every other category. */
inline constexpr std::size_t TextCategories = 257;

/**
 * @brief Encode each UTF-8 byte as its unsigned value plus one, then fill with zeros. Use no normalization.
 * @return Number of bytes kept. Truncation ends at a code point boundary.
 * @throws std::invalid_argument for malformed UTF-8 anywhere in the input, even beyond the retained prefix.
 */
template<typename Value>
std::size_t WriteText(std::string_view text, Value* out, std::size_t count)
{
    detail::CheckOutput(out, count);
    auto const byte = [&](std::size_t index) { return static_cast<unsigned char>(text[index]); };
    std::size_t kept = 0;
    for (std::size_t i = 0; i < text.size();)
    {
        auto const lead = byte(i);
        std::size_t const length = lead < 0x80 ? 1 : lead < 0xE0 ? 2 : lead < 0xF0 ? 3 : 4;
        if ((lead >= 0x80 && lead < 0xC2) || lead > 0xF4 || length > text.size() - i)
            throw std::invalid_argument("media: invalid UTF-8 lead byte or incomplete character");
        for (std::size_t j = 1; j < length; ++j)
        {
            auto const next = byte(i + j);
            // Reject overlong forms, surrogate code points and values above U+10FFFF.
            bool const forbidden = j == 1 && ((lead == 0xE0 && next < 0xA0) || (lead == 0xED && next >= 0xA0)
                || (lead == 0xF0 && next < 0x90) || (lead == 0xF4 && next > 0x8F));
            if (next < 0x80 || next > 0xBF || forbidden)
                throw std::invalid_argument("media: invalid UTF-8 continuation");
        }
        i += length;
        if (i <= count) kept = i;
    }
    for (std::size_t i = 0; i < kept; ++i) out[i] = static_cast<Value>(byte(i) + 1);
    std::fill(out + kept, out + count, Value{0});
    return kept;
}

} // namespace ppokit::media
