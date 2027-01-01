// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace plates {
inline constexpr std::size_t Width = 320, Height = 104, Pixels = Width * Height, Digits = 7;
// A float represents three bytes exactly. This keeps the viewer's frame below 60,000 bytes.
inline constexpr std::size_t Packed = (Pixels + 2) / 3;

struct Sample
{
    std::array<std::uint8_t, Pixels> pixels{};
    std::array<std::uint8_t, Digits> labels{};
};
} // namespace plates
