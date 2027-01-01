// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Offline practice plates. Each letter and digit is drawn directly into the camera image.
#pragma once

#include "plates.hpp"

#include <algorithm>
#include <cassert>
#include <cstdlib>
#include <initializer_list>
#include <iterator>
#include <random>

namespace plates {
namespace synthetic {

struct Point
{
    int x, y;
};

// Original pen paths on an 8 by 8 grid, with an overhang for Q. Lift starts a new stroke.
inline constexpr Point Lift{-1, -1};
inline constexpr std::initializer_list<Point> Paths[] = {
    /* A */ {{0, 8}, {4, 0}, {8, 8}, Lift, {1, 6}, {7, 6}},
    /* B */ {{0, 0}, {0, 8}, {6, 8}, {8, 7}, {8, 5}, {6, 4}, {0, 4}, Lift, {0, 0}, {6, 0}, {8, 1}, {8, 3}, {6, 4}},
    /* C */ {{8, 1}, {6, 0}, {2, 0}, {0, 1}, {0, 7}, {2, 8}, {6, 8}, {8, 7}},
    /* D */ {{0, 0}, {0, 8}, {5, 8}, {8, 6}, {8, 2}, {5, 0}, {0, 0}},
    /* E */ {{8, 0}, {0, 0}, {0, 8}, {8, 8}, Lift, {0, 4}, {6, 4}},
    /* F */ {{8, 0}, {0, 0}, {0, 8}, Lift, {0, 4}, {6, 4}},
    /* G */ {{8, 1}, {6, 0}, {2, 0}, {0, 1}, {0, 7}, {2, 8}, {6, 8}, {8, 7}, {8, 4}, {5, 4}},
    /* H */ {{0, 0}, {0, 8}, Lift, {8, 0}, {8, 8}, Lift, {0, 4}, {8, 4}},
    /* I */ {{2, 0}, {6, 0}, Lift, {4, 0}, {4, 8}, Lift, {2, 8}, {6, 8}},
    /* J */ {{0, 6}, {0, 7}, {2, 8}, {6, 8}, {8, 7}, {8, 0}},
    /* K */ {{0, 0}, {0, 8}, Lift, {8, 0}, {0, 5}, Lift, {3, 3}, {8, 8}},
    /* L */ {{0, 0}, {0, 8}, {8, 8}},
    /* M */ {{0, 8}, {0, 0}, {4, 4}, {8, 0}, {8, 8}},
    /* N */ {{0, 8}, {0, 0}, {8, 8}, {8, 0}},
    /* O */ {{2, 0}, {0, 1}, {0, 7}, {2, 8}, {6, 8}, {8, 7}, {8, 1}, {6, 0}, {2, 0}},
    /* P */ {{0, 8}, {0, 0}, {6, 0}, {8, 1}, {8, 3}, {6, 4}, {0, 4}},
    /* Q */ {{2, 0}, {0, 1}, {0, 7}, {2, 8}, {6, 8}, {8, 7}, {8, 1}, {6, 0}, {2, 0}, Lift, {4, 6}, {9, 8}},
    /* R */ {{0, 8}, {0, 0}, {6, 0}, {8, 1}, {8, 3}, {6, 4}, {0, 4}, Lift, {4, 4}, {8, 8}},
    /* S */ {{8, 1}, {6, 0}, {2, 0}, {0, 1}, {0, 3}, {2, 4}, {6, 4}, {8, 5}, {8, 7}, {6, 8}, {2, 8}, {0, 7}},
    /* T */ {{0, 0}, {8, 0}, Lift, {4, 0}, {4, 8}},
    /* U */ {{0, 0}, {0, 7}, {2, 8}, {6, 8}, {8, 7}, {8, 0}},
    /* V */ {{0, 0}, {4, 8}, {8, 0}},
    /* W */ {{0, 0}, {0, 8}, {4, 5}, {8, 8}, {8, 0}},
    /* X */ {{0, 0}, {8, 8}, Lift, {8, 0}, {0, 8}},
    /* Y */ {{0, 0}, {4, 4}, {8, 0}, Lift, {4, 4}, {4, 8}},
    /* Z */ {{0, 0}, {8, 0}, {0, 8}, {8, 8}},
    /* 0 */ {{3, 0}, {1, 1}, {0, 2}, {0, 6}, {1, 7}, {3, 8}, {5, 8}, {7, 7}, {8, 6}, {8, 2}, {7, 1}, {5, 0}, {3, 0}},
    /* 1 */ {{1, 1}, {5, 0}, {5, 8}},
    /* 2 */ {{0, 1}, {2, 0}, {6, 0}, {8, 1}, {8, 3}, {0, 7}, {0, 8}, {8, 8}},
    /* 3 */ {{0, 1}, {2, 0}, {6, 0}, {8, 1}, {8, 3}, {6, 4}, {3, 4}, Lift, {6, 4}, {8, 5}, {8, 7}, {6, 8}, {2, 8}, {0, 7}},
    /* 4 */ {{6, 8}, {6, 0}, {0, 5}, {0, 6}, {8, 6}},
    /* 5 */ {{8, 0}, {0, 0}, {0, 4}, {6, 4}, {8, 5}, {8, 7}, {6, 8}, {2, 8}, {0, 7}},
    /* 6 */ {{8, 1}, {6, 0}, {2, 0}, {0, 1}, {0, 7}, {2, 8}, {6, 8}, {8, 7}, {8, 5}, {6, 4}, {0, 4}},
    /* 7 */ {{0, 0}, {8, 0}, {8, 1}, {2, 8}},
    /* 8 */ {{2, 4}, {0, 3}, {0, 1}, {2, 0}, {6, 0}, {8, 1}, {8, 3}, {6, 4},
        {2, 4}, {0, 5}, {0, 7}, {2, 8}, {6, 8}, {8, 7}, {8, 5}, {6, 4}},
    /* 9 */ {{0, 7}, {2, 8}, {6, 8}, {8, 7}, {8, 1}, {6, 0}, {2, 0}, {0, 1}, {0, 3}, {2, 4}, {8, 4}}
};
static_assert(std::size(Paths) == 26 + 10);

// Sweep a round nib along the segment, including both ends.
inline void Stroke(Sample& sample, Point a, Point b, int radius)
{
    int const dx = b.x - a.x, dy = b.y - a.y;
    int const steps = std::max(1, std::max(std::abs(dx), std::abs(dy)));
    for (int i = 0; i <= steps; ++i)
    {
        int const column = a.x + dx * i / steps;
        int const row = a.y + dy * i / steps;
        assert(column >= radius && column + radius < static_cast<int>(Width));
        assert(row >= radius && row + radius < static_cast<int>(Height));
        auto* centre = sample.pixels.data() + static_cast<std::size_t>(row) * Width + column;
        int half = radius;
        std::fill_n(centre - half, 2 * half + 1, 255);
        for (int y = 1; y <= radius; ++y)
        {
            while (half * half + y * y > radius * radius) --half;
            auto const offset = static_cast<std::size_t>(y) * Width;
            std::fill_n(centre - offset - half, 2 * half + 1, 255);
            std::fill_n(centre + offset - half, 2 * half + 1, 255);
        }
    }
}

inline void Print(Sample& sample, std::size_t symbol, Point centre, int width, int height, int radius)
{
    Point last = Lift;
    for (Point const p : Paths[symbol])
    {
        Point const next = p.x < 0 ? Lift : Point{centre.x + (p.x - 4) * width / 8, centre.y + (p.y - 4) * height / 8};
        if (last.x >= 0 && next.x >= 0) Stroke(sample, last, next, radius);
        last = next;
    }
}

} // namespace synthetic

inline void Generate(Sample& sample, std::mt19937& random)
{
    static_assert(Width == 320 && Height == 104 && Digits == 7);
    sample.pixels.fill(0);
    for (int x : {4, 315}) synthetic::Stroke(sample, {x, 5}, {x, 98}, 1);
    for (int y : {5, 98}) synthetic::Stroke(sample, {4, y}, {315, y}, 1);
    for (int x : {32, 287}) synthetic::Stroke(sample, {x, 19}, {x, 19}, 4);
    int header = 130;
    for (char c : {'B', 'R', 'A', 'S', 'I', 'L'})
    {
        synthetic::Print(sample, static_cast<std::size_t>(c - 'A'), {header, 19}, 8, 14, 1);
        header += 12;
    }

    // The seven centres match the training windows. Vary the print slightly between plates.
    constexpr int centres[Digits] = {32, 72, 112, 168, 208, 248, 288};
    int const shift = static_cast<int>(random() % 5) - 2;
    int const centreY = 61 + static_cast<int>(random() % 7);
    int const width = 20 + 2 * static_cast<int>(random() % 3);
    int const height = 40 + 2 * static_cast<int>(random() % 4);
    int const radius = 3 + static_cast<int>(random() % 2);
    synthetic::Stroke(sample, {136 + shift, centreY}, {144 + shift, centreY}, 3);
    for (std::size_t i = 0; i < Digits; ++i)
    {
        sample.labels[i] = static_cast<std::uint8_t>(random() % (i < 3 ? 26 : 10));
        int const x = centres[i] + shift + static_cast<int>(random() % 3) - 1;
        synthetic::Print(sample, sample.labels[i] + (i < 3 ? 0U : 26U), {x, centreY}, width, height, radius);
    }
}

} // namespace plates
