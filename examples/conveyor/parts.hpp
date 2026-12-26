// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// The belt and the shapes of the parts, shared by the camera of the game and by the picture.
#pragma once

#include <algorithm>
#include <cmath>

namespace parts {

enum Kind : int { Screw, Nut, Washer, Gear, Kinds };

// The five bins of the sorting gate: one per kind, then the rejects.
constexpr int Reject = Kinds;
constexpr int Bins = Kinds + 1;

// The camera sees the belt from x = 0 to x = Width, in pixels. The belt goes to the right.
constexpr int Width = 40;
constexpr int Height = 24;
constexpr int Pixels = Width * Height;

// The gate is at the edge of the picture: a part drops when its centre gets there, half out of sight.
constexpr float Gate = 38.0F;

// The three pictures the AI receives are taken two steps apart: t-4, t-2 and t.
constexpr int Frames = 3;
constexpr int FrameStride = 2;

constexpr int PartsPerEpisode = 10;

// No part reaches further than this from its centre, at scale 1.
constexpr float Reach = 7.8F;

// Outlines, in pixels at scale 1.
constexpr float ScrewHeadStart = -7.5F;
constexpr float ScrewHeadEnd = -3.5F;
constexpr float ScrewHeadHalf = 4.5F;
constexpr float ScrewEnd = 7.0F;
constexpr float ScrewTip = 4.5F;
constexpr float ScrewHalf = 2.1F;
constexpr float NutApothem = 6.1F;
constexpr float NutHole = 2.7F;
constexpr float WasherOuter = 6.8F;
constexpr float WasherInner = 4.0F;
constexpr float WasherCrack = 0.65F;   // half angle of the missing sector of a cracked washer
constexpr float GearRoot = 5.0F;
constexpr float GearTip = 7.6F;
constexpr float GearHole = 1.8F;
constexpr int GearTeeth = 8;
constexpr float GearBroken = 1.3F;     // half angle where a defective gear has no teeth

// Radius of a gear in the direction `angle`.
inline float GearRadius(bool defect, float angle)
{
    if (defect && std::abs(angle) < GearBroken) return GearRoot - 0.3F;
    float const tooth = std::clamp(0.5F + 1.6F * std::cos(static_cast<float>(GearTeeth) * angle), 0.0F, 1.0F);
    return GearRoot + (GearTip - GearRoot) * tooth;
}

inline float Box(float x, float y, float halfX, float halfY)
{
    float const dx = std::abs(x) - halfX;
    float const dy = std::abs(y) - halfY;
    float const outX = std::max(dx, 0.0F);
    float const outY = std::max(dy, 0.0F);
    return std::sqrt(outX * outX + outY * outY) + std::min(std::max(dx, dy), 0.0F);
}

// Distance from the point (x, y), in the part's own axes, to the edge of the part: negative inside.
// Defects: a screw without head, a nut without hole, a cracked washer, a gear with missing teeth.
inline float Distance(Kind kind, bool defect, float x, float y)
{
    float const radius = std::sqrt(x * x + y * y);
    switch (kind)
    {
    case Screw:
    {
        // A threaded rod, pointed at its end.
        float const thread = 0.45F * std::abs(std::fmod(x + 20.0F, 2.4F) - 1.2F) - 0.27F;
        float const point = std::max(x - ScrewTip, 0.0F) * 0.6F;
        float const start = defect ? -ScrewEnd + 1.0F : ScrewHeadEnd;
        float const rod = Box(x - 0.5F * (start + ScrewEnd), y, 0.5F * (ScrewEnd - start), ScrewHalf + thread - point);
        if (defect) return rod;
        float const head = Box(x - 0.5F * (ScrewHeadStart + ScrewHeadEnd), y,
            0.5F * (ScrewHeadEnd - ScrewHeadStart), ScrewHeadHalf);
        return std::min(head, rod);
    }
    case Nut:
    {
        float const hexagon = std::max(std::abs(y),
            std::abs(x) * 0.8660254F + std::abs(y) * 0.5F) - NutApothem;
        return defect ? hexagon : std::max(hexagon, NutHole - radius);
    }
    case Washer:
    {
        float ring = std::max(radius - WasherOuter, WasherInner - radius);
        if (defect && x > 0.0F)
        {
            // Cut the sector |angle| < WasherCrack out of the ring.
            float const inside = x * std::sin(WasherCrack) - std::abs(y) * std::cos(WasherCrack);
            ring = std::max(ring, inside);
        }
        return ring;
    }
    default:
    {
        float const angle = std::atan2(y, x);
        return std::max(radius - GearRadius(defect, angle), GearHole - radius);
    }
    }
}

} // namespace parts
