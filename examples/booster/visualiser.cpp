// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file visualiser.cpp
 * @brief The picture of the booster, in 3D: one class sends the "world" of task.json, one draws it.
 */
#include "ppokit/view/sdk.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>

namespace {

using ppokit::view::Canvas;
using ppokit::view::Frame;

constexpr std::size_t WorldSize = 11;

/** @brief Sends the values of "flight" to the viewer. Block "watch" of network.json. */
class BoosterWatch final : public ppokit::sdk::Component
{
public:
    static ppokit::sdk::Manifest Describe()
    {
        ppokit::sdk::Manifest manifest("booster_watch", 1);
        manifest.Input("flight", {WorldSize});
        manifest.Observer();
        manifest.Integer("port", 47000, 1024, 65535).Number("rate", 60.0, 1.0, 240.0);
        return manifest;
    }

    BoosterWatch(ppokit::sdk::Config const& config, ppokit::sdk::Shapes const& /*shapes*/, std::uint64_t /*seed*/)
        : sender_(config, {{"flight", WorldSize}})
    {
    }

    void Forward(ppokit::sdk::Call const& call) override { sender_.Send(call); }

private:
    ppokit::view::FrameSender sender_;
};

/** @brief Draws the last flight received. Metres, x to the right, y up, z towards the camera. */
class BoosterView final
{
public:
    static char const* Name() { return "booster"; }

    explicit BoosterView(std::string const& /*config*/) {}

    void Receive(Frame const& frame)
    {
        before_ = frame_;
        frame_ = frame;
        received_ = Clock::now();
        if (Value(frame_, Time) <= Value(before_, Time)) before_ = frame_; // A new flight.
    }

    void Input(PpokitViewInput const& /*input*/) {}

    void Render(Canvas const& canvas)
    {
        canvas.Clear(0x0B1626FFU);
        if (frame_.Find("flight") == nullptr) return;

        // Ten decisions in two seconds: between two of them, slide from the last picture to the new one.
        double const lasted = std::max(0.02, Value(frame_, Time) - Value(before_, Time));
        clock_ = std::chrono::duration<double>(Clock::now().time_since_epoch()).count();
        double const part = std::min(std::chrono::duration<double>(Clock::now() - received_).count() / lasted, 1.0);
        double const side = Slide(Side, SideSpeed, part, lasted);
        double const height = Slide(Height, Speed, part, lasted);
        double const tilt = Slide(Tilt, TiltRate, part, lasted) * Degree;
        double const thrust = Mix(Value(before_, Thrust), Value(frame_, Thrust), part);
        double const end = part >= 1.0 ? Value(frame_, End) : 0.0;

        axis_ = {std::sin(tilt), std::cos(tilt), 0.0};
        across_ = {std::cos(tilt), -std::sin(tilt), 0.0};
        centre_ = {side, height - Pins, 0.0}; // The body turns about its middle.

        // High up the camera flies along; near the tower it stops and lets the booster come.
        double const near = Smooth(1.0 - height / 230.0);
        Point const target{Mix(side, 9.0, near), Mix(centre_.y, -12.0 + 0.74 * std::max(0.0, height), near), 0.0};
        eye_ = {target.x - Mix(46.0, 66.0, near), target.y + Mix(20.0, 5.0, near), Mix(118.0, 142.0, near)};
        Look(canvas, target);

        Sky(canvas);
        Clouds(canvas, -260.0, 46);
        std::array<float, 3> const eye = Numbers(eye_);
        std::array<float, 3> const aim = Numbers(target);
        std::array<float, 3> const up{0.0F, 1.0F, 0.0F};
        PpokitDraw const& draw = canvas.Raw();
        draw.begin3d(draw.context, eye.data(), aim.data(), up.data(), View);
        Coast(draw);
        Tower(draw, end > 0.0);
        Body(draw, end < 0.0 && height <= 0.0, end > 0.0 ? 0.0 : thrust);
        draw.end3d(draw.context);
        Lamps(canvas, end > 0.0);
        if (thrust > 0.05 && end <= 0.0) Flame(canvas, thrust);
        Smoke(canvas, side, height, thrust);
        Clouds(canvas, 45.0, 14);
        Streaks(canvas, height, -Value(frame_, Speed));
        Vignette(canvas);
        Words(canvas, side, height, thrust, end);
    }

private:
    using Clock = std::chrono::steady_clock;
    enum FlightValue : std::size_t { Side, Height, SideSpeed, Speed, Tilt, TiltRate, Thrust, Wind, End, Time, Fuel };

    struct Point
    {
        double x, y, z;
        friend Point operator+(Point a, Point b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
        friend Point operator-(Point a, Point b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
        friend Point operator*(double k, Point a) { return {k * a.x, k * a.y, k * a.z}; }
    };
    struct Pixel { float x, y, scale; bool visible; };

    static constexpr float View = 42.0F;                  // degrees, from top to bottom
    static constexpr double Degree = 0.017453292519943295;
    static constexpr double Radius = 4.5;                 // m, the body
    static constexpr double Pins = 23.0;                  // m, from the middle of the body up to its pins
    static constexpr double Top = 34.0;                   // m, from the middle to each end
    static constexpr double Ground = -78.0;               // m, below the arms
    static constexpr double TowerX = 33.0;

    static double Value(Frame const& frame, FlightValue value) { return frame.Value("flight", 0, value, 0.0F); }
    static double Mix(double a, double b, double part) { return a + (b - a) * part; }
    static double Smooth(double x)
    {
        x = std::clamp(x, 0.0, 1.0);
        return x * x * (3.0 - 2.0 * x);
    }
    static double Dot(Point a, Point b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
    static Point Cross(Point a, Point b)
    {
        return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
    }
    static Point Unit(Point a) { return (1.0 / std::sqrt(Dot(a, a))) * a; }
    static std::array<float, 3> Numbers(Point a)
    {
        return {static_cast<float>(a.x), static_cast<float>(a.y), static_cast<float>(a.z)};
    }

    // A colour whose strength goes from 0 (invisible) to 1.
    static PpokitColor Glow(std::uint32_t rgb, double strength)
    {
        return (rgb << 8U) | static_cast<std::uint32_t>(255.0 * std::clamp(strength, 0.0, 1.0));
    }
    static std::uint32_t Blend(std::uint32_t a, std::uint32_t b, double part)
    {
        std::uint32_t result = 0;
        for (unsigned shift = 0; shift < 24; shift += 8)
        {
            double const one = (a >> shift) & 255U;
            double const two = (b >> shift) & 255U;
            result |= static_cast<std::uint32_t>(Mix(one, two, std::clamp(part, 0.0, 1.0))) << shift;
        }
        return result;
    }

    // A curve that leaves the last picture and reaches the new one at their own speeds.
    double Slide(FlightValue value, FlightValue rate, double part, double lasted) const
    {
        double const a = Value(before_, value);
        double const b = Value(frame_, value);
        double const p = part;
        double const from = (p * p * p - 2.0 * p * p + p) * lasted * Value(before_, rate);
        double const to = (p * p * p - p * p) * lasted * Value(frame_, rate);
        return Mix(a, b, p * p * (3.0 - 2.0 * p)) + from + to;
    }

    /** @brief Aims the camera, so that 2D light can be placed over the 3D picture. */
    void Look(Canvas const& canvas, Point target)
    {
        ahead_ = Unit(target - eye_);
        right_ = Unit(Cross(ahead_, {0.0, 1.0, 0.0}));
        above_ = Cross(right_, ahead_);
        width_ = canvas.Width();
        height_ = canvas.Height();
        focal_ = 0.5 * height_ / std::tan(0.5 * View * Degree);
    }
    Pixel Project(Point point) const
    {
        Point const seen = point - eye_;
        double const depth = Dot(seen, ahead_);
        if (depth < 1.0) return {0.0F, 0.0F, 0.0F, false};
        double const scale = focal_ / depth;
        return {static_cast<float>(0.5 * width_ + scale * Dot(seen, right_)),
            static_cast<float>(0.5 * height_ - scale * Dot(seen, above_)), static_cast<float>(scale), true};
    }

    static void Panel(PpokitDraw const& draw, Point a, Point b, Point c, Point d, PpokitColor colour)
    {
        std::array<float, 3> const p = Numbers(a);
        std::array<float, 3> const q = Numbers(b);
        std::array<float, 3> const r = Numbers(c);
        std::array<float, 3> const s = Numbers(d);
        draw.triangle3d(draw.context, p.data(), q.data(), r.data(), colour);
        draw.triangle3d(draw.context, p.data(), r.data(), s.data(), colour);
    }
    static void Box(PpokitDraw const& draw, Point centre, Point size, PpokitColor colour)
    {
        std::array<float, 3> const c = Numbers(centre);
        std::array<float, 3> const s = Numbers(size);
        draw.box3d(draw.context, c.data(), s.data(), colour);
    }
    /** @brief A soft light: circles, one in the other. */
    static void Halo(Canvas const& canvas, double x, double y, double radius, std::uint32_t rgb, double strength)
    {
        constexpr int Rings = 40;
        for (int ring = Rings; ring > 0; --ring)
        {
            double const share = static_cast<double>(ring) / Rings;
            canvas.Circle(static_cast<float>(x), static_cast<float>(y), static_cast<float>(radius * share), true,
                Glow(rgb, 0.09 * strength * (1.0 - share) * (1.0 - share)));
        }
    }
    /** @brief A soft ellipse: a piece of cloud. */
    static void Puff(Canvas const& canvas, double x, double y, double wide, double high, std::uint32_t rgb, double strength)
    {
        constexpr int Rings = 9;
        constexpr int Corners = 20;
        for (int ring = 1; ring <= Rings; ++ring)
        {
            double const share = static_cast<double>(ring) / Rings;
            PpokitColor const colour = Glow(rgb, strength / Rings);
            float lastX = static_cast<float>(x + wide * share);
            float lastY = static_cast<float>(y);
            for (int corner = 1; corner <= Corners; ++corner)
            {
                double const angle = 6.283185307179586 * corner / Corners;
                float const nextX = static_cast<float>(x + wide * share * std::cos(angle));
                float const nextY = static_cast<float>(y + high * share * std::sin(angle));
                canvas.Triangle(static_cast<float>(x), static_cast<float>(y), lastX, lastY, nextX, nextY, colour);
                lastX = nextX;
                lastY = nextY;
            }
        }
    }
    /** @brief A number of [0, 1) that is always the same for the same place: scattered, never random. */
    static double Scatter(int place, double step) { return std::fmod(place * step + 0.5, 1.0); }

    void Sky(Canvas const& canvas) const
    {
        // Far away, the horizon is where the camera looks when it looks level.
        double const horizon = 0.5 * height_ + focal_ * ahead_.y / std::sqrt(1.0 - ahead_.y * ahead_.y);
        struct Shade { double above; std::uint32_t rgb; }; // Share of the picture above the horizon.
        constexpr std::array<Shade, 9> Shades{{{-0.75, 0x0A141DU}, {-0.18, 0x22323FU}, {-0.001, 0x7B6A6CU}, {0.0, 0xFFC07AU},
            {0.05, 0xFF9C5AU}, {0.15, 0xD8735AU}, {0.32, 0x7A5272U}, {0.6, 0x2C3B69U}, {1.1, 0x0B1533U}}};
        constexpr float Row = 2.0F;
        for (float y = 0.0F; y < canvas.Height(); y += Row)
        {
            double const above = (horizon - y) / height_;
            std::uint32_t colour = above < 0.0 ? Shades.front().rgb : Shades.back().rgb;
            for (std::size_t i = 0; i + 1 < Shades.size(); ++i)
            {
                if (above < Shades[i].above || above >= Shades[i + 1].above) continue;
                double const part = (above - Shades[i].above) / (Shades[i + 1].above - Shades[i].above);
                colour = Blend(Shades[i].rgb, Shades[i + 1].rgb, part);
            }
            canvas.Rectangle(0.0F, y, canvas.Width(), Row, true, Glow(colour, 1.0));
        }
        for (int i = 0; i < 90; ++i) // The first stars, high above.
        {
            double const y = Scatter(i, 0.5698) * height_;
            double const above = (horizon - y) / height_;
            float const size = i % 7 == 0 ? 2.0F : 1.0F;
            canvas.Rectangle(static_cast<float>(Scatter(i, 0.7548) * width_), static_cast<float>(y), size, size, true,
                Glow(0xFFFFFFU, 0.8 * std::clamp((above - 0.42) / 0.5, 0.0, 1.0)));
        }
        double const sunX = 0.5 * width_ + focal_ * (-0.19 - ahead_.x);
        double const sunY = horizon - 0.03 * height_;
        Halo(canvas, sunX, sunY, 0.75 * height_, 0xFFB060U, 0.7);
        Halo(canvas, sunX, sunY, 0.2 * height_, 0xFFE2A0U, 1.3);
        canvas.Circle(static_cast<float>(sunX), static_cast<float>(sunY), static_cast<float>(0.026 * height_), true, 0xFFF4D8FFU);
        for (int i = 0; i < 9; ++i) // Long thin clouds in front of the sun.
        {
            double const x = sunX + (Scatter(i, 0.7548) - 0.4) * 1.5 * width_;
            double const y = horizon - (0.035 + 0.026 * i) * height_;
            Puff(canvas, x, y, (0.2 + 0.18 * Scatter(i, 0.31)) * width_, 0.009 * height_, i < 4 ? 0x9C4A50U : 0x5D3F63U, 0.55);
            Puff(canvas, x, y + 0.004 * height_, 0.16 * width_, 0.003 * height_, 0xFFC081U, 0.5);
        }
        for (int i = 0; i < 70; ++i) // The light of the sun on the waves.
        {
            double const down = Scatter(i, 0.618);
            double const y = horizon + (0.004 + 0.34 * down * down) * height_;
            double const spread = (0.02 + 0.2 * down) * height_;
            double const wide = (0.006 + 0.03 * down) * height_ * (0.7 + 0.5 * std::sin(1.7 * clock_ + 2.4 * i));
            double const x = sunX + (Scatter(i, 0.7548) - 0.5) * 2.0 * spread;
            canvas.Rectangle(static_cast<float>(x - wide), static_cast<float>(y), static_cast<float>(2.0 * wide),
                static_cast<float>(1.0 + 2.0 * down), true, Glow(0xFFC98CU, 0.75 * (1.0 - 0.8 * down)));
        }
    }

    /** @brief Clouds at their own heights, `depth` metres from the flight: they climb past when the booster falls. */
    void Clouds(Canvas const& canvas, double depth, int count) const
    {
        for (int cloud = 0; cloud < count; ++cloud)
        {
            bool const front = depth > 0.0;
            double const x = (Scatter(cloud, 0.7548) - 0.5) * (front ? 260.0 : 900.0);
            double const y = 190.0 + 860.0 * Scatter(cloud, 0.618);
            Pixel const at = Project({x, y, depth - (front ? 0.0 : 220.0 * Scatter(cloud, 0.31))});
            if (!at.visible) continue;
            double const size = at.scale * (front ? 16.0 : 34.0 + 34.0 * Scatter(cloud, 0.43));
            if (at.y < -size || at.y > height_ + size || at.x < -3.0 * size || at.x > width_ + 3.0 * size) continue;
            for (int part = 0; part < 6; ++part) // Dark below, lit by the low sun on its left.
            {
                double const along = (part - 2.5) * 0.52;
                double const swell = 0.55 + 0.45 * std::sin(1.1 * part + cloud);
                double const strength = front ? 0.10 : 0.42;
                Puff(canvas, at.x + along * size, at.y, 0.75 * size, 0.24 * size, 0x5C5570U, strength);
                Puff(canvas, at.x + (along - 0.08) * size, at.y - 0.13 * size * swell, 0.55 * size, 0.27 * size * swell,
                    Blend(0xFFC79CU, 0xC58B92U, part / 6.0), strength);
            }
        }
    }

    /** @brief Darker edges: the eye goes to the middle. */
    static void Vignette(Canvas const& canvas)
    {
        constexpr int Steps = 40;
        float const wide = 0.2F * canvas.Width() / Steps;
        float const high = 0.22F * canvas.Height() / Steps;
        for (int i = 0; i < Steps; ++i)
        {
            double const share = 1.0 - static_cast<double>(i) / Steps;
            PpokitColor const shade = Glow(0x050A12U, 0.05 * share * share);
            float const step = static_cast<float>(i);
            canvas.Rectangle(step * wide, 0.0F, wide, canvas.Height(), true, shade);
            canvas.Rectangle(canvas.Width() - (step + 1.0F) * wide, 0.0F, wide, canvas.Height(), true, shade);
            canvas.Rectangle(0.0F, canvas.Height() - (step + 1.0F) * high, canvas.Width(), high, true, shade);
        }
    }

    static void Tank(PpokitDraw const& draw, Point foot, double radius, double high)
    {
        constexpr int Sides = 20;
        for (int side = 0; side < Sides; ++side)
        {
            double const a = 6.283185307179586 * side / Sides;
            double const b = 6.283185307179586 * (side + 1) / Sides;
            Point const from{radius * std::cos(a), 0.0, radius * std::sin(a)};
            Point const to{radius * std::cos(b), 0.0, radius * std::sin(b)};
            Point const up{0.0, high, 0.0};
            std::uint32_t const light = Blend(0x323A48U, 0xF0A878U, std::max(0.0, -std::cos(0.5 * (a + b))));
            Panel(draw, foot + from, foot + to, foot + to + up, foot + from + up, Glow(light, 1.0));
            Panel(draw, foot + up, foot + from + up, foot + to + up, foot + up + Point{0.0, 0.25 * radius, 0.0},
                Glow(Blend(light, 0xA98B88U, 0.5), 1.0));
        }
    }

    void Coast(PpokitDraw const& draw) const
    {
        // The land, the wet sand, the foam: strips along the shore, from the sea to the grass.
        constexpr std::array<std::uint32_t, 5> Strips{0xD9C3B4U, 0x7D6558U, 0x8F745FU, 0x4B4A3EU, 0x262D2BU};
        constexpr std::array<double, 6> Depths{-206.0, -202.0, -188.0, -166.0, -140.0, 240.0};
        constexpr int Parts = 30;
        for (int part = 0; part < Parts; ++part)
        {
            double const a = -560.0 + 40.0 * part;
            double const b = a + 40.0;
            double const bendA = 14.0 * std::sin(0.013 * a) + 7.0 * std::sin(0.041 * a);
            double const bendB = 14.0 * std::sin(0.013 * b) + 7.0 * std::sin(0.041 * b);
            for (std::size_t strip = 0; strip < Strips.size(); ++strip)
            {
                double const wave = strip == 0 ? 1.5 * std::sin(0.8 * clock_ + 0.05 * a) : 0.0;
                bool const last = strip + 1 == Strips.size();
                Panel(draw, {a, Ground, Depths[strip] + bendA + wave}, {b, Ground, Depths[strip] + bendB + wave},
                    {b, Ground, Depths[strip + 1] + (last ? 0.0 : bendB)}, {a, Ground, Depths[strip + 1] + (last ? 0.0 : bendA)},
                    Glow(Strips[strip], 1.0));
            }
        }
        // The pad, its lines, the road and its lamps, the tanks.
        Box(draw, {8.0, Ground + 1.0, 0.0}, {110.0, 2.0, 78.0}, 0x4A4A50FFU);
        Box(draw, {8.0, Ground + 2.1, 0.0}, {104.0, 0.3, 72.0}, 0x5B5859FFU);
        Box(draw, {0.0, Ground + 2.4, 0.0}, {30.0, 0.5, 30.0}, 0x35363CFFU);
        Box(draw, {170.0, Ground + 0.3, 24.0}, {230.0, 0.4, 13.0}, 0x3C3D42FFU);
        for (int i = 0; i < 11; ++i)
        {
            Box(draw, {70.0 + 20.0 * i, Ground + 4.0, 16.0}, {0.7, 8.0, 0.7}, 0x5A5D66FFU);
            Box(draw, {70.0 + 20.0 * i, Ground + 8.2, 16.0}, {1.5, 0.8, 1.5}, 0xFFD9A0FFU);
        }
        for (int i = 0; i < 5; ++i)
        {
            Tank(draw, {94.0 + 21.0 * i, Ground, -62.0}, 8.0, i % 2 == 0 ? 30.0 : 24.0);
        }
        Box(draw, {-104.0, Ground + 7.0, -80.0}, {44.0, 14.0, 22.0}, 0x3A3C48FFU);
        for (int i = 0; i < 7; ++i) Box(draw, {-122.0 + 6.0 * i, Ground + 8.0, -68.8}, {2.6, 2.6, 0.3}, 0xFFC980FFU);
    }

    void Tower(PpokitDraw const& draw, bool closed) const
    {
        constexpr double Half = 6.5;
        constexpr double Floor = 8.0;
        for (double const x : {-Half, Half})
        {
            for (double const z : {-Half, Half})
            {
                Box(draw, {TowerX + x, Ground + 76.0, z}, {1.5, 152.0, 1.5}, x < 0.0 ? 0xA8705CFFU : 0x353C4AFFU);
            }
        }
        Box(draw, {TowerX, Ground + 76.0, 0.0}, {5.0, 152.0, 5.0}, 0x232935FFU); // The lift.
        for (int level = 0; level < 19; ++level)
        {
            double const y = Ground + Floor * level;
            for (double const z : {-Half, Half})
            {
                Box(draw, {TowerX, y + Floor, z}, {2.0 * Half, 0.7, 0.7}, 0x545866FFU);
                Beam(draw, {TowerX - Half, y, z}, {TowerX + Half, y + Floor, z}, 0x474D5CFFU);
                Beam(draw, {TowerX + Half, y, z}, {TowerX - Half, y + Floor, z}, 0x474D5CFFU);
            }
            Box(draw, {TowerX - Half, y + Floor, 0.0}, {0.7, 0.7, 2.0 * Half}, 0xB47A62FFU);
            Beam(draw, {TowerX - Half, y, -Half}, {TowerX - Half, y + Floor, Half}, 0x95604FFFU);
            Beam(draw, {TowerX - Half, y, Half}, {TowerX - Half, y + Floor, -Half}, 0x95604FFFU);
        }
        Box(draw, {TowerX, Ground + 152.6, 0.0}, {16.0, 1.2, 16.0}, 0x6A5558FFU);
        Box(draw, {TowerX, Ground + 163.0, 0.0}, {0.7, 20.0, 0.7}, 0x50535EFFU);
        // The arms, on both sides of the body. They close on the pins.
        double const open = closed ? Radius + 1.1 : Radius + 3.2;
        Box(draw, {TowerX - Half - 2.0, -2.8, 0.0}, {4.0, 7.0, 2.0 * open + 3.0}, 0x7A6260FFU);
        for (double const z : {-open, open})
        {
            Box(draw, {TowerX - Half - 16.5, -1.0, z}, {33.0, 1.6, 1.4}, 0xB9857AFFU);
            Box(draw, {TowerX - Half - 16.5, -4.6, z}, {33.0, 1.0, 1.0}, 0x5B5F6CFFU);
            Box(draw, {TowerX - Half - 16.5, -0.1, z}, {33.0, 0.25, 0.7}, 0xF0B48CFFU); // The rail under the pins.
            for (int i = 0; i < 8; ++i)
            {
                double const x = TowerX - Half - 33.0 + 4.1 * i;
                Beam(draw, {x, -1.0, z}, {x + 4.1, -4.6, z}, 0x6B6A75FFU);
                Beam(draw, {x, -4.6, z}, {x + 4.1, -1.0, z}, 0x6B6A75FFU);
            }
        }
    }
    /** @brief The lamps of the tower, each with its halo. */
    void Lamps(Canvas const& canvas, bool closed) const
    {
        for (int level = 1; level < 10; ++level)
        {
            Pixel const at = Project({TowerX - 7.6, Ground + 16.0 * level, 7.2});
            if (at.visible) Lamp(canvas, at, 0xFFC27AU, 1.0);
        }
        Pixel const top = Project({TowerX, Ground + 173.0, 0.0});
        if (top.visible) Lamp(canvas, top, 0xFF4A3AU, 0.5 + 0.5 * std::sin(3.0 * clock_));
        double const open = closed ? Radius + 1.1 : Radius + 3.2;
        for (double const z : {-open, open})
        {
            Pixel const tip = Project({TowerX - 39.8, 0.0, z});
            if (tip.visible) Lamp(canvas, tip, closed ? 0x7CFFB2U : 0xFFC27AU, 1.6);
        }
    }
    static void Lamp(Canvas const& canvas, Pixel at, std::uint32_t rgb, double strength)
    {
        Halo(canvas, at.x, at.y, 5.0 * at.scale, rgb, strength);
        canvas.Circle(at.x, at.y, 0.45F * at.scale, true, Glow(Blend(rgb, 0xFFFFFFU, 0.6), std::min(1.0, 0.3 + strength)));
    }
    static void Beam(PpokitDraw const& draw, Point a, Point b, PpokitColor colour)
    {
        Point const side{0.18, 0.18, 0.0};
        Panel(draw, a - side, a + side, b + side, b - side, colour);
    }

    /** @brief A point of the body: `along` from its middle to its top, `angle` around it. */
    Point Skin(double along, double angle, double radius) const
    {
        return centre_ + along * axis_ + radius * std::cos(angle) * across_ + Point{0.0, 0.0, radius * std::sin(angle)};
    }

    /** @brief The colour of the steel: a mirror of the sky, warm towards the sun, cold on the other side. */
    std::uint32_t Steel(Point normal, double thrust, double along) const
    {
        Point const ray = Unit(centre_ - eye_);
        Point const mirror = ray - (2.0 * Dot(ray, normal)) * normal; // Where the light comes from.
        double const sun = std::pow(std::max(0.0, Dot(mirror, Unit({-0.86, 0.06, -0.5}))), 5.0);
        double const warm = std::pow(std::max(0.0, Dot(normal, Unit({-0.95, 0.1, 0.1}))), 1.3);
        double const cold = std::max(0.0, Dot(normal, Unit({0.62, 0.35, 0.7})));
        std::uint32_t colour = Blend(0x2A3040U, 0x93A2BAU, 0.9 * cold);
        colour = Blend(colour, 0xFFA05EU, 0.85 * warm);
        colour = Blend(colour, 0xFFF1D6U, 0.9 * sun);
        double const fire = 0.55 * std::min(1.0, thrust) * std::clamp((-12.0 - along) / 22.0, 0.0, 1.0);
        return Blend(colour, 0xFF8A45U, fire);
    }

    void Body(PpokitDraw const& draw, bool broken, double thrust) const
    {
        constexpr int Sides = 48;
        constexpr double Turn = 6.283185307179586;
        constexpr int Rings = 34; // Two metres each, as if welded.
        for (int side = 0; side < Sides; ++side)
        {
            double const a = Turn * side / Sides;
            double const b = Turn * (side + 1) / Sides;
            Point const normal = std::cos(0.5 * (a + b)) * across_ + Point{0.0, 0.0, std::sin(0.5 * (a + b))};
            for (int ring = 0; ring < Rings; ++ring)
            {
                double const low = -Top + 2.0 * ring;
                double const seam = ring == Rings - 1 ? 2.0 : 1.86;
                std::uint32_t colour = Steel(normal, thrust, low);
                double const soot = std::clamp((-19.0 - low) / 15.0, 0.0, 1.0) * (0.55 + 0.12 * std::sin(1.9 * side + ring));
                colour = Blend(colour, 0x14171DU, soot);
                colour = Blend(colour, 0xFFFFFFU, 0.035 * (ring % 3)); // Each ring shines a little differently.
                if (ring == Rings - 2 || ring == 1) colour = Blend(colour, 0x12161CU, 0.65);
                if (broken) colour = Blend(colour, 0x2A0E0AU, 0.75);
                Panel(draw, Skin(low, a, Radius), Skin(low, b, Radius), Skin(low + seam, b, Radius), Skin(low + seam, a, Radius),
                    Glow(colour, 1.0));
                if (seam < 2.0)
                {
                    Panel(draw, Skin(low + seam, a, Radius), Skin(low + seam, b, Radius), Skin(low + 2.0, b, Radius),
                        Skin(low + 2.0, a, Radius), Glow(Blend(colour, 0x10141CU, 0.35), 1.0));
                }
            }
            Panel(draw, Skin(Top, a, Radius), Skin(Top, b, Radius), Skin(Top, b, 0.0), Skin(Top, a, 0.0), 0x3A3F4AFFU);
            Panel(draw, Skin(-Top, a, Radius), Skin(-Top, b, Radius), Skin(-Top, b, 0.0), Skin(-Top, a, 0.0), 0x14181EFFU);
        }
        for (int fin = 0; fin < 4; ++fin) // Four fins like waffles, then the two pins that the arms hold.
        {
            Fin(draw, Turn * (fin + 0.5) / 4.0);
        }
        for (double const angle : {0.25 * Turn, 0.75 * Turn})
        {
            Box(draw, Skin(Pins, angle, Radius + 0.8), {1.6, 1.6, 2.6}, 0xE8D8CCFFU);
        }
        for (int motor = 0; motor < 13; ++motor) // Three motors in the middle, ten around them.
        {
            double const angle = Turn * (motor < 3 ? motor / 3.0 : (motor - 3) / 10.0);
            double const out = motor < 3 ? 1.1 : 3.4;
            Cone(draw, Skin(-Top, angle, out), 0.45, 0.85, 2.0);
        }
    }
    void Fin(PpokitDraw const& draw, double angle) const
    {
        Point const outward = std::cos(angle) * across_ + Point{0.0, 0.0, std::sin(angle)};
        Point const aside = std::cos(angle + 0.5 * 3.141592653589793) * across_
            + Point{0.0, 0.0, std::sin(angle + 0.5 * 3.141592653589793)};
        Point const root = centre_ + 28.0 * axis_ + Radius * outward;
        constexpr double Wide = 2.6;
        constexpr double Long = 5.2;
        Point const thick = 1.1 * axis_;
        for (int i = 0; i <= 5; ++i)
        {
            Point const a = root + (Wide * (2.0 * i / 5.0 - 1.0)) * aside + 0.6 * outward;
            Panel(draw, a, a + Long * outward, a + Long * outward + thick, a + thick, 0x6D6A74FFU);
            Point const b = root + (0.6 + Long * i / 5.0) * outward;
            Panel(draw, b - Wide * aside, b + Wide * aside, b + Wide * aside + thick, b - Wide * aside + thick, 0x8C7672FFU);
        }
    }
    void Cone(PpokitDraw const& draw, Point from, double narrow, double wide, double length) const
    {
        constexpr int Sides = 12;
        Point const to = from - length * axis_;
        for (int side = 0; side < Sides; ++side)
        {
            double const a = 6.283185307179586 * side / Sides;
            double const b = 6.283185307179586 * (side + 1) / Sides;
            Point const one = std::cos(a) * across_ + Point{0.0, 0.0, std::sin(a)};
            Point const two = std::cos(b) * across_ + Point{0.0, 0.0, std::sin(b)};
            Panel(draw, from + narrow * one, from + narrow * two, to + wide * two, to + wide * one,
                Glow(Blend(0x20252EU, 0x8A6A5EU, std::max(0.0, -std::cos(a))), 1.0));
        }
    }

    /** @brief Three jets that melt into one: a wide glow, an orange body, a white heart with its shock diamonds. */
    void Flame(Canvas const& canvas, double thrust) const
    {
        double const strong = std::min(1.0, 0.35 + 0.6 * thrust);
        double const flicker = 1.0 + 0.05 * std::sin(61.0 * clock_) + 0.04 * std::sin(97.0 * clock_);
        double const length = (14.0 + 19.0 * thrust) * flicker;
        constexpr int Beads = 90;
        struct Layer { double reach, from, to, strength; std::uint32_t near, far; };
        constexpr std::array<Layer, 3> Layers{{{1.0, 2.6, 6.2, 0.05, 0xFF9A50U, 0xE0502AU}, {0.85, 2.2, 3.2, 0.10, 0xFFC27AU, 0xFF7A35U},
            {0.55, 1.7, 0.5, 0.26, 0xFFFFFFU, 0xFFE3B0U}}};
        for (Layer const& layer : Layers)
        {
            for (int bead = Beads; bead >= 0; --bead)
            {
                double const far = static_cast<double>(bead) / Beads;
                double const waver = 0.5 * far * std::sin(23.0 * clock_ - 9.0 * far);
                Point const place = Skin(-Top - 2.0 - length * layer.reach * far, 0.0, waver);
                Pixel const at = Project(place);
                if (!at.visible) continue;
                double const size = at.scale * Mix(layer.from, layer.to, far);
                canvas.Circle(at.x, at.y, static_cast<float>(size), true,
                    Glow(Blend(layer.near, layer.far, far), layer.strength * strong * (1.0 - far)));
            }
        }
        for (int diamond = 0; diamond < 5; ++diamond)
        {
            Pixel const at = Project(Skin(-Top - 4.5 - 3.4 * diamond, 0.0, 0.0));
            if (at.visible) Halo(canvas, at.x, at.y, (2.6 - 0.35 * diamond) * at.scale, 0xFFFFFFU, 2.4 * strong * (1.0 - 0.17 * diamond));
        }
        Pixel const root = Project(Skin(-Top - 5.0, 0.0, 0.0));
        if (root.visible) Halo(canvas, root.x, root.y, 48.0 * root.scale, 0xFF9A5AU, 1.2 * strong);
    }

    /** @brief The blast on the ground, near the end: it rolls away on both sides, lit by the flame. */
    void Smoke(Canvas const& canvas, double side, double height, double thrust) const
    {
        double const near = std::clamp((110.0 - height) / 80.0, 0.0, 1.0) * std::min(1.0, thrust + 0.35);
        if (near <= 0.0) return;
        constexpr int Puffs = 90;
        for (int puff = 0; puff < Puffs; ++puff)
        {
            double const age = std::fmod(Scatter(puff, 0.618) + 0.14 * clock_, 1.0);
            double const way = puff % 2 == 0 ? 1.0 : -1.0;
            double const rise = 22.0 * age * age * Scatter(puff, 0.43);
            Pixel const at = Project({side + way * (4.0 + 88.0 * age), Ground + 3.0 + rise + 4.0 * Scatter(puff, 0.7548),
                24.0 * (Scatter(puff, 0.31) - 0.3)});
            if (!at.visible) continue;
            double const size = at.scale * (6.0 + 17.0 * age);
            std::uint32_t const colour = Blend(0xFFD0A0U, puff % 3 == 0 ? 0x6E6872U : 0xB99C94U, 2.2 * age);
            double const strength = 0.34 * near * std::min(1.0, 8.0 * age) * (1.0 - age);
            Puff(canvas, at.x, at.y, size, 0.8 * size, colour, strength);
        }
    }

    /** @brief Thin lines of air that rush past: they tell the speed. */
    void Streaks(Canvas const& canvas, double height, double fall) const
    {
        double const strength = std::clamp((height - 60.0) / 200.0, 0.0, 1.0) * std::clamp(fall / 60.0, 0.0, 1.0);
        for (int i = 0; i < 40; ++i)
        {
            double const x = std::fmod(0.7548 * i, 1.0) * width_;
            double const y = std::fmod(0.5698 * i + height * (0.006 + 0.004 * (i % 3)), 1.0) * 1.2 - 0.1;
            float const top = static_cast<float>(y * height_);
            canvas.Line(static_cast<float>(x), top, static_cast<float>(x), top + static_cast<float>((0.03 + 0.015 * (i % 4)) * height_),
                i % 3 == 0 ? 2.0F : 1.0F, Glow(0xDCE9F5U, 0.22 * strength));
        }
    }

    void Words(Canvas const& canvas, double side, double height, double thrust, double end) const
    {
        // The letters of the viewer are sharp at multiples of 10.
        float const small = 10.0F * std::max(1.0F, std::floor(canvas.Height() / 500.0F));
        float const big = 3.0F * small;
        float const left = canvas.Width() - 17.0F * small;
        auto const line = [&](float row, char const* name, char const* format, double value) {
            std::array<char, 48> text{};
            std::snprintf(text.data(), text.size(), format, value);
            canvas.Text(name, left, row * small, small, 0xD5DDE8B0U);
            canvas.Text(text.data(), left, (row + 1.4F) * small, big, 0xFFFFFFFFU);
        };
        auto const bar = [&](float row, char const* name, double part, PpokitColor colour) {
            float const wide = 14.0F * small;
            canvas.Text(name, left, row * small, small, 0xD5DDE8B0U);
            canvas.Rectangle(left, (row + 1.5F) * small, wide, 0.4F * small, true, 0xFFFFFF38U);
            canvas.Rectangle(left, (row + 1.5F) * small, wide * static_cast<float>(std::clamp(part, 0.0, 1.0)), 0.4F * small,
                true, colour);
        };
        line(2.8F, "HEIGHT", "%.0f m", std::max(0.0, height));
        line(8.6F, "SPEED", "%.0f m/s", std::abs(Value(frame_, Speed)));
        line(14.4F, "TO THE ARMS", "%.1f m", std::abs(side));
        line(20.2F, "TILT", "%.0f deg", std::abs(Value(frame_, Tilt)));
        bar(26.0F, "MOTOR", thrust / 1.9, 0xFFB070FFU);
        bar(29.4F, "FUEL", Value(frame_, Fuel), 0xFFFFFFFFU);
        if (end == 0.0) return;
        std::string const text = end > 0.0 ? "CAUGHT" : "LOST";
        float const size = 8.0F * small;
        canvas.Text(text, 0.5F * (canvas.Width() - canvas.TextWidth(text, size)), 0.1F * canvas.Height(), size,
            end > 0.0 ? 0xFFFFFFFFU : 0xFF8A6AFFU);
    }

    Frame frame_;
    Frame before_;
    Clock::time_point received_{};
    double clock_ = 0.0;
    double width_ = 1.0;
    double height_ = 1.0;
    double focal_ = 1.0;
    Point eye_{};
    Point ahead_{};
    Point right_{};
    Point above_{};
    Point centre_{};
    Point axis_{};
    Point across_{};
};

} // namespace

PPOKIT_COMPONENTS(BoosterWatch)
PPOKIT_VIEWS(BoosterView)
