// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#include "ppokit/view/sdk.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <string>

using ppokit::view::Canvas;
using ppokit::view::Frame;

constexpr int Walls = 12;

class StormWatch final : public ppokit::sdk::Component
{
public:
    static ppokit::sdk::Manifest Describe()
    {
        ppokit::sdk::Manifest manifest("storm_watch", 1);
        manifest.Input("ship", {5}).Input("gaps", {Walls});
        manifest.Observer();
        manifest.Integer("port", 47000, 1024, 65535).Number("rate", 60.0, 1.0, 240.0);
        return manifest;
    }

    StormWatch(ppokit::sdk::Config const& config, ppokit::sdk::Shapes const& /*shapes*/, std::uint64_t /*seed*/)
        : sender_(config, {{"ship", 5}, {"gaps", Walls}})
    {
    }

    void Forward(ppokit::sdk::Call const& call) override { sender_.Send(call); }

private:
    ppokit::view::FrameSender sender_;
};

class StormView final
{
public:
    static char const* Name() { return "storm"; }

    explicit StormView(std::string const& /*config*/) {}

    void Receive(Frame const& frame)
    {
        before_ = frame_;
        frame_ = frame;
        received_ = Clock::now();
        if (Ship(frame_, Light) > 0.5F) flash_ = received_;
        if (Ship(frame_, Travelled) < Ship(before_, Travelled)) before_ = frame_;
    }

    void Input(PpokitViewInput const& /*input*/) {}

    void Render(Canvas const& canvas)
    {
        canvas.Clear(0x05070DFFU);
        if (frame_.Find("ship") == nullptr) return;

        // The game has 10 steps a second: between two of them, slide from the last picture to the new one.
        float const part = std::min(Since(received_) / 0.1F, 1.0F);
        auto const smooth = [&](ShipValue value) {
            return Ship(before_, value) + (Ship(frame_, value) - Ship(before_, value)) * part;
        };
        float const place = smooth(Place);
        float const travelled = smooth(Travelled);
        float const light = std::exp(-4.0F * Since(flash_));
        float const end = Ship(frame_, End);
        unit_ = std::min(canvas.Width() / 2.0F, canvas.Height() / 1.3F);
        middle_ = canvas.Width() / 2.0F;
        horizon_ = 16.0F * std::floor(canvas.Height() * 0.0225F);
        camera_ = 0.75F * place;

        Sky(canvas, light);
        Floor(canvas, travelled, light);
        for (int wall = Walls - 1; wall >= 0; --wall)
        {
            float const distance = static_cast<float>(wall + 1) - travelled;
            if (distance > -0.12F && distance < 5.0F) Wall(canvas, wall, distance, light);
        }
        if (end < 0.0F) Explosion(canvas, place);
        else Plane(canvas, place, smooth(Speed));

        int const passed = static_cast<int>(Ship(frame_, Travelled)) - (end < 0.0F ? 1 : 0);
        std::string const text = end < 0.0F ? "CRASH" : end > 0.0F ? "ARRIVED" : "";
        canvas.Text("Walls " + std::to_string(passed) + " / " + std::to_string(Walls), 24.0F, 20.0F, 28.0F, 0xE6E9EFFFU);
        canvas.Text(text, middle_ - canvas.TextWidth(text, 64.0F) / 2.0F, canvas.Height() * 0.16F, 64.0F,
            end < 0.0F ? 0xFF5A4FFFU : 0x5CF2B8FFU);
    }

private:
    using Clock = std::chrono::steady_clock;
    enum ShipValue : std::size_t { Place, Speed, Travelled, Light, End };
    struct Point { float x; float y; };

    static float Ship(Frame const& frame, ShipValue value) { return frame.Value("ship", 0, value, 0.0F); }
    static float Since(Clock::time_point time) { return std::chrono::duration<float>(Clock::now() - time).count(); }

    // A colour whose strength goes from 0 (invisible) to 1.
    static PpokitColor Glow(std::uint32_t rgb, float strength)
    {
        return (rgb << 8U) | static_cast<std::uint32_t>(255.0F * std::clamp(strength, 0.0F, 1.0F));
    }

    // Perspective: what is far away is small and close to the horizon. The ship is at distance 0.
    Point At(float x, float height, float distance) const
    {
        float const scale = unit_ / (0.95F + 1.7F * std::max(distance, -0.25F));
        return {middle_ + (x - camera_) * scale, horizon_ + (0.7F - height) * scale};
    }

    static void Panel(Canvas const& canvas, Point a, Point b, Point c, Point d, PpokitColor colour)
    {
        canvas.Triangle(a.x, a.y, b.x, b.y, c.x, c.y, colour);
        canvas.Triangle(a.x, a.y, c.x, c.y, d.x, d.y, colour);
    }

    static void Neon(Canvas const& canvas, Point a, Point b, std::uint32_t rgb, float strength)
    {
        canvas.Line(a.x, a.y, b.x, b.y, 9.0F, Glow(rgb, 0.18F * strength));
        canvas.Line(a.x, a.y, b.x, b.y, 2.5F, Glow(rgb, strength));
    }

    void Sky(Canvas const& canvas, float light) const
    {
        for (int i = 0; i < 16; ++i)
        {
            float const height = horizon_ / 16.0F;
            float const low = static_cast<float>(i) / 15.0F;
            canvas.Rectangle(0.0F, height * static_cast<float>(i), canvas.Width(), height, true,
                Glow(0x7F8CFFU, 0.16F * low * low + light * (0.25F + 0.4F * low)));
        }
        if (light < 0.3F) return;
        Point last{middle_ + 0.5F * unit_, 0.0F};
        for (int i = 1; i <= 7; ++i)
        {
            Point const next{last.x + (i % 2 == 0 ? 0.1F : -0.14F) * unit_, horizon_ * static_cast<float>(i) / 7.0F};
            Neon(canvas, last, next, 0xFFFFFFU, light);
            last = next;
        }
    }

    void Floor(Canvas const& canvas, float travelled, float light) const
    {
        float const strength = 0.22F + 0.5F * light;
        for (int i = -4; i <= 4; ++i)
        {
            float const x = 0.3F * static_cast<float>(i);
            Neon(canvas, At(x, 0.0F, -0.25F), At(x, 0.0F, 6.0F), 0x7B4DFFU, strength);
        }
        for (int i = 0; i < 24; ++i)
        {
            float const distance = 0.25F * static_cast<float>(i) - std::fmod(travelled, 0.25F);
            Neon(canvas, At(-1.2F, 0.0F, distance), At(1.2F, 0.0F, distance), 0x7B4DFFU, strength);
        }
    }

    // The walls stay faintly visible for us. The AI only sees them during the flash.
    void Wall(Canvas const& canvas, int wall, float distance, float light) const
    {
        float const gap = frame_.Value("gaps", 0, static_cast<std::size_t>(wall), 0.0F);
        float const fade = std::clamp(1.3F - distance / 4.0F, 0.0F, 1.0F);
        bool const shown = wall < (static_cast<int>(Ship(frame_, Travelled)) / 3 + 1) * 3;
        float const lit = shown ? light : 0.0F;
        for (int side = -1; side <= 1; side += 2)
        {
            float const edge = gap + 0.25F * static_cast<float>(side);
            float const border = 1.2F * static_cast<float>(side);
            Point const bottomIn = At(edge, 0.0F, distance);
            Point const topIn = At(edge, 0.5F, distance);
            Point const topOut = At(border, 0.5F, distance);
            Point const bottomOut = At(border, 0.0F, distance);
            Panel(canvas, bottomIn, topIn, topOut, bottomOut, Glow(0x2C6BFFU, fade * (0.12F + 0.6F * lit)));
            Neon(canvas, topIn, topOut, 0x58C7FFU, fade * (0.25F + 0.75F * lit));
            Neon(canvas, bottomIn, topIn, 0x58C7FFU, fade * (0.35F + 0.65F * lit));
        }
    }

    void Plane(Canvas const& canvas, float place, float speed) const
    {
        float const tilt = std::clamp(speed * 0.7F, -0.12F, 0.12F);
        Point const nose = At(place + speed * 0.5F, 0.12F, 0.12F);
        Point const tail = At(place, 0.17F, -0.08F);
        Point const left = At(place - 0.15F, 0.1F + tilt, -0.1F);
        Point const right = At(place + 0.15F, 0.1F - tilt, -0.1F);
        float const flame = 0.05F + 0.02F * std::sin(60.0F * Since(flash_));
        canvas.Circle(tail.x, tail.y + 0.06F * unit_, (flame + 0.05F) * unit_, true, Glow(0xFF8A3DU, 0.25F));
        canvas.Circle(tail.x, tail.y + 0.06F * unit_, flame * unit_, true, 0xFFC65CFFU);
        canvas.Triangle(nose.x, nose.y, left.x, left.y, tail.x, tail.y, 0xDCE8FFFFU);
        canvas.Triangle(nose.x, nose.y, right.x, right.y, tail.x, tail.y, 0x9DB4DDFFU);
        Neon(canvas, left, nose, 0x5CF2B8U, 0.9F);
        Neon(canvas, nose, right, 0x5CF2B8U, 0.9F);
    }

    void Explosion(Canvas const& canvas, float place) const
    {
        Point const centre = At(place, 0.15F, 0.0F);
        float const size = unit_ * (0.1F + 0.6F * std::min(Since(received_), 0.6F));
        for (int i = 0; i < 24; ++i)
        {
            float const angle = 2.4F * static_cast<float>(i);
            float const reach = size * (0.4F + 0.1F * static_cast<float>(i % 7));
            canvas.Circle(centre.x + reach * std::cos(angle), centre.y + reach * std::sin(angle), 0.035F * unit_, true,
                i % 2 == 0 ? 0xFFC65CFFU : 0xFF5A4FFFU);
        }
        canvas.Circle(centre.x, centre.y, 0.5F * size, true, 0xFF8A3D90U);
    }

    Frame frame_;
    Frame before_;
    Clock::time_point received_{};
    Clock::time_point flash_{};
    float unit_ = 1.0F;
    float middle_ = 0.0F;
    float horizon_ = 0.0F;
    float camera_ = 0.0F;
};

PPOKIT_COMPONENTS(StormWatch)
PPOKIT_VIEWS(StormView)
