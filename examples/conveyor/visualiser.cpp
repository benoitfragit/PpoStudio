// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#include "parts.hpp"

#include "ppokit/view/sdk.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>

using ppokit::view::Canvas;
using ppokit::view::Frame;

constexpr std::size_t PartValues = 6;
constexpr std::size_t AllParts = PartValues * parts::PartsPerEpisode;

class ConveyorWatch final : public ppokit::sdk::Component
{
public:
    static ppokit::sdk::Manifest Describe()
    {
        ppokit::sdk::Manifest manifest("conveyor_watch", 1);
        manifest.Input("belt", {8}).Input("bins", {parts::Bins}).Input("right", {parts::Bins});
        manifest.Input("parts", {AllParts}).Input("camera", {parts::Pixels});
        manifest.Observer();
        manifest.Integer("port", 47000, 1024, 65535).Number("rate", 60.0, 1.0, 240.0);
        return manifest;
    }

    ConveyorWatch(ppokit::sdk::Config const& config, ppokit::sdk::Shapes const& /*shapes*/, std::uint64_t /*seed*/)
        : sender_(config, {{"belt", 8}, {"bins", parts::Bins}, {"right", parts::Bins}, {"parts", AllParts},
                              {"camera", parts::Pixels}})
    {
    }

    void Forward(ppokit::sdk::Call const& call) override { sender_.Send(call); }

private:
    ppokit::view::FrameSender sender_;
};

class ConveyorView final
{
public:
    static char const* Name() { return "conveyor"; }

    explicit ConveyorView(std::string const& /*config*/) {}

    void Receive(Frame const& frame)
    {
        auto const now = Clock::now();
        // Between two steps the belt slides: it needs the time the game takes for one.
        if (frame_.Find("belt") != nullptr) stepTime_ = std::clamp(Since(received_), 0.02F, 0.5F);
        frame_ = frame;
        received_ = now;
    }

    void Input(PpokitViewInput const& /*input*/) {}

    void Render(Canvas const& canvas)
    {
        canvas.Clear(0x10141BFFU);
        if (frame_.Find("belt") == nullptr) return;
        // The belt fills the top of the window, the bins and the camera the bottom.
        scale_ = std::min(canvas.Width() * 0.92F / ViewLength, canvas.Height() * 0.36F / parts::Height);
        left_ = (canvas.Width() - scale_ * ViewLength) / 2.0F;
        top_ = canvas.Height() * 0.12F;
        // The picture shown is one step late, so that it can slide to the last one.
        late_ = Belt(Speed) * (1.0F - std::min(Since(received_) / stepTime_, 1.0F));
        if (Belt(Steps) < 1.0F) late_ = 0.0F;

        canvas.Text("Conveyor", left_, canvas.Height() * 0.035F, canvas.Height() * 0.045F, White);
        DrawBelt(canvas);
        DrawBins(canvas);
        DrawParts(canvas);
        DrawCamera(canvas);
    }

private:
    using Clock = std::chrono::steady_clock;
    enum BeltValue : std::size_t { Travelled, Speed, Gate, Outcome, Choice, Truth, SinceDrop, Steps };
    struct Point { float x; float y; };

    static constexpr PpokitColor White = 0xE8ECF3FFU;
    static constexpr PpokitColor Grey = 0x8792A5FFU;
    static constexpr PpokitColor Green = 0x4FD18BFFU;
    static constexpr PpokitColor Red = 0xFF6B5EFFU;
    // The belt drawn, in pixels of the camera: before the picture, the picture, then the gate.
    static constexpr float Before = 34.0F;
    static constexpr float ViewLength = Before + parts::Gate + 4.0F;

    float Belt(BeltValue value) const { return frame_.Value("belt", 0, value, 0.0F); }
    static float Since(Clock::time_point time) { return std::chrono::duration<float>(Clock::now() - time).count(); }

    float X(float belt) const { return left_ + (belt + Before) * scale_; }
    float Y(float belt) const { return top_ + belt * scale_; }

    static PpokitColor Shade(float light, float opacity = 1.0F)
    {
        auto const level = static_cast<std::uint32_t>(255.0F * std::clamp(light, 0.0F, 1.0F));
        auto const alpha = static_cast<std::uint32_t>(255.0F * std::clamp(opacity, 0.0F, 1.0F));
        return (level << 24U) | (level << 16U) | (std::min(255U, level + 8U) << 8U) | alpha;
    }

    Point BinCentre(Canvas const& canvas, int bin) const
    {
        float const first = canvas.Width() * 0.46F;
        float const step = (left_ + scale_ * ViewLength - first) / parts::Bins;
        return {first + (static_cast<float>(bin) + 0.5F) * step, canvas.Height() * 0.76F};
    }
    float BinSize(Canvas const& canvas) const
    {
        return 0.42F * (left_ + scale_ * ViewLength - canvas.Width() * 0.46F) / parts::Bins;
    }

    void DrawBelt(Canvas const& canvas) const
    {
        float const height = parts::Height * scale_;
        float const end = X(parts::Gate);
        canvas.Rectangle(left_, top_, end - left_, height, true, 0x2A3039FFU);
        // The seams move with the belt.
        float const travelled = Belt(Travelled) - late_;
        for (float seam = std::fmod(travelled, 16.0F) + 8.0F - 48.0F; seam < parts::Gate; seam += 16.0F)
        {
            if (seam > -Before) canvas.Line(X(seam), top_, X(seam), top_ + height, 2.0F, 0x3C4552FFU);
        }
        canvas.Rectangle(left_, top_ - 0.8F * scale_, end - left_, 0.8F * scale_, true, 0x56606FFFU);
        canvas.Rectangle(left_, top_ + height, end - left_, 0.8F * scale_, true, 0x56606FFFU);
        // What the camera sees.
        canvas.Rectangle(X(0.0F), top_, parts::Width * scale_, height, true, 0x6FB7FF1CU);
        canvas.Rectangle(X(0.0F), top_, parts::Width * scale_, height, false, 0x6FB7FFFFU);
        canvas.Text("camera", X(0.6F), top_ + 0.6F * scale_, canvas.Height() * 0.028F, 0x6FB7FFFFU);
    }

    // A part of any size: its shape is cut in thin horizontal strips.
    void DrawPart(Canvas const& canvas, parts::Kind kind, bool defect, Point centre, float angle, float size,
        float light) const
    {
        float const strip = 1.0F;
        float const reach = parts::Reach * size;
        float const cosine = std::cos(angle) / size;
        float const sine = std::sin(angle) / size;
        for (float dy = -reach; dy <= reach; dy += strip)
        {
            float start = 0.0F;
            bool inside = false;
            for (float dx = -reach; dx <= reach + strip; dx += strip)
            {
                bool const metal = dx <= reach
                    && parts::Distance(kind, defect, cosine * dx + sine * dy, cosine * dy - sine * dx) < 0.0F;
                if (metal && !inside) start = dx;
                if (!metal && inside)
                {
                    canvas.Rectangle(centre.x + start, centre.y + dy, dx - start, strip, true,
                        Shade(light - 0.16F * dy / reach));
                }
                inside = metal;
            }
        }
    }

    void DrawParts(Canvas const& canvas) const
    {
        for (std::size_t part = 0; part < parts::PartsPerEpisode; ++part)
        {
            auto const value = [&](std::size_t index) { return frame_.Value("parts", 0, PartValues * part + index, 0.0F); };
            float const x = value(0) - late_;
            if (x < parts::Reach - Before) continue;
            Point centre{X(x), Y(value(1))};
            float size = value(3) * scale_;
            bool const dropping = value(0) >= parts::Gate && value(0) - Belt(Speed) < parts::Gate;
            if (dropping)
            {
                // It drops in the bin the gate has chosen, while the belt moves by one step.
                float const fall = std::min(Since(received_) / stepTime_, 1.0F);
                Point const bin = BinCentre(canvas, static_cast<int>(Belt(Choice)));
                centre = {centre.x + (bin.x - centre.x) * fall, centre.y + (bin.y - centre.y) * fall * fall};
                size += (BinSize(canvas) / 14.0F - size) * fall;
            }
            else if (value(0) >= parts::Gate) continue;
            DrawPart(canvas, static_cast<parts::Kind>(static_cast<int>(value(4))), value(5) > 0.5F, centre, value(2), size, 0.8F);
        }
    }

    void DrawBins(Canvas const& canvas) const
    {
        static constexpr std::array<char const*, parts::Bins> Names{"screws", "nuts", "washers", "gears", "defects"};
        float const half = BinSize(canvas);
        float const text = std::min(canvas.Height() * 0.032F, half * 0.42F);
        int const gate = static_cast<int>(Belt(Gate));
        // The gate, and the way it opens.
        Point const door{X(parts::Gate), Y(0.5F * parts::Height)};
        Point const target = BinCentre(canvas, gate);
        canvas.Line(door.x, top_, door.x, top_ + parts::Height * scale_, 5.0F, 0xFFC857FFU);
        canvas.Line(door.x, top_ + parts::Height * scale_, target.x, target.y - half, 5.0F, 0xFFC85780U);
        int total = 0;
        int right = 0;
        for (int bin = 0; bin < parts::Bins; ++bin)
        {
            Point const centre = BinCentre(canvas, bin);
            auto const index = static_cast<std::size_t>(bin);
            bool const dropped = Belt(Outcome) != 0.0F && static_cast<int>(Belt(Choice)) == bin && Belt(SinceDrop) < 3.0F;
            PpokitColor const border = dropped ? (Belt(Outcome) > 0.0F ? Green : Red) : bin == gate ? 0xFFC857FFU : 0x56606FFFU;
            canvas.Rectangle(centre.x - half, centre.y - half, 2.0F * half, 2.0F * half, true, 0x1B212BFFU);
            for (float line = 0.0F; line < 3.0F; line += 1.0F)
                canvas.Rectangle(centre.x - half - line, centre.y - half - line, 2.0F * (half + line), 2.0F * (half + line), false, border);
            if (bin == parts::Reject) DrawPart(canvas, parts::Gear, true, {centre.x, centre.y - 0.15F * half}, 0.6F, half / 14.0F, 0.45F);
            else DrawPart(canvas, static_cast<parts::Kind>(bin), false, {centre.x, centre.y - 0.15F * half}, 0.6F, half / 14.0F, 0.45F);
            std::string const count = std::to_string(static_cast<int>(frame_.Value("bins", 0, index, 0.0F)));
            canvas.Text(count, centre.x + half - canvas.TextWidth(count, 1.3F * text) - 0.12F * half,
                centre.y + half - 1.45F * text, 1.3F * text, White);
            canvas.Text(Names[index], centre.x - canvas.TextWidth(Names[index], text) / 2.0F, centre.y + half + 0.35F * text, text, Grey);
            total += static_cast<int>(frame_.Value("bins", 0, index, 0.0F));
            right += static_cast<int>(frame_.Value("right", 0, index, 0.0F));
        }
        std::string const score = std::to_string(right) + " right out of " + std::to_string(total);
        float const size = canvas.Height() * 0.036F;
        canvas.Text(score, left_ + scale_ * ViewLength - canvas.TextWidth(score, size), canvas.Height() * 0.04F, size,
            right == total ? Green : Red);
    }

    // The last picture the network received, pixel by pixel.
    void DrawCamera(Canvas const& canvas) const
    {
        float const pixel = std::floor(std::min(canvas.Width() * 0.36F / parts::Width, canvas.Height() * 0.3F / parts::Height));
        float const top = canvas.Height() * 0.62F;
        canvas.Text("What the AI sees: 40 x 24 pixels", left_, top - canvas.Height() * 0.045F, canvas.Height() * 0.03F, 0x6FB7FFFFU);
        for (int row = 0; row < parts::Height; ++row)
        {
            for (int column = 0; column < parts::Width; ++column)
            {
                float const light = frame_.Value("camera", 0, static_cast<std::size_t>(row * parts::Width + column), 0.0F);
                canvas.Rectangle(left_ + pixel * static_cast<float>(column), top + pixel * static_cast<float>(row), pixel, pixel,
                    true, Shade(light));
            }
        }
    }

    Frame frame_;
    Clock::time_point received_{};
    float stepTime_ = 0.25F;
    float scale_ = 1.0F;
    float left_ = 0.0F;
    float top_ = 0.0F;
    float late_ = 0.0F;
};

PPOKIT_COMPONENTS(ConveyorWatch)
PPOKIT_VIEWS(ConveyorView)
