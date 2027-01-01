// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#include "plates.hpp"

#include "ppokit/view/sdk.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

using ppokit::view::Canvas;
using ppokit::view::Frame;

class PlatesWatch final : public ppokit::sdk::Component
{
public:
    static ppokit::sdk::Manifest Describe()
    {
        ppokit::sdk::Manifest manifest("plates_watch", 1);
        manifest.Input("image", {plates::Packed}).Input("reading", {plates::Digits}).Input("reference", {plates::Digits});
        manifest.Observer();
        manifest.Integer("port", 47000, 1024, 65535).Number("rate", 60.0, 1.0, 240.0);
        return manifest;
    }

    PlatesWatch(ppokit::sdk::Config const& config, ppokit::sdk::Shapes const& /*shapes*/, std::uint64_t /*seed*/)
        : sender_(config, {{"image", plates::Packed}, {"reading", plates::Digits}, {"reference", plates::Digits}}, 1)
    {
    }

    void Forward(ppokit::sdk::Call const& call) override { sender_.Send(call); }

private:
    ppokit::view::FrameSender sender_;
};

class PlatesView final
{
public:
    static char const* Name() { return "plates"; }

    explicit PlatesView(std::string const& /*config*/) { runs_.reserve(plates::Pixels); }

    void Receive(Frame const& frame)
    {
        auto const* image = frame.Find("image");
        auto const* reading = frame.Find("reading");
        auto const* reference = frame.Find("reference");
        if (frame.agents != 1 || !Fits(image, plates::Packed) || !Fits(reading, plates::Digits)
            || !Fits(reference, plates::Digits)) return;

        // A bad UDP frame must leave the last complete picture and its two labels together.
        for (auto const* port : {reading, reference})
            for (std::size_t i = 0; i < plates::Digits; ++i)
                if (!Integer(port->values[i], -1.F, i < 3 ? 25.F : 9.F)) return;
        for (float value : image->values)
            if (!Integer(value, 0.F, 16777215.F)) return;

        Decode(image->values);
        for (std::size_t i = 0; i < plates::Digits; ++i)
        {
            reading_[i] = Character(i, reading->values[i]);
            reference_[i] = Character(i, reference->values[i]);
        }
    }

    void Input(PpokitViewInput const& /*input*/) {}

    void Render(Canvas const& canvas) const
    {
        canvas.Clear(0x10141BFFU);
        // Lay out the picture and both lines in units of one camera pixel.
        float const scale = 0.9F * std::min(canvas.Width() / plates::Width, canvas.Height() / 202.F);
        if (scale <= 0.F) return;
        float const left = (canvas.Width() - plates::Width * scale) / 2.F;
        float const top = (canvas.Height() - 202.F * scale) / 2.F;
        if (runs_.empty())
        {
            canvas.Text("Plate reader  /  waiting for a frame", left, top + 92.F * scale, 12.F * scale, White);
            return;
        }

        canvas.Text("Plate reader", left, top, 14.F * scale, White);
        for (Run const& run : runs_)
            canvas.Rectangle(left + run.x * scale, top + (20.F + run.y) * scale, run.length * scale, scale, true, run.color);

        canvas.Text("PPO reading", left, top + 143.F * scale, 11.F * scale, White);
        canvas.Text("Reference", left, top + 180.F * scale, 11.F * scale, Grey);
        std::size_t correct = 0;
        bool complete = true;
        for (std::size_t i = 0; i < plates::Digits; ++i)
        {
            bool const known = reading_[i] != '-' && reference_[i] != '-';
            bool const error = known && reading_[i] != reference_[i];
            if (known && !error) ++correct;
            complete = complete && known;
            float const x = left + (87.F + 33.F * static_cast<float>(i) + (i < 3 ? 0.F : 5.F)) * scale;
            Cell(canvas, x, top + 134.F * scale, scale, reading_[i], error ? Red : (known ? Green : Grey), error);
            Cell(canvas, x, top + 171.F * scale, scale, reference_[i], White, error);
        }
        std::string const score = complete ? std::to_string(correct) + "/7 correct" : "pending";
        float const size = 14.F * scale;
        canvas.Text(score, left + plates::Width * scale - canvas.TextWidth(score, size), top, size,
            complete ? (correct == plates::Digits ? Green : Red) : Grey);
    }

private:
    static constexpr PpokitColor White = 0xE8ECF3FFU;
    static constexpr PpokitColor Grey = 0xA6B2C4FFU;
    static constexpr PpokitColor Green = 0x4FD18BFFU;
    static constexpr PpokitColor Red = 0xFF8075FFU;

    static bool Fits(Frame::Port const* port, std::size_t size)
    {
        return port && port->size == size && port->values.size() == size;
    }

    static bool Integer(float value, float low, float high)
    {
        return value >= low && value <= high && value == std::trunc(value);
    }

    static char Character(std::size_t i, float value)
    {
        return value < 0.F ? '-' : static_cast<char>((i < 3 ? 'A' : '0') + static_cast<int>(value));
    }

    static void Cell(Canvas const& canvas, float x, float y, float scale, char letter, PpokitColor color, bool error)
    {
        std::string const text(1, letter);
        float const size = 20.F * scale;
        float const width = 30.F * scale;
        canvas.Rectangle(x, y, width, width, true, error ? 0x49252BFFU : 0x202935FFU);
        if (error) canvas.Rectangle(x, y + 28.F * scale, width, 2.F * scale, true, Red);
        canvas.Text(text, x + (width - canvas.TextWidth(text, size)) / 2.F, y + 5.F * scale, size, color);
    }

    struct Run
    {
        std::uint16_t x, y, length;
        PpokitColor color;
    };

    // Three inverted grey levels per float, low byte first. Cache equal neighbours as
    // one rectangle so a paused replay never has to unpack the image again.
    void Decode(std::vector<float> const& image)
    {
        runs_.clear();
        for (std::size_t i = 0; i < plates::Pixels; ++i)
        {
            auto const packed = static_cast<std::uint32_t>(image[i / 3]);
            auto const grey = 255U - ((packed >> (8 * (i % 3))) & 255U);
            PpokitColor const color = grey * 0x01010100U | 0xFFU;
            auto const x = static_cast<std::uint16_t>(i % plates::Width);
            if (x != 0 && runs_.back().color == color)
                ++runs_.back().length;
            else
                runs_.push_back({x, static_cast<std::uint16_t>(i / plates::Width), 1, color});
        }
    }

    std::vector<Run> runs_;
    std::array<char, plates::Digits> reading_{};
    std::array<char, plates::Digits> reference_{};
};

PPOKIT_COMPONENTS(PlatesWatch)
PPOKIT_VIEWS(PlatesView)
