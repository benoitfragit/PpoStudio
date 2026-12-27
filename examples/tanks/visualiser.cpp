// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file visualiser.cpp
 * @brief What the viewer shows: the four tanks, the two pumps and, on the right, level against set point.
 */
#include "plant.hpp"

#include "ppokit/view/sdk.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <initializer_list>
#include <string>

using ppokit::view::Canvas;
using ppokit::view::Frame;

constexpr std::size_t PlantValues = 24;
constexpr std::size_t HistoryValues = 4 * (plant::EpisodeSteps + 1);

class TanksWatch final : public ppokit::sdk::Component
{
public:
    static ppokit::sdk::Manifest Describe()
    {
        ppokit::sdk::Manifest manifest("tanks_watch", 1);
        manifest.Input("plant", {PlantValues}).Input("history", {HistoryValues});
        manifest.Observer();
        manifest.Integer("port", 47000, 1024, 65535).Number("rate", 30.0, 1.0, 240.0);
        return manifest;
    }

    TanksWatch(ppokit::sdk::Config const& config, ppokit::sdk::Shapes const& /*shapes*/, std::uint64_t /*seed*/)
        : sender_(config, {{"plant", PlantValues}, {"history", HistoryValues}})
    {
    }

    void Forward(ppokit::sdk::Call const& call) override { sender_.Send(call); }

private:
    ppokit::view::FrameSender sender_;
};

class TanksView final
{
public:
    static char const* Name() { return "tanks"; }

    explicit TanksView(std::string const& /*config*/) {}

    void Receive(Frame const& frame) { frame_ = frame; }

    void Input(PpokitViewInput const& /*input*/) {}

    void Render(Canvas const& canvas)
    {
        canvas.Clear(0x10141BFFU);
        if (frame_.Find("plant") == nullptr) return;
        // The picture is drawn on a sheet of 1000 x 600, scaled to fit the window above the replay's status line.
        float const height = canvas.Height() - 24.0F;
        unit_ = std::max(0.0F, std::min(canvas.Width() / 1000.0F, height / 600.0F));
        left_ = (canvas.Width() - 1000.0F * unit_) / 2.0F;
        top_ = (height - 600.0F * unit_) / 2.0F;

        Text(canvas, "Quadruple tank", 24.0F, 16.0F, 28.0F, White);
        Text(canvas, "Two pumps hold the two lower levels on their set points", 24.0F, 50.0F, 15.0F, Grey);
        std::string const error = "mean error " + Number(Plant(ErrorCm), 2) + " cm";
        TextRight(canvas, error, 976.0F, 18.0F, 26.0F, Plant(ErrorCm) < 1.5F ? Green : White);
        float const seconds = Plant(StepCount) * static_cast<float>(plant::DecisionSeconds);
        TextRight(canvas, "time " + Number(seconds, 0) + " s", 976.0F, 50.0F, 15.0F, Grey);

        DrawPipes(canvas);
        // Tank 3 drains into tank 1, tank 4 into tank 2.
        DrawTank(canvas, 3, UpperLeft, UpperTop);
        DrawTank(canvas, 4, UpperRight, UpperTop);
        DrawTank(canvas, 1, UpperLeft, LowerTop);
        DrawTank(canvas, 2, UpperRight, LowerTop);
        DrawPump(canvas, 1, PumpLeft);
        DrawPump(canvas, 2, PumpRight);
        DrawChart(canvas, 0, 92.0F);
        DrawChart(canvas, 1, 304.0F);
        DrawFooter(canvas);
    }

private:
    enum PlantValue : std::size_t
    {
        StepCount, H1, H2, H3, H4, M1, M2, M3, M4, Sp1, Sp2, V1, V2, Wear1, Wear2, Spill1, Spill2, Spill3, Spill4,
        Overflows, Energy, ErrorCm
    };

    static constexpr PpokitColor White = 0xE8ECF3FFU;
    static constexpr PpokitColor Grey = 0x8792A5FFU;
    static constexpr PpokitColor Green = 0x4FD18BFFU;
    static constexpr PpokitColor Red = 0xFF6B5EFFU;
    static constexpr PpokitColor Amber = 0xFFC857FFU;
    static constexpr PpokitColor Blue = 0x6FB7FFFFU;
    static constexpr PpokitColor Water = 0x2F7FD6FFU;
    static constexpr PpokitColor Steel = 0x56606FFFU;
    static constexpr PpokitColor Panel = 0x1B212BFFU;

    // Places on the sheet.
    static constexpr float UpperLeft = 100.0F;          // left edge of the left-hand tanks
    static constexpr float UpperRight = 330.0F;
    static constexpr float TankWidth = 112.0F;
    static constexpr float TankTall = 150.0F;
    static constexpr float UpperTop = 128.0F;
    static constexpr float LowerTop = 340.0F;
    static constexpr float PumpLeft = 62.0F;            // centre of pump 1
    static constexpr float PumpRight = 480.0F;
    static constexpr float PumpY = 536.0F;

    float Plant(PlantValue value) const { return frame_.Value("plant", 0, value, 0.0F); }

    float X(float x) const { return left_ + x * unit_; }
    float Y(float y) const { return top_ + y * unit_; }

    static std::string Number(float value, int digits)
    {
        char text[32];
        std::snprintf(text, sizeof(text), "%.*f", digits, static_cast<double>(value));
        return text;
    }

    void Text(Canvas const& canvas, std::string const& text, float x, float y, float size, PpokitColor color) const
    {
        canvas.Text(text, X(x), Y(y), size * unit_, color);
    }
    void TextRight(Canvas const& canvas, std::string const& text, float x, float y, float size, PpokitColor color) const
    {
        canvas.Text(text, X(x) - canvas.TextWidth(text, size * unit_), Y(y), size * unit_, color);
    }
    void TextCentre(Canvas const& canvas, std::string const& text, float x, float y, float size, PpokitColor color) const
    {
        canvas.Text(text, X(x) - canvas.TextWidth(text, size * unit_) / 2.0F, Y(y), size * unit_, color);
    }
    void Box(Canvas const& canvas, float x, float y, float width, float height, PpokitColor color) const
    {
        canvas.Rectangle(X(x), Y(y), width * unit_, height * unit_, true, color);
    }
    void Stroke(Canvas const& canvas, float x0, float y0, float x1, float y1, float thickness, PpokitColor color) const
    {
        canvas.Line(X(x0), Y(y0), X(x1), Y(y1), thickness * unit_, color);
    }

    // A pipe along straight pieces, with drops of water that move as fast as the flow.
    void Pipe(Canvas const& canvas, std::initializer_list<std::array<float, 2>> points, float flow) const
    {
        auto const* previous = points.begin();
        for (auto const* point = points.begin() + 1; point != points.end(); ++point, ++previous)
        {
            Stroke(canvas, (*previous)[0], (*previous)[1], (*point)[0], (*point)[1], 9.0F, Steel);
            canvas.Circle(X((*point)[0]), Y((*point)[1]), 4.5F * unit_, true, Steel);
        }
        if (flow <= 0.02F) return;
        float const spacing = 22.0F;
        float along = std::fmod(Plant(StepCount) * 7.0F * (0.3F + flow), spacing);
        previous = points.begin();
        for (auto const* point = points.begin() + 1; point != points.end(); ++point, ++previous)
        {
            float const dx = (*point)[0] - (*previous)[0];
            float const dy = (*point)[1] - (*previous)[1];
            float const length = std::hypot(dx, dy);
            for (; along < length; along += spacing)
            {
                canvas.Circle(X((*previous)[0] + dx * along / length), Y((*previous)[1] + dy * along / length),
                    (1.5F + 2.0F * flow) * unit_, true, Blue);
            }
            along -= length;
        }
    }

    void DrawPipes(Canvas const& canvas) const
    {
        float const flow1 = Plant(V1) / static_cast<float>(plant::MaximumVoltage) * Plant(Wear1);
        float const flow2 = Plant(V2) / static_cast<float>(plant::MaximumVoltage) * Plant(Wear2);
        float const leftCentre = UpperLeft + TankWidth / 2.0F;
        float const rightCentre = UpperRight + TankWidth / 2.0F;
        // Pump 1: up the left side, a little to tank 1, most of it across to tank 4.
        Pipe(canvas, {{PumpLeft, PumpY - 24.0F}, {PumpLeft, 312.0F}, {leftCentre - 34.0F, 312.0F},
            {leftCentre - 34.0F, LowerTop}}, 0.25F * flow1);
        Pipe(canvas, {{PumpLeft, 312.0F}, {PumpLeft, 96.0F}, {rightCentre - 34.0F, 96.0F},
            {rightCentre - 34.0F, UpperTop}}, flow1);
        // Pump 2: up the right side, a little to tank 2, most of it across to tank 3.
        Pipe(canvas, {{PumpRight, PumpY - 24.0F}, {PumpRight, 322.0F}, {rightCentre + 34.0F, 322.0F},
            {rightCentre + 34.0F, LowerTop}}, 0.25F * flow2);
        Pipe(canvas, {{PumpRight, 322.0F}, {PumpRight, 82.0F}, {leftCentre + 34.0F, 82.0F},
            {leftCentre + 34.0F, UpperTop}}, flow2);
        // The drains: upper tank into lower tank, lower tank into the reservoir.
        for (int column = 0; column < 2; ++column)
        {
            float const x = column == 0 ? leftCentre : rightCentre;
            float const upper = std::sqrt(std::max(Plant(column == 0 ? H3 : H4), 0.0F));
            float const lower = std::sqrt(std::max(Plant(column == 0 ? H1 : H2), 0.0F));
            Pipe(canvas, {{x, UpperTop + TankTall}, {x, LowerTop}}, upper);
            Pipe(canvas, {{x, LowerTop + TankTall}, {x, 530.0F}}, lower);
        }
        // The three-way valves: how each pump's water is shared.
        TextCentre(canvas, "20 %", 82.0F, 294.0F, 12.0F, Grey);
        TextCentre(canvas, "80 %", 82.0F, 210.0F, 12.0F, Grey);
        TextCentre(canvas, "20 %", 461.0F, 304.0F, 12.0F, Grey);
        TextCentre(canvas, "80 %", 461.0F, 210.0F, 12.0F, Grey);
        // The reservoir the pumps draw from.
        Box(canvas, 92.0F, 530.0F, 360.0F, 34.0F, 0x22446BFFU);
        Stroke(canvas, 92.0F, 530.0F, 452.0F, 530.0F, 2.0F, Blue);
        TextCentre(canvas, "reservoir", 272.0F, 539.0F, 14.0F, Grey);
        Pipe(canvas, {{92.0F, 552.0F}, {PumpLeft, 552.0F}, {PumpLeft, PumpY + 20.0F}}, flow1);
        Pipe(canvas, {{452.0F, 552.0F}, {PumpRight, 552.0F}, {PumpRight, PumpY + 20.0F}}, flow2);
    }

    void DrawTank(Canvas const& canvas, int tank, float x, float y) const
    {
        float const level = Plant(static_cast<PlantValue>(H1 + tank - 1));
        float const full = static_cast<float>(plant::TankHeight);
        float const water = TankTall * std::clamp(level / full, 0.0F, 1.0F);
        bool const spilling = Plant(static_cast<PlantValue>(Spill1 + tank - 1)) > 0.5F;
        Box(canvas, x, y, TankWidth, TankTall, Panel);
        Box(canvas, x, y + TankTall - water, TankWidth, water, Water);
        Box(canvas, x, y + TankTall - water, TankWidth, std::min(3.0F, water), Blue);
        // Graduations every 10 cm.
        for (int mark = 1; mark < 6; ++mark)
        {
            float const at = y + TankTall * (1.0F - 0.1F * static_cast<float>(mark) / full);
            Stroke(canvas, x, at, x + 9.0F, at, 1.0F, Grey);
        }
        PpokitColor const wall = spilling ? Red : Steel;
        Stroke(canvas, x, y, x, y + TankTall, 3.0F, wall);
        Stroke(canvas, x + TankWidth, y, x + TankWidth, y + TankTall, 3.0F, wall);
        Stroke(canvas, x - 1.0F, y + TankTall, x + TankWidth + 1.0F, y + TankTall, 3.0F, wall);
        Stroke(canvas, x, y, x + TankWidth, y, 1.0F, wall);
        if (tank <= 2)
        {
            // The set point: a dashed line across the tank and a mark beside it.
            float const target = Plant(tank == 1 ? Sp1 : Sp2);
            float const at = y + TankTall * (1.0F - target / full);
            for (float dash = 0.0F; dash < TankWidth; dash += 16.0F)
                Stroke(canvas, x + dash, at, x + std::min(dash + 9.0F, TankWidth), at, 2.5F, Amber);
            canvas.Triangle(X(x - 4.0F), Y(at), X(x - 14.0F), Y(at + 7.0F), X(x - 14.0F), Y(at - 7.0F), Amber);
        }
        std::string const name = "tank " + std::to_string(tank);
        Text(canvas, name, x + 8.0F, y + 6.0F, 15.0F, Grey);
        Text(canvas, Number(100.0F * level, 1) + " cm", x + 14.0F, y + 25.0F, 18.0F, White);
        if (spilling) TextCentre(canvas, "SPILLS", x + TankWidth / 2.0F, y + 52.0F, 16.0F, Red);
    }

    void DrawPump(Canvas const& canvas, int pump, float x) const
    {
        float const volts = Plant(pump == 1 ? V1 : V2);
        float const health = Plant(pump == 1 ? Wear1 : Wear2);
        canvas.Circle(X(x), Y(PumpY), 24.0F * unit_, true, Panel);
        canvas.Circle(X(x), Y(PumpY), 24.0F * unit_, false, White);
        float const turn = Plant(StepCount) * (0.3F + volts / 6.0F);
        for (int blade = 0; blade < 3; ++blade)
        {
            float const angle = turn + 2.0944F * static_cast<float>(blade);
            Stroke(canvas, x, PumpY, x + 17.0F * std::cos(angle), PumpY + 17.0F * std::sin(angle), 4.0F, Blue);
        }
        float const centre = pump == 1 ? x - 2.0F : x + 2.0F;
        TextCentre(canvas, "pump " + std::to_string(pump), centre, 566.0F, 13.0F, Grey);
        TextCentre(canvas, Number(volts, 1) + " V", centre, 581.0F, 17.0F, White);
        TextCentre(canvas, "health " + Number(100.0F * health, 0) + " %", pump == 1 ? 130.0F : 414.0F, 577.0F, 13.0F,
            health < 0.9F ? Amber : Grey);
    }

    // Level and set point of one lower tank over the episode.
    void DrawChart(Canvas const& canvas, int tank, float top) const
    {
        float const x = 548.0F;
        float const width = 428.0F;
        float const height = 198.0F;
        float const plotLeft = x + 40.0F;
        float const plotTop = top + 30.0F;
        float const plotWidth = width - 52.0F;
        float const plotHeight = height - 50.0F;
        float const ceiling = 0.35F;                    // m: the set points stay well below
        Box(canvas, x, top, width, height, Panel);
        Text(canvas, "tank " + std::to_string(tank + 1), x + 12.0F, top + 7.0F, 16.0F, White);
        Stroke(canvas, x + 92.0F, top + 16.0F, x + 112.0F, top + 16.0F, 3.0F, Blue);
        Text(canvas, "level", x + 118.0F, top + 9.0F, 13.0F, Grey);
        Stroke(canvas, x + 166.0F, top + 16.0F, x + 186.0F, top + 16.0F, 3.0F, Amber);
        Text(canvas, "set point", x + 192.0F, top + 9.0F, 13.0F, Grey);
        float const now = Plant(tank == 0 ? H1 : H2);
        float const target = Plant(tank == 0 ? Sp1 : Sp2);
        float const gap = 100.0F * (now - target);
        TextRight(canvas, (gap >= 0.0F ? "+" : "") + Number(gap, 1) + " cm", x + width - 12.0F, top + 7.0F, 16.0F,
            std::abs(gap) < 1.0F ? Green : White);
        for (int mark = 0; mark <= 3; ++mark)
        {
            float const level = 0.1F * static_cast<float>(mark);
            float const at = plotTop + plotHeight * (1.0F - level / ceiling);
            Stroke(canvas, plotLeft, at, plotLeft + plotWidth, at, 1.0F, 0x2F3744FFU);
            TextRight(canvas, std::to_string(10 * mark), plotLeft - 6.0F, at - 7.0F, 12.0F, Grey);
        }
        Text(canvas, "cm", x + 8.0F, plotTop - 8.0F, 11.0F, Grey);
        TextRight(canvas, "2000 s", plotLeft + plotWidth, plotTop + plotHeight + 4.0F, 12.0F, Grey);
        Text(canvas, "0", plotLeft, plotTop + plotHeight + 4.0F, 12.0F, Grey);
        int const steps = std::min(static_cast<int>(Plant(StepCount)), plant::EpisodeSteps);
        auto const sample = [&](int step, int value) {
            return frame_.Value("history", 0, static_cast<std::size_t>(4 * step + value), 0.0F);
        };
        auto const px = [&](int step) { return plotLeft + plotWidth * static_cast<float>(step) / plant::EpisodeSteps; };
        auto const py = [&](float level) {
            return plotTop + plotHeight * (1.0F - std::clamp(level / ceiling, 0.0F, 1.0F));
        };
        for (int step = 1; step <= steps; ++step)
        {
            Stroke(canvas, px(step - 1), py(sample(step - 1, 2 + tank)), px(step), py(sample(step, 2 + tank)), 2.0F, Amber);
            Stroke(canvas, px(step - 1), py(sample(step - 1, tank)), px(step), py(sample(step, tank)), 2.5F, Blue);
        }
    }

    void DrawFooter(Canvas const& canvas) const
    {
        Box(canvas, 548.0F, 516.0F, 428.0F, 62.0F, Panel);
        Text(canvas, "pump energy", 562.0F, 524.0F, 13.0F, Grey);
        Text(canvas, Number(Plant(Energy), 1) + " Wh", 562.0F, 544.0F, 22.0F, White);
        Text(canvas, "overflows", 720.0F, 524.0F, 13.0F, Grey);
        Text(canvas, Number(Plant(Overflows), 0), 720.0F, 544.0F, 22.0F, Plant(Overflows) > 0.5F ? Red : Green);
        Text(canvas, "tank height", 850.0F, 524.0F, 13.0F, Grey);
        Text(canvas, Number(100.0F * static_cast<float>(plant::TankHeight), 0) + " cm", 850.0F, 544.0F, 22.0F, White);
    }

    Frame frame_;
    float unit_ = 1.0F;
    float left_ = 0.0F;
    float top_ = 0.0F;
};

PPOKIT_COMPONENTS(TanksWatch)
PPOKIT_VIEWS(TanksView)
