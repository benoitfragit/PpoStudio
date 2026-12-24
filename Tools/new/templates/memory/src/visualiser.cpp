// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file visualiser.cpp
 * @brief The @NAME@ Visualiseur: an observer that sends the corridor after each step, and
 *        the view that draws it in ppokit-viewer (live, or from a replay of `eval --replay`).
 * @details The observer is the block "watch" of network.json "observers", wired to the world
 * group of task.json (world.hpp). The corridor runs from left to right, seen from above: the
 * left door is the upper one. The lamp is bright at the first step and dim afterwards; the
 * view keeps writing which side it showed, which the policy no longer observes. The door
 * taken turns green when it is the one the lamp showed, red otherwise.
 */
#include "world.hpp"

#include "ppokit/view/sdk.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>

namespace {

using ppokit::sdk::Call;
using ppokit::sdk::Config;
using ppokit::sdk::Manifest;
using ppokit::sdk::Shapes;
using ppokit::view::Canvas;
using ppokit::view::Frame;

/** @brief UDP port the observer sends to, the one ppokit-viewer listens on by default. */
constexpr int DefaultPort = 47000;
/** @brief Frames sent per second at most while a run trains or plays. */
constexpr double DefaultRate = 30.0;

constexpr PpokitColor Background = 0x14171CFFU;
constexpr PpokitColor FloorColor = 0x1E232BFFU;
constexpr PpokitColor WallColor = 0x8A93A3FFU;
constexpr PpokitColor CellColor = 0x2C333DFFU;
constexpr PpokitColor RunnerColor = 0x4EA1F2FFU;
constexpr PpokitColor LampLitColor = 0xF2C14EFFU;
constexpr PpokitColor LampDarkColor = 0x4A4334FFU;
constexpr PpokitColor DoorColor = 0x8A93A3FFU;
constexpr PpokitColor RightDoorColor = 0x57C785FFU;
constexpr PpokitColor WrongDoorColor = 0xE5534BFFU;
constexpr PpokitColor TextColor = 0xE6E9EFFFU;
constexpr PpokitColor MutedColor = 0x8A93A3FFU;

/** @brief Margins around the corridor, in pixels; the top one leaves room for the status. */
constexpr float SideMargin = 24.F;
constexpr float TopMargin = 64.F;
/**
 * @brief Largest width of the drawing, in pixels: the right side of a wide window stays free
 *        for the viewer's Decision X-ray panel.
 */
constexpr float MaximumWidth = 820.F;
/** @brief Height of the corridor and of the lamp above it, as shares of a cell's width. */
constexpr float CorridorHeightShare = 0.8F;
constexpr float LampShare = 0.35F;
/** @brief Largest width of a cell, in pixels. */
constexpr float MaximumCell = 90.F;
constexpr float WallThickness = 2.F;
constexpr float TitleSize = 22.F;
constexpr float NoteSize = 16.F;
constexpr float LabelSize = 14.F;

/** @brief Sends the world group it is wired to. */
class @TYPE@Watch final : public ppokit::sdk::Component
{
public:
    static Manifest Describe()
    {
        Manifest manifest("@NAME@_watch", 1);
        manifest.Input(@NAME@_world::RunnerGroup, {@NAME@_world::RunnerValues});
        manifest.Observer();
        manifest.Integer("port", DefaultPort, 1024, 65535).Number("rate", DefaultRate, 1.0, 240.0);
        return manifest;
    }

    @TYPE@Watch(Config const& config, Shapes const& /*shapes*/, std::uint64_t /*seed*/)
        : sender_(config, {{@NAME@_world::RunnerGroup, @NAME@_world::RunnerValues}})
    {
    }

    void Forward(Call const& call) override { sender_.Send(call); }

private:
    ppokit::view::FrameSender sender_;
};

/** @brief "LEFT" or "RIGHT". */
char const* SideName(float side) noexcept
{
    return side < 0.F ? "LEFT" : "RIGHT";
}

/** @brief Where the corridor is drawn: its first cell's left edge, its middle line, the width of a cell. */
struct CorridorArea final
{
    float left = 0.F;
    float middle = 0.F;
    float cell = 0.F;
    int cells = 1;

    float Height() const noexcept { return cell * CorridorHeightShare; }
    /** @brief Left edge of the doors: the right end of the last cell (the cells go from 0 to `cells`). */
    float End() const noexcept { return left + static_cast<float>(cells + 1) * cell; }
    /** @brief Centre of cell `index`, along the corridor. */
    float CentreOf(float index) const noexcept { return left + (index + 0.5F) * cell; }
};

/** @brief The corridor of `cells` cells and its two doors, fitted in the left of the window. */
CorridorArea FitCorridor(Canvas const& canvas, int cells) noexcept
{
    float const width = std::min(canvas.Width(), MaximumWidth) - 2.F * SideMargin;
    // The cells 0..cells, then one more cell's width for the doors.
    float const cell = std::max(1.F, std::min(MaximumCell, width / static_cast<float>(cells + 2)));
    return {SideMargin, TopMargin + 3.F * cell, cell, cells};
}

/** @brief Draws the corridor of the last frame received. */
class @TYPE@View final
{
public:
    static char const* Name() { return "@NAME@"; }

    explicit @TYPE@View(std::string const& /*configJson*/) {}

    void Receive(Frame const& frame) { frame_ = frame; }

    void Input(PpokitViewInput const& /*input*/) {}

    void Render(Canvas const& canvas)
    {
        canvas.Clear(Background);
        Frame::Port const* const runner = frame_.Find(@NAME@_world::RunnerGroup);
        if (runner == nullptr || runner->values.size() < @NAME@_world::RunnerValues)
        {
            canvas.Text("@NAME@: waiting for a frame", SideMargin, SideMargin, TitleSize, TextColor);
            return;
        }
        int const cells = std::max(1, static_cast<int>(Value(@NAME@_world::CorridorCells)));
        CorridorArea const corridor = FitCorridor(canvas, cells);
        DrawCorridor(canvas, corridor);
        DrawLamp(canvas, corridor);
        DrawDoors(canvas, corridor);
        DrawRunner(canvas, corridor);
        DrawStatus(canvas, cells);
    }

private:
    float Value(@NAME@_world::RunnerValue value) const { return frame_.Value(@NAME@_world::RunnerGroup, 0, value, 0.F); }

    bool DoorTaken() const { return Value(@NAME@_world::DoorTaken) != @NAME@_world::NoSide; }

    /** @brief The floor, its two walls and the limits of the cells. */
    static void DrawCorridor(Canvas const& canvas, CorridorArea const& corridor)
    {
        float const top = corridor.middle - corridor.Height() * 0.5F;
        float const bottom = corridor.middle + corridor.Height() * 0.5F;
        canvas.Rectangle(corridor.left, top, corridor.End() - corridor.left, corridor.Height(), true, FloorColor);
        for (int cell = 1; cell <= corridor.cells; ++cell)
        {
            float const x = corridor.left + static_cast<float>(cell) * corridor.cell;
            canvas.Line(x, top, x, bottom, 1.F, CellColor);
        }
        canvas.Line(corridor.left, top, corridor.End(), top, WallThickness, WallColor);
        canvas.Line(corridor.left, bottom, corridor.End(), bottom, WallThickness, WallColor);
        canvas.Line(corridor.left, top, corridor.left, bottom, WallThickness, WallColor);
    }

    /**
     * @brief The lamp above and below the first cell: an arrow to the left door (up) and one to
     *        the right door (down). The side shown is bright while the lamp is lit, dim after.
     */
    void DrawLamp(Canvas const& canvas, CorridorArea const& corridor) const
    {
        bool const lit = Value(@NAME@_world::LampLit) > 0.5F;
        bool const left = Value(@NAME@_world::LampSide) < 0.F;
        float const x = corridor.CentreOf(0.F);
        float const size = corridor.cell * LampShare;
        float const upper = corridor.middle - corridor.Height() * 0.5F - size * 0.6F;
        float const lower = corridor.middle + corridor.Height() * 0.5F + size * 0.6F;
        canvas.Triangle(x - size, upper, x + size, upper, x, upper - size, lit && left ? LampLitColor : LampDarkColor);
        canvas.Triangle(x - size, lower, x + size, lower, x, lower + size, lit && !left ? LampLitColor : LampDarkColor);
        canvas.Text(lit ? "lamp: lit" : "lamp: off", x - size, upper - size - LabelSize - 6.F, LabelSize,
            lit ? LampLitColor : MutedColor);
    }

    /** @brief The two doors at the end; the one taken is green when it is the lamp's, red otherwise. */
    void DrawDoors(Canvas const& canvas, CorridorArea const& corridor) const
    {
        float const taken = Value(@NAME@_world::DoorTaken);
        PpokitColor const result = Value(@NAME@_world::DoorCorrect) > 0.5F ? RightDoorColor : WrongDoorColor;
        float const height = corridor.Height() * 0.5F;
        float const x = corridor.End();
        float const width = corridor.cell * 0.6F;
        bool const tookLeft = taken == @NAME@_world::LeftSide;
        bool const tookRight = taken == @NAME@_world::RightSide;
        canvas.Rectangle(x, corridor.middle - height, width, height - 2.F, tookLeft, tookLeft ? result : DoorColor);
        canvas.Rectangle(x, corridor.middle + 2.F, width, height - 2.F, tookRight, tookRight ? result : DoorColor);
        canvas.Text("left door", x + width + 8.F, corridor.middle - height * 0.5F - LabelSize * 0.5F, LabelSize,
            MutedColor);
        canvas.Text("right door", x + width + 8.F, corridor.middle + height * 0.5F - LabelSize * 0.5F, LabelSize,
            MutedColor);
    }

    /** @brief The runner on its cell; in the door it took once the episode is over. */
    void DrawRunner(Canvas const& canvas, CorridorArea const& corridor) const
    {
        float const radius = corridor.Height() * 0.2F;
        if (!DoorTaken())
        {
            canvas.Circle(corridor.CentreOf(Value(@NAME@_world::RunnerCell)), corridor.middle, radius, true, RunnerColor);
            return;
        }
        float const side = Value(@NAME@_world::DoorTaken) == @NAME@_world::LeftSide ? -1.F : 1.F;
        canvas.Circle(corridor.End() + corridor.cell * 0.3F, corridor.middle + side * corridor.Height() * 0.25F, radius,
            true, RunnerColor);
    }

    /** @brief Where the runner is, and what it has to remember or what it chose. */
    void DrawStatus(Canvas const& canvas, int cells) const
    {
        std::string const shown = SideName(Value(@NAME@_world::LampSide));
        canvas.Text("cell " + std::to_string(static_cast<int>(Value(@NAME@_world::RunnerCell))) + " / "
                        + std::to_string(cells),
            SideMargin, SideMargin * 0.5F, TitleSize, TextColor);
        float const noteY = SideMargin * 0.5F + TitleSize + 4.F;
        if (DoorTaken())
        {
            bool const correct = Value(@NAME@_world::DoorCorrect) > 0.5F;
            std::string const taken = SideName(Value(@NAME@_world::DoorTaken));
            canvas.Text(correct ? "took " + taken + ": the door the lamp showed"
                                : "took " + taken + ": the lamp showed " + shown,
                SideMargin, noteY, NoteSize, correct ? RightDoorColor : WrongDoorColor);
        }
        else if (Value(@NAME@_world::LampLit) > 0.5F)
        {
            canvas.Text("the lamp shows " + shown + ": the only step the policy sees it", SideMargin, noteY, NoteSize,
                LampLitColor);
        }
        else
        {
            canvas.Text("the lamp is off: the policy must remember (it showed " + shown + ")", SideMargin, noteY,
                NoteSize, MutedColor);
        }
    }

    Frame frame_;
};

} // namespace

PPOKIT_COMPONENTS(@TYPE@Watch)
PPOKIT_VIEWS(@TYPE@View)
