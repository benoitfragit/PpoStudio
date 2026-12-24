// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file visualiser.cpp
 * @brief The @NAME@ Visualiseur: an observer that sends the arena after each step, and the
 *        view that draws it in ppokit-viewer (live, or from a replay of `eval --replay`).
 * @details The observer is the block "watch" of network.json "observers", wired to the three
 * world groups of task.json (world.hpp). A frame has one row per agent: the view reads each
 * agent's place in its own row, and the targets and the score in the first row. It draws the
 * targets as circles of the cover radius (green once covered), the agents with a short
 * trail (ringed in red while they crowd each other) and the score.
 */
#include "world.hpp"

#include "ppokit/view/sdk.hpp"

#include <algorithm>
#include <array>
#include <cmath>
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
/** @brief Largest team a frame can hold: the agent rows of task.json. */
constexpr std::uint32_t TeamCapacity = 3;

constexpr PpokitColor Background = 0x14171CFFU;
constexpr PpokitColor ArenaColor = 0x1E232BFFU;
constexpr PpokitColor WallColor = 0x8A93A3FFU;
constexpr PpokitColor TargetColor = 0x8A93A3FFU;
constexpr PpokitColor CoveredColor = 0x57C785FFU;
constexpr PpokitColor CoveredFill = 0x57C78540U;
constexpr PpokitColor CrowdedColor = 0xE5534BFFU;
constexpr PpokitColor TextColor = 0xE6E9EFFFU;
constexpr PpokitColor MutedColor = 0x8A93A3FFU;
constexpr std::array<PpokitColor, TeamCapacity> AgentColors = {0x4EA1F2FFU, 0xF2C14EFFU, 0xC77DFFFFU};
constexpr std::array<PpokitColor, TeamCapacity> TrailColors = {0x4EA1F250U, 0xF2C14E50U, 0xC77DFF50U};

/**
 * @brief Margins around the arena, in pixels: the top one leaves room for the score, the
 *        bottom one for the viewer's status line.
 */
constexpr float SideMargin = 24.F;
constexpr float TopMargin = 64.F;
constexpr float BottomMargin = 56.F;
constexpr float WallThickness = 2.F;
/** @brief Half the side of the arena, in world units. */
constexpr float ArenaHalfSide = 1.F;
/** @brief Radius of an agent, in world units. */
constexpr float AgentRadius = 0.045F;
/** @brief Past places of an agent drawn behind it. */
constexpr std::size_t TrailLength = 16;
/** @brief A move longer than this in one frame, on an axis, is not a step: the trail starts again. */
constexpr float TrailJump = 0.25F;
constexpr float TitleSize = 22.F;
constexpr float NoteSize = 16.F;
constexpr float LabelSize = 14.F;

/** @brief Sends the three world groups it is wired to. */
class @TYPE@Watch final : public ppokit::sdk::Component
{
public:
    static Manifest Describe()
    {
        Manifest manifest("@NAME@_watch", 1);
        manifest.Input(@NAME@_world::AgentGroup, {@NAME@_world::AgentValues})
            .Input(@NAME@_world::TargetsGroup, {@NAME@_world::TargetCapacity, @NAME@_world::TargetValues})
            .Input(@NAME@_world::ScoreGroup, {@NAME@_world::ScoreValues});
        manifest.Observer();
        manifest.Integer("port", DefaultPort, 1024, 65535).Number("rate", DefaultRate, 1.0, 240.0);
        return manifest;
    }

    @TYPE@Watch(Config const& config, Shapes const& /*shapes*/, std::uint64_t /*seed*/)
        : sender_(config,
              {{@NAME@_world::AgentGroup, @NAME@_world::AgentValues},
                  {@NAME@_world::TargetsGroup, @NAME@_world::TargetsSize},
                  {@NAME@_world::ScoreGroup, @NAME@_world::ScoreValues}},
              TeamCapacity)
    {
    }

    void Forward(Call const& call) override { sender_.Send(call); }

private:
    ppokit::view::FrameSender sender_;
};

/** @brief A place, in world units or in pixels. */
struct Place final
{
    float x = 0.F;
    float y = 0.F;
};

/** @brief The square of the window the arena is drawn in. */
struct ArenaArea final
{
    float left = 0.F;
    float top = 0.F;
    float side = 0.F;

    /** @brief Pixels of one world unit. */
    float Scale() const noexcept { return side / (2.F * ArenaHalfSide); }

    /** @brief A place of the arena (y upwards) in pixels (y downwards). */
    Place At(Place const& world) const noexcept
    {
        return {left + (world.x + ArenaHalfSide) * Scale(), top + (ArenaHalfSide - world.y) * Scale()};
    }
};

/**
 * @brief The largest square below the score line, on the left of the window: the right side
 *        stays free for the viewer's Decision X-ray panel.
 */
ArenaArea FitArena(Canvas const& canvas) noexcept
{
    float const side =
        std::max(1.F, std::min(canvas.Width() - 2.F * SideMargin, canvas.Height() - TopMargin - BottomMargin));
    return {SideMargin, TopMargin, side};
}

/** @brief The past places of one agent: a ring written at `next`. */
struct Trail final
{
    std::array<Place, TrailLength> places{};
    std::size_t next = 0;
    std::size_t count = 0;

    /** @brief Adds a place; a jump (another episode, another replay) starts the trail again. */
    void Remember(Place const& place) noexcept
    {
        if (count > 0 && (std::abs(place.x - Past(0).x) > TrailJump || std::abs(place.y - Past(0).y) > TrailJump))
        {
            count = 0;
        }
        places[next] = place;
        next = (next + 1) % TrailLength;
        count = std::min(count + 1, TrailLength);
    }

    /** @brief The place `age` steps ago (0: the last one remembered). */
    Place const& Past(std::size_t age) const noexcept { return places[(next + TrailLength - 1 - age) % TrailLength]; }
};

/** @brief Draws the arena of the last frame received. */
class @TYPE@View final
{
public:
    static char const* Name() { return "@NAME@"; }

    explicit @TYPE@View(std::string const& /*configJson*/) {}

    void Receive(Frame const& frame)
    {
        float const step = frame.Value(@NAME@_world::ScoreGroup, 0, @NAME@_world::Step, 0.F);
        if (step < lastStep_)
        {
            trails_ = {};
        }
        lastStep_ = step;
        for (std::uint32_t agent = 0; agent < std::min(frame.agents, TeamCapacity); ++agent)
        {
            if (Present(frame, agent))
            {
                trails_[agent].Remember(PlaceOf(frame, agent));
            }
        }
        frame_ = frame;
    }

    void Input(PpokitViewInput const& /*input*/) {}

    void Render(Canvas const& canvas)
    {
        canvas.Clear(Background);
        ArenaArea const arena = FitArena(canvas);
        DrawArena(canvas, arena);
        if (frame_.Find(@NAME@_world::AgentGroup) == nullptr || frame_.Find(@NAME@_world::TargetsGroup) == nullptr
            || frame_.Find(@NAME@_world::ScoreGroup) == nullptr)
        {
            canvas.Text("@NAME@: waiting for a frame", SideMargin, SideMargin, TitleSize, TextColor);
            return;
        }
        DrawTargets(canvas, arena);
        bool crowded = false;
        for (std::uint32_t agent = 0; agent < std::min(frame_.agents, TeamCapacity); ++agent)
        {
            if (Present(frame_, agent))
            {
                DrawAgent(canvas, arena, agent);
                crowded = crowded || Crowded(agent);
            }
        }
        DrawScore(canvas, crowded);
    }

private:
    static bool Present(Frame const& frame, std::uint32_t agent)
    {
        return frame.Value(@NAME@_world::AgentGroup, agent, @NAME@_world::AgentPresent, 0.F) > 0.5F;
    }

    static Place PlaceOf(Frame const& frame, std::uint32_t agent)
    {
        return {frame.Value(@NAME@_world::AgentGroup, agent, @NAME@_world::AgentX, 0.F),
            frame.Value(@NAME@_world::AgentGroup, agent, @NAME@_world::AgentY, 0.F)};
    }

    bool Crowded(std::uint32_t agent) const
    {
        return frame_.Value(@NAME@_world::AgentGroup, agent, @NAME@_world::AgentCrowded, 0.F) > 0.5F;
    }

    /** @brief A value of the score, read in the first row. */
    float Score(@NAME@_world::ScoreValue value) const { return frame_.Value(@NAME@_world::ScoreGroup, 0, value, 0.F); }

    /** @brief A value of target `target`, read in the first row. */
    float TargetValue(std::size_t target, @NAME@_world::TargetValue value) const
    {
        return frame_.Value(@NAME@_world::TargetsGroup, 0, static_cast<std::uint32_t>(target * @NAME@_world::TargetValues + value), 0.F);
    }

    static void DrawArena(Canvas const& canvas, ArenaArea const& arena)
    {
        canvas.Rectangle(arena.left, arena.top, arena.side, arena.side, true, ArenaColor);
        float const right = arena.left + arena.side;
        float const bottom = arena.top + arena.side;
        canvas.Line(arena.left, arena.top, right, arena.top, WallThickness, WallColor);
        canvas.Line(arena.left, bottom, right, bottom, WallThickness, WallColor);
        canvas.Line(arena.left, arena.top, arena.left, bottom, WallThickness, WallColor);
        canvas.Line(right, arena.top, right, bottom, WallThickness, WallColor);
    }

    /** @brief Each target as a circle of the cover radius: an outline, filled in green once covered. */
    void DrawTargets(Canvas const& canvas, ArenaArea const& arena) const
    {
        float const radius = Score(@NAME@_world::CoverRadius) * arena.Scale();
        for (std::size_t target = 0; target < @NAME@_world::TargetCapacity; ++target)
        {
            if (TargetValue(target, @NAME@_world::TargetShown) < 0.5F)
            {
                continue;
            }
            Place const at =
                arena.At({TargetValue(target, @NAME@_world::TargetX), TargetValue(target, @NAME@_world::TargetY)});
            bool const covered = TargetValue(target, @NAME@_world::TargetCovered) > 0.5F;
            if (covered)
            {
                canvas.Circle(at.x, at.y, radius, true, CoveredFill);
            }
            canvas.Circle(at.x, at.y, radius, false, covered ? CoveredColor : TargetColor);
        }
    }

    /** @brief An agent, its trail and its number; a red ring while a teammate is too close. */
    void DrawAgent(Canvas const& canvas, ArenaArea const& arena, std::uint32_t agent) const
    {
        Trail const& trail = trails_[agent];
        float const radius = AgentRadius * arena.Scale();
        for (std::size_t age = 1; age < trail.count; ++age)
        {
            Place const past = arena.At(trail.Past(age));
            float const share = 1.F - static_cast<float>(age) / static_cast<float>(TrailLength);
            canvas.Circle(past.x, past.y, radius * 0.6F * share, true, TrailColors[agent]);
        }
        Place const at = arena.At(PlaceOf(frame_, agent));
        canvas.Circle(at.x, at.y, radius, true, AgentColors[agent]);
        if (Crowded(agent))
        {
            canvas.Circle(at.x, at.y, radius * 1.5F, false, CrowdedColor);
        }
        canvas.Text(std::to_string(agent + 1), at.x + radius, at.y - radius - LabelSize, LabelSize, AgentColors[agent]);
    }

    /** @brief "targets covered 2 / 3   step 12 / 50" above the arena, and what is going on. */
    void DrawScore(Canvas const& canvas, bool crowded) const
    {
        int const covered = static_cast<int>(Score(@NAME@_world::CoveredCount));
        int const targets = static_cast<int>(Score(@NAME@_world::TargetCount));
        canvas.Text("targets covered " + std::to_string(covered) + " / " + std::to_string(targets) + "    step "
                        + std::to_string(static_cast<int>(Score(@NAME@_world::Step))) + " / "
                        + std::to_string(static_cast<int>(Score(@NAME@_world::StepLimit))),
            SideMargin, SideMargin * 0.5F, TitleSize, TextColor);
        float const noteY = SideMargin * 0.5F + TitleSize + 4.F;
        if (targets > 0 && covered >= targets)
        {
            canvas.Text("success: every target has its agent", SideMargin, noteY, NoteSize, CoveredColor);
        }
        else if (crowded)
        {
            canvas.Text("two agents crowd each other: one of them should leave", SideMargin, noteY, NoteSize,
                CrowdedColor);
        }
        else
        {
            canvas.Text("each agent should take a different target", SideMargin, noteY, NoteSize, MutedColor);
        }
    }

    Frame frame_;
    std::array<Trail, TeamCapacity> trails_{};
    float lastStep_ = 0.F;
};

} // namespace

PPOKIT_COMPONENTS(@TYPE@Watch)
PPOKIT_VIEWS(@TYPE@View)
