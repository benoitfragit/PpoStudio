// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file visualiser.cpp
 * @brief The picture of the lander: one class sends the "world" of task.json, one draws it.
 */
#include "ppokit/view/sdk.hpp"

#include <cstdint>
#include <string>

namespace {

using ppokit::view::Canvas;
using ppokit::view::Frame;

constexpr PpokitColor Sky = 0x14171CFFU;
constexpr PpokitColor Ground = 0x8A93A3FFU;
constexpr PpokitColor Ship = 0x4EA1F2FFU;
constexpr PpokitColor Flame = 0xF2C14EFFU;
constexpr PpokitColor Text = 0xE6E9EFFFU;

/** @brief Sends the four values of "ship" to the viewer. Block "watch" of network.json. */
class LanderWatch final : public ppokit::sdk::Component
{
public:
    static ppokit::sdk::Manifest Describe()
    {
        ppokit::sdk::Manifest manifest("lander_watch", 1);
        manifest.Input("ship", {4});
        manifest.Observer();
        manifest.Integer("port", 47000, 1024, 65535).Number("rate", 30.0, 1.0, 240.0);
        return manifest;
    }

    LanderWatch(ppokit::sdk::Config const& config, ppokit::sdk::Shapes const& /*shapes*/, std::uint64_t /*seed*/)
        : sender_(config, {{"ship", 4}})
    {
    }

    void Forward(ppokit::sdk::Call const& call) override { sender_.Send(call); }

private:
    ppokit::view::FrameSender sender_;
};

/** @brief Draws the last frame received. */
class LanderView final
{
public:
    static char const* Name() { return "lander"; }

    explicit LanderView(std::string const& /*config*/) {}

    void Receive(Frame const& frame) { frame_ = frame; }
    void Input(PpokitViewInput const& /*input*/) {}

    void Render(Canvas const& canvas)
    {
        canvas.Clear(Sky);
        Frame::Port const* const ship = frame_.Find("ship");
        if (ship == nullptr || ship->values.size() < 4)
        {
            canvas.Text("lander: waiting for a frame", 24.F, 24.F, 22.F, Text);
            return;
        }
        float const ground = canvas.Height() - 80.F;
        float const x = canvas.Width() * 0.4F;
        float const y = ground - ship->values[0] * (ground - 80.F) / 1.2F;
        canvas.Line(24.F, ground, canvas.Width() - 24.F, ground, 4.F, Ground);
        canvas.Rectangle(x - 14.F, y - 30.F, 28.F, 30.F, true, Ship);
        if (ship->values[3] > 0.5F)
        {
            canvas.Circle(x, y + 8.F, 8.F, true, Flame);
        }
        canvas.Text("fuel " + std::to_string(static_cast<int>(ship->values[2] * 100.F + 0.5F)) + " %", 24.F, 16.F, 22.F, Text);
    }

private:
    Frame frame_;
};

} // namespace

PPOKIT_COMPONENTS(LanderWatch)
PPOKIT_VIEWS(LanderView)
