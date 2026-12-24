// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#include "ppokit/view/sdk.hpp"

#include <algorithm>
#include <cstdint>
#include <string>

using ppokit::view::Canvas;
using ppokit::view::Frame;

constexpr std::uint32_t RobotCount = 2;

class StarteamWatch final : public ppokit::sdk::Component
{
public:
    static ppokit::sdk::Manifest Describe()
    {
        ppokit::sdk::Manifest manifest("starteam_watch", 1);
        manifest.Input("robot", {2}).Input("scene", {8});
        manifest.Observer();
        manifest.Integer("port", 47000, 1024, 65535).Number("rate", 30.0, 1.0, 240.0);
        return manifest;
    }

    StarteamWatch(ppokit::sdk::Config const& config, ppokit::sdk::Shapes const& /*shapes*/, std::uint64_t /*seed*/)
        : sender_(config, {{"robot", 2}, {"scene", 8}}, RobotCount)
    {
    }

    void Forward(ppokit::sdk::Call const& call) override { sender_.Send(call); }

private:
    ppokit::view::FrameSender sender_;
};

class StarteamView final
{
public:
    static char const* Name() { return "starteam"; }

    explicit StarteamView(std::string const& /*config*/) {}

    void Receive(Frame const& frame) { frame_ = frame; }
    void Input(PpokitViewInput const& /*input*/) {}

    void Render(Canvas const& canvas)
    {
        canvas.Clear(0x14171CFFU);
        Frame::Port const* const scene = frame_.Find("scene");
        Frame::Port const* const robots = frame_.Find("robot");
        if (scene == nullptr || robots == nullptr || scene->values.size() < 8 || robots->values.size() < 4) return;

        float const scale = std::min(canvas.Width(), canvas.Height()) * 0.45F;
        float const middleX = canvas.Width() / 2.0F;
        float const middleY = canvas.Height() / 2.0F;
        auto const pixelX = [&](float x) { return middleX + x * scale; };
        auto const pixelY = [&](float y) { return middleY - y * scale; };

        bool const open = scene->values[4] > 0.5F;
        PpokitColor const buttonColor = open ? 0x57C78560U : 0xE5534B60U;
        float const left = pixelX(-1.0F);
        float const top = pixelY(1.0F);
        float const side = 2.0F * scale;
        if (scene->values[7] > 1.5F) canvas.Rectangle(left, top, side, side, true, buttonColor);
        else canvas.Circle(pixelX(scene->values[5]), pixelY(scene->values[6]), scene->values[7] * scale, true, buttonColor);
        canvas.Rectangle(0.0F, 0.0F, left, canvas.Height(), true, 0x14171CFFU);
        canvas.Rectangle(0.0F, 0.0F, canvas.Width(), top, true, 0x14171CFFU);
        canvas.Rectangle(0.0F, top + side, canvas.Width(), top, true, 0x14171CFFU);

        float const doorTop = scene->values[2] + scene->values[3] / 2.0F;
        float const doorBottom = scene->values[2] - scene->values[3] / 2.0F;
        canvas.Rectangle(left, top, side, side, false, 0x8A93A3FFU);
        canvas.Line(pixelX(0.0F), top, pixelX(0.0F), pixelY(doorTop), 6.0F, 0x8A93A3FFU);
        canvas.Line(pixelX(0.0F), pixelY(doorBottom), pixelX(0.0F), top + side, 6.0F, 0x8A93A3FFU);
        if (!open) canvas.Line(pixelX(0.0F), pixelY(doorTop), pixelX(0.0F), pixelY(doorBottom), 6.0F, 0xE5534BFFU);

        float const starX = pixelX(scene->values[0]);
        float const starY = pixelY(scene->values[1]);
        float const tip = 0.08F * scale;
        canvas.Triangle(starX, starY - tip, starX - tip, starY + tip / 2.0F, starX + tip, starY + tip / 2.0F, 0xF2C14EFFU);
        canvas.Triangle(starX, starY + tip, starX - tip, starY - tip / 2.0F, starX + tip, starY - tip / 2.0F, 0xF2C14EFFU);

        canvas.Circle(pixelX(robots->values[0]), pixelY(robots->values[1]), 0.05F * scale, true, 0x4EA1F2FFU);
        canvas.Circle(pixelX(robots->values[2]), pixelY(robots->values[3]), 0.05F * scale, true, 0xC77DFFFFU);
    }

private:
    Frame frame_;
};

PPOKIT_COMPONENTS(StarteamWatch)
PPOKIT_VIEWS(StarteamView)
