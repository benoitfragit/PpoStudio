// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#include "ppokit/view/sdk.hpp"

#include <algorithm>
#include <cstdint>
#include <string>

using ppokit::view::Canvas;
using ppokit::view::Frame;

class StarbotWatch final : public ppokit::sdk::Component
{
public:
    static ppokit::sdk::Manifest Describe()
    {
        ppokit::sdk::Manifest manifest("starbot_watch", 1);
        manifest.Input("scene", {6});
        manifest.Observer();
        manifest.Integer("port", 47000, 1024, 65535).Number("rate", 30.0, 1.0, 240.0);
        return manifest;
    }

    StarbotWatch(ppokit::sdk::Config const& config, ppokit::sdk::Shapes const& /*shapes*/, std::uint64_t /*seed*/)
        : sender_(config, {{"scene", 6}})
    {
    }

    void Forward(ppokit::sdk::Call const& call) override { sender_.Send(call); }

private:
    ppokit::view::FrameSender sender_;
};

class StarbotView final
{
public:
    static char const* Name() { return "starbot"; }

    explicit StarbotView(std::string const& /*config*/) {}

    void Receive(Frame const& frame) { frame_ = frame; }
    void Input(PpokitViewInput const& /*input*/) {}

    void Render(Canvas const& canvas)
    {
        canvas.Clear(0x14171CFFU);
        Frame::Port const* const scene = frame_.Find("scene");
        if (scene == nullptr || scene->values.size() < 6) return;

        float const scale = std::min(canvas.Width(), canvas.Height()) * 0.45F;
        float const middleX = canvas.Width() / 2.0F;
        float const middleY = canvas.Height() / 2.0F;
        auto const pixelX = [&](float x) { return middleX + x * scale; };
        auto const pixelY = [&](float y) { return middleY - y * scale; };

        float const doorTop = scene->values[4] + scene->values[5] / 2.0F;
        float const doorBottom = scene->values[4] - scene->values[5] / 2.0F;
        canvas.Rectangle(pixelX(-1.0F), pixelY(1.0F), 2.0F * scale, 2.0F * scale, false, 0x8A93A3FFU);
        canvas.Line(pixelX(0.0F), pixelY(1.0F), pixelX(0.0F), pixelY(doorTop), 6.0F, 0x8A93A3FFU);
        canvas.Line(pixelX(0.0F), pixelY(doorBottom), pixelX(0.0F), pixelY(-1.0F), 6.0F, 0x8A93A3FFU);
        canvas.Circle(pixelX(scene->values[2]), pixelY(scene->values[3]), 0.06F * scale, true, 0xF2C14EFFU);
        canvas.Circle(pixelX(scene->values[0]), pixelY(scene->values[1]), 0.05F * scale, true, 0x4EA1F2FFU);
    }

private:
    Frame frame_;
};

PPOKIT_COMPONENTS(StarbotWatch)
PPOKIT_VIEWS(StarbotView)
