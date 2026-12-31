// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The studio icons, each painted with a few lines: no icon font, sharp at any size.
 */
#include "studio_icons.hpp"

#include <algorithm>
#include <cmath>

namespace ppokit::studio {
namespace {

constexpr float Pi = 3.14159265358979323846F;

/** @brief Center, radius and stroke width of one icon. */
struct Glyph final
{
    ImVec2 center;
    float radius = 0.F;
    float thickness = 0.F;
};

ImVec2 At(Glyph const& g, float x, float y) noexcept
{
    return ImVec2(g.center.x + x * g.radius, g.center.y + y * g.radius);
}

void Line(ImDrawList& d, Glyph const& g, float x0, float y0, float x1, float y1, ImU32 c)
{
    d.AddLine(At(g, x0, y0), At(g, x1, y1), c, g.thickness);
}

void PaintOpen(ImDrawList& d, Glyph const& g, ImU32 c)
{
    // Folder: a tab on the top left, then the body.
    ImVec2 const points[] = {At(g, -1.F, 0.8F), At(g, -1.F, -0.75F), At(g, -0.35F, -0.75F), At(g, -0.15F, -0.5F),
        At(g, 1.F, -0.5F), At(g, 1.F, 0.8F)};
    d.AddPolyline(points, 6, c, ImDrawFlags_Closed, g.thickness);
    Line(d, g, -1.F, -0.2F, 1.F, -0.2F, c);
}

void PaintNew(ImDrawList& d, Glyph const& g, ImU32 c)
{
    Line(d, g, -1.F, 0.F, 1.F, 0.F, c);
    Line(d, g, 0.F, -1.F, 0.F, 1.F, c);
}

void PaintRecent(ImDrawList& d, Glyph const& g, ImU32 c)
{
    d.AddCircle(g.center, g.radius, c, 0, g.thickness);
    Line(d, g, 0.F, 0.F, 0.F, -0.6F, c);
    Line(d, g, 0.F, 0.F, 0.45F, 0.F, c);
}

void PaintBack(ImDrawList& d, Glyph const& g, ImU32 c)
{
    Line(d, g, 0.35F, -0.8F, -0.45F, 0.F, c);
    Line(d, g, -0.45F, 0.F, 0.35F, 0.8F, c);
}

void PaintTrain(ImDrawList& d, Glyph const& g, ImU32 c)
{
    d.AddTriangleFilled(At(g, -0.6F, -0.9F), At(g, 0.9F, 0.F), At(g, -0.6F, 0.9F), c);
}

void PaintOverview(ImDrawList& d, Glyph const& g, ImU32 c)
{
    // The learning loop: a ring with an arrow head.
    d.PathArcTo(g.center, g.radius * 0.85F, Pi * -0.35F, Pi * 1.35F, 24);
    d.PathStroke(c, ImDrawFlags_None, g.thickness);
    ImVec2 const tip = At(g, 0.85F * std::cos(-0.35F * Pi), 0.85F * std::sin(-0.35F * Pi));
    d.AddTriangleFilled(tip, ImVec2(tip.x - g.radius * 0.55F, tip.y - g.radius * 0.1F),
        ImVec2(tip.x - g.radius * 0.05F, tip.y + g.radius * 0.5F), c);
}

void PaintSearch(ImDrawList& d, Glyph const& g, ImU32 c)
{
    d.AddCircle(At(g, -0.2F, -0.2F), g.radius * 0.7F, c, 0, g.thickness);
    Line(d, g, 0.3F, 0.3F, 0.95F, 0.95F, c);
}

void PaintZoom(ImDrawList& d, Glyph const& g, ImU32 c, bool closer)
{
    PaintSearch(d, g, c);
    Line(d, g, -0.55F, -0.2F, 0.15F, -0.2F, c);
    if (closer) Line(d, g, -0.2F, -0.55F, -0.2F, 0.15F, c);
}

void PaintFit(ImDrawList& d, Glyph const& g, ImU32 c)
{
    // Four corner brackets around the content.
    float const corners[4][2] = {{-1.F, -1.F}, {1.F, -1.F}, {1.F, 1.F}, {-1.F, 1.F}};
    for (auto const& corner : corners)
    {
        float const x = corner[0];
        float const y = corner[1];
        ImVec2 const bracket[] = {At(g, x, y * 0.45F), At(g, x, y), At(g, x * 0.45F, y)};
        d.AddPolyline(bracket, 3, c, ImDrawFlags_None, g.thickness);
    }
    d.AddRectFilled(At(g, -0.35F, -0.35F), At(g, 0.35F, 0.35F), c, g.radius * 0.08F);
}

void PaintTurn(ImDrawList& d, Glyph const& g, ImU32 c, float side)
{
    // A curved arrow: side -1 for undo (arrow head on the left), +1 for redo.
    float const start = side < 0.F ? Pi * 1.1F : Pi * -0.1F;
    float const end = side < 0.F ? Pi * 2.1F : Pi * -1.1F;
    d.PathArcTo(At(g, 0.F, 0.25F), g.radius * 0.75F, start, end, 20);
    d.PathStroke(c, ImDrawFlags_None, g.thickness);
    ImVec2 const tip = At(g, 0.8F * side, 0.05F);
    d.AddTriangleFilled(ImVec2(tip.x, tip.y - g.radius * 0.5F), ImVec2(tip.x - side * g.radius * 0.45F, tip.y + g.radius * 0.15F),
        ImVec2(tip.x + side * g.radius * 0.45F, tip.y + g.radius * 0.15F), c);
}

void PaintRemove(ImDrawList& d, Glyph const& g, ImU32 c)
{
    // Trash can: lid, handle, body with two ribs.
    Line(d, g, -0.95F, -0.6F, 0.95F, -0.6F, c);
    Line(d, g, -0.3F, -0.6F, -0.3F, -0.9F, c);
    Line(d, g, -0.3F, -0.9F, 0.3F, -0.9F, c);
    Line(d, g, 0.3F, -0.9F, 0.3F, -0.6F, c);
    ImVec2 const body[] = {At(g, -0.7F, -0.6F), At(g, -0.55F, 0.95F), At(g, 0.55F, 0.95F), At(g, 0.7F, -0.6F)};
    d.AddPolyline(body, 4, c, ImDrawFlags_None, g.thickness);
    Line(d, g, -0.18F, -0.25F, -0.18F, 0.6F, c);
    Line(d, g, 0.18F, -0.25F, 0.18F, 0.6F, c);
}

void PaintLibrary(ImDrawList& d, Glyph const& g, ImU32 c)
{
    // A cube: an external component plugged into the network.
    ImVec2 const outline[] = {At(g, 0.F, -1.F), At(g, 0.9F, -0.5F), At(g, 0.9F, 0.5F), At(g, 0.F, 1.F),
        At(g, -0.9F, 0.5F), At(g, -0.9F, -0.5F)};
    d.AddPolyline(outline, 6, c, ImDrawFlags_Closed, g.thickness);
    Line(d, g, -0.9F, -0.5F, 0.F, 0.F, c);
    Line(d, g, 0.9F, -0.5F, 0.F, 0.F, c);
    Line(d, g, 0.F, 0.F, 0.F, 1.F, c);
}

void PaintTemplate(ImDrawList& d, Glyph const& g, ImU32 c)
{
    // Four cards to choose from, the first one chosen.
    float const corners[4][2] = {{-0.95F, -0.95F}, {0.15F, -0.95F}, {-0.95F, 0.15F}, {0.15F, 0.15F}};
    float const rounding = g.radius * 0.16F;
    for (auto const& corner : corners)
        d.AddRect(At(g, corner[0], corner[1]), At(g, corner[0] + 0.8F, corner[1] + 0.8F), c, rounding, 0, g.thickness);
    d.AddRectFilled(At(g, -0.95F, -0.95F), At(g, -0.15F, -0.15F), c, rounding);
}

void PaintWatch(ImDrawList& d, Glyph const& g, ImU32 c)
{
    // A screen that plays.
    d.AddRect(At(g, -1.1F, -0.85F), At(g, 1.1F, 0.6F), c, g.radius * 0.22F, 0, g.thickness);
    d.AddTriangleFilled(At(g, -0.28F, -0.5F), At(g, 0.46F, -0.12F), At(g, -0.28F, 0.26F), c);
    Line(d, g, -0.45F, 1.F, 0.45F, 1.F, c);
}

void PaintEdit(ImDrawList& d, Glyph const& g, ImU32 c)
{
    // A pencil, its point at the bottom left.
    ImVec2 const pencil[] = {At(g, -0.95F, 0.95F), At(g, -0.78F, 0.32F), At(g, 0.45F, -0.91F), At(g, 0.91F, -0.45F),
        At(g, -0.32F, 0.78F)};
    d.AddPolyline(pencil, 5, c, ImDrawFlags_Closed, g.thickness);
    Line(d, g, 0.12F, -0.58F, 0.58F, -0.12F, c);
}

void PaintMore(ImDrawList& d, Glyph const& g, ImU32 c)
{
    for (float const x : {-0.8F, 0.F, 0.8F}) d.AddCircleFilled(At(g, x, 0.F), g.radius * 0.2F, c);
}

void PaintSettings(ImDrawList& d, Glyph const& g, ImU32 c)
{
    // Three sliders.
    float const rows[3][2] = {{-0.7F, 0.35F}, {0.F, -0.4F}, {0.7F, 0.1F}};
    for (auto const& row : rows)
    {
        float const gap = 0.3F;
        Line(d, g, -1.F, row[0], row[1] - gap, row[0], c);
        Line(d, g, row[1] + gap, row[0], 1.F, row[0], c);
        d.AddCircle(At(g, row[1], row[0]), g.radius * 0.24F, c, 0, g.thickness);
    }
}

void PaintCheck(ImDrawList& d, Glyph const& g, ImU32 c)
{
    ImVec2 const tick[] = {At(g, -0.85F, 0.05F), At(g, -0.25F, 0.65F), At(g, 0.9F, -0.6F)};
    d.AddPolyline(tick, 3, c, ImDrawFlags_None, g.thickness);
}

void PaintClose(ImDrawList& d, Glyph const& g, ImU32 c)
{
    Line(d, g, -0.7F, -0.7F, 0.7F, 0.7F, c);
    Line(d, g, -0.7F, 0.7F, 0.7F, -0.7F, c);
}

void PaintHome(ImDrawList& d, Glyph const& g, ImU32 c)
{
    ImVec2 const roof[] = {At(g, -1.05F, 0.F), At(g, 0.F, -0.95F), At(g, 1.05F, 0.F)};
    d.AddPolyline(roof, 3, c, ImDrawFlags_None, g.thickness);
    ImVec2 const walls[] = {At(g, -0.7F, -0.2F), At(g, -0.7F, 0.9F), At(g, 0.7F, 0.9F), At(g, 0.7F, -0.2F)};
    d.AddPolyline(walls, 4, c, ImDrawFlags_None, g.thickness);
}

void PaintWorld(ImDrawList& d, Glyph const& g, ImU32 c)
{
    // A globe: the world the agent lives in.
    d.AddCircle(g.center, g.radius, c, 0, g.thickness);
    d.AddEllipse(g.center, ImVec2(g.radius * 0.45F, g.radius), c, 0.F, 0, g.thickness);
    Line(d, g, -1.F, 0.F, 1.F, 0.F, c);
}

void PaintNetwork(ImDrawList& d, Glyph const& g, ImU32 c)
{
    // Two blocks feed a third one.
    float const dot = 0.3F;
    ImVec2 const nodes[] = {At(g, -0.75F, -0.7F), At(g, -0.75F, 0.7F), At(g, 0.75F, 0.F)};
    Line(d, g, -0.48F, -0.56F, 0.48F, -0.12F, c);
    Line(d, g, -0.48F, 0.56F, 0.48F, 0.12F, c);
    for (ImVec2 const& node : nodes) d.AddCircle(node, g.radius * dot, c, 0, g.thickness);
}

void PaintCurve(ImDrawList& d, Glyph const& g, ImU32 c)
{
    // A score that rises between its two axes.
    ImVec2 const axes[] = {At(g, -1.F, -0.95F), At(g, -1.F, 0.9F), At(g, 1.F, 0.9F)};
    d.AddPolyline(axes, 3, c, ImDrawFlags_None, g.thickness);
    ImVec2 const score[] = {At(g, -0.65F, 0.45F), At(g, -0.2F, -0.05F), At(g, 0.2F, 0.15F), At(g, 0.95F, -0.75F)};
    d.AddPolyline(score, 4, c, ImDrawFlags_None, g.thickness);
}

void PaintVerdict(ImDrawList& d, Glyph const& g, ImU32 c)
{
    // A tick in a circle: the games counted.
    d.AddCircle(g.center, g.radius, c, 0, g.thickness);
    ImVec2 const tick[] = {At(g, -0.45F, 0.02F), At(g, -0.12F, 0.36F), At(g, 0.48F, -0.32F)};
    d.AddPolyline(tick, 3, c, ImDrawFlags_None, g.thickness);
}

void PaintConsole(ImDrawList& d, Glyph const& g, ImU32 c)
{
    d.AddRect(At(g, -1.05F, -0.85F), At(g, 1.05F, 0.85F), c, g.radius * 0.2F, 0, g.thickness);
    ImVec2 const prompt[] = {At(g, -0.65F, -0.35F), At(g, -0.25F, 0.F), At(g, -0.65F, 0.35F)};
    d.AddPolyline(prompt, 3, c, ImDrawFlags_None, g.thickness);
    Line(d, g, 0.F, 0.4F, 0.55F, 0.4F, c);
}

/** @brief A chevron that points to the right: what it opens is folded. */
void PaintFolded(ImDrawList& d, Glyph const& g, ImU32 c)
{
    ImVec2 const points[] = {At(g, -0.3F, -0.65F), At(g, 0.35F, 0.F), At(g, -0.3F, 0.65F)};
    d.AddPolyline(points, 3, c, ImDrawFlags_None, g.thickness);
}

/** @brief A chevron that points down (`way` 1) or up (-1). */
void PaintChevron(ImDrawList& d, Glyph const& g, ImU32 c, float way)
{
    ImVec2 const points[] = {At(g, -0.65F, -0.3F * way), At(g, 0.F, 0.35F * way), At(g, 0.65F, -0.3F * way)};
    d.AddPolyline(points, 3, c, ImDrawFlags_None, g.thickness);
}

void PaintSave(ImDrawList& d, Glyph const& g, ImU32 c)
{
    // A floppy disk: its cut corner, its shutter and its label.
    ImVec2 const disk[] = {At(g, -0.9F, -0.9F), At(g, 0.5F, -0.9F), At(g, 0.9F, -0.5F), At(g, 0.9F, 0.9F), At(g, -0.9F, 0.9F)};
    d.AddPolyline(disk, 5, c, ImDrawFlags_Closed, g.thickness);
    ImVec2 const shutter[] = {At(g, -0.4F, -0.9F), At(g, -0.4F, -0.4F), At(g, 0.35F, -0.4F), At(g, 0.35F, -0.9F)};
    d.AddPolyline(shutter, 4, c, ImDrawFlags_None, g.thickness);
    ImVec2 const label[] = {At(g, -0.5F, 0.9F), At(g, -0.5F, 0.15F), At(g, 0.5F, 0.15F), At(g, 0.5F, 0.9F)};
    d.AddPolyline(label, 4, c, ImDrawFlags_None, g.thickness);
}

void PaintCopy(ImDrawList& d, Glyph const& g, ImU32 c)
{
    // A sheet over another one.
    float const rounding = g.radius * 0.16F;
    d.AddRect(At(g, -0.35F, -0.35F), At(g, 0.95F, 0.95F), c, rounding, 0, g.thickness);
    ImVec2 const behind[] = {At(g, -0.6F, 0.35F), At(g, -0.95F, 0.35F), At(g, -0.95F, -0.95F), At(g, 0.35F, -0.95F), At(g, 0.35F, -0.6F)};
    d.AddPolyline(behind, 5, c, ImDrawFlags_None, g.thickness);
}

/** @brief A tray and an arrow that leaves it (`way` -1) or enters it (1). */
void PaintTray(ImDrawList& d, Glyph const& g, ImU32 c, float way)
{
    ImVec2 const tray[] = {At(g, -0.95F, 0.3F), At(g, -0.95F, 0.9F), At(g, 0.95F, 0.9F), At(g, 0.95F, 0.3F)};
    d.AddPolyline(tray, 4, c, ImDrawFlags_None, g.thickness);
    float const tip = way < 0.F ? -0.95F : 0.4F;
    Line(d, g, 0.F, -0.95F, 0.F, 0.4F, c);
    ImVec2 const head[] = {At(g, -0.45F, tip - 0.45F * way), At(g, 0.F, tip), At(g, 0.45F, tip - 0.45F * way)};
    d.AddPolyline(head, 3, c, ImDrawFlags_None, g.thickness);
}

void PaintStop(ImDrawList& d, Glyph const& g, ImU32 c)
{
    d.AddRectFilled(At(g, -0.7F, -0.7F), At(g, 0.7F, 0.7F), c, g.radius * 0.14F);
}

void PaintPause(ImDrawList& d, Glyph const& g, ImU32 c)
{
    d.AddRectFilled(At(g, -0.6F, -0.75F), At(g, -0.18F, 0.75F), c, g.radius * 0.1F);
    d.AddRectFilled(At(g, 0.18F, -0.75F), At(g, 0.6F, 0.75F), c, g.radius * 0.1F);
}

void PaintTarget(ImDrawList& d, Glyph const& g, ImU32 c)
{
    // A point on its way to a target.
    d.AddCircle(At(g, 0.4F, -0.4F), g.radius * 0.6F, c, 0, g.thickness);
    d.AddCircleFilled(At(g, 0.4F, -0.4F), g.radius * 0.18F, c);
    d.AddCircleFilled(At(g, -0.8F, 0.8F), g.radius * 0.2F, c);
    Line(d, g, -0.55F, 0.55F, -0.2F, 0.2F, c);
}

void PaintPaddle(ImDrawList& d, Glyph const& g, ImU32 c)
{
    // Two paddles and the ball between them.
    float const rounding = g.radius * 0.1F;
    d.AddRectFilled(At(g, -1.05F, -0.85F), At(g, -0.78F, 0.15F), c, rounding);
    d.AddRectFilled(At(g, 0.78F, -0.15F), At(g, 1.05F, 0.85F), c, rounding);
    d.AddCircleFilled(At(g, 0.2F, -0.2F), g.radius * 0.24F, c);
    for (float const y : {-0.95F, 0.25F, 0.75F}) Line(d, g, 0.F, y, 0.F, y + 0.25F, (c & ~IM_COL32_A_MASK) | IM_COL32(0, 0, 0, 90));
}

void PaintTeam(ImDrawList& d, Glyph const& g, ImU32 c)
{
    // Three agents, side by side.
    float const agents[3][2] = {{-0.72F, 0.1F}, {0.F, -0.25F}, {0.72F, 0.1F}};
    for (auto const& agent : agents)
    {
        d.AddCircle(At(g, agent[0], agent[1] - 0.4F), g.radius * 0.24F, c, 0, g.thickness);
        d.PathArcTo(At(g, agent[0], agent[1] + 0.62F), g.radius * 0.42F, Pi, Pi * 2.F, 14);
        d.PathStroke(c, ImDrawFlags_None, g.thickness);
    }
}

void PaintMemory(ImDrawList& d, Glyph const& g, ImU32 c)
{
    // A lamp seen once, then remembered.
    d.PathArcTo(At(g, 0.F, -0.3F), g.radius * 0.65F, Pi * 0.75F, Pi * 2.25F, 22);
    d.PathLineTo(At(g, 0.28F, 0.5F));
    d.PathLineTo(At(g, -0.28F, 0.5F));
    d.PathStroke(c, ImDrawFlags_Closed, g.thickness);
    Line(d, g, -0.25F, 0.82F, 0.25F, 0.82F, c);
}

} // namespace

void PaintIcon(ImDrawList& drawList, StudioIcon icon, ImVec2 topLeft, float size, ImU32 color)
{
    Glyph const g{ImVec2(topLeft.x + size * 0.5F, topLeft.y + size * 0.5F), size * 0.3F, std::max(1.4F, size * 0.072F)};
    switch (icon)
    {
    case StudioIcon::Open: PaintOpen(drawList, g, color); return;
    case StudioIcon::New: PaintNew(drawList, g, color); return;
    case StudioIcon::Recent: PaintRecent(drawList, g, color); return;
    case StudioIcon::Back: PaintBack(drawList, g, color); return;
    case StudioIcon::Train: PaintTrain(drawList, g, color); return;
    case StudioIcon::Overview: PaintOverview(drawList, g, color); return;
    case StudioIcon::ZoomIn: PaintZoom(drawList, g, color, true); return;
    case StudioIcon::ZoomOut: PaintZoom(drawList, g, color, false); return;
    case StudioIcon::Fit: PaintFit(drawList, g, color); return;
    case StudioIcon::Undo: PaintTurn(drawList, g, color, -1.F); return;
    case StudioIcon::Redo: PaintTurn(drawList, g, color, 1.F); return;
    case StudioIcon::Remove: PaintRemove(drawList, g, color); return;
    case StudioIcon::Library: PaintLibrary(drawList, g, color); return;
    case StudioIcon::Template: PaintTemplate(drawList, g, color); return;
    case StudioIcon::Watch: PaintWatch(drawList, g, color); return;
    case StudioIcon::Edit: PaintEdit(drawList, g, color); return;
    case StudioIcon::More: PaintMore(drawList, g, color); return;
    case StudioIcon::Settings: PaintSettings(drawList, g, color); return;
    case StudioIcon::Check: PaintCheck(drawList, g, color); return;
    case StudioIcon::Close: PaintClose(drawList, g, color); return;
    case StudioIcon::Home: PaintHome(drawList, g, color); return;
    case StudioIcon::World: PaintWorld(drawList, g, color); return;
    case StudioIcon::Network: PaintNetwork(drawList, g, color); return;
    case StudioIcon::Curve: PaintCurve(drawList, g, color); return;
    case StudioIcon::Verdict: PaintVerdict(drawList, g, color); return;
    case StudioIcon::Console: PaintConsole(drawList, g, color); return;
    case StudioIcon::Folded: PaintFolded(drawList, g, color); return;
    case StudioIcon::Unfolded: PaintChevron(drawList, g, color, 1.F); return;
    case StudioIcon::Up: PaintChevron(drawList, g, color, -1.F); return;
    case StudioIcon::Stop: PaintStop(drawList, g, color); return;
    case StudioIcon::Pause: PaintPause(drawList, g, color); return;
    case StudioIcon::Save: PaintSave(drawList, g, color); return;
    case StudioIcon::Copy: PaintCopy(drawList, g, color); return;
    case StudioIcon::Export: PaintTray(drawList, g, color, -1.F); return;
    case StudioIcon::Import: PaintTray(drawList, g, color, 1.F); return;
    case StudioIcon::Search: PaintSearch(drawList, g, color); return;
    case StudioIcon::Target: PaintTarget(drawList, g, color); return;
    case StudioIcon::Paddle: PaintPaddle(drawList, g, color); return;
    case StudioIcon::Team: PaintTeam(drawList, g, color); return;
    case StudioIcon::Memory: PaintMemory(drawList, g, color); return;
    }
}

} // namespace ppokit::studio
