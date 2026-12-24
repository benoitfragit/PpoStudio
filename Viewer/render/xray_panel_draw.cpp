// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file viewer/xray_panel_draw.cpp
 * @brief The decision X-ray panel drawn with raylib primitives, and its keys.
 */
#include "xray_panel.hpp"

#include <raylib.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <string>

namespace ppokit::viewer {

namespace {

constexpr int TitleSize = 18;
constexpr int TextSize = 14;
constexpr float Margin = 10.F;
constexpr float RowHeight = 17.F;
constexpr float SectionGap = 6.F;
/** @brief Share of the width taken by the label, then by the bar; the value takes the rest. */
constexpr float LabelShare = 0.36F;
constexpr float BarShare = 0.34F;
constexpr float BarInset = 3.F;
/** @brief Height left free at the bottom of the window for the status line of the replay, in pixels. */
constexpr float StatusBand = 32.F;
/** @brief A bar shorter than this is left out: the value it would squeeze is more useful. */
constexpr float SmallestBar = 24.F;
/** @brief Height kept at the bottom of the panel for the curves and their legend. */
constexpr float CurveHeight = 150.F;
constexpr float LegendHeight = 20.F;
constexpr float CurveThickness = 2.F;
constexpr float LegendMark = 10.F;
constexpr float LegendSpacing = 14.F;

constexpr Color Background{18, 20, 26, 225};
constexpr Color Frame{70, 76, 90, 255};
constexpr Color TitleColor{240, 240, 240, 255};
constexpr Color TextColor{205, 208, 215, 255};
constexpr Color NoteColor{150, 156, 170, 255};
constexpr Color SectionColor{120, 190, 255, 255};
constexpr Color BarTrack{44, 48, 58, 255};
constexpr Color BarPositive{90, 170, 250, 255};
constexpr Color BarNegative{240, 130, 90, 255};
constexpr Color ChosenColor{120, 220, 130, 255};
constexpr Color CursorColor{240, 240, 240, 200};
constexpr Color CurveColors[] = {{120, 190, 255, 255}, {250, 200, 90, 255}, {200, 130, 240, 255}};
constexpr std::size_t CurveColorCount = sizeof(CurveColors) / sizeof(CurveColors[0]);

/** @brief Where the next line goes, and the limits of the column. */
struct Cursor final
{
    float x;
    float y;
    float width;
    float bottom;
    /** @brief Rows left out because they did not fit. */
    std::size_t hidden = 0;

    bool Fits(float height) const noexcept { return y + height <= bottom; }
};

void DrawLine(Cursor& cursor, std::string const& text, int size, Color color)
{
    if (cursor.Fits(static_cast<float>(size)))
    {
        DrawText(text.c_str(), static_cast<int>(cursor.x), static_cast<int>(cursor.y), size, color);
    }
    cursor.y += static_cast<float>(size) + BarInset;
}

/** @brief The bar of a row in its track: a share from the left, or a signed value from the middle. */
void DrawBar(XrayPanelRow const& row, float x, float y, float width)
{
    float const height = RowHeight - 2.F * BarInset;
    DrawRectangleRec({x, y + BarInset, width, height}, BarTrack);
    if (row.bar == XrayBar::Share)
    {
        float const length = width * std::clamp(row.fraction, 0.F, 1.F);
        DrawRectangleRec({x, y + BarInset, length, height}, row.chosen ? ChosenColor : BarPositive);
        return;
    }
    float const middle = x + width / 2.F;
    float const length = width / 2.F * std::clamp(std::abs(row.fraction), 0.F, 1.F);
    float const left = row.fraction < 0.F ? middle - length : middle;
    DrawRectangleRec({left, y + BarInset, length, height}, row.fraction < 0.F ? BarNegative : BarPositive);
    DrawLineV({middle, y + 1.F}, {middle, y + RowHeight - 1.F}, Frame);
}

void DrawRow(Cursor& cursor, XrayPanelRow const& row, float reservedWidth)
{
    if (!cursor.Fits(RowHeight))
    {
        ++cursor.hidden;
        cursor.y += RowHeight;
        return;
    }
    Color const color = row.chosen ? ChosenColor : TextColor;
    float const barLeft = cursor.x + cursor.width * LabelShare;
    // The value ends the row, whole: the bar gives up the room it needs.
    float const valueWidth = static_cast<float>(MeasureText(row.value.c_str(), TextSize));
    float const valueLeft = std::max(barLeft, cursor.x + cursor.width - valueWidth);
    float const barRight = std::min(valueLeft, cursor.x + cursor.width - reservedWidth);
    float const barWidth = std::min(cursor.width * BarShare, barRight - Margin - barLeft);
    float const labelWidth = static_cast<float>(MeasureText(row.label.c_str(), TextSize));
    float const labelRoom = valueLeft - Margin - cursor.x;
    if (labelWidth <= labelRoom)
    {
        DrawText(row.label.c_str(), static_cast<int>(cursor.x), static_cast<int>(cursor.y), TextSize, color);
    }
    else
    {
        // Keep the coordinate visible even when the name cannot fit next to its value.
        int const room = static_cast<int>(labelRoom) - MeasureText("...", TextSize);
        if (room > 0)
        {
            BeginScissorMode(static_cast<int>(cursor.x), static_cast<int>(cursor.y), room, static_cast<int>(RowHeight));
            DrawText(row.label.c_str(), static_cast<int>(cursor.x), static_cast<int>(cursor.y), TextSize, color);
            EndScissorMode();
            DrawText("...", static_cast<int>(cursor.x) + room, static_cast<int>(cursor.y), TextSize, color);
        }
    }
    if (row.bar != XrayBar::None && barWidth >= SmallestBar && labelWidth <= barLeft - cursor.x)
    {
        DrawBar(row, barLeft, cursor.y, barWidth);
    }
    DrawText(row.value.c_str(), static_cast<int>(valueLeft), static_cast<int>(cursor.y), TextSize, color);
    cursor.y += RowHeight;
}

void DrawSection(Cursor& cursor, XrayPanelSection const& section, float reservedWidth = 0.F)
{
    cursor.y += SectionGap;
    DrawLine(cursor, section.title, TextSize, SectionColor);
    for (XrayPanelRow const& row : section.rows)
    {
        DrawRow(cursor, row, reservedWidth);
    }
}

/** @brief Smallest and largest point of every curve, never an empty range. */
void RangeOf(std::vector<XrayPanelCurve> const& curves, float& lowest, float& highest) noexcept
{
    lowest = 0.F;
    highest = 0.F;
    for (XrayPanelCurve const& curve : curves)
    {
        for (float const point : curve.points)
        {
            if (std::isfinite(point))
            {
                lowest = std::min(lowest, point);
                highest = std::max(highest, point);
            }
        }
    }
    if (highest - lowest < 1e-6F)
    {
        highest = lowest + 1.F;
    }
}

std::size_t LongestCurve(std::vector<XrayPanelCurve> const& curves) noexcept
{
    std::size_t longest = 0;
    for (XrayPanelCurve const& curve : curves)
    {
        longest = std::max(longest, curve.points.size());
    }
    return longest;
}

/** @brief Screen position of point `index` of a curve of the plot `area`. */
Vector2 PointAt(Rectangle area, std::size_t index, std::size_t frames, float value, float lowest, float highest)
{
    float const along = frames > 1 ? static_cast<float>(index) / static_cast<float>(frames - 1) : 0.F;
    float const up = (value - lowest) / (highest - lowest);
    return {area.x + along * area.width, area.y + area.height - up * area.height};
}

void DrawCurve(Rectangle area, XrayPanelCurve const& curve, std::size_t frames, float lowest, float highest,
    Color color)
{
    for (std::size_t index = 1; index < curve.points.size(); ++index)
    {
        if (std::isfinite(curve.points[index - 1]) && std::isfinite(curve.points[index]))
        {
            DrawLineEx(PointAt(area, index - 1, frames, curve.points[index - 1], lowest, highest),
                PointAt(area, index, frames, curve.points[index], lowest, highest), CurveThickness, color);
        }
    }
}

void DrawLegend(Rectangle area, std::vector<XrayPanelCurve> const& curves)
{
    float x = area.x;
    for (std::size_t index = 0; index < curves.size(); ++index)
    {
        Color const color = CurveColors[index % CurveColorCount];
        DrawRectangleRec({x, area.y + (LegendHeight - LegendMark) / 2.F, LegendMark, LegendMark}, color);
        x += LegendMark + BarInset;
        DrawText(curves[index].name.c_str(), static_cast<int>(x), static_cast<int>(area.y + BarInset), TextSize,
            TextColor);
        x += static_cast<float>(MeasureText(curves[index].name.c_str(), TextSize)) + LegendSpacing;
    }
}

/** @brief The curves of the episode over its frames, the zero line and the cursor of the frame shown. */
void DrawCurves(XrayPanelModel const& model, Rectangle area)
{
    DrawLegend({area.x, area.y, area.width, LegendHeight}, model.curves);
    Rectangle const plot{area.x, area.y + LegendHeight, area.width, area.height - LegendHeight};
    DrawRectangleRec(plot, BarTrack);
    std::size_t const frames = LongestCurve(model.curves);
    if (frames == 0)
    {
        return;
    }
    float lowest = 0.F;
    float highest = 0.F;
    RangeOf(model.curves, lowest, highest);
    Vector2 const zeroLeft = PointAt(plot, 0, frames, 0.F, lowest, highest);
    DrawLineV(zeroLeft, {plot.x + plot.width, zeroLeft.y}, Frame);
    for (std::size_t index = 0; index < model.curves.size(); ++index)
    {
        DrawCurve(plot, model.curves[index], frames, lowest, highest, CurveColors[index % CurveColorCount]);
    }
    Vector2 const cursor = PointAt(plot, std::min(model.cursor, frames - 1), frames, lowest, lowest, highest);
    DrawLineV({cursor.x, plot.y}, {cursor.x, plot.y + plot.height}, CursorColor);
}

} // namespace

void DrawXrayPanel(XrayPanelModel const& model, float x, float y, float width, float height,
    XrayPanelSection const* shift)
{
    DrawRectangleRec({x, y, width, height}, Background);
    DrawRectangleLinesEx({x, y, width, height}, 1.F, Frame);
    float const curvesTop = y + height - CurveHeight - Margin;
    // One row is kept above the curves to say how many rows did not fit.
    Cursor cursor{x + Margin, y + Margin, width - 2.F * Margin, curvesTop - Margin - RowHeight};
    DrawLine(cursor, model.title, TitleSize, TitleColor);
    for (std::string const& note : model.notes)
    {
        DrawLine(cursor, note, TextSize, NoteColor);
    }
    if (shift)
    {
        // The two percentages vary in width. Compare all shifted probabilities on one scale.
        auto const reserved = static_cast<float>(MeasureText("100.00% -> 100.00%", TextSize));
        DrawSection(cursor, *shift, reserved);
    }
    for (XrayPanelSection const& section : model.sections)
    {
        DrawSection(cursor, section);
    }
    if (cursor.hidden > 0)
    {
        std::string const more = "... " + std::to_string(cursor.hidden) + " more row" + (cursor.hidden == 1 ? "" : "s")
            + " (a taller window shows them)";
        DrawText(more.c_str(), static_cast<int>(cursor.x), static_cast<int>(cursor.bottom), TextSize, NoteColor);
    }
    DrawCurves(model, {x + Margin, curvesTop, width - 2.F * Margin, CurveHeight});
}

XrayOverlay::XrayOverlay(std::string const& file, std::string const& replay)
{
    std::filesystem::path const path = file.empty() ? view::XrayPathFor(replay) : std::filesystem::path(file);
    if (!file.empty() || (!replay.empty() && std::filesystem::exists(path)))
    {
        xray_ = view::ReadXray(path);
        // A file named on the command line is shown at once; one found beside the replay waits for X.
        visible_ = !file.empty();
    }
}

void XrayOverlay::Switch(std::string const& replay)
{
    xray_.reset();
    modelValid_ = false;
    agent_ = 0;
    std::filesystem::path const path = view::XrayPathFor(replay);
    if (std::filesystem::exists(path))
    {
        xray_ = view::ReadXray(path);
    }
}

void XrayOverlay::ReadKeys() noexcept
{
    if (!xray_)
    {
        return;
    }
    if (IsKeyPressed(KEY_X))
    {
        visible_ = !visible_;
    }
    if (IsKeyPressed(KEY_TAB))
    {
        agent_ = (agent_ + 1) % xray_->layout.agents;
    }
}

void XrayOverlay::Draw(float width, float height, std::uint32_t episode, std::uint32_t step,
    XrayPanelSection const* shift)
{
    if (!xray_ || !visible_)
    {
        return;
    }
    bool const same = modelValid_ && modelEpisode_ == episode && modelStep_ == step && modelAgent_ == agent_;
    if (!same)
    {
        std::optional<std::size_t> const index = FindXrayEpisode(*xray_, episode);
        modelValid_ = index.has_value() && step < xray_->episodes[*index].count;
        if (modelValid_)
        {
            model_ = BuildXrayPanel(*xray_, *index, step, agent_);
        }
        modelEpisode_ = episode;
        modelStep_ = step;
        modelAgent_ = agent_;
    }
    float const x = width - XrayPanelWidth;
    if (modelValid_)
    {
        DrawXrayPanel(model_, x, 0.F, XrayPanelWidth, std::max(0.F, height - StatusBand), shift);
        return;
    }
    DrawText("X-ray: this frame was not recorded", static_cast<int>(x + Margin), static_cast<int>(Margin), TextSize,
        NoteColor);
}

} // namespace ppokit::viewer
