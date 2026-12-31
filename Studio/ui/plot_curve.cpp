// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Thinning and drawing of the curves of a run.
 */
#include "plot_curve.hpp"

#include "studio_theme.hpp"

#include "ppokit/editor/number_text.hpp"

#include <imgui.h>
#include <imgui_internal.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iterator>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace ppokit::studio {
namespace {

/** @brief Radius of the marks on the points, in pixels. */
constexpr float MarkerRadius = 2.F;
/** @brief A mark covers its neighbours: with marks, a column is as wide as one. */
constexpr float MarkerWidth = 2.F * MarkerRadius;

/** @brief The first missing value between two points of a curve, both excluded; `to` when there is none. */
std::size_t GapBetween(std::vector<double> const& values, std::size_t from, std::size_t to)
{
    std::size_t index = from + 1;
    while (index < to && !std::isnan(values[index])) ++index;
    return index;
}

/** @brief A curve thinned in a former frame, with the points and the width it was made for. */
struct KeptCurve final
{
    std::vector<double> updates;
    std::vector<double> values;
    std::size_t columns = 0;
    bool logarithmic = false;
    editor::Series thin;
    /** @brief The last frame that drew it. */
    int frame = 0;
};

/** @brief Whether two lists hold the same numbers, bit for bit: a missing value is one like the others. */
bool SameNumbers(std::vector<double> const& first, std::vector<double> const& second) noexcept
{
    return first.size() == second.size()
        && (first.empty() || std::memcmp(first.data(), second.data(), first.size() * sizeof(double)) == 0);
}

/**
 * @brief ThinCurve, kept from one frame to the next while the curve and the width stay the same.
 * @details The points themselves are compared, which costs little beside thinning them: whatever
 * changed the curve, it is never drawn from its former points. Valid until the next call.
 */
editor::Series const& ThinnedOnce(editor::Series const& series, std::size_t columns, bool logarithmic)
{
    static std::vector<KeptCurve> kept;
    int const frame = ImGui::GetFrameCount();
    auto curve = std::find_if(kept.begin(), kept.end(), [&](KeptCurve const& other) {
        return other.columns == columns && other.logarithmic == logarithmic && SameNumbers(other.values, series.values)
            && SameNumbers(other.updates, series.updates);
    });
    if (curve == kept.end())
    {
        // Those of a page or of a run no longer shown leave with the first new one.
        kept.erase(std::remove_if(kept.begin(), kept.end(),
                       [frame](KeptCurve const& other) { return other.frame != frame && other.frame != frame - 1; }),
            kept.end());
        kept.push_back({series.updates, series.values, columns, logarithmic, ThinCurve(series, columns, logarithmic), frame});
        curve = std::prev(kept.end());
    }
    curve->frame = frame;
    return curve->thin;
}

/** @brief Room beside the plot, in font sizes: half of the label of the last update stands in it. */
constexpr float SidePaddingInEms = 1.75F;
/** @brief Kept free at the right of the frame of a plot: the last column of a table would cut the line of the frame. */
constexpr float RightSideInPixels = 2.F;
/** @brief Space between a level and its name, in pixels. */
constexpr float ReferenceGap = 2.F;
/** @brief Digits of a value read under the pointer. */
constexpr int ReadDigits = 4;
/** @brief Radius of the marks on the points read, in pixels. */
constexpr float ReadMarkRadius = 3.5F;

/** @brief The point of a curve nearest to the pointer. */
struct ReadPoint final
{
    std::string name;
    ImVec4 color;
    double update = 0.0;
    double value = 0.0;
};

/** @brief Whether the plot being drawn is one of BeginCurvePlot, and what the pointer reads in it. */
bool reading = false;
bool readPercent = false;
std::vector<ReadPoint> readPoints;

/** @brief A fraction in percent. */
std::string PercentText(double fraction, int digits)
{
    return editor::GeneralText(100.0 * fraction, digits) + " %";
}

/** @brief A label of an axis of fractions. */
int PercentTick(double fraction, char* text, int size, void*)
{
    return std::snprintf(text, static_cast<std::size_t>(size), "%s", PercentText(fraction, ReadDigits).c_str());
}

/** @brief The point of `series` nearest to the pointer; nothing when there is no point, or none with a value there. */
std::optional<std::size_t> NearestPoint(editor::Series const& series, double update)
{
    std::size_t const count = std::min(series.updates.size(), series.values.size());
    if (count == 0) return std::nullopt;
    auto const begin = series.updates.begin();
    auto const after = static_cast<std::size_t>(std::lower_bound(begin, begin + static_cast<std::ptrdiff_t>(count), update) - begin);
    std::size_t nearest = std::min(after, count - 1);
    if (after > 0 && (after == count || update - series.updates[after - 1] < series.updates[after] - update)) nearest = after - 1;
    return std::isfinite(series.values[nearest]) ? std::optional<std::size_t>(nearest) : std::nullopt;
}

/** @brief Marks the points read, and keeps those of one update: the one nearest to the pointer. */
void MarkReadPoints()
{
    double const pointer = ImPlot::GetPlotMousePos().x;
    auto const nearest = std::min_element(readPoints.begin(), readPoints.end(), [pointer](ReadPoint const& first, ReadPoint const& second) {
        return std::abs(first.update - pointer) < std::abs(second.update - pointer);
    });
    double const update = nearest->update;
    readPoints.erase(std::remove_if(readPoints.begin(), readPoints.end(), [update](ReadPoint const& point) { return point.update != update; }),
        readPoints.end());
    ImPlot::PushPlotClipRect();
    ImDrawList& drawList = *ImPlot::GetPlotDrawList();
    float const across = ImPlot::PlotToPixels(update, 0.0).x;
    float const top = ImPlot::GetPlotPos().y;
    drawList.AddLine(ImVec2(across, top), ImVec2(across, top + ImPlot::GetPlotSize().y), ImGui::GetColorU32(FrameOutline));
    for (ReadPoint const& point : readPoints)
        drawList.AddCircleFilled(ImPlot::PlotToPixels(point.update, point.value), ReadMarkRadius, ImGui::GetColorU32(point.color));
    ImPlot::PopPlotClipRect();
}

/** @brief The update under the pointer and the value of each curve there; a curve alone needs no name. */
void DrawReadPoints()
{
    if (!ImGui::BeginTooltip()) return;
    FaintLine(("Update " + editor::GeneralText(readPoints.front().update, 9)).c_str());
    for (ReadPoint const& point : readPoints)
    {
        std::string const value = readPercent ? PercentText(point.value, ReadDigits) : editor::GeneralText(point.value, ReadDigits);
        if (readPoints.size() > 1)
        {
            ImGui::TextColored(point.color, "%s", point.name.c_str());
            ImGui::SameLine();
        }
        ImGui::TextUnformatted(value.c_str());
    }
    ImGui::EndTooltip();
}

} // namespace

editor::Series ThinCurve(editor::Series const& series, std::size_t columns, bool logarithmic)
{
    columns = std::max<std::size_t>(columns, 1);
    std::size_t const count = std::min(series.updates.size(), series.values.size());
    if (count <= 2 * columns)
    {
        return series;
    }
    editor::Series thin;
    thin.name = series.name;
    thin.label = series.label;
    thin.updates.reserve(2 * columns + 2);
    thin.values.reserve(2 * columns + 2);
    std::size_t last = 0;
    auto const keep = [&](std::size_t index) {
        if (!thin.updates.empty())
        {
            if (index == last) return;
            if (std::size_t const gap = GapBetween(series.values, last, index); gap < index && !std::isnan(series.values[index]))
            {
                thin.updates.push_back(series.updates[gap]);
                thin.values.push_back(series.values[gap]);
            }
        }
        thin.updates.push_back(series.updates[index]);
        thin.values.push_back(series.values[index]);
        last = index;
    };
    double const start = series.updates.front();
    double const scale = static_cast<double>(columns) / (series.updates[count - 1] - start);
    auto const columnOf = [&](std::size_t index) { return std::floor((series.updates[index] - start) * scale); };
    keep(0);
    for (std::size_t begin = 0; begin < count;)
    {
        double const column = columnOf(begin);
        std::optional<std::size_t> lowest;
        std::optional<std::size_t> highest;
        std::size_t index = begin;
        do
        {
            double const value = series.values[index];
            // A logarithmic axis has no place for 0: the lowest is the lowest it can show, if any.
            bool const lower = !lowest || (logarithmic && series.values[*lowest] <= 0.0 && value > 0.0)
                || (value < series.values[*lowest] && !(logarithmic && value <= 0.0 && series.values[*lowest] > 0.0));
            if (!std::isnan(value) && lower) lowest = index;
            if (!std::isnan(value) && (!highest || value > series.values[*highest])) highest = index;
            ++index;
        } while (index < count && columnOf(index) == column);
        if (lowest)
        {
            keep(std::min(*lowest, *highest));
            keep(std::max(*lowest, *highest));
        }
        begin = index;
    }
    keep(count - 1);
    return thin;
}

void PlotCurve(char const* label, editor::Series const& series, ImPlotLineFlags flags, ImPlotMarker marker,
    bool logarithmic)
{
    if (series.values.empty())
    {
        return;
    }
    float const width = ImPlot::GetPlotSize().x / (marker == ImPlotMarker_None ? 1.F : MarkerWidth);
    std::size_t const columns = width > 1.F ? static_cast<std::size_t>(width) : 1;
    if (marker != ImPlotMarker_None)
    {
        ImPlot::SetNextMarkerStyle(marker, MarkerRadius);
    }
    auto const draw = [&](editor::Series const& points) {
        ImPlot::PlotLine(label, points.updates.data(), points.values.data(), static_cast<int>(points.values.size()), flags);
    };
    if (series.values.size() <= 2 * columns)
    {
        draw(series);
    }
    else
    {
        draw(ThinnedOnce(series, columns, logarithmic));
    }
    if (!reading || !ImPlot::IsPlotHovered()) return;
    if (std::optional<std::size_t> const nearest = NearestPoint(series, ImPlot::GetPlotMousePos().x))
        readPoints.push_back({label, ImPlot::GetLastItemColor(), series.updates[*nearest], series.values[*nearest]});
}

bool BeginCurvePlot(char const* id, CurvePlot const& plot)
{
    ImPlotFlags const flags = ImPlotFlags_NoMenus | ImPlotFlags_NoBoxSelect | ImPlotFlags_NoMouseText
        | (plot.named ? ImPlotFlags_None : ImPlotFlags_NoLegend);
    float const em = ImGui::GetFontSize();
    ImPlot::PushStyleVar(ImPlotStyleVar_PlotPadding, ImVec2(SidePaddingInEms * em, ImPlot::GetStyle().PlotPadding.y));
    // Whole pixels: the last line of the frame would else be cut.
    if (!ImPlot::BeginPlot(id, ImVec2(-RightSideInPixels, std::floor(plot.heightInEms * em)), flags))
    {
        ImPlot::PopStyleVar();
        return false;
    }
    // Neither axis can be dragged: the pointer over one lights nothing.
    constexpr ImPlotAxisFlags Axis = ImPlotAxisFlags_AutoFit | ImPlotAxisFlags_NoHighlight;
    ImPlot::SetupAxes(nullptr, nullptr, Axis, Axis);
    if (plot.percent) ImPlot::SetupAxisFormat(ImAxis_Y1, PercentTick);
    if (plot.named) ImPlot::SetupLegend(ImPlotLocation_NorthEast, ImPlotLegendFlags_Outside);
    if (plot.logarithmic) ImPlot::SetupAxisScale(ImAxis_Y1, ImPlotScale_Log10);
    reading = true;
    readPercent = plot.percent;
    readPoints.clear();
    return true;
}

void EndCurvePlot()
{
    bool const read = !readPoints.empty();
    if (read) MarkReadPoints();
    ImPlot::EndPlot();
    ImPlot::PopStyleVar();
    reading = false;
    if (read) DrawReadPoints();
}

void PlotUpdates(char const* label, std::vector<double> const& updates)
{
    if (updates.empty()) return;
    ImPlot::SetNextLineStyle(FaintText);
    ImPlot::PlotInfLines(label, updates.data(), static_cast<int>(updates.size()));
}

void PlotAccent(editor::Series const& series)
{
    if (series.values.empty())
    {
        return;
    }
    ImPlot::SetNextLineStyle(PrimaryAccent);
    // A first point alone makes no line: it is marked, or the plot looks empty.
    PlotCurve(series.label.c_str(), series, ImPlotLineFlags_SkipNaN, series.values.size() == 1 ? ImPlotMarker_Circle : ImPlotMarker_None);
}

void PlotReference(editor::Series const* series, double level, char const* label)
{
    ImVec4 const color = HealthColor(editor::Health::Watch);
    if (series != nullptr && !series->updates.empty())
    {
        double const updates[2] = {series->updates.front(), series->updates.back()};
        double const levels[2] = {level, level};
        ImPlot::SetNextLineStyle(color);
        ImPlot::PlotLine(label, updates, levels, 2);
    }
    // Named inside the plot, at its right end: a tag of the axis would hide its labels.
    ImVec2 const corner = ImPlot::GetPlotPos();
    ImVec2 const plot = ImPlot::GetPlotSize();
    ImVec2 const size = ImGui::CalcTextSize(label);
    float const line = ImPlot::PlotToPixels(0.0, level).y;
    bool const high = line < corner.y + 0.5F * plot.y;
    ImPlot::PushPlotClipRect();
    ImGui::PushStyleColor(ImGuiCol_Text, color);
    ImGui::RenderText(ImVec2(corner.x + plot.x - size.x - ReferenceGap, high ? line + ReferenceGap : line - size.y - ReferenceGap), label);
    ImGui::PopStyleColor();
    ImPlot::PopPlotClipRect();
}

} // namespace ppokit::studio
