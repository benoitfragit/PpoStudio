// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file studio/plot_curve.cpp
 * @brief Thinning and drawing of the curves of a run.
 */
#include "plot_curve.hpp"

#include <imgui.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iterator>
#include <optional>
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
}

} // namespace ppokit::studio
