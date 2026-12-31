// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The curves of a run, drawn at a cost that follows the width of the plot, not the length of the run.
 * @details Every plot with one point per update draws through PlotCurve. A curve with more points
 * than the plot has pixels keeps, for each pixel column, its lowest and its highest point: the
 * drawing is the same, and neither the frame time nor the vertices grow with the training.
 */
#pragma once

#include "ppokit/editor/run_series.hpp"

#include <implot.h>

#include <cstddef>
#include <vector>

namespace ppokit::studio {

/**
 * @brief The points of a curve worth drawing on `columns` pixel columns.
 * @details A curve of at most two points per column comes back as it is. Else the first and the last point
 * stay (the axes keep their limits), with the lowest and the highest point of each column in their
 * order, and a missing value (NaN) wherever the points left out held one, so that no gap is closed.
 * @param series The curve; its updates ascend.
 * @param columns Width of the plot, in columns; 0 counts as 1.
 * @param logarithmic Whether the values go on a logarithmic axis: the lowest point kept is then above 0 if one is.
 */
editor::Series ThinCurve(editor::Series const& series, std::size_t columns, bool logarithmic = false);

/**
 * @brief Draws a curve in the plot begun, with the next line style if one was set.
 * @param label Name of the curve in the legend.
 * @param series The curve; nothing is drawn when it is empty.
 * @param flags ImPlotLineFlags_SkipNaN joins the points around a missing value; ImPlotLineFlags_None leaves the gap.
 * @param marker Mark on each point, or ImPlotMarker_None.
 * @param logarithmic Whether the axis of the values is logarithmic.
 */
void PlotCurve(char const* label, editor::Series const& series, ImPlotLineFlags flags = ImPlotLineFlags_SkipNaN,
    ImPlotMarker marker = ImPlotMarker_None, bool logarithmic = false);

/** @brief Height of the plot of one curve, and of a plot that holds several, in font sizes. */
inline constexpr float CurveHeightInEms = 9.F;
inline constexpr float CurvesHeightInEms = 14.F;

/** @brief How a plot of curves, one point per update, looks. */
struct CurvePlot final
{
    float heightInEms = CurveHeightInEms;
    /** @brief The curves are named beside the plot (a click on a name hides its curve): for a plot that holds several. */
    bool named = false;
    /** @brief The values span orders of magnitude. */
    bool logarithmic = false;
    /** @brief The values are fractions: read in percent. */
    bool percent = false;
};

/**
 * @brief Opens a plot whose axes follow its curves. The pointer over it reads the update under it, with the value of each
 *        curve of PlotCurve there.
 * @return False when it is clipped: draw nothing then, and do not call EndCurvePlot.
 */
bool BeginCurvePlot(char const* id, CurvePlot const& plot = {});

/** @brief Closes the plot of BeginCurvePlot. */
void EndCurvePlot();

/** @brief One curve in the accent color: a plot that holds a single series needs no legend. */
void PlotAccent(editor::Series const& series);

/**
 * @brief A level a curve is compared with: an amber horizontal line, named on the axis.
 * @param series The curve compared: the line spans its updates, so that the axis fits both.
 */
void PlotReference(editor::Series const* series, double level, char const* label);

/** @brief Updates where something changed: faint vertical lines. */
void PlotUpdates(char const* label, std::vector<double> const& updates);

} // namespace ppokit::studio
