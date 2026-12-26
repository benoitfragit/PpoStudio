// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file studio/plot_curve.hpp
 * @brief The curves of a run, drawn at a cost that follows the width of the plot, not the length of the run.
 * @details Every plot with one point per update draws through PlotCurve. A curve with more points
 * than the plot has pixels keeps, for each pixel column, its lowest and its highest point: the
 * drawing is the same, and neither the frame time nor the vertices grow with the training.
 */
#pragma once

#include "ppokit/editor/run_series.hpp"

#include <implot.h>

#include <cstddef>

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

} // namespace ppokit::studio
