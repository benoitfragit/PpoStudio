// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief How the Evaluation page writes a metric: its name, what was measured and its target, in the units of the task.
 */
#pragma once

#include "ppokit/editor/run_health.hpp"
#include "ppokit/schema/task_schema.hpp"

#include <limits>
#include <string>
#include <vector>

namespace ppokit::studio {

/** @brief The text of a value: "n/a" for NaN (a metric that never applied). */
std::string ValueText(double value);

/** @brief A target as the file of the suite gives it, a rate in percents: the evaluator compares fractions. */
std::string MetricText(std::string const& metric, double value, std::vector<schema::EpisodeMetric> const& metrics);

/** @brief What was measured: a rate in whole percents, as on the other pages, with decimals only to tell it from its target, all or none. */
std::string ScoreText(std::string const& metric, double value, std::vector<schema::EpisodeMetric> const& metrics,
    double target = std::numeric_limits<double>::quiet_NaN());

/** @brief A metric in plain words: its label of task.json, or the words of a built-in one. */
std::string MetricTitle(std::string const& name, std::vector<schema::EpisodeMetric> const& metrics);

/** @brief Tooltip of a metric: its identifier, which the suites use, and what it is. */
std::string MetricHelp(std::string const& name);

/** @brief What a missed condition says: "success.rate below 95 %". */
std::string Shortfall(std::string const& metric, bool atLeast, double threshold, double value,
    std::vector<schema::EpisodeMetric> const& metrics);

/** @brief Color of a test. */
editor::Health PassHealth(bool passed) noexcept;

} // namespace ppokit::studio
