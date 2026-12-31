// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The words of a metric (documented in the header).
 */
#include "evaluation_text.hpp"

#include "ppokit/editor/evaluation_document.hpp"

#include <cctype>
#include <cmath>
#include <cstdio>

namespace ppokit::studio {

std::string ValueText(double value)
{
    if (!std::isfinite(value))
    {
        return "n/a";
    }
    char text[32];
    std::snprintf(text, sizeof(text), "%.4g", value);
    return text;
}

std::string MetricText(std::string const& metric, double value, std::vector<schema::EpisodeMetric> const& metrics)
{
    if (!std::isfinite(value)) return "n/a";
    if (editor::IsRateMetric(metric)) return ValueText(value * 100.) + " %";
    if (metric == "mean_length") return ValueText(value) + " steps";
    for (auto const& item : metrics)
        if (!item.unit.empty() && item.name + ".mean" == metric) return ValueText(value) + " " + item.unit;
    return ValueText(value);
}

std::string ScoreText(std::string const& metric, double value, std::vector<schema::EpisodeMetric> const& metrics,
    double target)
{
    if (!std::isfinite(value) || !editor::IsRateMetric(metric)) return MetricText(metric, value, metrics);
    // 1 above the target, -1 below, 0 when they read the same.
    auto const side = [target](double percent) {
        double const gap = percent - target * 100.;
        return std::abs(gap) < 1e-6 ? 0 : (gap > 0. ? 1 : -1);
    };
    auto const untrue = [value, target, side](double percent) {
        return (percent >= 100. && value < 1.) || (percent <= 0. && value > 0.)
            || (std::isfinite(target) && side(percent) != side(value * 100.));
    };
    constexpr int MostDecimals = 4;
    int decimals = 0;
    double shown = std::round(value * 100.);
    for (double scale = 10.; untrue(shown) && decimals < MostDecimals; scale *= 10.)
    {
        shown = std::round(value * 100. * scale) / scale;
        ++decimals;
    }
    char text[32];
    std::snprintf(text, sizeof(text), "%.*f %%", decimals, shown);
    return text;
}

std::string MetricTitle(std::string const& name, std::vector<schema::EpisodeMetric> const& metrics)
{
    if (name == "success_rate") return "Termination rate";
    if (name == "truncation_rate") return "Truncation rate";
    if (name == "mean_length") return "Mean episode length";
    if (name == "mean_return") return "Return per episode";
    std::string title = name;
    for (auto const& metric : metrics)
        if (metric.name + (metric.kind == schema::MetricKind::Flag ? ".rate" : ".mean") == name && !metric.label.empty()) title = metric.label;
    // Beside "Return per episode", a name of the task starts like a title too.
    if (!title.empty()) title.front() = static_cast<char>(std::toupper(static_cast<unsigned char>(title.front())));
    return title;
}

std::string MetricHelp(std::string const& name)
{
    if (name == "success_rate") return name + ": share of the episodes that ended before the time limit, lost ones included.";
    if (name == "truncation_rate") return name + ": share of the episodes that the time limit stopped.";
    if (name == "mean_length") return name + ": steps of an episode, on average.";
    if (name == "mean_return") return name + ": what the agent earns in an episode, on average.";
    return editor::IsRateMetric(name) ? name + ": share of the episodes where the task says yes."
                                      : name + ": mean over the episodes where it applies.";
}

std::string Shortfall(std::string const& metric, bool atLeast, double threshold, double value,
    std::vector<schema::EpisodeMetric> const& metrics)
{
    if (!std::isfinite(value)) return metric + " n/a";
    return metric + (atLeast ? " below " : " above ") + MetricText(metric, threshold, metrics);
}

editor::Health PassHealth(bool passed) noexcept
{
    return passed ? editor::Health::Good : editor::Health::Watch;
}

} // namespace ppokit::studio
