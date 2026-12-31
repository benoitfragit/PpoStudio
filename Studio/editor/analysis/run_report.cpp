// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file src/editor/run_report.cpp
 * @brief One self-contained HTML page that explains a training run, made from its journal.
 */
#include "ppokit/editor/run_report.hpp"

#include "ppokit/artifacts/atomic_file.hpp"
#include "ppokit/editor/learning_guide.hpp"
#include "ppokit/editor/number_text.hpp"
#include "ppokit/editor/ppo_help.hpp"
#include "ppokit/editor/probe_series.hpp"
#include "ppokit/editor/run_health.hpp"
#include "ppokit/editor/run_series.hpp"
#include "ppokit/editor/run_compare.hpp"
#include "ppokit/editor/run_assistant.hpp"

#include "sac_journal.hpp"

#include "ppokit/editor/imitation_progress.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <iterator>
#include <optional>
#include <ostream>
#include <utility>

#ifndef PPOSTUDIO_VERSION
#define PPOSTUDIO_VERSION "unknown"
#endif

namespace ppokit::editor {
namespace {

// --- Chart geometry (SVG user units) -------------------------------------------------------
constexpr double ChartWidth = 720.0;
constexpr double ChartHeight = 220.0;
constexpr double PlotLeft = 72.0;
constexpr double PlotRight = 704.0;
constexpr double PlotTop = 14.0;
constexpr double PlotBottom = 184.0;
/** @brief Gap between an axis and its labels. */
constexpr double LabelGap = 6.0;
/** @brief Baseline offset of the x labels under the plot. */
constexpr double XLabelOffset = 18.0;
/** @brief Half the font height, to centre a label on a line. */
constexpr double HalfFont = 4.0;
/** @brief Share of the range added above and below a flat curve. */
constexpr double FlatPadding = 0.1;
/** @brief Fewest points a reduced curve keeps: the first, the last and one bucket. */
constexpr std::size_t MinimumPoints = 4;
/** @brief Half-width of the x range of a curve with a single update. */
constexpr double SingleUpdateHalfWidth = 0.5;
/** @brief Radius of the dot drawn for a point with a gap on both sides, which a path would not show. */
constexpr double PointRadius = 2.2;
/** @brief Significant digits of a value, and of a time under a minute. */
constexpr int ValueDigits = 4;
constexpr int SecondsDigits = 3;
/** @brief Decimals of an SVG coordinate and of a share in percent. */
constexpr int CoordinateDecimals = 1;
constexpr int ShareDecimals = 1;

// --- Stacked time bar ------------------------------------------------------------------------
constexpr double BarHeight = 28.0;
constexpr double Percent = 100.0;
constexpr double SecondsPerMinute = 60.0;

/** @brief The statistics of every algorithm charted, in display order (the KL falls back to max_approx_kl). */
constexpr char const* ChartedMetrics[] = {"approx_kl", "clip_fraction", "entropy", "explained_variance", "value_loss",
    "action_value_mean", "exploration", "temperature", "actor_loss", "critic_loss", "agreement", "imitation_loss", "validation_loss"};
constexpr char const* KlFallback = "max_approx_kl";

/** @brief The parts of the time of an update, as the `timing` block names them. */
constexpr char const* DecideSeconds = "decide_seconds";
constexpr char const* EnvironmentSeconds = "environment_seconds";
constexpr char const* RecordSeconds = "record_seconds";
constexpr char const* CollectionSeconds = "collection_seconds";
constexpr char const* UpdateSeconds = "update_seconds";
constexpr char const* StepsPerSecond = "environment_steps_per_second";
/** @brief A statistic only a team (MAPPO) learner journals: its presence tells a team run. */
constexpr char const* TeamOnlyMetric = "learnable_rows";
/** @brief A statistic only DQN journals. */
constexpr char const* DqnOnlyMetric = "exploration";

constexpr char const* Style = R"css(
:root{--bg:#fbfbfa;--fg:#1f2328;--muted:#5d646d;--card:#ffffff;--border:#d9dce0;--line:#2a6fdb;--ref:#b3541e;
--good:#1a7f37;--watch:#9a6700;--problem:#cf222e;--unknown:#6e7781;
--p0:#2a6fdb;--p1:#1a9e77;--p2:#d95f02;--p3:#7570b3;--p4:#a6761d;}
@media (prefers-color-scheme:dark){:root{--bg:#16181b;--fg:#e6e8eb;--muted:#9aa3ad;--card:#1f2226;--border:#363b42;
--line:#6ea8ff;--ref:#f0a36b;--good:#4ac26b;--watch:#d4a72c;--problem:#ff7b72;--unknown:#8b949e;
--p0:#6ea8ff;--p1:#4cc9a0;--p2:#f59a4a;--p3:#a8a2f0;--p4:#d6b25e;}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:800px;margin:0 auto;padding:24px 16px 48px}
h1{font-size:26px;margin:0 0 4px}h2{font-size:20px;margin:36px 0 8px;border-bottom:1px solid var(--border);padding-bottom:4px}
h3{font-size:16px;margin:0 0 4px}
p{margin:6px 0}.muted{color:var(--muted)}
.facts{display:flex;flex-wrap:wrap;gap:8px;margin:12px 0 0;padding:0}
.facts div{background:var(--card);border:1px solid var(--border);border-radius:6px;padding:6px 12px}
.facts dt{font-size:12px;color:var(--muted)}.facts dd{margin:0;font-weight:600}
.card{background:var(--card);border:1px solid var(--border);border-left:4px solid var(--unknown);border-radius:6px;
padding:10px 14px;margin:10px 0}
.card.good{border-left-color:var(--good)}.card.watch{border-left-color:var(--watch)}
.card.problem{border-left-color:var(--problem)}
.badge{display:inline-block;font-size:12px;font-weight:600;border-radius:10px;padding:0 8px;margin-left:6px;color:#fff;
background:var(--unknown)}
.badge.good{background:var(--good)}.badge.watch{background:var(--watch)}.badge.problem{background:var(--problem)}
.headline{font-size:18px;font-weight:600}
figure{margin:16px 0;background:var(--card);border:1px solid var(--border);border-radius:6px;padding:10px 14px}
figcaption{font-size:14px}
svg{display:block;width:100%;height:auto}
svg text{fill:var(--muted);font:12px system-ui,sans-serif}
.axis{fill:none;stroke:var(--border);stroke-width:1}.curve{fill:none;stroke:var(--line);stroke-width:1.6}
.point{fill:var(--line)}
.reference{fill:none;stroke:var(--ref);stroke-width:1;stroke-dasharray:5 4}svg text.reflabel{fill:var(--ref)}
table{border-collapse:collapse;width:100%;font-size:14px;margin:8px 0}
th,td{border-bottom:1px solid var(--border);padding:4px 8px;text-align:left;vertical-align:top}
td.num,th.num{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
.pass{color:var(--good);font-weight:600}.fail{color:var(--problem);font-weight:600}
.swatch{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:6px}
.p0{fill:var(--p0);background:var(--p0)}.p1{fill:var(--p1);background:var(--p1)}.p2{fill:var(--p2);background:var(--p2)}
.p3{fill:var(--p3);background:var(--p3)}.p4{fill:var(--p4);background:var(--p4)}
footer{margin-top:40px;font-size:13px;color:var(--muted);text-align:center}
)css";

/** @brief A number for display: four significant digits, "n/a" when it is not finite. */
std::string FormatNumber(double value)
{
    return std::isfinite(value) ? GeneralText(value, ValueDigits) : std::string("n/a");
}

/** @brief A coordinate of the SVG, one decimal. */
std::string Coordinate(double value)
{
    return FixedText(value, CoordinateDecimals);
}

std::string FormatShare(double share)
{
    return FixedText(Percent * share, ShareDecimals) + " %";
}

/** @brief Seconds below a minute keep three digits ("0.0412 s"); longer times read as durations. */
std::string FormatSeconds(double seconds)
{
    if (seconds >= SecondsPerMinute)
    {
        return FormatDuration(seconds);
    }
    return GeneralText(seconds, SecondsDigits) + " s";
}

/** @brief A rate rounded to a whole number ("66021"). */
std::string FormatRate(double rate)
{
    return FixedText(rate, 0);
}

char const* HealthClass(Health health) noexcept
{
    switch (health)
    {
    case Health::Good:
        return "good";
    case Health::Watch:
        return "watch";
    case Health::Problem:
        return "problem";
    case Health::Unknown:
        break;
    }
    return "unknown";
}

char const* HealthWord(Health health, bool tooEarly) noexcept
{
    switch (health)
    {
    case Health::Good:
        return "Good";
    case Health::Watch:
        return "Worth a look";
    case Health::Problem:
        return "Needs attention";
    case Health::Unknown:
        break;
    }
    return tooEarly ? "Too early" : "Inconclusive";
}

char const* TrendWord(Trend trend, bool tooEarly) noexcept
{
    switch (trend)
    {
    case Trend::Up:
        return "rising";
    case Trend::Flat:
        return "flat";
    case Trend::Down:
        return "falling";
    case Trend::Unknown:
        break;
    }
    return tooEarly ? "no trend yet" : "inconclusive trend";
}

std::string Badge(Health health, bool tooEarly)
{
    return std::string("<span class=\"badge ") + HealthClass(health) + "\">" + HealthWord(health, tooEarly) + "</span>";
}

/** @brief "What it is. Healthy: typical." from a help entry, or empty without one. */
std::string HelpCaption(std::string_view name)
{
    HelpEntry const* const help = FindHelp(name);
    if (help == nullptr)
    {
        return {};
    }
    return std::string(help->what) + " What good looks like: " + help->typical;
}

std::optional<double> NamedValue(runtime::NamedValues const& values, std::string_view name)
{
    for (auto const& [key, value] : values)
    {
        if (key == name)
        {
            return value;
        }
    }
    return std::nullopt;
}

/** @brief Whether a team (MAPPO) learner wrote the journal: its updates carry team-only statistics. */
bool IsTeamJournal(runtime::RunLog const& log)
{
    for (runtime::UpdateRecord const& record : log.updates)
    {
        if (NamedValue(record.ppo, TeamOnlyMetric))
        {
            return true;
        }
    }
    return false;
}

// --- Header and verdict ----------------------------------------------------------------------

std::string Fact(std::string_view label, std::string const& value)
{
    return "<div><dt>" + EscapeHtml(label) + "</dt><dd>" + EscapeHtml(value) + "</dd></div>";
}

std::string HeaderSection(runtime::RunLog const& log, RunReportOptions const& options)
{
    std::string const title = options.projectName.empty() ? log.header.task : options.projectName;
    std::string html = "<header><h1>Training report: " + EscapeHtml(title) + "</h1>";
    html += "<p class=\"muted\">Task <strong>" + EscapeHtml(log.header.task) + "</strong>";
    if (!log.header.channels.empty())
    {
        html += ", " + std::to_string(log.header.channels.size()) + " reward channel"
            + (log.header.channels.size() == 1 ? "" : "s");
    }
    html += ".</p>";
    if (log.updates.empty())
    {
        html += "<p>The journal has no update yet: the run has only started.</p></header>";
        return html;
    }
    std::size_t steps = 0;
    std::size_t episodes = 0;
    for (runtime::UpdateRecord const& record : log.updates)
    {
        steps += record.rewards.steps;
        episodes += record.rewards.episodes;
    }
    runtime::UpdateRecord const& last = log.updates.back();
    html += "<dl class=\"facts\">";
    html += Fact("Training time", FormatDuration(last.elapsedSeconds));
    html += Fact("Updates", std::to_string(last.update));
    if (!IsImitationJournal(log))
    {
        // The journal counts one step per agent that acted: in a team, several per step of an environment.
        html += Fact(IsTeamJournal(log) ? "Agent steps" : "Environment steps", std::to_string(steps));
        html += Fact("Episodes ended", std::to_string(episodes));
    }
    html += "</dl>";
    html += "<p class=\"muted\">";
    html += IsImitationJournal(log)
        ? "This run copies a teacher: it learns from recorded episodes (demonstrations) and plays nothing itself, so it has no "
          "return. The tests make the copy play."
        : IsSacJournal(log)
        ? "A SAC run alternates two phases: it collects steps of the environment into its replay memory, then teaches the "
          "actor and two critics from steps drawn in that memory."
        : NamedValue(last.ppo, DqnOnlyMetric)
        ? "A DQN run alternates two phases: it collects steps of the environment into its replay memory, then teaches the "
          "network from steps drawn in that memory."
        : "A PPO run alternates two phases: it collects steps of the environment with the current "
          "policy, then updates the policy and its critic from them.";
    html += " Each update is one point on the curves below.</p>";
    html += "</header>";
    return html;
}

std::string CardHtml(HealthCard const& card)
{
    std::string html = std::string("<div class=\"card ") + HealthClass(card.health) + "\"><h3>" + EscapeHtml(card.title)
        + Badge(card.health, card.tooEarly) + "</h3>";
    html += "<p><strong>" + EscapeHtml(card.value) + "</strong> <span class=\"muted\">(" + TrendWord(card.trend, card.tooEarly)
        + ")</span></p>";
    html += "<p>" + EscapeHtml(card.message) + "</p>";
    if (HelpEntry const* const help = card.metric.empty() ? nullptr : FindHelp(card.metric))
    {
        html += "<p class=\"muted\">" + EscapeHtml(help->what) + "</p>";
    }
    return html + "</div>";
}

std::string QuestionHtml(LearningQuestion const& question)
{
    std::string html = std::string("<div class=\"card ") + HealthClass(question.health) + "\"><h3>"
        + EscapeHtml(question.question) + Badge(question.health, question.tooEarly) + "</h3>";
    html += "<p><strong>" + EscapeHtml(question.verdict) + "</strong></p>";
    html += "<p class=\"muted\">Measured by " + EscapeHtml(question.technical);
    for (LearningFigure const& figure : question.figures)
    {
        HelpEntry const* const help = FindHelp(figure.metric);
        html += "; " + EscapeHtml(help != nullptr ? help->title : figure.metric) + ": " + EscapeHtml(figure.text);
    }
    html += ".</p>";
    if (!question.setting.empty())
    {
        HelpEntry const* const help = FindHelp(question.setting);
        html += "<p class=\"muted\">Setting to change: <strong>" + EscapeHtml(question.setting) + "</strong>";
        if (help != nullptr)
        {
            html += " (" + EscapeHtml(help->title) + ")";
        }
        html += ".</p>";
    }
    return html + "</div>";
}

std::string VerdictSection(RunSummary const& summary, std::vector<HealthCard> const& cards,
    std::vector<LearningQuestion> const& questions)
{
    std::string html = "<section id=\"verdict\"><h2>Verdict</h2>";
    html += std::string("<div class=\"card ") + HealthClass(summary.health) + "\"><p class=\"headline\">"
        + EscapeHtml(summary.headline) + "</p><p>" + EscapeHtml(summary.sentence) + "</p></div>";
    html += "<p class=\"muted\">The verdicts are rules of thumb over the last " + std::to_string(HealthWindow)
        + " updates, compared with " + std::to_string(TrendDistance)
        + " updates earlier. They say where to look, not whether the policy is good: only an evaluation on "
          "independent seeds says that.</p>";
    for (HealthCard const& card : cards)
    {
        html += CardHtml(card);
    }
    if (!questions.empty())
    {
        html += "<h3>What the training statistics say</h3>";
        for (LearningQuestion const& question : questions)
        {
            html += QuestionHtml(question);
        }
    }
    return html + "</section>";
}

std::string CriticInvestigation(runtime::RunLog const& log, std::vector<HealthCard> const& cards)
{
    auto const* probe = IsSacJournal(log) ? nullptr : RecentCriticProbe(log, cards);
    if (!probe) return {};
    auto const remarks = CheckProbes(log, "critic");
    if (remarks.empty())
    {
        return {};
    }
    std::string html = "<section><h2>Investigating a return drop</h2><div class=\"card watch\">"
        "<p>Return per episode fell. Mean explained variance was negative over the last " + std::to_string(HealthWindow)
        + " updates.</p><h3>Critic probe at update "
        + std::to_string(probe->update) + "</h3><ul>";
    for (auto const& remark : remarks)
    {
        html += "<li>" + EscapeHtml(remark.message) + "</li>";
    }
    return html + "</ul><p>This snapshot does not establish a cause. Compare these blocks across updates "
        "and check which reward channels changed before the drop.</p></div></section>\n";
}

// --- Curves --------------------------------------------------------------------------------

/** @brief A level drawn across a chart (the target KL...). */
struct Reference final
{
    double value = 0.0;
    std::string label;
};

bool IsDigit(char character) noexcept
{
    return std::isdigit(static_cast<unsigned char>(character)) != 0;
}

/** @brief "target KL (0.02)"; a label that already holds its number ("30 %") is kept as it is. */
std::string ReferenceText(Reference const& reference)
{
    if (reference.label.empty())
    {
        return FormatNumber(reference.value);
    }
    bool const numbered = std::any_of(reference.label.begin(), reference.label.end(), IsDigit);
    return numbered ? reference.label : reference.label + " (" + FormatNumber(reference.value) + ")";
}

/** @brief Smallest and largest finite values, with the indices where they are. */
struct Extremes final
{
    std::size_t minimum = 0;
    std::size_t maximum = 0;
    std::size_t last = 0;
    bool any = false;
};

Extremes FindExtremes(std::vector<double> const& values)
{
    Extremes extremes;
    for (std::size_t index = 0; index < values.size(); ++index)
    {
        if (!std::isfinite(values[index]))
        {
            continue;
        }
        if (!extremes.any || values[index] < values[extremes.minimum]) extremes.minimum = index;
        if (!extremes.any || values[index] > values[extremes.maximum]) extremes.maximum = index;
        extremes.last = index;
        extremes.any = true;
    }
    return extremes;
}

/** @brief A value range, widened when it is flat so that the curve sits inside it. */
std::pair<double, double> Range(double low, double high)
{
    if (high > low)
    {
        return {low, high};
    }
    double const padding = low != 0.0 ? std::abs(low) * FlatPadding : 1.0;
    return {low - padding, high + padding};
}

std::string SvgText(double x, double y, char const* anchor, std::string const& text, char const* cssClass = nullptr)
{
    std::string html = "<text x=\"" + Coordinate(x) + "\" y=\"" + Coordinate(y) + "\" text-anchor=\"" + anchor + "\"";
    if (cssClass != nullptr)
    {
        html += std::string(" class=\"") + cssClass + "\"";
    }
    return html + ">" + EscapeHtml(text) + "</text>";
}

/** @brief A point of a curve, in SVG units. */
struct PlotPoint final
{
    double x = 0.0;
    double y = 0.0;
};

/** @brief The runs of consecutive drawable points of a curve: a gap ends a run. */
std::vector<std::vector<PlotPoint>> CurveRuns(Series const& series, std::vector<std::size_t> const& kept,
    std::pair<double, double> const& xRange, std::pair<double, double> const& yRange)
{
    std::vector<std::vector<PlotPoint>> runs;
    bool penDown = false;
    for (std::size_t const index : kept)
    {
        double const value = series.values[index];
        if (!std::isfinite(value) || !std::isfinite(series.updates[index]))
        {
            penDown = false;
            continue;
        }
        if (!penDown)
        {
            runs.emplace_back();
        }
        runs.back().push_back(
            {PlotLeft + (series.updates[index] - xRange.first) / (xRange.second - xRange.first) * (PlotRight - PlotLeft),
                PlotBottom - (value - yRange.first) / (yRange.second - yRange.first) * (PlotBottom - PlotTop)});
        penDown = true;
    }
    return runs;
}

/**
 * @brief The marks of a curve: one path through the runs of two points or more, and a dot for
 *        each point alone between two gaps (a path of one point draws nothing in SVG).
 */
std::string CurveMarks(std::vector<std::vector<PlotPoint>> const& runs)
{
    std::string path;
    std::string dots;
    for (std::vector<PlotPoint> const& run : runs)
    {
        if (run.size() == 1)
        {
            dots += "<circle class=\"point\" cx=\"" + Coordinate(run.front().x) + "\" cy=\"" + Coordinate(run.front().y)
                + "\" r=\"" + Coordinate(PointRadius) + "\"/>";
            continue;
        }
        for (std::size_t index = 0; index < run.size(); ++index)
        {
            path += (path.empty() ? "" : " ") + std::string(index == 0 ? "M" : "L") + Coordinate(run[index].x) + " "
                + Coordinate(run[index].y);
        }
    }
    return (path.empty() ? std::string() : "<path class=\"curve\" d=\"" + path + "\"/>") + dots;
}

std::string ChartSvg(Series const& series, std::optional<Reference> const& reference, std::size_t maxPoints,
    Series const* overlay = nullptr)
{
    Extremes const extremes = FindExtremes(series.values);
    double low = series.values[extremes.minimum];
    double high = series.values[extremes.maximum];
    if (overlay)
    {
        auto const other = FindExtremes(overlay->values);
        if (other.any)
        {
            low = std::min(low, overlay->values[other.minimum]);
            high = std::max(high, overlay->values[other.maximum]);
        }
    }
    if (reference)
    {
        low = std::min(low, reference->value);
        high = std::max(high, reference->value);
    }
    std::pair<double, double> const yRange = Range(low, high);
    if (overlay && (!std::isfinite(yRange.second - yRange.first) || yRange.first == yRange.second))
        return "<p>Scale outside display range.</p>";
    double const firstUpdate = series.updates.front();
    double const lastUpdate = series.updates.back();
    std::pair<double, double> const xRange = lastUpdate > firstUpdate
        ? std::pair<double, double>{firstUpdate, lastUpdate}
        : std::pair<double, double>{firstUpdate - SingleUpdateHalfWidth, firstUpdate + SingleUpdateHalfWidth};

    std::string svg = "<svg viewBox=\"0 0 " + Coordinate(ChartWidth) + " " + Coordinate(ChartHeight)
        + "\" role=\"img\" aria-label=\"" + EscapeHtml(series.label) + " by update\">";
    svg += "<path class=\"axis\" d=\"M" + Coordinate(PlotLeft) + " " + Coordinate(PlotTop) + " L" + Coordinate(PlotLeft)
        + " " + Coordinate(PlotBottom) + " L" + Coordinate(PlotRight) + " " + Coordinate(PlotBottom) + "\"/>";
    svg += SvgText(PlotLeft - LabelGap, PlotTop + HalfFont, "end", FormatNumber(yRange.second));
    svg += SvgText(PlotLeft - LabelGap, PlotBottom + HalfFont, "end", FormatNumber(yRange.first));
    svg += SvgText(PlotLeft, PlotBottom + XLabelOffset, "start", "update " + FormatNumber(firstUpdate));
    svg += SvgText(PlotRight, PlotBottom + XLabelOffset, "end", "update " + FormatNumber(lastUpdate));
    if (reference)
    {
        double const y = PlotBottom
            - (reference->value - yRange.first) / (yRange.second - yRange.first) * (PlotBottom - PlotTop);
        svg += "<path class=\"reference\" d=\"M" + Coordinate(PlotLeft) + " " + Coordinate(y) + " L"
            + Coordinate(PlotRight) + " " + Coordinate(y) + "\"/>";
        svg += SvgText(PlotRight, y - LabelGap, "end", ReferenceText(*reference), "reflabel");
    }
    auto marks = [&](Series const& curve) {
        auto kept = DownsampleIndices(curve.values, maxPoints);
        if (overlay)
        {
            // Never join across a gap lost during reduction.
            for (std::size_t i = 1; i < curve.values.size(); ++i)
                if (std::isfinite(curve.values[i - 1]) && !std::isfinite(curve.values[i])) kept.push_back(i);
            std::sort(kept.begin(), kept.end());
            kept.erase(std::unique(kept.begin(), kept.end()), kept.end());
        }
        return CurveMarks(CurveRuns(curve, kept, xRange, yRange));
    };
    svg += marks(series);
    if (overlay) svg += "<g style=\"--line:#d57920;stroke-dasharray:5 3\">" + marks(*overlay) + "</g>";
    return svg + "</svg>";
}

std::string Chart(Series const& series, std::string const& caption, std::optional<Reference> const& reference,
    std::size_t maxPoints)
{
    std::string html = "<figure><h3>" + EscapeHtml(series.label) + " <span class=\"muted\">(" + EscapeHtml(series.name)
        + ")</span></h3>";
    if (!caption.empty())
    {
        html += "<figcaption>" + EscapeHtml(caption) + "</figcaption>";
    }
    Extremes const extremes = FindExtremes(series.values);
    if (!extremes.any)
    {
        return html + "<p class=\"muted\">No value journaled yet.</p></figure>";
    }
    html += ChartSvg(series, reference, maxPoints);
    html += "<p class=\"muted\">Last " + FormatNumber(series.values[extremes.last]) + " (update "
        + FormatNumber(series.updates[extremes.last]) + ") &middot; min " + FormatNumber(series.values[extremes.minimum])
        + " (update " + FormatNumber(series.updates[extremes.minimum]) + ") &middot; max "
        + FormatNumber(series.values[extremes.maximum]) + " (update " + FormatNumber(series.updates[extremes.maximum])
        + ")</p>";
    return html + "</figure>";
}

std::optional<Reference> ReferenceOf(std::vector<LearningQuestion> const& questions, std::string const& metric)
{
    for (LearningQuestion const& question : questions)
    {
        for (LearningFigure const& figure : question.figures)
        {
            if (figure.metric == metric && figure.reference)
            {
                return Reference{*figure.reference, figure.referenceLabel};
            }
        }
    }
    return std::nullopt;
}

bool Journaled(std::vector<std::string> const& names, std::string const& name)
{
    return std::find(names.begin(), names.end(), name) != names.end();
}

std::string CurvesSection(runtime::RunLog const& log, std::vector<LearningQuestion> const& questions,
    std::size_t maxPoints)
{
    std::string html = "<section id=\"curves\"><h2>Curves</h2>";
    html += "<p class=\"muted\">One point per update. Gaps are updates without a value (no episode ended, or a "
            "statistic the learner did not report).</p>";
    if (!IsImitationJournal(log))
    {
        html += Chart(ReturnSeries(log),
            "Mean return of the episodes that ended during each update: what the agent is trained to raise. What good "
            "looks like: it rises, then levels off.",
            std::nullopt, maxPoints);
    }
    std::vector<std::string> const names = MetricNames(log);
    for (char const* name : ChartedMetrics)
    {
        std::string metric = name;
        if (metric == "approx_kl" && !Journaled(names, name) && Journaled(names, KlFallback))
        {
            metric = KlFallback;
        }
        if (Journaled(names, metric))
        {
            html += Chart(MetricSeries(log, metric), HelpCaption(metric), ReferenceOf(questions, metric), maxPoints);
        }
    }
    std::vector<Series> const channels = RewardSeries(log, RewardView::EpisodeMean);
    if (!channels.empty())
    {
        html += "<h3>Reward channels</h3><p class=\"muted\">" + EscapeHtml(HelpCaption(RewardViewName(RewardView::EpisodeMean)))
            + "</p>";
        for (Series const& channel : channels)
        {
            html += Chart(channel, {}, std::nullopt, maxPoints);
        }
    }
    return html + "</section>";
}

// --- Where the time goes -------------------------------------------------------------------

/** @brief One part of the stacked bar, with the help that explains it. */
struct TimeSlice final
{
    std::string label;
    double seconds = 0.0;
    HelpEntry const* help = nullptr;
};

/** @brief What the timed updates of a journal add up to. */
struct TimeTotals final
{
    TimeShares shares;
    std::size_t updates = 0;
    /** @brief Steps of the environments: the journal's rate of each update times its duration. */
    double environmentSteps = 0.0;
    /** @brief Seconds of the updates that journal that rate. */
    double ratedSeconds = 0.0;
};

/** @brief A value of a timing block, 0 when absent, negative or not finite. */
double TimingValue(runtime::UpdateRecord const& record, char const* name)
{
    double const value = NamedValue(record.timing, name).value_or(0.0);
    return std::isfinite(value) && value > 0.0 ? value : 0.0;
}

TimeTotals SumTimes(runtime::RunLog const& log)
{
    TimeTotals totals;
    for (runtime::UpdateRecord const& record : log.updates)
    {
        std::optional<TimeShares> const shares = TimeSharesOf(record);
        if (!shares)
        {
            continue;
        }
        ++totals.updates;
        for (std::size_t part = 0; part < TimePartCount; ++part)
        {
            totals.shares.seconds[part] += shares->seconds[part];
        }
        // The journal's rate counts the steps of the environments, whatever the number of agents in each,
        // over the collection and the update: weighted by that time, it gives the rate of the run.
        if (NamedValue(record.timing, StepsPerSecond))
        {
            double const seconds = TimingValue(record, CollectionSeconds) + TimingValue(record, UpdateSeconds);
            totals.environmentSteps += TimingValue(record, StepsPerSecond) * seconds;
            totals.ratedSeconds += seconds;
        }
    }
    return totals;
}

/** @brief The parts worth a slice: every measured part, and the rest of the collection when there is one. */
std::vector<TimeSlice> TimeSlices(TimeShares const& shares)
{
    std::vector<TimeSlice> slices;
    for (TimePart const part : TimeParts)
    {
        if (part == TimePart::OtherCollection && !(shares.Seconds(part) > 0.0))
        {
            continue;
        }
        HelpEntry const* const help = TimePartHelp(part);
        slices.push_back({help != nullptr ? help->title : TimePartLabel(part), shares.Seconds(part), help});
    }
    return slices;
}

std::string TimeSection(runtime::RunLog const& log)
{
    TimeTotals const totals = SumTimes(log);
    double const total = totals.shares.Total();
    if (totals.updates == 0 || !(total > 0.0))
    {
        return {};
    }
    std::vector<TimeSlice> const parts = TimeSlices(totals.shares);

    std::string html = "<section id=\"time\"><h2>Where the time goes</h2>";
    html += "<p class=\"muted\">Wall-clock time of the " + std::to_string(totals.updates)
        + " timed updates. It depends on the machine: compare runs on the same one.</p>";
    html += "<svg viewBox=\"0 0 " + Coordinate(ChartWidth) + " " + Coordinate(BarHeight)
        + "\" role=\"img\" aria-label=\"Share of the time by part\">";
    double x = 0.0;
    for (std::size_t index = 0; index < parts.size(); ++index)
    {
        double const width = parts[index].seconds / total * ChartWidth;
        html += "<rect class=\"p" + std::to_string(index % TimePartCount) + "\" x=\"" + Coordinate(x)
            + "\" y=\"0\" width=\"" + Coordinate(width) + "\" height=\"" + Coordinate(BarHeight) + "\"><title>"
            + EscapeHtml(parts[index].label) + "</title></rect>";
        x += width;
    }
    html += "</svg><table><thead><tr><th>Part</th><th class=\"num\">Time</th><th class=\"num\">Share</th>"
            "<th>What it is</th></tr></thead><tbody>";
    for (std::size_t index = 0; index < parts.size(); ++index)
    {
        html += "<tr><td><span class=\"swatch p" + std::to_string(index % TimePartCount) + "\"></span>"
            + EscapeHtml(parts[index].label) + "</td><td class=\"num\">" + FormatSeconds(parts[index].seconds)
            + "</td><td class=\"num\">" + FormatShare(parts[index].seconds / total) + "</td><td>"
            + EscapeHtml(parts[index].help != nullptr ? parts[index].help->what : "") + "</td></tr>";
    }
    html += "</tbody></table>";
    if (totals.ratedSeconds > 0.0)
    {
        HelpEntry const* const speedHelp = FindHelp(StepsPerSecond);
        html += "<p><strong>" + FormatRate(totals.environmentSteps / totals.ratedSeconds) + "</strong> "
            + EscapeHtml(speedHelp != nullptr ? speedHelp->title : StepsPerSecond)
            + " over these updates (the rate each update journaled, weighted by its collection and update time; "
              "a step of an environment counts once, whatever the number of agents in it).</p>";
    }
    return html + "</section>";
}

// --- Evaluations and curriculum ------------------------------------------------------------

std::string GatesHtml(std::vector<runtime::EvaluationGate> const& gates)
{
    std::string html;
    for (runtime::EvaluationGate const& gate : gates)
    {
        html += (html.empty() ? "" : "<br>") + EscapeHtml(gate.metric + " " + gate.comparison + " "
            + FormatNumber(gate.threshold) + " (" + FormatNumber(gate.value) + ") ")
            + (gate.passed ? "<span class=\"pass\">pass</span>" : "<span class=\"fail\">fail</span>");
    }
    return html;
}

std::string EvaluationRow(runtime::EvaluationRecord const& record)
{
    std::string metrics;
    for (auto const& [name, value] : record.metrics)
    {
        metrics += (metrics.empty() ? "" : "<br>") + EscapeHtml(name + " = " + FormatNumber(value));
    }
    std::string outcome = record.passed ? "<span class=\"pass\">passed</span>" : "<span class=\"fail\">failed</span>";
    if (record.promoted) outcome += "<br>promoted to BEST";
    if (record.goalReached) outcome += "<br>goal reached";
    return "<tr><td class=\"num\">" + std::to_string(record.update) + "</td><td>" + EscapeHtml(record.suite)
        + "</td><td class=\"num\">" + std::to_string(record.episodes) + "</td><td>" + metrics + "</td><td>"
        + GatesHtml(record.gates) + "</td><td>" + outcome + "</td></tr>";
}

std::string EvaluationSection(runtime::RunLog const& log)
{
    std::vector<std::pair<std::uint64_t, std::string>> stages;
    for (runtime::UpdateRecord const& record : log.updates)
    {
        if (!record.stage.empty() && (stages.empty() || stages.back().second != record.stage))
        {
            stages.emplace_back(record.update, record.stage);
        }
    }
    if (log.evaluations.empty() && stages.empty())
    {
        return {};
    }
    std::string html = "<section id=\"evaluations\"><h2>Evaluations and curriculum</h2>";
    if (!log.evaluations.empty())
    {
        html += "<p class=\"muted\">An evaluation runs the policy on seeds it never trained on and checks the suite's "
                "gates: it is the real test of what the policy learned.</p>";
        html += "<table><thead><tr><th class=\"num\">Update</th><th>Suite</th><th class=\"num\">Episodes</th>"
                "<th>Metrics</th><th>Gates</th><th>Outcome</th></tr></thead><tbody>";
        for (runtime::EvaluationRecord const& record : log.evaluations)
        {
            html += EvaluationRow(record);
        }
        html += "</tbody></table>";
    }
    if (!stages.empty())
    {
        html += "<h3>Curriculum stages</h3><table><thead><tr><th class=\"num\">From update</th><th>Stage</th></tr>"
                "</thead><tbody>";
        for (auto const& [update, stage] : stages)
        {
            html += "<tr><td class=\"num\">" + std::to_string(update) + "</td><td>" + EscapeHtml(stage) + "</td></tr>";
        }
        html += "</tbody></table>";
    }
    return html + "</section>";
}

} // namespace

char const* PpoStudioVersion() noexcept
{
    return PPOSTUDIO_VERSION;
}

std::string EscapeHtml(std::string_view text)
{
    std::string escaped;
    escaped.reserve(text.size());
    for (char const character : text)
    {
        switch (character)
        {
        case '&':
            escaped += "&amp;";
            break;
        case '<':
            escaped += "&lt;";
            break;
        case '>':
            escaped += "&gt;";
            break;
        case '"':
            escaped += "&quot;";
            break;
        case '\'':
            escaped += "&#39;";
            break;
        default:
            escaped += character;
        }
    }
    return escaped;
}

std::vector<std::size_t> DownsampleIndices(std::vector<double> const& values, std::size_t maxPoints)
{
    std::size_t const count = values.size();
    std::vector<std::size_t> kept;
    std::size_t const limit = std::max<std::size_t>(maxPoints, MinimumPoints);
    if (count <= limit)
    {
        for (std::size_t index = 0; index < count; ++index)
        {
            kept.push_back(index);
        }
        return kept;
    }
    // The first and last points take one slot each; each bucket keeps up to two.
    std::size_t const buckets = std::max<std::size_t>((limit - 2) / 2, 1);
    std::size_t const inner = count - 2;
    kept.push_back(0);
    for (std::size_t bucket = 0; bucket < buckets; ++bucket)
    {
        std::size_t const begin = 1 + bucket * inner / buckets;
        std::size_t const end = 1 + (bucket + 1) * inner / buckets;
        std::optional<std::size_t> low;
        std::optional<std::size_t> high;
        for (std::size_t index = begin; index < end; ++index)
        {
            if (!std::isfinite(values[index])) continue;
            if (!low || values[index] < values[*low]) low = index;
            if (!high || values[index] > values[*high]) high = index;
        }
        if (!low)
        {
            if (begin < end) kept.push_back(begin);
            continue;
        }
        kept.push_back(std::min(*low, *high));
        if (*low != *high) kept.push_back(std::max(*low, *high));
    }
    kept.push_back(count - 1);
    return kept;
}

std::string RunReportHtml(runtime::RunLog const& log, RunReportOptions const& options)
{
    std::string const title = options.projectName.empty() ? log.header.task : options.projectName;
    std::vector<HealthCard> const cards = RunHealth(log);
    std::vector<LearningQuestion> const questions = LearningQuestions(log);
    std::string html = "<!DOCTYPE html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">"
                       "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">"
                       "<meta name=\"color-scheme\" content=\"light dark\"><title>Training report: "
        + EscapeHtml(title) + "</title><style>" + Style + "</style></head><body><main>\n";
    html += HeaderSection(log, options) + "\n";
    auto const findings = LearningAssistant(log, cards, questions);
    // The summary of Progress in the Studio: a run that ended short of its test says so first.
    html += VerdictSection(options.ended ? SummariseEndedRun(cards, log, !findings.empty(), options.curriculumCompleted)
                                         : SummariseRun(cards),
                cards, questions)
        + "\n";
    if (options.comparison)
    {
        html += "<section><h2>Compare runs</h2><p>A solid (reference), B dashed orange (this report).</p>";
        for (auto const& message : options.comparison->messages) html += "<p>" + EscapeHtml(message) + "</p>";
        for (auto const& curve : options.comparison->curves)
        {
            html += "<h3>" + EscapeHtml(curve.a.label) + "</h3>";
            if (FindExtremes(curve.a.values).any)
                html += ChartSvg(curve.a, std::nullopt, options.maxPoints, &curve.b);
            else if (FindExtremes(curve.b.values).any)
                html += "<p>B only (solid)</p>" + ChartSvg(curve.b, std::nullopt, options.maxPoints, &curve.a);
            else html += "<p>No data.</p>";
        }
        html += "</section>";
    }
    html += "<section id=\"assistant\">";
    for (auto const& line : AssistantText(log, findings, options.comparison, options.xray))
        html += "<p>" + EscapeHtml(line) + "</p>";
    html += "</section>";
    html += CriticInvestigation(log, cards);
    if (!log.updates.empty())
    {
        html += CurvesSection(log, questions, options.maxPoints) + "\n";
        html += TimeSection(log);
    }
    html += EvaluationSection(log);
    html += std::string("\n<footer>Generated by ppokit-run report &middot; PPOStudio ") + EscapeHtml(PpoStudioVersion())
        + "</footer>\n</main></body></html>\n";
    return html;
}

void WriteRunReport(std::filesystem::path const& path, runtime::RunLog const& log, RunReportOptions const& options)
{
    std::string const html = RunReportHtml(log, options);
    // Binary: the bytes are the page. A `.bak` beside it is the user's.
    artifacts::AtomicWriteOptions write = artifacts::AtomicWriteOptions::Binary();
    write.backupPolicy = artifacts::BackupPolicy::LeaveBackupAlone;
    artifacts::WriteFileAtomically(path, [&html](std::ostream& out) { out << html; }, write, "run report");
}

} // namespace ppokit::editor
