// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The Overview: the last training of the project, on one screen.
 */
#include "overview_view.hpp"

#include "learning_guide_view.hpp"
#include "plot_curve.hpp"
#include "studio_theme.hpp"
#include "view_layout.hpp"

#include "ppokit/editor/number_text.hpp"
#include "ppokit/editor/settings_layout.hpp"

#include <imgui.h>
#include <implot.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ppokit::studio {
namespace {

using Json = nlohmann::ordered_json;

/** @brief Shown in place of a figure that does not exist yet. */
constexpr char NoFigure[] = "\xE2\x80\x94";
/** @brief Separator of the parts of a line ("validation · update 4200"). */
constexpr char Dot[] = " \xC2\xB7 ";
/** @brief Height of the curve, in pixels at the studio font size. */
constexpr float CurveHeight = 190.F;
/** @brief Widest progress bar of the curriculum line, in font sizes. */
constexpr float CurriculumBarInEms = 16.F;
/** @brief A bar shorter than this shows nothing: the line goes without it. */
constexpr float CurriculumBarSmallestInEms = 2.F;
/** @brief Width of the names of the parts of the project, in font sizes. */
constexpr float PartNameInEms = 8.F;
/** @brief Room above and under the line of a part, in font sizes. */
constexpr float PartPaddingInEms = 0.35F;
/** @brief Seconds in a day. */
constexpr std::time_t Day = 24 * 60 * 60;
/** @brief What the Overview says of a project whose libraries are not built, and of one never trained. */
constexpr char NotBuiltTitle[] = "Not built yet";
constexpr char NotTrainedTitle[] = "Not trained yet";
/** @brief Opens the README.md of the project, whose first section builds it. */
constexpr char HowToBuildLink[] = "How to build it";

/** @brief `time` as local calendar time. */
std::tm LocalTime(std::time_t time)
{
    std::tm local{};
#if defined(_WIN32)
    localtime_s(&local, &time);
#else
    localtime_r(&time, &local);
#endif
    return local;
}

bool SameDay(std::tm const& first, std::tm const& second) noexcept
{
    return first.tm_year == second.tm_year && first.tm_yday == second.tm_yday;
}

/** @brief The value of a metric as the other pages write it: a share is a percentage. */
std::string MetricText(std::string const& name, double value)
{
    constexpr std::string_view Share = ".rate";
    bool const share = name == "success_rate"
        || (name.size() > Share.size() && name.compare(name.size() - Share.size(), Share.size(), Share) == 0);
    return share ? editor::RoundedPercent(value) : editor::GeneralText(value, 3);
}

/**
 * @brief Value of a metric of a report: a built-in one, or an aggregate of the episode
 *        metrics ("stopped.rate").
 * @return Nothing when the report has no such metric.
 */
std::optional<double> MetricOf(eval::EvaluationReport const& report, std::string const& name)
{
    for (eval::NamedValue const& aggregate : report.aggregates)
    {
        if (aggregate.name == name)
        {
            return aggregate.value;
        }
    }
    try
    {
        return report.Metric(name);
    }
    catch (std::invalid_argument const&)
    {
        return std::nullopt;
    }
}

/** @brief A whole number of a status document, or nothing when the field is absent or of another type. */
std::optional<std::size_t> CountOf(Json const& object, char const* field)
{
    auto const found = object.find(field);
    if (found == object.end() || !found->is_number_unsigned())
    {
        return std::nullopt;
    }
    return found->get<std::size_t>();
}

/** @brief The curve of the return per episode, without legend: its caption says what it is. */
void DrawCurve(editor::Series const& series, char const* title)
{
    ImGui::TextColored(MutedText, "%s", title);
    float const height = CurveHeight * ImGui::GetFontSize() / StudioFontSize;
    constexpr ImPlotFlags flags = ImPlotFlags_NoLegend | ImPlotFlags_NoMenus | ImPlotFlags_NoBoxSelect
        | ImPlotFlags_NoMouseText;
    if (!ImPlot::BeginPlot("##mean-episode-reward", ImVec2(-1.F, height), flags))
    {
        return;
    }
    ImPlot::SetupAxes(nullptr, nullptr, ImPlotAxisFlags_AutoFit, ImPlotAxisFlags_AutoFit);
    ImPlot::SetNextLineStyle(PrimaryAccent);
    PlotCurve(title, series);
    ImPlot::EndPlot();
}

/** @brief One line: the stage, a thin bar of the progress towards the next one, and the two shares. */
void DrawCurriculum(OverviewCurriculum const& curriculum)
{
    ImGui::Separator();
    ImGui::TextColored(MutedText, "Curriculum");
    ImGui::SameLine();
    MonoText(curriculum.stage.c_str(), ImGui::GetStyleColorVec4(ImGuiCol_Text));
    if (!curriculum.progress)
    {
        return;
    }
    // Measured in the font they are drawn with: a narrower one cut the last "%" in a narrow column.
    PushMonoFont();
    float const figuresWidth = ImGui::CalcTextSize(curriculum.figures.c_str()).x;
    PopMonoFont();
    ImGui::SameLine();
    CurriculumRow const row = LayOutCurriculumRow(ImGui::GetContentRegionAvail().x, figuresWidth,
        ImGui::GetStyle().ItemSpacing.x, ImGui::GetFontSize());
    if (row.bar > 0.F)
    {
        ThinBar(*curriculum.progress, row.bar);
        ImGui::SameLine();
    }
    else if (row.figuresBelow)
    {
        ImGui::NewLine();
    }
    MonoText(curriculum.figures.c_str(), FaintText);
}

/** @brief The figures side by side: the agent to keep, the one to train further, the last test. */
void DrawFigures(OverviewModel const& model)
{
    BeginCard("figures");
    // The journal holds the evaluations of the training: without it there is none to show.
    BeginFigures("figures", model.journal ? 3 : 2);
    DrawFigure({"BEST", model.best.value, model.best.note, model.best.health, "The agent that did best in an evaluation."});
    DrawFigure({"LATEST", model.latest.value, model.latest.note, model.latest.health, "The agent of the last save: Train goes on with it."});
    // The one asked with Evaluate now is on the Evaluation page.
    if (model.journal)
        DrawFigure({"Last evaluation", model.evaluation.value, model.evaluation.note, model.evaluation.health, "The last one that ran during the training."});
    EndFigures();
    if (model.curriculum) DrawCurriculum(*model.curriculum);
    EndCard();
}

/** @brief The parts of the project, a line each: the name opens the page. Returns the one clicked. */
std::optional<std::size_t> DrawParts(std::vector<OverviewPart> const& parts)
{
    std::optional<std::size_t> clicked;
    if (parts.empty())
    {
        return clicked;
    }
    BeginCard("parts", "Project");
    ImGui::PushStyleVar(ImGuiStyleVar_CellPadding,
        ImVec2(ImGui::GetStyle().CellPadding.x, ImGui::GetFontSize() * PartPaddingInEms));
    bool const open = ImGui::BeginTable("##parts", 2, ImGuiTableFlags_BordersInnerH | ImGuiTableFlags_SizingFixedFit);
    if (!open)
    {
        ImGui::PopStyleVar();
        EndCard();
        return clicked;
    }
    ImGui::TableSetupColumn("Part", ImGuiTableColumnFlags_WidthFixed, ImGui::GetFontSize() * PartNameInEms);
    ImGui::TableSetupColumn("Fact", ImGuiTableColumnFlags_WidthStretch);
    for (std::size_t index = 0; index < parts.size(); ++index)
    {
        ImGui::TableNextRow();
        ImGui::TableNextColumn();
        if (ImGui::TextLink(parts[index].name.c_str()))
        {
            clicked = index;
        }
        ImGui::TableNextColumn();
        if (parts[index].attention)
        {
            StatusLine(editor::Health::Watch, parts[index].fact.c_str());
        }
        else
        {
            MutedWrapped(parts[index].fact.c_str());
        }
    }
    ImGui::EndTable();
    ImGui::PopStyleVar();
    EndCard();
    return clicked;
}

/** @brief The last training: its date and its curve, with the link to all of them. */
void DrawTraining(OverviewModel const& model, OverviewClick& click)
{
    constexpr char OpenProgress[] = "Open progress";
    BeginCard("training", "Last training", (model.when + Dot + model.duration).c_str());
    ImVec2 const content = ImGui::GetCursorScreenPos();
    CardTitleEnd(ImGui::CalcTextSize(OpenProgress));
    click.run = ImGui::TextLink(OpenProgress);
    ImGui::SetCursorScreenPos(content);
    DrawCurve(model.meanReturn, model.curveTitle);
    EndCard();
}

/** @brief A project that has no training to show: what to do first. */
void DrawFirstSteps(OverviewModel const& model, OverviewClick& click)
{
    BeginCard("training");
    if (model.notBuilt)
    {
        bool const clicked = EmptyState(StudioIcon::World, NotBuiltTitle, model.readme ? nullptr : "Put its libraries beside project.json.",
            {model.readme ? HowToBuildLink : nullptr, "Opens the README.md of the project.", EmptyAction::Look::Link});
        click.readme = clicked;
    }
    else if (model.networkUnfinished)
        click.network = EmptyState(StudioIcon::Network, NotTrainedTitle, nullptr, {"Draw the network first", nullptr, EmptyAction::Look::Link});
    else EmptyState(StudioIcon::Curve, NotTrainedTitle, "Press Train to start.");
    EndCard();
}

/** @brief A model that came without the journal of its training. */
void DrawTrainedElsewhere()
{
    BeginCard("training", "Trained", "curves not on this computer",
        "The project came with its trained model, without the journal of its training (checkpoints/metrics.jsonl). The next Train writes one.");
    EndCard();
}

/** @brief Where the agent stands: its last training, a model without its journal, or nothing yet. */
void DrawAgent(OverviewModel const& model, OverviewClick& click)
{
    if (!model.trained)
    {
        DrawFirstSteps(model, click);
        return;
    }
    if (model.notBuilt)
    {
        StatusLine(editor::Health::Watch, NotBuiltTitle);
        if (model.readme)
        {
            ImGui::SameLine();
            click.readme = ImGui::TextLink(HowToBuildLink);
            ItemTooltip("Opens the README.md of the project.");
        }
    }
    if (model.journal) DrawTraining(model, click);
    else DrawTrainedElsewhere();
    DrawFigures(model);
}

} // namespace

std::string WhenText(std::time_t written, std::time_t now)
{
    std::tm const local = LocalTime(written);
    std::array<char, 32> text{};
    char const* format = "%Y-%m-%d %H:%M";
    if (SameDay(local, LocalTime(now)))
    {
        format = "today %H:%M";
    }
    else if (SameDay(local, LocalTime(now - Day)))
    {
        format = "yesterday %H:%M";
    }
    std::strftime(text.data(), text.size(), format, &local);
    return text.data();
}

std::string WhenText(std::filesystem::file_time_type written)
{
    // C++17 does not convert the clock of files to the system clock: the age of the file is the same on both.
    auto const age = std::chrono::duration_cast<std::chrono::seconds>(std::filesystem::file_time_type::clock::now() - written);
    std::time_t const now = std::time(nullptr);
    return WhenText(now - static_cast<std::time_t>(age.count()), now);
}

OverviewFigure BestFigure(std::optional<eval::BestRecord> const& best, std::string const& rankedBy)
{
    if (!best)
    {
        return {NoFigure, "No BEST yet: an evaluation that passes promotes one."};
    }
    std::string const update = "update " + std::to_string(best->update);
    std::optional<double> const ranked = rankedBy.empty() ? std::nullopt : MetricOf(best->report, rankedBy);
    if (ranked)
    {
        std::string const label = rankedBy == "success_rate" ? "termination rate" : rankedBy;
        return {MetricText(rankedBy, *ranked), label + Dot + update};
    }
    return {editor::RoundedPercent(best->report.successRate), std::string("termination rate") + Dot + update};
}

OverviewFigure NoBestFigure(std::vector<std::string> const& bestSuites,
    std::optional<runtime::EvaluationRecord> const& lastEvaluation)
{
    if (bestSuites.empty())
    {
        return {NoFigure, "No suite keeps one. See Evaluation > Suite settings."};
    }
    std::string names;
    for (std::string const& suite : bestSuites)
    {
        names += (names.empty() ? "'" : " or '") + suite + "'";
    }
    bool const keeps = lastEvaluation
        && std::find(bestSuites.begin(), bestSuites.end(), lastEvaluation->suite) != bestSuites.end();
    if (lastEvaluation && lastEvaluation->passed && !keeps)
    {
        return {NoFigure, "No BEST yet: '" + lastEvaluation->suite + "' passed but keeps no BEST; a pass of " + names
                + " promotes one."};
    }
    return {NoFigure, "No BEST yet: a passing evaluation of " + names + " promotes one."};
}

CurriculumRow LayOutCurriculumRow(float room, float figuresWidth, float spacing, float fontSize)
{
    // The figures are the answer and are never cut; the bar takes what is left, and goes first.
    float const bar = std::min(room - figuresWidth - spacing, fontSize * CurriculumBarInEms);
    if (bar >= fontSize * CurriculumBarSmallestInEms)
    {
        return {bar, false};
    }
    return {0.F, room < figuresWidth};
}

OverviewFigure LatestFigure(std::optional<editor::TrainCheckpoint> const& checkpoint, editor::TrainStart start,
    bool curriculumCompleted, bool training)
{
    if (!checkpoint || !checkpoint->update)
    {
        return {NoFigure, "No checkpoint: Train starts a new training."};
    }
    char const* const note = training ? "Last save of this training"
        : start == editor::TrainStart::Fresh ? "Train starts from scratch."
        : curriculumCompleted ? "Curriculum completed" : "Train resumes here";
    return {std::to_string(*checkpoint->update), note};
}

OverviewFigure EvaluationFigure(runtime::RunLog const& log)
{
    if (log.evaluations.empty())
    {
        return {NoFigure, "None ran."};
    }
    runtime::EvaluationRecord const& last = log.evaluations.back();
    return {last.passed ? "passed" : "failed", last.suite + Dot + "update " + std::to_string(last.update),
        last.passed ? editor::Health::Good : editor::Health::Watch};
}

std::optional<OverviewCurriculum> CurriculumLine(Json const& status)
{
    if (!status.is_object() || status.value("schema", std::string{}) != "ppokit.curriculum-status/1")
    {
        return std::nullopt;
    }
    std::optional<std::size_t> const index = CountOf(status, "index");
    std::optional<std::size_t> const count = CountOf(status, "count");
    if (!index || !count)
    {
        return std::nullopt;
    }
    // The words of the Progress and Curriculum pages: one curriculum reads the same everywhere.
    std::optional<editor::CurriculumProgress> const read = editor::ReadCurriculumProgress(status);
    if (!read)
    {
        return std::nullopt;
    }
    OverviewCurriculum line;
    line.stage = read->position;
    if (read->completed)
    {
        return line;
    }
    // A curriculum that promotes on the episodes of the training counts them in a window.
    auto const window = status.find("window");
    auto const criterion = status.find("criterion");
    if (window == status.end() || !window->is_object() || criterion == status.end() || !criterion->is_object())
    {
        return line;
    }
    // A stage that never passes by itself has no share to reach: the figures would read as a goal.
    if (!criterion->value("auto_advance", true))
    {
        return line;
    }
    std::optional<std::size_t> const episodes = CountOf(*window, "episodes");
    std::optional<std::size_t> const successes = CountOf(*window, "successes");
    auto const threshold = criterion->find("threshold");
    if (!episodes || !successes || *episodes == 0 || threshold == criterion->end() || !threshold->is_number())
    {
        return line;
    }
    double const share = static_cast<double>(*successes) / static_cast<double>(*episodes);
    line.progress = static_cast<float>(std::clamp(share, 0., 1.));
    line.figures = editor::RoundedPercent(share) + " / " + editor::RoundedPercent(threshold->get<double>());
    return line;
}

OverviewGuide GuideOf(editor::LearningNumbers const& numbers, std::size_t teamAgents, std::string source)
{
    OverviewGuide guide;
    guide.algorithm = teamAgents > 0 ? "MAPPO" : "PPO";
    guide.pipeline = editor::LearningPipeline(numbers, teamAgents > 0);
    guide.updateSentence = editor::UpdateSentence(numbers, teamAgents > 0);
    guide.source = std::move(source);
    guide.teamAgents = teamAgents;
    if (teamAgents > 0)
    {
        guide.team = editor::TeamDiagram(teamAgents);
        guide.teamSummary = editor::TeamSummary(teamAgents);
    }
    return guide;
}

OverviewGuide GuideOf(editor::AlgorithmEntry const& algorithm, std::vector<double> const& values, std::string source)
{
    OverviewGuide guide;
    guide.algorithm = algorithm.label;
    guide.pipeline = editor::ReplayPipeline(algorithm, values);
    guide.updateSentence = editor::ReplaySentence(algorithm, values);
    guide.source = std::move(source);
    return guide;
}

OverviewClick DrawOverview(OverviewModel const& model, OverviewState& state)
{
    OverviewClick click;
    if (BeginViewColumn("overview"))
    {
        ViewHeader("Overview", nullptr);
        DrawAgent(model, click);
        click.part = DrawParts(model.parts);
        if (!model.guide.pipeline.empty()
            && FoldLine("How it learns", ("one update of " + model.guide.algorithm).c_str(), state.guideShown))
            DrawLearningGuide(model.guide, state.step);
    }
    EndViewColumn();
    return click;
}

} // namespace ppokit::studio
