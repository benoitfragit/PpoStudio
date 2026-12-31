// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Progress > Learning: the reasons the assistant gives, the questions the statistics answer, and all of them.
 */
#include "training_dashboard_view.hpp"

#include "plot_curve.hpp"
#include "progress_parts.hpp"
#include "studio_theme.hpp"
#include "view_layout.hpp"

#include "ppokit/editor/number_text.hpp"
#include "ppokit/editor/ppo_help.hpp"
#include "ppokit/editor/run_assistant.hpp"

#include <imgui.h>

#include <algorithm>
#include <chrono>
#include <string>
#include <string_view>
#include <utility>

namespace ppokit::studio {
namespace {

/** @brief Height of the curves of a question, in font sizes: the verdict is over them. */
constexpr float QuestionCurveInEms = 7.F;
constexpr char AssistantTitle[] = "Learning assistant";

/** @brief A statistic in the words of the verdict of the run; the technical name is the first line of its "?". */
char const* PlainName(std::string const& metric, char const* technical)
{
    constexpr std::pair<std::string_view, char const*> Names[] = {{"approx_kl", "Policy change"}, {"max_approx_kl", "Largest policy change"},
        {"max_sampled_kl", "Largest policy change"}, {"clip_fraction", "Clipped samples"}, {"entropy", "Variety of the actions"},
        {"explained_variance", "Critic fit"}, {"value_loss", "Critic error"}};
    auto const found = std::find_if(std::begin(Names), std::end(Names), [&](auto const& name) { return name.first == metric; });
    return found != std::end(Names) ? found->second : technical;
}

/** @brief Whether a statistic has had one value since the first update. */
bool NeverChanges(editor::Series const& series)
{
    return series.values.size() > 1 && std::all_of(series.values.begin(), series.values.end(),
        [&series](double value) { return value == series.values.front(); });
}

/** @brief Space between two curves side by side, in font sizes. */
constexpr float CurveGapInEms = 1.5F;

/** @brief Curves side by side, each with its name and its value over it. */
bool BeginCurveTable(char const* id, int columns)
{
    ImGui::PushStyleVar(ImGuiStyleVar_CellPadding, ImVec2(0.5F * CurveGapInEms * ImGui::GetFontSize(), ImGui::GetStyle().CellPadding.y));
    if (ImGui::BeginTable(id, columns, ImGuiTableFlags_SizingStretchSame)) return true;
    ImGui::PopStyleVar();
    return false;
}

void EndCurveTable()
{
    ImGui::EndTable();
    ImGui::PopStyleVar();
}

/** @brief Journal metrics compared with the target KL of the run. */
bool IsKlMetric(std::string const& name)
{
    return name == "approx_kl" || name == "max_approx_kl" || name == "max_sampled_kl";
}

} // namespace

editor::Series const* TrainingDashboardView::SeriesOf(std::string const& metric) const
{
    auto const found = std::find_if(metricSeries_.begin(), metricSeries_.end(),
        [&metric](editor::Series const& series) { return series.name == metric; });
    return found != metricSeries_.end() ? &*found : nullptr;
}

std::vector<editor::Series const*> TrainingDashboardView::OtherStatistics() const
{
    std::vector<editor::Series const*> others;
    for (editor::Series const& series : metricSeries_)
    {
        bool const asked = std::any_of(questions_.begin(), questions_.end(), [&series](editor::LearningQuestion const& question) {
            return std::any_of(question.figures.begin(), question.figures.end(),
                [&series](editor::LearningFigure const& figure) { return figure.metric == series.name; });
        });
        if (!asked)
        {
            others.push_back(&series);
        }
    }
    return others;
}

void TrainingDashboardView::DrawLearning()
{
    PollXray();
    if (metricSeries_.empty())
    {
        BeginCard("statistics");
        EmptyState(StudioIcon::Curve, "No update yet", "The statistics of the training come with the first one.");
        EndCard();
        return;
    }
    if (error_.empty()) DrawAssistant();
    for (editor::LearningQuestion const& question : questions_)
    {
        ImGui::PushID(question.question.c_str());
        DrawQuestion(question);
        ImGui::PopID();
    }
    std::vector<editor::Series const*> const others = OtherStatistics();
    if (!others.empty() && FoldLine("Other statistics", std::to_string(others.size()).c_str(), otherStatisticsShown_))
        DrawStatistics(others);
}

void TrainingDashboardView::DrawAssistant()
{
    constexpr char Check[] = "Check evaluation X-ray";
    BeginCard("assistant", AssistantTitle);
    if (project_ && !log_->updates.empty())
    {
        char const* const busy = recordingXray_ ? "Recording an evaluation X-ray..." : audit_.valid() ? "Checking X-ray..." : nullptr;
        ImVec2 const content = ImGui::GetCursorScreenPos();
        CardTitleEnd(ImGui::CalcTextSize(busy != nullptr ? busy : Check));
        if (busy != nullptr) FaintLine(busy);
        else if (ImGui::TextLink(Check)) CheckXray();
        ItemTooltip("Plays the test episodes again and checks that every decision of the agent is reproduced.");
        ImGui::SetCursorScreenPos(content);
    }
    std::vector<std::string> lines = editor::AssistantText(*log_, findings_, comparison_ ? &*comparison_ : nullptr, auditText_);
    if (!lines.empty() && lines.front() == AssistantTitle) lines.erase(lines.begin());
    for (std::string const& line : lines) ImGui::TextWrapped("%s", line.c_str());
    if (lines.empty()) MutedWrapped("Nothing to say of a copy: the question below is the one to read.");
    EndCard();
}

void TrainingDashboardView::CheckXray()
{
    if (CheckingXray() || !project_ || !log_ || log_->updates.empty()) return;
    xrayRecorded_ = false;
    StartXrayAudit();
}

void TrainingDashboardView::XrayRecorded()
{
    recordingXray_ = false;
    if (audit_.valid() || !project_ || !log_ || log_->updates.empty()) return;
    xrayRecorded_ = true;
    StartXrayAudit();
}

void TrainingDashboardView::StartXrayAudit()
{
    discardAudit_ = false;
    auditText_.clear();
    try
    {
        std::string const suite = comparison_ ? comparisonSuite_.data() : "";
        audit_ = std::async(std::launch::async, tools::CheckLatestXray, *project_, log_->updates.back().update, suite);
    }
    catch (std::exception const&) { auditText_ = "X-ray unavailable. Cannot start audit."; }
}

void TrainingDashboardView::PollXray()
{
    if (!audit_.valid() || audit_.wait_for(std::chrono::seconds(0)) != std::future_status::ready) return;
    tools::XrayCheck const check = audit_.get();
    if (discardAudit_) return;
    if (!check.suiteToRecord.empty() && !xrayRecorded_)
    {
        xrayRequest_ = check.suiteToRecord;
        recordingXray_ = true;
        return;
    }
    auditText_ = check.text;
}

void TrainingDashboardView::DrawQuestion(editor::LearningQuestion const& question)
{
    BeginCard("question", question.question.c_str(), nullptr, ("Read on: " + question.technical + ".").c_str());
    if (!question.setting.empty())
    {
        editor::HelpEntry const* const help = editor::FindHelp(question.setting);
        std::string const link = std::string("Open \"") + (help != nullptr ? help->title : question.setting.c_str()) + "\"";
        ImVec2 const content = ImGui::GetCursorScreenPos();
        CardTitleEnd(ImGui::CalcTextSize(link.c_str()));
        if (ImGui::TextLink(link.c_str())) settingRequest_ = question.setting;
        ItemTooltip("Shows this setting in Training > Settings. A change applies to the next training.");
        ImGui::SetCursorScreenPos(content);
    }
    // The answer first, then the curves.
    StatusLine(question.health, question.verdict.c_str());
    if (!question.figures.empty() && BeginCurveTable("figures", static_cast<int>(question.figures.size())))
    {
        for (editor::LearningFigure const& figure : question.figures)
        {
            ImGui::TableNextColumn();
            editor::HelpEntry const* const help = editor::FindHelp(figure.metric);
            CurveName(PlainName(figure.metric, help != nullptr ? help->title : figure.metric.c_str()), help, figure.text);
            if (!BeginCurvePlot(("##" + figure.metric).c_str(), {QuestionCurveInEms, false, false, figure.metric == "clip_fraction"})) continue;
            editor::Series const* const series = SeriesOf(figure.metric);
            if (series != nullptr) PlotAccent(*series);
            if (figure.reference) PlotReference(series, *figure.reference, figure.referenceLabel.c_str());
            EndCurvePlot();
        }
        EndCurveTable();
    }
    EndCard();
}

void TrainingDashboardView::DrawStatistics(std::vector<editor::Series const*> const& statistics)
{
    // A KL of any kind is read against the target of the run.
    std::optional<double> const target = runtime::ValueOf(log_->header.settings, "target_kl");
    BeginCard("other-statistics");
    // A value that never changes says more as a number than as a flat line.
    std::vector<editor::Series const*> curves;
    std::vector<editor::Series const*> constants;
    for (editor::Series const* series : statistics) (NeverChanges(*series) ? constants : curves).push_back(series);
    if (!curves.empty() && BeginCurveTable("statistics", 2))
    {
        for (editor::Series const* series : curves)
        {
            ImGui::TableNextColumn();
            CurveName(PlainName(series->name, series->label.c_str()), editor::FindHelp(series->name),
                series->values.empty() ? std::string() : editor::GeneralText(series->values.back(), 3));
            if (!BeginCurvePlot(("##" + series->name).c_str(), {QuestionCurveInEms, false, false})) continue;
            PlotAccent(*series);
            if (IsKlMetric(series->name) && target && *target > 0.0) PlotReference(series, *target, "target KL");
            EndCurvePlot();
        }
        EndCurveTable();
    }
    if (!constants.empty())
    {
        ImGui::Spacing();
        FaintLine("The same at every update");
        if (BeginCurveTable("constants", 2))
        {
            for (editor::Series const* series : constants)
            {
                ImGui::TableNextColumn();
                CurveName(PlainName(series->name, series->label.c_str()), editor::FindHelp(series->name),
                    editor::GeneralText(series->values.back(), 3));
            }
            EndCurveTable();
        }
    }
    EndCard();
}

} // namespace ppokit::studio
