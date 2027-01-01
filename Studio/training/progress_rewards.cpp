// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Progress > Rewards: the return, where it comes from, the weights and the curve of each reward.
 */
#include "training_dashboard_view.hpp"

#include "plot_curve.hpp"
#include "progress_parts.hpp"
#include "studio_theme.hpp"
#include "view_layout.hpp"

#include "ppokit/editor/number_text.hpp"
#include "ppokit/editor/ppo_help.hpp"

#include <imgui.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>

namespace ppokit::studio {
namespace {

/** @brief Width of the bar of a channel's share of the return, in font sizes, and of its percentage beside it. */
constexpr float ShareBarInEms = 10.F;
constexpr float ShareTextInEms = 3.4F;
/** @brief Least room of the answer of the run beside the buttons of the weights, in font sizes: cut, it is whole in its tooltip. */
constexpr float SmallestAnswerInEms = 2.F;
/** @brief Digits a weight is written with. */
constexpr int WeightDigits = 6;

constexpr editor::RewardView RewardViews[] = {editor::RewardView::WeightedStepMean,
    editor::RewardView::EpisodeMean, editor::RewardView::Cumulative, editor::RewardView::StepMean};

/** @brief A reward with its sign, as the breakdown shows it: "+12.1", "-0.4". */
std::string SignedText(double value)
{
    char text[32];
    std::snprintf(text, sizeof(text), "%+.3g", value);
    return text;
}

/** @brief The share of a reward: a bar, on the line of the fields of its row, and its percentage where there is room for both. */
void DrawShare(double share)
{
    float const em = ImGui::GetFontSize();
    float const room = ImGui::GetContentRegionAvail().x;
    float const top = ImGui::GetCursorPosY();
    ImGui::SetCursorPosY(top + ImGui::GetStyle().FramePadding.y);
    float const bar = std::clamp(room - em * ShareTextInEms - ImGui::GetStyle().ItemSpacing.x, em, em * ShareBarInEms);
    ThinBar(static_cast<float>(share), bar);
    ImGui::SameLine();
    ImGui::SetCursorPosY(top);
    ImGui::AlignTextToFramePadding();
    FaintLine(editor::RoundedPercent(share).c_str());
}

} // namespace

bool TrainingDashboardView::WeightsEditable() const
{
    return supervisor_ != nullptr && supervisor_->Connected();
}

void TrainingDashboardView::DrawRewards()
{
    // The question of a training that goes on from a copy: has it passed the teacher?
    if (copyScore_) DrawCopy();
    DrawReturn();
    DrawBreakdown();
    if (FoldLine("Curve of each reward", nullptr, curvesShown_)) DrawRewardCurves();
    if (!log_->weightChanges.empty()
        && FoldLine("Weight history", "the vertical lines of the curves", historyShown_)) DrawWeightHistory();
}

void TrainingDashboardView::DrawCopy()
{
    if (!copyScore_)
    {
        BeginCard("copy");
        EmptyState(StudioIcon::Verdict, "No test yet", "The tests show how the copy does when it plays by itself.");
        EndCard();
        return;
    }
    editor::CopyScore const& score = *copyScore_;
    std::string const read = score.metric + " on '" + score.suite + "', " + (score.lowerIsBetter ? "lower" : "higher")
        + " is better. One point per test during the training.";
    BeginCard("copy", score.improves ? "The agent and its teacher" : "The copy and its teacher", nullptr, read.c_str());
    MutedWrapped(score.Sentence().c_str());
    if (BeginCurvePlot("##copy"))
    {
        PlotAccent(score.copy);
        if (score.teacher) PlotReference(&score.copy, *score.teacher, "teacher");
        EndCurvePlot();
    }
    EndCard();
}

void TrainingDashboardView::DrawReturn()
{
    BeginCard("return", "Return per episode");
    // The first card of the run is the episode return: its value, then what its trend means.
    if (!health_.empty()) TitleValue(health_.front().value, health_.front().message, health_.front().health);
    if (BeginCurvePlot("##return"))
    {
        PlotAccent(returnSeries_);
        PlotUpdates("weights changed", weightChanges_);
        EndCurvePlot();
    }
    EndCard();
}

void TrainingDashboardView::DrawBreakdown()
{
    bool const editable = WeightsEditable();
    BeginCard("breakdown", "Where the return comes from", breakdown_.empty() ? "no episode has ended yet" : nullptr,
        "The part of each reward in an episode, counted with its weight. A weight changed here applies to the training that runs.");
    if (editable) DrawWeightActions();
    if (ImGui::BeginTable("breakdown", 4, ImGuiTableFlags_SizingStretchProp | ImGuiTableFlags_BordersInnerH))
    {
        ImGui::TableSetupColumn("Reward", ImGuiTableColumnFlags_WidthStretch, 3.F);
        ImGui::TableSetupColumn("Share", ImGuiTableColumnFlags_WidthStretch, 3.F);
        ImGui::TableSetupColumn("Per episode", ImGuiTableColumnFlags_WidthFixed,
            ImGui::CalcTextSize("Per episode").x + ImGui::GetFontSize());
        ImGui::TableSetupColumn("Weight", ImGuiTableColumnFlags_WidthStretch, 3.F);
        ImGui::PushStyleColor(ImGuiCol_Text, FaintText);
        ImGui::TableHeadersRow();
        ImGui::PopStyleColor();
        for (std::size_t channel = 0; channel < weights_.Channels(); ++channel)
        {
            DrawChannelRow(channel, editable);
        }
        ImGui::EndTable();
    }
    EndCard();
}

void TrainingDashboardView::DrawChannelRow(std::size_t channel, bool editable)
{
    runtime::RunChannel const& entry = log_->header.channels[channel];
    ImGui::PushID(static_cast<int>(channel));
    ImGui::TableNextRow();
    ImGui::TableNextColumn();
    ImGui::AlignTextToFramePadding();
    TrimmedText(entry.label.c_str(), ImGui::GetContentRegionAvail().x, ImGui::GetStyleColorVec4(ImGuiCol_Text),
        ("'" + entry.name + "' in task.json. What it brings is counted before any limit on the total reward.").c_str());
    ImGui::TableNextColumn();
    if (channel < breakdown_.size())
    {
        DrawShare(breakdown_[channel].share);
    }
    ImGui::TableNextColumn();
    if (channel < breakdown_.size())
    {
        ImGui::AlignTextToFramePadding();
        MonoText(SignedText(breakdown_[channel].reward).c_str(), ImGui::GetStyleColorVec4(ImGuiCol_Text));
    }
    ImGui::TableNextColumn();
    if (!editable)
    {
        char weight[32];
        std::snprintf(weight, sizeof(weight), "%g", weights_.Current(channel));
        ImGui::AlignTextToFramePadding();
        MonoText(weight, ImGui::GetStyleColorVec4(ImGuiCol_Text));
        ItemTooltip("It can be changed here while a training started from the Studio runs.");
    }
    else
    {
        double draft = weights_.Draft(channel);
        // About 1 % of the weight per pixel, so that small and large weights both drag well.
        float const speed = static_cast<float>(std::max(std::abs(weights_.Current(channel)), 0.1) * 0.01);
        ImGui::SetNextItemWidth(std::min(ImGui::GetFontSize() * 7.F, ImGui::GetContentRegionAvail().x));
        if (ImGui::DragScalar("##draft", ImGuiDataType_Double, &draft, speed, nullptr, nullptr, "%.4g"))
        {
            weights_.SetDraft(channel, draft);
        }
        char help[160];
        std::snprintf(help, sizeof(help), "Drag, or click to type. Sent only when you press Apply.\n"
                                          "In force: %g (at start: %g)", weights_.Current(channel), entry.weight);
        ItemTooltip(help);
        if (weights_.Edited(channel))
        {
            ImGui::SameLine();
            char inForce[64];
            std::snprintf(inForce, sizeof(inForce), "edited \xC2\xB7 in force %g", weights_.Current(channel));
            // Without room beside the field, its tooltip says it.
            if (ImGui::CalcTextSize(inForce).x <= ImGui::GetContentRegionAvail().x)
                ImGui::TextColored(HealthColor(editor::Health::Watch), "%s", inForce);
        }
    }
    ImGui::PopID();
}

void TrainingDashboardView::DrawWeightActions()
{
    using State = editor::LiveWeights::State;
    constexpr char Discard[] = "Discard";
    constexpr char Apply[] = "Apply at next update";
    State const state = weights_.Status();
    bool const choosing = weights_.AnyEdited() && state != State::Pending;
    // Refused, the edits stay to be corrected: the reason is said beside their buttons.
    bool const answered = state != State::Idle && (!choosing || state == State::Refused);
    if (!choosing && !answered) return;
    ImVec2 const content = ImGui::GetCursorScreenPos();
    float const spacing = ImGui::GetStyle().ItemSpacing.x;
    float const buttons = choosing ? ButtonWidth(Discard) + spacing + ButtonWidth(Apply) : 0.F;
    std::string const answer = answered ? weights_.Message() + (state == State::Pending ? " (the run must be training)" : "") : std::string();
    // Half of the line at most: the title keeps its place.
    float const room = std::max(ImGui::GetFontSize() * SmallestAnswerInEms, ImGui::GetContentRegionAvail().x * 0.5F - buttons);
    float const width = std::min(ImGui::CalcTextSize(answer.c_str()).x, room);
    CardTitleEnd(ImVec2(width + (choosing && answered ? spacing : 0.F) + buttons, ImGui::GetFrameHeight()));
    if (answered)
    {
        ImGui::AlignTextToFramePadding();
        TrimmedText(answer.c_str(), width, HealthColor(state == State::Applied ? editor::Health::Good : editor::Health::Watch));
        if (choosing) ImGui::SameLine();
    }
    if (choosing)
    {
        if (ImGui::Button(Discard)) weights_.Discard();
        ItemTooltip("Back to the weights in force.");
        ImGui::SameLine();
        if (AccentButton(Apply)) SendWeights();
        ItemTooltip("Sends the edited weights to the run: it answers at its next update and saves them with its settings. "
                    "The change is a vertical line on the curves.");
    }
    ImGui::SetCursorScreenPos(content);
}

void TrainingDashboardView::SendWeights()
{
    if (!supervisor_)
    {
        return;
    }
    if (std::optional<runtime::WeightRequest> const request = weights_.SendLive())
    {
        if (!supervisor_->SetRewards(*request))
        {
            weights_.Receive({request->id, false, "Another command is pending or the request is too large"});
        }
    }
}

void TrainingDashboardView::DrawWeightHistory()
{
    BeginCard("weight-history");
    for (runtime::WeightChange const& change : log_->weightChanges)
    {
        std::string line = "From update " + std::to_string(change.fromUpdate) + ":";
        for (std::size_t channel = 0; channel < change.weights.size() && channel < change.previous.size(); ++channel)
        {
            if (change.weights[channel] != change.previous[channel])
            {
                line += "  " + log_->header.channels[channel].label + " " + editor::GeneralText(change.previous[channel], WeightDigits)
                    + " -> " + editor::GeneralText(change.weights[channel], WeightDigits);
            }
        }
        ImGui::TextWrapped("%s", line.c_str());
    }
    EndCard();
}

void TrainingDashboardView::DrawRewardCurves()
{
    BeginCard("reward-curves");
    std::vector<Segment> choices;
    std::size_t chosen = 0;
    for (editor::RewardView const view : RewardViews)
    {
        editor::HelpEntry const* const help = editor::FindHelp(editor::RewardViewName(view));
        if (view == view_) chosen = choices.size();
        choices.push_back({help->title, std::string(help->what) + "\n" + help->advice, false});
    }
    if (std::optional<std::size_t> const clicked = Segments("reward-view", choices, chosen)) SetRewardView(RewardViews[*clicked]);
    if (BeginCurvePlot("##rewards", {CurvesHeightInEms, true, false}))
    {
        for (editor::Series const& series : rewardSeries_) PlotCurve(series.label.c_str(), series);
        if (view_ == editor::RewardView::EpisodeMean) PlotCurve(returnSeries_.label.c_str(), returnSeries_);
        PlotUpdates("weights changed", weightChanges_);
        EndCurvePlot();
    }
    EndCard();
}

} // namespace ppokit::studio
