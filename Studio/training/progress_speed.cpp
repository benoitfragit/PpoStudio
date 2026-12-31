// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Progress > Speed: what the other computers bring, where the time of the updates goes, how fast the environments step.
 */
#include "training_dashboard_view.hpp"

#include "help_tooltip.hpp"
#include "plot_curve.hpp"
#include "progress_parts.hpp"
#include "studio_theme.hpp"
#include "view_layout.hpp"

#include "ppokit/editor/number_text.hpp"
#include "ppokit/editor/ppo_help.hpp"

#include <imgui.h>

#include <algorithm>
#include <cstdio>
#include <string>

namespace ppokit::studio {
namespace {

/** @brief Height of a stacked bar of Speed, in text lines. */
constexpr float TimeBarInLines = 1.2F;
/** @brief Side of a colour square of the Speed legend, in font sizes. */
constexpr float LegendSquareInEms = 0.7F;
/** @brief Gap between two entries of the Speed legend, in font sizes. */
constexpr float LegendGapInEms = 1.2F;
/** @brief Half of a length: what centres one thing in another. */
constexpr float Half = 0.5F;
/** @brief Width of the caption column before a stacked bar of Speed, in font sizes. */
constexpr float TimeCaptionInEms = 7.F;

/** @brief Colours of the parts of the time, in TimeParts order: those of the curves. */
ImVec4 TimePartColor(std::size_t part)
{
    return CurveColors[part % CurveColors.size()];
}

/** @brief Seconds with two or three significant digits ("0.42 s", "12.5 s"). */
std::string SecondsText(double seconds)
{
    char text[32];
    std::snprintf(text, sizeof(text), "%.3g s", seconds);
    return text;
}

/** @brief "Environment: 6 s (50 %)", for the tooltip of a part of a bar. */
std::string PartText(editor::TimeShares const& shares, editor::TimePart part)
{
    return std::string(editor::TimePartLabel(part)) + ": " + SecondsText(shares.Seconds(part)) + " ("
        + editor::ShareText(shares.Share(part)) + ")";
}

/**
 * @brief One stacked bar: its caption, the parts of the time from left to right, the total
 *        on the right. Hovering a part says its name, its seconds and its share.
 */
void TimeBar(char const* caption, editor::TimeShares const& shares)
{
    ImGui::AlignTextToFramePadding();
    ImGui::TextColored(MutedText, "%s", caption);
    float const em = ImGui::GetFontSize();
    ImGui::SameLine(em * TimeCaptionInEms);
    std::string const total = SecondsText(shares.Total());
    // The total is drawn in the monospace font: it is measured in it, so that its unit is not cut.
    PushMonoFont();
    float const totalWidth = ImGui::CalcTextSize(total.c_str()).x;
    PopMonoFont();
    float const width = std::max(em, ImGui::GetContentRegionAvail().x - totalWidth - ImGui::GetStyle().ItemSpacing.x);
    float const height = ImGui::GetTextLineHeight() * TimeBarInLines;
    // On the line of its caption, in the middle.
    ImGui::SetCursorPosY(ImGui::GetCursorPosY() + (ImGui::GetFrameHeight() - height) * Half);
    ImVec2 const corner = ImGui::GetCursorScreenPos();
    ImGui::InvisibleButton(caption, ImVec2(width, height));
    bool const hovered = ImGui::IsItemHovered();
    float const mouse = ImGui::GetIO().MousePos.x;
    ImDrawList& drawList = *ImGui::GetWindowDrawList();
    float left = corner.x;
    for (std::size_t index = 0; index < editor::TimePartCount; ++index)
    {
        editor::TimePart const part = editor::TimeParts[index];
        float const right = left + width * static_cast<float>(shares.Share(part));
        if (right <= left)
        {
            continue;
        }
        drawList.AddRectFilled(ImVec2(left, corner.y), ImVec2(right, corner.y + height),
            ImGui::GetColorU32(TimePartColor(index)));
        if (hovered && mouse >= left && mouse < right)
        {
            ImGui::SetTooltip("%s", PartText(shares, part).c_str());
        }
        left = right;
    }
    ImGui::SameLine();
    MonoText(total.c_str(), FaintText);
}

} // namespace

void TrainingDashboardView::DrawSpeed()
{
    DrawComputers();
    if (!lastTime_ || !runTime_)
    {
        BeginCard("no-timing");
        EmptyState(StudioIcon::Curve, "This journal has no timing", "Train again to see where the time goes.");
        EndCard();
        return;
    }
    BeginCard("time", "Where the time goes", nullptr, "The time of the updates on the clock: the last one, and the whole run.");
    TimeBar("Last update", *lastTime_);
    TimeBar("Whole run", *runTime_);
    DrawTimeLegend(*runTime_);
    ImGui::Spacing();
    // The advice follows the whole run, as the legend: one slow update says less than all of them.
    StatusLine(editor::Health::Unknown, editor::SpeedHint(*runTime_, editor::LearnerOf(*log_)).c_str());
    EndCard();
    editor::HelpEntry const* const help = editor::FindHelp(stepsPerSecond_.name);
    BeginCard("steps-per-second", stepsPerSecond_.label.c_str(), nullptr, help != nullptr ? help->what : nullptr);
    if (!stepsPerSecond_.values.empty()) TitleValue(editor::FixedText(stepsPerSecond_.values.back(), 0));
    if (BeginCurvePlot("##steps-per-second"))
    {
        PlotAccent(stepsPerSecond_);
        EndCurvePlot();
    }
    EndCard();
}

void TrainingDashboardView::DrawComputers()
{
    // What the file says of a training that has ended is no longer news.
    editor::ComputersStatus const* const status = Trains() ? computers_.Read() : nullptr;
    if (status == nullptr || status->computers.empty()) return;
    BeginCard("computers", "Computers", nullptr, status->Times().c_str());
    if (!status->message.empty()) StatusLine(editor::Health::Watch, status->Event().c_str(), status->EventDetail().c_str());
    ImGui::TextWrapped("%s", status->Headline().c_str());
    if (std::string const parts = status->Parts(); !parts.empty()) MutedWrapped(parts.c_str());
    EndCard();
}

void TrainingDashboardView::DrawTimeLegend(editor::TimeShares const& shares)
{
    float const square = ImGui::GetFontSize() * LegendSquareInEms;
    float const line = ImGui::GetTextLineHeight();
    ImGui::TextColored(FaintText, "Whole run:");
    for (std::size_t index = 0; index < editor::TimePartCount; ++index)
    {
        editor::TimePart const part = editor::TimeParts[index];
        std::string const text = std::string(editor::TimePartLabel(part)) + " " + editor::ShareText(shares.Share(part));
        ContinueLine(square + ImGui::GetStyle().ItemSpacing.x + ImGui::CalcTextSize(text.c_str()).x,
            ImGui::GetFontSize() * (index == 0 ? Half : LegendGapInEms));
        ImVec2 const corner = ImGui::GetCursorScreenPos();
        ImGui::Dummy(ImVec2(square, line));
        ImGui::GetWindowDrawList()->AddRectFilled(ImVec2(corner.x, corner.y + (line - square) * Half),
            ImVec2(corner.x + square, corner.y + (line + square) * Half), ImGui::GetColorU32(TimePartColor(index)));
        ImGui::SameLine();
        ImGui::TextColored(MutedText, "%s", text.c_str());
        if (editor::HelpEntry const* const help = editor::TimePartHelp(part))
        {
            HelpTooltip(*help);
        }
    }
}

} // namespace ppokit::studio
