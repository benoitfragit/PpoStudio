// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The first card of the page Progress: is it learning, is the goal reached, what is to look at?
 * @details Each of its lines has its place whatever it says, so that nothing under it moves while the run trains.
 */
#include "training_dashboard_view.hpp"

#include "studio_theme.hpp"
#include "view_layout.hpp"

#include "ppokit/editor/number_text.hpp"

#include <imgui.h>

#include <chrono>
#include <string>

namespace ppokit::studio {
namespace {

/** @brief Shown in place of a figure that does not exist yet. */
constexpr char NoFigure[] = "\xE2\x80\x94";
constexpr double Thousand = 1000.0;
/** @brief Digits of a large number written short. */
constexpr int ShortDigits = 3;

/** @brief "840", "51.2 k", "3.4 M", "1.2 G". */
std::string ShortCount(std::size_t count)
{
    if (static_cast<double>(count) < Thousand) return std::to_string(count);
    double value = static_cast<double>(count) / Thousand;
    char const* unit = " k";
    for (char const* const larger : {" M", " G"})
    {
        if (value < Thousand) break;
        value /= Thousand;
        unit = larger;
    }
    return editor::GeneralText(value, ShortDigits) + unit;
}

/** @brief The trend of a card in a word or two; its message says more. */
char const* TrendText(editor::HealthCard const& card)
{
    if (card.tooEarly) return "too early to say";
    switch (card.trend)
    {
    case editor::Trend::Up:
        return "rising";
    case editor::Trend::Down:
        return "falling";
    case editor::Trend::Flat:
        return card.withinNoise ? "no clear trend" : "stable";
    case editor::Trend::Unknown:
        break;
    }
    return "inconclusive";
}

} // namespace

void TrainingDashboardView::DrawVerdict(ProgressPage const& page)
{
    BeginCard("verdict");
    // A run that ended short of its tests is not "going well", however green its checks are. A journal that no longer
    // reads says nothing of the run now.
    editor::RunSummary const summary = !error_.empty()
        ? editor::RunSummary{editor::Health::Watch, "The journal cannot be read any further.", error_}
        : Trains() || Starting() ? summary_ : endedSummary_;
    ImVec2 const corner = ImGui::GetCursorScreenPos();
    float const right = corner.x + ImGui::GetContentRegionAvail().x;
    StatusLine(summary.health, summary.headline.c_str());
    if (page.corner)
    {
        ImVec2 const next = ImGui::GetCursorScreenPos();
        ImGui::SetCursorScreenPos(ImVec2(right - page.cornerWidth, corner.y + (ImGui::GetTextLineHeight() - ImGui::GetFrameHeight()) * 0.5F));
        page.corner();
        ImGui::SetCursorScreenPos(next);
    }
    // One line whatever its length: cut, it is whole in its tooltip.
    TrimmedText(summary.sentence.c_str(), ImGui::GetContentRegionAvail().x, MutedText);
    ImGui::Spacing();
    DrawFigures();
    if (page.staged || !page.stage.empty())
    {
        ImGui::Separator();
        TrimmedText(page.stage.empty() ? "The stage of the curriculum comes with the first update." : page.stage.c_str(),
            ImGui::GetContentRegionAvail().x, page.stage.empty() ? MutedText : ImGui::GetStyleColorVec4(ImGuiCol_Text));
    }
    EndCard();
}

void TrainingDashboardView::DrawFigures()
{
    constexpr int Figures = 4;
    bool const measured = !log_->updates.empty();
    // The place of a figure in a narrow page is short of the whole name.
    float const place = ImGui::GetContentRegionAvail().x / static_cast<float>(Figures) - ImGui::GetStyle().ItemSpacing.x;
    char const* const returned = ImGui::CalcTextSize("Return per episode").x < place ? "Return per episode" : "Return";
    BeginFigures("figures", Figures);
    DrawFigure({"Update", measured ? std::to_string(log_->updates.back().update) : NoFigure, StateText(), editor::Health::Unknown,
        "The updates of the network so far. The state is the one of the run, with the age of its last update."});
    DrawFigure({"Trained", measured ? editor::FormatDuration(log_->updates.back().elapsedSeconds) : NoFigure, ShortCount(steps_) + " steps",
        editor::Health::Unknown, "The time the training took, and the steps its agents took in the environments."});
    if (health_.empty()) DrawFigure({returned, NoFigure, "no update yet"});
    else
    {
        editor::HealthCard const& card = health_.front();
        DrawFigure({returned, card.value, TrendText(card), editor::Health::Unknown, card.message});
    }
    if (goal_)
        DrawFigure({goal_->name, goal_->value, goal_->target, goal_->reached ? editor::Health::Good : editor::Health::Watch,
            "The test '" + goal_->suite + "' at update " + std::to_string(goal_->update) + "."});
    else DrawFigure({"Goal", NoFigure, "no test yet", editor::Health::Unknown, "The tests of Evaluation that run during a training say how far the goal is."});
    EndFigures();
}

std::string TrainingDashboardView::StateText() const
{
    double const age = std::chrono::duration<double>(std::filesystem::file_time_type::clock::now() - fileTime_).count();
    std::string const since = editor::FormatDuration(age) + " ago";
    if (WeightsEditable() && supervisor_->LastState() == ipc::State::Paused) return "paused \xC2\xB7 " + since;
    if (Starting()) return "starting";
    if (Trains()) return "training \xC2\xB7 " + since;
    if (Ended()) return "ended " + since;
    return "stopped or paused";
}

} // namespace ppokit::studio
