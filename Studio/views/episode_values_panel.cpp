// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file studio/episode_values_panel.cpp
 * @brief Implementation of the "See the values" section (studio/episode_values_panel.hpp).
 */
#include "episode_values_panel.hpp"

#include "plot_curve.hpp"
#include "studio_theme.hpp"
#include "view_layout.hpp"

#include "ppokit/editor/number_text.hpp"

#include <implot.h>

#include <algorithm>
#include <cmath>
#include <system_error>
#include <utility>

namespace ppokit::studio {
namespace {

namespace fs = std::filesystem;
using editor::ValueSection;

constexpr int ValueDigits = 5;
constexpr int BlockDigits = 3;
/** @brief Values written on a block; the table shows them all. */
constexpr std::size_t BlockValuesShown = 4;
constexpr float ChoiceWidthInEms = 9.F;
constexpr float SliderWidthInEms = 22.F;
constexpr float FilterWidthInEms = 14.F;
constexpr float HeightInEms = 19.F;
constexpr float TableShare = 0.48F;

char const* TitleOf(ValueSection section) noexcept
{
    switch (section)
    {
    case ValueSection::Signal:
        return "Signals of the game";
    case ValueSection::Block:
        return "Blocks of the observation";
    case ValueSection::Input:
        return "What the network reads";
    case ValueSection::Action:
        return "Action, as the network gives it";
    case ValueSection::CommandBlock:
        return "Blocks of the actions";
    case ValueSection::Critic:
        return "Expected return";
    case ValueSection::Reward:
        return "Points of the step";
    case ValueSection::RewardBlock:
        break;
    }
    return "Blocks of the rewards";
}

std::string Stamp(fs::path const& replay)
{
    std::string stamp = replay.u8string();
    for (fs::path const& file : {view::XrayPathFor(replay), view::ValueTracePathFor(replay)})
    {
        std::error_code error;
        auto const time = fs::last_write_time(file, error);
        stamp += "|" + (error ? std::string("none") : std::to_string(time.time_since_epoch().count()));
    }
    return stamp;
}

std::string ValueText(double value, int digits)
{
    return std::isnan(value) ? "-" : editor::GeneralText(value, digits);
}

/** @brief A combo of "episode 1", "episode 2"... True when another one was chosen. */
bool ChooseNumber(char const* id, char const* word, std::size_t count, std::size_t& chosen)
{
    bool changed = false;
    ImGui::SetNextItemWidth(ImGui::GetFontSize() * ChoiceWidthInEms);
    if (ImGui::BeginCombo(id, (word + std::to_string(chosen + 1)).c_str()))
    {
        for (std::size_t index = 0; index < count; ++index)
            if (ImGui::Selectable((word + std::to_string(index + 1)).c_str(), index == chosen) && index != chosen)
            {
                chosen = index;
                changed = true;
            }
        ImGui::EndCombo();
    }
    return changed;
}

} // namespace

std::string ShortValues(std::vector<double> const& values)
{
    std::string text;
    for (std::size_t index = 0; index < std::min(values.size(), BlockValuesShown); ++index)
        text += (index == 0 ? "" : "  ") + ValueText(values[index], BlockDigits);
    return values.size() > BlockValuesShown ? text + " ..." : text;
}

bool EpisodeValuesPanel::Read(fs::path const& replay)
{
    std::string const stamp = Stamp(replay);
    if (stamp == stamp_) return !rows_.empty();
    // A long recording is read once the slider of the snapshots is released.
    if (ImGui::IsMouseDown(ImGuiMouseButton_Left) && recording_) return !rows_.empty();
    stamp_ = stamp;
    recording_.reset();
    rows_.clear();
    problem_.clear();
    std::error_code error;
    if (!fs::is_regular_file(view::XrayPathFor(replay), error))
    {
        problem_ = "This replay was made without its X-ray. Build timeline again: it records one.";
        return false;
    }
    try
    {
        recording_.emplace(replay);
        problem_ = recording_->Problem();
    }
    catch (std::exception const& failure)
    {
        problem_ = failure.what();
        return false;
    }
    episode_ = std::min(episode_, recording_->Episodes().size() - 1);
    agent_ = std::min(agent_, recording_->Agents() - 1);
    ReadEpisode();
    return !rows_.empty();
}

void EpisodeValuesPanel::ReadEpisode()
{
    try
    {
        rows_ = recording_->Read(episode_, agent_);
        step_ = std::min(step_, rows_.size() - 1);
    }
    catch (std::exception const& failure)
    {
        rows_.clear();
        problem_ = failure.what();
    }
}

void EpisodeValuesPanel::DrawStep()
{
    std::size_t const last = rows_.size() - 1;
    step_ = std::min(step_, last);
    ImGui::PushItemFlag(ImGuiItemFlags_ButtonRepeat, true);
    if (ImGui::ArrowButton("##previous", ImGuiDir_Left) && step_ > 0) --step_;
    ImGui::SameLine(0.F, ImGui::GetStyle().ItemInnerSpacing.x);
    int step = static_cast<int>(step_);
    ImGui::SetNextItemWidth(ImGui::GetFontSize() * SliderWidthInEms);
    std::string const format = step_ == last ? "end, after step %d" : "step %d of " + std::to_string(last);
    if (ImGui::SliderInt("##step", &step, 0, static_cast<int>(last), format.c_str(), ImGuiSliderFlags_AlwaysClamp))
        step_ = static_cast<std::size_t>(step);
    ImGui::SameLine(0.F, ImGui::GetStyle().ItemInnerSpacing.x);
    if (ImGui::ArrowButton("##next", ImGuiDir_Right) && step_ < last) ++step_;
    ImGui::PopItemFlag();
}

void EpisodeValuesPanel::DrawEpisodeChoice()
{
    std::size_t const episodes = recording_->Episodes().size();
    std::size_t const agents = recording_->Agents();
    bool changed = false;
    if (episodes > 1)
    {
        changed = ChooseNumber("##episode", "episode ", episodes, episode_);
        ImGui::SameLine();
    }
    if (agents > 1)
    {
        changed = ChooseNumber("##agent", "agent ", agents, agent_) || changed;
        ImGui::SameLine();
    }
    if (changed) ReadEpisode();
}

bool EpisodeValuesPanel::Draw(fs::path const& replay, std::string const& label, bool computes)
{
    show_ = ImVec2();
    lines_.clear();
    ImGui::PushID("episode-values");
    SectionHeader("The values, step by step");
    bool const readable = Read(replay);
    if (readable) label_ = label;
    if (!problem_.empty()) StatusLine(editor::Health::Unknown, problem_.c_str());
    if (!readable)
    {
        ImGui::PopID();
        return false;
    }
    if (computes && problem_.empty() && !recording_->HasSignals())
        StatusLine(editor::Health::Unknown, "This recording holds no signals. Build timeline again.");
    DrawEpisodeChoice();
    bool asked = false;
    if (!rows_.empty())
    {
        DrawStep();
        ImGui::SameLine();
        asked = ImGui::Button("Show on the drawing");
        show_ = ImVec2(0.5F * (ImGui::GetItemRectMin().x + ImGui::GetItemRectMax().x), 0.5F * (ImGui::GetItemRectMin().y + ImGui::GetItemRectMax().y));
        ItemTooltip("Each block of the observation shows its value at this step.");
        float const height = ImGui::GetFontSize() * HeightInEms;
        float const width = ImGui::GetContentRegionAvail().x;
        DrawTable(ImVec2(width * TableShare, height));
        ImGui::SameLine();
        DrawCurve(ImVec2(-1.F, height));
    }
    onDrawing_ = onDrawing_ || asked;
    ImGui::PopID();
    return asked;
}

void EpisodeValuesPanel::DrawTable(ImVec2 size)
{
    ImGui::BeginChild("values", size);
    filter_.Draw("##filter", ImGui::GetFontSize() * FilterWidthInEms);
    if (filter_.InputBuf[0] == '\0')
    {
        ImVec2 const corner = ImGui::GetItemRectMin();
        ImVec2 const padding = ImGui::GetStyle().FramePadding;
        ImGui::GetWindowDrawList()->AddText(ImVec2(corner.x + padding.x, corner.y + padding.y), ImGui::GetColorU32(FaintText), "Find a value");
    }
    std::vector<double> const& row = rows_[step_];
    if (ImGui::BeginTable("table", 3, ImGuiTableFlags_ScrollY | ImGuiTableFlags_RowBg | ImGuiTableFlags_SizingStretchProp, ImVec2(0.F, 0.F)))
    {
        ImGui::TableSetupColumn("name", ImGuiTableColumnFlags_WidthStretch, 3.F);
        ImGui::TableSetupColumn("value", ImGuiTableColumnFlags_WidthStretch, 1.6F);
        ImGui::TableSetupColumn("unit", ImGuiTableColumnFlags_WidthStretch, 0.9F);
        std::optional<ValueSection> section;
        for (editor::RecordedColumn const& column : recording_->Columns())
            for (std::size_t value = 0; value < column.size; ++value)
            {
                std::string const label = column.Label(value);
                if (!filter_.PassFilter(label.c_str())) continue;
                if (section != column.section)
                {
                    section = column.section;
                    ImGui::TableNextRow();
                    ImGui::TableNextColumn();
                    ImGui::TextColored(FaintText, "%s", TitleOf(column.section));
                }
                if (chosen_.empty())
                {
                    chosen_ = label;
                    chosenSection_ = column.section;
                }
                ImGui::PushID(static_cast<int>(column.first + value));
                ImGui::TableNextRow();
                ImGui::TableNextColumn();
                if (ImGui::Selectable(label.c_str(), chosen_ == label && chosenSection_ == column.section, ImGuiSelectableFlags_SpanAllColumns))
                {
                    chosen_ = label;
                    chosenSection_ = column.section;
                }
                if (ImGui::IsItemVisible())
                    lines_.emplace(label, ImVec2(ImGui::GetItemRectMin().x + ImGui::GetFontSize(), 0.5F * (ImGui::GetItemRectMin().y + ImGui::GetItemRectMax().y)));
                ImGui::TableNextColumn();
                MonoText(ValueText(row[column.first + value], ValueDigits).c_str(), ImGui::GetStyleColorVec4(ImGuiCol_Text));
                ImGui::TableNextColumn();
                ImGui::TextColored(FaintText, "%s", column.unit.c_str());
                ImGui::PopID();
            }
        ImGui::EndTable();
    }
    ImGui::EndChild();
}

void EpisodeValuesPanel::DrawCurve(ImVec2 size)
{
    editor::Series curve;
    for (editor::RecordedColumn const& column : recording_->Columns())
        for (std::size_t value = 0; value < column.size && curve.values.empty(); ++value)
        {
            if (column.section != chosenSection_ || column.Label(value) != chosen_) continue;
            curve.label = chosen_ + (column.unit.empty() ? "" : " (" + column.unit + ")");
            for (std::size_t step = 0; step < rows_.size(); ++step)
            {
                curve.updates.push_back(static_cast<double>(step));
                curve.values.push_back(rows_[step][column.first + value]);
            }
        }
    ImGui::BeginGroup();
    if (curve.values.empty())
    {
        MutedWrapped("Choose a value to see its curve.");
        ImGui::EndGroup();
        return;
    }
    ImGui::TextUnformatted(curve.label.c_str());
    if (ImPlot::BeginPlot("##curve", ImVec2(size.x, size.y - ImGui::GetTextLineHeightWithSpacing()), ImPlotFlags_NoLegend | ImPlotFlags_NoMenus | ImPlotFlags_NoMouseText))
    {
        ImPlot::SetupAxes("step", nullptr, ImPlotAxisFlags_AutoFit, ImPlotAxisFlags_AutoFit);
        ImPlot::SetNextLineStyle(PrimaryAccent);
        PlotCurve(curve.label.c_str(), curve, ImPlotLineFlags_None);
        double line = static_cast<double>(step_);
        if (ImPlot::DragLineX(0, &line, MutedText, 1.F, ImPlotDragToolFlags_NoFit))
            step_ = static_cast<std::size_t>(std::clamp(std::round(line), 0.0, static_cast<double>(rows_.size() - 1)));
        ImPlot::EndPlot();
    }
    ImGui::EndGroup();
}

void EpisodeValuesPanel::DrawStepBar(std::string const& problem)
{
    ImGui::PushID("episode-values-bar");
    ImGui::AlignTextToFramePadding();
    std::string const where = label_ + ", episode " + std::to_string(episode_ + 1)
        + (recording_->Agents() > 1 ? ", agent " + std::to_string(agent_ + 1) : std::string());
    ImGui::TextColored(MutedText, "%s", where.c_str());
    ImGui::SameLine();
    DrawStep();
    ImGui::SameLine();
    if (ImGui::Button("Hide the values")) onDrawing_ = false;
    ImGui::PopID();
    if (!problem.empty()) MutedWrapped(problem.c_str());
}

std::map<std::string, std::vector<double>> EpisodeValuesPanel::OfDrawing(std::string const& compute, schema::TaskSchema const& game,
    std::string& problem)
{
    drawing_.Follow(compute, game);
    return drawing_.At(*recording_, rows_[std::min(step_, rows_.size() - 1)], problem);
}

} // namespace ppokit::studio
