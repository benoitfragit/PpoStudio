// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file studio/input_shift_panel.cpp
 * @brief Implementation of the "Try another input" section (studio/input_shift_panel.hpp).
 */
#include "input_shift_panel.hpp"

#include "studio_theme.hpp"
#include "view_layout.hpp"

#include "ppokit/editor/number_text.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <limits>
#include <system_error>

namespace ppokit::studio {
namespace {

namespace fs = std::filesystem;

constexpr float FieldWidthInEms = 12.F;
/** @brief Presses of F8 that cross the range of an input, about. */
constexpr float StepsAcrossRange = 20.F;
constexpr int RangeDigits = 3;

/** @brief A number that reads back as the same float. */
std::string Exact(float value)
{
    return editor::GeneralText(value, std::numeric_limits<float>::max_digits10);
}

/** @brief Include the size because two writes can have the same timestamp. */
std::string Stamp(fs::path const& file)
{
    std::error_code error;
    auto const time = fs::last_write_time(file, error);
    if (error)
    {
        return file.u8string() + "|none\n";
    }
    auto const size = fs::file_size(file, error);
    return file.u8string() + "|" + std::to_string(time.time_since_epoch().count()) + "|"
        + (error ? "none" : std::to_string(size)) + "\n";
}

} // namespace

std::vector<std::string> ViewerShiftArguments(InputShift const& shift)
{
    return {"--shift-project", shift.project.u8string(), "--shift-policy", shift.policy.u8string(), "--coordinate",
        std::to_string(shift.coordinate), "--delta", Exact(shift.step), "--lower", Exact(shift.lowest), "--upper",
        Exact(shift.highest)};
}

float SuggestedStep(tools::ShiftInput const& input)
{
    if (input.whole)
    {
        return 1.F;
    }
    float const wanted = (input.highest - input.lowest) / StepsAcrossRange;
    if (!std::isfinite(wanted) || wanted <= 0.F)
    {
        return input.highest - input.lowest;
    }
    // One digit: 0.0973 gives 0.1. Through the text, the float is the one the field shows.
    std::string const text = editor::GeneralText(wanted, 1);
    float rounded = wanted;
    std::from_chars(text.data(), text.data() + text.size(), rounded);
    return rounded;
}

tools::ShiftInputs const* InputShiftPanel::Read(
    schema::Project const& project, fs::path const& recording, fs::path const& policy)
{
    std::string stamp;
    for (fs::path const& file : {recording, policy, project.Task(), project.Network(), project.Training()})
    {
        stamp += Stamp(file);
    }
    Reading& reading = readings_[recording];
    if (reading.stamp == stamp)
    {
        return &reading.offered;
    }
    if (ImGui::IsMouseDown(ImGuiMouseButton_Left))
    {
        return nullptr;
    }
    reading.stamp = stamp;
    reading.offered = tools::ShiftInputs{};
    std::error_code error;
    if (!fs::is_regular_file(recording, error))
    {
        reading.offered.problem = "This replay was made without its X-ray. Build timeline again: it records one.";
    }
    else if (!fs::is_regular_file(policy, error))
    {
        reading.offered.problem = "The policy of this snapshot is no longer in the learning history. Choose another "
                                  "snapshot, or build the timeline again.";
    }
    else
    {
        reading.offered = tools::ReadShiftInputs(project, fs::absolute(policy), fs::absolute(recording));
    }
    return &reading.offered;
}

std::optional<InputShift> InputShiftPanel::Draw(schema::Project const& project, fs::path const& replay, fs::path const& policy)
{
    start_ = ImVec2();
    tools::ShiftInputs const* const offered = Read(project, fs::path(replay).replace_extension(".xray"), policy);
    ImGui::PushID("input-shift");
    SectionHeader("Try another input", "would the agent have decided otherwise?");
    if (offered == nullptr || !offered->problem.empty())
    {
        StatusLine(editor::Health::Unknown, offered == nullptr ? "Release the slider to read this snapshot."
                                                               : offered->problem.c_str());
        ImGui::PopID();
        return std::nullopt;
    }
    auto const& inputs = offered->inputs;
    auto chosen = std::find_if(inputs.begin(), inputs.end(), [this](auto const& input) { return input.name == chosen_; });
    if (chosen == inputs.end())
    {
        chosen = inputs.begin();
    }
    // The step typed for an input comes back with it, after a snapshot where that input did not move.
    float& step = steps_.try_emplace(chosen->name, SuggestedStep(*chosen)).first->second;
    if (BeginSettings("shift"))
    {
        float const width = ImGui::GetFontSize() * FieldWidthInEms;
        std::string const range = "from " + editor::GeneralText(chosen->lowest, RangeDigits) + " to "
            + editor::GeneralText(chosen->highest, RangeDigits);
        SettingLabel("Input", "The one input that changes. The change stays within the values it takes in this replay.");
        ImGui::SetNextItemWidth(width);
        if (ImGui::BeginCombo("##input", chosen->name.c_str()))
        {
            for (auto input = inputs.begin(); input != inputs.end(); ++input)
            {
                std::string const label = input->name + "##" + std::to_string(input->coordinate);
                if (ImGui::Selectable(label.c_str(), input == chosen) && input != chosen)
                {
                    chosen = input;
                    chosen_ = input->name;
                }
            }
            ImGui::EndCombo();
        }
        SettingState(SettingMark::None, range.c_str());
        SettingLabel("Step", "What each press of F8 adds and F7 removes, in the unit of the input.");
        ImGui::SetNextItemWidth(width);
        ImGui::InputFloat("##step", &step, 0.F, 0.F, "%.6g");
        SettingState(SettingMark::None);
        EndSettings();
    }
    float const range = chosen->highest - chosen->lowest;
    bool const usable = std::isfinite(step) && step > 0.F && step <= range;
    ImGui::BeginDisabled(!usable);
    bool const clicked = AccentButton("Open in the viewer");
    ImGui::EndDisabled();
    ImVec2 const from = ImGui::GetItemRectMin();
    ImVec2 const to = ImGui::GetItemRectMax();
    start_ = ImVec2(0.5F * (from.x + to.x), 0.5F * (from.y + to.y));
    if (usable)
    {
        MutedWrapped("The replay opens paused. Space plays and pauses, F8 and F7 change the input, R puts it back. The "
                     "panel compares the action and its probabilities before and after; actions are numbered from 0, in "
                     "the order the environment defines. The picture does not move: "
                     "only the \"input shift\" block shows the change.");
    }
    else
    {
        std::string const why = "The step must be above 0 and at most " + editor::GeneralText(range, RangeDigits) + ".";
        MutedWrapped(why.c_str());
    }
    ImGui::PopID();
    if (!clicked)
    {
        return std::nullopt;
    }
    return InputShift{chosen->name, fs::absolute(project.root), fs::absolute(policy), chosen->coordinate, step,
        chosen->lowest, chosen->highest};
}

} // namespace ppokit::studio
