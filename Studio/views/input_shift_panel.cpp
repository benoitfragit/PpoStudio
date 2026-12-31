// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Implementation of "Try another input" (input_shift_panel.hpp).
 */
#include "input_shift_panel.hpp"

#include "sentence.hpp"
#include "studio_icons.hpp"
#include "studio_theme.hpp"
#include "view_layout.hpp"

#include "ppokit/editor/file_texts.hpp"
#include "ppokit/editor/number_text.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <limits>
#include <system_error>

namespace ppokit::studio {
namespace {

namespace fs = std::filesystem;

constexpr float InputWidthInEms = 12.F;
constexpr float StepWidthInEms = 5.F;
/** @brief What the viewer does with the input, on the button that opens it. */
constexpr char InTheViewer[] = "The replay opens paused. Space plays and pauses, F8 and F7 change the input, R puts it back.\n\n"
                               "The \"input shift\" block compares the action and its probabilities before and after; actions are "
                               "numbered from 0, in the order the environment defines. The picture itself does not move.";
/** @brief Presses of F8 that cross the range of an input, about. */
constexpr float StepsAcrossRange = 20.F;
constexpr int RangeDigits = 3;

/** @brief A number that reads back as the same float. */
std::string Exact(float value)
{
    return editor::GeneralText(value, std::numeric_limits<float>::max_digits10);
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
        stamp += file.u8string() + "|" + editor::FileStamp(file) + "\n";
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
    std::optional<InputShift> shift;
    ImGui::PushID("input-shift");
    if (offered == nullptr) StatusLine(editor::Health::Unknown, "Release the slider to read this snapshot.");
    else if (!offered->problem.empty()) StatusLine(editor::Health::Unknown, offered->problem.c_str());
    else shift = DrawChoice(offered->inputs);
    ImGui::PopID();
    if (shift)
    {
        shift->project = fs::absolute(project.root);
        shift->policy = fs::absolute(policy);
    }
    return shift;
}

std::optional<InputShift> InputShiftPanel::DrawChoice(std::vector<tools::ShiftInput> const& inputs)
{
    auto const former = std::find_if(inputs.begin(), inputs.end(), [this](auto const& input) { return input.name == chosen_; });
    int index = former == inputs.end() ? 0 : static_cast<int>(former - inputs.begin());
    std::vector<char const*> names;
    for (tools::ShiftInput const& input : inputs) names.push_back(input.name.c_str());
    // The step typed for an input comes back with it, after a snapshot where that input did not move.
    auto const stepOf = [this](tools::ShiftInput const& input) -> float& {
        return steps_.try_emplace(input.name, SuggestedStep(input)).first->second;
    };
    FillInSentence sentence;
    sentence.Text("In the viewer, F8 adds");
    double typed = stepOf(inputs[static_cast<std::size_t>(index)]);
    if (sentence.Number("##step", typed, "%.6g", StepWidthInEms)) stepOf(inputs[static_cast<std::size_t>(index)]) = static_cast<float>(typed);
    ItemTooltip("What each press adds or removes, in the unit of the input.");
    sentence.Text("to");
    if (sentence.Choice("##input", index, names.data(), static_cast<int>(names.size()), InputWidthInEms))
        chosen_ = inputs[static_cast<std::size_t>(index)].name;
    ItemTooltip("The one input that changes. The change stays within the values it takes in this replay.");
    tools::ShiftInput const& input = inputs[static_cast<std::size_t>(index)];
    sentence.Text(("and F7 removes it. Here it goes from " + editor::GeneralText(input.lowest, RangeDigits) + " to "
        + editor::GeneralText(input.highest, RangeDigits) + ".").c_str());

    float const step = stepOf(input);
    float const range = input.highest - input.lowest;
    bool const usable = std::isfinite(step) && step > 0.F && step <= range;
    std::string const refusal = "The step must be above 0 and at most " + editor::GeneralText(range, RangeDigits) + ".";
    bool const clicked = IconLabelButton("Open in the viewer", StudioIcon::Watch, usable ? InTheViewer : refusal.c_str(), usable);
    start_ = ItemCenter();
    if (!usable)
    {
        ImGui::SameLine();
        ImGui::AlignTextToFramePadding();
        ImGui::TextColored(MutedText, "%s", refusal.c_str());
    }
    if (!clicked) return std::nullopt;
    return InputShift{input.name, {}, {}, input.coordinate, step, input.lowest, input.highest};
}

} // namespace ppokit::studio
