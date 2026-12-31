// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Drawing of a number with its steps (documented in the header).
 */
#include "step_field.hpp"

#include "studio_theme.hpp"
#include "view_layout.hpp"

#include <imgui_internal.h> // One frame around the number and its two signs: the public header does not draw it.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace ppokit::studio {
namespace {

/** @brief Width of a sign, as a share of the height of the field. */
constexpr float SignShare = 0.8F;
/** @brief A number that starts at zero makes its first step at this share of its range, at most. */
constexpr double FirstStepShare = 0.01;
/** @brief What comes under a horizon of 1, which has no end to halve. */
constexpr double LongestHorizon = 0.999;
/** @brief Steps of One made at once with Ctrl. */
constexpr double FastSteps = 10.;

/** @brief The largest power of ten that is not above `value`. */
double PowerOfTen(double value)
{
    constexpr double Rounding = 1e-9; // log10(0.001) may fall just under -3.
    return std::pow(10., std::floor(std::log10(value) + Rounding));
}

/** @brief `value` moved by one of its first digit. */
double NextDigit(double value, NumberRange const& range, bool up)
{
    double const first = PowerOfTen((range.maximum - range.minimum) * FirstStepShare);
    double const size = std::abs(value);
    double const sign = up ? 1. : -1.;
    if (value == 0.) return sign * first;
    bool const towardsZero = (value > 0.) != up;
    // The way back to zero goes through the first step, or its tenth for a number typed under it. A smaller one keeps its digits.
    double const last = size < first * 0.9999 ? first * 0.1 : first;
    if (towardsZero && std::abs(size - last) <= last * 1e-4) return 0.;
    double const step = PowerOfTen(size);
    // Below 0.1 comes 0.09, not zero.
    bool const leavesDecade = towardsZero && size < step * 1.0001;
    return value + sign * (leavesDecade ? step * 0.1 : step);
}

/** @brief The number as the field shows it: what a sign gives is what one reads. */
double AsShown(double value)
{
    std::array<char, 32> text{};
    std::snprintf(text.data(), text.size(), "%.6g", value);
    return std::strtod(text.data(), nullptr);
}

/** @brief The tooltip of a sign; nullptr for one that needs none. */
char const* SignHelp(NumberStep step, bool up) noexcept
{
    switch (step)
    {
    case NumberStep::Factor:
        return up ? "Double" : "Halve";
    case NumberStep::Horizon:
        return up ? "Twice as far" : "Half as far";
    case NumberStep::One:
    case NumberStep::Digit:
        break;
    }
    return nullptr;
}

/** @brief "-" and "+" at the end of the field. */
void DrawSigns(double& value, NumberRange const& range, ImVec2 size)
{
    ImGui::PushItemFlag(ImGuiItemFlags_ButtonRepeat, range.step == NumberStep::One);
    for (bool const up : {false, true})
    {
        ImGui::SameLine(0.F, 0.F);
        ImGui::PushStyleColor(ImGuiCol_Text, MutedText);
        if (ImGui::Button(up ? "+" : "-", size)) value = SteppedNumber(value, range, up, ImGui::GetIO().KeyCtrl);
        ImGui::PopStyleColor();
        ItemTooltip(SignHelp(range.step, up));
    }
    ImGui::PopItemFlag();
}

} // namespace

double SteppedNumber(double value, NumberRange const& range, bool up, bool fast)
{
    double next = value;
    switch (range.step)
    {
    case NumberStep::One:
        next += (up ? 1. : -1.) * (fast ? FastSteps : 1.);
        break;
    case NumberStep::Digit:
        next = NextDigit(value, range, up);
        break;
    case NumberStep::Factor:
        next = up ? value * 2. : value * 0.5;
        if (up && value == 0.) next = 1.;
        break;
    case NumberStep::Horizon:
        next = !up && value >= 1. ? LongestHorizon : 1. - (1. - value) * (up ? 0.5 : 2.);
        break;
    }
    return std::clamp(range.whole ? std::floor(next) : AsShown(next), range.minimum, range.maximum);
}

bool StepField(char const* id, double& value, NumberRange const& range)
{
    ImGuiStyle const& style = ImGui::GetStyle();
    ImVec2 const size(ImGui::CalcItemWidth(), ImGui::GetFrameHeight());
    ImVec2 const sign(std::floor(size.y * SignShare), size.y);
    ImVec2 const corner = ImGui::GetCursorScreenPos();
    double const before = value;
    ImGui::PushID(id);
    ImGui::BeginGroup();
    ImGui::RenderFrame(corner, ImVec2(corner.x + size.x, corner.y + size.y), ImGui::GetColorU32(ImGuiCol_FrameBg), true, style.FrameRounding);
    ImGui::PushStyleVar(ImGuiStyleVar_FrameBorderSize, 0.F);
    constexpr std::array<ImGuiCol, 4> Inside{ImGuiCol_FrameBg, ImGuiCol_FrameBgHovered, ImGuiCol_FrameBgActive, ImGuiCol_Button};
    for (ImGuiCol const color : Inside) ImGui::PushStyleColor(color, IM_COL32_BLACK_TRANS);
    ImGui::SetNextItemWidth(size.x - 2.F * sign.x);
    if (NumberField("##number", value, range.whole ? "%.0f" : "%.6g"))
        value = std::clamp(range.whole ? std::floor(value) : value, range.minimum, range.maximum);
    DrawSigns(value, range, sign);
    ImGui::PopStyleColor(static_cast<int>(Inside.size()));
    ImGui::PopStyleVar();
    ImGui::EndGroup();
    ImGui::PopID();
    return value != before;
}

} // namespace ppokit::studio
