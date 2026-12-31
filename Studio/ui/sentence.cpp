// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Numbers typed in a field, and sentences with blanks (documented in the header).
 */
#include "sentence.hpp"

#include "studio_theme.hpp"
#include "view_layout.hpp"

#include <imgui.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <optional>

namespace ppokit::studio {

void FillInSentence::Place(float width)
{
    if (!started_)
    {
        started_ = true;
        return;
    }
    // After an item the cursor is at the start of the next line: the line ends where the
    // content region does.
    float const lineEnd = ImGui::GetCursorScreenPos().x + ImGui::GetContentRegionAvail().x;
    float const space = ImGui::CalcTextSize(" ").x;
    if (ImGui::GetItemRectMax().x + space + width <= lineEnd)
    {
        ImGui::SameLine(0.F, space);
    }
}

void FillInSentence::Text(char const* text)
{
    char const* word = text;
    while (*word != '\0')
    {
        char const* end = std::strchr(word, ' ');
        if (end == nullptr)
        {
            end = word + std::strlen(word);
        }
        if (end != word)
        {
            Place(ImGui::CalcTextSize(word, end).x);
            // The words sit on the baseline of the fields of the sentence.
            ImGui::AlignTextToFramePadding();
            ImGui::TextUnformatted(word, end);
        }
        word = *end == '\0' ? end : end + 1;
    }
}

namespace {

/** @brief The number a text says from its first to its last character; nothing for any other text. */
std::optional<double> WholeNumber(char const* text)
{
    char* end = nullptr;
    double const number = std::strtod(text, &end);
    if (end == text) return std::nullopt;
    while (*end == ' ') ++end;
    if (*end != '\0' || !std::isfinite(number)) return std::nullopt;
    return number;
}

/** @brief The number field being typed in: one at a time has the keyboard. */
struct TypedNumber final
{
    ImGuiID field = 0;
    /** @brief What the field held when it was entered. */
    double before = 0.0;
    /** @brief Whether the text typed so far is a number. */
    bool readable = true;
};

} // namespace

bool NumberField(char const* id, double& value, char const* format)
{
    static TypedNumber typed;
    double const shown = value;
    char text[64];
    std::snprintf(text, sizeof text, format, value);
    bool const edited = ImGui::InputText(id, text, sizeof text,
        ImGuiInputTextFlags_CharsScientific | ImGuiInputTextFlags_AutoSelectAll);
    ImGuiID const field = ImGui::GetItemID();
    if (ImGui::IsItemActivated()) typed = {field, shown, true};
    if (typed.field != field) return false;
    if (edited)
    {
        std::optional<double> const number = WholeNumber(text);
        typed.readable = number.has_value();
        // Escape gives the text of the start back: with it come the digits the field does not show.
        char first[sizeof text];
        std::snprintf(first, sizeof first, format, typed.before);
        if (number) value = std::strcmp(text, first) == 0 ? typed.before : *number;
    }
    if (ImGui::IsItemDeactivated())
    {
        if (!typed.readable) value = typed.before;
        typed = {};
    }
    return value != shown;
}

bool FillInSentence::Number(char const* id, double& value, char const* format, float widthInEms)
{
    float const width = ImGui::GetFontSize() * widthInEms;
    Place(width);
    ImGui::SetNextItemWidth(width);
    return NumberField(id, value, format);
}

bool FillInSentence::Whole(char const* id, int& value, float widthInEms)
{
    float const width = ImGui::GetFontSize() * widthInEms;
    Place(width);
    ImGui::SetNextItemWidth(width);
    return ImGui::InputInt(id, &value, 0, 0);
}

bool FillInSentence::Choice(char const* id, int& index, char const* const* labels, int count, float widthInEms)
{
    float const width = ImGui::GetFontSize() * widthInEms;
    Place(width);
    ImGui::SetNextItemWidth(width);
    return ImGui::Combo(id, &index, labels, count);
}

bool FillInSentence::Checkbox(char const* label, bool& value)
{
    ImGuiStyle const& style = ImGui::GetStyle();
    Place(ImGui::GetFrameHeight() + style.ItemInnerSpacing.x + ImGui::CalcTextSize(label, VisibleEnd(label)).x);
    return ImGui::Checkbox(label, &value);
}

bool FillInSentence::Button(char const* label)
{
    Place(ButtonWidth(label));
    return ImGui::Button(label);
}

bool FillInSentence::Link(char const* label)
{
    Place(ImGui::CalcTextSize(label, VisibleEnd(label)).x);
    // The link sits on the baseline of the fields of the sentence.
    ImGui::AlignTextToFramePadding();
    return ImGui::TextLink(label);
}

} // namespace ppokit::studio
