// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Drawing of the forms and of the dialogs (documented in the header).
 */
#include "form_panel.hpp"

#include "page_keys.hpp"
#include "studio_theme.hpp"
#include "view_layout.hpp"

#include <imgui_internal.h>

#include <algorithm>
#include <array>
#include <string>
#include <utility>

namespace ppokit::studio {
namespace {

/** @brief Size of the title of a form, as a share of a heading. */
constexpr float FormTitleScale = 1.25F;

/** @brief Largest share of the window a dialog takes. */
constexpr float DialogShareOfWindow = 0.92F;

/** @brief Middle of the buttons drawn last, in the order of FormAnswer (FormButtonCenter). */
std::array<ImVec2, 4> centers;
/** @brief Whether a field had the keyboard when the form was opened: Escape then gives it its text back, and no more. */
bool typing = false;
/** @brief Whether the buttons are those of a dialog: Enter then presses the main one. */
bool asking = false;
/** @brief Whether a list was open over the form at the end of the last frame: Escape closed that list, not the form. */
bool listWasOpen = false;

ImVec2& CenterOf(FormAnswer button) noexcept
{
    return centers[static_cast<std::size_t>(button)];
}

/** @brief Height of the line of the buttons, with the room above it. */
float ButtonsHeight()
{
    return ImGui::GetFrameHeight() + ImGui::GetStyle().ItemSpacing.y * 2.F;
}

/** @brief The title, then the part that scrolls when the fields are higher than `room`. */
void BeginFields(char const* title, float width, float room)
{
    ImGui::SetNextWindowSizeConstraints(ImVec2(0.F, 0.F), ImVec2(width, room));
    ImGui::BeginChild("fields", ImVec2(0.F, 0.F), ImGuiChildFlags_AutoResizeY | ImGuiChildFlags_NavFlattened);
    typing = ImGui::GetIO().WantTextInput;
    TitleText(std::string(title, ImGui::FindRenderedTextEnd(title)).c_str(), FormTitleScale);
    ImGui::Spacing();
}

} // namespace

float FormFrameHeight()
{
    return ImGui::GetTextLineHeightWithSpacing() * FormTitleScale * 1.3F + ButtonsHeight() + 2.F * ImGui::GetStyle().WindowPadding.y;
}

void BeginForm(char const* id, char const* title, float width)
{
    ImGuiStyle const& style = ImGui::GetStyle();
    float const room = std::max(ImGui::GetFrameHeight(), ImGui::GetContentRegionAvail().y - ButtonsHeight() - 2.F * style.WindowPadding.y);
    ImGui::PushStyleVar(ImGuiStyleVar_ChildBorderSize, 1.F);
    ImGui::PushStyleColor(ImGuiCol_ChildBg, PanelSurface);
    ImGui::BeginChild(id, ImVec2(width, 0.F),
        ImGuiChildFlags_Borders | ImGuiChildFlags_AlwaysUseWindowPadding | ImGuiChildFlags_AutoResizeY);
    ImGui::PopStyleColor();
    ImGui::PopStyleVar();
    asking = false;
    BeginFields(title, width, room);
}

void EndForm()
{
    ImGui::EndChild();
}

void OpenDialog(char const* title)
{
    ImGui::OpenPopup(title);
}

bool BeginDialog(char const* title, float widthInEms)
{
    ImGuiViewport const& viewport = *ImGui::GetMainViewport();
    float const taken = RightSideTaken();
    ImVec2 const most((viewport.WorkSize.x - taken) * DialogShareOfWindow, viewport.WorkSize.y * DialogShareOfWindow);
    float const width = std::min(widthInEms * ImGui::GetFontSize(), most.x);
    ImVec2 const middle = viewport.GetCenter();
    ImGui::SetNextWindowPos(ImVec2(middle.x - taken * 0.5F, middle.y), ImGuiCond_Always, ImVec2(0.5F, 0.5F));
    ImGui::SetNextWindowSizeConstraints(ImVec2(width, 0.F), ImVec2(width, most.y));
    if (!ImGui::BeginPopupModal(title, nullptr,
            ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_AlwaysAutoResize))
    {
        return false;
    }
    asking = true;
    BeginFields(title, width, most.y - ButtonsHeight() - 2.F * ImGui::GetStyle().WindowPadding.y);
    return true;
}

void CloseDialog()
{
    ImGui::CloseCurrentPopup();
}

void EndDialog()
{
    ImGui::EndPopup();
}

FormAnswer FormButtons(FormAccept const& accept, FormOther const& other, char const* cancel)
{
    ImGui::EndChild();
    ImGui::Dummy(ImVec2(0.F, ImGui::GetStyle().ItemSpacing.y * 0.5F));
    centers.fill(ImVec2(-1.F, -1.F));
    FormAnswer answer = FormAnswer::None;
    float const right = ImGui::GetCursorPosX() + ImGui::GetContentRegionAvail().x;
    if (other.label)
    {
        if (ImGui::Button(other.label)) answer = FormAnswer::Other;
        CenterOf(FormAnswer::Other) = ItemCenter();
        if (other.help) ItemTooltip(other.help);
        ImGui::SameLine();
    }
    float const buttons = ButtonWidth(cancel) + ImGui::GetStyle().ItemSpacing.x + IconLabelButtonWidth(accept.label);
    ImGui::SetCursorPosX(std::max(ImGui::GetCursorPosX(), right - buttons));
    bool const listOpen = ImGui::GetCurrentContext()->OpenPopupStack.Size > ImGui::GetCurrentContext()->BeginPopupStack.Size;
    bool const escaped = !std::exchange(listWasOpen, listOpen) && !typing && CancelPressed();
    if (ImGui::Button(cancel) || escaped) answer = FormAnswer::Cancel;
    CenterOf(FormAnswer::Cancel) = ItemCenter();
    ImGui::SameLine();
    if (IconLabelButton(accept.label, accept.icon, accept.help, accept.enabled, true)) answer = FormAnswer::Accept;
    CenterOf(FormAnswer::Accept) = ItemCenter();
    if (asking)
    {
        ImGui::SetItemDefaultFocus();
        if (answer == FormAnswer::None && accept.enabled && AnswerPressed()) answer = FormAnswer::Accept;
    }
    return answer;
}

ImVec2 FormButtonCenter(FormAnswer button) noexcept
{
    return CenterOf(button);
}

} // namespace ppokit::studio
