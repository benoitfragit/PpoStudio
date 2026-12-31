// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Implementation of the keys that mean the same on every page (page_keys.hpp).
 */
#include "page_keys.hpp"

#include <imgui.h>
#include <imgui_internal.h> // The field and the question that have the keyboard: the public header does not tell them.

#include <utility>

namespace ppokit::studio {

namespace {

/** @brief Whether a field has the cursor, at this very moment. */
bool Typing()
{
    return ImGui::GetInputTextState(ImGui::GetActiveID()) != nullptr;
}

/** @brief Whether something waits for an answer over the page: a question, or a field in a menu. */
bool Asked()
{
    return ImGui::GetTopMostPopupModal() != nullptr
        || (Typing() && ImGui::IsPopupOpen("", ImGuiPopupFlags_AnyPopupId | ImGuiPopupFlags_AnyPopupLevel));
}

} // namespace

bool LeaveField()
{
    if (!Typing())
    {
        return false;
    }
    ImGui::ClearActiveID();
    return true;
}

bool SavePressed()
{
    // The frame at which a field was left for this save.
    static int leftAt = -1;
    if (std::exchange(leftAt, -1) == ImGui::GetFrameCount() - 1)
    {
        return true;
    }
    if (!ImGui::IsKeyChordPressed(ImGuiMod_Ctrl | ImGuiKey_S) || Asked())
    {
        return false;
    }
    if (!LeaveField())
    {
        return true;
    }
    leftAt = ImGui::GetFrameCount();
    return false;
}

bool CancelPressed()
{
    ImGuiContext const& context = *ImGui::GetCurrentContext();
    bool const listOpen = context.OpenPopupStack.Size > context.BeginPopupStack.Size;
    return !listOpen && ImGui::IsKeyPressed(ImGuiKey_Escape, false);
}

bool AnswerPressed()
{
    // The key that opened the question does not answer it.
    if (ImGui::IsWindowAppearing() || ImGui::GetIO().NavVisible)
    {
        return false;
    }
    return ImGui::IsKeyPressed(ImGuiKey_Enter, false) || ImGui::IsKeyPressed(ImGuiKey_KeypadEnter, false);
}

void CloseMenuOnEscape()
{
    ImGuiContext const& context = *ImGui::GetCurrentContext();
    // One key closes one thing: nothing more when the menu that was open is already gone.
    static int openBefore = 0;
    int const open = context.OpenPopupStack.Size;
    bool const same = std::exchange(openBefore, open) == open;
    bool const navigated = (context.IO.ConfigFlags & ImGuiConfigFlags_NavEnableKeyboard) != 0;
    // A field of the menu takes the key first: it gives up what was typed.
    if (open == 0 || !same || navigated || context.IO.WantTextInput || !ImGui::IsKeyPressed(ImGuiKey_Escape, false))
    {
        return;
    }
    ImGuiWindow const* const top = context.OpenPopupStack.back().Window;
    if (top != nullptr && (top->Flags & ImGuiWindowFlags_Modal) == 0)
    {
        ImGui::ClosePopupToLevel(open - 1, true);
        openBefore = open - 1;
    }
}

} // namespace ppokit::studio
