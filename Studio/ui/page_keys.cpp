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

} // namespace ppokit::studio
