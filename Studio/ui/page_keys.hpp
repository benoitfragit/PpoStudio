// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The keys that mean the same on every page: Ctrl+S saves, Escape cancels, Enter answers a question.
 */
#pragma once

namespace ppokit::studio {

/**
 * @brief Takes the cursor out of the field being typed in, as a click elsewhere does: its page takes the
 *        value while it draws the next frame.
 * @return False when no field has the cursor.
 */
bool LeaveField();

/**
 * @brief Whether Ctrl+S asks the page being drawn to save; called once per frame by a page that has a Save button.
 * @details A field that has the cursor is left first: the answer then comes at the next frame, once the
 *          page has taken the value typed.
 */
bool SavePressed();

/**
 * @brief Whether Escape cancels the question being drawn, as its Cancel button does, even from one of its fields.
 * @details Called between the begin and the end of its popup. A list open in the question takes the key first.
 */
bool CancelPressed();

/**
 * @brief Whether Enter answers the question being drawn, as its main button does.
 * @details Called between the begin and the end of its popup. While the keyboard moves from button to
 *          button (the Task page), Enter is for the one it is on: the main button is then to have it first
 *          (ImGui::SetItemDefaultFocus).
 */
bool AnswerPressed();

/**
 * @brief Closes the menu or the list that is open when Escape is pressed outside of a field; a question answers by itself.
 * @details Called once per frame, after everything is drawn: a page that also listens to Escape still sees
 *          the menu open and leaves the key to it. Dear ImGui only does this with its keyboard navigation on.
 */
void CloseMenuOnEscape();

} // namespace ppokit::studio
