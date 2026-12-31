// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The keys that mean the same on every page: Ctrl+S saves.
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

} // namespace ppokit::studio
