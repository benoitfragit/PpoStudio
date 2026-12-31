// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief A list of settings: the name of each one, its explanation behind a "?", its value and its state.
 *
 * @code
 * if (BeginSettings("main"))
 * {
 *     SettingLabel("Learning rate", "Size of each learning step.");
 *     ImGui::InputDouble("##learning-rate", &learningRate);
 *     if (SettingState(SettingMark::Changed, "default 3e-4")) learningRate = 3e-4;
 *     EndSettings();
 * }
 * @endcode
 */
#pragma once

#include <cstddef>

namespace ppokit::studio {

/**
 * @brief Opens a list of settings: one row each, with the explanation on the left, the value
 *        in the middle and the state on the right. Narrow rows stack these in one cell.
 * @param id ImGui identifier of the list.
 * @param valueInEms Width of the values, in font sizes, when one is wider than a field (two ends of a range, a list of
 *        numbers); 0 for the usual one.
 * @return False when the list is clipped: draw nothing and do not call EndSettings.
 */
bool BeginSettings(char const* id, float valueInEms = 0.F);

/** @brief Closes the list opened by BeginSettings. */
void EndSettings();

/**
 * @brief Starts the row of a setting and leaves the cursor where its value is drawn: the next
 *        widget takes the width of the value column.
 * @param label Name of the setting, in plain words.
 * @param explanation What the setting does: the tooltip of the "?" beside the name, or nullptr.
 */
void SettingLabel(char const* label, char const* explanation);

/**
 * @brief First half of SettingLabel: starts the row and draws the name of the setting. The
 *        name is then the last item: the caller may give it a tooltip before SettingExplanation.
 * @param label Name of the setting, in plain words.
 * @param flagged True draws the name in amber: a remark of the view is about this setting.
 */
void BeginSettingRow(char const* label, bool flagged = false);

/**
 * @brief Second half of SettingLabel: the "?" that explains the setting, then the cursor where the
 *        value is drawn (the next widget takes the width of the value column).
 * @param explanation One sentence: what the setting does, or nullptr.
 */
void SettingExplanation(char const* explanation);

/** @brief Unit of the value just drawn ("steps", "s"), on the same line. */
void SettingUnit(char const* unit);

/** @brief Whether a setting holds its default value. */
enum class SettingMark
{
    /** @brief No default to compare with: only the note is shown. */
    None,
    /** @brief The value is the default one. */
    Default,
    /** @brief The value was changed: the row offers to reset it. */
    Changed,
};

/**
 * @brief Ends the row of a setting with its state: "default", or "changed" followed by a
 *        Reset link, or a useful comparison.
 * @param mark Whether the value is the default one.
 * @param note Text shown in place of "default" or "changed" ("default 0.99", "this PC has
 *        16 threads"), or nullptr.
 * @return True when Reset was clicked: the caller puts the default value back.
 */
bool SettingState(SettingMark mark, char const* note = nullptr);

/**
 * @brief The link that shows or hides the settings rarely needed.
 * @param count Number of settings behind the link.
 * @param shown Whether they are shown; toggled by a click.
 * @return `shown` after the click, if any.
 */
bool AdvancedSettingsFold(std::size_t count, bool& shown);

} // namespace ppokit::studio
