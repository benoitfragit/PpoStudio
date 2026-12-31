// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief A list of settings: the names in one column, their explanation behind a "?", then fields that all start at the
 *        same place and have the same width, each with its unit. A value that was changed can be put back.
 *
 * @code
 * if (BeginSettings("main"))
 * {
 *     SettingLabel("Learning rate", "Size of each learning step.");
 *     StepField("##learning-rate", learningRate, {1e-7, 0.1, NumberStep::Factor});
 *     if (SettingState(SettingMark::Changed, "0.0003")) learningRate = 0.0003;
 *     EndSettings();
 * }
 * @endcode
 */
#pragma once

#include <cstddef>

namespace ppokit::studio {

/** @brief Widths of the columns of a list of settings, in font sizes. */
struct SettingsColumns final
{
    /** @brief The names; 0 for the usual width, less on a narrow page. */
    float names = 0.F;
    /** @brief Every field. */
    float field = 11.F;
};

/**
 * @brief Opens a list of settings: one row each, with the name on the left, the value and its unit beside it, then its
 *        state. Where they do not fit, the name is above its value.
 * @param id ImGui identifier of the list.
 * @return False when the list is clipped: draw nothing and do not call EndSettings.
 */
bool BeginSettings(char const* id, SettingsColumns const& columns = {});

/**
 * @brief The same list with room for values wider than a field: the two ends of a range, a list of numbers.
 * @param valueInEms Width of a value and its unit, in font sizes; 0 for the usual one.
 */
bool BeginSettings(char const* id, float valueInEms);

/** @brief Closes the list opened by BeginSettings. */
void EndSettings();

/** @brief Width of the fields of the list being drawn, in pixels: for the second widget of a row. */
float SettingFieldWidth();

/** @brief A short title between the rows: the settings that follow belong together. */
void SettingGroup(char const* title);

/**
 * @brief Starts the row of a setting and leaves the cursor where its value is drawn: the next
 *        widget takes the width of the fields.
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
 *        value is drawn (the next widget takes the width of the fields).
 * @param explanation One sentence: what the setting does, or nullptr.
 */
void SettingExplanation(char const* explanation);

/** @brief Unit of the value just drawn ("steps", "s"), on the same line. */
void SettingUnit(char const* unit);

/** @brief Whether a setting holds its default value. */
enum class SettingMark
{
    /** @brief No default to compare with. */
    None,
    /** @brief The value is the default one: nothing is said of it. */
    Default,
    /** @brief The value was changed: a small icon puts it back. */
    Changed,
};

/**
 * @brief Ends the row of a setting with its state: nothing for a default value, the icon that puts the value back for a
 *        changed one. The icons of a list are under each other.
 * @param mark Whether the value is the default one.
 * @param note Changed: the value the icon puts back, for its tooltip ("0.99" reads "Back to 0.99"), or nullptr. Else a
 *        faint comparison shown at the end of the row ("from 0 to 1"), or nullptr.
 * @return True when the icon was clicked: the caller puts the value back.
 */
bool SettingState(SettingMark mark, char const* note = nullptr);

/**
 * @brief The line that shows or hides the settings rarely needed.
 * @param count Number of settings behind it.
 * @param shown Whether they are shown; toggled by a click.
 * @return `shown` after the click, if any.
 */
bool AdvancedSettingsFold(std::size_t count, bool& shown);

} // namespace ppokit::studio
