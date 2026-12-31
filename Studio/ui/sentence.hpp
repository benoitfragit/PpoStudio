// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Numbers typed in a field, and sentences with blanks to fill in.
 */
#pragma once

namespace ppokit::studio {

/**
 * @brief A field where a number is typed. A text that is not one number when the field is left
 *        ("0.0.001") puts back the number it held, instead of the part that could be read.
 * @param id ImGui identifier ("##value"); the field is the last ImGui item afterwards.
 * @param value Number edited in place.
 * @param format printf format of the number ("%.6g").
 * @return True when the number changed in this frame.
 */
bool NumberField(char const* id, double& value, char const* format);

/**
 * @brief A sentence with blanks to fill in: words and small fields on one line, wrapped at
 *        the width of the column. Reads better than a form for a rule.
 * @details
 * @code
 * FillInSentence rule;
 * rule.Text("Move to the next stage when success reaches");
 * rule.Number("##threshold", threshold, "%.0f %%", 5.F);
 * rule.Text("over the last");
 * rule.Whole("##window", window, 4.F);
 * rule.Text("episodes.");
 * @endcode
 */
class FillInSentence final
{
public:
    /** @brief Words of the sentence; they wrap one by one. */
    void Text(char const* text);
    /**
     * @brief A blank holding a number.
     * @param id ImGui identifier ("##threshold").
     * @param value Number edited in place.
     * @param format printf format of the number ("%.2f").
     * @param widthInEms Width of the field, in font sizes.
     * @return True when the number changed in this frame.
     */
    bool Number(char const* id, double& value, char const* format, float widthInEms);
    /**
     * @brief A blank holding a whole number.
     * @param id ImGui identifier.
     * @param value Number edited in place.
     * @param widthInEms Width of the field, in font sizes.
     * @return True when the number changed in this frame.
     */
    bool Whole(char const* id, int& value, float widthInEms);
    /**
     * @brief A blank holding one of several choices.
     * @param id ImGui identifier.
     * @param index Position of the current choice in `labels`, edited in place.
     * @param labels The choices.
     * @param count Number of choices.
     * @param widthInEms Width of the selector, in font sizes.
     * @return True when the choice changed in this frame.
     */
    bool Choice(char const* id, int& index, char const* const* labels, int count, float widthInEms);
    /**
     * @brief A box to check, with its label, in the flow of the sentence.
     * @param label Words after the box (also the ImGui identifier).
     * @param value State edited in place.
     * @return True when the state changed in this frame.
     */
    bool Checkbox(char const* label, bool& value);
    /**
     * @brief A small button in the flow of the sentence ("x" to remove a condition).
     * @param label Visible text and "##identifier".
     * @return True when clicked.
     */
    bool Button(char const* label);
    /**
     * @brief A link in the flow of the sentence ("+ condition").
     * @param label Visible text and "##identifier".
     * @return True when clicked.
     */
    bool Link(char const* label);

private:
    /** @brief Puts the next piece after the previous one, or on a new line when it does not fit. */
    void Place(float width);

    bool started_ = false;
};

} // namespace ppokit::studio
