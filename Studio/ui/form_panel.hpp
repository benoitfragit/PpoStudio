// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief What asks the user something: a form that takes the page, or a dialog over it. Both have a title, fields
 *        that scroll when the window is low, and the same buttons at the same place, always in sight.
 *
 * @code
 * BeginForm("template", "From a template", width);          if (asked) OpenDialog(Title);
 * ...                                                       if (BeginDialog(Title))
 * switch (FormButtons({"Create", StudioIcon::New}))         {
 * {                                                             ...
 * case FormAnswer::Accept: Create(); break;                     FormAnswer const answer = FormButtons({"Delete", StudioIcon::Remove});
 * case FormAnswer::Cancel: Close(); break;                      if (answer == FormAnswer::Accept) Remove();
 * ...                                                           if (answer != FormAnswer::None) CloseDialog();
 * }                                                             EndDialog();
 * EndForm();                                                }
 * @endcode
 */
#pragma once

#include "studio_icons.hpp"

#include <imgui.h>

namespace ppokit::studio {

/** @brief The main button of a form, filled and on the right. */
struct FormAccept final
{
    char const* label = "";
    StudioIcon icon = StudioIcon::Check;
    /** @brief What it does, or what is missing before it can. */
    char const* help = nullptr;
    bool enabled = true;
};

/** @brief One more button, alone on the left: "Back" in a form of several steps, "Discard" in a question. */
struct FormOther final
{
    char const* label = nullptr;
    char const* help = nullptr;
};

/** @brief What the buttons of a form answered in this frame. */
enum class FormAnswer
{
    None,
    /** @brief The main button; in a dialog, Enter too. */
    Accept,
    /** @brief The button on the left. */
    Other,
    /** @brief The Cancel button, or Escape outside of a field: in a field, it gives the text back first. */
    Cancel,
};

/**
 * @brief Opens the form: its card, its title, then the fields are drawn.
 * @param width Width of the card, in pixels.
 */
void BeginForm(char const* id, char const* title, float width);

/** @brief Closes the form. */
void EndForm();

/** @brief Opens the dialog of this title at the next BeginDialog, called from the same window. */
void OpenDialog(char const* title);

/**
 * @brief Begins a dialog in the middle of the window; the page behind waits for its answer.
 * @param title What it asks, also its identifier; what follows "###" is not shown.
 * @param widthInEms Its width, in font sizes: all the dialogs have the same, unless a table needs more.
 * @return False when it is not open: nothing is drawn then, and EndDialog is not called.
 */
bool BeginDialog(char const* title, float widthInEms = 32.F);

/** @brief Closes the dialog being drawn, after FormButtons. */
void CloseDialog();
void EndDialog();

/**
 * @brief Closes the fields and draws the buttons under them, whatever the height of the window: only the fields scroll.
 * @param cancel Text of the button that changes nothing: "Close" once the work is done.
 */
FormAnswer FormButtons(FormAccept const& accept, FormOther const& other = {}, char const* cancel = "Cancel");

/** @brief Middle of a button of the form or of the dialog drawn last, in screen coordinates; (-1, -1) for one it has not. */
ImVec2 FormButtonCenter(FormAnswer button) noexcept;

/** @brief Room the title, the buttons and the borders of a form take around its fields, in pixels. */
float FormFrameHeight();

} // namespace ppokit::studio
