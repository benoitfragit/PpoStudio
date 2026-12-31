// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief What a page is made of: cards, one per subject, with parts that fold and figures side by side.
 *
 * @code
 * BeginCard("best", "Best agent");
 * BeginFigures(3);
 * DrawFigure({"Success", "88 %", "28 of 32 episodes", editor::Health::Good});
 * ...
 * EndFigures();
 * if (Fold("Details")) ...
 * EndCard();
 * @endcode
 */
#pragma once

#include "ppokit/editor/run_health.hpp"

#include "studio_icons.hpp"

#include <imgui.h>

#include <string>

namespace ppokit::studio {

/**
 * @brief Opens a card as wide as the page: a frame, its title and, on the same line, its subtitle and its "?".
 * @param id ImGui identifier.
 * @param title Name of the subject, or nullptr for a card without one.
 * @param subtitle Short faint text after the title, or nullptr.
 * @param help Tooltip of a "?" after the title, or nullptr.
 */
void BeginCard(char const* id, char const* title = nullptr, char const* subtitle = nullptr, char const* help = nullptr);

/** @brief Closes the card opened by BeginCard. */
void EndCard();

/**
 * @brief Puts the next items at the right end of the line of the title of the card.
 * @param size What they take, in pixels: they are centred on the height of the title.
 */
void CardTitleEnd(ImVec2 size);

/**
 * @brief The "Add" button at the right end of the title of a card that holds a list. The next items go under the title.
 * @param help What it adds, or why it cannot: its tooltip.
 * @param enabled False draws it dimmed.
 * @return True when clicked while it is enabled.
 */
bool CardAddButton(char const* help, bool enabled);

/** @brief One number that says how things are. */
struct Figure final
{
    /** @brief What it is ("Success"). */
    std::string label;
    /** @brief The number, large; a dash when there is none yet. */
    std::string value;
    /** @brief One line under it: what it rests on, or what to do to get it. */
    std::string caption;
    /** @brief Color of the number; Unknown leaves it as any text. */
    editor::Health health = editor::Health::Unknown;
    /** @brief Tooltip of the figure; empty for none. */
    std::string help = {};
};

/** @brief Opens a line of `count` figures of the same width. */
void BeginFigures(char const* id, int count);
/** @brief Draws the next figure. */
void DrawFigure(Figure const& figure);
/** @brief Closes the line opened by BeginFigures. */
void EndFigures();

/**
 * @brief A part that is folded until its name is clicked.
 * @param label Name of the part, also its identifier; what follows "###" is not shown.
 * @param summary What it holds, in a few faint words shown on the same line, or nullptr.
 * @param openAtFirst Whether it is open the first time it is drawn.
 * @return Whether it is open: its content is drawn next.
 */
bool Fold(char const* label, char const* summary = nullptr, bool openAtFirst = false);

/** @brief Same as Fold, for a state the caller keeps: a click toggles `open`. */
bool FoldLine(char const* label, char const* summary, bool& open);

/** @brief The one action of an empty page. */
struct EmptyAction final
{
    /** @brief A button does something, a link goes somewhere. */
    enum class Look { Button, Link };
    char const* label = nullptr;
    char const* help = nullptr;
    Look look = Look::Button;
    bool enabled = true;
};

/**
 * @brief What a page or a card shows while it has nothing to show yet: an icon, one sentence and what to do.
 * @param detail One more muted line, or nullptr.
 * @param action What to do, under it; nothing without a label.
 * @return True when it was clicked.
 */
bool EmptyState(StudioIcon icon, char const* sentence, char const* detail = nullptr, EmptyAction const& action = {});

} // namespace ppokit::studio
