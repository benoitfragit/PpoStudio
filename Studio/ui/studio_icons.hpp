// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Line icons drawn with ImDrawList (no icon font), in the style of MFDStudio's editor.
 */
#pragma once

#include <imgui.h>

namespace ppokit::studio {

/** @brief Every icon of the studio. */
enum class StudioIcon
{
    Open,
    New,
    Recent,
    Back,
    Train,
    Overview,
    ZoomIn,
    ZoomOut,
    Fit,
    Undo,
    Redo,
    Remove,
    Library,
    /** @brief Cards to choose from. */
    Template,
    /** @brief A screen that plays. */
    Watch,
    Edit,
    /** @brief The three dots of a menu of rare actions. */
    More,
    Settings,
    Check,
    Close,
    Home,
    /** @brief A globe: the environment. */
    World,
    Network,
    /** @brief A rising curve: the training. */
    Curve,
    /** @brief A tick in a circle: the evaluation. */
    Verdict,
    Console,
    /** @brief The chevron of what can be opened, and of what is open. */
    Folded,
    Unfolded,
    /** @brief A chevron that points up: one place earlier in a list; Unfolded is one place later. */
    Up,
    Stop,
    Pause,
    Save,
    Copy,
    /** @brief An arrow that leaves its tray, and one that enters it. */
    Export,
    Import,
    Search,
    /** @brief The games of the templates: a point and its target, a paddle and its ball, a team, a lamp to remember. */
    Target,
    Paddle,
    Team,
    Memory,
};

/**
 * @brief Paints `icon` in the square at `topLeft` of side `size`.
 * @param drawList Where to paint.
 * @param icon Icon to paint.
 * @param topLeft Top left corner of the square, in screen pixels.
 * @param size Side of the square.
 * @param color Stroke and fill color.
 */
void PaintIcon(ImDrawList& drawList, StudioIcon icon, ImVec2 topLeft, float size, ImU32 color);

/**
 * @brief Round icon-only button with a tooltip.
 * @param id ImGui identifier.
 * @param icon Icon shown.
 * @param tooltip Shown when hovered (also when disabled, to say why).
 * @param enabled False draws it dimmed and ignores clicks.
 * @return True when clicked.
 */
bool IconButton(char const* id, StudioIcon icon, char const* tooltip, bool enabled = true);

/**
 * @brief Button with an icon and a label, for the main actions.
 * @param label Visible text (also the ImGui identifier).
 * @param icon Icon left of the text.
 * @param tooltip Shown when hovered.
 * @param enabled False draws it dimmed and ignores clicks.
 * @param primary True fills it with the primary accent (the main action of the bar).
 * @return True when clicked.
 */
bool IconLabelButton(char const* label, StudioIcon icon, char const* tooltip, bool enabled = true,
    bool primary = false);

/** @brief Width IconLabelButton takes for `label`, to align a group of them. */
float IconLabelButtonWidth(char const* label);

/** @brief What was clicked of a button in two parts. */
enum class SplitClick
{
    None,
    /** @brief The icon and the label. */
    Button,
    /** @brief The small arrow at the right end. */
    Arrow,
};

/**
 * @brief An IconLabelButton that ends with a small arrow: it opens a choice for what the button does.
 * @param arrowTooltip Shown when the arrow is hovered.
 * @param arrowCenter Receives the middle of the arrow. The last item is then the button with its arrow.
 */
SplitClick SplitIconLabelButton(char const* label, StudioIcon icon, char const* tooltip, char const* arrowTooltip, bool enabled,
    ImVec2& arrowCenter);

/** @brief Width of that arrow, which SplitIconLabelButton adds to IconLabelButtonWidth. */
float SplitArrowWidth();

/**
 * @brief Large tile with a big icon and a caption under it: the choices of the start page.
 * @param label Caption (also the ImGui identifier).
 * @param icon Icon drawn in the tile.
 * @param tooltip Shown when hovered.
 * @param size Size of the tile in pixels.
 * @param selected True outlines it in the accent: the one chosen among several.
 * @return True when clicked.
 */
bool IconTile(char const* label, StudioIcon icon, char const* tooltip, ImVec2 size, bool selected = false);

/** @brief Icon at the cursor, as a line item of the text height, in `color`. */
void IconText(StudioIcon icon, ImVec4 color);

} // namespace ppokit::studio
