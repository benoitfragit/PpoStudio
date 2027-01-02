// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The header of a page: its name or its tabs, the "?" that says what it is for, and its actions.
 * @details The same line on every page: what the page is on the left, what can be done on the right. An action that
 * keeps the work (Save, Revert) is only there when there is something to keep, and the rare ones wait behind "...".
 */
#pragma once

#include "studio_icons.hpp"

#include <imgui.h>

#include <cstddef>
#include <initializer_list>
#include <optional>
#include <string>
#include <vector>

namespace ppokit::studio {

/** @brief One action of a page header (Save, Revert, Evaluate now...). */
struct ViewAction final
{
    /** @brief Visible text, also the ImGui identifier. */
    char const* label = "";
    /** @brief Explanation on hover, or nullptr. */
    char const* tooltip = nullptr;
    /** @brief False draws the action dimmed and ignores clicks: the tooltip says what is missing. */
    bool enabled = true;
    /** @brief True fills the action with the accent while it is enabled: the one to press (Save). One at most. */
    bool emphasized = false;
    /** @brief Where the action is. */
    enum class Place
    {
        /** @brief A button of the header. */
        Header,
        /** @brief An entry of the "..." menu: rarely needed. */
        Menu,
        /** @brief Nowhere: it has nothing to do now, as Save without a change. Its position in the list stays taken. */
        Hidden,
    };
    Place place = Place::Header;
    /** @brief Icon before the text; none for most. */
    std::optional<StudioIcon> icon;
    /** @brief Ends an action that has an icon with a small arrow, which opens a choice for it: the tooltip of the arrow, or nullptr. */
    char const* choice = nullptr;
};

/** @brief Draws one action as a button, wherever it is. @return True when clicked while it is enabled. */
bool DrawViewAction(ViewAction const& action);

/** @brief Width of that button, in pixels, without the arrow of its choice. */
float ViewActionWidth(ViewAction const& action);

/** @brief The dot beside the name of a page, in the menu and in a tab. */
enum class PageMark
{
    None,
    /** @brief Amber: something is to look at. */
    Problem,
    /** @brief Green: a training runs. */
    Live,
    /** @brief A grey ring: the page has unsaved changes. */
    Unsaved,
};

/** @brief Draws the dot of `mark`; nothing for None. */
void DrawPageMark(PageMark mark, ImVec2 center);

/** @brief One page of a menu entry that has several: ViewHeader draws them as tabs. */
struct PageTab final
{
    std::string label;
    /** @brief Tooltip; the problem itself when `mark` is Problem. */
    std::string help;
    PageMark mark = PageMark::None;
};

/**
 * @brief Gives the next ViewHeader the tabs it draws in place of its title.
 * @param tabs Pages of the menu entry, in reading order.
 * @param shown Position of the page shown.
 */
void SetPageTabs(std::vector<PageTab> tabs, std::size_t shown);

/** @brief Position of the tab clicked since SetPageTabs, if any. Forgets the tabs: a page drawn alone has its title. */
std::optional<std::size_t> TakePageTab();

/** @brief Middle of a tab drawn last, in screen coordinates; (0, 0) for a tab that was not drawn. */
ImVec2 PageTabCenter(std::size_t index);

/**
 * @brief Header of a page, on one line: its title (or the tabs of SetPageTabs) and its actions on the right. The last
 *        actions that do not fit go to the menu, never the filled one.
 * @param title Name of the page.
 * @param purpose What the page is for: the tooltip of the "?" beside the title, or nullptr.
 * @param actions At most three in the header, in reading order; any number in the menu.
 * @param note Short muted text before the actions ("3 unsaved changes"), or nullptr.
 * @return Position in `actions` of the action chosen in this frame, if any.
 */
std::optional<std::size_t> ViewHeader(char const* title, char const* purpose,
    std::initializer_list<ViewAction> actions = {}, char const* note = nullptr);

/**
 * @brief Where the header drawn last put one of its actions: the tests click there.
 * @param index Position of the action in the list given to ViewHeader.
 * @return The middle of its button, or of the "..." button for one of the menu; (0, 0) for an action it did not draw.
 */
ImVec2 ViewActionCenter(std::size_t index);

/** @brief Position of the action whose arrow (ViewAction::choice) was clicked in the header drawn last, if any. */
std::optional<std::size_t> ViewActionChoice() noexcept;

/** @brief The middle of that arrow; (0, 0) for an action without one, or that is in the menu. */
ImVec2 ViewActionChoiceCenter(std::size_t index);

} // namespace ppokit::studio
