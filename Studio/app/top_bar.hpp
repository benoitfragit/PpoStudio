// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The line at the top of a project: its name, the last message, what runs, and the buttons that start or stop it.
 * @details It only draws: the window that holds the project says what to write and does what is clicked. The message
 * stands between the name and the state, on the same line: it never moves the page. A problem that does not fit there
 * is written in full under the line, any other message is cut and whole in its tooltip.
 */
#pragma once

#include "page_header.hpp"

#include <imgui.h>

#include <cstddef>
#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace ppokit::studio {

/** @brief What the line says and offers. */
struct TopBar final
{
    /** @brief The project, and its folder: the tooltip of the name. */
    std::string name;
    std::string folder;
    /** @brief The last message; empty for none. */
    std::string message;
    /** @brief The message is a problem: it carries an amber dot. */
    bool problem = false;
    /** @brief Label of the button beside the message, which solves it ("Start from scratch"); nullptr without one. */
    char const* remedy = nullptr;
    /** @brief What runs, in a few words ("Idle", "Training \u00b7 3 min"). */
    std::string state;
    /** @brief Tooltip of the state: the agent the program loaded; empty without one. */
    std::string stateHelp;
    /** @brief Buttons at the end of the line, in reading order. */
    std::vector<ViewAction> actions;
    /** @brief What the caller draws after them, and its width in pixels; nothing when empty. */
    std::function<void()> last;
    float lastWidth = 0.F;
};

/** @brief What was clicked in this frame. */
struct TopBarClick final
{
    bool back = false;
    bool remedy = false;
    /** @brief Position in the actions. */
    std::optional<std::size_t> action;
};

/** @brief Draws the line, and a hairline under it. */
TopBarClick DrawTopBar(TopBar const& bar);

/** @brief Middle of an action drawn last, in screen coordinates. */
ImVec2 TopBarActionCenter(std::size_t index);

} // namespace ppokit::studio
