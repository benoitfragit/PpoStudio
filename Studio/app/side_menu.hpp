// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The menu of a project: one line per part of the work, with its icon, its name and at most one dot.
 */
#pragma once

#include "page_header.hpp"
#include "studio_icons.hpp"

#include <imgui.h>

#include <cstddef>
#include <optional>
#include <string>
#include <vector>

namespace ppokit::studio {

/** @brief One line of the menu. */
struct MenuEntry final
{
    char const* label = "";
    StudioIcon icon = StudioIcon::Home;
    /** @brief The most pressing dot of its pages. */
    PageMark mark = PageMark::None;
    /** @brief Tooltip: what it is for, or its problem. */
    std::string help;
};

/**
 * @brief Draws the menu in the current window.
 * @param entries Its lines, in the order of the work.
 * @param shown Position of the one whose page is shown.
 * @return The other line that was clicked, if any.
 */
std::optional<std::size_t> SideMenu(std::vector<MenuEntry> const& entries, std::size_t shown);

/** @brief Middle of a line drawn last, in screen coordinates. */
ImVec2 SideMenuCenter(std::size_t entry);

} // namespace ppokit::studio
