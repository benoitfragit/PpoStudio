// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file studio/select_panel.hpp
 * @brief The settings of a Select block whose input has names: what it keeps, in order, and a
 *        box to check for each value of the input.
 * @details The file keeps numbers ("indices"); the names only help to choose. Drawing needs a
 * current ImGui context, nothing else.
 */
#pragma once

#include "ppokit/editor/feature_names.hpp"

#include <imgui.h>

#include <array>
#include <cstddef>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace ppokit::studio {

class SelectPanel final
{
public:
    /**
     * @brief Draws the values kept and the values offered.
     * @param node Name of the block: the search text is forgotten when another one is shown.
     * @param names Values of the input (editor::InputFeatureNames), not empty.
     * @param indices What the block keeps, in output order.
     * @return The new indices when the user changed them in this frame.
     */
    std::optional<std::vector<std::size_t>> Draw(std::string const& node, std::vector<editor::FeatureName> const& names,
        std::vector<std::size_t> const& indices);

    /** @brief Text typed in the search field. */
    void SetSearch(std::string const& text);
    /** @brief Middle of the box of the value `name` in the last Draw; (0, 0) when not drawn. */
    ImVec2 BoxCenter(std::string const& name) const { return Center("box " + name); }
    /**
     * @brief Middle of a button of the row at `place` of the values kept: "up", "down", or "remove"
     *        for a value no box can take away (outside the input, or kept twice).
     */
    ImVec2 KeptCenter(std::size_t place, std::string const& button) const
    {
        return Center(button + " " + std::to_string(place));
    }
    /** @brief Middle of the name at `place` of the values kept: it is dragged to another place. */
    ImVec2 KeptRow(std::size_t place) const { return Center("row " + std::to_string(place)); }

private:
    ImVec2 Center(std::string const& item) const;
    /** @brief The rows of the values kept; returns the new indices when one was moved or removed. */
    std::optional<std::vector<std::size_t>> DrawKept(std::vector<editor::FeatureName> const& names,
        std::vector<std::size_t> const& indices);
    /** @brief The boxes of the input; returns the new indices when one was clicked. */
    std::optional<std::vector<std::size_t>> DrawOffered(std::vector<editor::FeatureName> const& names,
        std::vector<std::size_t> const& indices);

    std::string node_;
    std::array<char, 64> search_{};
    std::map<std::string, ImVec2> centers_;
    /** @brief How many times each value of the input is kept, in this frame. */
    std::vector<std::size_t> timesKept_;
};

} // namespace ppokit::studio
