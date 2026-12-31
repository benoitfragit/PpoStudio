// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The stages of a curriculum, a line each: its number, its name and where the training is with it.
 */
#pragma once

#include <cstddef>
#include <optional>
#include <string>
#include <vector>

namespace ppokit::studio {

/** @brief One stage of the list. */
struct StageRow final
{
    /** @brief Where the training is with a stage. */
    enum class Mark
    {
        /** @brief The curriculum has not started, or changed since: nothing to say. */
        None,
        Done,
        Current,
        ToCome,
    };
    std::string name;
    Mark mark = Mark::None;
};

/**
 * @brief Draws the stages.
 * @param shown Position of the stage shown beside the list: its line is tinted.
 * @param linesInSight A longer list scrolls, and follows the stage shown when it changes.
 * @return The stage clicked in this frame.
 */
std::optional<std::size_t> DrawStageList(std::vector<StageRow> const& stages, std::size_t shown, std::size_t linesInSight);

} // namespace ppokit::studio
