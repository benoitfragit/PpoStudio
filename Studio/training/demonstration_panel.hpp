// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The card "Demonstrations" of the settings of a training: what the agent copies, and the button that records a teacher.
 * @details Shown while the learning algorithm is imitation. It starts nothing itself: its owner takes the request
 * (TakeRequest) and runs `ppokit-run demonstrate`.
 */
#pragma once

#include "ppokit/editor/imitation_progress.hpp"

#include <cstddef>
#include <optional>
#include <string>
#include <utility>

namespace ppokit::studio {

/** @brief What the panel needs to know of the window that owns it. */
struct DemonstrationContext final
{
    editor::DemonstrationSummary const* shown = nullptr;
    /** @brief True while the teacher plays. */
    bool recording = false;
    /** @brief Why recording cannot start now; empty when it can. */
    std::string blocked;
    /** @brief True once a copy is trained: it can be improved. */
    bool copied = false;
};

class DemonstrationPanel final
{
public:
    /** @brief Episodes proposed: enough for the teacher of most examples, recorded in seconds. */
    static constexpr int DefaultEpisodes = 100;

    void Draw(DemonstrationContext const& context);
    /** @brief The number of episodes to record, once after a click on the button. */
    std::optional<std::size_t> TakeRequest();
    /** @brief True once after a click on "Improve the copy". */
    bool TakeImprove() { return std::exchange(improve_, false); }
    /** @brief Episodes written in the field. */
    std::size_t Episodes() const noexcept { return static_cast<std::size_t>(episodes_); }

private:
    /** @brief What was recorded: how many episodes, in which files, and what they never show. */
    void DrawRecorded(editor::DemonstrationSummary const& shown);
    /** @brief The number of episodes and the button that records them. */
    void DrawRecord(DemonstrationContext const& context);
    /** @brief The card that says what comes after the copy. */
    void DrawNext(DemonstrationContext const& context);

    int episodes_ = DefaultEpisodes;
    bool asked_ = false;
    bool improve_ = false;
};

} // namespace ppokit::studio
