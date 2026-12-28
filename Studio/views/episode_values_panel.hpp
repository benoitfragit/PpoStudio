// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file studio/episode_values_panel.hpp
 * @brief "See the values", on the Time machine page: every value of a recorded episode at the step chosen, from the
 *        signals of the game to the points, and the curve of one of them. The Network page shows the same step on the
 *        drawing of the observation.
 * @details Drawing needs a current ImGui context, and an ImPlot one for the curve.
 */
#pragma once

#include "ppokit/editor/episode_values.hpp"

#include <imgui.h>

#include <cstddef>
#include <filesystem>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace ppokit::studio {

/** @brief The values of a block in a few characters: "0.25", "0.25  -1  3 ..." for many. */
std::string ShortValues(std::vector<double> const& values);

class EpisodeValuesPanel final
{
public:
    bool Open() const noexcept { return open_; }
    void SetOpen(bool open) noexcept { open_ = open; }

    /**
     * @brief Draws the section.
     * @param replay Replay of the chosen snapshot; the recordings are the files beside it.
     * @param label Name of the snapshot ("update 10").
     * @param computes Whether the project computes from signals: a recording without them is then said old.
     * @return True when the user asked to see the step on the drawing.
     */
    bool Draw(std::filesystem::path const& replay, std::string const& label, bool computes);

    /** @brief Whether the Network page shows the step on the drawing. */
    bool OnDrawing() const noexcept { return onDrawing_ && recording_ && !rows_.empty(); }
    void SetOnDrawing(bool shown) noexcept { onDrawing_ = shown; }
    /** @brief Above the drawing: which step it shows, a slider to change it, and "Hide the values". */
    void DrawStepBar(std::string const& problem);
    /**
     * @brief The values of the nodes of a drawing at the step.
     * @param compute The drawing as it would be saved (editor::GraphDocument::ObservationJson).
     * @param game What the game writes.
     * @param problem Receives why there are none.
     */
    std::map<std::string, std::vector<double>> OfDrawing(std::string const& compute, schema::TaskSchema const& game, std::string& problem);

    /** @brief The step shown; the one after the last decision is the end of the episode. */
    std::size_t Step() const noexcept { return step_; }
    void GoTo(std::size_t step) noexcept { step_ = step; }
    /** @brief The value whose curve is drawn ("robot.x"); empty before a recording is read. */
    std::string const& Chosen() const noexcept { return chosen_; }
    /** @brief The middle of the button "Show on the drawing" and of the row of each value shown; for the tests. */
    ImVec2 ShowCenter() const noexcept { return show_; }
    std::map<std::string, ImVec2> const& Rows() const noexcept { return lines_; }

private:
    /** @brief Reads the recording again when its files changed. False when there is nothing to show; problem_ says why. */
    bool Read(std::filesystem::path const& replay);
    void ReadEpisode();
    /** @brief The slider of the step, with a button on each side. */
    void DrawStep();
    void DrawEpisodeChoice();
    void DrawTable(ImVec2 size);
    void DrawCurve(ImVec2 size);

    bool open_ = false;
    bool onDrawing_ = false;
    std::string stamp_;
    std::string label_;
    std::string problem_;
    std::optional<editor::EpisodeRecording> recording_;
    editor::EpisodeValues rows_;
    std::size_t episode_ = 0;
    std::size_t agent_ = 0;
    std::size_t step_ = 0;
    /** @brief The value whose curve is drawn: its section and its name, kept from a snapshot to the next. */
    editor::ValueSection chosenSection_ = editor::ValueSection::Signal;
    std::string chosen_;
    ImGuiTextFilter filter_;
    editor::DrawingValues drawing_;
    ImVec2 show_;
    std::map<std::string, ImVec2> lines_;
};

} // namespace ppokit::studio
