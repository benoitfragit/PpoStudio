// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief "Try another input", on the Time machine page: which input of the observation to
 *        change and by how much, then the viewer does it at the moment the user stops on.
 * @details The section reads the decision X-ray beside the replay, to offer only the inputs that
 * moved, with a step in proportion. It starts no program. Drawing needs a current ImGui
 * context, nothing else.
 */
#pragma once

#include "ppokit/schema/project.hpp"
#include "xray_shift.hpp"

#include <imgui.h>

#include <cstddef>
#include <filesystem>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace ppokit::studio {

/** @brief The input F7 and F8 change in the viewer. */
struct InputShift final
{
    std::string name;
    std::filesystem::path project;
    std::filesystem::path policy;
    /** @brief Zero-based index in the flat observation. */
    std::size_t coordinate = 0;
    /** @brief What one press adds or removes. */
    float step = 0.F;
    /** @brief The changed value stays within these. */
    float lowest = 0.F;
    float highest = 0.F;
};

/** @brief The options of ppokit-viewer for a shift: numbers that read back as the same floats. */
std::vector<std::string> ViewerShiftArguments(InputShift const& shift);

/** @brief A first step worth trying: one for whole numbers, else a round number near a twentieth of the range. */
float SuggestedStep(tools::ShiftInput const& input);

class InputShiftPanel final
{
public:
    bool Open() const noexcept { return open_; }
    void SetOpen(bool open) noexcept { open_ = open; }

    /**
     * @brief Draws the section.
     * @param project Project the replay comes from.
     * @param replay Replay of the chosen snapshot; its X-ray is the file beside it.
     * @param policy Policy of that snapshot.
     * @return The shift to open the viewer with, when the user asked for it in this frame.
     */
    std::optional<InputShift> Draw(schema::Project const& project, std::filesystem::path const& replay,
        std::filesystem::path const& policy);

    /** @brief The middle of the button that opens the viewer; (0, 0) when not drawn. */
    ImVec2 StartCenter() const noexcept { return start_; }

private:
    /** @brief What a recording offered, and the files it was read from. */
    struct Reading final
    {
        std::string stamp;
        tools::ShiftInputs offered;
    };
    /**
     * @brief The inputs of a recording, read again when a file they depend on changed.
     * @return Null while the user drags the slider: a long recording is read once it is released.
     */
    tools::ShiftInputs const* Read(schema::Project const& project, std::filesystem::path const& recording,
        std::filesystem::path const& policy);

    /** @brief The sentence with the step and the input, and the button. @return The shift asked for, without its files. */
    std::optional<InputShift> DrawChoice(std::vector<tools::ShiftInput> const& inputs);

    bool open_ = false;
    /** @brief By recording: going back to a snapshot does not read it again. */
    std::map<std::filesystem::path, Reading> readings_;
    /** @brief Name of the input the user chose; the first one is shown where it did not move. */
    std::string chosen_;
    /** @brief The step of each input shown so far: suggested, then what the user typed. */
    std::map<std::string, float> steps_;
    ImVec2 start_;
};

} // namespace ppokit::studio
