// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file studio/seed_trial_panel.hpp
 * @brief "Try one change on several seeds", a section of the Training page: one setting,
 *        another value for it, a button that trains both on the same seeds, and the verdict.
 * @details The section reads the files of the last trial (ppokit/editor/seed_trial.hpp) and
 * asks its owner to start one: it starts no program and writes no file itself. Drawing needs
 * a current ImGui context, nothing else.
 */
#pragma once

#include "ppokit/core/ppo_parameters.hpp"
#include "ppokit/editor/seed_trial.hpp"

#include <imgui.h>

#include <filesystem>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace ppokit::studio {

struct TuneContext;

/** @brief What the section asks for. */
enum class SeedTrialAction
{
    /** @brief Start the trial of SeedTrialPanel::Trial(). */
    Start,
    /** @brief Put the value tried last into the settings of the page (LastResult().trial). */
    UseValue,
};

class SeedTrialPanel final
{
public:
    /** @param checkpoints The checkpoints folder of the project; it may not exist yet. */
    /** @param inputs Files of the project its verdict depends on (editor::ReadLastSeedTrial). */
    explicit SeedTrialPanel(std::filesystem::path checkpoints, std::vector<editor::SeedTrialInput> inputs = {})
        : checkpoints_(std::move(checkpoints)), inputs_(std::move(inputs))
    {
    }

    /**
     * @brief Draws the section in the current column.
     * @param context What runs and what the project has.
     * @param values The settings shown on the page: the current values.
     * @param offered The settings that act on this project, in the order of the list.
     * @return What the user asked for in this frame, if anything.
     */
    std::optional<SeedTrialAction> Draw(TuneContext const& context, core::PpoParameterValues const& values,
        std::vector<core::PpoParameter> const& offered);

    /** @brief The trial set up in the section. */
    editor::SeedTrial const& Trial() const noexcept { return trial_; }
    /** @brief Sets the trial up, as the fields of the section do. */
    void SetTrial(editor::SeedTrial trial);
    /** @brief The last trial of the project, as the last Draw read it. */
    editor::SeedTrialResult const& LastResult() const noexcept { return result_; }
    /** @brief Reads the last trial again at the next Draw (one just ended). */
    void Refresh() noexcept { read_ = false; }
    /** @brief Whether the section is only its button: closed, no trial made. */
    bool AtRest() const noexcept { return !open_ && result_.state == editor::SeedTrialResult::State::None; }

    /** @brief Where the last frame drew its buttons, in screen coordinates; (0, 0) when not drawn. */
    struct Hotspots final
    {
        ImVec2 open;
        ImVec2 start;
        ImVec2 cancel;
        ImVec2 use;
        ImVec2 confirm;
    };
    Hotspots const& LastHotspots() const noexcept { return hotspots_; }

private:
    void DrawFields(TuneContext const& context, std::vector<core::PpoParameter> const& offered);
    std::optional<SeedTrialAction> DrawResult(TuneContext const& context, core::PpoParameterValues const& values);
    /** @brief "Confirm on N new seeds", when the last trial calls for it. @return True when clicked: trial_ is set up. */
    bool DrawConfirm(TuneContext const& context, core::PpoParameterValues const& values);
    bool DrawStart(TuneContext const& context);

    std::filesystem::path checkpoints_;
    std::vector<editor::SeedTrialInput> inputs_;
    int lastFrame_ = 0;
    editor::SeedTrial trial_;
    editor::SeedTrialResult result_;
    bool read_ = false;
    /** @brief Whether the fields are shown, and whether a value to try was chosen for the setting. */
    bool open_ = false;
    bool chosen_ = false;
    /** @brief Frames left to bring the form just opened into view. */
    int reveal_ = 0;
    Hotspots hotspots_;
};

} // namespace ppokit::studio
