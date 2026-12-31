// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief "Try a change...", one of the two tools of the card "Find better settings": a dialog that asks for one setting
 *        and another value for it, trains both on the same seeds, then the verdict.
 * @details It reads the files of the last trial (ppokit/editor/seed_trial.hpp) and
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
    /**
     * @param checkpoints The checkpoints folder of the project; it may not exist yet.
     * @param inputs Files of the project its verdict depends on (editor::ReadLastSeedTrial).
     */
    explicit SeedTrialPanel(std::filesystem::path checkpoints, std::vector<editor::SeedTrialInput> inputs = {})
        : checkpoints_(std::move(checkpoints)), inputs_(std::move(inputs))
    {
    }

    /** @brief Draws the button that opens the dialog, first of all; nothing while a program of the card runs. */
    void DrawButton(TuneContext const& context);
    static float ButtonWidth();
    /**
     * @brief Draws the trial in progress, or what the last one showed, and the dialog when it is open.
     * @param context What runs and what the project has.
     * @param values The settings shown on the page: the current values.
     * @param offered The settings that act on this project, in the order of the list.
     * @return What the user asked for in this frame, if anything.
     */
    std::optional<SeedTrialAction> Draw(TuneContext const& context, core::PpoParameterValues const& values,
        std::vector<core::PpoParameter> const& offered);

    /** @brief The trial set up in the dialog. */
    editor::SeedTrial const& Trial() const noexcept { return trial_; }
    /** @brief Opens the dialog on this trial. */
    void SetTrial(editor::SeedTrial trial);
    /** @brief The last trial of the project, as the last Draw read it. */
    editor::SeedTrialResult const& LastResult() const noexcept { return result_; }
    /** @brief Reads the last trial again at the next Draw (one just ended). */
    void Refresh() noexcept { read_ = false; }
    /** @brief Whether there is only the button: no trial made. */
    bool AtRest() const noexcept { return result_.state == editor::SeedTrialResult::State::None; }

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
    /** @brief Reads the last trial again when it may have changed. */
    void ReadWhenNeeded();
    /** @brief The dialog; true when the trial is to start. */
    bool DrawForm(TuneContext const& context, core::PpoParameterValues const& values, std::vector<core::PpoParameter> const& offered);
    /** @brief Keeps the trial among what the project offers, with a value worth trying for a setting just chosen. */
    void Complete(TuneContext const& context, core::PpoParameterValues const& values, std::vector<core::PpoParameter> const& offered);
    void DrawFields(TuneContext const& context, std::vector<core::PpoParameter> const& offered);
    void DrawSetting(std::vector<core::PpoParameter> const& offered);
    void DrawScoring(TuneContext const& context);
    /** @brief Why the trial cannot start; empty when it can. */
    std::string Blocked(TuneContext const& context) const;
    std::optional<SeedTrialAction> DrawResult(TuneContext const& context, core::PpoParameterValues const& values);
    /** @brief "Confirm on N new seeds", when the last trial calls for it. @return True when clicked: trial_ is set up. */
    bool DrawConfirm(TuneContext const& context, core::PpoParameterValues const& values);

    std::filesystem::path checkpoints_;
    std::vector<editor::SeedTrialInput> inputs_;
    int lastFrame_ = 0;
    editor::SeedTrial trial_;
    editor::SeedTrialResult result_;
    bool read_ = false;
    /** @brief Whether the dialog is to open, and whether a value to try was chosen for the setting. */
    bool opening_ = false;
    bool chosen_ = false;
    Hotspots hotspots_;
};

} // namespace ppokit::studio
