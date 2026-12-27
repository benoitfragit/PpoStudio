// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file studio/train_settings_view.hpp
 * @brief ImGui editor of a train.json: the algorithm, its parameters and the probes on the Training page.
 * @details The Training page reads from top to bottom in one column. A status line says
 * whether the values work together, or what to change. Then the five settings that matter
 * most (learning rate, horizon, data per update, exploration, parallel environments), each
 * with a sentence that explains it, a widget suited to the value (logarithmic slider for
 * learning rates, halve/double for sizes) and its state: "default", or the default value
 * with a Reset link once the file sets it. The other settings are behind "Show advanced
 * settings", summed up on one line while hidden. A setting a warning is about is written in
 * amber; its tooltip keeps the detail. Ctrl+S saves, Ctrl+Z / Ctrl+Y undo and redo.
 *
 * A window that can start programs may add the section "Find good settings" under the status
 * line (ShowTune, studio/tune_panel.hpp): the page then says what the user asked for, a
 * search or the winner applied, and its owner does it.
 *
 * Needs a current ImGui context, nothing else (the tests run it headless).
 */
#pragma once

#include "demonstration_panel.hpp"
#include "seed_trial_panel.hpp"
#include "tune_panel.hpp"

#include "ppokit/editor/file_texts.hpp"
#include "ppokit/editor/train_settings_document.hpp"
#include "ppokit/schema/task_schema.hpp"

#include <array>
#include <filesystem>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace ppokit::studio {

class TrainSettingsView final
{
public:
    /**
     * @brief Edits `path`; a missing file is created by the first save.
     * @param separateTeamNetworks True when the team backend optimizes actor and critic separately.
     * @throws schema::SchemaError for an invalid file (reported before the window opens).
     */
    explicit TrainSettingsView(std::filesystem::path path, bool separateTeamNetworks = false);
    TrainSettingsView(TrainSettingsView const&) = delete;
    TrainSettingsView& operator=(TrainSettingsView const&) = delete;

    /** @brief Draws the Training page (PPO and GAE parameters, probes, remarks) in the current ImGui window. */
    void Draw();
    /**
     * @brief Adds the sections "Find good settings" and "Try one change on several seeds" to the page drawn with a TuneContext.
     * @param checkpoints The checkpoints folder of the project, where a search writes its summary.
     * @param inputs Files of the project the verdict of a trial depends on.
     */
    void ShowTune(std::filesystem::path checkpoints, std::vector<editor::SeedTrialInput> inputs = {})
    {
        trial_.emplace(checkpoints, std::move(inputs));
        tune_.emplace(std::move(checkpoints));
    }
    /** @brief The section added by ShowTune; null without one. */
    TunePanel* Tune() noexcept { return tune_ ? &*tune_ : nullptr; }
    /** @brief The section "Try one change on several seeds", added by ShowTune too; null without it. */
    SeedTrialPanel* Trial() noexcept { return trial_ ? &*trial_ : nullptr; }
    /** @brief The section "Demonstrations", drawn while the algorithm copies a teacher and after SetDemonstrations. */
    DemonstrationPanel& Demonstrations() noexcept { return demonstrations_; }
    /** @brief What the project has to copy, for the frames to come. */
    void SetDemonstrations(DemonstrationContext context) { demonstrationContext_ = std::move(context); }
    /** @brief The name the page gives to a setting. */
    static char const* Label(core::PpoParameter parameter);
    /** @brief The value widget of a setting, for the item width of the pages; true when the user changed the value. */
    static bool DrawValue(core::PpoParameterSpec const& spec, double& value);
    /**
     * @brief Draws the page with its section "Find good settings" (after ShowTune).
     * @param context What runs and what the project has.
     * @return What the user asked for in this frame, if anything: the owner starts the
     *         search, or applies the winner and calls Revert to show the new values.
     */
    std::optional<TuneAction> Draw(TuneContext const& context);
    /** @brief Prevent edits, including keyboard shortcuts, while a process is active. */
    void SetEditingAllowed(bool allowed) noexcept { editingAllowed_ = allowed; }

    editor::TrainSettingsDocument& Document() noexcept { return document_; }
    /** @brief Changes to save. The defaults shown for a file that is missing or empty are none: the user changed nothing. */
    bool Dirty() const noexcept { return document_.Dirty() && (!StartedBlank() || document_.CanUndo()); }
    /** @brief Whether another program changed, made or removed the file since this page read or wrote it. */
    bool ChangedOnDisk() const { return editor::TextsOnDisk({path_}) != onDisk_; }
    /** @brief Writes the file, unless it ChangedOnDisk; on failure the message is shown and false returned. */
    bool Save();
    /** @brief Reloads the file from disk, dropping unsaved changes. */
    void Revert();
    std::string const& Status() const noexcept { return status_; }
    /**
     * @brief Brings a setting into view at the next Draw and marks its row, for a link that
     *        says to change it (a verdict of Run). The advanced settings open when it is one of them.
     * @param parameter The setting to show.
     */
    void Focus(core::PpoParameter parameter);
    /** @brief Focus by the name of the setting, among those of the algorithm chosen; another name changes nothing. */
    void Focus(std::string const& setting);
    /** @brief The setting of the chosen algorithm marked by Focus, by its position in its catalog. */
    std::optional<std::size_t> FocusedOwn() const noexcept { return focusedOwn_; }
    /** @brief Tells the page the task, so that the list of algorithms offers only those that can learn it. */
    void SetTask(schema::TaskSchema const& task);
    /** @brief Why an entry of AlgorithmCatalog cannot be chosen for the task; empty when it can. */
    std::string Refusal(std::size_t algorithm) const
    {
        return algorithm < refusals_.size() ? refusals_[algorithm] : std::string();
    }
    /** @brief False while the frame lists what keeps the algorithm from training: the page then says nothing is fine. */
    void SetReady(bool ready) noexcept { ready_ = ready; }
    /** @brief The setting marked by Focus, until another page is shown or it is changed. */
    std::optional<core::PpoParameter> Focused() const noexcept { return focused_; }
    /** @brief Shows or hides the advanced settings, as a click on their link would. */
    void SetAdvancedShown(bool shown) noexcept { advancedShown_ = shown; }
    bool AdvancedShown() const noexcept { return advancedShown_; }

private:
    /** @brief The page; the section "Find good settings" when `tune` is given and ShowTune was called. */
    std::optional<TuneAction> DrawPage(TuneContext const* tune);
    /** @brief "Find good settings" and "Try a change": the two tools that improve the settings. */
    std::optional<TuneAction> DrawTools(TuneContext const& tune);
    void HandleShortcuts();
    /** @brief Title, purpose, and the actions of the page: Reset to defaults, Revert, Save. */
    void DrawHeader();
    /** @brief The warnings on the values, or one line saying they work together. */
    void DrawVerdict();
    /** @brief State of the file for a header: a new file, unsaved changes, or the last save. */
    std::string HeaderNote() const;
    /** @brief Under a header: the refusal of the last Save, and why the page is read-only. */
    void DrawHeaderState();
    /** @brief One setting: its name and explanation, its value, then "default" or the default with Reset. */
    void DrawRow(core::PpoParameter parameter);
    /** @brief Whether the training uses this setting as the others stand: only such a row is drawn. */
    bool Applies(core::PpoParameter parameter) const;
    /** @brief Number of advanced settings drawn: the parameters that are not main ones, and the probes. */
    std::size_t AdvancedCount() const;
    /** @brief The settings that act on this project, main ones first: those a trial can change. `idle` ones do not act. */
    std::vector<core::PpoParameter> ActingSettings(std::vector<core::PpoParameter> const& idle) const;
    /** @brief The list of the algorithms. */
    void DrawAlgorithm();
    /** @brief The section "Starting point", for a training that goes on from a copy. */
    void DrawImprovement();
    /** @brief The settings of another algorithm, in place of those of PPO. */
    void DrawOwnSettings(editor::AlgorithmEntry const& algorithm);
    void DrawOwnRow(editor::AlgorithmEntry const& algorithm, std::size_t index);
    /** @brief The row of the probes: on or off, and their interval. */
    void DrawProbes();
    /** @brief Recomputes the remarks and the warned parameters (when the document changed). */
    void Analyse();

    std::filesystem::path path_;
    /** @brief The file as this page read or wrote it last. */
    /** @brief Whether the file was missing or empty when it was last read or written. */
    bool StartedBlank() const noexcept { return onDisk_.empty() || onDisk_.begin()->second.empty(); }
    editor::FileTexts onDisk_;
    editor::TrainSettingsDocument document_;
    /** @brief The section "Find good settings", when the owner asked for it. */
    std::optional<TunePanel> tune_;
    std::optional<SeedTrialPanel> trial_;
    DemonstrationPanel demonstrations_;
    std::optional<DemonstrationContext> demonstrationContext_;
    std::vector<editor::PpoAdvice> advice_;
    /** @brief Text of the document the remarks were computed for. */
    std::string analysedText_;
    std::array<bool, core::PpoParameterCount> warned_{};
    std::string status_;
    bool statusIsError_ = false;
    bool editingAllowed_ = true;
    bool ready_ = true;
    bool separateTeamNetworks_ = false;
    /** @brief Whether the settings rarely needed are shown. */
    bool advancedShown_ = false;
    /** @brief Setting a link asked to show, and whether its row still has to be scrolled into view. */
    std::optional<core::PpoParameter> focused_;
    std::optional<std::size_t> focusedOwn_;
    /** @brief Per entry of AlgorithmCatalog: why it cannot learn the task, or empty. */
    std::vector<std::string> refusals_;
    bool scrollToFocused_ = false;
    /** @brief Screen position of the row of the focused setting in the frame being drawn. */
    std::optional<float> focusedRowY_;
};

} // namespace ppokit::studio
