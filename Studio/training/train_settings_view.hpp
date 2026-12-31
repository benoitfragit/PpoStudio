// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief ImGui editor of a train.json: the algorithm, its settings and the probes, on the page Settings of the training.
 * @details One card holds the settings: those that matter most first (learning rate, horizon, data per update,
 * exploration, parallel environments), then the others in groups, behind "Advanced settings". Every number has the same
 * field, whose "-" and "+" do what suits it: halve and double a rate, one less and one more for a count. A value that is
 * not the default has an icon that puts it back. What is to look at is said on the line of the title, where it moves
 * nothing, and the names it is about are in amber. Ctrl+S saves, Ctrl+Z / Ctrl+Y undo and redo.
 *
 * A window that can start programs may add the card "Find better settings" (ShowTune): "Find good settings"
 * (tune_panel.hpp) and "Try a change..." (seed_trial_panel.hpp). The page says what the user asked for, and its owner
 * does it.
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

#include <cstddef>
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

    /** @brief Draws the page in the current ImGui window. */
    void Draw();
    /**
     * @brief Adds the card "Find better settings" to the page drawn with a TuneContext.
     * @param checkpoints The checkpoints folder of the project, where a search writes its summary.
     * @param inputs Files of the project the verdict of a trial depends on.
     */
    void ShowTune(std::filesystem::path checkpoints, std::vector<editor::SeedTrialInput> inputs = {})
    {
        trial_.emplace(checkpoints, std::move(inputs));
        tune_.emplace(std::move(checkpoints));
    }
    /** @brief "Find good settings", added by ShowTune; null without it. */
    TunePanel* Tune() noexcept { return tune_ ? &*tune_ : nullptr; }
    /** @brief "Try a change...", added by ShowTune too; null without it. */
    SeedTrialPanel* Trial() noexcept { return trial_ ? &*trial_ : nullptr; }
    /** @brief The card "Demonstrations", drawn while the algorithm copies a teacher and after SetDemonstrations. */
    DemonstrationPanel& Demonstrations() noexcept { return demonstrations_; }
    /** @brief What the project has to copy, for the frames to come. */
    void SetDemonstrations(DemonstrationContext context) { demonstrationContext_ = std::move(context); }
    /** @brief The name the page gives to a setting. */
    static char const* Label(core::PpoParameter parameter);
    /** @brief The value widget of a setting, with the width of the next item; true when the user changed the value. */
    static bool DrawValue(core::PpoParameterSpec const& spec, double& value);
    /**
     * @brief Draws the page with its card "Find better settings" (after ShowTune).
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
    /** @brief Tells the page the task, so that the list of algorithms offers only those that can learn it. */
    void SetTask(schema::TaskSchema const& task);
    /** @brief Why an entry of AlgorithmCatalog cannot be chosen for the task; empty when it can. */
    std::string Refusal(std::size_t algorithm) const
    {
        return algorithm < refusals_.size() ? refusals_[algorithm] : std::string();
    }
    /** @brief The setting of PPO marked by Focus, until another page is shown or it is changed. */
    std::optional<core::PpoParameter> Focused() const noexcept
    {
        return focused_ && *focused_ != ProbesPlace && Marked(*focused_) && document_.Algorithm() == nullptr
            ? std::optional(static_cast<core::PpoParameter>(*focused_)) : std::nullopt;
    }
    /** @brief Shows or hides the advanced settings, as a click on their link would. */
    void SetAdvancedShown(bool shown) noexcept { advancedShown_ = shown; }
    bool AdvancedShown() const noexcept { return advancedShown_; }

private:
    /** @brief The page; the card "Find better settings" when `tune` is given and ShowTune was called. */
    std::optional<TuneAction> DrawPage(TuneContext const* tune);
    void HandleShortcuts();
    /** @brief The tabs of the page and its actions: Revert and Save while something is to save, the rest behind "...". */
    void DrawHeader(TuneContext const* tune);
    /** @brief For the header: why the page is read only, or what Save answered; empty for nothing to say. */
    std::string HeaderNote(TuneContext const* tune) const;
    /** @brief The card of the settings of the algorithm chosen. */
    void DrawSettings();
    /** @brief What is to look at: a Save refused, then what does not work together. */
    std::vector<std::string> Remarks() const;
    /** @brief What the values add up to, for who asks; empty for nothing to say. */
    std::string WhatTheyAddUpTo() const;
    /** @brief The list of the algorithms. */
    void DrawAlgorithm();
    /** @brief The settings rarely needed, group by group. */
    void DrawAdvanced();
    /** @brief The row of the probes: on or off, and their interval. */
    void DrawProbes();
    /** @brief The card "Starting point", for a training that goes on from a copy. */
    void DrawImprovement();
    /** @brief The card of the two tools that find better values. */
    std::optional<TuneAction> DrawTools(TuneContext const& tune);
    /** @brief Their buttons, at the end of the title; none while one of them runs. @return True for "Find good settings". */
    bool DrawToolButtons(TuneContext const& tune);

    /** @name The settings of the algorithm chosen, by their position in its catalog. */
    ///@{
    std::size_t SettingCount() const noexcept;
    core::PpoParameterSpec const& SpecAt(std::size_t index) const noexcept;
    editor::HelpEntry const* HelpAt(std::size_t index) const;
    double ValueAt(std::size_t index) const;
    /** @brief Whether the file gives it another value than the default. */
    bool ChangedAt(std::size_t index) const;
    void SetAt(std::size_t index, double value);
    void ResetAt(std::size_t index);
    /** @brief Whether the training uses this setting as the others stand: only such a row is drawn. */
    bool Applies(std::size_t index) const;
    /** @brief The settings shown first, in reading order. */
    std::vector<std::size_t> Main() const;
    /** @brief The others that are drawn. */
    std::vector<std::size_t> Advanced() const;
    /** @brief One setting: its name and explanation, its value, and the icon that puts the default back. */
    void DrawRow(std::size_t index);
    /** @brief The name of a setting, in amber when a remark or a link is about it, and what explains it. */
    void DrawName(std::size_t index);
    void FocusOn(std::size_t index);
    ///@}

    /** @brief The settings that act on this project, main ones first: those a trial can change. `idle` ones do not act. */
    std::vector<core::PpoParameter> ActingSettings(std::vector<core::PpoParameter> const& idle) const;
    /** @brief Recomputes the remarks on the settings of PPO (when the document changed). */
    void Analyse();

    std::filesystem::path path_;
    /** @brief Whether the file was missing or empty when it was last read or written. */
    bool StartedBlank() const noexcept { return onDisk_.empty() || onDisk_.begin()->second.empty(); }
    /** @brief The file as this page read or wrote it last. */
    editor::FileTexts onDisk_;
    editor::TrainSettingsDocument document_;
    /** @brief The field being typed in, once it changed its value; 0 without any. */
    unsigned changing_ = 0;
    /** @brief Whether the value just changed goes on with the last change, so that both are undone at once. */
    bool SameGesture();
    /** @brief The two tools, when the owner asked for them. */
    std::optional<TunePanel> tune_;
    std::optional<SeedTrialPanel> trial_;
    DemonstrationPanel demonstrations_;
    std::optional<DemonstrationContext> demonstrationContext_;
    std::vector<editor::PpoAdvice> advice_;
    /** @brief Text of the document the remarks were computed for. */
    std::string analysedText_;
    std::string status_;
    bool statusIsError_ = false;
    bool editingAllowed_ = true;
    bool separateTeamNetworks_ = false;
    /** @brief Whether the settings rarely needed are shown. */
    bool advancedShown_ = false;
    /** @brief Setting a link asked to show, and whether its row still has to be scrolled into view. */
    std::optional<std::size_t> focused_;
    bool scrollToFocused_ = false;
    /** @brief The algorithm that setting belongs to: another one has other settings under the same numbers. */
    editor::AlgorithmEntry const* focusedAlgorithm_ = nullptr;
    bool Marked(std::size_t index) const { return focused_ == index && focusedAlgorithm_ == document_.Algorithm(); }
    /** @brief The number of the probes, that are no parameter of PPO, for that mark. */
    static constexpr std::size_t ProbesPlace = core::PpoParameterCount;
    /** @brief Screen position of the row of the focused setting in the frame being drawn. */
    std::optional<float> focusedRowY_;
    /** @brief Per entry of AlgorithmCatalog: why it cannot learn the task, or empty. */
    std::vector<std::string> refusals_;
};

} // namespace ppokit::studio
