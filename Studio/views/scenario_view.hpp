// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/** @file scenario_view.hpp
 * @brief Inspection and validated editing of a project's scenario, and the page of the
 *        curriculum ppokit-run executes.
 */
#pragma once

#include "settings_form.hpp"
#include "view_layout.hpp"

#include "ppokit/editor/curriculum_builder.hpp"
#include "ppokit/editor/curriculum_document.hpp"
#include "ppokit/editor/stage_check.hpp"
#include "ppokit/schema/project.hpp"
#include "ppokit/schema/task_schema.hpp"
#include "ppokit/environment/environment_library.hpp"
#include <nlohmann/json.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace ppokit::studio {

class ScenarioView final
{
public:
    explicit ScenarioView(schema::Project const& project,
        std::vector<std::filesystem::path> const& programs = {});
    /** @brief True when the native provider can validate scenario changes. */
    bool Editable() const noexcept;
    /** @brief The provider authorizes this scalar path, and editing is currently enabled. */
    bool CanEdit(std::string const& pointer) const noexcept;
    bool Dirty() const noexcept { return dirty_ || externalDirty_; }
    /** @brief Which of the two has unsaved changes: the scenario of the environment, or the curriculum. */
    bool EnvironmentDirty() const noexcept { return dirty_; }
    bool CurriculumDirty() const noexcept { return externalDirty_; }
    /** @brief Number of values of the scenario that differ from the file. */
    std::size_t UnsavedScenarioChanges() const;
    /** @brief Text typed in "Find a setting": only the settings whose name or place contains it are listed. */
    void SetFind(std::string const& text);
    /** @brief Shows or hides the whole file under the editable settings, as its link would. */
    void SetWholeFileShown(bool shown) noexcept { wholeFileShown_ = shown; }
    /**
     * @brief Allows or locks the edits of the page.
     * @param allowed False while a program runs.
     * @param training True when that program is a training: the page then follows the status it publishes.
     */
    void SetEditingAllowed(bool allowed, bool training = false) noexcept
    {
        if (!allowed) StopStageCheck();
        editingAllowed_ = allowed;
        training_ = training;
    }
    /**
     * @brief Tells the page whether the next Train continues the saved training with the
     *        curriculum file as it is; unset, it does.
     * @param continues Returns false when the launch decides otherwise (from scratch, another
     *        curriculum): a Save then promises nothing about the stage Train starts at.
     */
    void SetTrainContinues(std::function<bool()> continues) { trainContinues_ = std::move(continues); }
    /** @brief Change an existing scalar in an editable section; no structural or contract changes. */
    bool SetScalar(std::string const& pointer, nlohmann::ordered_json value);
    /**
     * @brief Change a value of the curriculum file after checking its limits: in the common
     *        format, a number or a switch a stage sets and the numbers of its promotion rule
     *        (editor::CurriculumEditProblem); in a schedule of gates, a supported gate setting.
     * @param pointer JSON pointer to the value ("/stages/0/promotion/threshold").
     * @param value New value: a number for a number, a switch for a switch.
     * @return True when the value was accepted into the draft; Status() says why it was not.
     */
    bool SetExternalScalar(std::string const& pointer, nlohmann::ordered_json value);
    /**
     * @brief Check whether a value of the curriculum file can be changed in the current state.
     * @param pointer JSON pointer to the value.
     * @return True for a supported value while editing is enabled.
     */
    bool CanEditExternal(std::string const& pointer) const noexcept;
    /** @brief Whether task.json declares this value of the curriculum file with decimals (editor::TakesDecimals). */
    bool TakesDecimals(std::string const& pointer) const;
    /**
     * @brief Saves the scenario (validated by the environment) and the curriculum.
     * @details A curriculum of the common format is first written apart and checked as a
     *          training would find it (editor::CurriculumFileProblem): what ppokit-run or the
     *          task would refuse is not written, and Status() says why.
     */
    bool Save();
    void Revert();
    std::string const& Status() const noexcept { return status_; }
    /** @brief Forgets what the last save said: a training that starts makes "at the next Train" untrue. */
    void ClearStatus() noexcept { status_.clear(); }
    /**
     * @brief Counts the changes of the curriculum file the page holds: a Save, a file read again
     *        with another content. What a status line said of the curriculum before is no longer sure.
     */
    std::uint64_t CurriculumRevision() const noexcept { return curriculumRevision_; }
    /**
     * @brief Why the scenario file or the environment module cannot be used, in plain words.
     * @return No problem when both can be used, or when the project has no scenario file.
     */
    ViewProblem EnvironmentProblem() const;
    /**
     * @brief Why the curriculum the project declares cannot be read, in plain words.
     * @return No problem when it reads, or when the project declares none.
     */
    ViewProblem CurriculumProblem() const;
    /**
     * @brief Opens the environment module and the files the project names, again after project.json changed.
     * @param programs Where the libraries of the project are looked for.
     */
    void ReadProject(std::vector<std::filesystem::path> const& programs);
    /** @brief Reload the configured source files, retaining read errors for display. */
    void Reload();
    /** @brief Reads again the status the curriculum run by ppokit-run publishes; the files being edited are left alone. */
    void ReloadCurriculumStatus();
    /** @brief Reads the curriculum file again when it was written since (a text editor), unless it has unsaved edits here. */
    void ReloadCurriculumIfChanged();
    void DrawEnvironment();
    /**
     * @brief Header of the Curriculum page of a project that declares a curriculum: title,
     *        purpose, and Revert and Save when the Studio may change it. Drawn apart so that
     *        the caller may put the switch of the curriculum under it.
     */
    void DrawCurriculumHeader();
    /** @brief Under the header: where the declared curriculum stands, its stages as a form, the link to its file. */
    void DrawCurriculum();
    void PollStageCheck() { stageCheck_.Poll(); }
    void StopStageCheck() noexcept { stageCheck_.Stop(); }
    /** @brief Names of the stages of the curriculum ppokit-run executes, in order; none when its file does not read. */
    std::vector<std::string> CurriculumStageNames() const;
    /** @brief Stages of the curriculum ppokit-run executes; 0 when its file does not read. */
    std::size_t CurriculumStageCount() const noexcept { return externalPlan_ ? externalPlan_->stages.size() : 0; }
    /** @brief Whether the Studio may change values of the curriculum the project declares. */
    bool CurriculumEditable() const noexcept;
    /** @brief Selects a stage of the curriculum ppokit-run executes, as a click on its button does. */
    void SelectCurriculumStage(std::size_t stage) noexcept;
    /** Applies a structural edit to a checked draft. No disk writes until Save. */
    bool ChangeStage(editor::StageEdit edit, std::size_t index, std::string const& name = {});
    bool SetCurriculumDraft(editor::SettingsJson draft, std::size_t selected);
    void DrawLearnerSettings() const;
    /**
     * @brief The status the curriculum run by ppokit-run last published
     *        ("ppokit.curriculum-status/1"); null without such a curriculum or before its first run.
     */
    nlohmann::ordered_json const& CurriculumStatus() const noexcept { return externalProgress_; }
    /**
     * @brief "Train restarts at stage 2 (trio).", once the curriculum changed, for the pages that
     *        show where it stands: its status is then the one of the curriculum as it was.
     * @return Empty when the next Train continues, starts from scratch, or trains right now.
     */
    std::string CurriculumRestartLine() const;
    /** @brief The progress the training holds of the curriculum, compared with the file. */
    editor::CurriculumResume const& SavedCurriculum() const noexcept { return savedProgress_; }

private:
    /** @brief The curriculum ppokit-run executes: progress, stage list, inspector and link to its file. */
    void DrawCommonCurriculum();
    void DrawStageCheck();
    void DrawStageTools(std::size_t index);
    void DrawStageRuleOptions(std::size_t index);
    void DrawStageParameters(std::size_t index);
    void DrawRehearsals(std::size_t index);
    void CheckStageRules();
    /** @brief Reads the plan of the common curriculum the way ppokit-run does, keeping its refusal for display. */
    void ReloadCurriculumPlan();
    /** @brief Inspect any stage without losing the position of training. Use a picker at narrow widths. */
    void DrawCurriculumStages(std::optional<editor::CurriculumProgress> const& progress);
    /**
     * @brief One stage: its promotion rule as a sentence, then what its entry of the file sets.
     * @param stage Position of the stage in the plan.
     * @param current True for the stage training is at.
     */
    void DrawCurriculumStage(std::size_t stage, bool current);
    /**
     * @brief The promotion rule of a stage as one sentence; where the Studio may change its
     *        numbers, each is a field inside the sentence ("Moves on when [80] % of [50] episodes succeed.").
     * @param stage Position of the stage in the plan.
     * @param pointer JSON pointer of the entry of the stage in the curriculum file; the root when it has none.
     */
    void DrawPromotionRule(std::size_t stage, nlohmann::ordered_json::json_pointer const& pointer);
    /**
     * @brief What the entry of a stage holds in the file: its payload for the common format
     *        (name and promotion are said above it), the whole entry for a list of gates.
     * @param entry The entry of the stage.
     * @param pointer JSON pointer of the entry in the curriculum file.
     */
    void DrawStageEntry(nlohmann::ordered_json const& entry, nlohmann::ordered_json::json_pointer const& pointer);
    /** @brief The values of the curriculum file that hold for every stage. */
    void DrawCurriculumRest();
    /** @brief True when the last Save of the curriculum only answered "saved": the header says it, where it moves nothing. */
    bool SavedInHeader() const noexcept;
    /** @brief What else the last Save of the curriculum answered: why it was refused, or where the next Train restarts. */
    void DrawCurriculumSaveStatus() const;
    /** @brief Where the training stands in the common curriculum: its stage and the episodes counted, or that it is completed. */
    void DrawCurriculumProgress(std::optional<editor::CurriculumProgress> const& progress) const;
    /**
     * @brief What the next Train finds of the curriculum: the progress saved with the training
     *        compared with the file, or nothing when the launch does not continue it.
     */
    editor::CurriculumResume NextTrain() const;
    /** @brief True when the next Train starts the curriculum again, at a stage the page then names. */
    bool RestartsAtNextTrain() const noexcept;
    /**
     * @brief What a stage sets in the environment, a row per value: a range the task declares
     *        reads "from 2 to 3", and a tooltip says what the task allows, never where the value is in the file.
     * @param payload The "payload" of the stage.
     * @param pointer JSON pointer of the payload in the curriculum file.
     */
    void DrawStagePayload(nlohmann::ordered_json const& payload, nlohmann::ordered_json::json_pointer const& pointer);
    /** @brief Notes when the curriculum file was last written, for ReloadCurriculumIfChanged. */
    void RememberCurriculumFile();
    /** @brief Under the header of Environment: the search, the editable settings by group, then the whole file. */
    void DrawEnvironmentSettings();
    /**
     * @brief One group of editable settings: a section with a row per setting that matches the search.
     * @return True when the group has a setting to show.
     */
    bool DrawEnvironmentGroup(EditableGroup const& group, std::string const& wanted, SettingsFormAccess& access);
    /** @brief The scenario file as it is, read only, with its path and its module. */
    void DrawWholeScenario(std::filesystem::path const& path);
    bool SaveScenario();
    bool SaveExternal();
    void RevertExternal();

    schema::Project const& project_;
    editor::StageCheck stageCheck_{project_};
    std::filesystem::path stageRunner_;
    bool readStageChecks_ = true;
    nlohmann::ordered_json scenario_;
    nlohmann::ordered_json savedScenario_;
    std::shared_ptr<environment::EnvironmentLibrary const> provider_;
    std::string providerError_;
    bool dirty_ = false;
    bool editingAllowed_ = true;
    /** @brief True while a training runs: it publishes where the curriculum stands. */
    bool training_ = false;
    std::function<bool()> trainContinues_;
    std::uint64_t curriculumRevision_ = 0;
    /** @brief The task of the project, for what it lets a stage set; nothing when task.json does not read. */
    std::optional<schema::TaskSchema> task_;
    std::string status_;
    /** @brief True when status_ is a refusal of the last Save. */
    bool statusIsError_ = false;
    /** @brief Text of "Find a setting", and whether the whole file is shown. */
    std::array<char, 64> find_{};
    bool wholeFileShown_ = false;
    nlohmann::ordered_json learnerSettings_;
    std::string scenarioError_;
    std::string learnerError_;
    nlohmann::ordered_json externalCurriculum_;
    nlohmann::ordered_json savedExternalCurriculum_;
    bool externalDirty_ = false;
    /** @brief Height of the status lines of the Environment and of the Curriculum while nothing was changed. */
    float scenarioStatusHeight_ = 0.F;
    float curriculumStatusHeight_ = 0.F;
    nlohmann::ordered_json externalProgress_;
    std::string externalCurriculumError_;
    /** @brief The plan ppokit-run reads from the curriculum file, or why it would refuse it. */
    std::optional<runtime::OrchestrationPlan> externalPlan_;
    std::string externalPlanError_;
    std::optional<editor::EvaluationDocument> stageSuites_;
    std::string draftProblem_;
    std::array<char, editor::EditableStageNameBytes + 1> stageName_{};
    /** @brief Stage shown on the page; the stage training is at until one is chosen. */
    std::optional<std::size_t> selectedStage_;
    std::string externalProgressError_;
    /** @brief When the curriculum file read was last written; nothing when it could not be told. */
    std::optional<std::filesystem::file_time_type> externalWrittenAt_;
    /** @brief What the training itself holds of the curriculum, compared with the file (editor::ResumeOfCurriculum). */
    editor::CurriculumResume savedProgress_;
    /** @brief The same as the next Train finds it (NextTrain), read with the status. */
    editor::CurriculumResume nextTrain_;
    /** @brief What the last save of the curriculum answered, and the stages it changed: said again when the launch settings change. */
    std::string saveAnswer_;
    std::vector<std::size_t> savedStages_;
};
} // namespace ppokit::studio
