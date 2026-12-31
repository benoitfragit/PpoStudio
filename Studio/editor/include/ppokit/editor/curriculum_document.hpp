// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file include/ppokit/editor/curriculum_document.hpp
 * @brief Editing the curriculum file ppokit-run executes ("ppokit.curriculum/1"): what the
 *        Studio may change in it, the checks made before it is written, and what the progress
 *        saved with a training means for the next Train.
 * @details A stage of the file sets values of the environment ("payload") and says what
 * passes it ("promotion"):
 *
 * @code{.json}
 * { "name": "pair", "payload": { "team_size": [2, 2] },
 *   "promotion": { "source": "episode", "metric": "success", "window": 50, "threshold": 0.8 } }
 * @endcode
 *
 * The scalar fields here complement structural operations in curriculum_builder.hpp. Before a changed
 * file replaces the one of the project it is read by the reader of ppokit-run and compared
 * with what task.json lets a stage set, so that a Train never starts on a file it refuses.
 * No GUI.
 *
 * @code
 * if (std::string const problem = CurriculumFileProblem(candidate, task); !problem.empty())
 *     return Refuse(problem);                          // nothing is written
 * @endcode
 */
#pragma once

#include "ppokit/editor/settings_layout.hpp"
#include "ppokit/runtime/curriculum.hpp"
#include "ppokit/schema/project.hpp"
#include "ppokit/schema/task_schema.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace ppokit::editor {

/** @brief True for a document of the common curriculum format ("schema": "ppokit.curriculum/1"). */
bool IsCommonCurriculum(SettingsJson const& document) noexcept;

/**
 * @brief Whether the Studio may change a value of a common curriculum.
 * @param document The curriculum document.
 * @param pointer JSON pointer of the value: a number or a switch under the "payload" of a
 *        stage (also inside a list), or "threshold", "window" or "updates" of its "promotion".
 * @return False for anything else, and for a document of another format.
 */
bool CurriculumValueEditable(SettingsJson const& document, std::string const& pointer) noexcept;

/**
 * @brief Whether a value a stage sets belongs to a parameter that task.json declares as "float": it takes decimals, also
 *        where the file says 1 for 1.0.
 * @param pointer JSON pointer of the value, or of one end of a range.
 */
bool TakesDecimals(schema::TaskSchema const& task, std::string const& pointer);

/**
 * @brief Why a value cannot take the place of the one at `pointer`, in plain words.
 * @param document The curriculum document.
 * @param pointer A pointer for which CurriculumValueEditable returns true.
 * @param value The new value.
 * @param task The task of the project when it reads: see TakesDecimals.
 * @return Empty when the value can be taken: a number for a number (a whole one for a whole
 *         one), a switch for a switch, a share of episodes from 1 to 100 %, at least one
 *         episode or update.
 */
std::string CurriculumEditProblem(SettingsJson const& document, std::string const& pointer, SettingsJson const& value,
    schema::TaskSchema const* task = nullptr);

/**
 * @brief The value a field of a promotion rule saves for what was typed in it.
 * @details A share of episodes is typed in percent and saved as a share: 99.9 is 0.999, not
 *          0.9990000000000001 (twelve significant digits), kept from 1 to 100 %. A window of
 *          episodes and a budget of updates are at least 1. The fields never save a 0, which
 *          would pass a stage at once.
 * @param document The curriculum document.
 * @param pointer "threshold", "window" or "updates" of the "promotion" of a stage.
 * @param typed The number typed: percent for the share of episodes of a stage promoted on its
 *        episodes, the value itself otherwise.
 * @return The value to give to CurriculumEditProblem and to the document.
 */
SettingsJson CurriculumRuleValue(SettingsJson const& document, std::string const& pointer, double typed);

/**
 * @brief How the page shows a value a stage sets, from what task.json declares for it.
 * @details The payload of a stage belongs to the environment: PPOKit never reads it. A
 *          parameter the task declares with a range ("team_size": {"type": "int", "range":
 *          [2, 3]}) and that a stage gives as two numbers is the range the environment draws
 *          from: the page shows "from 2 to 3".
 */
struct StageValueShape final
{
    /** @brief True for two numbers of a parameter the task declares with a range. */
    bool range = false;
    /** @brief What the task allows, in a few words ("The task allows 2 to 3."); empty when it declares nothing. */
    std::string allowed;
};

/**
 * @brief The shape of the value a stage sets for `name`.
 * @param task The task of the project.
 * @param name Key of the value in the payload of the stage.
 * @param value The value the stage sets.
 */
StageValueShape ShapeOfStageValue(schema::TaskSchema const& task, std::string const& name, SettingsJson const& value);

/**
 * @brief Why a training would not run a curriculum file, in plain words.
 * @details The file is read by the reader of ppokit-run and its plan checked as the engine
 *          checks it. Then, as ppokit-run would find out during the training: a stage promoted
 *          on episodes must count a flag of task.json "metrics". Last, what the page changed:
 *          a value a stage sets for a parameter of task.json "scenario" must be of its kind
 *          and within its range, and a range goes from its smallest value to its largest.
 *          What the page did not change is left to the environment, which alone reads it: a
 *          value written by hand never blocks the save of another.
 * @param file The file to check: a candidate written apart, never the file being edited.
 * @param task The task of the project.
 * @param saved The document the candidate was edited from: only the values a stage sets that
 *        differ from it are compared with the task. Null compares every value.
 * @return Empty when the file would run.
 */
std::string CurriculumFileProblem(std::filesystem::path const& file, schema::TaskSchema const& task,
    SettingsJson const* saved = nullptr);

/** @brief The task checks of CurriculumFileProblem, also applied before saving a draft. */
std::string CurriculumPlanProblem(runtime::OrchestrationPlan const& plan, schema::TaskSchema const& task,
    SettingsJson const* saved);

/** @brief What the curriculum progress saved with a training means for a Train that continues it. */
struct CurriculumResume final
{
    enum class Kind
    {
        /** @brief No progress is saved: the curriculum starts as for a first run. */
        None,
        /** @brief The progress belongs to the plan: the curriculum goes on where it stopped. */
        Continues,
        /** @brief The progress belongs to the plan and every stage is passed: nothing is left to train. */
        Completed,
        /** @brief The plan changed since: the progress no longer applies, the curriculum starts again at `stage`. */
        Changed,
    };
    Kind kind = Kind::None;
    /**
     * @brief Continues, Completed: the stage the progress is at. Changed: the stage the changed
     *        plan starts again at (RestartStage).
     */
    std::string stage;
    /** @brief Place of `stage` in the plan, from 0. */
    std::size_t index = 0;
    /** @brief Number of stages of the plan. */
    std::size_t count = 0;
    /** @brief Changed: `stage` was never trained, it was added after a last stage that is passed. */
    bool appended = false;
    /**
     * @brief Set when the progress was kept while the curriculum was switched off: the update
     *        of the last generation trained with it.
     */
    std::optional<std::uint64_t> pausedSince;
};

/**
 * @brief Compares the progress of a curriculum with the plan of the curriculum file: the one
 *        rule ppokit-run applies when it resumes and the Studio announces before a Train.
 * @details A plan that changed starts again at the stage the training had reached, when the
 *          plan still has a stage of that name; at the stage after it when that stage was the
 *          last and passed (a stage was appended to a completed curriculum); at the first
 *          stage otherwise. The stages before it are not trained again.
 * @param plan The plan ppokit-run runs now (runtime::LoadOrchestrationPlan).
 * @param curriculumState The progress (runtime::CurriculumEngine::StateJson).
 * @return Continues, Completed or Changed.
 * @throws std::exception when the progress is not a curriculum state at all.
 */
CurriculumResume ResumeOfCurriculumState(runtime::OrchestrationPlan const& plan, std::string const& curriculumState);

/**
 * @brief The same from the state published with a generation, whether the curriculum ran in
 *        it or was switched off (the progress is then the one kept since it was).
 * @param plan The plan ppokit-run would read now (runtime::LoadOrchestrationPlan).
 * @param publishedState The state of the published generation (runtime::PublishedGeneration::state).
 * @return What a Train that continues the training finds; None when the state holds no
 *         curriculum progress, or cannot be read.
 */
CurriculumResume ResumeOfCurriculum(runtime::OrchestrationPlan const& plan, std::string const& publishedState);

/**
 * @brief The same for a project: its curriculum file as it is on disk, and the generation its
 *        last training published.
 * @return None too when the project runs no curriculum, has published nothing, or when its
 *         curriculum file or its generation cannot be read (ppokit-run then says why).
 */
CurriculumResume ResumeOfCurriculum(schema::Project const& project);

/**
 * @brief Whether the arguments of a train command decide themselves what the curriculum does:
 *        nothing saved is continued (--fresh), no curriculum or another file runs
 *        (--no-curriculum, --curriculum), a changed plan is already started again
 *        (--restart-curriculum), or the plan that runs is not the one of the file
 *        (--curriculum-last-stage, --curriculum-threshold, --curriculum-hostile-zones,
 *        --curriculum-no-hostile-zones, --curriculum-objective-layout).
 * @details ResumeOfCurriculum(project) compares the file as it is: with such an option it
 *          would announce what ppokit-run does not do. The Studio then announces nothing.
 */
bool TrainChoosesCurriculum(std::vector<std::string> const& arguments);

/**
 * @brief What a Save of the curriculum answers, in one short line that is true for the stage
 *        the next Train trains: "Curriculum saved.", or "Saved. Train restarts at stage 2
 *        (trio)." when the training holds progress of the curriculum as it was. A change to a
 *        stage that is already passed adds how to train it again.
 * @param next What the next Train finds (ResumeOfCurriculum; None when Train starts from scratch).
 * @param changedStages Places, from 0, of the stages the save changed.
 */
std::string CurriculumSavedText(CurriculumResume const& next, std::vector<std::size_t> const& changedStages);

/**
 * @brief What the next Train does with a curriculum that changed: "Train restarts at stage 2
 *        (trio).", or "Train goes on at stage 3 (quartet)." when that stage was added after a
 *        completed curriculum.
 */
std::string CurriculumRestartText(CurriculumResume const& next);

/**
 * @brief The same once Train started: "The curriculum changed: stage 2 (trio) starts again with
 *        the trained agent.", or "The curriculum has a new stage: training goes on at stage 3
 *        (quartet) with the trained agent."
 */
std::string CurriculumRestartedText(CurriculumResume const& started);

/**
 * @brief What switching the curriculum on answers, from what the next Train finds of the
 *        progress kept while it was off: "Curriculum switched on: Train continues at stage 2
 *        (trio).", "Curriculum switched on. Train restarts at stage 2 (trio)." after a change,
 *        or that every stage is passed. Without progress: "Curriculum switched on: Train
 *        follows its stages."
 * @param next What the next Train finds (ResumeOfCurriculum; None when Train starts from scratch).
 */
std::string CurriculumSwitchedOnText(CurriculumResume const& next);

/** @brief What Train answers when every stage is passed: nothing starts, and how to train further. */
inline constexpr char CurriculumCompletedStatus[] =
    "Curriculum completed: nothing left to train. Change a stage or switch off \"Use a curriculum\" to train further.";

/**
 * @brief Where the curriculum stands, on one line, for the page of a run:
 *        "Stage 1 of 2: pair · 62 % success, moves on at 80 %".
 * @details The status ppokit-run publishes with each checkpoint gives the figures. Between two
 *          checkpoints the journal of the run already names the stage each update trained in:
 *          a stage reached since the last status is named at once, without figures.
 * @param published The last status, or nothing before the first checkpoint.
 * @param trainedStage Stage of the last update of the journal; empty without one.
 * @param trainedUpdate That update.
 * @param stages Names of the stages of the plan, in order.
 * @return Empty when neither says where the curriculum stands.
 */
std::string CurriculumStageLine(std::optional<CurriculumProgress> const& published, std::string const& trainedStage,
    std::uint64_t trainedUpdate, std::vector<std::string> const& stages);

} // namespace ppokit::editor
