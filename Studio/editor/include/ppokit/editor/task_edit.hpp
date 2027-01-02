// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#pragma once
/**
 * @file
 * @brief An independent draft of one entry of the task: an observation, an action or a reward. No references into the open project.
 */
#include "ppokit/editor/file_texts.hpp"
#include "ppokit/editor/task_actions.hpp"

#include <cstddef>
#include <optional>
#include <string>
#include <vector>

namespace ppokit::editor {

enum class TaskSection { Observation, Action, Reward };

struct TaskEdit final
{
    TaskSection section = TaskSection::Observation;
    std::string original; // Empty for an addition.
    std::string name;
    bool remove = false;
    /** Named fields or action components. An unnamed observation has a count instead. */
    std::vector<std::string> names;
    /** Original names of surviving rows, in order. New rows are appended after them. */
    std::vector<std::string> originalNames;
    void RemoveName(std::size_t row);
    bool isSet = false;
    /** Explicit selection for a named set. Otherwise keep its mask, or use the last field for a new set. */
    std::optional<std::size_t> presenceField;
    /** Absent keeps the original settings, including any per-feature configuration. */
    std::optional<bool> runningNormalization;
    std::size_t capacity = 1;
    std::size_t features = 1;
    ActionKind kind;
    double lower = -1.0;
    double upper = 1.0;
    std::string label;
    double weight = 1.0;
    bool weightEdited = false; // Entering 1 explicitly overrides a weight supplied by the game.
};

/** @brief Empty name for a new entry with unused names, otherwise copy the values the schema read. */
TaskEdit EditTaskEntry(schema::TaskSchema const& task, TaskSection section, std::string const& name = {});

/** @brief A field or component name that is free both in the project and in the current draft. */
std::string UnusedTaskField(schema::TaskSchema const& task, TaskEdit const& edit);

/** @brief Per-field arrays bind normalization to positions, unlike shared scalar settings. */
bool HasPerFieldNormalization(std::string const& text, std::string const& group);

/** @brief State of the team observation switch. Absent for action masks and custom settings. */
std::optional<bool> TeamRunningNormalization(schema::TaskSchema const& task, std::string const& text,
    std::string const& group);

/** @brief A different manifest can redirect the task, runner or pending weight file. */
void CheckTaskProject(schema::Project const& project, FileTexts const& expected);

/** @brief Only a declared native environment uses generated C++ names. */
bool TaskUsesCppLayout(schema::Project const& project);

/** @brief For a changed draft, labels and weights alone leave the contract intact. */
bool ChangesTaskContract(TaskEdit const& edit) noexcept;

/** @brief Validated candidate in the original order, or the exact input bytes if nothing changed. */
std::string WithTaskEdit(std::string const& text, TaskEdit const& edit, bool cppLayout = true);

/** @brief Save only if the task still matches the snapshot taken when editing began. Throws on failure. */
void SaveTaskEdit(schema::Project const& project, std::string const& before, TaskEdit const& edit);

} // namespace ppokit::editor
