// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The pages Observations and Actions: the entries of task.json, a line each.
 * @details The window fills the model and does what was clicked: these pages open no file. An entry to add, to edit or
 * to delete comes back as a draft, which TaskDialog then asks about. The page Rewards is in reward_view.hpp.
 */
#pragma once

#include "task_header.hpp"

#include "ppokit/editor/task_edit.hpp"
#include "ppokit/schema/task_schema.hpp"

#include <optional>
#include <string>
#include <vector>

namespace ppokit::studio {

/** @brief Why nothing of the task can be changed while a program runs. */
inline constexpr char TaskLocked[] = "Stop the running program to edit this task.";

/** @brief Where the task comes from, behind "Details". */
struct TaskFacts final
{
    /** @brief The path of task.json. */
    std::string file;
    std::string environmentLibrary;
    std::string networkLibrary;
    /** @brief Whether the project has a curriculum, whose stages set the scenario parameters. */
    bool curriculum = false;
};

/** @brief What the pages of the task show. */
struct TaskModel final
{
    /** @brief The task as task.json has it; null while it does not read: the page is then its header. */
    schema::TaskSchema const* task = nullptr;
    TaskHeaderModel header;
    /** @brief Why no entry can be added, edited or deleted now; null when one can. */
    char const* blocked = nullptr;
    /** @brief Whether a program runs: the map of an action and a weight wait for its end. */
    bool locked = false;
    /** @brief "map" of each action in the order of the task ("clip"); empty for one that is not an amount. */
    std::vector<std::string> maps;
    /** @brief Whether the last change of a map can be undone. */
    bool mapUndo = false;
    TaskFacts facts;
};

/** @brief What these pages keep between two frames. */
struct TaskViewState final
{
    bool detailsShown = false;
    /** @brief The entry just saved: its row is brought into view, once. */
    std::string savedRow;
    /** @brief Where that row was drawn, on the screen. */
    std::optional<float> scrollTo;
};

/** @brief What was asked on one of these pages in a frame. */
struct TaskClick final
{
    /** @brief In the header. */
    TaskAction header = TaskAction::None;
    /** @brief The entry to add, to edit or to delete: its dialog opens. */
    std::optional<editor::TaskEdit> edit;
    /** @brief The action whose map changes, and its new map. */
    std::string mapOf;
    std::string map;
    bool undoMap = false;
    /** @brief "Open curriculum". */
    bool curriculum = false;
};

/** @brief "The agent sees": the groups of the observation, their size and what they hold. */
TaskClick DrawObservations(TaskModel const& model, TaskViewState& state);

/** @brief "The agent controls": the actions, each with its kind and, for an amount, what happens at its limits. */
TaskClick DrawActions(TaskModel const& model, TaskViewState& state);

// The parts the three pages share.

/** @brief Width of the names of the entries, in pixels: the same on the three pages. */
float TaskNameWidth();

/** @brief Opens the list of the entries: a line each, with room for its controls. Closed by EndTaskEntries. */
bool BeginTaskEntries(char const* id, int columns);
void EndTaskEntries();

/** @brief Starts the line of an entry with its name. @param help Tooltip of the name; empty for none. */
void TaskEntryName(std::string const& name, std::string const& help = {});

/** @brief The button that adds an entry, at the right end of the title of the card. */
void DrawTaskAdd(TaskModel const& model, editor::TaskSection section, std::optional<editor::TaskEdit>& edit);

/** @brief The column of the controls, the last of each list. */
void SetupTaskControls();
/** @brief The pencil and the bin of an entry. @param last It is the only one: a task keeps one of each. */
void DrawTaskControls(TaskModel const& model, TaskViewState& state, editor::TaskSection section, std::string const& name, bool last,
    std::optional<editor::TaskEdit>& edit);

/** @brief Brings the line of the entry just saved into view; called from the page, after its column. */
void ShowSavedEntry(TaskViewState& state);

} // namespace ppokit::studio
