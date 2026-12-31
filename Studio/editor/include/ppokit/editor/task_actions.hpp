// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file include/ppokit/editor/task_actions.hpp
 * @brief The kind of an action of task.json, as the studio changes it (no GUI).
 * @details An action group is continuous (Gaussian head), on/off (Bernoulli head) or one
 * choice among several (categorical head). Changing the kind rewrites the group in task.json:
 * its "head", and the keys only the former kind accepted. The result is checked by the
 * parser of ppokit-run itself (schema::ParseTaskSchema), so the studio never saves a task
 * that training would refuse.
 *
 * The kind of an action is part of the task contract. After a change:
 *  - the checkpoints saved for the former kind no longer fit (their artifact identity names
 *    the task shapes): ppokit-run refuses to load them, with a message;
 *  - the environment library was built with the former task.json and ppokit-run refuses to
 *    start with it (VerifyTaskContract) until it is rebuilt and reads the action as its new kind;
 *  - the actor needs a head node of the new kind (the network editor says which one is missing).
 */
#pragma once

#include "ppokit/schema/project.hpp"
#include "ppokit/schema/task_schema.hpp"

#include <cstddef>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace ppokit::editor {

/** @brief The kind chosen for an action group. */
struct ActionKind final
{
    schema::ActionHead head = schema::ActionHead::Gaussian;
    /** @brief Choices of each component of a categorical action (at least 2); unused by the other kinds. */
    std::size_t categories = 2;
};

/** @brief "continuous", "on/off" or "choice": the kind in the words of the studio. */
char const* ActionKindLabel(schema::ActionHead head) noexcept;

/** @brief The kind `group` has now. */
ActionKind ActionKindOf(schema::ActionGroup const& group) noexcept;

/**
 * @brief The text of task.json with the kind of one action group changed.
 * @param taskText Current text of task.json.
 * @param source File name quoted in error messages.
 * @param group Name of the action group.
 * @param kind The kind it takes.
 * @details Keys that only the former kind accepts are removed ("bounds" and "map" of a
 * continuous action, "on_zero" of an on/off one, "categories" and "mask" of a choice). A
 * group that becomes continuous without bounds gets the convention of every project,
 * [-1, 1] clipped; one that becomes a choice gets `kind.categories`. Names, size and "active"
 * conditions are kept. The text is returned unchanged when the group already has this kind.
 * @throws std::runtime_error when the group does not exist, or naming what the task parser
 *         refuses in the result (e.g. fewer than 2 categories).
 */
std::string WithActionKind(std::string const& taskText, std::string const& source, std::string const& group,
    ActionKind const& kind);

/**
 * @brief Changes the kind of an action group in the task.json of `project` (atomically).
 * @param expectedTask Optional task snapshot to check before replacing the file.
 * @throws std::runtime_error as WithActionKind, or when the file cannot be read or written;
 *         the file is then unchanged.
 */
void SaveActionKind(schema::Project const& project, std::string const& group, ActionKind const& kind,
    std::string const* expectedTask = nullptr);

/** @brief "map" of a continuous action group of task.json, "clip" when absent. */
std::string ActionMapOf(std::string_view taskText, std::string const& group);

/**
 * @brief The text of task.json with the "map" of continuous action groups changed, checked by the parser of
 * ppokit-run.
 * @param taskText Current text of task.json.
 * @param source File name quoted in error messages.
 * @param groups Names of continuous groups.
 * @param map "clip", "tanh" or "none".
 * @return The text unchanged when every group already has this map.
 * @throws std::runtime_error for an unknown or not continuous group, or naming what the task parser refuses.
 */
std::string WithActionMap(std::string const& taskText, std::string const& source, std::vector<std::string> const& groups,
    std::string const& map);

/**
 * @brief Changes the "map" of continuous action groups in the task.json of `project` (atomically).
 * @param expectedTask Optional task snapshot to check before replacing the file.
 * @return The text the file held, to put it back.
 * @throws std::runtime_error as WithActionMap; the file is then unchanged.
 */
std::string SaveActionMap(schema::Project const& project, std::vector<std::string> const& groups, std::string const& map,
    std::string const* expectedTask = nullptr);

/**
 * @brief Puts `before` back in task.json, when the file still holds what `SaveActionMap` wrote over it.
 * @return False, without writing, when the file was changed since.
 */
bool UndoTaskChange(schema::Project const& project, std::string const& before, std::string const& after);

/**
 * @brief The saved models of `project` that a change of its task contract makes unusable:
 *        its latest training checkpoint and policy, and the files of its BEST.
 * @return The files that exist, for the confirmation shown before the change.
 */
std::vector<std::filesystem::path> ModelsBoundToTask(schema::Project const& project);

} // namespace ppokit::editor
