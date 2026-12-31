// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The header of the pages Observations, Actions and Rewards, and the check of the environment it starts.
 */
#pragma once

#include "ppokit/editor/environment_check.hpp"

namespace ppokit::studio {

/** @brief A few games played at random, on demand: whether they can be, are, and what they showed. */
struct EnvironmentCheckModel final
{
    /** @brief False for a project with a program of its own: only ppokit-run plays the game at random. */
    bool offered = false;
    bool running = false;
    /** @brief Why it cannot start, the tooltip of its dimmed button; null when it can. */
    char const* refusal = nullptr;
    /** @brief What the last one found; null before. */
    editor::EnvironmentReport const* report = nullptr;
};

/** @brief What the header of these pages offers. */
struct TaskHeaderModel final
{
    EnvironmentCheckModel check;
    /** @brief Whether the menu offers a first curriculum, and why it cannot be made now; null when it can. */
    bool addsCurriculum = false;
    char const* curriculumRefusal = nullptr;
};

enum class TaskAction { None, OpenFile, AddCurriculum, Check, Stop };

/** @brief The header of one of these pages. @param purpose What the page is for, behind its "?". */
TaskAction DrawTaskHeader(char const* title, char const* purpose, TaskHeaderModel const& model);

/**
 * @brief The dialog of the check, from the click on its button to Close; the state of the Train button never changes with it.
 * @param asked True opens it: the check was just started.
 * @return Check to play again, Stop to end the games.
 */
TaskAction DrawEnvironmentCheck(EnvironmentCheckModel const& check, bool asked);

} // namespace ppokit::studio
