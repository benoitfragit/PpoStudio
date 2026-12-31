// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief A task written from nothing: what the agent sees, what earns points and what it can do.
 * @details The pages of the task change one entry of a task.json that exists (task_edit.hpp). A new project has none yet:
 * its draft holds the entries typed so far, complete or not, and becomes a task.json once they all are.
 */
#pragma once

#include "ppokit/editor/task_edit.hpp"
#include "ppokit/schema/task_schema.hpp"

#include <cstddef>
#include <string>
#include <vector>

namespace ppokit::editor {

/** @brief One thing the agent sees: a name, and one name per number ("ship": x, y, angle). */
struct DraftObservation final
{
    std::string name;
    std::vector<std::string> values;
};

/** @brief One reason to give or to take points; the weight multiplies what the game gives. */
struct DraftReward final
{
    std::string name;
    double weight = 1.0;
};

/** @brief One decision of the agent. */
struct DraftAction final
{
    std::string name;
    /** @brief Gaussian: one amount from -1 to 1 per value; Bernoulli: one switch per value; Categorical: one of `choices`. */
    schema::ActionHead head = schema::ActionHead::Gaussian;
    /** @brief Name of each amount or switch; a choice has the name of its action. */
    std::vector<std::string> values;
    std::size_t choices = 3;
};

struct TaskDraft final
{
    std::vector<DraftObservation> observations;
    std::vector<DraftReward> rewards;
    std::vector<DraftAction> actions;
};

/** @brief The names of a list as it is typed: "x, y angle" holds three. */
std::vector<std::string> NamesIn(std::string const& typed);

/**
 * @brief What keeps an entry of the draft from being written, as a short instruction ("Give it a name.").
 * @return Empty when nothing does.
 */
std::string EntryProblem(TaskDraft const& draft, TaskSection section, std::size_t row);

/**
 * @brief The task.json of the draft, for the project named `project`.
 * @details A value whose name two observations share takes the name of its observation too: "ship" and "target" that both have x
 *          give ship_x and target_x; so do the actions. The task also declares the metric "success", whether an episode
 *          was won, which the evaluation counts.
 * @throws std::runtime_error with the first problem of the draft, or when it misses an observation, a reward or an action.
 */
std::string DraftTaskText(TaskDraft const& draft, std::string const& project);

} // namespace ppokit::editor
