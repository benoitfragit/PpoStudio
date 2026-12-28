// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file PPOKit/engine/ppokit/compute/project_task.hpp
 * @brief The two sides of a project whose observation is computed: what the game writes, and what the networks read.
 * @details Without "compute" in project.json both are task.json. With it, the groups that compute.json computes take
 *          their place in the observation, and its identity enters SemanticHash: a model learned on one side is
 *          refused on the other.
 */
#pragma once

#include "ppokit/schema/compute_schema.hpp"
#include "ppokit/schema/project.hpp"
#include "ppokit/schema/task_schema.hpp"

#include <filesystem>
#include <optional>
#include <string>

namespace ppokit::compute {

struct ProjectTask final
{
    /** @brief task.json: the sizes and the contract of the environment library. */
    schema::TaskSchema native;
    /** @brief What the networks read, and what a model is learned for. */
    schema::TaskSchema effective;
    /** @brief compute.json; nothing when the game writes the whole observation. */
    std::optional<schema::ComputeSchema> compute;

    /** @brief The game does not receive the actions as they are decided. */
    bool ChangesActions() const noexcept { return compute && !compute->actions.commands.empty(); }
};

/**
 * @brief The task the networks read: that of task.json with the groups of `compute`, read again, so that masks and
 *        activities find their new places by name. The same task when nothing is computed and the order is kept.
 * @param text task.json. @param source What to call it in the messages.
 * @throws schema::SchemaError.
 */
schema::TaskSchema EffectiveTask(std::string const& text, std::string const& source, schema::ComputeSchema const& compute);

/** @brief Reads task.json, and compute.json when project.json names it. @throws schema::SchemaError. */
ProjectTask LoadProjectTask(schema::Project const& project);

/**
 * @brief The same for a program that is given a folder, not a manifest: the network library.
 * @details It reads "compute" alone in project.json. A folder without a readable project.json has no computation;
 *          the contract its caller checks then tells the difference.
 */
schema::TaskSchema LoadEffectiveTask(std::filesystem::path const& folder);

} // namespace ppokit::compute
