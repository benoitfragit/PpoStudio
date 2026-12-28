// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file PPOKit/engine/ppokit/compute/computed_environment.hpp
 * @brief The environment of a project whose observation is computed from the signals of its game.
 */
#pragma once

#include "ppokit/compute/input_comparison.hpp"
#include "ppokit/compute/project_task.hpp"
#include "ppokit/environment/environment_library.hpp"

#include <filesystem>
#include <memory>

namespace ppokit::compute {

/**
 * @brief Opens the environment `file` of `project`; its environments give the effective observation.
 * @param comparison Receives every state of the environments, for `transfer --same-inputs`; null: none.
 * @throws std::runtime_error when the library does not describe the signals the computation reads.
 */
std::shared_ptr<environment::EnvironmentLibrary const> OpenEnvironment(schema::Project const& project, ProjectTask const& task,
    std::filesystem::path const& file, std::shared_ptr<InputComparison> comparison = nullptr);

} // namespace ppokit::compute
