// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief What the two programs that train know of the files of a run: ppokit-run, and the agent inside a program that
 *        keeps its own loop (ppokit/host/agent.hpp).
 * @details The rules are written once, here: each program then keeps the other out while it trains, and continues or
 * archives the runs of the other as its own.
 */
#pragma once

#include "ppokit/eval/evaluation.hpp"
#include "ppokit/runtime/writer_lock.hpp"
#include "ppokit/schema/project.hpp"
#include "ppokit/schema/task_schema.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <vector>

namespace ppokit::runtime {

/** @brief The files a training run owns: whoever holds their writer lock holds the run of the project. */
std::vector<std::filesystem::path> TrainingOutputs(schema::Project const& project);

/**
 * @brief Takes the writer lock of the run: at once, or once an eval or a play has finished the interrupted save it holds it for.
 * @throws What WriterLock throws: WriterLockHeld when another training holds it.
 */
WriterLock HoldTraining(schema::Project const& project);

/**
 * @brief The suites of eval/, in file-name order, read with the episode metrics of the task.
 * @throws std::runtime_error for a suite that cannot be read, or for two of one name: the report, the
 *         replay and the BEST of a suite are named after it, so they would overwrite each other.
 */
std::vector<eval::EvaluationSuite> ProjectSuites(schema::Project const& project, schema::TaskSchema const& task);

/**
 * @brief The files of a training run, for ArchiveRun: its checkpoint, policy, journal, environment states, history and
 *        opponents, and the BEST of each suite with its generations.
 * @param suites Those of the project (ProjectSuites).
 */
std::vector<std::filesystem::path> RunFiles(schema::Project const& project, std::vector<eval::EvaluationSuite> const& suites);

/**
 * @brief The reward weights in force at update `updates` of an earlier journal of this run, for a checkpoint saved
 *        without its generation.
 * @return Nothing without a journal, or when it has another number of channels.
 */
std::vector<double> WeightsInForce(std::filesystem::path const& journal, std::uint64_t updates, std::size_t channels);

} // namespace ppokit::runtime
