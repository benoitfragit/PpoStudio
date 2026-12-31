// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file tools/ppokit_run_tools.hpp
 * @brief The commands of ppokit-run that need no library of the project: `rewards`, `report`, `sweep`,
 *        `export`, `xray-audit`, `xray-shift` and `tune`; and what they share with the others, the copy of a project
 *        (project_copy.hpp) and the file writer.
 */
#pragma once

#include "json_files.hpp"
#include "project_copy.hpp"

#include "ppokit/eval/evaluation.hpp"
#include "ppokit/schema/project.hpp"

#include <filesystem>
#include <ostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace ppokit::tools {

/**
 * @brief Refuses a project that is not built yet: one with a CMakeLists.txt whose environment
 *        library is neither beside project.json nor among the libraries of the PPOStudio build.
 * @details Every command asks it of the project it was given, before `sweep`, `tune` and
 * `bench` copy it: the message names that folder, never a throw-away copy. A project without
 * CMakeLists.txt is not ours to explain: the library that is missing is named where it is opened.
 * @throws std::runtime_error "the project '<name>' is not built yet", followed by the lines
 *         that build it in its folder (tools::HowToBuild, those ppokit-new prints), or by
 *         where a project of an older ppokit-new is built from.
 */
void RequireBuilt(schema::Project const& project);

/** @brief Median of `values`: the mean of the two middle ones when their number is even; 0 without values. */
double Median(std::vector<double> values);

/** @brief The files a training run owns: whoever holds their writer lock holds the run of the project. */
std::vector<std::filesystem::path> TrainingOutputs(schema::Project const& project);

/** @brief ". Available: a, b", the names of `suites` for a message, or that there is none. */
std::string AvailableSuites(std::vector<eval::EvaluationSuite> const& suites);

/**
 * @brief The suites of eval/, in file-name order, read with the episode metrics of the task.
 * @throws std::runtime_error for a suite that cannot be read, or for two of one name: the report, the
 *         replay and the BEST of a suite are named after it, so they would overwrite each other.
 */
std::vector<eval::EvaluationSuite> ProjectSuites(schema::Project const& project, schema::TaskSchema const& task);

/**
 * @brief Refuses a project of which two suites declare "best": it keeps one BEST, whose files have
 *        fixed names (best_store.hpp), so one suite ranks it.
 * @throws std::runtime_error naming both suites.
 */
void RequireOneRanking(schema::Project const& project, std::vector<eval::EvaluationSuite> const& suites);

/** @brief A mistake on the command line of a tool command (exit code 2). */
class ToolUsageError final : public std::runtime_error
{
public:
    explicit ToolUsageError(std::string const& message);
};

/** @brief True when argv names a tool command (rewards, report, sweep, export, xray-audit, xray-shift, tune). */
bool IsTool(int argc, char** argv);

/** @brief Runs the tool command; its exit code. @throws ToolUsageError, std::exception. */
int RunTool(int argc, char** argv);

void PrintToolUsage(std::ostream& stream);

} // namespace ppokit::tools
