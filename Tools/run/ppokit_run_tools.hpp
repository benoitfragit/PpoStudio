// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file tools/ppokit_run_tools.hpp
 * @brief The commands of ppokit-run that need no library of the project: `rewards`, `report`, `sweep`,
 *        `export`, `xray-audit`, `xray-shift` and `tune`; and what they share with the others, the copy of a project
 *        (project_copy.hpp) and the file writer.
 */
#pragma once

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

/**
 * @brief Writes `text` into `path` atomically (artifacts::WriteFileAtomically): a reader finds the
 *        former file or the new one, whole, flushed to disk; a file named like its backup is the
 *        user's and is left alone.
 * @param path File to write; its folder is created.
 * @param text Its whole content, written byte for byte.
 * @param what What the file is, in the messages.
 * @throws artifacts::ArtifactWriteError when the file cannot be written or replaced.
 */
void WriteText(std::filesystem::path const& path, std::string const& text, char const* what);

/** @brief Median of `values`: the mean of the two middle ones when their number is even; 0 without values. */
double Median(std::vector<double> values);

/** @brief The files a training run owns: whoever holds their writer lock holds the run of the project. */
std::vector<std::filesystem::path> TrainingOutputs(schema::Project const& project);

/** @brief ". Available: a, b", the names of `suites` for a message, or that there is none. */
std::string AvailableSuites(std::vector<eval::EvaluationSuite> const& suites);

/**
 * @brief Refuses a suite that has the name of a former one: the report, the replay and the BEST
 *        of a suite are named after it, so two would overwrite each other.
 * @param files The files of eval/, in the order they are read.
 * @param suites The suites read so far, that of files[i] at i; the last one is checked.
 * @throws std::runtime_error naming both files.
 */
void RequireNewSuiteName(std::vector<std::filesystem::path> const& files, std::vector<eval::EvaluationSuite> const& suites);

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
