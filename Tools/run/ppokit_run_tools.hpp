// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file tools/ppokit_run_tools.hpp
 * @brief The commands of ppokit-run that need no library of the project: `rewards`, `report`, `sweep`,
 *        `export`, `xray-audit`, `xray-shift` and `tune`; and the project copy and file writer they share with `bench`.
 */
#pragma once

#include "ppokit/eval/evaluation.hpp"
#include "ppokit/schema/project.hpp"

#include <filesystem>
#include <ostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace ppokit::tools {

/**
 * @brief Copies the project in `project` into the new or empty folder `target` as a
 *        throw-away project that is whole by itself: the one copy of `sweep`, `tune` and
 *        `bench`.
 * @details Left out: the project's checkpoints folder (wherever project.json puts it, whatever
 * path or link reaches it), the copy itself, links to nothing (with a note on the standard
 * output), and the folders at the top of the project that no run reads: hidden folders
 * (version control: .git, .svn, .hg; editors: .vs, .idea...) and build trees (build,
 * build-*, build_*, cmake-build-*), unless they hold a file project.json names (its
 * libraries, settings, learnerSettings, externalCurriculum). Symbolic links are copied as
 * what they point to. The copy must hold every file project.json names, and keep every file
 * a run writes inside itself (checkpoints, journal, curriculum progress), or it is refused,
 * the key of project.json named.
 * @return The copy, as loaded from `target`.
 * @throws std::runtime_error for a link that loops, a file project.json names that is reached
 *         through a link to nothing or lies in the checkpoints folder (refused before anything
 *         is copied), or a file of a run that would be written outside the copy; schema errors
 *         of project.json. The original is never written.
 */
schema::Project CopyProject(std::filesystem::path const& project, std::filesystem::path const& target);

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
