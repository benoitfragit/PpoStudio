// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Tools/run/project_copy.hpp
 * @brief The one copy of a project: that of `sweep`, `tune`, `bench` and `check`, and the one sent to another computer.
 * @details A project may read folders beside its own, its companions: `"companions": ["../Pilot"]`
 * in project.json, or without that key what its JSON files name with "../" (schema/project.hpp).
 * The copy then holds them side by side as the original does, under their own names, so that
 * the same relative paths lead from one copied folder to the other and never to the original:
 * @verbatim
 *   without companions      with companions
 *   target/project.json     target/Game/project.json
 *                           target/Pilot/...
 * @endverbatim
 */
#pragma once

#include "ppokit/schema/project.hpp"

#include <filesystem>
#include <string>
#include <vector>

namespace ppokit::tools {

/** @brief A project copied with its companions into one folder, which needs nothing outside it. */
struct PackedProject final
{
    /** @brief The folder that holds everything. */
    std::filesystem::path folder;
    /** @brief The project in `folder`: "." when it has no companion, else the name of its own folder. */
    std::filesystem::path project;
    /** @brief The copied project, loaded; its root is `folder / project`. */
    schema::Project loaded;
    /** @brief What to tell the user of the copy, whole lines: companions found without being declared, files missing. */
    std::string notes;
};

/**
 * @brief Copies the project in `project` into the new or empty folder `target` as a
 *        throw-away project that is whole by itself.
 * @details Left out: the project's checkpoints folder (wherever project.json puts it, whatever
 * path or link reaches it), the copy itself, links to nothing (with a note on the standard
 * output), and the folders at the top of the project that no run reads: hidden folders
 * (version control: .git, .svn, .hg; editors: .vs, .idea...) and build trees (build,
 * build-*, build_*, cmake-build-*), unless they hold a file project.json names (its
 * libraries, settings, learnerSettings, externalCurriculum). Symbolic links are copied as
 * what they point to. The copy must hold every file project.json names, and keep every file
 * a run writes inside itself (checkpoints, journal, curriculum progress), or it is refused,
 * the key of project.json named.
 *
 * The companions, and the companions of the companions, are copied the same way; of their
 * checkpoints and build trees only what is named: the policy of a companion that is a project,
 * and what a JSON file of the project or of a companion names there.
 * @return The copy. `project` may itself be a copy: its companions are the ones beside it.
 * @throws std::runtime_error for a link that loops, a file project.json names that is reached
 *         through a link to nothing or lies in the checkpoints folder, a JSON file that reads
 *         further than the folders beside the project, a companion that does not exist (all
 *         refused before anything is copied), or a file of a run that would be written outside
 *         the copy; schema errors of project.json. The original is never written.
 */
PackedProject CopyProject(std::filesystem::path const& project, std::filesystem::path const& target);

/**
 * @brief CopyProject, for a folder that another computer receives: also refuses a JSON file that
 *        names an existing file of this computer by its absolute path, which would not be there.
 * @details The copy also holds the libraries of project.json that are found elsewhere, such as those of a build
 *          (component::KnownNativeModules). One that is not found is no error: another computer may need its own.
 *          What MayBeSecret is left out, with a note.
 */
PackedProject PackProject(std::filesystem::path const& project, std::filesystem::path const& folder);

/**
 * @brief The folder of the project in a copy CopyProject made of `project`: `copy` itself, or
 *        the folder of the project's name in it when it was copied with companions.
 */
std::filesystem::path ProjectIn(std::filesystem::path const& copy, std::filesystem::path const& project);

/** @brief Whether a part of this path has a name that passwords, keys or a history usually have: .env, .git, id_rsa, server.pem... */
bool MayBeSecret(std::filesystem::path const& relative);

/** @brief True when `path` is `folder` or lies below it, links resolved. */
bool Within(std::filesystem::path const& path, std::filesystem::path const& folder);

/** @brief A file project.json names that the runs of a copy read, and the key that names it. */
struct NamedFile final
{
    std::string key;
    /** @brief The file, relative to the project and lexically normal. */
    std::filesystem::path path;
};

/**
 * @brief The files of the project that project.json names and its runs read: the environment
 *        and network libraries (each file schema::LocalLibraryFiles tries), the program's
 *        settings, the native learner's settings and the curriculum.
 * @details A path that climbs out of the project is left out: it belongs to a companion. The
 * program itself is not listed: the runs of sweep, tune and bench train with ppokit-run, never
 * with it.
 */
std::vector<NamedFile> FilesNamedBy(schema::Project const& project);

} // namespace ppokit::tools
