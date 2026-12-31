// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Writes a new project, for ppokit-new and the start page of the studio: one from a
 *        template, which already trains ("From a template"), or one around a task of one's
 *        own, whose game is still to write ("New project"). Both have every file of a project:
 *        project.json, task.json, network.json, training.json, eval/, components/, task.hpp,
 *        environment.cpp, CMakeLists.txt, README.md.
 */
#pragma once

#include <filesystem>
#include <string>
#include <vector>

namespace ppokit::tools {

/** @brief Name of the template `ppokit-new <name>` writes without --template. */
inline constexpr char DefaultProjectTemplate[] = "reach";

/** @brief One starting project of ppokit-new and of the studio's "From a template". */
struct ProjectTemplate final
{
    /** @brief Name given to --template, e.g. "team". */
    std::string name;
    /** @brief Short title of its card in the studio, e.g. "Team". */
    std::string title;
    /** @brief What it teaches, in a few words, e.g. "MAPPO: teamwork". */
    std::string teaches;
    /** @brief One sentence on the task and on what to watch. */
    std::string summary;
    /** @brief Whether the project has a curriculum.json that --curriculum can switch on. */
    bool hasCurriculum = false;
    /** @brief Whether the project has a world and a Visualiseur: it can be watched in ppokit-viewer. */
    bool watchable = false;
    /**
     * @brief Updates the Train command of its project.json asks for (`--updates`), which the
     *        line to type gives too; 0: none, ppokit-run trains its default number.
     */
    unsigned updates = 0;
    /** @brief Updates between two snapshots of the learning history (`--history-every`), in both; 0: no history. */
    unsigned historyEvery = 0;
    /** @brief Name of its validation suite for project `name`, e.g. "lander_validation"; empty when it has none. */
    std::string ValidationSuite(std::string const& project) const;
    /**
     * @brief The line that trains project `project` of this template from its folder: the one
     *        ppokit-new prints and the project's README.md gives, with the updates and the
     *        history the studio's Train uses (project.json).
     * @param curriculum Whether the project was created with its curriculum switched on: the
     *        training then ends with the last stage (`--until-curriculum`), not at the first
     *        pass of the validation suite, which an easy stage already gives.
     */
    std::string TrainCommand(std::string const& project, bool curriculum) const;
};

/** @brief The templates, the default one first. */
std::vector<ProjectTemplate> const& ProjectTemplates();

/** @brief The template named `name`, or null. */
ProjectTemplate const* FindProjectTemplate(std::string const& name) noexcept;

/** @brief Lowercase letters, digits and '_', starting with a letter. */
bool ValidProjectName(std::string const& name) noexcept;

/** @brief True for "ppokit": the C++ of that project would have a class of the library, PpokitEnvironment. */
bool ReservedProjectName(std::string const& name) noexcept;

/**
 * @brief The valid project name closest to what someone typed: "My Game" -> "my_game".
 * @details Letters become lowercase; spaces, '-' and '.' become '_'; any other character is
 * left out, as are digits and '_' before the first letter and '_' at the end. A valid name is
 * returned as it is.
 * @return The name, valid (ValidProjectName); empty when `typed` has no letter of a to z.
 */
std::string ProjectNameFrom(std::string const& typed);

/**
 * @brief Whether WriteNewProject would refuse `into`/`name` because that folder already
 *        exists and is not empty.
 */
bool ProjectFolderTaken(std::string const& name, std::filesystem::path const& into);

/** @brief "my_task" -> "MyTask", the C++ class name of the task. */
std::string ProjectTypeName(std::string const& name);

/**
 * @brief Writes `into`/`name`/ and returns that folder.
 * @param enableCurriculum True: Train follows the stages of the generated curriculum.json.
 *        False (the default): Train runs standard training; curriculum.json is still
 *        written as a starting point and project.json keeps it switched off
 *        ("curriculumEnabled": false) until the user switches it on.
 * @throws std::invalid_argument for an invalid name; std::runtime_error when the folder
 *         exists and is not empty (nothing is written then) or a file cannot be written
 *         whole (what was written is removed).
 */
std::filesystem::path WriteNewProject(std::string const& name, std::filesystem::path const& into,
    bool enableCurriculum = false);

/**
 * @brief Writes `into`/`name`/ from the template named `projectTemplate`, and returns that folder.
 * @details The default template gives exactly what the three-argument function writes.
 * @param enableCurriculum As above; only for a template that has a curriculum.
 * @throws std::invalid_argument for an invalid name, an unknown template (the message lists
 *         them) or a curriculum asked of a template without one; std::runtime_error when the
 *         folder exists and is not empty (nothing is written then) or a file cannot be written
 *         whole (what was written is removed).
 */
std::filesystem::path WriteNewProject(std::string const& name, std::filesystem::path const& into,
    bool enableCurriculum, std::string const& projectTemplate);

/**
 * @brief Writes `into`/`name`/ around a task of one's own, and returns that folder: a project that builds and
 *        trains, whose game is still to write.
 * @details task.json is `task`, byte for byte. The rest follows from it: a network with one input per observation
 * group and one head per kind of action, a training.json, an evaluation suite, and three C++ files where only the
 * game is missing: environment.cpp (the adapter ppokit-run loads), task.hpp and task.cpp, with one line to fill in
 * per value the agent sees, per action and per reward.
 * @param task Text of the task.json (schema "ppokit.task/1"): one agent, observations whose values have names, and
 *        the metric "success" alone.
 * @throws std::invalid_argument for an invalid name or a task with more than that; schema::SchemaError
 *         when `task` is not a task; std::runtime_error when the folder exists and is not empty (nothing is written
 *         then) or a file cannot be written whole (what was written is removed).
 */
std::filesystem::path WriteTaskProject(std::string const& name, std::filesystem::path const& into, std::string const& task);

} // namespace ppokit::tools
