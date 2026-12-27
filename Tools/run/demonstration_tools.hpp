// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file demonstration_tools.hpp
 * @brief `ppokit-run demonstrations`, and what `demonstrate` and `train` share with it: the files of demonstrations/.
 */
#pragma once

#include "ppokit/demonstrations/demonstrations.hpp"
#include "ppokit/schema/project.hpp"
#include "ppokit/schema/task_schema.hpp"

#include <cstdint>
#include <filesystem>
#include <iosfwd>
#include <string>
#include <vector>

namespace ppokit::tools {

/** @brief Where the lines of a recording come from, kept beside them. */
struct RecordingOrigin final
{
    /** @brief "teacher", or the role of the model that played. */
    std::string source;
    /** @brief SHA-256 of the library or of the policy that played. */
    std::string sha256;
    std::uint64_t seed = 0;
    std::uint64_t episodes = 0;
    double meanReturn = 0.0;
    /** @brief The weight of each reward channel of task.json, in its order: what the column "reward" was counted with. */
    std::vector<double> rewardWeights;
};

/** @brief `demonstrations/<name>.csv` of a project. @throws std::runtime_error when `name` is not a plain file name. */
std::filesystem::path RecordingPath(schema::Project const& project, std::string const& name);

/** @brief Refuses to write over a file that ppokit-run did not record. @throws std::runtime_error */
void RequireRecording(std::filesystem::path const& file);

/** @brief Writes the lines, and beside them `<name>.json`, which says where they come from. */
void SaveRecording(std::filesystem::path const& file, demonstrations::Recorder const& lines, schema::TaskSchema const& task,
    RecordingOrigin const& origin);

/** @brief What the files hold, for a terminal: episodes, lines, columns not read, how often each choice is shown. */
void PrintDemonstrations(std::ostream& stream, demonstrations::Demonstrations const& lines, schema::TaskSchema const& task);

/**
 * @brief `ppokit-run demonstrations --project DIR`: checks the files, or says what to write when there is none.
 * @return 0, or 1 without a file.
 */
int CheckDemonstrations(schema::Project const& project);

} // namespace ppokit::tools
