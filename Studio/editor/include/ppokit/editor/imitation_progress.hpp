// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file include/ppokit/editor/imitation_progress.hpp
 * @brief Learning by imitation, as the studio shows it: the demonstrations of a project, and its copy beside the teacher
 *        (no GUI).
 */
#pragma once

#include "ppokit/demonstrations/demonstrations.hpp"
#include "ppokit/editor/run_series.hpp"
#include "ppokit/runtime/run_log.hpp"
#include "ppokit/schema/task_schema.hpp"

#include <cstddef>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace ppokit::editor {

/** @brief The demonstrations of a project, read as the training reads them. */
struct DemonstrationSummary final
{
    std::vector<demonstrations::File> files;
    std::size_t episodes = 0;
    std::size_t decisions = 0;
    /** @brief Episodes the training keeps aside to check the copy. */
    std::size_t kept = 0;
    /** @brief Choices nobody shows ("gear, choice 2"): the agent cannot learn them. */
    std::vector<std::string> neverShown;
    /** @brief Why the files cannot be used, naming the file and the line; empty when they can, or without any. */
    std::string problem;

    bool Ready() const noexcept { return episodes != 0 && problem.empty(); }
};

/** @brief Reads the folder `demonstrations` of the project `root`; `validationEvery` is that of training.json. */
DemonstrationSummary ReadDemonstrations(std::filesystem::path const& root, schema::TaskSchema const& task,
    std::size_t validationEvery);

/** @brief Names, sizes and dates of those files: another text when one of them changed. */
std::string DemonstrationStamp(std::filesystem::path const& root);

/** @brief Whether the run copies a teacher: only imitation journals an agreement. */
bool IsImitationJournal(runtime::RunLog const& log);

/** @brief Whether the run goes on from a copy, to do better than its teacher (training.json "improve"). */
bool IsImprovementJournal(runtime::RunLog const& log);

/** @brief The score of the copy, or of the agent that improves it, on the tests that follow its training, beside that of the teacher. */
struct CopyScore final
{
    std::string suite;
    /** @brief The metric the suite ranks agents by ("level_error_cm.mean"), or the mean return. */
    std::string metric;
    bool lowerIsBetter = false;
    /** @brief The run goes on from a copy (IsImprovementJournal). */
    bool improves = false;
    /** @brief One point per campaign. */
    Series copy;
    /** @brief The best of these points. */
    double best = 0.0;
    /** @brief What the teacher gets on the same episodes; nothing when it was not played. */
    std::optional<double> teacher;

    /** @brief The best score of the copy against its teacher, in one sentence. */
    std::string Sentence() const;
};

/**
 * @brief The score of the last suite played during the run.
 * @param evaluations Folder of the suites (eval/), read for the metric that ranks.
 * @param checkpoints Folder where ppokit-run wrote teacher_<suite>.json.
 * @return Nothing before the first campaign.
 */
std::optional<CopyScore> ScoreOfCopy(runtime::RunLog const& log, std::filesystem::path const& evaluations,
    std::filesystem::path const& checkpoints);

} // namespace ppokit::editor
