// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file include/ppokit/editor/run_report.hpp
 * @brief A training run explained in one self-contained HTML page (`ppokit-run report`).
 * @details The page is made only from a parsed run journal: header (task, duration,
 * updates, steps, episodes), the verdict of the health cards and learning questions
 * (run_health.hpp), inline SVG curves of the return, the PPO statistics and each reward
 * channel with their help texts (ppo_help.hpp), where the time goes (the `timing` block),
 * and the evaluations and curriculum stages. No script, no external style sheet, font or
 * image: the file can be mailed or attached as it is. The page depends on nothing but the
 * journal and the options (no clock), so the same journal always gives the same bytes.
 * No GUI: the command writes the page, the tests check it.
 */
#pragma once

#include "ppokit/runtime/run_log.hpp"

#include <cstddef>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace ppokit::editor {

/** @brief Most points drawn per curve; longer series are reduced deterministically. */
inline constexpr std::size_t ReportMaxPoints = 600;

/** @brief What the journal does not say about the run. */
struct RunComparison;

struct RunReportOptions final
{
    /** @brief Project name (project.json "name"); empty to title the page with the task. */
    std::string projectName;
    /** @brief Most points per curve (at least 4). */
    std::size_t maxPoints = ReportMaxPoints;
    RunComparison const* comparison = nullptr;
    std::string xray;
    /**
     * @brief The run no longer trains: its verdict then says first a test it ended short of
     *        (SummariseEndedRun), as Progress does in the Studio. False while it trains: a test
     *        not passed yet is not a verdict.
     */
    bool ended = false;
    /** @brief The run passed the last stage of its curriculum: a goal it missed does not advise to train longer. */
    bool curriculumCompleted = false;
};

/** @brief The PPOStudio version this library was built as ("0.2.1"). */
char const* PpoStudioVersion() noexcept;

/**
 * @brief Escapes text for HTML content and attribute values (& < > " ').
 * @param text UTF-8 text.
 * @return The text with the five special characters replaced by entities.
 */
std::string EscapeHtml(std::string_view text);

/**
 * @brief Indices of the points of a curve kept for drawing.
 * @details Each of maxPoints / 2 consecutive buckets keeps its smallest and largest finite
 * value (in index order), so that spikes survive; a bucket without a finite value keeps its
 * first point (a gap). The first and last points are always kept. Series no longer than
 * `maxPoints` are kept whole.
 * @param values The y values of the curve (NaN for a gap).
 * @param maxPoints Most indices to return (raised to 4 when lower).
 * @return Strictly increasing indices into `values`.
 */
std::vector<std::size_t> DownsampleIndices(std::vector<double> const& values, std::size_t maxPoints);

/**
 * @brief Writes the report of a run.
 * @param log A parsed run journal (runtime::LoadRunLog).
 * @param options Project name and curve resolution.
 * @return A complete HTML document (UTF-8), identical for identical arguments.
 */
std::string RunReportHtml(runtime::RunLog const& log, RunReportOptions const& options = {});

/** @brief Name of the report beside its journal, unless the user asks for another file. */
inline constexpr char RunReportFile[] = "report.html";

/**
 * @brief Writes RunReportHtml into `path`, atomically: a report being read is never half written.
 * @throws std::runtime_error when the file cannot be written.
 */
void WriteRunReport(std::filesystem::path const& path, runtime::RunLog const& log,
    RunReportOptions const& options = {});

} // namespace ppokit::editor
