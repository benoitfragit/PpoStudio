// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file include/ppokit/editor/timeline_document.hpp
 * @brief The training time machine as the Studio reads it: the snapshots a run kept of its
 *        policy (`checkpoints/history/`, read as the trainer reads it) and what `ppokit-run
 *        timeline` made of them for each suite (`checkpoints/timeline/<suite>/timeline.json`).
 * @details A pure reader: it writes nothing and starts nothing. A project without history or
 * without timeline is not an error (the document is then empty); a file that is there but
 * does not read as its schema says is reported in plain words, and the rest is still read.
 * No GUI: the Studio draws the document, the tests check it.
 *
 * @code
 * editor::TimelineDocument const document = editor::ReadTimelineDocument(project.Checkpoints());
 * if (editor::Timeline const* timeline = editor::FindTimeline(document, "validation"))
 * {
 *     std::string const sentence = editor::DescribeClick(*timeline);   // "It clicked at update 50: ..."
 * }
 * @endcode
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace ppokit::editor {

/** @brief One snapshot of the policy, played on a suite. */
struct TimelineSnapshot final
{
    /** @brief Update of the training the policy was saved at (0: before any learning). */
    std::uint64_t update = 0;
    /** @brief Mean return over the whole suite: the score of the strip. */
    double meanReturn = 0.0;
    /** @brief Mean length of the episodes of the suite, in steps. */
    double meanLength = 0.0;
    /** @brief Whether the snapshot passes the conditions of the suite. */
    bool passed = false;
    /** @brief Replay of its first episodes; empty when the task has no world to replay. */
    std::filesystem::path replay;
    /** @brief SHA-256 of its policy file, in hexadecimal. */
    std::string policySha256;
};

/** @brief The timeline of one suite: its snapshots in update order. */
struct Timeline final
{
    /** @brief Name of the evaluation suite, also the name of its folder. */
    std::string suite;
    /** @brief Episodes recorded in each replay, from the first of the campaign. */
    std::uint64_t recordedEpisodes = 0;
    /** @brief Identity of the suite played (eval::SuiteSha256); nothing when the file does not say. */
    std::optional<std::string> suiteSha256;
    /** @brief Contract of the task played (task.json "contract"); nothing when the file does not say. */
    std::optional<std::string> taskContract;
    std::vector<TimelineSnapshot> snapshots;
};

/** @brief The learning history of a run, as runtime::ReadHistory gives it. */
struct HistorySummary final
{
    /** @brief Updates between two snapshots (0 when no index says). */
    std::uint64_t every = 0;
    /** @brief Updates of the snapshots kept, strictly increasing. */
    std::vector<std::uint64_t> updates;
    /** @brief SHA-256 of each snapshot's policy file, in hexadecimal, in the order of `updates`. */
    std::vector<std::string> policySha256;
};

/**
 * @brief What a timeline built now would be built from: what CheckTimeline compares a
 *        timeline with. What is not known is not compared.
 */
struct TimelineSources final
{
    /** @brief Identity of each suite of the project as ppokit-run would play it (eval::SuiteSha256), by name. */
    std::map<std::string, std::string> suiteSha256;
    /** @brief Contract of the project's task; nothing when task.json is not read. */
    std::optional<std::string> taskContract;

    bool operator==(TimelineSources const& other) const
    {
        return suiteSha256 == other.suiteSha256 && taskContract == other.taskContract;
    }
    bool operator!=(TimelineSources const& other) const { return !(*this == other); }
};

/** @brief Whether a timeline still shows the project, and if not, the first reason found. */
enum class TimelineStaleness : std::uint8_t
{
    /** @brief Built from the snapshots, the suite and the task the project has now. */
    Current,
    /** @brief The history keeps other updates (the training went on, or was thinned). */
    HistoryChanged,
    /** @brief A snapshot of the same update holds another policy (a run resumed before it kept it again). */
    PolicyChanged,
    /** @brief The suite was edited since (seeds, episodes, gates...): scores and pass marks are the former suite's. */
    SuiteChanged,
    /** @brief The task contract changed since. */
    TaskChanged,
    /** @brief The file does not say which suite or task it played: it cannot be checked. */
    Unverifiable,
};

/** @brief Everything the time machine of a project has on disk. */
struct TimelineDocument final
{
    /** @brief The snapshots kept by the training; none when the project has no history. */
    HistorySummary history;
    /** @brief The timelines built, by suite name. */
    std::vector<Timeline> timelines;
    /** @brief One sentence per file that is there but does not read: which file, and why. */
    std::vector<std::string> problems;

    /** @brief True when the training kept at least one snapshot. */
    bool HasHistory() const noexcept { return !history.updates.empty(); }
};

/** @brief How far `ppokit-run timeline` is, as its console says. */
struct TimelineProgress final
{
    /** @brief Suite being played. */
    std::string suite;
    /** @brief Snapshots of that suite already played. */
    std::size_t done = 0;
    /** @brief Snapshots of that suite. */
    std::size_t total = 0;
};

/**
 * @brief Reads a timeline.json.
 * @param text Content of the file.
 * @param folder Folder of the file: the replays it names are beside it.
 * @param source Name of the file in the messages.
 * @return The timeline; a snapshot whose "replay" is null has an empty replay path. Its
 *         "suite_sha256" and "task_contract" are read when they are there.
 * @throws std::runtime_error when the text is not JSON, is not of schema ppokit.timeline/1,
 *         misses a field, has a field of the wrong type, names a replay outside its folder
 *         or lists updates that do not strictly increase.
 */
Timeline ParseTimeline(std::string const& text, std::filesystem::path const& folder, std::string const& source);

/**
 * @brief Reads the history and every timeline of a project.
 * @details The history is read as the trainer reads it (runtime::ReadHistory): index.json is
 * a cache, used while it still describes the snapshot folders, and the folders themselves are
 * read otherwise (canonical names, policy and context, digests computed), so that a stale
 * index never makes a timeline look outdated. Timelines are sorted by suite; the staging and
 * set-aside folders of a build (runtime::IsSideFolderName) are not timelines.
 * @param checkpoints Checkpoints folder of the project; it may not exist.
 * @return The document; what does not read is in its `problems`, never thrown.
 */
TimelineDocument ReadTimelineDocument(std::filesystem::path const& checkpoints);

/**
 * @brief The timeline of a suite.
 * @return A pointer into `document`, or null when that suite has no timeline.
 */
Timeline const* FindTimeline(TimelineDocument const& document, std::string const& suite);

/**
 * @brief Whether a timeline still shows the project: the same snapshots (updates and policy
 *        digests) as the history, played on the suite and the task the project has now.
 * @details The history is compared first, then the suite, then the task. A timeline that does
 * not record the suite's identity or the task's contract, while the project's is known, is
 * Unverifiable: its story ("it clicked at update 45") cannot be trusted, and a rebuild is
 * cheap. A snapshot whose digest the history does not give is compared by its update alone.
 * @param history The history of the project.
 * @param timeline A timeline of the project.
 * @param sources The suites and the task of the project now.
 * @return Current, or the first reason the timeline is outdated.
 */
TimelineStaleness CheckTimeline(HistorySummary const& history, Timeline const& timeline,
    TimelineSources const& sources);

/**
 * @brief Why a timeline is outdated, in one plain sentence.
 * @param staleness What CheckTimeline found.
 * @param suite Name of the timeline's suite.
 * @return The sentence; empty for Current.
 */
std::string DescribeStaleness(TimelineStaleness staleness, std::string const& suite);

/** @brief Position of the first snapshot that passes the suite, if one does. */
std::optional<std::size_t> FirstPassing(Timeline const& timeline);

/**
 * @brief Position of the snapshot that ends the biggest rise of the mean return between two
 *        consecutive snapshots (the earliest on a tie).
 * @return Nothing when the mean return never rises, or with fewer than two snapshots.
 */
std::optional<std::size_t> BiggestJump(Timeline const& timeline);

/**
 * @brief "Where it clicked", in one plain sentence.
 * @details The first snapshot that passes the suite when there is one ("It clicked at update
 * 50: the first snapshot that passes 'validation' (return per episode 1.06, up from -0.28 at update
 * 45)."); otherwise the biggest jump of the return per episode; otherwise that nothing rose yet.
 * @return The sentence; empty for a timeline without snapshot.
 */
std::string DescribeClick(Timeline const& timeline);

/**
 * @brief Reads the progress of a running `ppokit-run timeline` from its console.
 * @param lines Console lines, oldest first.
 * @return The suite announced last ("Timeline of 'S': N snapshots, ...") and the snapshots
 *         reported since ("update U: mean return ..."); nothing before the first announcement.
 */
std::optional<TimelineProgress> ReadTimelineProgress(std::vector<std::string> const& lines);

} // namespace ppokit::editor
