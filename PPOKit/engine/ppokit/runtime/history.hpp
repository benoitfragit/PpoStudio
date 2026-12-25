// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file PPOKit/engine/ppokit/runtime/history.hpp
 * @brief The learning history of a run: snapshots of the policy kept along the training, so
 *        that the same episodes can be replayed by the policy of update 0, 10, 100...
 * @details Under the checkpoints folder of a project:
 *
 *     history/00000000/policy.ppokit    the policy of update 0 (an unchanged ppokit.artifact/1)
 *     history/00000000/context.json     {"state": ..., "reward_weights": [...]}, what
 *                                       `ppokit-run eval --environment-state` reads
 *     history/index.json                {"schema":"ppokit.history/1","every":N,"keep":K,
 *                                        "snapshots":[{"update","policy_sha256","bytes"}]}
 *
 * A snapshot is written in `history/.stage-<update>/` and appears under its final name by one
 * rename of that folder: a reader never sees half of one. A snapshot of the same update
 * already there is first set aside (`.replaced-<update>`) and deleted once the new one has
 * its name; when the rename fails it takes its name back. When a run stops between the two
 * renames, the next commit or resume completes the replacement: a complete staged snapshot
 * is the newer one (the trainer publishes the checkpoint of an update before its snapshot),
 * and the one set aside takes its name back only when the staged one is not complete.
 * Readers ignore the staging, set-aside and retired (`.retired-<update>`, being deleted)
 * folders. The index is a cache of the folders, rewritten atomically after each change and
 * rebuilt from them when it is missing, damaged or out of date (it lists other snapshots or
 * sizes, or a policy is newer than it). The history never touches the published generation
 * (LATEST, BEST, generation.json), and only the trainer writes it, under its writer lock.
 *
 * The timeline of a suite (`timeline/<suite>/`: timeline.json, a replay per snapshot and their
 * X-rays) is published the same way: built whole in `timeline/.stage-<suite>/`, then put in
 * place of the former one by renames of folders (BeginTimeline, CommitTimeline), recovered by
 * the same rule. A build that fails or is stopped before its renames leaves the former
 * timeline as it was; its staging folder is removed by the next build.
 *
 * At most `keep` snapshots stay: beyond, the one whose neighbours are closest in proportion
 * is removed, never the first nor the newest. Snapshots end up dense early and sparser later,
 * as a logarithmic scale.
 *
 * @code
 * namespace history = ppokit::runtime;
 * if (history::SnapshotDue(settings.every, update))
 * {
 *     fs::path const stage = history::BeginSnapshot(checkpoints, update);
 *     learner.SavePolicy(stage / history::HistoryPolicyFile, identity);
 *     history::WriteSnapshotContext(stage, state, weights);
 *     history::CommitSnapshot(checkpoints, update, settings);
 * }
 * for (history::HistorySnapshot const& snapshot : history::ReadHistory(checkpoints).snapshots) { ... }
 * @endcode
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace ppokit::runtime {

/** @brief Schema of history/index.json. */
inline constexpr char HistorySchema[] = "ppokit.history/1";
/** @brief Folder of the history under the checkpoints folder. */
inline constexpr char HistoryFolderName[] = "history";
/** @brief File of the index in the history folder. */
inline constexpr char HistoryIndexFile[] = "index.json";
/** @brief Policy of a snapshot, in its folder. */
inline constexpr char HistoryPolicyFile[] = "policy.ppokit";
/** @brief Environment state and reward weights of a snapshot, in its folder. */
inline constexpr char HistoryContextFile[] = "context.json";
/** @brief Snapshots kept when the run does not say (--history-keep). */
inline constexpr std::size_t DefaultHistoryKeep = 32;
/** @brief Fewest snapshots a history may keep: the first and the newest are never removed. */
inline constexpr std::size_t MinimumHistoryKeep = 2;
/** @brief Digits of a snapshot folder name: the update, zero-padded so that names sort as updates. */
inline constexpr int HistoryUpdateDigits = 8;

/** @brief Schema of `timeline/<suite>/timeline.json`, what `ppokit-run timeline` makes of a history. */
inline constexpr char TimelineSchema[] = "ppokit.timeline/1";
/** @brief Folder of the timelines under the checkpoints folder, one sub-folder per suite. */
inline constexpr char TimelineFolderName[] = "timeline";
/** @brief File of a timeline in its suite's folder. */
inline constexpr char TimelineFile[] = "timeline.json";
/** @brief Extension of the replay of a snapshot in a timeline (ppokit/view/replay.hpp). */
inline constexpr char TimelineReplayExtension[] = ".ppkr";

/**
 * @brief Renames a folder of the history or of the timelines (`from` to `to`, which does not
 *        exist), or throws.
 * @details CommitSnapshot and CommitTimeline take one to let a test fail a rename on purpose;
 * null, the default, is artifacts::RenameWhileHeld, which tries again while another process
 * briefly holds the folder.
 */
using FolderRename = void (*)(std::filesystem::path const& from, std::filesystem::path const& to);

/**
 * @brief Raised by CommitSnapshot once the snapshot is committed, when what follows (thinning,
 *        the index) fails: the snapshot is kept, the history may hold one snapshot too many
 *        and its index may be out of date (ReadHistory then reads the folders).
 */
class HistoryUpkeepError final : public std::runtime_error
{
public:
    using std::runtime_error::runtime_error;
};

/** @brief How a run keeps its history. */
struct HistorySettings final
{
    /** @brief Updates between two snapshots; 0 keeps no history. */
    std::uint64_t every = 0;
    /** @brief Most snapshots kept (at least MinimumHistoryKeep). */
    std::size_t keep = DefaultHistoryKeep;
};

/** @brief One snapshot, as the index lists it. */
struct HistorySnapshot final
{
    std::uint64_t update = 0;
    /** @brief SHA-256 of its policy file, in hexadecimal. */
    std::string policySha256;
    /** @brief Size of its policy file. */
    std::uint64_t bytes = 0;
};

/** @brief The snapshots of a run, in update order. */
struct HistoryIndex final
{
    std::uint64_t every = 0;
    std::size_t keep = DefaultHistoryKeep;
    std::vector<HistorySnapshot> snapshots;
};

/**
 * @brief The history folder of a project.
 * @param checkpoints Checkpoints folder of the project.
 * @return `checkpoints/history`.
 */
std::filesystem::path HistoryFolder(std::filesystem::path const& checkpoints);

/**
 * @brief The folder of the timeline of a suite.
 * @param checkpoints Checkpoints folder of the project.
 * @param suite Name of the evaluation suite.
 * @return `checkpoints/timeline/<suite>`.
 */
std::filesystem::path TimelineFolder(std::filesystem::path const& checkpoints, std::string const& suite);

/**
 * @brief Name of the folder of a snapshot.
 * @param update Update of the snapshot.
 * @return The update on HistoryUpdateDigits digits ("00000010"); longer for a larger update.
 */
std::string HistorySnapshotName(std::uint64_t update);

/**
 * @brief The folder of a committed snapshot.
 * @param checkpoints Checkpoints folder of the project.
 * @param update Update of the snapshot.
 * @return `checkpoints/history/<update>`.
 */
std::filesystem::path HistorySnapshotFolder(std::filesystem::path const& checkpoints, std::uint64_t update);

/**
 * @brief The update a snapshot folder is named after: the only reading of those names, for the
 *        trainer and for the Studio alike.
 * @param name Name of a folder of the history.
 * @return The update when `name` is exactly HistorySnapshotName(update) ("00000010"); nothing
 *         for any other name ("10", "010", ".stage-00000010", "notes").
 */
std::optional<std::uint64_t> ParseHistorySnapshotName(std::string const& name);

/**
 * @brief Whether a folder holds a snapshot as its readers take it: its policy and its context
 *        (both written atomically: complete or absent).
 * @param folder A snapshot folder.
 */
bool HistorySnapshotComplete(std::filesystem::path const& folder);

/**
 * @brief Whether a folder of the history or of the timelines belongs to a publication in
 *        progress or interrupted (staging, set aside, retired): readers skip it.
 * @param name Name of the folder.
 */
bool IsSideFolderName(std::string const& name);

/**
 * @brief Whether an update is one the history keeps.
 * @param every Updates between two snapshots; 0 for no history.
 * @param update Update just completed (0 for the untrained policy).
 * @return True when `every` is not 0 and divides `update`.
 */
bool SnapshotDue(std::uint64_t every, std::uint64_t update) noexcept;

/**
 * @brief The snapshot to remove from a history that holds more than it may keep.
 * @details Among the snapshots that have a neighbour on both sides, the one for which the
 * ratio next / previous of its neighbours' updates is the smallest: removing it leaves the
 * smallest relative gap. The earliest such snapshot on a tie. A previous update of 0 counts
 * as an infinite ratio. The first and the last are never candidates.
 * @param updates Updates of the snapshots, strictly increasing.
 * @param keep Most snapshots to keep.
 * @return Index in `updates` of the snapshot to remove; nothing when `updates` holds at most
 *         `keep` snapshots, or fewer than three.
 */
std::optional<std::size_t> ThinningVictim(std::vector<std::uint64_t> const& updates, std::size_t keep);

/**
 * @brief Prepares the staging folder of a snapshot, emptied of what an interrupted run left.
 * @param checkpoints Checkpoints folder of the project.
 * @param update Update of the snapshot.
 * @return `checkpoints/history/.stage-<update>`, empty: write HistoryPolicyFile and the
 *         context there, then CommitSnapshot.
 * @throws std::filesystem::filesystem_error when the folder cannot be made.
 */
std::filesystem::path BeginSnapshot(std::filesystem::path const& checkpoints, std::uint64_t update);

/**
 * @brief Writes the context of a snapshot: what an evaluation needs besides the policy.
 * @param folder Folder of the snapshot (its staging folder).
 * @param state Training state published with a generation (the environment's, the curriculum's).
 * @param rewardWeights Reward weights in force.
 * @throws std::runtime_error when the file cannot be written.
 */
void WriteSnapshotContext(std::filesystem::path const& folder, std::string const& state,
    std::vector<double> const& rewardWeights);

/**
 * @brief Commits a staged snapshot: one rename gives it its final name, in place of an
 *        earlier snapshot of the same update, all or nothing (see the file comment); what
 *        interrupted runs left is recovered (a complete staged snapshot whose name is free
 *        takes it; else a snapshot set aside takes its name back) or removed, then the
 *        history is thinned to `settings.keep` snapshots and the index rewritten.
 * @param checkpoints Checkpoints folder of the project.
 * @param update Update of the staged snapshot.
 * @param settings Period and size of the history, recorded in the index.
 * @param rename How folders are renamed; null for the history's own (FolderRename).
 * @return The index after the commit.
 * @throws HistoryUpkeepError when the snapshot is committed but the thinning or the index
 *         that follow fail.
 * @throws std::runtime_error (any other) when the staging folder lacks its policy or its
 *         context (what readers need), or the commit itself fails: the snapshots already
 *         committed are then unchanged, the one of `update` included.
 */
HistoryIndex CommitSnapshot(std::filesystem::path const& checkpoints, std::uint64_t update,
    HistorySettings const& settings, FolderRename rename = nullptr);

/**
 * @brief Removes the snapshots beyond an update: they belong to a trajectory the run resumed
 *        at `update` no longer has. Called at every resume, with or without --history-every;
 *        first recovers what an interrupted commit left (see CommitSnapshot).
 * @param checkpoints Checkpoints folder of the project.
 * @param update Last update whose snapshot is kept.
 * @return Number of snapshots removed. The index is rewritten when there is a history.
 * @throws std::runtime_error when a snapshot cannot be recovered, removed or the index
 *         rewritten (a folder held on Windows); the history is a convenience, the caller
 *         reports it.
 */
std::size_t DropHistoryAfter(std::filesystem::path const& checkpoints, std::uint64_t update);

/**
 * @brief Prepares the staging folder of a suite's timeline, once what interrupted builds left
 *        in the timelines folder is recovered (a complete staged timeline whose name is free
 *        takes it; else a timeline set aside goes back in place) or removed.
 * @param checkpoints Checkpoints folder of the project.
 * @param suite Name of the evaluation suite.
 * @return `checkpoints/timeline/.stage-<suite>`, empty: write the replays, their X-rays and,
 *         last, TimelineFile there, then CommitTimeline.
 * @throws std::filesystem::filesystem_error when the folder cannot be made, or a timeline
 *         left by an interrupted build cannot take its name (nothing is removed then).
 */
std::filesystem::path BeginTimeline(std::filesystem::path const& checkpoints, std::string const& suite);

/**
 * @brief Publishes a staged timeline in place of the suite's former one, all or nothing:
 *        readers find the former timeline.json with its replays or the new one with its own,
 *        never a mix (for the moment between the two renames, no timeline).
 * @param checkpoints Checkpoints folder of the project.
 * @param suite Name of the evaluation suite.
 * @param rename How folders are renamed; null for the history's own (FolderRename).
 * @throws std::runtime_error when the staging folder lacks TimelineFile or a rename fails (a
 *         program holds a file of the former timeline on Windows): the former timeline is
 *         then in place or set aside. A caller that removes the stage after a failure (its
 *         TimelineFile first, as ppokit-run does) gets the former timeline back at the next
 *         BeginTimeline; a stage left complete is published by it instead.
 */
void CommitTimeline(std::filesystem::path const& checkpoints, std::string const& suite, FolderRename rename = nullptr);

/**
 * @brief The snapshots of a project, from its index when it matches the folders and from the
 *        folders otherwise: the one reader, for the trainer and the Studio alike. Reads only:
 *        staging, set-aside and retired folders and incomplete snapshots (without policy or
 *        context) are left out.
 * @details The index matches when it lists the updates of the complete snapshot folders, the
 * size of each policy, and no policy is newer than the index file: a policy of the same size
 * written after the index (a snapshot kept again, whose index rewrite failed) is noticed by
 * its date without computing a digest. Policies dated like the index (a coarse clock) are
 * taken as older; a project copied without its dates is read from its folders.
 * @param checkpoints Checkpoints folder of the project.
 * @return The index; no snapshot when the project has no history.
 */
HistoryIndex ReadHistory(std::filesystem::path const& checkpoints);

/**
 * @brief The index rebuilt from the snapshot folders alone (digests computed from the files).
 * @param checkpoints Checkpoints folder of the project.
 * @param settings Period and size to record: the folders do not hold them.
 * @return The snapshots found, in update order.
 */
HistoryIndex ScanHistory(std::filesystem::path const& checkpoints, HistorySettings const& settings = {});

} // namespace ppokit::runtime
