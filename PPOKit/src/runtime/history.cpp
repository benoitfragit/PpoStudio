// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file src/runtime/history.cpp
 * @brief Snapshots of the policy along a run: staged folders committed by a rename, thinned
 *        to a bounded, log-like set, with an index that the folders can rebuild.
 */
#include "ppokit/runtime/history.hpp"

#include "ppokit/artifacts/atomic_file.hpp"
#include "ppokit/artifacts/sha256.hpp"
#include "ppokit/schema/json_count.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <charconv>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <system_error>

namespace ppokit::runtime {
namespace {

namespace fs = std::filesystem;
using Json = nlohmann::json;
using schema::detail::CountOf;

/** @brief Prefix of the staging folder of a snapshot or of a timeline. */
constexpr char StagePrefix[] = ".stage-";
/** @brief Prefix of a snapshot folder on its way out (renamed before it is deleted). */
constexpr char RetiredPrefix[] = ".retired-";
/** @brief Prefix of a folder set aside while its replacement takes its name (ReplaceFolder). */
constexpr char ReplacedPrefix[] = ".replaced-";

/** @brief Whether `name` starts with `prefix`. */
bool StartsWith(std::string const& name, std::string_view prefix)
{
    return name.compare(0, prefix.size(), prefix) == 0;
}

/** @brief The rename the history uses: `rename`, or artifacts::RenameWhileHeld when it is null. */
FolderRename RenameOrDefault(FolderRename rename) noexcept
{
    return rename != nullptr ? rename : &artifacts::RenameWhileHeld;
}

/** @brief The side folder of `folder` named with `prefix`, beside it: `parent/<prefix><name>`. */
fs::path SideFolder(fs::path const& folder, char const* prefix)
{
    return folder.parent_path() / (prefix + folder.filename().string());
}

/** @brief Removes a snapshot folder: renamed away first, so that no half-deleted snapshot keeps its name. */
void RemoveSnapshot(fs::path const& checkpoints, std::uint64_t update)
{
    fs::path const folder = HistorySnapshotFolder(checkpoints, update);
    if (!fs::exists(folder))
    {
        return;
    }
    fs::path const retired = SideFolder(folder, RetiredPrefix);
    fs::remove_all(retired);
    artifacts::RenameWhileHeld(folder, retired);
    std::error_code ignored;
    fs::remove_all(retired, ignored);
}

/**
 * @brief Puts the folder `stage` in place of `target`, all or nothing: an existing `target` is
 *        set aside (ReplacedPrefix), `stage` takes its name, then what was set aside is deleted.
 * @details When `stage` cannot take the name, the folder set aside takes it back and the error
 * goes on: `target` is as before. A run interrupted between the two renames leaves the folder
 * set aside and `stage` without `target`: RecoverLeftovers completes the replacement.
 * @throws std::runtime_error (or what `rename` throws) when a rename fails.
 */
void ReplaceFolder(fs::path const& stage, fs::path const& target, FolderRename rename)
{
    fs::path const replaced = SideFolder(target, ReplacedPrefix);
    bool const existed = fs::exists(target);
    if (existed)
    {
        fs::remove_all(replaced);
        rename(target, replaced);
    }
    try
    {
        rename(stage, target);
    }
    catch (...)
    {
        if (existed)
        {
            try
            {
                rename(replaced, target);
            }
            catch (...)
            {
                // Left set aside: RecoverLeftovers completes the replacement. The error to report is the first.
            }
        }
        throw;
    }
    std::error_code ignored;
    fs::remove_all(replaced, ignored);
}

/**
 * @brief Whether a folder may be published under a name: what a commit requires of its stage,
 *        and what RecoverLeftovers requires of a folder it gives a name.
 * @param folder The folder (staged, or set aside).
 * @param name The name it would take (without its side prefix).
 */
using Publishable = bool (*)(fs::path const& folder, std::string const& name);

/** @brief A snapshot is publishable under the canonical name of an update when its policy and context are there. */
bool PublishableSnapshot(fs::path const& folder, std::string const& name)
{
    return ParseHistorySnapshotName(name).has_value() && HistorySnapshotComplete(folder);
}

/** @brief A timeline is publishable under a suite's name when its timeline.json (written last) is there. */
bool PublishableTimeline(fs::path const& folder, std::string const& name)
{
    return !name.empty() && fs::is_regular_file(folder / TimelineFile);
}

/** @brief The side folders (IsSideFolderName) of `parent`. */
std::vector<fs::path> SideFoldersOf(fs::path const& parent)
{
    std::vector<fs::path> found;
    for (fs::directory_entry const& entry : fs::directory_iterator(parent))
    {
        if (IsSideFolderName(entry.path().filename().string()))
        {
            found.push_back(entry.path());
        }
    }
    return found;
}

/**
 * @brief Gives `leftover`, a side folder named `prefix` + name, that name when the name is free
 *        and the folder is publishable under it.
 * @return Whether it took the name.
 * @throws std::filesystem::filesystem_error when it should take the name and cannot (a scanner
 *         holds it on Windows): nothing may be removed or put back in its place meanwhile.
 */
bool TakeName(fs::path const& leftover, std::string_view prefix, Publishable publishable)
{
    std::string const name = leftover.filename().string();
    if (!StartsWith(name, prefix))
    {
        return false;
    }
    std::string const original = name.substr(prefix.size());
    fs::path const target = leftover.parent_path() / original;
    if (!publishable(leftover, original) || fs::exists(target))
    {
        return false;
    }
    artifacts::RenameWhileHeld(leftover, target);
    return true;
}

/** @brief The folders of `leftovers` that TakeName leaves with their side name. */
std::vector<fs::path> WithoutName(
    std::vector<fs::path> const& leftovers, std::string_view prefix, Publishable publishable)
{
    std::vector<fs::path> remaining;
    for (fs::path const& leftover : leftovers)
    {
        if (!TakeName(leftover, prefix, publishable))
        {
            remaining.push_back(leftover);
        }
    }
    return remaining;
}

/**
 * @brief Finishes what interrupted commits left in `parent` (the history, or the timelines),
 *        then removes every other side folder.
 * @details A commit is interrupted between its renames (ReplaceFolder) only once its stage is
 * complete, and a stage is newer than the folder it replaces (the trainer publishes the
 * checkpoint of an update before its snapshot): a publishable stage whose name is free takes
 * it (roll forward). Only then may a folder set aside take its name back (roll back), when the
 * stage is not publishable. Called by the only writer of `parent` (under the writer lock of the
 * project) when no staging folder of its own is in use. A folder that cannot be removed now (a
 * scanner holds it on Windows) is left for the next call.
 * @throws std::filesystem::filesystem_error when a folder cannot take its name: the recovery
 *         stops there, without removing anything, and the next call tries again.
 */
void RecoverLeftovers(fs::path const& parent, Publishable publishable)
{
    std::vector<fs::path> const unstaged = WithoutName(SideFoldersOf(parent), StagePrefix, publishable);
    for (fs::path const& leftover : WithoutName(unstaged, ReplacedPrefix, publishable))
    {
        std::error_code ignored;
        fs::remove_all(leftover, ignored);
    }
}

/** @brief The updates of the complete snapshot folders (HistorySnapshotComplete), increasing. */
std::vector<std::uint64_t> SnapshotUpdates(fs::path const& checkpoints)
{
    std::vector<std::uint64_t> updates;
    fs::path const folder = HistoryFolder(checkpoints);
    if (!fs::is_directory(folder))
    {
        return updates;
    }
    for (fs::directory_entry const& entry : fs::directory_iterator(folder))
    {
        std::optional<std::uint64_t> const update = ParseHistorySnapshotName(entry.path().filename().string());
        if (update && entry.is_directory() && HistorySnapshotComplete(entry.path()))
        {
            updates.push_back(*update);
        }
    }
    std::sort(updates.begin(), updates.end());
    return updates;
}

/** @brief A snapshot as the index lists it, measured from its policy file. */
HistorySnapshot Measure(fs::path const& checkpoints, std::uint64_t update)
{
    fs::path const policy = HistorySnapshotFolder(checkpoints, update) / HistoryPolicyFile;
    return {update, artifacts::Sha256OfFile(policy), static_cast<std::uint64_t>(fs::file_size(policy))};
}

void WriteIndex(fs::path const& checkpoints, HistoryIndex const& index)
{
    nlohmann::ordered_json snapshots = nlohmann::ordered_json::array();
    for (HistorySnapshot const& snapshot : index.snapshots)
    {
        nlohmann::ordered_json entry;
        entry["update"] = snapshot.update;
        entry["policy_sha256"] = snapshot.policySha256;
        entry["bytes"] = snapshot.bytes;
        snapshots.push_back(std::move(entry));
    }
    // Keys in the documented order: the file is read by people too.
    nlohmann::ordered_json document;
    document["schema"] = HistorySchema;
    document["every"] = index.every;
    document["keep"] = index.keep;
    document["snapshots"] = std::move(snapshots);
    std::string const text = document.dump(2) + "\n";
    artifacts::WriteFileAtomically(
        HistoryFolder(checkpoints) / HistoryIndexFile, [&text](std::ostream& out) { out << text; },
        artifacts::AtomicWriteOptions{}, "history index");
}

/** @brief The index file as written, or nothing when it is absent, damaged or of another schema. */
std::optional<HistoryIndex> ParseIndex(fs::path const& file)
{
    std::ifstream input(file, std::ios::binary);
    if (!input)
    {
        return std::nullopt;
    }
    try
    {
        Json const document = Json::parse(input);
        if (document.at("schema") != HistorySchema)
        {
            return std::nullopt;
        }
        HistoryIndex index;
        index.every = CountOf<std::uint64_t>(document.at("every"));
        index.keep = CountOf<std::size_t>(document.at("keep"));
        for (Json const& entry : document.at("snapshots"))
        {
            index.snapshots.push_back({CountOf<std::uint64_t>(entry.at("update")),
                entry.at("policy_sha256").get<std::string>(), CountOf<std::uint64_t>(entry.at("bytes"))});
        }
        return index;
    }
    catch (Json::exception const&)
    {
        return std::nullopt;
    }
}

/**
 * @brief Whether an index still describes the snapshots on disk: it lists exactly their
 *        updates, with the size of each policy, and no policy was written after it.
 * @details A policy of one architecture always has the same size, so the size alone does not
 * tell a snapshot replaced after the index was written (the rewrite of the index failed).
 * Every change of a policy is followed by a rewrite of the index, so a policy newer than the
 * index means the index is out of date: two stat calls per snapshot, no digest computed. A
 * project copied without its dates has newer policies too: its index is then rebuilt from the
 * folders (ScanHistory), which is slower and still right.
 * @param index The index as parsed.
 * @param written When the index file was last written.
 * @param checkpoints Checkpoints folder of the project.
 * @param updates The updates of the complete snapshot folders (SnapshotUpdates).
 */
bool Matches(HistoryIndex const& index, fs::file_time_type written, fs::path const& checkpoints,
    std::vector<std::uint64_t> const& updates)
{
    if (index.snapshots.size() != updates.size())
    {
        return false;
    }
    for (std::size_t position = 0; position < updates.size(); ++position)
    {
        HistorySnapshot const& listed = index.snapshots[position];
        fs::path const policy = HistorySnapshotFolder(checkpoints, updates[position]) / HistoryPolicyFile;
        std::error_code sizeError;
        std::error_code timeError;
        std::uintmax_t const bytes = fs::file_size(policy, sizeError);
        fs::file_time_type const modified = fs::last_write_time(policy, timeError);
        if (listed.update != updates[position] || sizeError || listed.bytes != bytes || timeError || modified > written)
        {
            return false;
        }
    }
    return true;
}

/**
 * @brief ScanHistory for the writer of the history, which reads only the policies that the former index does not tell.
 * @details A policy with the size listed there and older than the index did not change since (Matches): its digest is taken
 * from there. One of the same date is read, since a clock may count in steps of several milliseconds, and so is the one just
 * committed, whatever its date. Nothing opens a policy on the word of the index: it says when a timeline is out of date.
 * @param committed Update of the snapshot just committed, or nothing.
 */
HistoryIndex UpdatedIndex(fs::path const& checkpoints, HistorySettings const& settings, std::optional<std::uint64_t> committed)
{
    fs::path const file = HistoryFolder(checkpoints) / HistoryIndexFile;
    std::error_code timeError;
    fs::file_time_type const written = fs::last_write_time(file, timeError);
    std::optional<HistoryIndex> const former = timeError ? std::nullopt : ParseIndex(file);
    std::vector<HistorySnapshot> const listed = former ? former->snapshots : std::vector<HistorySnapshot>{};
    HistoryIndex index{settings.every, settings.keep, {}};
    for (std::uint64_t const update : SnapshotUpdates(checkpoints))
    {
        fs::path const policy = HistorySnapshotFolder(checkpoints, update) / HistoryPolicyFile;
        auto const known = std::find_if(listed.begin(), listed.end(), [&](HistorySnapshot const& snapshot) {
            std::error_code sizeError;
            std::error_code dateError;
            return snapshot.update == update && update != committed && fs::file_size(policy, sizeError) == snapshot.bytes
                && !sizeError && fs::last_write_time(policy, dateError) < written && !dateError;
        });
        index.snapshots.push_back(known != listed.end() ? *known : Measure(checkpoints, update));
    }
    return index;
}

/** @brief The settings an existing index records, or the defaults. */
HistorySettings RecordedSettings(fs::path const& checkpoints)
{
    std::optional<HistoryIndex> const index = ParseIndex(HistoryFolder(checkpoints) / HistoryIndexFile);
    return index ? HistorySettings{index->every, index->keep} : HistorySettings{};
}

/** @brief Removes snapshots until at most `keep` stay. */
void Thin(fs::path const& checkpoints, std::size_t keep)
{
    std::vector<std::uint64_t> updates = SnapshotUpdates(checkpoints);
    for (std::optional<std::size_t> victim = ThinningVictim(updates, keep); victim;
         victim = ThinningVictim(updates, keep))
    {
        RemoveSnapshot(checkpoints, updates[*victim]);
        updates.erase(updates.begin() + static_cast<std::ptrdiff_t>(*victim));
    }
}

} // namespace

fs::path HistoryFolder(fs::path const& checkpoints)
{
    return checkpoints / HistoryFolderName;
}

fs::path TimelineFolder(fs::path const& checkpoints, std::string const& suite)
{
    return checkpoints / TimelineFolderName / suite;
}

std::string HistorySnapshotName(std::uint64_t update)
{
    std::string const digits = std::to_string(update);
    std::size_t const width = static_cast<std::size_t>(HistoryUpdateDigits);
    return digits.size() >= width ? digits : std::string(width - digits.size(), '0') + digits;
}

fs::path HistorySnapshotFolder(fs::path const& checkpoints, std::uint64_t update)
{
    return HistoryFolder(checkpoints) / HistorySnapshotName(update);
}

bool SnapshotDue(std::uint64_t every, std::uint64_t update) noexcept
{
    return every != 0 && update % every == 0;
}

std::optional<std::size_t> ThinningVictim(std::vector<std::uint64_t> const& updates, std::size_t keep)
{
    constexpr std::size_t smallestTriple = 3;
    if (updates.size() <= keep || updates.size() < smallestTriple)
    {
        return std::nullopt;
    }
    std::size_t victim = 1;
    long double smallest = std::numeric_limits<long double>::infinity();
    for (std::size_t middle = 1; middle + 1 < updates.size(); ++middle)
    {
        long double const ratio = updates[middle - 1] == 0
            ? std::numeric_limits<long double>::infinity()
            : static_cast<long double>(updates[middle + 1]) / static_cast<long double>(updates[middle - 1]);
        if (ratio < smallest)
        {
            smallest = ratio;
            victim = middle;
        }
    }
    return victim;
}

std::optional<std::uint64_t> ParseHistorySnapshotName(std::string const& name)
{
    std::uint64_t update = 0;
    char const* const first = name.data();
    char const* const last = first + name.size();
    auto const parsed = std::from_chars(first, last, update);
    if (parsed.ec != std::errc{} || parsed.ptr != last || HistorySnapshotName(update) != name)
    {
        return std::nullopt;
    }
    return update;
}

bool HistorySnapshotComplete(fs::path const& folder)
{
    return fs::is_regular_file(folder / HistoryPolicyFile) && fs::is_regular_file(folder / HistoryContextFile);
}

bool IsSideFolderName(std::string const& name)
{
    return StartsWith(name, StagePrefix) || StartsWith(name, RetiredPrefix) || StartsWith(name, ReplacedPrefix);
}

fs::path BeginSnapshot(fs::path const& checkpoints, std::uint64_t update)
{
    fs::path const stage = SideFolder(HistorySnapshotFolder(checkpoints, update), StagePrefix);
    fs::remove_all(stage);
    fs::create_directories(stage);
    return stage;
}

void WriteSnapshotContext(fs::path const& folder, std::string const& state, std::vector<double> const& rewardWeights)
{
    nlohmann::ordered_json context;
    context["state"] = state;
    context["reward_weights"] = rewardWeights;
    std::string const text = context.dump() + "\n";
    artifacts::WriteFileAtomically(
        folder / HistoryContextFile, [&text](std::ostream& out) { out << text; }, artifacts::AtomicWriteOptions{},
        "history context");
}

HistoryIndex CommitSnapshot(fs::path const& checkpoints, std::uint64_t update, HistorySettings const& settings,
    FolderRename rename)
{
    fs::path const folder = HistorySnapshotFolder(checkpoints, update);
    fs::path const stage = SideFolder(folder, StagePrefix);
    if (!PublishableSnapshot(stage, folder.filename().string()))
    {
        throw std::runtime_error("history snapshot of update " + std::to_string(update) + " is not complete in "
            + stage.string() + ": its policy and its context are required");
    }
    // An earlier snapshot of the same update (a run resumed before it) gives way to this one.
    ReplaceFolder(stage, folder, RenameOrDefault(rename));
    // From here the snapshot is kept: a failure is one of upkeep, and says so.
    try
    {
        RecoverLeftovers(HistoryFolder(checkpoints), &PublishableSnapshot);
        Thin(checkpoints, std::max(settings.keep, MinimumHistoryKeep));
        HistoryIndex const index = UpdatedIndex(checkpoints, settings, update);
        WriteIndex(checkpoints, index);
        return index;
    }
    catch (std::exception const& failure)
    {
        throw HistoryUpkeepError("the snapshot of update " + std::to_string(update)
            + " is kept, but the history could not be thinned and indexed: " + failure.what());
    }
}

std::size_t DropHistoryAfter(fs::path const& checkpoints, std::uint64_t update)
{
    if (!fs::is_directory(HistoryFolder(checkpoints)))
    {
        return 0;
    }
    // A snapshot an interrupted commit set aside is back before the trajectory is cut.
    RecoverLeftovers(HistoryFolder(checkpoints), &PublishableSnapshot);
    std::size_t removed = 0;
    for (std::uint64_t const snapshot : SnapshotUpdates(checkpoints))
    {
        if (snapshot > update)
        {
            RemoveSnapshot(checkpoints, snapshot);
            ++removed;
        }
    }
    WriteIndex(checkpoints, UpdatedIndex(checkpoints, RecordedSettings(checkpoints), std::nullopt));
    return removed;
}

fs::path BeginTimeline(fs::path const& checkpoints, std::string const& suite)
{
    fs::path const timelines = checkpoints / TimelineFolderName;
    fs::create_directories(timelines);
    RecoverLeftovers(timelines, &PublishableTimeline);
    fs::path const stage = SideFolder(TimelineFolder(checkpoints, suite), StagePrefix);
    fs::remove_all(stage);
    fs::create_directories(stage);
    return stage;
}

void CommitTimeline(fs::path const& checkpoints, std::string const& suite, FolderRename rename)
{
    fs::path const folder = TimelineFolder(checkpoints, suite);
    fs::path const stage = SideFolder(folder, StagePrefix);
    if (!PublishableTimeline(stage, suite))
    {
        throw std::runtime_error("the timeline of '" + suite + "' is not complete in " + stage.string() + ": its "
            + TimelineFile + " is written last, and is missing");
    }
    ReplaceFolder(stage, folder, RenameOrDefault(rename));
}

HistoryIndex ReadHistory(fs::path const& checkpoints)
{
    fs::path const file = HistoryFolder(checkpoints) / HistoryIndexFile;
    // Its date first: an index rewritten after this is newer than every policy it describes.
    std::error_code timeError;
    fs::file_time_type const written = fs::last_write_time(file, timeError);
    std::optional<HistoryIndex> const index = ParseIndex(file);
    if (index && !timeError && Matches(*index, written, checkpoints, SnapshotUpdates(checkpoints)))
    {
        return *index;
    }
    return ScanHistory(checkpoints, index ? HistorySettings{index->every, index->keep} : HistorySettings{});
}

HistoryIndex ScanHistory(fs::path const& checkpoints, HistorySettings const& settings)
{
    HistoryIndex index;
    index.every = settings.every;
    index.keep = settings.keep;
    for (std::uint64_t const update : SnapshotUpdates(checkpoints))
    {
        index.snapshots.push_back(Measure(checkpoints, update));
    }
    return index;
}

} // namespace ppokit::runtime
