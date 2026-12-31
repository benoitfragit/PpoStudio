// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file tests/history_tests.cpp
 * @brief The learning history of a run: when a snapshot is due, which one thinning removes,
 *        a commit that survives what an interrupted run left, a replacement that is all or
 *        nothing, and an index that the folders rebuild.
 */
#include "ppokit/runtime/history.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;
using namespace ppokit;
using Updates = std::vector<std::uint64_t>;

int failures = 0;

void Check(bool condition, std::string const& description)
{
    if (!condition)
    {
        std::cerr << "FAILED: " << description << '\n';
        ++failures;
    }
}

std::string Listed(Updates const& updates)
{
    std::string text;
    for (std::uint64_t const update : updates)
    {
        text += (text.empty() ? "" : " ") + std::to_string(update);
    }
    return text;
}

std::string ReadText(fs::path const& file)
{
    std::ifstream stream(file, std::ios::binary);
    return {std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>()};
}

void WriteText(fs::path const& file, std::string const& text)
{
    std::ofstream(file, std::ios::binary) << text;
}

/** @brief Stages and commits a snapshot whose policy file holds `policy`. */
runtime::HistoryIndex Snapshot(fs::path const& checkpoints, std::uint64_t update, std::string const& policy,
    runtime::HistorySettings const& settings)
{
    fs::path const stage = runtime::BeginSnapshot(checkpoints, update);
    WriteText(stage / runtime::HistoryPolicyFile, policy);
    runtime::WriteSnapshotContext(stage, "state of " + std::to_string(update), {1.0, 0.5});
    return runtime::CommitSnapshot(checkpoints, update, settings);
}

Updates UpdatesOf(runtime::HistoryIndex const& index)
{
    Updates updates;
    for (runtime::HistorySnapshot const& snapshot : index.snapshots)
    {
        updates.push_back(snapshot.update);
    }
    return updates;
}

/** @brief The updates kept when a snapshot is taken every `every` updates up to `last`, thinned to `keep`. */
Updates Thinned(std::uint64_t every, std::uint64_t last, std::size_t keep)
{
    Updates updates;
    for (std::uint64_t update = 0; update <= last; update += every)
    {
        updates.push_back(update);
        for (auto victim = runtime::ThinningVictim(updates, keep); victim; victim = runtime::ThinningVictim(updates, keep))
        {
            updates.erase(updates.begin() + static_cast<std::ptrdiff_t>(*victim));
        }
    }
    return updates;
}

void DueUpdates()
{
    Check(!runtime::SnapshotDue(0, 0) && !runtime::SnapshotDue(0, 10), "without a period nothing is kept");
    Check(runtime::SnapshotDue(10, 0) && runtime::SnapshotDue(10, 10) && runtime::SnapshotDue(10, 200),
        "update 0 and every multiple of the period are kept");
    Check(!runtime::SnapshotDue(10, 5) && !runtime::SnapshotDue(10, 11), "the other updates are not");
    Check(runtime::HistorySnapshotName(0) == "00000000" && runtime::HistorySnapshotName(1234) == "00001234"
            && runtime::HistorySnapshotName(123456789012ULL) == "123456789012",
        "a snapshot is named after its update, zero-padded to eight digits");
}

void Thinning()
{
    Check(!runtime::ThinningVictim({0, 10, 20}, 3) && !runtime::ThinningVictim({0, 10}, 2)
            && !runtime::ThinningVictim({}, 2),
        "a history within its limit loses nothing");
    Check(!runtime::ThinningVictim({0, 10}, 1), "the first and the newest are never removed");
    // 30/10 = 3 for the middle of (10, 20, 30), 40/20 = 2 for the middle of (20, 30, 40): 30 goes.
    Check(runtime::ThinningVictim({0, 10, 20, 30, 40}, 4) == 3, "the snapshot with the closest neighbours goes");
    // After update 0 the ratio is infinite: 10 goes last.
    Check(runtime::ThinningVictim({0, 10, 20}, 2) == 1, "a single candidate goes, even next to update 0");
    // 4/1 and 8/2: a tie, the earliest goes.
    Check(runtime::ThinningVictim({1, 2, 4, 8}, 3) == 1, "the earliest goes on a tie");

    Updates const dense = Thinned(1, 1000, 8);
    Check(dense == Updates{0, 1, 4, 8, 29, 105, 419, 1000}, "one snapshot per update, eight kept: " + Listed(dense));
    Updates const few = Thinned(10, 60, 4);
    Check(few == Updates{0, 10, 20, 60}, "a snapshot every ten updates, four kept: " + Listed(few));
    Updates const pair = Thinned(5, 20, 2);
    Check(pair == Updates{0, 20}, "two kept: the first and the newest: " + Listed(pair));

    // Log-like: beyond the first snapshots, each gap is at most the update it starts from.
    Updates const large = Thinned(10, 5000, runtime::DefaultHistoryKeep);
    bool spaced = large.size() == runtime::DefaultHistoryKeep && large.front() == 0 && large.back() == 5000;
    for (std::size_t index = 2; index < large.size(); ++index)
    {
        spaced = spaced && large[index] - large[index - 1] <= large[index - 1];
    }
    Check(spaced, "the default history is dense early and never skips more than a doubling: " + Listed(large));
}

void CommitAndIndex(fs::path const& root)
{
    fs::path const checkpoints = root / "commit";
    runtime::HistorySettings const settings{10, 4};
    Check(runtime::ReadHistory(checkpoints).snapshots.empty(), "a project without history has no snapshot");

    runtime::HistoryIndex const first = Snapshot(checkpoints, 0, "policy-0", settings);
    fs::path const folder = runtime::HistorySnapshotFolder(checkpoints, 0);
    Check(folder == checkpoints / "history" / "00000000" && ReadText(folder / "policy.ppokit") == "policy-0",
        "a committed snapshot is a folder named after its update");
    nlohmann::json const context = nlohmann::json::parse(ReadText(folder / "context.json"));
    Check(context.at("state") == "state of 0" && context.at("reward_weights") == std::vector<double>{1.0, 0.5}
            && context.size() == 2,
        "its context is the wrapper --environment-state reads");
    Check(first.every == 10 && first.keep == 4 && first.snapshots.size() == 1 && first.snapshots[0].bytes == 8
            && first.snapshots[0].policySha256.size() == 64,
        "the index records the period, the limit and the digest and size of each policy");
    nlohmann::json const written = nlohmann::json::parse(ReadText(checkpoints / "history" / "index.json"));
    Check(written.at("schema") == "ppokit.history/1" && written.at("every") == 10 && written.at("keep") == 4
            && written.at("snapshots").at(0).at("update") == 0
            && written.at("snapshots").at(0).at("policy_sha256") == first.snapshots[0].policySha256
            && written.at("snapshots").at(0).at("bytes") == 8,
        "index.json is the documented schema");
    Check(!fs::exists(checkpoints / "history" / ".stage-00000000"), "a commit leaves no staging folder");

    // An interrupted run left half a snapshot: it is not a snapshot, and the next one replaces it.
    fs::path const leftover = checkpoints / "history" / ".stage-00000010";
    fs::create_directories(leftover);
    WriteText(leftover / "context.json", "{}");
    WriteText(leftover / "junk", "left by a crash");
    Check(UpdatesOf(runtime::ReadHistory(checkpoints)) == Updates{0}, "a leftover staging folder is not a snapshot");
    bool refused = false;
    try
    {
        runtime::CommitSnapshot(checkpoints, 10, settings);
    }
    catch (std::runtime_error const&)
    {
        refused = true;
    }
    Check(refused && UpdatesOf(runtime::ReadHistory(checkpoints)) == Updates{0} && fs::exists(leftover),
        "a staging folder without a policy is not committed, and the history is unchanged");
    Snapshot(checkpoints, 10, "policy-10", settings);
    Check(!fs::exists(leftover) && !fs::exists(runtime::HistorySnapshotFolder(checkpoints, 10) / "junk")
            && ReadText(runtime::HistorySnapshotFolder(checkpoints, 10) / "policy.ppokit") == "policy-10",
        "the next snapshot of that update starts from an empty staging folder");

    // The same update again (a run resumed before it): the new snapshot takes its place.
    runtime::HistoryIndex const replaced = Snapshot(checkpoints, 10, "policy-10-again", settings);
    Check(UpdatesOf(replaced) == Updates{0, 10} && replaced.snapshots[1].bytes == 15
            && ReadText(runtime::HistorySnapshotFolder(checkpoints, 10) / "policy.ppokit") == "policy-10-again",
        "a snapshot of an update already kept replaces it");

    // Thinning on commit: four kept.
    for (std::uint64_t update = 20; update <= 60; update += 10)
    {
        Snapshot(checkpoints, update, "policy-" + std::to_string(update), settings);
    }
    runtime::HistoryIndex const thinned = runtime::ReadHistory(checkpoints);
    Check(UpdatesOf(thinned) == Updates{0, 10, 20, 60}, "commits thin the history: " + Listed(UpdatesOf(thinned)));
    Check(!fs::exists(runtime::HistorySnapshotFolder(checkpoints, 30))
            && !fs::exists(runtime::HistorySnapshotFolder(checkpoints, 50)),
        "the folders of the snapshots removed are gone");
    std::size_t entries = 0;
    for (fs::directory_entry const& entry : fs::directory_iterator(checkpoints / "history"))
    {
        (void)entry;
        ++entries;
    }
    Check(entries == 5, "the history folder holds its four snapshots and the index, nothing else");

    // Crashes left the staging folder of another update and a retired snapshot: the next commit removes them.
    fs::path const staged = checkpoints / "history" / ".stage-00000070";
    fs::path const retired = checkpoints / "history" / ".retired-00000030";
    for (fs::path const& folder : {staged, retired})
    {
        fs::create_directories(folder);
        WriteText(folder / "policy.ppokit", "left by a crash");
    }
    Snapshot(checkpoints, 80, "policy-80", settings);
    Check(!fs::exists(staged) && !fs::exists(retired), "a commit sweeps the staging and retired folders of other updates");
}

/** @brief The policy kept for `update` in the history, or "" when it has no such snapshot. */
std::string KeptPolicy(fs::path const& checkpoints, std::uint64_t update)
{
    for (runtime::HistorySnapshot const& snapshot : runtime::ReadHistory(checkpoints).snapshots)
    {
        if (snapshot.update == update)
        {
            return ReadText(runtime::HistorySnapshotFolder(checkpoints, update) / runtime::HistoryPolicyFile);
        }
    }
    return "";
}

/** @brief The names of the history folder that are not snapshots or the index (staging, set aside, retired). */
std::vector<std::string> SideFolders(fs::path const& checkpoints)
{
    std::vector<std::string> names;
    for (fs::directory_entry const& entry : fs::directory_iterator(checkpoints / "history"))
    {
        std::string const name = entry.path().filename().string();
        if (name.front() == '.') names.push_back(name);
    }
    return names;
}

/** @brief A folder rename that refuses to give a staged snapshot its name. */
void RefuseStagedRename(fs::path const& from, fs::path const& to)
{
    if (from.filename().string().rfind(".stage-", 0) == 0)
    {
        throw std::runtime_error("injected: cannot rename " + from.string());
    }
    fs::rename(from, to);
}

/** @brief A folder rename that refuses any rename to a snapshot's own name (the new one, then the old one back). */
void RefuseFinalRename(fs::path const& from, fs::path const& to)
{
    if (to.filename().string().front() != '.')
    {
        throw std::runtime_error("injected: cannot rename to " + to.string());
    }
    fs::rename(from, to);
}

/**
 * @brief Replacing the snapshot of an update is all or nothing: when the new one cannot take
 *        its name, the old one keeps it; when a run stops between the two renames, the next
 *        commit or resume completes the replacement with the staged snapshot (it is newer: the
 *        checkpoint of its update was published before it), and puts the old one back only
 *        when the staged one is not complete; leftovers of any kind are never snapshots.
 */
void ReplacementIsAllOrNothing(fs::path const& root)
{
    fs::path const checkpoints = root / "replace";
    runtime::HistorySettings const settings{10, 8};
    Snapshot(checkpoints, 0, "policy-0", settings);
    Snapshot(checkpoints, 10, "policy-10", settings);

    // The rename of the new snapshot fails: the old one is still the snapshot of update 10.
    fs::path const stage = runtime::BeginSnapshot(checkpoints, 10);
    WriteText(stage / runtime::HistoryPolicyFile, "policy-10-new");
    runtime::WriteSnapshotContext(stage, "new state", {1.0});
    bool refused = false;
    try
    {
        runtime::CommitSnapshot(checkpoints, 10, settings, &RefuseStagedRename);
    }
    catch (std::runtime_error const& error)
    {
        refused = std::string(error.what()).find("injected") != std::string::npos;
    }
    Check(refused && KeptPolicy(checkpoints, 10) == "policy-10"
            && UpdatesOf(runtime::ReadHistory(checkpoints)) == Updates{0, 10},
        "a replacement that cannot take its name leaves the old snapshot in place");
    Check(SideFolders(checkpoints) == std::vector<std::string>{".stage-00000010"},
        "nothing is left set aside, the staged snapshot stays staged");

    // Stopped between the two renames (neither can take the name): the old one set aside, unseen, the new one staged.
    refused = false;
    try
    {
        runtime::CommitSnapshot(checkpoints, 10, settings, &RefuseFinalRename);
    }
    catch (std::runtime_error const& error)
    {
        refused = std::string(error.what()).find("injected") != std::string::npos;
    }
    Check(refused && UpdatesOf(runtime::ReadHistory(checkpoints)) == Updates{0},
        "a snapshot set aside is not a snapshot for the readers");
    Check(runtime::DropHistoryAfter(checkpoints, 100) == 0 && KeptPolicy(checkpoints, 10) == "policy-10-new"
            && UpdatesOf(runtime::ReadHistory(checkpoints)) == Updates{0, 10} && SideFolders(checkpoints).empty(),
        "the next resume completes the replacement with the complete staged snapshot, and drops the one set aside");

    // Set aside, and the staged snapshot is not complete: the old snapshot is put back.
    fs::rename(runtime::HistorySnapshotFolder(checkpoints, 10), checkpoints / "history" / ".replaced-00000010");
    fs::create_directories(checkpoints / "history" / ".stage-00000010");
    WriteText(checkpoints / "history" / ".stage-00000010" / runtime::HistoryPolicyFile, "policy-10-cut");
    Snapshot(checkpoints, 20, "policy-20", settings);
    Check(KeptPolicy(checkpoints, 10) == "policy-10-new"
            && UpdatesOf(runtime::ReadHistory(checkpoints)) == Updates{0, 10, 20} && SideFolders(checkpoints).empty(),
        "without a complete staged snapshot, the next commit puts the one set aside back, and removes the stage");

    // A commit of a new update that could not rename its stage: the next commit gives it its name.
    fs::path const fresh = runtime::BeginSnapshot(checkpoints, 25);
    WriteText(fresh / runtime::HistoryPolicyFile, "policy-25");
    runtime::WriteSnapshotContext(fresh, "state of 25", {1.0});
    Snapshot(checkpoints, 30, "policy-30", settings);
    Check(KeptPolicy(checkpoints, 25) == "policy-25" && SideFolders(checkpoints).empty(),
        "a complete staged snapshot whose name is free takes it");

    // A run stopped after the new snapshot took its name: what was set aside is removed.
    fs::create_directories(checkpoints / "history" / ".replaced-00000020");
    WriteText(checkpoints / "history" / ".replaced-00000020" / runtime::HistoryPolicyFile, "policy-20-old");
    WriteText(checkpoints / "history" / ".replaced-00000020" / runtime::HistoryContextFile, "{}");
    Check(UpdatesOf(runtime::ReadHistory(checkpoints)) == Updates{0, 10, 20, 25, 30},
        "a folder set aside is never listed");
    Snapshot(checkpoints, 35, "policy-35", settings);
    Check(KeptPolicy(checkpoints, 20) == "policy-20" && SideFolders(checkpoints).empty(),
        "a folder set aside for a replacement that took its name is removed");

    // The replacement itself, with the history's own renames.
    Snapshot(checkpoints, 10, "policy-10-again", settings);
    Check(KeptPolicy(checkpoints, 10) == "policy-10-again" && SideFolders(checkpoints).empty(),
        "a replacement that succeeds leaves nothing set aside");

    // A staged snapshot without its context is not what readers can use: it is not committed.
    fs::path const partial = runtime::BeginSnapshot(checkpoints, 40);
    WriteText(partial / runtime::HistoryPolicyFile, "policy-40");
    refused = false;
    try
    {
        runtime::CommitSnapshot(checkpoints, 40, settings);
    }
    catch (std::runtime_error const&)
    {
        refused = true;
    }
    Check(refused && UpdatesOf(runtime::ReadHistory(checkpoints)) == Updates{0, 10, 20, 25, 30, 35},
        "a staged snapshot without its context is not committed");
}

void IndexIsACache(fs::path const& root)
{
    fs::path const checkpoints = root / "rebuild";
    runtime::HistorySettings const settings{5, 8};
    for (std::uint64_t update = 0; update <= 15; update += 5)
    {
        Snapshot(checkpoints, update, "policy-" + std::to_string(update), settings);
    }
    runtime::HistoryIndex const written = runtime::ReadHistory(checkpoints);
    fs::path const indexFile = checkpoints / "history" / "index.json";

    fs::remove(indexFile);
    runtime::HistoryIndex const rebuilt = runtime::ReadHistory(checkpoints);
    bool same = rebuilt.snapshots.size() == written.snapshots.size();
    for (std::size_t index = 0; same && index < rebuilt.snapshots.size(); ++index)
    {
        same = rebuilt.snapshots[index].update == written.snapshots[index].update
            && rebuilt.snapshots[index].policySha256 == written.snapshots[index].policySha256
            && rebuilt.snapshots[index].bytes == written.snapshots[index].bytes;
    }
    Check(same && UpdatesOf(rebuilt) == Updates{0, 5, 10, 15}, "without its index the history is read from its folders");
    Check(!fs::exists(indexFile), "reading writes nothing");

    WriteText(indexFile, "{ not json");
    Check(UpdatesOf(runtime::ReadHistory(checkpoints)) == Updates{0, 5, 10, 15}, "a damaged index is ignored");
    WriteText(indexFile, R"({"schema":"ppokit.history/9","every":5,"keep":8,"snapshots":[]})");
    Check(UpdatesOf(runtime::ReadHistory(checkpoints)) == Updates{0, 5, 10, 15}, "an index of another schema is ignored");
    for (char const* every : {"-5", "1e300", "5.5"})
    {
        WriteText(indexFile, std::string(R"({"schema":"ppokit.history/1","every":)") + every + R"(,"keep":8,"snapshots":[]})");
        Check(UpdatesOf(runtime::ReadHistory(checkpoints)) == Updates{0, 5, 10, 15}, std::string("an index with an update of ") + every + " is ignored");
    }

    // An index that lists a snapshot whose folder is gone, or misses one, is out of date.
    Snapshot(checkpoints, 20, "policy-20", settings);
    fs::remove_all(runtime::HistorySnapshotFolder(checkpoints, 10));
    Check(UpdatesOf(runtime::ReadHistory(checkpoints)) == Updates{0, 5, 15, 20}, "a snapshot deleted by hand leaves the index");
    fs::create_directories(runtime::HistorySnapshotFolder(checkpoints, 7));
    fs::create_directories(checkpoints / "history" / "notes");
    Check(UpdatesOf(runtime::ReadHistory(checkpoints)) == Updates{0, 5, 15, 20},
        "a folder without a policy, or not named after an update, is not a snapshot");

    // The next commit writes the index again, with the settings of the run.
    runtime::HistoryIndex const next = Snapshot(checkpoints, 25, "policy-25", settings);
    Check(UpdatesOf(next) == Updates{0, 5, 15, 20, 25} && next.every == 5 && next.keep == 8
            && nlohmann::json::parse(ReadText(indexFile)).at("snapshots").size() == 5,
        "the next commit rewrites the index from the folders");

    // A run resumed at update 15 writes the later snapshots again: they are dropped first.
    Check(runtime::DropHistoryAfter(checkpoints, 15) == 2, "the snapshots beyond a resumed update are dropped");
    runtime::HistoryIndex const dropped = runtime::ReadHistory(checkpoints);
    Check(UpdatesOf(dropped) == Updates{0, 5, 15} && dropped.every == 5 && dropped.keep == 8
            && nlohmann::json::parse(ReadText(indexFile)).at("snapshots").size() == 3,
        "the index follows, and keeps its settings");
    Check(runtime::DropHistoryAfter(root / "none", 3) == 0 && !fs::exists(root / "none"),
        "dropping in a project without history does nothing");

    // A snapshot kept again after the index was written, whose index rewrite failed: its policy has
    // the same size (one architecture), only its date tells that the index is out of date.
    std::string const listed = runtime::ReadHistory(checkpoints).snapshots[2].policySha256;
    std::string const before = ReadText(indexFile);
    Snapshot(checkpoints, 15, "policy-1X", settings);
    WriteText(indexFile, before);
    fs::path const policy = runtime::HistorySnapshotFolder(checkpoints, 15) / runtime::HistoryPolicyFile;
    fs::last_write_time(indexFile, fs::last_write_time(policy) - std::chrono::seconds(1));
    runtime::HistoryIndex const stale = runtime::ReadHistory(checkpoints);
    Check(stale.snapshots.size() == 3 && stale.snapshots[2].policySha256 != listed
            && stale.snapshots[2].policySha256 == runtime::ScanHistory(checkpoints).snapshots[2].policySha256
            && stale.every == 5 && stale.keep == 8,
        "an index older than a policy it lists is out of date: the folders are read, with the index's settings");
    fs::last_write_time(indexFile, fs::last_write_time(policy) + std::chrono::seconds(1));
    Check(runtime::ReadHistory(checkpoints).snapshots[2].policySha256 == listed,
        "an index newer than every policy it lists is used as it is (no digest computed)");
}

/** @brief Writes `policy` over the one kept for `update`, and gives the file a date `age` before that of the index. */
void Overwrite(fs::path const& checkpoints, std::uint64_t update, std::string const& policy, std::chrono::seconds age)
{
    fs::path const file = runtime::HistorySnapshotFolder(checkpoints, update) / runtime::HistoryPolicyFile;
    WriteText(file, policy);
    fs::last_write_time(file, fs::last_write_time(checkpoints / "history" / "index.json") - age);
}

/**
 * @brief Each commit writes the index again without reading the policies that the former one tells: a run that keeps
 *        dozens of snapshots would hash them all at each new one. What may have changed since is read.
 */
void UnchangedPoliciesAreNotReadAgain(fs::path const& root)
{
    fs::path const checkpoints = root / "unchanged";
    runtime::HistorySettings const settings{5, 8};
    using namespace std::chrono_literals;
    auto const digests = [](runtime::HistoryIndex const& index) {
        std::vector<std::string> all;
        for (runtime::HistorySnapshot const& snapshot : index.snapshots) all.push_back(snapshot.policySha256);
        return all;
    };
    for (std::uint64_t update = 0; update <= 15; update += 5) Snapshot(checkpoints, update, "policy-" + std::to_string(update), settings);
    std::vector<std::string> const former = digests(runtime::ScanHistory(checkpoints));

    // Other bytes of the same size: only a policy that is read shows them.
    Overwrite(checkpoints, 0, "POLICY-0", 1s);
    Overwrite(checkpoints, 5, "POLICY-5", 0s);
    Overwrite(checkpoints, 10, "POLICY-10", -1s);
    Overwrite(checkpoints, 15, "POLICY-15, longer", 1s);
    std::vector<std::string> const now = digests(runtime::ScanHistory(checkpoints));
    std::vector<std::string> const next = digests(Snapshot(checkpoints, 20, "policy-20", settings));
    Check(next.size() == 5 && next[0] == former[0], "a policy older than the index is not read again");
    Check(next.size() == 5 && next[1] == now[1] && next[1] != former[1], "one of the same date is: a clock counts in steps");
    Check(next.size() == 5 && next[2] == now[2] && next[2] != former[2], "one written since is read again");
    Check(next.size() == 5 && next[3] == now[3] && next[3] != former[3], "one of another size is read again");

    // The snapshot just committed is read, whatever the clock says.
    fs::path const index = checkpoints / "history" / "index.json";
    fs::last_write_time(index, fs::last_write_time(index) + 1h);
    std::vector<std::string> const replaced = digests(Snapshot(checkpoints, 20, "POLICY-20", settings));
    Check(replaced.size() == 5 && replaced[4] == digests(runtime::ScanHistory(checkpoints)).back() && replaced[4] != next[4],
        "the policy just committed is read, even when the clock went back");

    // The same rule when a run resumes.
    Overwrite(checkpoints, 0, "Policy-0", 1s);
    Overwrite(checkpoints, 10, "POLICY-10", 1s);
    runtime::DropHistoryAfter(checkpoints, 10);
    std::vector<std::string> const kept = digests(runtime::ReadHistory(checkpoints));
    Check(kept.size() == 3 && kept[0] == former[0] && kept[1] == now[1] && kept[2] == now[2], "a resume does not read them again either");

    // Without an index, every policy is read.
    fs::remove(index);
    std::vector<std::string> const rebuilt = digests(Snapshot(checkpoints, 15, "policy-15", settings));
    Check(rebuilt == digests(runtime::ScanHistory(checkpoints)) && rebuilt[0] != former[0], "a lost index is made from the policies");
}

void SnapshotNames()
{
    Check(runtime::ParseHistorySnapshotName("00000010") == std::optional<std::uint64_t>(10)
            && runtime::ParseHistorySnapshotName("123456789") == std::optional<std::uint64_t>(123456789),
        "a snapshot folder is named after its update, on eight digits or more");
    for (char const* name : {"10", "010", "000000010", "", ".stage-00000010", "00000010 ", "+0000010", "notes"})
    {
        Check(!runtime::ParseHistorySnapshotName(name).has_value(),
            std::string("'") + name + "' is not the name of a snapshot folder");
    }
    Check(runtime::IsSideFolderName(".stage-00000010") && runtime::IsSideFolderName(".replaced-validation")
            && runtime::IsSideFolderName(".retired-00000030") && !runtime::IsSideFolderName("validation")
            && !runtime::IsSideFolderName("00000010"),
        "staging, set-aside and retired folders are told apart from published ones");
}

/** @brief Commits a snapshot after its index was made unwritable (a folder holds its name). */
void UpkeepFailureKeepsTheSnapshot(fs::path const& root)
{
    fs::path const checkpoints = root / "upkeep";
    runtime::HistorySettings const settings{10, 8};
    Snapshot(checkpoints, 0, "policy-0", settings);
    fs::path const index = checkpoints / "history" / "index.json";
    fs::remove(index);
    fs::create_directories(index / "held");
    bool upkeep = false;
    try
    {
        Snapshot(checkpoints, 10, "policy-10", settings);
    }
    catch (runtime::HistoryUpkeepError const& error)
    {
        upkeep = std::string(error.what()).find("update 10 is kept") != std::string::npos;
    }
    catch (std::exception const&)
    {
    }
    fs::remove_all(index);
    Check(upkeep && KeptPolicy(checkpoints, 10) == "policy-10",
        "a commit whose index cannot be written says the snapshot is kept, and it is");
}

/** @brief Writes a complete staged timeline of `suite` whose replay holds `replay`. */
void StageTimeline(fs::path const& checkpoints, std::string const& suite, std::string const& replay)
{
    fs::path const stage = runtime::BeginTimeline(checkpoints, suite);
    WriteText(stage / "00000000.ppkr", replay);
    WriteText(stage / runtime::TimelineFile, "{\"replay\": \"" + replay + "\"}");
}

/** @brief The replay of the published timeline of `suite`, or "" when its folder or timeline.json is missing. */
std::string PublishedReplay(fs::path const& checkpoints, std::string const& suite)
{
    fs::path const folder = runtime::TimelineFolder(checkpoints, suite);
    if (!fs::is_regular_file(folder / runtime::TimelineFile)) return "";
    std::string const replay = ReadText(folder / "00000000.ppkr");
    return ReadText(folder / runtime::TimelineFile) == "{\"replay\": \"" + replay + "\"}" ? replay : "mixed";
}

/** @brief The names in the timelines folder, sorted. */
std::vector<std::string> TimelineFolders(fs::path const& checkpoints)
{
    std::vector<std::string> names;
    for (fs::directory_entry const& entry : fs::directory_iterator(checkpoints / runtime::TimelineFolderName))
    {
        names.push_back(entry.path().filename().string());
    }
    std::sort(names.begin(), names.end());
    return names;
}

/**
 * @brief A timeline is published whole: a build that fails or is interrupted leaves the former
 *        one with its own replays, and the next build recovers or removes what it left.
 */
void TimelinePublicationIsAllOrNothing(fs::path const& root)
{
    fs::path const checkpoints = root / "timelines";
    StageTimeline(checkpoints, "validation", "first");
    runtime::CommitTimeline(checkpoints, "validation");
    Check(PublishedReplay(checkpoints, "validation") == "first"
            && TimelineFolders(checkpoints) == std::vector<std::string>{"validation"},
        "a committed timeline takes the suite's folder, and nothing else is left");

    // The new timeline cannot take the name: the former one keeps it, the new one stays staged.
    StageTimeline(checkpoints, "validation", "second");
    bool refused = false;
    try
    {
        runtime::CommitTimeline(checkpoints, "validation", &RefuseStagedRename);
    }
    catch (std::runtime_error const& error)
    {
        refused = std::string(error.what()).find("injected") != std::string::npos;
    }
    Check(refused && PublishedReplay(checkpoints, "validation") == "first",
        "a timeline that cannot take its name leaves the former one whole");

    // A build stopped before its timeline.json is not published.
    fs::path const partial = runtime::BeginTimeline(checkpoints, "validation");
    WriteText(partial / "00000000.ppkr", "cut");
    refused = false;
    try
    {
        runtime::CommitTimeline(checkpoints, "validation");
    }
    catch (std::runtime_error const&)
    {
        refused = true;
    }
    Check(refused && PublishedReplay(checkpoints, "validation") == "first",
        "a staged timeline without its timeline.json is not published");

    // Interrupted between the two renames: the former timeline is set aside, the new one staged.
    fs::rename(runtime::TimelineFolder(checkpoints, "validation"), checkpoints / "timeline" / ".replaced-validation");
    fs::create_directories(checkpoints / "timeline" / ".stage-other");
    fs::create_directories(checkpoints / "timeline" / ".replaced-confirmation"); // no timeline.json: not restorable
    StageTimeline(checkpoints, "smoke", "smoke");
    Check(PublishedReplay(checkpoints, "validation") == "first"
            && TimelineFolders(checkpoints) == std::vector<std::string>{".stage-smoke", "validation"},
        "without a complete staged timeline, the next build puts the former one back and removes every other leftover");
    runtime::CommitTimeline(checkpoints, "smoke");

    // Interrupted after the new timeline took its name: what was set aside goes.
    fs::create_directories(checkpoints / "timeline" / ".replaced-smoke");
    WriteText(checkpoints / "timeline" / ".replaced-smoke" / runtime::TimelineFile, "{}");
    StageTimeline(checkpoints, "validation", "third");
    runtime::CommitTimeline(checkpoints, "validation");
    Check(PublishedReplay(checkpoints, "validation") == "third" && PublishedReplay(checkpoints, "smoke") == "smoke"
            && TimelineFolders(checkpoints) == std::vector<std::string>{"smoke", "validation"},
        "a replacement replaces the whole folder, and a folder set aside behind a published one is removed");

    // Stopped between the two renames of a complete timeline: the next build completes the replacement.
    StageTimeline(checkpoints, "validation", "fourth");
    refused = false;
    try
    {
        runtime::CommitTimeline(checkpoints, "validation", &RefuseFinalRename);
    }
    catch (std::runtime_error const& error)
    {
        refused = std::string(error.what()).find("injected") != std::string::npos;
    }
    Check(refused && PublishedReplay(checkpoints, "validation").empty(),
        "between the two renames there is no timeline");
    StageTimeline(checkpoints, "smoke", "smoke-again");
    Check(PublishedReplay(checkpoints, "validation") == "fourth"
            && TimelineFolders(checkpoints) == std::vector<std::string>{".stage-smoke", "smoke", "validation"},
        "the next build gives the complete staged timeline its name, and drops the one set aside");
}

} // namespace

int main()
{
    fs::path const root = fs::temp_directory_path() / "ppokit_history_tests";
    std::error_code ignored;
    fs::remove_all(root, ignored);
    try
    {
        DueUpdates();
        Thinning();
        CommitAndIndex(root);
        ReplacementIsAllOrNothing(root);
        IndexIsACache(root);
        UnchangedPoliciesAreNotReadAgain(root);
        SnapshotNames();
        UpkeepFailureKeepsTheSnapshot(root);
        TimelinePublicationIsAllOrNothing(root);
    }
    catch (std::exception const& error)
    {
        std::cerr << "FAILED: " << error.what() << '\n';
        ++failures;
    }
    fs::remove_all(root, ignored);
    if (failures != 0)
    {
        std::cerr << failures << " history check(s) failed\n";
        return EXIT_FAILURE;
    }
    std::cout << "history checks passed\n";
    return EXIT_SUCCESS;
}
