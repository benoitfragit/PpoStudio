// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file tests/timeline_document_tests.cpp
 * @brief The time machine's reader: the history read as the trainer reads it (a stale index
 *        never trusted), a timeline read strictly (each fault named), a project without them
 *        read as empty, a damaged file reported without hiding the rest, "where it clicked" in
 *        one sentence, and the progress of a build.
 */
#include "ppokit/editor/timeline_document.hpp"

#include "ppokit/runtime/history.hpp"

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

int failures = 0;

void Check(bool condition, std::string const& description)
{
    if (!condition)
    {
        std::cerr << "FAILED: " << description << '\n';
        ++failures;
    }
}

bool Has(std::string const& text, char const* part)
{
    return text.find(part) != std::string::npos;
}

void WriteText(fs::path const& file, std::string const& text)
{
    fs::create_directories(file.parent_path());
    std::ofstream(file, std::ios::binary) << text;
}

/** @brief The bytes of a file. */
std::string ReadFile(fs::path const& file)
{
    std::ifstream stream(file, std::ios::binary);
    return {std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>()};
}

/** @brief Keeps a snapshot of `update` whose policy file holds `policy`, as the trainer does. */
void KeepSnapshot(fs::path const& checkpoints, std::uint64_t update, std::string const& policy)
{
    fs::path const stage = runtime::BeginSnapshot(checkpoints, update);
    WriteText(stage / runtime::HistoryPolicyFile, policy);
    runtime::WriteSnapshotContext(stage, "state", {1.0});
    runtime::CommitSnapshot(checkpoints, update, runtime::HistorySettings{5, 32});
}

/**
 * @brief Puts back an index as an earlier commit wrote it, dated before the policy of `update`:
 *        what a failed rewrite leaves.
 */
void RestoreIndex(fs::path const& checkpoints, std::string const& text, std::uint64_t update)
{
    fs::path const index = runtime::HistoryFolder(checkpoints) / runtime::HistoryIndexFile;
    WriteText(index, text);
    fs::path const policy = runtime::HistorySnapshotFolder(checkpoints, update) / runtime::HistoryPolicyFile;
    fs::last_write_time(index, fs::last_write_time(policy) - std::chrono::seconds(1));
}

/** @brief The digests of the policies on disk, in update order (runtime::ScanHistory). */
std::vector<std::string> PolicyDigests(fs::path const& checkpoints)
{
    std::vector<std::string> digests;
    for (runtime::HistorySnapshot const& snapshot : runtime::ScanHistory(checkpoints).snapshots)
    {
        digests.push_back(snapshot.policySha256);
    }
    return digests;
}

/** @brief One entry of a timeline.json, as ppokit-run writes it (the report shortened). */
std::string Entry(std::uint64_t update, double meanReturn, bool passed, std::string const& replay,
    std::string const& policySha256 = "ab")
{
    return "{\"update\": " + std::to_string(update) + ", \"policy_sha256\": \"" + policySha256
        + "\", \"replay\": " + replay + ", \"mean_return\": " + std::to_string(meanReturn)
        + ", \"mean_length\": 62.0, \"passed\": " + (passed ? "true" : "false") + ", \"report\": {\"suite\": \"s\"}}";
}

std::string TimelineText(std::string const& suite, std::vector<std::string> const& entries)
{
    std::string text = "{\"schema\": \"ppokit.timeline/1\", \"suite\": \"" + suite
        + "\", \"suite_sha256\": \"cd\", \"task_contract\": \"\", \"recorded_episodes\": 1, \"snapshots\": [";
    for (std::size_t index = 0; index < entries.size(); ++index)
    {
        text += (index == 0 ? "" : ", ") + entries[index];
    }
    return text + "]}\n";
}

/** @brief A history index listing `updates`, as a text that is not a timeline. */
std::string IndexText(std::vector<std::uint64_t> const& updates)
{
    std::string text = "{\"schema\": \"ppokit.history/1\", \"every\": 5, \"keep\": 32, \"snapshots\": [";
    for (std::size_t index = 0; index < updates.size(); ++index)
    {
        text += std::string(index == 0 ? "" : ", ") + "{\"update\": " + std::to_string(updates[index])
            + ", \"policy_sha256\": \"ab\", \"bytes\": 10}";
    }
    return text + "]}\n";
}

/** @brief The message of the error `text` gives as a timeline; empty when it reads. */
std::string TimelineError(std::string const& text)
{
    try
    {
        (void)editor::ParseTimeline(text, "folder", "timeline.json");
    }
    catch (std::runtime_error const& error)
    {
        return error.what();
    }
    return {};
}

/** @brief A timeline of `suite` whose snapshots have these scores, at updates 0, 5, 10... */
editor::Timeline Scores(std::string const& suite, std::vector<double> const& scores, std::vector<bool> const& passed)
{
    editor::Timeline timeline;
    timeline.suite = suite;
    for (std::size_t index = 0; index < scores.size(); ++index)
    {
        editor::TimelineSnapshot snapshot;
        snapshot.update = index * 5;
        snapshot.meanReturn = scores[index];
        snapshot.passed = passed[index];
        timeline.snapshots.push_back(snapshot);
    }
    return timeline;
}

void ParsesTimeline()
{
    std::string const text = TimelineText("validation",
        {Entry(0, -0.5, false, "\"00000000.ppkr\""), Entry(5, 1.25, true, "null")});
    editor::Timeline const timeline = editor::ParseTimeline(text, "folder", "timeline.json");
    Check(timeline.suite == "validation" && timeline.recordedEpisodes == 1 && timeline.snapshots.size() == 2
            && timeline.suiteSha256 == std::optional<std::string>("cd")
            && timeline.taskContract == std::optional<std::string>(""),
        "a timeline gives its suite, what it was played from, its recorded episodes and its snapshots");
    editor::Timeline const unsaid = editor::ParseTimeline(
        "{\"schema\": \"ppokit.timeline/1\", \"suite\": \"s\", \"recorded_episodes\": 1, \"snapshots\": []}", "folder",
        "timeline.json");
    Check(!unsaid.suiteSha256 && !unsaid.taskContract, "a timeline that does not say what it played from is still read");
    Check(Has(TimelineError("{\"schema\": \"ppokit.timeline/1\", \"suite\": \"s\", \"suite_sha256\": 3, "
                            "\"recorded_episodes\": 1, \"snapshots\": []}"),
              "\"suite_sha256\" must be a text"),
        "a suite digest is a text");
    editor::TimelineSnapshot const& first = timeline.snapshots[0];
    Check(first.update == 0 && first.meanReturn == -0.5 && first.meanLength == 62.0 && !first.passed
            && first.policySha256 == "ab",
        "a snapshot gives its update, its scores and whether it passed");
    Check(first.replay == fs::path("folder") / "00000000.ppkr", "a replay is beside timeline.json");
    Check(timeline.snapshots[1].replay.empty() && timeline.snapshots[1].passed,
        "\"replay\": null (a task without world) is a snapshot without replay");

    Check(Has(TimelineError("{"), "timeline.json: not valid JSON"), "a cut timeline is not valid JSON");
    Check(Has(TimelineError(IndexText({0})), "\"schema\" must be \"ppokit.timeline/1\""),
        "a history index is not a timeline");
    Check(Has(TimelineError("{\"schema\": \"ppokit.timeline/1\", \"recorded_episodes\": 1, \"snapshots\": []}"),
              "\"suite\" is missing"),
        "the suite is required");
    Check(Has(TimelineError(TimelineText("s", {"{\"update\": 0}"})), "snapshot 1: \"policy_sha256\" is missing"),
        "a snapshot without digest is refused");
    Check(Has(TimelineError(TimelineText("s", {Entry(0, 1.0, true, "7")})), "snapshot 1: \"replay\" must be a file name"),
        "a replay is a file name or null");
    Check(Has(TimelineError(TimelineText("s", {Entry(0, 1.0, true, "\"../../secret.ppkr\"")})),
              "must name a file beside timeline.json"),
        "a replay outside the folder is refused");
    std::string const noScore = "{\"update\": 0, \"policy_sha256\": \"ab\", \"replay\": null, \"mean_return\": null, "
                                "\"mean_length\": 1.0, \"passed\": true}";
    Check(Has(TimelineError(TimelineText("s", {noScore})), "snapshot 1: \"mean_return\" must be a number"),
        "a score is a number");
    std::string const noFlag = "{\"update\": 0, \"policy_sha256\": \"ab\", \"replay\": null, \"mean_return\": 1.0, "
                               "\"mean_length\": 1.0, \"passed\": 1}";
    Check(Has(TimelineError(TimelineText("s", {noFlag})), "snapshot 1: \"passed\" must be true or false"),
        "passed is a flag");
    Check(Has(TimelineError(TimelineText("s", {Entry(5, 1.0, true, "null"), Entry(5, 1.0, true, "null")})),
              "snapshot 2: update 5 does not follow update 5"),
        "two snapshots of the same update are refused");
}

void ReadsProjectFolders(fs::path const& root)
{
    fs::path const empty = root / "empty" / "checkpoints";
    editor::TimelineDocument const nothing = editor::ReadTimelineDocument(empty);
    Check(!nothing.HasHistory() && nothing.timelines.empty() && nothing.problems.empty(),
        "a project without checkpoints has no history, no timeline and no problem");

    fs::path const checkpoints = root / "full" / "checkpoints";
    for (std::uint64_t const update : {0, 5, 10})
    {
        KeepSnapshot(checkpoints, update, "policy-" + std::to_string(update));
    }
    WriteText(runtime::TimelineFolder(checkpoints, "validation") / runtime::TimelineFile,
        TimelineText("validation", {Entry(0, -0.5, false, "\"00000000.ppkr\""), Entry(5, 1.0, true, "\"00000005.ppkr\"")}));
    std::vector<std::string> const kept = PolicyDigests(checkpoints);
    WriteText(runtime::TimelineFolder(checkpoints, "confirmation") / runtime::TimelineFile,
        TimelineText("confirmation", {Entry(0, 0.0, false, "null", kept[0]), Entry(5, 1.0, false, "null", kept[1]),
                                         Entry(10, 2.0, true, "null", kept[2])}));
    fs::create_directories(runtime::TimelineFolder(checkpoints, "unfinished"));
    editor::TimelineDocument const document = editor::ReadTimelineDocument(checkpoints);
    Check(document.HasHistory() && document.history.every == 5 && document.history.updates.size() == 3,
        "the history is read as the trainer reads it, with the period its index records");
    Check(document.timelines.size() == 2 && document.timelines[0].suite == "confirmation"
            && document.timelines[1].suite == "validation" && document.problems.empty(),
        "the timelines are read, sorted by suite; a folder without timeline.json is no timeline and no problem");
    editor::Timeline const* const validation = editor::FindTimeline(document, "validation");
    Check(validation != nullptr && validation->snapshots[1].replay
            == runtime::TimelineFolder(checkpoints, "validation") / "00000005.ppkr",
        "the replay of a snapshot is in the folder of its suite");
    Check(editor::FindTimeline(document, "other") == nullptr, "a suite without timeline is not found");
    editor::TimelineSources const sources{{{"validation", "cd"}, {"confirmation", "cd"}}, std::string()};
    Check(validation != nullptr
            && editor::CheckTimeline(document.history, *validation, sources) == editor::TimelineStaleness::HistoryChanged,
        "a timeline that misses a snapshot of the history is outdated");
    Check(editor::CheckTimeline(document.history, *editor::FindTimeline(document, "confirmation"), sources)
            == editor::TimelineStaleness::Current,
        "a timeline with the snapshots of the history, the suite and the task is up to date");
    // A build in progress or interrupted: its staging folder holds a timeline.json, and is not a timeline.
    WriteText(checkpoints / runtime::TimelineFolderName / ".stage-validation" / runtime::TimelineFile,
        TimelineText("validation", {}));
    WriteText(checkpoints / runtime::TimelineFolderName / ".replaced-confirmation" / runtime::TimelineFile,
        TimelineText("confirmation", {}));
    Check(editor::ReadTimelineDocument(checkpoints).timelines.size() == 2,
        "the staging and set-aside folders of a build are not timelines");

    // A damaged timeline is said, the rest still read; a damaged index is a cache the folders replace.
    WriteText(runtime::TimelineFolder(checkpoints, "validation") / runtime::TimelineFile, "{\"schema\": 3");
    fs::remove_all(runtime::HistoryFolder(checkpoints));
    WriteText(runtime::HistoryFolder(checkpoints) / runtime::HistoryIndexFile, "not json");
    for (std::uint64_t const update : {0, 20})
    {
        WriteText(runtime::HistorySnapshotFolder(checkpoints, update) / runtime::HistoryPolicyFile, "policy");
        WriteText(runtime::HistorySnapshotFolder(checkpoints, update) / runtime::HistoryContextFile, "{}");
    }
    fs::create_directories(runtime::HistoryFolder(checkpoints) / ".stage-00000030");
    fs::create_directories(runtime::HistorySnapshotFolder(checkpoints, 40)); // no policy: incomplete
    WriteText(runtime::HistorySnapshotFolder(checkpoints, 50) / runtime::HistoryPolicyFile, "policy"); // no context
    // Names the trainer does not read as snapshots: the Studio does not count them either.
    for (char const* name : {"60", "070", ".replaced-00000080"})
    {
        WriteText(runtime::HistoryFolder(checkpoints) / name / runtime::HistoryPolicyFile, "policy");
        WriteText(runtime::HistoryFolder(checkpoints) / name / runtime::HistoryContextFile, "{}");
    }
    editor::TimelineDocument const damaged = editor::ReadTimelineDocument(checkpoints);
    Check(damaged.problems.size() == 1 && Has(damaged.problems[0], "The timeline of 'validation'")
            && Has(damaged.problems[0], "build it again"),
        "a timeline that does not read is a problem in plain words; a damaged index is not");
    Check(damaged.history.updates == std::vector<std::uint64_t>({0, 20}) && damaged.history.policySha256.size() == 2
            && damaged.history.policySha256[0].size() == 64,
        "without a readable index, the snapshot folders are read as the trainer reads them (canonical names, policy "
        "and context; digests computed)");
    Check(damaged.timelines.size() == 1 && damaged.timelines[0].suite == "confirmation",
        "the timelines that read are still there");

    fs::remove(runtime::HistoryFolder(checkpoints) / runtime::HistoryIndexFile);
    Check(editor::ReadTimelineDocument(checkpoints).problems.size() == 1,
        "a missing index is not a problem: the folders are the history");
}

/**
 * @brief The Studio reads the history as the trainer does: an index left stale by a failed
 *        rewrite (a later snapshot, or a snapshot of the same update kept again with a policy
 *        of the same size) never makes a timeline built from the folders look outdated.
 */
void TrustsTheFoldersOverAStaleIndex(fs::path const& root)
{
    fs::path const checkpoints = root / "stale" / "checkpoints";
    KeepSnapshot(checkpoints, 0, "policy-0");
    KeepSnapshot(checkpoints, 5, "policy-5");
    std::string const written = ReadFile(runtime::HistoryFolder(checkpoints) / runtime::HistoryIndexFile);

    // Update 5 kept again by a resumed run (a policy of the same size), and the index rewrite failed.
    KeepSnapshot(checkpoints, 5, "policy-X");
    RestoreIndex(checkpoints, written, 5);
    editor::TimelineDocument const replaced = editor::ReadTimelineDocument(checkpoints);
    Check(replaced.problems.empty() && replaced.history.updates == std::vector<std::uint64_t>({0, 5})
            && replaced.history.policySha256 == PolicyDigests(checkpoints),
        "an index older than a policy it lists is stale: the digests are those of the policies on disk");

    // Then update 10, and that index rewrite failed too.
    KeepSnapshot(checkpoints, 10, "policy-10");
    RestoreIndex(checkpoints, written, 10);
    editor::TimelineDocument const document = editor::ReadTimelineDocument(checkpoints);
    Check(document.problems.empty() && document.history.updates == std::vector<std::uint64_t>({0, 5, 10})
            && document.history.policySha256 == PolicyDigests(checkpoints),
        "an index that misses a snapshot is stale: the snapshot folders are the history");

    editor::Timeline built;
    built.suite = "validation";
    for (runtime::HistorySnapshot const& snapshot : runtime::ScanHistory(checkpoints).snapshots)
    {
        editor::TimelineSnapshot played;
        played.update = snapshot.update;
        played.policySha256 = snapshot.policySha256;
        built.snapshots.push_back(played);
    }
    Check(editor::CheckTimeline(document.history, built, editor::TimelineSources{})
            == editor::TimelineStaleness::Current,
        "a timeline built from the folders is current, whatever the stale index says");
}

/** @brief A timeline of updates 0 and 5 with these policy digests, played from `suite` and `task`. */
editor::Timeline Played(std::optional<std::string> suite, std::optional<std::string> task, std::string const& second)
{
    editor::Timeline timeline;
    timeline.suite = "validation";
    timeline.suiteSha256 = std::move(suite);
    timeline.taskContract = std::move(task);
    timeline.snapshots.resize(2);
    timeline.snapshots[0].update = 0;
    timeline.snapshots[0].policySha256 = "p0";
    timeline.snapshots[1].update = 5;
    timeline.snapshots[1].policySha256 = second;
    return timeline;
}

void TellsAnOutdatedTimeline()
{
    using Staleness = editor::TimelineStaleness;
    editor::HistorySummary history;
    history.updates = {0, 5};
    history.policySha256 = {"p0", "p5"};
    editor::TimelineSources const now{{{"validation", "suite-now"}}, std::string("task@2")};
    Check(editor::CheckTimeline(history, Played("suite-now", "task@2", "p5"), now) == Staleness::Current,
        "a timeline played from the snapshots, the suite and the task of now is current");
    Check(editor::CheckTimeline(history, Played("suite-now", "task@2", "p5-before-resume"), now) == Staleness::PolicyChanged,
        "a snapshot of the same update but another policy makes the timeline outdated");
    Check(editor::CheckTimeline(history, Played("suite-before", "task@2", "p5"), now) == Staleness::SuiteChanged,
        "an edited suite makes the timeline outdated");
    Check(editor::CheckTimeline(history, Played("suite-now", "task@1", "p5"), now) == Staleness::TaskChanged,
        "another task contract makes the timeline outdated");
    Check(editor::CheckTimeline(history, Played(std::nullopt, "task@2", "p5"), now) == Staleness::Unverifiable
            && editor::CheckTimeline(history, Played("suite-now", std::nullopt, "p5"), now) == Staleness::Unverifiable,
        "a timeline that does not say what it played from cannot be checked, and is outdated");
    Check(editor::CheckTimeline(history, Played(std::nullopt, std::nullopt, "p5"), editor::TimelineSources{})
            == Staleness::Current,
        "what the Studio does not know is not compared");
    editor::HistorySummary unknown = history;
    unknown.policySha256 = {"", ""};
    Check(editor::CheckTimeline(unknown, Played("suite-now", "task@2", "other"), now) == Staleness::Current,
        "a digest the history does not give is not compared");
    history.updates = {0, 10};
    Check(editor::CheckTimeline(history, Played("suite-before", "task@1", "p5"), now) == Staleness::HistoryChanged,
        "other updates come first: the training went on");

    Check(editor::DescribeStaleness(Staleness::Current, "validation").empty(), "a current timeline needs no sentence");
    Check(editor::DescribeStaleness(Staleness::HistoryChanged, "validation")
            == "The training kept snapshots this timeline does not show.",
        "the history changed");
    Check(Has(editor::DescribeStaleness(Staleness::SuiteChanged, "validation"),
              "The suite 'validation' changed since this timeline was built"),
        "the suite changed: " + editor::DescribeStaleness(Staleness::SuiteChanged, "validation"));
    for (Staleness const staleness : {Staleness::PolicyChanged, Staleness::TaskChanged, Staleness::Unverifiable})
    {
        Check(!editor::DescribeStaleness(staleness, "validation").empty(), "every reason is told");
    }
}

void SaysWhereItClicked()
{
    editor::Timeline const passing = Scores("validation", {-0.5, -0.28, 1.0625, 1.8}, {false, false, true, true});
    Check(editor::FirstPassing(passing) == std::optional<std::size_t>(2), "the first passing snapshot is found");
    Check(editor::DescribeClick(passing)
            == "It clicked at update 10: the first snapshot that passes 'validation' (mean return 1.06, up from -0.28 "
               "at update 5).",
        "the first snapshot that passes is where it clicked: " + editor::DescribeClick(passing));
    for (double const before : {1.0, 1.00001})
        Check(Has(editor::DescribeClick(Scores("validation", {before, 1.0}, {false, true})),
                  "(mean return 1, the same as at update 0)"),
            "two scores that read the same are not up: "
                + editor::DescribeClick(Scores("validation", {before, 1.0}, {false, true})));
    Check(Has(editor::DescribeClick(Scores("validation", {2.0, 1.0}, {false, true})), "(mean return 1, down from 2 at update 0)"),
        "a lower score that passes is down");

    editor::Timeline const rising = Scores("validation", {-0.6, -0.3, 1.1, 1.0, 1.8}, {false, false, false, false, false});
    Check(editor::BiggestJump(rising) == std::optional<std::size_t>(2), "the biggest rise is found");
    Check(editor::DescribeClick(rising)
            == "No snapshot passes 'validation' yet. The biggest jump is between updates 5 and 10: the mean return "
               "goes from -0.3 to 1.1.",
        "without a passing snapshot, the biggest jump is told: " + editor::DescribeClick(rising));

    editor::Timeline const falling = Scores("v", {1.0, 0.5, 0.5}, {false, false, false});
    Check(!editor::BiggestJump(falling).has_value(), "a score that never rises has no jump");
    Check(editor::DescribeClick(falling) == "No snapshot passes 'v' yet, and the mean return never rises from one "
                                            "snapshot to the next.",
        "a score that never rises is said so: " + editor::DescribeClick(falling));

    editor::Timeline const already = Scores("v", {2.0, 2.5}, {true, true});
    Check(Has(editor::DescribeClick(already), "The first snapshot (update 0) already passes 'v'"),
        "a suite passed from the start is said so: " + editor::DescribeClick(already));
    editor::Timeline const single = Scores("v", {0.0}, {false});
    Check(Has(editor::DescribeClick(single), "Only one snapshot so far (update 0)"),
        "one snapshot is too few: " + editor::DescribeClick(single));
    Check(editor::DescribeClick(editor::Timeline{}).empty() && !editor::FirstPassing(editor::Timeline{}).has_value(),
        "an empty timeline has nothing to say");
    editor::Timeline const tie = Scores("v", {0.0, 1.0, 1.0, 2.0}, {false, false, false, false});
    Check(editor::BiggestJump(tie) == std::optional<std::size_t>(1), "on a tie, the earliest jump");
}

void ReadsProgress()
{
    Check(!editor::ReadTimelineProgress({"> ppokit-run timeline --project p"}).has_value(),
        "before the first suite there is no progress");
    std::vector<std::string> lines = {"> ppokit-run timeline --project p",
        "Timeline of 'pong_validation': 13 snapshots, 32 episodes each.", "update 0: mean return -0.625, not passed",
        "update 5: mean return -0.46875, not passed", "update budget: 3"};
    std::optional<editor::TimelineProgress> progress = editor::ReadTimelineProgress(lines);
    Check(progress && progress->suite == "pong_validation" && progress->done == 2 && progress->total == 13,
        "the suite, the snapshots played and their number are read from the console");
    lines.push_back("Timeline: /p/checkpoints/timeline/pong_validation/timeline.json");
    lines.push_back("Timeline of 'it's': 2 snapshots, 4 episodes each.");
    lines.push_back("update 0: mean return 1, passed");
    lines.push_back("update 5: mean return 1, passed");
    lines.push_back("update 9: mean return 1, passed");
    progress = editor::ReadTimelineProgress(lines);
    Check(progress && progress->suite == "it's" && progress->done == 2 && progress->total == 2,
        "the progress is that of the suite announced last, and never beyond its snapshots");
}

} // namespace

int main()
{
    fs::path const root = fs::temp_directory_path() / "ppokit_timeline_document_tests";
    fs::remove_all(root);
    ParsesTimeline();
    ReadsProjectFolders(root);
    TrustsTheFoldersOverAStaleIndex(root);
    TellsAnOutdatedTimeline();
    SaysWhereItClicked();
    ReadsProgress();
    fs::remove_all(root);
    if (failures != 0)
    {
        std::cerr << failures << " check(s) failed\n";
        return EXIT_FAILURE;
    }
    std::cout << "timeline document tests passed\n";
    return EXIT_SUCCESS;
}
