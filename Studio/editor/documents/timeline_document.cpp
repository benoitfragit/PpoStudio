// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file src/editor/timeline_document.cpp
 * @brief Reader of the learning history and of the timelines of a project (documented in the header).
 */
#include "ppokit/editor/timeline_document.hpp"

#include "ppokit/editor/number_text.hpp"
#include "ppokit/runtime/history.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <charconv>
#include <exception>
#include <fstream>
#include <iterator>
#include <optional>
#include <stdexcept>
#include <system_error>
#include <utility>

namespace ppokit::editor {
namespace {

namespace fs = std::filesystem;
using Json = nlohmann::json;

/** @brief Significant digits of a score in a sentence. */
constexpr int ScoreDigits = 3;
/** @brief Start of the line `ppokit-run timeline` writes when it begins a suite, up to the name. */
constexpr char ProgressSuitePrefix[] = "Timeline of '";
/** @brief What follows the name of the suite on that line, before the number of snapshots. */
constexpr char ProgressSuiteSeparator[] = "': ";
/** @brief Start of the line it writes for each snapshot played, and what follows the update. */
constexpr char ProgressSnapshotPrefix[] = "update ";
constexpr char ProgressSnapshotSeparator[] = ": mean return ";

[[noreturn]] void Fail(std::string const& source, std::string const& fault)
{
    throw std::runtime_error(source + ": " + fault);
}

/** @brief The JSON object of a file, or the reason it is not one. */
Json ParseObject(std::string const& text, std::string const& source)
{
    Json document = Json::parse(text, nullptr, false);
    if (document.is_discarded())
    {
        Fail(source, "not valid JSON (a file cut short or edited by hand?)");
    }
    if (!document.is_object())
    {
        Fail(source, "a JSON object is expected");
    }
    return document;
}

/** @brief The field `name` of `object`, which must be there. */
Json const& Field(Json const& object, char const* name, std::string const& source, std::string const& where)
{
    if (!object.is_object() || !object.contains(name))
    {
        Fail(source, where + "\"" + name + "\" is missing");
    }
    return object.at(name);
}

void RequireSchema(Json const& document, char const* schema, std::string const& source)
{
    Json const& found = Field(document, "schema", source, "");
    if (!found.is_string() || found.get<std::string>() != schema)
    {
        Fail(source, std::string("\"schema\" must be \"") + schema + "\"" + (found.is_string()
            ? ", it is \"" + found.get<std::string>() + "\" (written by another version?)" : std::string()));
    }
}

std::uint64_t WholeField(Json const& object, char const* name, std::string const& source, std::string const& where)
{
    Json const& value = Field(object, name, source, where);
    if (!value.is_number_unsigned())
    {
        Fail(source, where + "\"" + name + "\" must be a whole number, 0 or more");
    }
    return value.get<std::uint64_t>();
}

double NumberField(Json const& object, char const* name, std::string const& source, std::string const& where)
{
    Json const& value = Field(object, name, source, where);
    if (!value.is_number())
    {
        Fail(source, where + "\"" + name + "\" must be a number");
    }
    return value.get<double>();
}

std::string TextField(Json const& object, char const* name, std::string const& source, std::string const& where)
{
    Json const& value = Field(object, name, source, where);
    if (!value.is_string())
    {
        Fail(source, where + "\"" + name + "\" must be a text");
    }
    return value.get<std::string>();
}

/** @brief The text field `name` of `object` when it is there; nothing when it is not. */
std::optional<std::string> OptionalTextField(Json const& object, char const* name, std::string const& source)
{
    if (!object.contains(name))
    {
        return std::nullopt;
    }
    return TextField(object, name, source, "");
}

bool FlagField(Json const& object, char const* name, std::string const& source, std::string const& where)
{
    Json const& value = Field(object, name, source, where);
    if (!value.is_boolean())
    {
        Fail(source, where + "\"" + name + "\" must be true or false");
    }
    return value.get<bool>();
}

/** @brief The "snapshots" array of a document. */
Json const& SnapshotsOf(Json const& document, std::string const& source)
{
    Json const& snapshots = Field(document, "snapshots", source, "");
    if (!snapshots.is_array())
    {
        Fail(source, "\"snapshots\" must be a list");
    }
    return snapshots;
}

/** @brief "snapshot 3: ", the place of a fault in the messages (counted from 1). */
std::string SnapshotPlace(std::size_t index)
{
    return "snapshot " + std::to_string(index + 1) + ": ";
}

/** @brief Refuses an update that does not follow the previous one. */
void RequireIncreasing(std::optional<std::uint64_t> const& previous, std::uint64_t update, std::string const& source,
    std::string const& where)
{
    if (previous && update <= *previous)
    {
        Fail(source, where + "update " + std::to_string(update) + " does not follow update " + std::to_string(*previous)
            + " (the snapshots must be in update order)");
    }
}

/** @brief The replay a snapshot names: a file name beside timeline.json, or none for null. */
fs::path ReplayOf(Json const& snapshot, fs::path const& folder, std::string const& source, std::string const& where)
{
    Json const& replay = Field(snapshot, "replay", source, where);
    if (replay.is_null())
    {
        return {};
    }
    if (!replay.is_string() || replay.get<std::string>().empty())
    {
        Fail(source, where + "\"replay\" must be a file name, or null for a task without world");
    }
    fs::path const name = fs::u8path(replay.get<std::string>());
    if (name.filename() != name)
    {
        Fail(source, where + "\"replay\" must name a file beside timeline.json, not '" + replay.get<std::string>() + "'");
    }
    return folder / name;
}

TimelineSnapshot ParseSnapshot(Json const& entry, fs::path const& folder, std::string const& source,
    std::string const& where)
{
    TimelineSnapshot snapshot;
    snapshot.update = WholeField(entry, "update", source, where);
    snapshot.policySha256 = TextField(entry, "policy_sha256", source, where);
    snapshot.replay = ReplayOf(entry, folder, source, where);
    snapshot.meanReturn = NumberField(entry, "mean_return", source, where);
    snapshot.meanLength = NumberField(entry, "mean_length", source, where);
    snapshot.passed = FlagField(entry, "passed", source, where);
    return snapshot;
}

/** @brief The whole content of a file; nothing when it cannot be opened. */
std::optional<std::string> ReadText(fs::path const& file)
{
    std::ifstream stream(file, std::ios::binary);
    if (!stream)
    {
        return std::nullopt;
    }
    return std::string(std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>());
}

bool IsFile(fs::path const& file)
{
    std::error_code error;
    return fs::is_regular_file(file, error);
}

bool IsFolder(fs::path const& folder)
{
    std::error_code error;
    return fs::is_directory(folder, error);
}

/** @brief The sub-folders of `folder`, sorted by name; none when it cannot be listed. */
std::vector<fs::path> SubFolders(fs::path const& folder)
{
    std::vector<fs::path> found;
    std::error_code error;
    for (fs::directory_iterator entry(folder, error), end; !error && entry != end; entry.increment(error))
    {
        if (IsFolder(entry->path()))
        {
            found.push_back(entry->path());
        }
    }
    std::sort(found.begin(), found.end());
    return found;
}

/**
 * @brief Reads the history of a project into `document` as the trainer reads it
 *        (runtime::ReadHistory: its index while it still describes the snapshot folders, the
 *        folders otherwise); the reason when they cannot be read.
 */
void ReadHistoryInto(fs::path const& checkpoints, TimelineDocument& document)
{
    try
    {
        runtime::HistoryIndex const read = runtime::ReadHistory(checkpoints);
        HistorySummary history;
        history.every = read.every;
        for (runtime::HistorySnapshot const& snapshot : read.snapshots)
        {
            history.updates.push_back(snapshot.update);
            history.policySha256.push_back(snapshot.policySha256);
        }
        document.history = std::move(history);
    }
    catch (std::exception const& error)
    {
        document.problems.push_back(std::string("The learning history does not read. ") + error.what() + ".");
    }
}

/** @brief Reads the timeline of one suite folder into `document`, when it has one. */
void ReadTimelineInto(fs::path const& folder, TimelineDocument& document)
{
    fs::path const file = folder / runtime::TimelineFile;
    if (!IsFile(file))
    {
        return; // A folder a build did not finish: no timeline yet.
    }
    try
    {
        std::optional<std::string> const text = ReadText(file);
        if (!text)
        {
            Fail(file.string(), "the file cannot be opened");
        }
        document.timelines.push_back(ParseTimeline(*text, folder, file.string()));
    }
    catch (std::exception const& error)
    {
        document.problems.push_back("The timeline of '" + folder.filename().string() + "' does not read: build it again. "
            + error.what() + ".");
    }
}

bool SuiteBefore(Timeline const& left, Timeline const& right)
{
    return left.suite < right.suite;
}

std::string Score(double value)
{
    return GeneralText(value, ScoreDigits);
}

/** @brief "(return per episode 1.06, up from -0.28 at update 45)", or without the comparison for the first snapshot. */
std::string ScoreWithPrevious(Timeline const& timeline, std::size_t index)
{
    double const score = timeline.snapshots[index].meanReturn;
    std::string const shown = Score(score);
    if (index == 0) return "return per episode " + shown;
    TimelineSnapshot const& previous = timeline.snapshots[index - 1];
    std::string const before = Score(previous.meanReturn);
    // Compared as shown: what the reader sees is two texts.
    return "return per episode " + shown
        + (shown == before ? ", the same as" : (score > previous.meanReturn ? ", up from " : ", down from ") + before)
        + " at update " + std::to_string(previous.update);
}

std::string DescribeFirstPassing(Timeline const& timeline, std::size_t index)
{
    TimelineSnapshot const& snapshot = timeline.snapshots[index];
    if (index == 0)
    {
        return "The first snapshot (update " + std::to_string(snapshot.update) + ") already passes '" + timeline.suite
            + "' (return per episode " + Score(snapshot.meanReturn) + "): nothing to see click here.";
    }
    return "It clicked at update " + std::to_string(snapshot.update) + ": the first snapshot that passes '"
        + timeline.suite + "' (" + ScoreWithPrevious(timeline, index) + ").";
}

std::string DescribeBiggestJump(Timeline const& timeline, std::size_t index)
{
    TimelineSnapshot const& before = timeline.snapshots[index - 1];
    TimelineSnapshot const& after = timeline.snapshots[index];
    // Short enough for the line of the page: a sentence that wraps may be cut inside a number, after its dot.
    return "No snapshot passes '" + timeline.suite + "' yet. Biggest jump of the return per episode: "
        + Score(before.meanReturn) + " to " + Score(after.meanReturn) + ", updates " + std::to_string(before.update)
        + " to " + std::to_string(after.update) + ".";
}

/** @brief Whether `line` starts with `prefix`. */
bool StartsWith(std::string const& line, char const* prefix)
{
    return line.rfind(prefix, 0) == 0;
}

/** @brief The suite and its number of snapshots, from "Timeline of 'S': N snapshots, ...". */
std::optional<TimelineProgress> ProgressAnnounced(std::string const& line)
{
    if (!StartsWith(line, ProgressSuitePrefix))
    {
        return std::nullopt;
    }
    std::size_t const nameStart = std::char_traits<char>::length(ProgressSuitePrefix);
    std::size_t const nameEnd = line.rfind(ProgressSuiteSeparator);
    if (nameEnd == std::string::npos || nameEnd < nameStart)
    {
        return std::nullopt;
    }
    TimelineProgress progress;
    progress.suite = line.substr(nameStart, nameEnd - nameStart);
    char const* const number = line.data() + nameEnd + std::char_traits<char>::length(ProgressSuiteSeparator);
    if (std::from_chars(number, line.data() + line.size(), progress.total).ec != std::errc())
    {
        return std::nullopt;
    }
    return progress;
}

/** @brief Whether `line` reports a snapshot played ("update 10: mean return ..."). */
bool ReportsSnapshot(std::string const& line)
{
    return StartsWith(line, ProgressSnapshotPrefix) && line.find(ProgressSnapshotSeparator) != std::string::npos;
}

} // namespace

Timeline ParseTimeline(std::string const& text, fs::path const& folder, std::string const& source)
{
    Json const document = ParseObject(text, source);
    RequireSchema(document, runtime::TimelineSchema, source);
    Timeline timeline;
    timeline.suite = TextField(document, "suite", source, "");
    timeline.recordedEpisodes = WholeField(document, "recorded_episodes", source, "");
    timeline.suiteSha256 = OptionalTextField(document, "suite_sha256", source);
    timeline.taskContract = OptionalTextField(document, "task_contract", source);
    Json const& snapshots = SnapshotsOf(document, source);
    std::optional<std::uint64_t> previous;
    for (std::size_t index = 0; index < snapshots.size(); ++index)
    {
        std::string const where = SnapshotPlace(index);
        TimelineSnapshot snapshot = ParseSnapshot(snapshots[index], folder, source, where);
        RequireIncreasing(previous, snapshot.update, source, where);
        previous = snapshot.update;
        timeline.snapshots.push_back(std::move(snapshot));
    }
    return timeline;
}

TimelineDocument ReadTimelineDocument(fs::path const& checkpoints)
{
    TimelineDocument document;
    ReadHistoryInto(checkpoints, document);
    for (fs::path const& folder : SubFolders(checkpoints / runtime::TimelineFolderName))
    {
        // A build in progress or interrupted: its staging folder is not a timeline yet.
        if (!runtime::IsSideFolderName(folder.filename().string()))
        {
            ReadTimelineInto(folder, document);
        }
    }
    std::sort(document.timelines.begin(), document.timelines.end(), SuiteBefore);
    return document;
}

Timeline const* FindTimeline(TimelineDocument const& document, std::string const& suite)
{
    for (Timeline const& timeline : document.timelines)
    {
        if (timeline.suite == suite)
        {
            return &timeline;
        }
    }
    return nullptr;
}

TimelineStaleness CheckTimeline(HistorySummary const& history, Timeline const& timeline, TimelineSources const& sources)
{
    if (history.updates.size() != timeline.snapshots.size())
    {
        return TimelineStaleness::HistoryChanged;
    }
    for (std::size_t index = 0; index < history.updates.size(); ++index)
    {
        if (history.updates[index] != timeline.snapshots[index].update)
        {
            return TimelineStaleness::HistoryChanged;
        }
    }
    for (std::size_t index = 0; index < history.policySha256.size() && index < timeline.snapshots.size(); ++index)
    {
        std::string const& kept = history.policySha256[index];
        if (!kept.empty() && kept != timeline.snapshots[index].policySha256)
        {
            return TimelineStaleness::PolicyChanged;
        }
    }
    auto const suite = sources.suiteSha256.find(timeline.suite);
    bool const suiteKnown = suite != sources.suiteSha256.end();
    if ((suiteKnown && !timeline.suiteSha256) || (sources.taskContract && !timeline.taskContract))
    {
        return TimelineStaleness::Unverifiable;
    }
    if (suiteKnown && suite->second != *timeline.suiteSha256)
    {
        return TimelineStaleness::SuiteChanged;
    }
    if (sources.taskContract && *sources.taskContract != *timeline.taskContract)
    {
        return TimelineStaleness::TaskChanged;
    }
    return TimelineStaleness::Current;
}

std::string DescribeStaleness(TimelineStaleness staleness, std::string const& suite)
{
    switch (staleness)
    {
    case TimelineStaleness::Current:
        return {};
    case TimelineStaleness::HistoryChanged:
        return "The training kept snapshots this timeline does not show.";
    case TimelineStaleness::PolicyChanged:
        return "A snapshot of the history is no longer the policy this timeline played (the run was resumed from an "
               "earlier save and kept that update again).";
    case TimelineStaleness::SuiteChanged:
        return "The suite '" + suite + "' changed since this timeline was built: its scores and pass marks are those "
            "of the former suite.";
    case TimelineStaleness::TaskChanged:
        return "The task changed since this timeline was built (its contract differs).";
    case TimelineStaleness::Unverifiable:
        return "This timeline does not say which suite and task it played, so it cannot be checked.";
    }
    return {};
}

std::optional<std::size_t> FirstPassing(Timeline const& timeline)
{
    for (std::size_t index = 0; index < timeline.snapshots.size(); ++index)
    {
        if (timeline.snapshots[index].passed)
        {
            return index;
        }
    }
    return std::nullopt;
}

std::optional<std::size_t> BiggestJump(Timeline const& timeline)
{
    std::optional<std::size_t> best;
    double rise = 0.0;
    for (std::size_t index = 1; index < timeline.snapshots.size(); ++index)
    {
        double const step = timeline.snapshots[index].meanReturn - timeline.snapshots[index - 1].meanReturn;
        if (step > rise)
        {
            rise = step;
            best = index;
        }
    }
    return best;
}

std::string DescribeClick(Timeline const& timeline)
{
    if (timeline.snapshots.empty())
    {
        return {};
    }
    if (std::optional<std::size_t> const passing = FirstPassing(timeline))
    {
        return DescribeFirstPassing(timeline, *passing);
    }
    if (std::optional<std::size_t> const jump = BiggestJump(timeline))
    {
        return DescribeBiggestJump(timeline, *jump);
    }
    if (timeline.snapshots.size() == 1)
    {
        return "Only one snapshot so far (update " + std::to_string(timeline.snapshots.front().update)
            + "), and it does not pass '" + timeline.suite + "': train longer to see the policy change.";
    }
    return "No snapshot passes '" + timeline.suite
        + "' yet, and the return per episode never rises from one snapshot to the next.";
}

std::optional<TimelineProgress> ReadTimelineProgress(std::vector<std::string> const& lines)
{
    std::optional<TimelineProgress> progress;
    for (std::string const& line : lines)
    {
        if (std::optional<TimelineProgress> announced = ProgressAnnounced(line))
        {
            progress = std::move(announced);
        }
        else if (progress && ReportsSnapshot(line) && progress->done < progress->total)
        {
            ++progress->done;
        }
    }
    return progress;
}

} // namespace ppokit::editor
