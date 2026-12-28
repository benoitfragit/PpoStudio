// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#include "ppokit/editor/seed_trial.hpp"

#include "ppokit/editor/number_text.hpp"
#include "ppokit/editor/seed_comparison.hpp"
#include "ppokit/schema/json_count.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <charconv>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <system_error>
#include <vector>

namespace ppokit::editor {
namespace {

namespace fs = std::filesystem;
using Json = nlohmann::ordered_json;
using schema::detail::CountOf;
using schema::detail::CountOr;

constexpr char TrialPrefix[] = "trial-";
constexpr char CurrentName[] = "current";
constexpr char TriedName[] = "tried";
constexpr int ShownDigits = 4;

/** @brief Number of a spec file `trial-N.json`; 0 for any other file. */
std::size_t TrialNumber(fs::path const& file)
{
    std::string const stem = file.stem().u8string();
    std::string const prefix = TrialPrefix;
    if (file.extension() != ".json" || stem.rfind(prefix, 0) != 0) return 0;
    std::size_t number = 0;
    char const* const end = stem.data() + stem.size();
    auto const read = std::from_chars(stem.data() + prefix.size(), end, number);
    return read.ec == std::errc() && read.ptr == end ? number : 0;
}

/** @brief Numbers of the trials there, the last one first. */
std::vector<std::size_t> TrialNumbers(fs::path const& folder)
{
    std::vector<std::size_t> numbers;
    std::error_code error;
    for (fs::directory_iterator entry(folder, error), end; !error && entry != end; entry.increment(error))
        if (std::size_t const number = TrialNumber(entry->path()); number != 0) numbers.push_back(number);
    std::sort(numbers.rbegin(), numbers.rend());
    return numbers;
}

fs::path TrialPath(fs::path const& checkpoints, std::size_t number)
{
    return checkpoints / SeedTrialFolderName / (TrialPrefix + std::to_string(number) + ".json");
}

Json ReadJson(fs::path const& file)
{
    std::ifstream in(file, std::ios::binary);
    return Json::parse(in);
}

Json Written(core::PpoParameter parameter, double value)
{
    core::PpoParameterSpec const& spec = core::SpecOf(parameter);
    if (spec.choices != nullptr) return spec.choices[static_cast<std::size_t>(value)];
    if (spec.integral) return static_cast<std::uint64_t>(value);
    return value;
}

double ReadValue(core::PpoParameter parameter, Json const& value)
{
    if (!value.is_string()) return value.get<double>();
    return static_cast<double>(core::FindChoice(parameter, value.get<std::string>()).value());
}

SeedTrial ReadTrial(Json const& spec)
{
    SeedTrial trial;
    Json const& current = spec.at("settings").at(0).at("ppo");
    if (!current.is_object() || current.empty()) throw std::runtime_error("a trial changes one setting");
    Json const& tried = spec.at("settings").at(1).at("ppo");
    std::string const name = current.begin().key();
    trial.parameter = core::FindPpoParameter(name).value();
    trial.current = ReadValue(trial.parameter, current.at(name));
    trial.tried = ReadValue(trial.parameter, tried.at(name));
    trial.updates = CountOf<std::uint64_t>(spec.at("updates"));
    trial.seeds = spec.at("seeds").size();
    trial.firstSeed = CountOf<std::uint64_t>(spec.at("seeds").at(0));
    trial.suite = spec.at("suite").get<std::string>();
    trial.speed = spec.value("rank_by", std::string()) == FirstPassUpdate;
    return trial;
}

std::optional<std::string> Bytes(fs::path const& file)
{
    std::ifstream in(file, std::ios::binary);
    std::ostringstream text;
    // A folder opens on some systems and fails when read: it has no text either.
    if (!in || !(text << in.rdbuf())) return std::nullopt;
    return text.str();
}

/** @brief A count of the summary ("failed", "never_passed") for one of the two values; 0 when absent. */
std::size_t CountOf(Json const& summary, char const* settings, char const* key)
{
    for (Json const& configuration : summary.at("configurations"))
        if (configuration.at("settings") == settings) return CountOr(configuration, key, std::size_t{0});
    return 0;
}

std::string Seeds(std::size_t count)
{
    return std::to_string(count) + (count == 1 ? " seed" : " seeds");
}

/** @brief Whether both values failed in every training, or never passed the suite: equal, and nothing learned. */
bool NothingToCompare(SeedTrialResult const& result)
{
    std::size_t const seeds = result.trial.seeds;
    return result.failedCurrent + result.neverCurrent >= seeds && result.failedTried + result.neverTried >= seeds;
}

/** @brief One trial by itself: its settings and what its summary says. */
SeedTrialResult ReadResult(fs::path const& spec)
{
    SeedTrialResult result;
    result.state = SeedTrialResult::State::Unfinished;
    result.folder = spec.parent_path() / (spec.stem().u8string() + ".sweep");
    try
    {
        result.trial = ReadTrial(ReadJson(spec));
        fs::path const file = result.folder / "summary.json";
        if (!fs::is_regular_file(file)) return result;
        Json const summary = ReadJson(file);
        Json const& row = summary.at("reference").at("comparisons").at(0);
        result.metric = summary.at("rank_by").get<std::string>();
        if (row.contains("not_carried_out"))
        {
            result.notCarriedOut = CountOf<std::size_t>(row.at("not_carried_out"));
            result.state = SeedTrialResult::State::NotCompared;
            return result;
        }
        result.failedCurrent = CountOf(summary, CurrentName, "failed");
        result.failedTried = CountOf(summary, TriedName, "failed");
        result.neverCurrent = CountOf(summary, CurrentName, "never_passed");
        result.neverTried = CountOf(summary, TriedName, "never_passed");
        result.better = CountOf<std::size_t>(row.at("better"));
        result.worse = CountOf<std::size_t>(row.at("worse"));
        result.equal = CountOf<std::size_t>(row.at("equal"));
        if (row.at("median_difference").is_number()) result.medianDifference = row.at("median_difference").get<double>();
        result.pValue = row.at("adjusted_p_value").get<double>();
        std::string const verdict = row.at("verdict").get<std::string>();
        result.state = verdict == "better" ? SeedTrialResult::State::Better
            : verdict == "worse"           ? SeedTrialResult::State::Worse
                                           : SeedTrialResult::State::NoDifference;
        if (NothingToCompare(result)) result.state = SeedTrialResult::State::NothingToCompare;
    }
    catch (std::exception const&)
    {
        result.state = SeedTrialResult::State::Unfinished;
    }
    return result;
}

bool SameQuestion(SeedTrial const& a, SeedTrial const& b)
{
    return a.parameter == b.parameter && a.current == b.current && a.tried == b.tried && a.updates == b.updates
        && a.suite == b.suite && a.speed == b.speed;
}

/** @brief Whether every seed of `later` comes after those of `first`: only then is it new evidence. */
bool OnNewerSeeds(SeedTrial const& later, SeedTrial const& first)
{
    return later.firstSeed >= first.firstSeed + first.seeds;
}

bool Concludes(SeedTrialResult::State state)
{
    using State = SeedTrialResult::State;
    return state == State::Better || state == State::Worse || state == State::NoDifference;
}

/** @brief The suite named `name` in a folder of suites, whatever its file is called; empty when absent. */
std::string SuiteText(fs::path const& folder, std::string const& name)
{
    std::error_code error;
    for (fs::directory_iterator entry(folder, error), end; !error && entry != end; entry.increment(error))
    {
        if (entry->path().extension() != ".json") continue;
        Json const suite = Json::parse(Bytes(entry->path()).value_or(""), nullptr, false);
        if (suite.is_object() && suite.contains("suite") && suite.at("suite") == name) return suite.dump();
    }
    return {};
}

/** @brief Whether two versions of a file, or of the trial's suite in a folder of suites, say the same. */
bool SameInput(fs::path const& a, fs::path const& b, SeedTrial const& trial)
{
    std::error_code error;
    if (fs::is_directory(a, error) || fs::is_directory(b, error)) return SuiteText(a, trial.suite) == SuiteText(b, trial.suite);
    // Libraries are large: their sizes often tell enough.
    std::error_code missing;
    std::uintmax_t const size = fs::file_size(a, missing);
    if (!missing && size != fs::file_size(b, error) && !error) return false;
    return Bytes(a) == Bytes(b);
}

/** @brief Whether `now` is training.json as the trial had it, with the value it tried. */
bool UsesTriedValue(fs::path const& now, fs::path const& then, SeedTrial const& trial)
{
    Json const current = Json::parse(Bytes(now).value_or(""), nullptr, false);
    Json before = Json::parse(Bytes(then).value_or(""), nullptr, false);
    if (!current.is_object() || !before.is_object()) return false;
    if (!before.contains("ppo")) before["ppo"] = Json::object();
    if (!before.at("ppo").is_object()) return false;
    before["ppo"][core::SpecOf(trial.parameter).name] = Written(trial.parameter, trial.tried);
    // The order of the keys does not matter.
    return nlohmann::json(current) == nlohmann::json(before);
}

/** @brief What this trial says, without whether it confirms another one. */
SeedTrialText Verdict(SeedTrialResult const& result, std::string const& name)
{
    using State = SeedTrialResult::State;
    bool const confirmation = result.earlier == State::Better;
    SeedTrial const& trial = result.trial;
    std::string const tried = SeedTrialValue(trial.parameter, trial.tried);
    std::string const current = SeedTrialValue(trial.parameter, trial.current);
    if (result.state == State::Unfinished)
        return {confirmation ? "The confirmation did not finish." : "The last trial did not finish.",
            "It was stopped, or ppokit-run refused it: the Console says why."};
    if (result.state == State::NotCompared)
        return {"No verdict: " + std::to_string(result.notCarriedOut) + " trainings did not end as planned.",
            "Read the run.log files in " + result.folder.u8string() + ", remove the cause, then start again."};
    if (result.state == State::NothingToCompare && result.failedCurrent == trial.seeds && result.failedTried == trial.seeds)
        return {"No verdict: every training failed, with both values.",
            "Read a run.log file in " + result.folder.u8string() + ": the cause is not this setting."};
    if (result.state == State::NothingToCompare)
        return {"No verdict: no training passed '" + trial.suite + "' within " + std::to_string(trial.updates) + " updates.",
            "Nothing tells which value is faster. Train longer, or compare the score at the end."};
    std::string const outdated = result.outdated ? "Measured before the last changes to the project. "
        : result.inUse                            ? "Your settings now use " + tried + ". "
                                                  : "";
    std::string detail = outdated + "Better on " + std::to_string(result.better) + ", worse on " + std::to_string(result.worse)
        + ", equal on " + std::to_string(result.equal) + " of " + Seeds(trial.seeds) + " (";
    detail += trial.speed ? "first update at which '" + trial.suite + "' passes, within " + std::to_string(trial.updates) + " updates"
                          : result.metric + " on '" + trial.suite + "' after " + std::to_string(trial.updates) + " updates";
    if (result.medianDifference) detail += ", median difference " + GeneralText(*result.medianDifference, ShownDigits);
    detail += "; p " + GeneralText(result.pValue, 3) + "). ";
    if (result.failedCurrent + result.failedTried != 0)
        detail += "Trainings that failed: " + std::to_string(result.failedTried) + " with " + tried + ", "
            + std::to_string(result.failedCurrent) + " with " + current
            + (trial.speed ? ". A failure counts like a training that never passes. " : ". A failure is worse than any score. ");
    if (trial.speed)
        detail += "It passed in " + std::to_string(trial.seeds - result.failedTried - result.neverTried) + " of "
            + std::to_string(trial.seeds) + " trainings with " + tried + ", in "
            + std::to_string(trial.seeds - result.failedCurrent - result.neverCurrent) + " with " + current + ". ";
    if (result.equal == trial.seeds && trial.speed)
        return {"No difference in speed shown between " + name + " " + tried + " and " + current + ".",
            detail + (result.neverCurrent + result.neverTried == 0
                    ? "A suite that runs more often during training can show a smaller difference."
                    : "A seed that passes with neither value says nothing: train longer.")};
    if (result.equal == trial.seeds)
        return {name + " " + tried + " and " + current + " gave the same scores.",
            detail + "Either this setting changes nothing in this project, or the suite cannot tell them apart. More seeds "
                     "will not help: try another setting, a longer training or a harder suite."};
    if (result.state == State::Better)
        return {name + " " + tried + (trial.speed ? " learns faster than " : " is better than ") + current + ".",
            detail + (result.outdated ? "Try it again on the project as it is now."
                    : confirmation    ? "Seeds that had no part in choosing it agree."
                    : result.earlier != State::None
                    ? "But the trial before, on other seeds, did not show it: confirm it on new seeds before you keep it."
                    : "A value picked because it won may only have been lucky: confirm it on new seeds before you keep it.")};
    if (result.state == State::Worse)
        return {name + " " + tried + (trial.speed ? " learns more slowly than " : " is worse than ") + current + ".", detail + "Keep " + current + "."};
    return {"No difference shown between " + name + " " + tried + " and " + current + ".",
        detail + (confirmation ? "The first gain may have been luck: keep " + current + ", or try again with more seeds: they will be new ones."
                               : "Luck could explain this. It does not mean that they are equal: more seeds can show a smaller difference.")};
}

} // namespace

bool CanTry(core::PpoParameter parameter) noexcept
{
    return parameter != core::PpoParameter::Seed && parameter != core::PpoParameter::RolloutSteps;
}

std::string SeedTrialProblem(SeedTrial const& trial)
{
    if (trial.suite.empty()) return "Add an evaluation suite first (Evaluation page): it gives the scores.";
    if (!core::AcceptsValue(trial.parameter, trial.tried)) return "This value is outside the range of the setting.";
    if (trial.current == trial.tried) return "Choose a value to try that differs from the current one.";
    if (trial.updates == 0) return "Each training needs at least one update.";
    if (trial.speed && trial.updates < trial.suiteInterval)
        return "This suite runs every " + std::to_string(trial.suiteInterval)
            + " updates during training: give each training at least as many.";
    if (std::size_t const fewest = FewestSeedsToConclude(1); trial.seeds < fewest)
        return "Fewer than " + Seeds(fewest) + " cannot tell a difference from luck.";
    return {};
}

std::string SeedTrialSpec(SeedTrial const& trial)
{
    std::string const name = core::SpecOf(trial.parameter).name;
    Json seeds = Json::array();
    for (std::size_t index = 0; index < trial.seeds; ++index) seeds.push_back(trial.firstSeed + index);
    Json const settings = Json::array({Json{{"name", CurrentName}, {"ppo", Json{{name, Written(trial.parameter, trial.current)}}}},
        Json{{"name", TriedName}, {"ppo", Json{{name, Written(trial.parameter, trial.tried)}}}}});
    Json spec{{"schema", "ppokit.sweep/1"}, {"updates", trial.updates}, {"seeds", seeds}, {"suite", trial.suite},
        {"settings", settings}, {"reference", Json{{"settings", CurrentName}}}};
    if (trial.speed) spec["rank_by"] = FirstPassUpdate;
    return spec.dump(2) + "\n";
}

fs::path NextSeedTrialPath(fs::path const& checkpoints)
{
    auto const numbers = TrialNumbers(checkpoints / SeedTrialFolderName);
    return TrialPath(checkpoints, numbers.empty() ? 1 : numbers.front() + 1);
}

SeedTrialResult ReadLastSeedTrial(fs::path const& checkpoints, std::vector<SeedTrialInput> const& inputs)
{
    auto const numbers = TrialNumbers(checkpoints / SeedTrialFolderName);
    if (numbers.empty()) return {};
    SeedTrialResult result = ReadResult(TrialPath(checkpoints, numbers.front()));
    for (SeedTrialInput const& input : inputs)
    {
        fs::path const then = result.folder / "base" / input.inCopy;
        if (SameInput(input.file, then, result.trial)) continue;
        if (input.inCopy.filename() == "training.json" && UsesTriedValue(input.file, then, result.trial)) result.inUse = true;
        else result.outdated = true;
    }
    result.unusedSeed = result.trial.firstSeed + result.trial.seeds;
    for (auto number = numbers.begin() + 1; number != numbers.end(); ++number)
    {
        SeedTrialResult const other = ReadResult(TrialPath(checkpoints, *number));
        result.unusedSeed = std::max(result.unusedSeed, other.trial.firstSeed + other.trial.seeds);
        if (result.earlier != SeedTrialResult::State::None || !Concludes(other.state)
            || !SameQuestion(other.trial, result.trial) || !OnNewerSeeds(result.trial, other.trial))
            continue;
        bool const sameProject = std::all_of(inputs.begin(), inputs.end(), [&](SeedTrialInput const& input) {
            return SameInput(other.folder / "base" / input.inCopy, result.folder / "base" / input.inCopy, result.trial);
        });
        if (sameProject) result.earlier = other.state;
    }
    return result;
}

std::optional<SeedTrial> ConfirmationTrial(SeedTrialResult const& result)
{
    using State = SeedTrialResult::State;
    bool const gain = result.state == State::Better && result.earlier != State::Better;
    bool const interrupted = result.state != State::None && !Concludes(result.state) && result.earlier == State::Better;
    if (result.outdated || !(gain || interrupted)) return std::nullopt;
    SeedTrial trial = result.trial;
    trial.firstSeed = result.unusedSeed;
    return trial;
}

std::string SeedTrialValue(core::PpoParameter parameter, double value)
{
    core::PpoParameterSpec const& spec = core::SpecOf(parameter);
    if (spec.choices != nullptr && value >= 0.0 && value < static_cast<double>(spec.choiceCount))
        return spec.choices[static_cast<std::size_t>(value)];
    return spec.integral ? FixedText(value, 0) : GeneralText(value, ShownDigits);
}

SeedTrialText DescribeSeedTrial(SeedTrialResult const& result, std::string const& name)
{
    if (result.state == SeedTrialResult::State::None) return {};
    SeedTrialText text = Verdict(result, name);
    if (result.earlier == SeedTrialResult::State::Better && Concludes(result.state))
        text.headline = (result.state == SeedTrialResult::State::Better ? "Confirmed on " : "Not confirmed on ")
            + std::to_string(result.trial.seeds) + " new seeds. " + text.headline;
    return text;
}

SeedTrialProgress ParseSeedTrialProgress(std::vector<std::string> const& lines)
{
    SeedTrialProgress progress;
    for (std::string const& line : lines)
    {
        unsigned long long total = 0;
        if (std::sscanf(line.c_str(), "Sweep: %llu runs", &total) == 1) progress.total = static_cast<std::size_t>(total);
        else if (line.rfind("  done  ", 0) == 0 || line.rfind("  failed ", 0) == 0) ++progress.done;
    }
    return progress;
}

} // namespace ppokit::editor
