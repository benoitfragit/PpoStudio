// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Tools/run/run_options.cpp
 * @brief The options of ppokit-run, one row for each, and the refusals of a command line.
 */
#include "run_options.hpp"

#include "ppokit/runtime/history.hpp"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <iterator>
#include <limits>
#include <ostream>

namespace ppokit::tools {
namespace {

namespace fs = std::filesystem;

std::uint64_t ReadCount(std::string const& option, std::string const& text)
{
    std::uint64_t count = 0;
    auto const parsed = std::from_chars(text.data(), text.data() + text.size(), count);
    if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size() || count == 0)
        throw UsageError(option + " requires a positive 64-bit integer: '" + text + "'");
    return count;
}

double ReadDouble(std::string const& option, std::string const& text)
{
    if (text.empty() || std::isspace(static_cast<unsigned char>(text.front()))
        || std::isspace(static_cast<unsigned char>(text.back())))
    {
        throw UsageError(option + " requires one finite number: '" + text + "'");
    }
    std::size_t consumed = 0;
    double value = 0.0;
    try
    {
        value = std::stod(text, &consumed);
    }
    catch (std::exception const&)
    {
        throw UsageError(option + " requires one finite number: '" + text + "'");
    }
    if (consumed != text.size() || !std::isfinite(value))
    {
        throw UsageError(option + " requires one finite number: '" + text + "'");
    }
    return value;
}

/** @brief The commands ParseOptions reads, as a set of bits. */
enum CommandSet : unsigned
{
    TrainCommand = 1U,
    EvalCommand = 2U,
    PlayCommand = 4U,
    TimelineCommand = 8U,
    TransferCommand = 16U,
    BenchCommand = 32U,
    DemonstrateCommand = 64U,
    ImproveCommand = 128U,
    /** @brief Started by ppokit-worker for another computer, never by a user: no help mentions it. */
    ServeEpisodesCommand = 256U,
    ServeCollectionCommand = 512U,
    EstimateCommand = 1024U,
};

struct CommandName final
{
    std::string_view name;
    unsigned command;
};

constexpr CommandName Commands[] = {{"train", TrainCommand}, {"eval", EvalCommand}, {"play", PlayCommand},
    {"timeline", TimelineCommand}, {"transfer", TransferCommand}, {"bench", BenchCommand},
    {"demonstrate", DemonstrateCommand}, {"improve", ImproveCommand},
#if PPOSTUDIO_DISTRIBUTED
    {"serve-episodes", ServeEpisodesCommand},
    {"serve-collection", ServeCollectionCommand},
    {EstimateName, EstimateCommand},
#endif
};

/** @brief A flag: the option alone says it. */
template <auto Field, bool Value = true>
void Flag(Options& options)
{
    options.*Field = Value;
}

/** @brief A text or a path, taken as it is typed, even when it looks like an option. */
template <auto Field>
void Text(Options& options, std::string const&, std::string const& value)
{
    options.*Field = value;
}

template <auto Field>
void Count(Options& options, std::string const& option, std::string const& value)
{
    options.*Field = ReadCount(option, value);
}

template <auto Field>
void Number(Options& options, std::string const& option, std::string const& value)
{
    options.*Field = ReadDouble(option, value);
}

/** @brief A file of self-play: given once, and an option in its place is a file that was forgotten. */
template <fs::path Options::*Field>
void OneFile(Options& options, std::string const& option, std::string const& value)
{
    if (!(options.*Field).empty() || value.empty() || value.rfind("--", 0) == 0) throw UsageError("supply one file for " + option);
    options.*Field = value;
}

template <std::string Options::*Field>
void SlotLabels(Options& options, std::string const& option, std::string const& value)
{
    if (!(options.*Field).empty() || value.empty()) throw UsageError(option + " needs one comma-separated list of slot labels.");
    options.*Field = value;
}

void TeamInterval(Options& options, std::string const& option, std::string const& value)
{
    auto const count = ReadCount(option, value);
    if (count > std::numeric_limits<std::uint32_t>::max() || options.teamEvery)
        throw UsageError("Provide --team-diagnostics-every once, with a positive 32-bit interval.");
    options.teamEvery = static_cast<std::uint32_t>(count);
}

void ProbeInterval(Options& options, std::string const& option, std::string const& value)
{
    auto const parsed = std::from_chars(value.data(), value.data() + value.size(), options.probeEvery);
    if (parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size() || options.probeEvery == 0)
        throw UsageError(option + " requires a positive 32-bit integer: '" + value + "'");
}

void MaxSeconds(Options& options, std::string const& option, std::string const& value)
{
    options.maxSeconds = static_cast<double>(ReadCount(option, value));
}

void Threads(Options& options, std::string const& option, std::string const& value)
{
    options.threads = value == "auto" ? 0 : static_cast<std::size_t>(ReadCount(option, value));
}

void Model(Options& options, std::string const& option, std::string const& value)
{
    if (value.empty()) throw UsageError(option + " requires a role");
    options.model = value;
}

void ReportFile(Options& options, std::string const& option, std::string const& value)
{
    if (value.empty()) throw UsageError(option + " requires a path");
    options.reportFile = fs::u8path(value);
}

/** @brief One option of the command line: a flag, or an option that takes the argument after it. */
struct OptionRow final
{
    using SetFlag = void (*)(Options& options);
    using ReadValue = void (*)(Options& options, std::string const& option, std::string const& value);

    constexpr OptionRow(std::string_view option, unsigned readers, SetFlag flag) : name(option), commands(readers), set(flag) {}
    constexpr OptionRow(std::string_view option, unsigned readers, ReadValue value) : name(option), commands(readers), read(value) {}

    std::string_view name;
    /** @brief The commands that read the option; the others refuse it. */
    unsigned commands;
    /** @brief What a flag does; null for an option with a value, which has `read`. */
    SetFlag set = nullptr;
    ReadValue read = nullptr;
};

/** @brief Every option of ParseOptions. One name has two rows when it does not mean the same for two commands. */
constexpr OptionRow OptionRows[] = {
    {"--project", TrainCommand | EvalCommand | PlayCommand | TimelineCommand | TransferCommand | BenchCommand
            | DemonstrateCommand | ImproveCommand | ServeEpisodesCommand | ServeCollectionCommand | EstimateCommand, Text<&Options::project>},
    {"--control", TrainCommand | EvalCommand | PlayCommand | TimelineCommand | DemonstrateCommand | ImproveCommand, Text<&Options::controlEndpoint>},
    {"--updates", TrainCommand | BenchCommand, Count<&Options::updates>},
    {"--threads", TrainCommand | EvalCommand | BenchCommand | ServeEpisodesCommand | ServeCollectionCommand | EstimateCommand, Threads},
    {"--computers", TrainCommand | EvalCommand | BenchCommand, Flag<&Options::computers>},
    {"--until-update", TrainCommand, Count<&Options::untilUpdate>},
    {"--save-every", TrainCommand, Count<&Options::saveEvery>},
    {"--fresh", TrainCommand, Flag<&Options::fresh>},
    {"--resume", TrainCommand, Flag<&Options::requireResume>},
    {"--until-passed", TrainCommand, Text<&Options::untilPassed>},
    {"--evaluate-every", TrainCommand, Count<&Options::evaluateEvery>},
    {"--max-seconds", TrainCommand, MaxSeconds},
    {"--probe-every", TrainCommand, ProbeInterval},
    {"--team-diagnostics-every", TrainCommand, TeamInterval},
    {"--team-roles", TrainCommand, SlotLabels<&Options::teamRoles>},
    {"--team-identities", TrainCommand, SlotLabels<&Options::teamIdentities>},
    {"--competition", TrainCommand, OneFile<&Options::competition>},
    {"--opponent", EvalCommand, OneFile<&Options::opponent>},
    {"--history-every", TrainCommand, Count<&Options::historyEvery>},
    {"--history-keep", TrainCommand, Count<&Options::historyKeep>},
    {"--reward-weights", TrainCommand | DemonstrateCommand | ImproveCommand, Text<&Options::rewardWeights>},
    {"--curriculum", TrainCommand, Text<&Options::curriculum>},
    {"--no-curriculum", TrainCommand, Flag<&Options::noCurriculum>},
    {"--until-curriculum", TrainCommand, Flag<&Options::untilCurriculum>},
    {"--restart-curriculum", TrainCommand, Flag<&Options::restartCurriculum>},
    {"--one-curriculum-stage", TrainCommand, Flag<&Options::oneCurriculumStage>},
    {"--curriculum-last-stage", TrainCommand, Text<&Options::curriculumLastStage>},
    {"--curriculum-threshold", TrainCommand, Number<&Options::curriculumThreshold>},
    {"--curriculum-hostile-zones", TrainCommand, Flag<&Options::curriculumHostileZones>},
    {"--curriculum-no-hostile-zones", TrainCommand, Flag<&Options::curriculumHostileZones, false>},
    {"--curriculum-objective-layout", TrainCommand, Text<&Options::curriculumObjectiveLayout>},
    {"--curriculum-stage", TrainCommand | EvalCommand | PlayCommand, Text<&Options::curriculumStage>},
    {"--best", EvalCommand | PlayCommand | DemonstrateCommand | ImproveCommand, Flag<&Options::best>},
    {"--model", EvalCommand | PlayCommand | DemonstrateCommand, Model},
    {"--policy", EvalCommand | PlayCommand | DemonstrateCommand | ImproveCommand, Text<&Options::policy>},
    {"--teacher", EvalCommand | PlayCommand, Flag<&Options::teacher>},
    {"--seed", DemonstrateCommand, Count<&Options::demonstrationSeed>},
    {"--name", DemonstrateCommand, Text<&Options::demonstrationName>},
    {"--environment-state", EvalCommand | PlayCommand, Text<&Options::evaluationState>},
    {"--suite", EvalCommand | PlayCommand | TimelineCommand, Text<&Options::suite>},
    {"--episodes", PlayCommand | TimelineCommand | DemonstrateCommand, Count<&Options::episodes>},
    {"--realtime", PlayCommand, Flag<&Options::realtime>},
    {"--step-seconds", PlayCommand, Number<&Options::stepSeconds>},
    {"--replay", EvalCommand, Flag<&Options::replay>},
    {"--report-file", EvalCommand, ReportFile},
    {"--xray", EvalCommand | TimelineCommand, Flag<&Options::xray>},
    {"--from", TransferCommand, Text<&Options::from>},
    {"--algorithm", ImproveCommand, Text<&Options::improveAlgorithm>},
    {"--settings", ImproveCommand, Text<&Options::improveSettings>},
    {"--json", BenchCommand, Text<&Options::json>},
    {"--json", EstimateCommand, Flag<&Options::answerJson>},
};

/** @brief "play", "play and eval" or "train, eval and play": the commands of a set, for a message. */
std::string CommandNames(unsigned commands)
{
    std::vector<std::string_view> names;
    for (CommandName const& known : Commands)
        if ((known.command & commands) != 0) names.push_back(known.name);
    std::string text;
    for (std::size_t index = 0; index < names.size(); ++index)
    {
        if (index != 0) text += index + 1 == names.size() ? " and " : ", ";
        text += names[index];
    }
    return text;
}

/**
 * @brief The row of an option for `command`, or null for an option that no command has.
 * @throws UsageError for an option of other commands, which it names.
 */
OptionRow const* FindOption(std::string_view option, unsigned command)
{
    unsigned readers = 0;
    for (OptionRow const& row : OptionRows)
    {
        if (row.name != option) continue;
        if ((row.commands & command) != 0) return &row;
        readers |= row.commands;
    }
    if (readers == 0) return nullptr;
    // play and eval may name the stage they play; the other curriculum options drive a training.
    if (readers == TrainCommand && option.find("curriculum") != std::string_view::npos)
        throw UsageError("curriculum options apply only to train, except --curriculum-stage NAME for play and eval: "
            + std::string(option));
    throw UsageError(std::string(option) + " applies only to " + CommandNames(readers));
}

/**
 * @brief Refuses options that miss one another or contradict each other. The first refusal is the one printed.
 * @throws UsageError saying what to give instead.
 */
void RequireCoherentOptions(Options const& options)
{
    if (options.project.empty())
    {
        throw UsageError("--project DIR is required");
    }
    if (options.fresh && options.requireResume) throw UsageError("choose one of --fresh and --resume");
    if (options.untilUpdate && options.updates)
    {
        throw UsageError("--updates and --until-update both say when to stop: give one");
    }
    auto const selections = static_cast<int>(options.best) + !options.policy.empty() + !options.model.empty();
    if (selections > 1) throw UsageError("select one of --best, --policy and --model");
    if (options.teacher && selections != 0) throw UsageError("--teacher plays the teacher: give no --best, --policy or --model");
    if (options.teacher && !options.evaluationState.empty())
        throw UsageError("--environment-state goes with a trained agent: a teacher plays from a new game");
    if (options.teacher && options.xray) throw UsageError("--xray shows the decisions of a network, and a teacher has none");
    if (options.command == "transfer" && options.from.empty())
        throw UsageError("transfer takes --from FILE");
#if !PPOSTUDIO_DISTRIBUTED
    if (options.computers) throw UsageError("--computers: this PPOStudio was built without the work on several computers");
#endif
    if (options.xray && options.command == "eval" && !options.replay)
        throw UsageError("--xray goes with --replay: the X-ray is recorded beside the replay");
    if (!options.reportFile.empty() && (options.suite.empty() || options.replay))
        throw UsageError("--report-file requires one --suite and no --replay");
    if (!options.reportFile.empty() && fs::exists(fs::symlink_status(options.reportFile)))
        throw UsageError("--report-file needs a new file. The existing file is unchanged.");
    if (options.historyKeep && options.historyEvery == 0)
        throw UsageError("--history-keep K goes with --history-every N");
    if (options.historyKeep && *options.historyKeep < runtime::MinimumHistoryKeep)
        throw UsageError("--history-keep requires at least " + std::to_string(runtime::MinimumHistoryKeep)
            + ": the first and the newest snapshots are always kept");
    if (!std::isfinite(options.stepSeconds) || options.stepSeconds <= 0.0 || options.stepSeconds > 86400.0)
        throw UsageError("--step-seconds must be finite and in (0, 86400]");
    if (options.noCurriculum && (!options.curriculum.empty() || options.restartCurriculum || !CurriculumOption(options).empty()))
        throw UsageError("--no-curriculum cannot be combined with curriculum selection");
    if (options.curriculumThreshold
        && (*options.curriculumThreshold < 0.0 || *options.curriculumThreshold > 1.0))
        throw UsageError("--curriculum-threshold must be in [0,1]");
}

} // namespace

std::string CurriculumOption(Options const& options)
{
    if (options.untilCurriculum) return "--until-curriculum";
    if (!options.curriculumStage.empty()) return "--curriculum-stage";
    if (options.oneCurriculumStage) return "--one-curriculum-stage";
    if (!options.curriculumLastStage.empty()) return "--curriculum-last-stage";
    if (options.curriculumThreshold) return "--curriculum-threshold";
    if (options.curriculumHostileZones) return *options.curriculumHostileZones ? "--curriculum-hostile-zones" : "--curriculum-no-hostile-zones";
    if (!options.curriculumObjectiveLayout.empty()) return "--curriculum-objective-layout";
    return {};
}

Options ParseOptions(int argc, char** argv)
{
    Options options;
    options.command = argv[1];
    auto const command = std::find_if(std::begin(Commands), std::end(Commands),
        [&](CommandName const& known) { return known.name == options.command; });
    if (command == std::end(Commands))
    {
        throw UsageError("unknown command '" + options.command + "'");
    }
    for (int index = 2; index < argc; ++index)
    {
        std::string const argument = argv[index];
        OptionRow const* const option = FindOption(argument, command->command);
        if (option && option->set)
        {
            option->set(options);
            continue;
        }
        if (index + 1 == argc) throw UsageError("unknown argument or missing value: '" + argument + "'");
        if (!option) throw UsageError("unknown argument '" + argument + "'");
        option->read(options, argument, argv[++index]);
    }
    RequireCoherentOptions(options);
    if (options.model == "BEST") options.best = true;
    return options;
}

std::vector<std::string_view> OptionNames()
{
    std::vector<std::string_view> names;
    for (OptionRow const& row : OptionRows) names.push_back(row.name);
    return names;
}

void PrintUsage(std::ostream& stream)
{
    stream << "Run it from anywhere; --project is the folder that holds project.json.\n\n"
              "  train       learn, or continue from the last checkpoint\n"
              "  eval        measure a policy on a suite of eval/\n"
              "  play        run a policy and print what each episode returned\n"
              "  demonstrate record what a teacher, or a trained agent, does: demonstrations to learn from\n"
              "  demonstrations  check the files of demonstrations/, yours included\n"
              "  improve     go on from the copy of a teacher, to do better than it\n"
              "  timeline    replay what the agent could do at each saved step of its training\n"
              "  report      one HTML page that explains a run: start here when it does not learn\n"
              "  compare     two runs side by side\n"
              "  rewards     which reward channels drive the learning\n"
              "  sweep       try your own settings on several seeds\n"
              "  tune        search better settings around the current ones\n"
              "  xray-audit  check that a recorded evaluation matches the policy\n"
              "  xray-shift  see how decisions change when one input moves\n"
              "  bench       where the time goes\n"
              "  transfer    start from the weights of another project\n"
              "  export      the trained agent as one C header\n"
              "  export-onnx save the trained actor as a standalone ONNX model\n"
              "  import-onnx create a new policy from a compatible ONNX model\n\n";
    stream << "ppokit-run train --project DIR [--updates N | --until-update N] [--save-every N] [--fresh | --resume] [--until-passed SUITE]\n"
              "                 [--evaluate-every N] [--max-seconds S] [--threads auto|N] [--probe-every N] [--reward-weights FILE]\n"
              "                 [--team-diagnostics-every N [--team-roles A,B] [--team-identities X,Y]]\n"
              "                 [--no-curriculum | --curriculum FILE] [--history-every N [--history-keep K]] [--competition FILE]\n"
              "                 [--until-curriculum | --curriculum-stage NAME --one-curriculum-stage] [--restart-curriculum] [--computers]\n"
              "ppokit-run eval  --project DIR [--suite NAME] [--best | --model ROLE | --policy FILE] [--environment-state FILE]\n"
              "                 [--curriculum-stage NAME] [--replay [--xray] | --report-file NEW_FILE] [--teacher] [--opponent FILE]\n"
              "                 [--threads auto|N] [--computers]\n"
              "ppokit-run play  --project DIR [--episodes N] [--best [--suite NAME] | --model ROLE | --policy FILE]\n"
              "                 [--realtime [--step-seconds S]] [--curriculum-stage NAME] [--teacher]\n"
              "ppokit-run demonstrate --project DIR [--episodes N] [--seed S] [--name NAME] [--best | --model ROLE | --policy FILE] [--reward-weights FILE]\n"
              "ppokit-run improve --project DIR [--algorithm sac|ppo] [--settings FILE] [--best | --policy FILE] [--reward-weights FILE]\n"
              "ppokit-run timeline --project DIR [--suite NAME] [--episodes E] [--xray]\n"
              "ppokit-run transfer --project DIR --from FILE\n"
              "ppokit-run bench --project DIR [--updates N] [--threads auto|N] [--computers] [--json FILE]\n"
              "train, eval, play, timeline, demonstrate, improve: [--control PORT/SESSION] from the Studio\n";
}

} // namespace ppokit::tools
