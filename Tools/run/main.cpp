// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file tools/ppokit_run.cpp
 * @brief ppokit-run: trains, evaluates or plays a project from its two DLLs.
 * @details The project's environment DLL (ppokit/environment/environment_abi.h) simulates
 * the example; its network DLL (ppokit/network/network_abi.h) decides and learns. ppokit-run
 * owns the loop between them and everything around it: the checkpoints, the run journal,
 * the control session with the studio (pause, play, stop, weights), and the observers of
 * network.json (Visualiseur blocks), called after every step.
 *
 * @verbatim
 * ppokit-run train --project DIR [--updates N | --until-update N] [--save-every N] [--fresh | --resume] [--until-passed SUITE]
 *                  [--evaluate-every N] [--max-seconds S] [--threads auto|N] [--probe-every N]
 * ppokit-run eval  --project DIR [--suite NAME] [--best | --model ROLE | --policy FILE] [--replay [--xray]]
 * ppokit-run play  --project DIR [--episodes N] [--best [--suite NAME] | --model ROLE | --policy FILE] [--realtime [--step-seconds S]]
 * ppokit-run timeline --project DIR [--suite NAME] [--episodes E] [--xray]
 * ppokit-run improve --project DIR [--algorithm sac|ppo] [--settings FILE] [--best | --policy FILE]
 * ppokit-run transfer --project DIR --from FILE [--same-inputs [--former DIR] [--episodes N] [--accept-unseen]]
 * ppokit-run bench --project DIR [--updates N] [--threads auto|N] [--json FILE]
 * @endverbatim
 *
 * Decision X-ray: `eval --replay --xray` and `timeline --xray` record, beside each replay, what
 * the policy saw and had in mind at every frame (ppokit/view/xray.hpp), read from a host-side
 * shadow of the played policy (tools/xray_probe.hpp). The shadow only reads the signals of the
 * loop: the replay, the report and every score are the same with and without it. A network
 * library that is not a PPOKit graph backend has no shadow ("X-ray unavailable").
 *
 * train starts from the project's training checkpoint when it has one (`--resume` requires
 * it), and `--fresh` starts over: the former run is archived in checkpoints/archive/, and only
 * once the new run has been accepted (learner, curriculum, options, environment, observers), so
 * a run that is refused leaves the former one in place. `--no-curriculum` and the
 * project switch ("curriculumEnabled": false) pause the curriculum the same way: a resumed run
 * carries its progress unchanged until it runs again. A resumed run refuses the progress of a
 * curriculum file that changed since the checkpoint; `--restart-curriculum` keeps the learner
 * and starts the changed curriculum again instead: at `--curriculum-stage`, else at the stage
 * the training had reached when the changed file still has a stage of that name, else at the
 * first one (editor::ResumeOfCurriculumState, the rule the Studio announces).
 *
 * transfer: a checkpoint trained in another environment (task.json "contract", e.g. the T-6
 * for the PC-7) is refused by train, eval and play; `transfer` makes it this project's
 * starting point on purpose: the project's training checkpoint (or policy, for a policy
 * artifact) becomes a copy of FILE under this project's contract, tensors unchanged, checked
 * by loading it. Nothing is overwritten.
 *
 * transfer --same-inputs: the project now computes the observation the game used to write
 * (project.json "compute"), and FILE learned on the game's. The agent plays every stage of the
 * curriculum, then again with its actions disturbed; the copy is kept only when each value
 * computed had the bits of the one the game wrote, and every side of the computation was played.
 * --accept-unseen keeps it although some sides were not.
 * --former DIR: the game does not write that observation any more. The project FILE comes from, built, plays the same
 * games beside this one, and both must show the same bits and end together.
 *
 * The libraries are named in project.json ("libraries": {"environment": ..., "network": ...})
 * and found in the project folder or among the libraries the build registered.
 *
 * Evaluation suites (eval/<suite>.json, ppokit/eval/evaluation.hpp) run on demand (eval) and, when
 * they say so ("during_training"), every few updates and after the last one: a campaign
 * plays the policy just saved, deterministically, on the suite's seeds; its metrics and
 * gates go to the journal (and live to the studio), and a passing campaign that ranks
 * above the BEST becomes the BEST (checkpoints/best/, ppokit/eval/best_store.hpp).
 * `--until-passed SUITE` ends the training at the first campaign of SUITE that passes its
 * gates and reaches its goal; without one by the last update, ppokit-run exits with code 3
 * (so does eval when a gate fails). `--evaluate-every N` replaces the rhythm of the suites
 * run during training; `--max-seconds S` ends the training at the first update boundary
 * after S seconds, as if it were the last update (campaigns included). eval acts with the
 * project's latest policy, the BEST (--best), or a policy file of its own (--policy, relative
 * to the project folder). play acts with the BEST when the project has one and with its
 * latest policy otherwise, unless one of these selections says which.
 *
 * Several environments: training.json "ppo": {"environments": N} makes train collect each
 * rollout from N environments of the project stepped together (same rollout size, shared
 * equally; environment 0 has the seed of a single-environment run, the others derive theirs
 * from it). At each step the learner decides for every environment on the main thread
 * (the PPOKit graph networks run once over all of them, and draw the actions in environment
 * order: the result of deciding for each in turn, bit for bit), the environments step, then
 * the learner records their transitions in the same order. `--threads` says how many threads run those steps, for an environment library
 * that declares parallel instances; it changes the speed and no result. With auto, the
 * default, the run times its first steps on one thread and then takes as many threads as
 * the environments and the processor allow, but only when the steps cost enough for
 * threads to pay; the environments of a Python game, whose processes already work at the
 * same time, stay on one thread. The observers watch one environment, the
 * first unless the Studio chooses another. Evaluation and play use one environment.
 *
 * Updates: the same `--threads` (auto: one per processor) is given to the learner of a PPOKit
 * graph network library, which shares the large passes of an update between its threads
 * (ppokit/graph/parallel.hpp): every checkpoint, journal value and action is the same, bit for
 * bit, whatever the number of threads. `--threads 1` keeps the update on the main thread;
 * networks too small for threads to pay stay there by themselves, and create no thread.
 *
 * Teams: when task.json allows several agents ("agents" max above 1), the environment and
 * the network DLLs work on rows of agents and the network DLL is a team learner (MAPPO):
 * it chooses every present agent's action at once and updates by itself when its rollout
 * is full. A team's learner saves only between rollouts, so a stop asked during a
 * collection takes effect at the next update.
 *
 * A failed update (a non-finite loss, gradient or value): the PPOKit learners undo it, for one
 * agent and for a team; train then publishes the state of the last completed update when it is
 * not saved yet, names the update and the cause, and exits with code 1. Another network
 * library does not promise that undo: nothing is saved after its failure (exit 1).
 *
 * Stop: Ctrl+C or SIGTERM is answered at once on standard error, then the training stops at
 * its next update boundary (or at the next step of an evaluation campaign) with a save, as a
 * Studio Stop; a second Ctrl+C kills it. A stopped run exits 0, except a run of
 * `--until-passed SUITE` whose suite has not passed: exit 3, as when its budget ends.
 */
#include "demonstration_tools.hpp"
#include "improve_tools.hpp"
#include "ppokit_run_tools.hpp"
#include "stop_request.hpp"
#include "value_recorder.hpp"
#include "xray_probe.hpp"
#include "ppokit/editor/curriculum_document.hpp"
#include "ppokit/editor/imitation_progress.hpp"
#include "ppokit/editor/run_health.hpp"
#include "ppokit/editor/run_training_state.hpp"
#include "ppokit/editor/trained_agents.hpp"
#include "ppokit/artifacts/artifact.hpp"
#include "ppokit/artifacts/atomic_file.hpp"
#include "ppokit/component/native_module.hpp"
#include "ppokit/compute/computed_environment.hpp"
#include "ppokit/demonstrations/demonstrations.hpp"
#include "ppokit/environment/environment_library.hpp"
#include "ppokit/environment/python_game.hpp"
#include "ppokit/environment/python_requests.hpp"
#include "ppokit/eval/best_store.hpp"
#include "ppokit/eval/evaluation.hpp"
#include "ppokit/ipc/control.hpp"
#include "ppokit/network/network_library.hpp"
#include "ppokit/runtime/history.hpp"
#include "ppokit/runtime/potential_shaping.hpp"
#include "ppokit/runtime/observers.hpp"
#include "ppokit/view/replay.hpp"
#include "ppokit/view/xray.hpp"
#include "ppokit/runtime/curriculum.hpp"
#include "ppokit/runtime/reward_ledger.hpp"
#include "ppokit/runtime/run_log.hpp"
#include "ppokit/runtime/run_state.hpp"
#include "ppokit/runtime/step_pool.hpp"
#include "ppokit/runtime/update_threads.hpp"
#include "ppokit/runtime/writer_lock.hpp"
#include "ppokit/runtime/publication.hpp"
#include "ppokit/runtime/weight_request.hpp"
#include "ppokit/schema/action_commands.hpp"
#include "ppokit/schema/block_graph_schema.hpp"
#include "ppokit/schema/project.hpp"
#include "ppokit/schema/policy_reference.hpp"
#include "ppokit/schema/task_schema.hpp"
#include "ppokit/schema/train_schema.hpp"
#include "ppokit/tools/project_build.hpp"

#include "ppokit/artifacts/sha256.hpp"

#include <nlohmann/json.hpp>
#include <fstream>
#include <algorithm>
#include <chrono>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <limits>
#include <memory>
#include <numeric>
#include <cctype>
#include <map>
#include <optional>
#include <sstream>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

namespace fs = std::filesystem;
using namespace ppokit;

/** @brief A mistake on the command line: printed with the usage, exit code 2. */
class UsageError final : public std::runtime_error
{
public:
    using std::runtime_error::runtime_error;
};

/** @brief demonstrate: seed of the episodes, away from the small ones that suites and trainings are given. */
constexpr std::uint64_t DefaultDemonstrationSeed = 700001;
/** @brief demonstrate: episodes recorded when --episodes does not say. */
constexpr std::uint64_t DefaultDemonstrationEpisodes = 100;

struct Options final
{
    std::string command;
    fs::path project;
    std::optional<std::uint64_t> updates;
    /** @brief With --until-update: the update to reach (absolute), instead of `updates` more. */
    std::optional<std::uint64_t> untilUpdate;
    std::optional<std::uint64_t> saveEvery;
    /** @brief Single-agent train only: updates between probe records, zero when omitted. */
    std::uint32_t probeEvery = 0;
    bool fresh = false;
    bool requireResume = false;
    std::optional<std::uint64_t> episodes;
    bool realtime = false;
    double stepSeconds = 0.02;
    /** @brief Train until a campaign of this suite passes (empty: no such goal). */
    std::string untilPassed;
    /** @brief The suite of eval, or whose BEST play uses (empty: every suite / the first with a BEST). */
    std::string suite;
    /** @brief Evaluate or play the BEST policy instead of policy.ppokit. */
    bool best = false;
    /** @brief Evaluate or play this policy file (relative to the project folder) instead. */
    fs::path policy;
    std::string model;
    /** @brief Evaluate or play the teacher of the environment instead of a policy. */
    bool teacher = false;
    /** @brief demonstrate: seed of the episodes, and name of the file. */
    std::uint64_t demonstrationSeed = DefaultDemonstrationSeed;
    std::string demonstrationName;
    fs::path evaluationState;
    std::string controlEndpoint;
    /** @brief Updates between two campaigns of the suites run during training; 0 keeps theirs. */
    std::uint64_t evaluateEvery = 0;
    /** @brief Training time budget in seconds; 0 for none. */
    double maxSeconds = 0.0;
    /** @brief Override the project's declared common curriculum (legacy Blue files are accepted). */
    fs::path curriculum;
    /** @brief Continue across stages until the common curriculum reports completion. */
    bool untilCurriculum = false;
    /**
     * @brief Run without the project curriculum, as the project switch does: a resumed run
     *        carries the curriculum progress unchanged for when the curriculum runs again.
     */
    bool noCurriculum = false;
    /**
     * @brief On resume, a curriculum file that changed since the checkpoint starts again with
     *        the learner as trained, instead of being refused.
     */
    bool restartCurriculum = false;
    /** @brief Start a historical stage when no common state is present. */
    std::string curriculumStage;
    /** @brief Stop when the selected stage changes, for bounded CI clients. */
    bool oneCurriculumStage = false;
    /** @brief Optional last stage of a curriculum prefix. */
    std::string curriculumLastStage;
    /** @brief Optional evaluation threshold override in [0,1]. */
    std::optional<double> curriculumThreshold;
    /** @brief Optional Blue payload overrides used by CI scenario variants. */
    std::optional<bool> curriculumHostileZones;
    std::string curriculumObjectiveLayout;
    /** @brief transfer: the checkpoint of another environment to start from. */
    fs::path from;
    /** @brief transfer: the checkpoint read the observation of the game, which compute.json now computes. */
    bool sameInputs = false;
    /** @brief transfer --same-inputs: the project the model comes from, when this game no longer writes what it saw. */
    fs::path former;
    bool acceptUnseen = false;
    /** @brief improve: the algorithm that goes on, and a training.json that holds its settings. */
    std::string improveAlgorithm;
    fs::path improveSettings;
    /** @brief train: threads that step the environments (--threads N); nothing or 0 for "auto". */
    std::optional<std::size_t> threads;
    /** @brief eval: record the world frames of the campaign's episodes beside its report (--replay). */
    bool replay = false;
    /** @brief train: updates between two snapshots of the learning history (--history-every N); 0 keeps none. */
    std::uint64_t historyEvery = 0;
    /** @brief train: most snapshots the history keeps (--history-keep K); nothing for the default. */
    std::optional<std::uint64_t> historyKeep;
    /** @brief eval --replay, timeline: record the decision X-ray beside each replay (--xray). */
    bool xray = false;
    /** @brief bench: also write the measures to this file (--json FILE, ppokit.bench/1). */
    fs::path json;
    /**
     * @brief train: the reward weights the run starts with (--reward-weights FILE, a JSON
     *        object {"Channel": weight}); the channels it does not name keep the weights of
     *        the environment library, or those a resumed run was trained with.
     */
    fs::path rewardWeights;
};

/** @brief timeline: episodes of each snapshot's campaign recorded in its replay, when --episodes does not say. */
constexpr std::uint64_t DefaultTimelineEpisodes = 1;

/** @brief Exit code of a training that never passed its --until-passed suite, or an evaluation that failed. */
constexpr int NotPassedExitCode = 3;
/** @brief An evaluation episode longer than this is an error: the environment must end its episodes. */
constexpr std::size_t MaximumEvaluationSteps = 10000000;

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
};

struct CommandName final
{
    std::string_view name;
    unsigned command;
};

constexpr CommandName Commands[] = {{"train", TrainCommand}, {"eval", EvalCommand}, {"play", PlayCommand},
    {"timeline", TimelineCommand}, {"transfer", TransferCommand}, {"bench", BenchCommand},
    {"demonstrate", DemonstrateCommand}, {"improve", ImproveCommand}};

struct OptionScope final
{
    std::string_view name;
    /** @brief The commands that read the option; the others refuse it. */
    unsigned commands;
};

/** @brief Every option of ParseOptions and the commands it applies to. */
constexpr OptionScope OptionScopes[] = {
    {"--project", TrainCommand | EvalCommand | PlayCommand | TimelineCommand | TransferCommand | BenchCommand
            | DemonstrateCommand | ImproveCommand},
    {"--control", TrainCommand | EvalCommand | PlayCommand | TimelineCommand | DemonstrateCommand | ImproveCommand},
    {"--updates", TrainCommand | BenchCommand},
    {"--threads", TrainCommand | BenchCommand},
    {"--until-update", TrainCommand},
    {"--save-every", TrainCommand},
    {"--fresh", TrainCommand},
    {"--resume", TrainCommand},
    {"--until-passed", TrainCommand},
    {"--evaluate-every", TrainCommand},
    {"--max-seconds", TrainCommand},
    {"--probe-every", TrainCommand},
    {"--history-every", TrainCommand},
    {"--history-keep", TrainCommand},
    {"--reward-weights", TrainCommand | DemonstrateCommand | ImproveCommand},
    {"--curriculum", TrainCommand},
    {"--no-curriculum", TrainCommand},
    {"--until-curriculum", TrainCommand},
    {"--restart-curriculum", TrainCommand},
    {"--one-curriculum-stage", TrainCommand},
    {"--curriculum-last-stage", TrainCommand},
    {"--curriculum-threshold", TrainCommand},
    {"--curriculum-hostile-zones", TrainCommand},
    {"--curriculum-no-hostile-zones", TrainCommand},
    {"--curriculum-objective-layout", TrainCommand},
    {"--curriculum-stage", TrainCommand | EvalCommand | PlayCommand},
    {"--best", EvalCommand | PlayCommand | DemonstrateCommand | ImproveCommand},
    {"--model", EvalCommand | PlayCommand | DemonstrateCommand},
    {"--policy", EvalCommand | PlayCommand | DemonstrateCommand | ImproveCommand},
    {"--teacher", EvalCommand | PlayCommand},
    {"--seed", DemonstrateCommand},
    {"--name", DemonstrateCommand},
    {"--environment-state", EvalCommand | PlayCommand},
    {"--suite", EvalCommand | PlayCommand | TimelineCommand},
    {"--episodes", PlayCommand | TimelineCommand | DemonstrateCommand | TransferCommand},
    {"--realtime", PlayCommand},
    {"--step-seconds", PlayCommand},
    {"--replay", EvalCommand},
    {"--xray", EvalCommand | TimelineCommand},
    {"--from", TransferCommand},
    {"--same-inputs", TransferCommand},
    {"--former", TransferCommand},
    {"--accept-unseen", TransferCommand},
    {"--algorithm", ImproveCommand},
    {"--settings", ImproveCommand},
    {"--json", BenchCommand},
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
 * @brief Refuses an option the command does not read (OptionScopes); an unknown one is left to the caller.
 * @throws UsageError naming the commands the option applies to.
 */
void RequireOptionApplies(std::string_view option, unsigned command)
{
    auto const scope = std::find_if(std::begin(OptionScopes), std::end(OptionScopes),
        [&](OptionScope const& known) { return known.name == option; });
    if (scope == std::end(OptionScopes) || (scope->commands & command) != 0) return;
    // play and eval may name the stage they play; the other curriculum options drive a training.
    if (scope->commands == TrainCommand && option.find("curriculum") != std::string_view::npos)
        throw UsageError("curriculum options apply only to train, except --curriculum-stage NAME for play and eval: "
            + std::string(option));
    throw UsageError(std::string(option) + " applies only to " + CommandNames(scope->commands));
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
        bool const hasValue = index + 1 < argc;
        RequireOptionApplies(argument, command->command);
        if (argument == "--fresh")
        {
            options.fresh = true;
        }
        else if (argument == "--resume")
        {
            options.requireResume = true;
        }
        else if (argument == "--realtime")
        {
            options.realtime = true;
        }
        else if (argument == "--best")
        {
            options.best = true;
        }
        else if (argument == "--teacher")
        {
            options.teacher = true;
        }
        else if (argument == "--same-inputs")
        {
            options.sameInputs = true;
        }
        else if (argument == "--accept-unseen")
        {
            options.acceptUnseen = true;
        }
        else if (argument == "--replay")
        {
            options.replay = true;
        }
        else if (argument == "--until-curriculum")
        {
            options.untilCurriculum = true;
        }
        else if (argument == "--one-curriculum-stage")
        {
            options.oneCurriculumStage = true;
        }
        else if (argument == "--no-curriculum")
        {
            options.noCurriculum = true;
        }
        else if (argument == "--restart-curriculum")
        {
            options.restartCurriculum = true;
        }
        else if (argument == "--curriculum-hostile-zones")
        {
            options.curriculumHostileZones = true;
        }
        else if (argument == "--curriculum-no-hostile-zones")
        {
            options.curriculumHostileZones = false;
        }
        else if (argument == "--xray")
        {
            options.xray = true;
        }
        // Every flag without a value is above: a flag below takes the next argument.
        else if (!hasValue)
        {
            throw UsageError("unknown argument or missing value: '" + argument + "'");
        }
        else if (argument == "--project")
        {
            options.project = argv[++index];
        }
        else if (argument == "--updates")
        {
            options.updates = ReadCount(argument, argv[++index]);
        }
        else if (argument == "--until-update")
        {
            options.untilUpdate = ReadCount(argument, argv[++index]);
        }
        else if (argument == "--save-every")
        {
            options.saveEvery = ReadCount(argument, argv[++index]);
        }
        else if (argument == "--episodes")
        {
            options.episodes = ReadCount(argument, argv[++index]);
        }
        else if (argument == "--seed")
        {
            options.demonstrationSeed = ReadCount(argument, argv[++index]);
        }
        else if (argument == "--name")
        {
            options.demonstrationName = argv[++index];
        }
        else if (argument == "--history-every")
        {
            options.historyEvery = ReadCount(argument, argv[++index]);
        }
        else if (argument == "--history-keep")
        {
            options.historyKeep = ReadCount(argument, argv[++index]);
        }
        else if (argument == "--step-seconds")
        {
            options.stepSeconds = ReadDouble(argument, argv[++index]);
        }
        else if (argument == "--until-passed")
        {
            options.untilPassed = argv[++index];
        }
        else if (argument == "--suite")
        {
            options.suite = argv[++index];
        }
        else if (argument == "--control")
        {
            options.controlEndpoint = argv[++index];
        }
        else if (argument == "--environment-state")
        {
            options.evaluationState = argv[++index];
        }
        else if (argument == "--model")
        {
            options.model = argv[++index];
            if (options.model.empty()) throw UsageError("--model requires a role");
        }
        else if (argument == "--policy")
        {
            options.policy = argv[++index];
        }
        else if (argument == "--probe-every")
        {
            std::string const value = argv[++index];
            auto const parsed = std::from_chars(value.data(), value.data() + value.size(), options.probeEvery);
            if (parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size() || options.probeEvery == 0)
                throw UsageError("--probe-every requires a positive 32-bit integer: '" + value + "'");
        }
        else if (argument == "--evaluate-every")
        {
            options.evaluateEvery = ReadCount(argument, argv[++index]);
        }
        else if (argument == "--max-seconds")
        {
            options.maxSeconds = static_cast<double>(ReadCount(argument, argv[++index]));
        }
        else if (argument == "--curriculum")
        {
            options.curriculum = argv[++index];
        }
        else if (argument == "--curriculum-stage")
        {
            options.curriculumStage = argv[++index];
        }
        else if (argument == "--curriculum-last-stage")
        {
            options.curriculumLastStage = argv[++index];
        }
        else if (argument == "--curriculum-threshold")
        {
            options.curriculumThreshold = ReadDouble(argument, argv[++index]);
        }
        else if (argument == "--curriculum-objective-layout")
        {
            options.curriculumObjectiveLayout = argv[++index];
        }
        else if (argument == "--from")
        {
            options.from = argv[++index];
        }
        else if (argument == "--former")
        {
            options.former = argv[++index];
        }
        else if (argument == "--algorithm")
        {
            options.improveAlgorithm = argv[++index];
        }
        else if (argument == "--settings")
        {
            options.improveSettings = argv[++index];
        }
        else if (argument == "--threads")
        {
            std::string const value = argv[++index];
            options.threads = value == "auto" ? 0 : static_cast<std::size_t>(ReadCount(argument, value));
        }
        else if (argument == "--json")
        {
            options.json = argv[++index];
        }
        else if (argument == "--reward-weights")
        {
            options.rewardWeights = argv[++index];
        }
        else
        {
            throw UsageError("unknown argument '" + argument + "'");
        }
    }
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
    if (options.model == "BEST") options.best = true;
    if (options.command == "transfer" && options.from.empty())
        throw UsageError("transfer takes --from FILE");
    if (!options.sameInputs && (options.acceptUnseen || !options.former.empty() || (options.command == "transfer" && options.episodes)))
        throw UsageError("--former, --accept-unseen and --episodes go with transfer --same-inputs");
    if (options.xray && options.command == "eval" && !options.replay)
        throw UsageError("--xray goes with --replay: the X-ray is recorded beside the replay");
    if (options.historyKeep && options.historyEvery == 0)
        throw UsageError("--history-keep K goes with --history-every N");
    if (options.historyKeep && *options.historyKeep < runtime::MinimumHistoryKeep)
        throw UsageError("--history-keep requires at least " + std::to_string(runtime::MinimumHistoryKeep)
            + ": the first and the newest snapshots are always kept");
    if (!std::isfinite(options.stepSeconds) || options.stepSeconds <= 0.0 || options.stepSeconds > 86400.0)
        throw UsageError("--step-seconds must be finite and in (0, 86400]");
    if (options.noCurriculum && (!options.curriculum.empty() || options.untilCurriculum || options.restartCurriculum
        || !options.curriculumStage.empty() || options.oneCurriculumStage || !options.curriculumLastStage.empty()))
        throw UsageError("--no-curriculum cannot be combined with curriculum selection");
    if (options.curriculumThreshold
        && (*options.curriculumThreshold < 0.0 || *options.curriculumThreshold > 1.0))
        throw UsageError("--curriculum-threshold must be in [0,1]");
    return options;
}

/** @brief What `ppokit-run --help` prints: what each command is for, then every option. */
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
              "  signals     what the game describes, to compute observations from\n"
              "  export      the trained agent as one C header\n\n";
    stream << "ppokit-run train --project DIR [--updates N | --until-update N] [--save-every N] [--fresh | --resume] [--until-passed SUITE]\n"
              "                 [--evaluate-every N] [--max-seconds S] [--threads auto|N] [--probe-every N] [--reward-weights FILE]\n"
              "                 [--no-curriculum | --curriculum FILE] [--history-every N [--history-keep K]]\n"
              "                 [--until-curriculum | --curriculum-stage NAME --one-curriculum-stage] [--restart-curriculum]\n"
              "ppokit-run eval  --project DIR [--suite NAME] [--best | --model ROLE | --policy FILE] [--environment-state FILE]\n"
              "                 [--curriculum-stage NAME] [--replay [--xray]] [--teacher]\n"
              "ppokit-run play  --project DIR [--episodes N] [--best [--suite NAME] | --model ROLE | --policy FILE]\n"
              "                 [--realtime [--step-seconds S]] [--curriculum-stage NAME] [--teacher]\n"
              "ppokit-run demonstrate --project DIR [--episodes N] [--seed S] [--name NAME] [--best | --model ROLE | --policy FILE] [--reward-weights FILE]\n"
              "ppokit-run improve --project DIR [--algorithm sac|ppo] [--settings FILE] [--best | --policy FILE] [--reward-weights FILE]\n"
              "ppokit-run timeline --project DIR [--suite NAME] [--episodes E] [--xray]\n"
              "ppokit-run transfer --project DIR --from FILE [--same-inputs [--former DIR] [--episodes N] [--accept-unseen]]\n"
              "ppokit-run bench --project DIR [--updates N] [--threads auto|N] [--json FILE]\n"
              "train, eval, play, timeline, demonstrate, improve: [--control PORT/SESSION] from the Studio\n";
    tools::PrintToolUsage(stream);
}

/** @brief A project, its task and observers, and its two libraries, checked together. */
using RunSetupNetwork = std::shared_ptr<network::NetworkLibrary const>;

struct RunSetup final
{
    schema::Project project;
    schema::TaskSchema task;
    /** @brief compute.json; nothing for a project that computes nothing. */
    std::optional<schema::ComputeSchema> compute;
    schema::BlockGraphSchema graphs;
    /** @brief training.json, or its defaults without one; the values below are read from it. */
    schema::TrainingPlan plan;
    core::PpoSettings settings;
    /** @brief training.json "sequence_length": the sequences a network with memory is trained through. */
    std::size_t sequenceLength = tools::XrayProbeSetup::DefaultSequenceLength;
    /** @brief Environments a training run steps together (training.json "environments"). */
    std::size_t environments = 1;
    /** @brief Environment steps collected per update, all environments together (training.json "rollout_steps"). */
    std::size_t rolloutSteps = core::PpoParameterValues{}.RolloutSteps();
    std::optional<PpokitRunProfileV1> profile;
    std::shared_ptr<environment::EnvironmentLibrary const> environment;
    std::shared_ptr<network::NetworkLibrary const> network;
    /** @brief Suites of eval/, in file-name order. */
    std::vector<eval::EvaluationSuite> suites;
    std::vector<schema::PolicyReference> references;
};

/** @brief The suites of the project's eval/ folder, read with the task's episode metrics. */
std::vector<eval::EvaluationSuite> LoadSuites(schema::Project const& project, schema::TaskSchema const& task)
{
    std::vector<fs::path> files;
    if (fs::is_directory(project.Evaluations()))
    {
        for (fs::directory_entry const& entry : fs::directory_iterator(project.Evaluations()))
        {
            if (entry.path().extension() == ".json")
            {
                files.push_back(entry.path());
            }
        }
    }
    std::sort(files.begin(), files.end());
    std::vector<eval::EvaluationSuite> suites;
    // A project keeps one BEST, whose files have fixed names (best_store.hpp): one suite ranks it.
    std::string ranking;
    for (fs::path const& file : files)
    {
        suites.push_back(eval::LoadEvaluationSuite(file, task.metrics));
        tools::RequireNewSuiteName(files, suites);
        if (suites.back().best.empty()) continue;
        if (!ranking.empty())
        {
            throw std::runtime_error(project.Evaluations().string() + ": suites '" + ranking + "' and '"
                + suites.back().name + "' both declare \"best\": a project keeps one BEST, ranked by one suite");
        }
        ranking = suites.back().name;
    }
    return suites;
}

/** @brief The suite named `name`, or null. */
eval::EvaluationSuite const* FindSuite(std::vector<eval::EvaluationSuite> const& suites, std::string const& name)
{
    for (eval::EvaluationSuite const& suite : suites)
    {
        if (suite.name == name)
        {
            return &suite;
        }
    }
    return nullptr;
}

/** @brief The library `name` of the project, or a message saying where it was looked for. */
fs::path RequireLibrary(schema::Project const& project, std::string const& name, char const* role)
{
    if (name.empty())
    {
        throw std::runtime_error(project.Manifest().string() + ": \"libraries\" has no " + role
            + " (e.g. \"libraries\": {\"environment\": \"reach_environment\", \"network\": \"reach_network\"})");
    }
    fs::path const found = schema::FindLibrary(project, name, schema::ReadProgramRegistry(PPOKIT_PROGRAM_REGISTRY));
    if (found.empty())
    {
        // The environment is what the build of the project makes: without it, the project is not built.
        if (std::string(role) == "environment") tools::RequireBuilt(project);
        throw std::runtime_error(std::string(role) + " library '" + name
            + "' not found in the project folder nor among the libraries of the build");
    }
    return found;
}

/** @brief Resolve the project policy and suite independently, as in the Studio.
 * Explicit CLI selections override their respective defaults. Pacing, episode counts
 * and budgets remain opt-in on the CLI.
 */
void ApplyProjectPolicy(schema::Project const& project, Options& options)
{
    if (options.command != "eval" && options.command != "play")
        return;
    if (options.teacher) return;
    auto const mode = options.command == "eval" ? schema::ProjectCommand::Evaluate : schema::ProjectCommand::Inference;
    auto const selection = schema::DeclaredPolicy(project, mode);
    if (options.suite.empty())
    {
        options.suite = selection.suite;
    }
    if (!options.best && options.model.empty() && options.policy.empty())
    {
        options.model = selection.role;
        options.policy = selection.file;
        options.best = options.model == "BEST";
    }
}

RunSetup Prepare(Options& options)
{
    RunSetup setup;
    setup.project = schema::LoadProject(options.project);
    ApplyProjectPolicy(setup.project, options);
    // First of all: a project that is not built yet says so, before network.json misses its Visualiseur.
    fs::path const environment = RequireLibrary(setup.project, setup.project.environmentLibrary, "environment");
    // Component libraries of network.json (the Visualiseurs) may be named like the project's libraries.
    component::SetKnownModules(schema::ReadProgramRegistry(PPOKIT_PROGRAM_REGISTRY));
    compute::ProjectTask const task = compute::LoadProjectTask(setup.project);
    setup.task = task.effective;
    setup.compute = task.compute;
    // A team's networks may live entirely in their DLL: network.json then only adds observers, if any.
    if (fs::exists(setup.project.Network()))
    {
        setup.graphs = schema::LoadBlockGraph(setup.project.Network(), setup.task);
    }
    if (fs::exists(setup.project.Training()))
    {
        setup.plan = schema::LoadTrainingPlan(setup.project.Training());
        setup.settings = setup.plan.Settings();
        setup.sequenceLength = setup.plan.SequenceLength();
        setup.environments = setup.plan.Environments();
        setup.rolloutSteps = setup.plan.RolloutSteps();
    }
    setup.environment = compute::OpenEnvironment(setup.project, task, environment);
    setup.network = network::NetworkLibrary::Open(
        RequireLibrary(setup.project, setup.project.networkLibrary, "network").string(), {}, &setup.task);
    PpokitEnvironmentInfo const& world = setup.environment->Info();
    PpokitNetworkInfo const& networks = setup.network->Info();
    std::size_t const worldSize = setup.task.world ? setup.task.world->size : 0;
    bool const fits = world.task && networks.task && setup.task.name == world.task && setup.task.name == networks.task
        && setup.environment->WrittenObservationSize() == task.native.observation.size
        && world.observationSize == setup.task.observation.size && world.actionSize == setup.task.actionSize
        && setup.environment->WrittenRewardChannels() == task.native.rewards.size()
        && world.rewardChannels == setup.task.rewards.size() && world.worldSize == worldSize
        && networks.observationSize == world.observationSize && networks.actionSize == world.actionSize
        && world.metricCount == setup.task.metrics.size() && world.agentCapacity == setup.task.maximumAgents
        && networks.agentCapacity == world.agentCapacity;
    if (!fits)
    {
        throw std::runtime_error("the environment (" + std::string(world.task ? world.task : "<unnamed>") + "), the networks ("
            + std::string(networks.task ? networks.task : "<unnamed>") + ") and task.json do not have the same sizes or agents: rebuild the libraries");
    }
    // The game is built for task.json, the networks for what compute.json makes of it.
    setup.environment->VerifyTaskContract(schema::SemanticHash(task.native));
    setup.network->VerifyTaskContract(schema::SemanticHash(setup.task));
    if (setup.project.environmentRunProfile)
        setup.profile = setup.environment->RunProfile(setup.project.root, 0);
    setup.references = schema::LoadPolicyReferences(setup.project.root);
    setup.suites = LoadSuites(setup.project, setup.task);
    for (eval::EvaluationSuite& suite : setup.suites)
    {
        if (options.evaluateEvery != 0 && suite.everyUpdates != 0)
        {
            suite.everyUpdates = static_cast<std::size_t>(options.evaluateEvery);
        }
    }
    for (std::string const* named : {&options.untilPassed, &options.suite})
    {
        if (!named->empty() && FindSuite(setup.suites, *named) == nullptr)
        {
            throw UsageError("no evaluation suite '" + *named + "' in " + setup.project.Evaluations().string()
                + tools::AvailableSuites(setup.suites));
        }
    }
    if (!options.untilPassed.empty() && FindSuite(setup.suites, options.untilPassed)->everyUpdates == 0)
    {
        throw UsageError("suite '" + options.untilPassed
            + "' does not run during training: give it \"during_training\": {\"every_updates\": N}");
    }
    return setup;
}

/**
 * @brief The buffers of the run loop, agentCapacity rows each: the state the agents act on
 *        (`current`), and what the step returns.
 */
struct StepSignals final
{
    std::size_t agents;
    std::size_t channelCount;
    std::vector<float> current;
    std::vector<std::uint8_t> currentAvailable;
    std::vector<float> observation;
    std::vector<std::uint8_t> available;
    std::vector<float> world;
    std::vector<float> action;
    std::vector<double> rewards;
    std::vector<double> channels;
    /** @brief The channels in float, as the observers read them. */
    std::vector<float> channelValues;
    /** @brief What the environment receives instead of `action` with "map": "tanh" (Commands). */
    schema::ActionCommands mapping;
    std::vector<float> commands;

    StepSignals(PpokitEnvironmentInfo const& info, schema::TaskSchema const& task)
        : agents(info.agentCapacity), channelCount(info.rewardChannels),
          current(agents * info.observationSize), currentAvailable(agents),
          observation(agents * info.observationSize), available(agents), world(agents * info.worldSize),
          action(agents * info.actionSize), rewards(agents), channels(agents * info.rewardChannels),
          channelValues(agents * info.rewardChannels), mapping(task)
    {
        if (mapping.Needed()) commands.reserve(action.size());
    }

    /** @brief The actions as the environment and the observers receive them. */
    float const* Commands() { return mapping.Of(action.data(), agents, commands); }
    /** @brief `action` holds commands already, not what a policy writes: Commands gives them as they are. */
    void TakeCommands() { mapping = schema::ActionCommands(); }

    float* World() noexcept { return world.empty() ? nullptr : world.data(); }

    /** @brief Starts an episode into `current`. */
    void Reset(environment::Environment& environment)
    {
        environment.Reset(current.data(), currentAvailable.data(), World());
    }

    /**
     * @brief Publish the physical step to observers, then prepare the state used by the next decision.
     * A truncation bootstraps on the final observation returned by Step. Only a continuing episode
     * has a BeginStep, whose observation and availability must also be the learner's bootstrap inputs.
     */
    runtime::StepEnd Step(environment::Environment& environment, runtime::ObserverSet& observers)
    {
        auto const end = environment.Step(Commands(), observation.data(), available.data(), World(), rewards.data(),
            channels.data());
        observers.Notify(Observed());
        if (!runtime::EndsEpisode(end))
        {
            environment.BeginStep(observation.data(), available.data(), World());
        }
        return end;
    }

    /** @brief The step's reward for the team: the mean over the agents that acted (the reward of one agent). */
    double TeamReward() const noexcept
    {
        double sum = 0.0;
        std::size_t acted = 0;
        for (std::size_t agent = 0; agent < agents; ++agent)
        {
            if (currentAvailable[agent] != 0)
            {
                sum += rewards[agent];
                ++acted;
            }
        }
        return acted == 0 ? 0.0 : sum / static_cast<double>(acted);
    }

    /** @brief Once the learner and reward ledger have consumed the acting rows, rotate the decision buffers. */
    void Advance() noexcept
    {
        current.swap(observation);
        currentAvailable.swap(available);
    }

    /** @brief The step as the observers see it. */
    runtime::ObservedStep Observed()
    {
        std::transform(channels.begin(), channels.end(), channelValues.begin(),
            [](double value) { return static_cast<float>(value); });
        runtime::ObservedStep step;
        step.agents = agents;
        step.observation = observation.data();
        step.world = world.empty() ? nullptr : world.data();
        step.actions = Commands();
        step.rewards = channelValues.data();
        return step;
    }
};

/** @brief Deterministic actions of a saved policy, for a single agent or a team. */
class Actor
{
public:
    virtual ~Actor() = default;
    /** @brief Actions of the present agents of `signals.current` into `signals.action`. */
    virtual void Act(StepSignals& signals) = 0;
    /** @brief An episode starts: a policy with a memory (a gru block) forgets the previous one. */
    virtual void StartEpisode() = 0;
    /** @brief The environment of the episodes that follow, for an actor that is part of it. */
    virtual void Enter(environment::Environment& /*environment*/, StepSignals& /*signals*/) {}
};

class SingleActor final : public Actor
{
public:
    SingleActor(RunSetupNetwork const& network, fs::path const& project, fs::path const& policyFile)
        : policy_(network, project, policyFile)
    {
    }
    void Act(StepSignals& signals) override { policy_.Act(signals.current.data(), signals.action.data(), true); }
    void StartEpisode() override { policy_.StartEpisode(); }

private:
    network::Policy policy_;
};

class TeamActor final : public Actor
{
public:
    TeamActor(RunSetupNetwork const& network, fs::path const& project, fs::path const& policyFile)
        : policy_(network, project, policyFile)
    {
    }
    void Act(StepSignals& signals) override
    {
        policy_.Act(signals.current.data(), signals.currentAvailable.data(), signals.action.data());
    }
    void StartEpisode() override { policy_.StartEpisode(); }

private:
    network::TeamPolicy policy_;
};

/** @brief The teacher of the environment being played. */
class TeacherActor final : public Actor
{
public:
    explicit TeacherActor(schema::TaskSchema const& task) : task_(task) {}

    void Act(StepSignals& signals) override
    {
        environment_->Teacher(signals.action.data());
        // Said here, before the game plays it and before a recording replaces a good one.
        demonstrations::RequirePlayable(task_, signals.current.data(), signals.action.data());
        // The game receives what a policy could send, which is also what a recording holds.
        for (schema::ActionGroup const& group : task_.actions)
        {
            if (group.head != schema::ActionHead::Gaussian || group.mapping == schema::ActionMapping::None) continue;
            for (std::size_t axis = group.offset; axis < group.offset + group.Size(); ++axis)
            {
                float& command = signals.action[axis];
                if (std::isfinite(command))
                    command = std::clamp(command, static_cast<float>(group.lowerBound), static_cast<float>(group.upperBound));
            }
        }
    }
    void StartEpisode() override {}
    void Enter(environment::Environment& environment, StepSignals& signals) override
    {
        environment_ = &environment;
        signals.TakeCommands();
    }

private:
    schema::TaskSchema const& task_;
    environment::Environment* environment_ = nullptr;
};

/** @brief Open the actor and verify that its file still matches the selected generation. */
std::unique_ptr<Actor> OpenActor(RunSetup const& setup, fs::path const& file, std::string const& digest)
{
    std::unique_ptr<Actor> actor;
    if (setup.network->Info().agentCapacity > 1)
        actor = std::make_unique<TeamActor>(setup.network, setup.project.root, file);
    else
        actor = std::make_unique<SingleActor>(setup.network, setup.project.root, file);
    if (artifacts::Sha256OfFile(file) != digest)
        throw std::runtime_error("policy changed while opening: " + file.string());
    return actor;
}

/** @brief Weights in force at update `updates` of an earlier journal of this run, if any. */
std::vector<double> WeightsInForce(fs::path const& journal, std::uint64_t updates, std::size_t channels)
{
    if (!fs::exists(journal))
    {
        return {};
    }
    runtime::RunLog const log = runtime::LoadRunLog(journal);
    if (log.header.channels.size() != channels)
    {
        return {};
    }
    std::vector<double> weights;
    for (runtime::RunChannel const& channel : log.header.channels)
    {
        weights.push_back(channel.weight);
    }
    for (runtime::WeightChange const& change : log.weightChanges)
    {
        if (change.fromUpdate <= updates + 1 && change.weights.size() == channels)
        {
            weights = change.weights;
        }
    }
    return weights;
}

/**
 * @brief Where the wall time of one update went. A team learner optimizes inside the Record
 *        of its last step: its record time then holds its update.
 */
struct CollectionTimes final
{
    std::chrono::steady_clock::duration decide{};
    std::chrono::steady_clock::duration environment{};
    std::chrono::steady_clock::duration record{};
    std::chrono::steady_clock::duration collection{};
    std::chrono::steady_clock::duration update{};
    std::uint64_t environmentSteps = 0;
};

/** @brief The times of an update as journal metrics (seconds, environment steps per second). */
void AppendTimes(runtime::NamedValues& metrics, CollectionTimes const& times)
{
    auto const seconds = [](std::chrono::steady_clock::duration duration) {
        return std::chrono::duration<double>(duration).count();
    };
    double const total = seconds(times.collection) + seconds(times.update);
    metrics.emplace_back("decide_seconds", seconds(times.decide));
    metrics.emplace_back("environment_seconds", seconds(times.environment));
    metrics.emplace_back("record_seconds", seconds(times.record));
    metrics.emplace_back("collection_seconds", seconds(times.collection));
    metrics.emplace_back("update_seconds", seconds(times.update));
    metrics.emplace_back("environment_steps_per_second",
        total > 0.0 ? static_cast<double>(times.environmentSteps) / total : 0.0);
}

/** @brief A single agent's update, in the journal's names. */
runtime::NamedValues Metrics(PpokitUpdateStatistics const& statistics, schema::TrainingPlan const& plan)
{
    core::UpdateStatistics converted;
    converted.updates = statistics.updates;
    converted.policyLoss = statistics.policyLoss;
    converted.valueLoss = statistics.valueLoss;
    converted.entropy = statistics.entropy;
    converted.approximateKl = statistics.approximateKl;
    converted.clipFraction = statistics.clipFraction;
    converted.explainedVariance = statistics.explainedVariance;
    converted.actorKlSkips = static_cast<std::size_t>(statistics.actorKlSkips);
    converted.actorGradientNorm = statistics.actorGradientNorm;
    converted.criticGradientNorm = statistics.criticGradientNorm;
    converted.actorLearningRate = statistics.actorLearningRate;
    converted.criticLearningRate = statistics.criticLearningRate;
    converted.entropyCoefficient = statistics.entropyCoefficient;
    converted.valueClipFraction = statistics.valueClipFraction;
    converted.valueMean = statistics.valueMean;
    converted.valueDeviation = statistics.valueDeviation;
    converted.normalizationKl = statistics.normalizationKl;
    return runtime::UpdateMetrics(plan, converted);
}

/** @brief A team learner's update, in the journal's names (those of an in-process team learner). */
runtime::NamedValues TeamMetrics(PpokitUpdateStatistics const& statistics)
{
    runtime::TeamUpdateStatistics converted;
    converted.update = statistics.updates;
    converted.policyLoss = static_cast<float>(statistics.policyLoss);
    converted.valueLoss = static_cast<float>(statistics.valueLoss);
    converted.entropy = static_cast<float>(statistics.entropy);
    converted.approximateKl = static_cast<float>(statistics.approximateKl);
    converted.clipFraction = static_cast<float>(statistics.clipFraction);
    converted.explainedVariance = static_cast<float>(statistics.explainedVariance);
    converted.actorKlSkips = static_cast<std::size_t>(statistics.actorKlSkips);
    converted.advantageAbsMean = static_cast<float>(statistics.advantageAbsMean);
    converted.actionStdMean = static_cast<float>(statistics.actionStdMean);
    converted.learnableRows = static_cast<std::size_t>(statistics.learnableRows);
    converted.criticRows = static_cast<std::size_t>(statistics.criticRows);
    converted.entropyCoefficient = static_cast<float>(statistics.entropyCoefficient);
    converted.valueClipFraction = static_cast<float>(statistics.valueClipFraction);
    converted.valueMean = static_cast<float>(statistics.valueMean);
    converted.valueDeviation = static_cast<float>(statistics.valueDeviation);
    converted.normalizationKl = static_cast<float>(statistics.normalizationKl);
    runtime::NamedValues metrics = runtime::PpoMetrics(converted);
    runtime::NamedValues const optimizer = runtime::OptimizerMetrics(statistics.actorGradientNorm,
        statistics.criticGradientNorm, statistics.actorLearningRate, statistics.criticLearningRate);
    metrics.insert(metrics.end(), optimizer.begin(), optimizer.end());
    return metrics;
}

/** @brief A team learner's settings, in the journal's names. */
runtime::NamedValues TeamSettingsValues(PpokitTeamSettings const& settings)
{
    runtime::TeamPpoSettings converted;
    converted.gamma = static_cast<float>(settings.gamma);
    converted.lambda = static_cast<float>(settings.lambda);
    converted.clip = static_cast<float>(settings.clip);
    converted.entropyCoefficient = static_cast<float>(settings.entropyCoefficient);
    converted.epochs = settings.epochs;
    converted.minibatch = settings.minibatch;
    converted.entropySchedule = static_cast<core::EntropySchedule>(settings.entropySchedule);
    converted.valueNormalization = static_cast<core::ValueNormalization>(settings.valueNormalization);
    converted.finalEntropyCoefficient = static_cast<float>(settings.finalEntropyCoefficient);
    converted.entropyScheduleUpdates = static_cast<std::size_t>(settings.entropyScheduleUpdates);
    converted.valueClip = static_cast<float>(settings.valueClip);
    runtime::NamedValues values = runtime::PpoSettingsValues(converted);
    // The actor rate schedule belongs to the team learner, not to the hosted trainer.
    values.emplace_back("learning_rate_schedule", static_cast<double>(settings.learningRateSchedule));
    values.emplace_back("minimum_actor_learning_rate", settings.minimumActorLearningRate);
    values.emplace_back("maximum_actor_learning_rate", settings.maximumActorLearningRate);
    return values;
}

/** @brief Probes of an update grouped by network, as `probes` events (actor first). */
std::vector<runtime::ProbeRecord> ProbeRecords(std::uint64_t update, std::vector<PpokitBlockProbe> const& probes)
{
    std::vector<runtime::ProbeRecord> records;
    for (PpokitBlockProbe const& probe : probes)
    {
        if (records.empty() || records.back().network != probe.network)
        {
            records.push_back({update, probe.network, {}});
        }
        runtime::BlockProbe block;
        block.block = probe.block;
        block.type = probe.type;
        block.samples = static_cast<std::size_t>(probe.samples);
        block.mean = probe.mean;
        block.deviation = probe.deviation;
        block.minimum = probe.minimum;
        block.maximum = probe.maximum;
        block.deadShare = probe.deadShare;
        block.saturatedShare = probe.saturatedShare;
        block.hasGradient = probe.hasGradient != 0;
        block.gradientNorm = probe.gradientNorm;
        records.back().blocks.push_back(std::move(block));
    }
    return records;
}

/** @brief How one played episode went. */
struct PlayedEpisode final
{
    double episodeReturn = 0.0;
    std::size_t steps = 0;
    runtime::StepEnd end = runtime::StepEnd::Running;
};

/** @brief Pacing of a played episode: as fast as possible, or one step every `stepSeconds`. */
struct Pace final
{
    bool realtime = false;
    double stepSeconds = 0.0;
};

/** @brief Safe cancellation of play or a campaign. Partial episodes are never reported or promoted. */
struct RunStopped {};

/**
 * @brief At a step of play or of a campaign: stops on a Studio stop, or on a stop signal of a
 *        training (StopSignals), which then needs no full campaign to be heard.
 * @throws RunStopped when a stop is requested.
 */
void CheckPlaying(ipc::Worker* control)
{
    if (tools::StopSignals::Requested()) throw RunStopped{};
    if (control && !control->Continue(&tools::StopSignals::Requested)) throw RunStopped{};
}

/** @brief Keep a stopped or paused real-time simulation responsive even with a long step interval. */
void PaceStep(Pace const& pace, ipc::Worker* control)
{
    if (!pace.realtime) return;
    auto const duration = std::chrono::duration<double>(pace.stepSeconds);
    if (!control) { std::this_thread::sleep_for(duration); return; }
    auto const end = std::chrono::steady_clock::now() + duration;
    auto now = std::chrono::steady_clock::now();
    while (now < end)
    {
        CheckPlaying(control);
        std::this_thread::sleep_until(std::min<decltype(end)>(end, now + std::chrono::milliseconds(10)));
        now = std::chrono::steady_clock::now();
    }
}

/**
 * @brief Plays one episode from `signals.current` (the first state) with the policy's
 *        deterministic actions; the observers see every step.
 * @throws std::runtime_error when the episode does not end within MaximumEvaluationSteps.
 */
/** @brief Where the world frames of an episode are recorded, and the episode's place in its campaign. */
struct EpisodeRecording final
{
    view::ReplayWriter* writer = nullptr;
    std::uint32_t episode = 0;
    /** @brief The decision X-ray of the recorded episodes; null: none. Record i is replay frame i. */
    tools::XrayProbe* xray = nullptr;
    /** @brief The signals and the blocks of compute.json, record by record as the X-ray. */
    tools::ValueRecorder* values = nullptr;
    /** @brief Takes what the agent sees and what the environment receives, decision by decision. */
    demonstrations::Recorder* decisions = nullptr;

    /** @brief Records the world after step `step` of the episode (0: its first state). */
    void Record(StepSignals const& signals, std::size_t step) const
    {
        if (writer == nullptr || signals.world.empty()) return;
        if (!writer->Write(episode, static_cast<std::uint32_t>(step), static_cast<std::uint32_t>(signals.agents),
                signals.world.data()))
            throw std::runtime_error("the replay file can no longer be written");
    }
};

PlayedEpisode PlayEpisode(environment::Environment& environment, Actor& actor, StepSignals& signals,
    runtime::ObserverSet& observers, Pace const& pace, ipc::Worker* control,
    EpisodeRecording const& recording = EpisodeRecording{})
{
    PlayedEpisode played;
    actor.Enter(environment, signals);
    actor.StartEpisode();
    if (recording.decisions) recording.decisions->StartEpisode();
    if (recording.xray) recording.xray->StartEpisode(recording.episode);
    if (recording.values) recording.values->StartEpisode(recording.episode);
    recording.Record(signals, 0);
    while (!runtime::EndsEpisode(played.end))
    {
        CheckPlaying(control);
        if (played.steps == MaximumEvaluationSteps)
        {
            throw std::runtime_error("an episode exceeded " + std::to_string(MaximumEvaluationSteps)
                + " steps: the environment must terminate or truncate its episodes");
        }
        actor.Act(signals);
        if (recording.xray)
            recording.xray->Decide(signals.current.data(), signals.currentAvailable.data(), signals.action.data());
        if (recording.values) recording.values->Decide(environment);
        played.end = signals.Step(environment, observers);
        if (recording.values) recording.values->Close(environment, runtime::EndsEpisode(played.end));
        if (recording.decisions)
            recording.decisions->Add(signals.current.data(), signals.Commands(), static_cast<float>(signals.TeamReward()),
                played.end == runtime::StepEnd::Terminated);
        // Before Advance: the probe reads the state the step led to when it ended the episode.
        if (recording.xray)
            recording.xray->Close(signals.rewards.data(), signals.channels.empty() ? nullptr : signals.channels.data(),
                played.end, signals.observation.data(), signals.available.data());
        played.episodeReturn += signals.TeamReward();
        ++played.steps;
        recording.Record(signals, played.steps);
        if (!runtime::EndsEpisode(played.end))
        {
            signals.Advance();
        }
        PaceStep(pace, control);
    }
    return played;
}

/** @brief Apply weight overrides only after validating the full channel vector. */
std::vector<double> EffectiveWeights(environment::Environment& environment, std::size_t channels,
    std::vector<double> const& requested)
{
    std::vector<double> weights(channels);
    environment.Weights(weights.data());
    if (requested.empty() || requested == weights) return weights;
    if (requested.size() != channels || !std::all_of(requested.begin(), requested.end(),
            [](double value) { return std::isfinite(value); }))
        throw std::runtime_error("evaluation reward vector is incompatible with the task");
    environment.SetWeights(requested.data());
    environment.Weights(weights.data());
    return weights;
}

/** @brief Transactional training state stored in one publication generation: the Studio reads it with the same reader. */
using TrainingStateEnvelope = editor::RunTrainingState;

/**
 * @brief Progress of a curriculum that is switched off, carried unchanged from generation to
 *        generation so that switching it on again continues where it stopped.
 */
struct PausedCurriculum final
{
    /** @brief CurriculumEngine::StateJson of the last generation trained with the curriculum. */
    std::string state;
    /** @brief Update of that generation; the updates trained since count for no stage. */
    std::uint64_t since = 0;
};

TrainingStateEnvelope DecodeTrainingState(std::string const& text)
{
    return editor::DecodeRunTrainingState(text);
}

/**
 * @brief The state published with a generation.
 * @param environments Training state of each environment of the run, environment 0 first. A
 *        single environment is written as before several could step together.
 * @param curriculum The curriculum that runs, or nullptr.
 * @param paused Without a running curriculum: the progress of the one switched off, or nullptr.
 */
std::string EncodeTrainingState(std::vector<std::string> environments, runtime::CurriculumEngine const* curriculum,
    PausedCurriculum const* paused)
{
    nlohmann::json state{{"schema", editor::RunTrainingStateSchema}, {"environment", std::move(environments.at(0))}};
    if (environments.size() > 1)
    {
        state["other_environments"] = std::vector<std::string>(
            std::make_move_iterator(environments.begin() + 1), std::make_move_iterator(environments.end()));
    }
    if (curriculum != nullptr) state["curriculum"] = curriculum->StateJson();
    else if (paused != nullptr)
    {
        state["curriculum"] = paused->state;
        state["curriculum_paused_since"] = paused->since;
    }
    return state.dump();
}

/**
 * @brief Seed of environment `index` of a training run.
 * @details Environment 0 keeps the run's seed: a run of one environment is the run it always
 * was. The others take a seed derived from it and their index (the SplitMix64 finalizer), so
 * that environments of neighbouring seeds do not replay each other's episodes.
 */
std::uint64_t EnvironmentSeed(std::uint64_t seed, std::size_t index) noexcept
{
    if (index == 0)
    {
        return seed;
    }
    std::uint64_t mixed = seed + 0x9E3779B97F4A7C15ULL * static_cast<std::uint64_t>(index);
    mixed = (mixed ^ (mixed >> 30)) * 0xBF58476D1CE4E5B9ULL;
    mixed = (mixed ^ (mixed >> 27)) * 0x94D049BB133111EBULL;
    return mixed ^ (mixed >> 31);
}

/**
 * @brief Seed of the environments of a run resumed at update `update` (0: a fresh run, whose
 *        environments start from `seed`).
 * @details An environment starts its episodes again from its seed: a resume with the seed of
 * the first start would collect the first episodes of the run again. Two mixes, so that no
 * resume takes the seed of another environment of the run; 32 bits, as every game accepts.
 */
std::uint64_t ResumedSeed(std::uint64_t seed, std::uint64_t update) noexcept
{
    constexpr std::size_t remix = 1;
    constexpr unsigned kept = 32;
    return update == 0 ? seed : EnvironmentSeed(EnvironmentSeed(seed, static_cast<std::size_t>(update)), remix) >> kept;
}

/** @brief One environment of a training run: its instance, the buffers of its steps and where its episode stands. */
struct TrainedEnvironment final
{
    TrainedEnvironment(RunSetup const& setup, std::uint64_t seed)
        : environment(setup.environment, setup.project.root, seed), signals(setup.environment->Info(), setup.task),
          acted(setup.environment->Info().agentCapacity, 0),
          shaping(PotentialChannels(setup.task), setup.environment->Info().agentCapacity, setup.settings.gamma)
    {
    }

    /** @brief Per reward channel: whether task.json makes it a potential (runtime/potential_shaping.hpp). */
    static std::vector<bool> PotentialChannels(schema::TaskSchema const& task)
    {
        std::vector<bool> potential;
        for (schema::RewardChannel const& channel : task.rewards) potential.push_back(channel.potential);
        return potential;
    }

    environment::Environment environment;
    StepSignals signals;
    /** @brief Agents that acted in the episode in progress: the reward ledger closes their episodes at its end. */
    std::vector<std::uint8_t> acted;
    /** @brief The next step starts an episode (JSBSim resumes at a new episode: the reset waits for that step). */
    bool needsReset = true;
    /** @brief How the last step ended. */
    runtime::StepEnd end = runtime::StepEnd::Running;
    /** @brief A curriculum stage chosen while the episode was running waits for its end. */
    bool stagePending = false;
    /** @brief Number of the curriculum stage change the episode in progress began under. */
    std::uint64_t episodeStage = 0;
    /** @brief The curriculum stage last given to the instance (ApplyCurriculumStage), empty before any. */
    std::string appliedStage;
    /** @brief The curriculum stage the episode in progress is played at: appliedStage when it began. */
    std::string playedStage;
    /** @brief Potential-based shaping of the channels task.json marks as potentials (none: nothing). */
    runtime::PotentialShaping shaping;
};

/**
 * @brief The environments a training run steps together, and the threads that step them.
 * @details Every environment has its own instance and buffers; a reset or a step of one
 * touches nothing of another, so they may run on several threads (StepPool) without any lock.
 * What reads or changes several of them (the learner, the journal, the curriculum, the
 * observers) runs on the caller's thread, between two steps, in environment order.
 * Environments are created and destroyed one at a time, on the caller's thread.
 *
 * Threads: a given number of them step the environments from the first step on. When the
 * number is left to the run ("auto"), the first steps run on the caller's thread and are
 * timed: the threads are created only if they would save more than they cost (ChooseThreads).
 * The choice changes the speed and no result.
 *
 * The environments of a Python game each have a process that works for them: "auto" keeps them on
 * the caller's thread, which asks all of them before it waits for the first (python_requests.hpp).
 *
 * Environments of a library that does not declare parallel instances may share state: they
 * take turns on the caller's thread, in an order that does not depend on the environment the
 * observers watch (every step, the observers, then every begin_step).
 *
 * Curriculum: a stage always applies between two episodes. A change decided at an update
 * boundary applies to every environment at once (the caller abandons the episodes in
 * progress); a change decided when an episode ends applies at once to the environments
 * between two episodes, and to each other one when its own episode ends. An episode that
 * began under an earlier stage does not count for the promotion of the new one
 * (CountsForStage).
 */
class TrainingEnvironments final
{
public:
    /**
     * @param seed Seed of environment 0; the others derive theirs (EnvironmentSeed).
     * @param threads Threads that step the environments, the caller's included; one when the
     *        library does not declare parallel instances.
     * @param measured The threads are used only if the first steps show that they pay ("auto").
     */
    TrainingEnvironments(RunSetup const& setup, std::uint64_t seed, std::size_t count, std::size_t threads,
        bool measured)
        : threads_(std::min(threads, count)), takeTurns_(setup.environment->Info().parallelInstances == 0)
    {
        if (takeTurns_ && threads_ != 1)
        {
            throw std::logic_error("environments that may share state step on one thread");
        }
        bool const python = environment::IsPythonGame(setup.environment->Path());
        measuring_ = measured && threads_ > 1 && !python;
        asksFirst_ = python && count > 1 && (measured || threads_ == 1);
        if (threads_ > 1 && !measuring_ && !asksFirst_)
        {
            pool_ = std::make_unique<runtime::StepPool>(count, threads_);
        }
        environments_.reserve(count);
        for (std::size_t index = 0; index < count; ++index)
        {
            environments_.push_back(std::make_unique<TrainedEnvironment>(setup, EnvironmentSeed(seed, index)));
        }
    }

    std::size_t Count() const noexcept { return environments_.size(); }
    /** @brief Threads that step the environments now, the caller's included. */
    std::size_t Threads() const noexcept { return pool_ ? pool_->Threads() : 1; }
    /** @brief Threads the run takes if the first steps show that they pay; 0 when nothing is left to choose. */
    std::size_t ThreadsConsidered() const noexcept { return measuring_ ? threads_ : 0; }
    TrainedEnvironment& At(std::size_t index) { return *environments_[index]; }
    TrainedEnvironment const& At(std::size_t index) const { return *environments_[index]; }

    void SetLearning(bool learning)
    {
        for (auto const& entry : environments_) entry->environment.SetLearning(learning);
    }

    /** @brief The training state of every environment, environment 0 first. */
    std::vector<std::string> TrainingStates() const
    {
        std::vector<std::string> states;
        states.reserve(environments_.size());
        for (auto const& entry : environments_) states.push_back(entry->environment.TrainingState());
        return states;
    }

    /**
     * @brief Gives every environment the state saved for it; an environment the saved run did
     *        not have starts from the empty state, as in a fresh run.
     */
    void RestoreTrainingStates(TrainingStateEnvelope const& state)
    {
        environments_[0]->environment.RestoreTrainingState(state.environment);
        for (std::size_t index = 1; index < environments_.size(); ++index)
        {
            bool const saved = index - 1 < state.otherEnvironments.size();
            environments_[index]->environment.RestoreTrainingState(
                saved ? state.otherEnvironments[index - 1] : std::string{});
        }
    }

    /** @brief A fresh run: every environment forgets what it may have read of an earlier one. */
    void ForgetTrainingStates()
    {
        for (auto const& entry : environments_) entry->environment.RestoreTrainingState({});
    }

    /**
     * @brief Weights of the reward channels of every environment.
     * @param previous Weights in force: put back in the environments already changed when one refuses.
     */
    void SetWeights(std::vector<double> const& weights, std::vector<double> const& previous)
    {
        for (std::size_t index = 0; index < environments_.size(); ++index)
        {
            try
            {
                environments_[index]->environment.SetWeights(weights.data());
            }
            catch (...)
            {
                for (std::size_t changed = 0; changed < index; ++changed)
                {
                    environments_[changed]->environment.SetWeights(previous.data());
                }
                throw;
            }
        }
        // The last potential was reported with the old weight: shaping starts again from the
        // next state, as at the start of an episode (a term that depends on that state alone).
        for (auto& entry : environments_)
        {
            entry->shaping.Reset();
        }
    }

    /**
     * @brief The curriculum stage of every environment, at once: the caller starts new episodes
     *        everywhere before the next step (an update boundary, a campaign's promotion).
     */
    void ApplyStage(std::string const& name, std::string const& payload)
    {
        ++stage_;
        for (auto const& entry : environments_)
        {
            entry->environment.ApplyCurriculumStage(name, payload);
            entry->appliedStage = name;
            entry->stagePending = false;
        }
    }

    /**
     * @brief A stage decided when an episode ended: at once for the environments between two
     *        episodes, at the end of its own episode for each other one (ApplyPendingStage).
     */
    void ChangeStage(std::string const& name, std::string const& payload)
    {
        ++stage_;
        for (auto const& entry : environments_)
        {
            entry->stagePending = !entry->needsReset;
            if (entry->needsReset)
            {
                entry->environment.ApplyCurriculumStage(name, payload);
                entry->appliedStage = name;
            }
        }
    }

    /** @brief Gives an environment whose episode just ended the stage that was waiting for it. */
    void ApplyPendingStage(TrainedEnvironment& entry, std::string const& name, std::string const& payload)
    {
        if (entry.stagePending && entry.needsReset)
        {
            entry.environment.ApplyCurriculumStage(name, payload);
            entry.appliedStage = name;
            entry.stagePending = false;
        }
    }

    /** @brief Whether the episode an environment just ended began under the stage now in force. */
    bool CountsForStage(TrainedEnvironment const& entry) const noexcept { return entry.episodeStage == stage_; }

    /** @brief Every environment starts an episode at its next step (the episodes in progress are abandoned). */
    void RestartEpisodes() noexcept
    {
        for (auto const& entry : environments_) entry->needsReset = true;
    }

    /** @brief Starts an episode in every environment whose last one ended, or that has none yet. */
    void ResetEnded()
    {
        bool any = false;
        for (auto const& entry : environments_)
        {
            if (entry->needsReset)
            {
                entry->episodeStage = stage_;
                entry->playedStage = entry->appliedStage;
                any = true;
            }
        }
        if (any)
        {
            if (asksFirst_)
            {
                for (auto const& entry : environments_)
                {
                    if (entry->needsReset) environment::AskReset(entry->environment);
                }
            }
            RunOnEach(&ResetOne);
        }
    }

    /**
     * @brief One step of every environment from its `signals.action`, then what each one acts
     *        on next (begin_step) when its episode goes on.
     * @param observers Called with the step of environment `observed`, between its step and its
     *        begin_step, on the caller's thread.
     * @param observed The environment the observers watch; none when it is not below Count().
     */
    void Step(runtime::ObserverSet& observers, std::size_t observed)
    {
        bool const watching = observed < environments_.size();
        // Environments that take turns prepare their next step after the observers, whichever is watched.
        observed_ = takeTurns_ ? AllWait : observed;
        if (measuring_)
        {
            MeasureStep();
        }
        else
        {
            if (asksFirst_)
            {
                for (auto const& entry : environments_)
                {
                    environment::AskStep(entry->environment, entry->signals.Commands());
                }
            }
            RunOnEach(&StepOne);
        }
        for (auto const& entry : environments_)
        {
            entry->needsReset = runtime::EndsEpisode(entry->end);
        }
        if (watching)
        {
            observers.Notify(environments_[observed]->signals.Observed());
        }
        for (std::size_t index = 0; index < environments_.size(); ++index)
        {
            TrainedEnvironment& entry = *environments_[index];
            if ((takeTurns_ || index == observed) && !entry.needsReset)
            {
                BeginNextStep(entry);
            }
        }
    }

private:
    /** @brief StepPool job: the reset of environment `index`, when it needs one. */
    static void ResetOne(void* context, std::size_t index)
    {
        TrainedEnvironment& entry = *static_cast<TrainingEnvironments*>(context)->environments_[index];
        if (entry.needsReset)
        {
            entry.signals.Reset(entry.environment);
        }
    }

    /**
     * @brief StepPool job: the step of environment `index`, then its begin_step. An environment
     *        that waits (the watched one, or all of them: observed_) stops after its step: the
     *        observers see it first (Step).
     */
    static void StepOne(void* context, std::size_t index)
    {
        TrainingEnvironments& self = *static_cast<TrainingEnvironments*>(context);
        TrainedEnvironment& entry = *self.environments_[index];
        StepSignals& signals = entry.signals;
        entry.end = entry.environment.Step(signals.Commands(), signals.observation.data(), signals.available.data(),
            signals.World(), signals.rewards.data(), signals.channels.data());
        bool const waits = self.observed_ == AllWait || index == self.observed_;
        if (!waits && !runtime::EndsEpisode(entry.end))
        {
            BeginNextStep(entry);
        }
    }

    /** @brief Runs a job on every environment: a plain loop on one thread, the pool on several. */
    void RunOnEach(runtime::StepPool::Job job)
    {
        if (pool_)
        {
            pool_->Run(job, this);
            return;
        }
        for (std::size_t index = 0; index < environments_.size(); ++index)
        {
            job(this, index);
        }
    }

    /** @brief One of the first steps of a run that chooses its threads: on the caller's thread, timed. */
    void MeasureStep()
    {
        auto const start = std::chrono::steady_clock::now();
        RunOnEach(&StepOne);
        fastestStep_ = std::min(fastestStep_, std::chrono::steady_clock::now() - start);
        if (++measuredSteps_ == MeasuredSteps)
        {
            ChooseThreads();
        }
    }

    /**
     * @brief Takes the threads when they would save more than they cost.
     * @details On `threads_` threads the steps of the environments take about 1/threads_ of the
     * time they take one after the other. The fastest of the measured steps is the one that
     * counts: it is not lengthened by whatever else the machine was doing, and a step that
     * pays at its fastest always pays.
     */
    void ChooseThreads()
    {
        measuring_ = false;
        auto const saved = fastestStep_ - fastestStep_ / static_cast<std::int64_t>(threads_);
        // In tenths of a microsecond: the steps of a small environment take less than one.
        std::ostringstream shown;
        shown << std::fixed << std::setprecision(1)
              << std::chrono::duration<double, std::micro>(fastestStep_).count();
        std::string const microseconds = shown.str();
        if (saved < WorthThreads)
        {
            std::cout << "Collection stays on one thread: a step of the " << environments_.size()
                      << " environments takes " << microseconds << " us, too little for threads to pay." << std::endl;
            return;
        }
        pool_ = std::make_unique<runtime::StepPool>(environments_.size(), threads_);
        std::cout << "Collection goes on on " << threads_ << " threads: a step of the " << environments_.size()
                  << " environments takes " << microseconds << " us." << std::endl;
    }

    /** @brief The state the agents of a continuing episode act on next (see StepSignals::Step). */
    static void BeginNextStep(TrainedEnvironment& entry)
    {
        StepSignals& signals = entry.signals;
        entry.environment.BeginStep(signals.observation.data(), signals.available.data(), signals.World());
    }

    /** @brief Value of observed_ when every environment waits for the observers before its begin_step. */
    static constexpr std::size_t AllWait = std::numeric_limits<std::size_t>::max();

    /** @brief Steps timed before a run chooses its threads. */
    static constexpr std::size_t MeasuredSteps = 64;
    /**
     * @brief What threads must save at each step to be taken: well above what handing the
     *        steps to them costs (about a microsecond when they are awake, tens when asleep).
     */
    static constexpr std::chrono::microseconds WorthThreads{25};

    std::vector<std::unique_ptr<TrainedEnvironment>> environments_;
    /** @brief Threads the environments step on when there are several of them (the size of the pool). */
    std::size_t threads_;
    /** @brief The threads beyond the caller's; none while the environments step on the caller's thread. */
    std::unique_ptr<runtime::StepPool> pool_;
    /** @brief The first steps are being timed to choose the threads (MeasureStep). */
    bool measuring_ = false;
    std::size_t measuredSteps_ = 0;
    std::chrono::steady_clock::duration fastestStep_ = std::chrono::steady_clock::duration::max();
    /** @brief Python games on the caller's thread: every request is sent before the first answer is read. */
    bool asksFirst_ = false;
    /** @brief The environments may share state (no parallel instances declared): see the class comment. */
    bool takeTurns_;
    /** @brief Environment watched during the step in progress, or AllWait (read by the step jobs). */
    std::size_t observed_ = 0;
    /** @brief Number of curriculum stage changes so far (see CountsForStage). */
    std::uint64_t stage_ = 0;
};

/** @brief The studio's weights, applied to every environment of the run, the ledger and the journal. */
runtime::WeightAnswer ApplyWeights(runtime::WeightRequest const& request, TrainingEnvironments& environments,
    runtime::RewardLedger& ledger, runtime::RunLogWriter& journal, std::uint64_t fromUpdate)
{
    std::vector<double> const previous = ledger.Weights();
    std::vector<double> next = previous;
    for (auto const& [channel, weight] : request.weights)
    {
        if (channel >= next.size() || !std::isfinite(weight))
        {
            return {request.id, false, "Refused: unknown channel or non-finite weight"};
        }
        next[channel] = weight;
    }
    try
    {
        environments.SetWeights(next, previous);
    }
    catch (std::exception const& error)
    {
        return {request.id, false, std::string("Refused by the environment: ") + error.what()};
    }
    ledger.SetWeights(next);
    journal.WriteWeights({fromUpdate, previous, next});
    return {request.id, true, "Applied from update " + std::to_string(fromUpdate)};
}

/**
 * @brief The weights a training run starts with: every environment gets the requested ones
 *        (EffectiveWeights), and they all answer the same.
 * @return The weights in force, as environment 0 reports them.
 */
std::vector<double> EffectiveTrainingWeights(TrainingEnvironments& environments, std::size_t channels,
    std::vector<double> const& requested)
{
    std::vector<double> const weights = EffectiveWeights(environments.At(0).environment, channels, requested);
    for (std::size_t index = 1; index < environments.Count(); ++index)
    {
        if (EffectiveWeights(environments.At(index).environment, channels, requested) != weights)
            throw std::runtime_error("the environments of the run do not report the same reward weights");
    }
    return weights;
}

/** @brief Position of the reward channel `name` in task.json; nothing when there is none. */
std::optional<std::size_t> ChannelIndex(std::vector<schema::RewardChannel> const& rewards, std::string const& name)
{
    for (std::size_t index = 0; index < rewards.size(); ++index)
    {
        if (rewards[index].name == name) return index;
    }
    return std::nullopt;
}

/**
 * @brief The weights --reward-weights FILE asks for: those the run would have without it, with
 *        the ones the file names replaced.
 * @param weights The weights of the resumed run; empty for a new one, which has the library's.
 * @param environment An environment of the run, which reports the library's weights.
 * @param file A JSON object {"Channel": weight}: channels of task.json, finite numbers.
 * @throws std::runtime_error for a file that is not such an object.
 */
std::vector<double> RequestedWeights(RunSetup const& setup, environment::Environment& environment, std::vector<double> weights,
    fs::path const& file)
{
    std::vector<schema::RewardChannel> const& rewards = setup.task.rewards;
    if (weights.empty())
    {
        weights.resize(rewards.size());
        environment.Weights(weights.data());
    }
    if (weights.size() != rewards.size())
        throw std::runtime_error("the reward weights of the run do not fit the rewards of task.json");
    std::ifstream input(file);
    if (!input) throw std::runtime_error("cannot read the reward weights " + file.string());
    nlohmann::json const requested = nlohmann::json::parse(input, nullptr, false);
    if (!requested.is_object())
        throw std::runtime_error(file.string() + ": the reward weights are a JSON object {\"Channel\": weight}");
    for (auto const& [name, value] : requested.items())
    {
        std::optional<std::size_t> const channel = ChannelIndex(rewards, name);
        if (!channel || !value.is_number() || !std::isfinite(value.get<double>()))
            throw std::runtime_error(file.string() + ": '" + name
                + "' is not a reward channel of task.json, or its weight is not a finite number");
        // An environment that stores floats reports 0.1 as 0.10000000149: the same weight changes nothing.
        double const weight = value.get<double>();
        if (static_cast<float>(weight) != static_cast<float>(weights[*channel])) weights[*channel] = weight;
    }
    return weights;
}

struct CurriculumEvaluationContext final
{
    std::string name;
    std::string payload;
    /** @brief Place of the stage in the curriculum, as reports record it. */
    std::size_t index = 0;
};

/**
 * @brief The stage play or eval was asked to play (--curriculum-stage NAME), read from the
 *        project's curriculum whether it is switched on or not; nothing without the option.
 * @details The policy keeps its saved context (the environment's training state); the stage
 * is applied on top of it, as a training applies it between two episodes.
 * @throws UsageError when the project declares no curriculum or has no such stage.
 */
std::optional<CurriculumEvaluationContext> RequestedStage(RunSetup const& setup, Options const& options)
{
    if (options.curriculumStage.empty()) return std::nullopt;
    if (setup.project.externalCurriculum.empty())
        throw UsageError("--curriculum-stage needs a curriculum declared by project.json (\"externalCurriculum\")");
    runtime::OrchestrationPlan const plan = runtime::LoadOrchestrationPlan(setup.project.root / setup.project.externalCurriculum);
    for (std::size_t index = 0; index < plan.stages.size(); ++index)
    {
        runtime::OrchestrationStage const& stage = plan.stages[index];
        if (stage.name == options.curriculumStage)
        {
            std::cout << "Curriculum stage '" << stage.name << "' selected.\n";
            return CurriculumEvaluationContext{stage.name, stage.payload, index};
        }
    }
    throw UsageError("unknown --curriculum-stage '" + options.curriculumStage + "'");
}

/**
 * @brief One campaign of `suite`: for each seed, an environment created with it; each episode
 *        starts with reset_evaluation (its place in the campaign) and reports its metrics.
 * @param trainingState The environment's training state the campaign is played at (the
 *        training run's, e.g. its curriculum level); nothing: as the environment starts.
 * @param recordedEpisodes Episodes of the campaign whose frames go to `replay`, from the
 *        first: the score covers the whole suite, the recording only these.
 * @param xray Decision X-ray of the recorded episodes (the probe never changes a signal);
 *        null: none. It follows the replay, so that its record i is replay frame i.
 * @param values The signals and the computed values of the same episodes; null: none.
 */
eval::EvaluationReport RunCampaign(RunSetup const& setup, eval::EvaluationSuite const& suite, Actor& actor,
    runtime::ObserverSet& observers, std::optional<std::string> const& trainingState,
    std::vector<double> const& weights, ipc::Worker* control, nlohmann::json* context = nullptr,
    CurriculumEvaluationContext const* curriculum = nullptr, view::ReplayWriter* replay = nullptr,
    std::uint64_t recordedEpisodes = std::numeric_limits<std::uint64_t>::max(), tools::XrayProbe* xray = nullptr,
    tools::ValueRecorder* values = nullptr)
{
    eval::EvaluationReport report;
    report.suite = suite.name;
    if (curriculum) report.curriculum = eval::CurriculumStage{curriculum->index, curriculum->name};
    StepSignals signals(setup.environment->Info(), setup.task);
    std::vector<double> metrics(setup.task.metrics.size());
    auto const total = static_cast<std::uint32_t>(suite.Episodes());
    std::uint32_t index = 0;
    std::unique_ptr<environment::Environment> instance;
    for (std::uint32_t const seed : suite.seeds)
    {
        CheckPlaying(control);
        if (!instance || !suite.campaignEnvironment)
        {
            instance = std::make_unique<environment::Environment>(setup.environment, setup.project.root, seed);
            instance->SetLearning(false);
            if (trainingState) instance->RestoreTrainingState(DecodeTrainingState(*trainingState).environment);
            if (curriculum) instance->ApplyCurriculumStage(curriculum->name, curriculum->payload);
            auto const effective = EffectiveWeights(*instance, setup.task.rewards.size(), weights);
            if (context && index == 0)
            {
                (*context)["effective_environment_state"] = instance->TrainingState();
                (*context)["reward_weights"] = effective;
            }
        }
        auto& environment = *instance;
        for (std::size_t repeat = 0; repeat < suite.episodesPerSeed; ++repeat)
        {
            environment.ResetEvaluation(
                seed, index, total, signals.current.data(), signals.currentAvailable.data(), signals.World());
            bool const recorded = index < recordedEpisodes;
            PlayedEpisode const played =
                PlayEpisode(environment, actor, signals, observers, Pace{}, control,
                    EpisodeRecording{recorded ? replay : nullptr, index, recorded ? xray : nullptr, recorded ? values : nullptr});
            eval::EpisodeResult result;
            result.seed = seed;
            result.episodeReturn = played.episodeReturn;
            result.length = played.steps;
            result.terminated = played.end == runtime::StepEnd::Terminated;
            if (!metrics.empty())
            {
                environment.EpisodeMetrics(metrics.data());
                result.metrics = metrics;
            }
            report.episodes.push_back(std::move(result));
            ++index;
        }
    }
    eval::Summarize(suite, report);
    return report;
}

/** @brief Gates or goal conditions as the journal writes them. */
std::vector<runtime::EvaluationGate> ToConditions(std::vector<eval::GateResult> const& results)
{
    std::vector<runtime::EvaluationGate> conditions;
    for (eval::GateResult const& result : results)
    {
        char const* comparison = result.gate.comparison == eval::Comparison::GreaterOrEqual ? ">=" : "<=";
        conditions.push_back({result.gate.metric, comparison, result.gate.threshold, result.value, result.passed});
    }
    return conditions;
}

/** @brief The campaign as a journal event: built-in metrics, then the aggregates. */
runtime::EvaluationRecord ToRecord(std::uint64_t update, eval::EvaluationReport const& report, bool promoted)
{
    runtime::EvaluationRecord record;
    record.update = update;
    record.suite = report.suite;
    record.episodes = report.episodes.size();
    record.passed = report.Passed();
    record.promoted = promoted;
    for (std::string const& name : eval::BuiltInMetrics())
    {
        record.metrics.emplace_back(name, report.Metric(name));
    }
    for (eval::NamedValue const& aggregate : report.aggregates)
    {
        record.metrics.emplace_back(aggregate.name, aggregate.value);
    }
    record.goalReached = report.GoalReached();
    record.gates = ToConditions(report.gates);
    record.goal = ToConditions(report.goal);
    return record;
}

/** @brief One line per campaign: its verdict, then each gate with its value. */
void PrintCampaign(eval::EvaluationReport const& report, std::optional<std::uint64_t> update, bool promoted)
{
    std::cout << "evaluation '" << report.suite << "'";
    if (update)
    {
        std::cout << " at update " << *update;
    }
    std::cout << ": " << report.episodes.size() << " episodes, " << (report.Passed() ? "passed" : "not passed");
    if (promoted)
    {
        std::cout << ", new BEST";
    }
    if (!report.goal.empty())
    {
        std::cout << (report.GoalReached() ? ", goal reached" : ", goal not reached");
    }
    for (std::vector<eval::GateResult> const* conditions : {&report.gates, &report.goal})
    {
        for (eval::GateResult const& gate : *conditions)
        {
            std::cout << "  [" << gate.gate.metric << " " << gate.value << (gate.passed ? " ok" : " not met") << "]";
        }
    }
    std::cout << std::endl;
}

/** @brief Whether a suite run during training has a campaign at this update (and always after the last). */
bool CampaignDue(eval::EvaluationSuite const& suite, std::uint64_t updates, bool last) noexcept
{
    return suite.everyUpdates != 0 && (last || updates % suite.everyUpdates == 0);
}

/** @brief The suites that have a campaign at this update, in the order they are played. */
std::vector<std::string> DueCampaigns(std::vector<eval::EvaluationSuite> const& suites, std::uint64_t updates, bool last)
{
    std::vector<std::string> due;
    for (eval::EvaluationSuite const& suite : suites)
    {
        if (CampaignDue(suite, updates, last)) due.push_back(suite.name);
    }
    return due;
}

/** @brief Of the campaigns a generation still waits for, those the project still runs during training. */
std::vector<std::string> CampaignsToResume(std::vector<eval::EvaluationSuite> const& suites,
    std::vector<std::string> const& pending)
{
    std::vector<std::string> due;
    for (eval::EvaluationSuite const& suite : suites)
    {
        bool const waits = std::find(pending.begin(), pending.end(), suite.name) != pending.end();
        if (waits && suite.everyUpdates != 0) due.push_back(suite.name);
    }
    return due;
}

/** @brief Whether the journal already holds the campaign of `suite` on update `updates` (a run killed just after it). */
bool CampaignJournaled(fs::path const& journal, std::string const& suite, std::uint64_t updates)
{
    std::vector<runtime::EvaluationRecord> const evaluations = runtime::LoadRunLog(journal).evaluations;
    return std::any_of(evaluations.begin(), evaluations.end(),
        [&](runtime::EvaluationRecord const& record) { return record.update == updates && record.suite == suite; });
}

/**
 * @brief Writes the curriculum status the Studio reads (stage, window, last decision), atomically.
 * @param text CurriculumEngine::StatusJson.
 */
void WriteCurriculumStatus(schema::Project const& project, std::string const& text)
{
    artifacts::WriteFileAtomically(project.CurriculumStatus(), [&text](std::ostream& output) { output << text; },
        artifacts::AtomicWriteOptions{}, "curriculum status");
}

/** @brief Independent reasons to finish after the scheduled campaigns of an update. */
struct CampaignOutcome final
{
    bool goalReached = false;
    bool curriculumEnded = false;
    /** @brief A promotion gave the training environments another stage: their episodes cannot go on. */
    bool trainingStageChanged = false;
};

/**
 * @brief Evaluate the just-published generation with its own actor, environment state and weights,
 *        and report each result to the common curriculum engine.
 * @details The generation names the campaigns it still waits for: each one is struck off once
 * its results are recorded, in the publication of the curriculum state it changed, so that a
 * run interrupted at any point plays the others again and counts none twice.
 * @param due Suites to play (DueCampaigns, or CampaignsToResume).
 * @param resumed The campaigns of an interrupted run: it may have recorded a result already.
 * @return Whether the requested suite or the common curriculum ended training, and whether a
 *         promotion changed the stage of the training environments (the caller then abandons
 *         the episodes in progress).
 */
CampaignOutcome RunDueCampaigns(RunSetup const& setup, Options const& options, std::uint64_t updates,
    std::vector<std::string> due, bool resumed,
    TrainingEnvironments& training, runtime::ObserverSet& observers, runtime::RunLogWriter& journal,
    ipc::Worker* control, runtime::CurriculumEngine* curriculum, PausedCurriculum const* paused)
{
    auto const generation = runtime::VerifyPublication(setup.project);
    if (!generation || generation->update != updates)
        throw std::runtime_error("training campaign requires the complete publication of update " + std::to_string(updates));
    auto const file = setup.project.TrainingPolicy();
    CampaignOutcome outcome;
    std::string publishedState = generation->state;
    std::optional<CurriculumEvaluationContext> evaluationContext;
    if (curriculum)
    {
        evaluationContext = CurriculumEvaluationContext{
            curriculum->StageName(), curriculum->Payload(curriculum->Stage()), curriculum->Stage()};
    }
    for (eval::EvaluationSuite const& suite : setup.suites)
    {
        auto const waiting = std::find(due.begin(), due.end(), suite.name);
        if (waiting == due.end())
        {
            continue;
        }
        auto const actor = OpenActor(setup, file, generation->policyDigest);
        auto report = RunCampaign(setup, suite, *actor, observers, generation->state,
            generation->rewardWeights, control, nullptr, evaluationContext ? &*evaluationContext : nullptr);
        report.policySha256 = generation->policyDigest;
        // The BEST keeps the training checkpoint published with the policy: networks and optimizers.
        eval::BestCandidate const candidate{file, setup.project.LatestCheckpoint(), generation->trainingDigest};
        // The BEST keeps the training state (a training resumes from it) and, apart, the stage
        // the campaign applied on top of it: a replay of the BEST plays what this campaign scored.
        std::optional<eval::CampaignStage> campaignStage;
        if (evaluationContext) campaignStage = eval::CampaignStage{evaluationContext->name, evaluationContext->payload};
        bool promoted = !suite.best.empty()
            && eval::OfferBest(setup.project.Checkpoints(), suite, updates, candidate, report, generation->state,
                generation->rewardWeights, campaignStage);
        if (resumed && !promoted && !suite.best.empty())
        {
            // Promoted just before the interruption: this campaign's own BEST does not rank above itself.
            auto const best = eval::ReadBest(setup.project.Checkpoints(), suite.name);
            promoted = best && best->update == updates && best->sha256 == generation->policyDigest;
        }
        if (!resumed || !CampaignJournaled(journal.Path(), suite.name, updates))
            journal.WriteEvaluation(ToRecord(updates, report, promoted));
        PrintCampaign(report, updates, promoted);
        // Every due suite observes the original evaluation context. The training state,
        // however, must include each completed campaign even if Stop interrupts a later one.
        bool curriculumChanged = false;
        if (curriculum)
        {
            std::vector<std::pair<std::string, double>> metrics;
            for (std::string const& name : eval::BuiltInMetrics()) metrics.emplace_back(name, report.Metric(name));
            for (eval::NamedValue const& aggregate : report.aggregates)
                metrics.emplace_back(aggregate.name, aggregate.value);
            std::size_t const active = curriculum->ActiveStage();
            runtime::CurriculumDecision const decision = curriculum->RecordEvaluation(report.suite, metrics, report.Passed());
            std::cout << "curriculum: " << decision.reason << std::endl;
            outcome.curriculumEnded = outcome.curriculumEnded || decision.completed;
            curriculumChanged = decision.changed;
            // The environments take the active stage before the state below is published: after
            // a promotion, the new stage's schedule at this update; after the completion, the
            // final stage, which a rehearsal block may have left.
            if (decision.changed || curriculum->ActiveStage() != active)
            {
                training.ApplyStage(curriculum->ActiveStageName(), curriculum->StagePayload());
                outcome.trainingStageChanged = true;
            }
        }
        // Once a campaign promotes, the others of this update are not played (below).
        if (curriculumChanged) due.clear();
        else due.erase(waiting);
        std::string const state = EncodeTrainingState(training.TrainingStates(), curriculum, paused);
        if (state != publishedState)
        {
            // Reuse the published artifact bytes: a curriculum transition does not update weights.
            runtime::PublishGeneration(setup.project, updates, state, generation->rewardWeights,
                [&](fs::path const& learner, fs::path const& policy) {
                    fs::copy_file(setup.project.LatestCheckpoint(), learner);
                    fs::copy_file(file, policy);
                    if (artifacts::Sha256OfFile(learner) != generation->trainingDigest
                        || artifacts::Sha256OfFile(policy) != generation->policyDigest)
                    {
                        throw std::runtime_error("published artifacts changed during curriculum state publication");
                    }
                },
                due);
            publishedState = state;
            // The promotion is published: the status the Studio reads must name the new stage too.
            if (curriculum) WriteCurriculumStatus(setup.project, curriculum->StatusJson());
        }
        else runtime::SetPendingCampaigns(setup.project, due);
        outcome.goalReached = outcome.goalReached || (suite.name == options.untilPassed && report.GoalReached());
        // Every due campaign evaluated the stage captured before this loop. Once it
        // promotes, another suite must wait for a publication under the new payload.
        if (curriculumChanged) break;
    }
    return outcome;
}

/**
 * @brief What learns in a training run: a single-agent learner (decide, append, update when
 *        full) or a team learner (act, observe; it updates by itself).
 */
class Trainee
{
public:
    virtual ~Trainee() = default;
    /** @brief Environments the learner collects from at each step (network_abi.h). */
    virtual std::size_t Environments() const = 0;
    /**
     * @brief The actions of every environment from its `signals.current`, into its
     *        `signals.action`, environment 0 first (the sampling draws in that order).
     */
    virtual void Decide(TrainingEnvironments& environments) = 0;
    /** @brief Records the step every environment just made (TrainingEnvironments::Step), in the same order. */
    virtual void Record(TrainingEnvironments& environments) = 0;
    /**
     * @brief The episodes in progress were abandoned between two rollouts (the environments
     *        are about to be reset): the next Decide opens new episodes.
     */
    virtual void RestartEpisode() = 0;
    /** @brief Whether the rollout is complete: time for Update. */
    virtual bool Ready() const = 0;
    /** @brief The update (made now, or by the team learner at its last step). */
    virtual PpokitUpdateStatistics Update() = 0;
    /** @brief Write both members of a completed update into the unpublished staging directory. */
    virtual void Save(fs::path const& training, fs::path const& policy) = 0;
    /**
     * @brief Whether the learner undoes an update that fails (network::UndoesFailedUpdates):
     *        only then is its state after a failure the one of the last completed update.
     */
    virtual bool UndoesFailedUpdates() const = 0;
    virtual void Load(fs::path const& trainingFile) = 0;
    virtual std::uint64_t Updates() const = 0;
    /** @brief The PPO settings of the journal header (`plan`: training.json's). */
    virtual runtime::NamedValues SettingsValues(schema::TrainingPlan const& plan) const = 0;
    /** @brief The update's metrics, in the journal's names. */
    virtual runtime::NamedValues UpdateMetrics(PpokitUpdateStatistics const& statistics) const = 0;
    /** @brief Probes of the last update, when the learner made some. */
    virtual std::vector<runtime::ProbeRecord> UpdateProbes(std::uint64_t update) const = 0;
    /**
     * @brief Threads the updates may compute on, the caller's included (0: one per processor).
     * @return False when the network library has no such option (its updates stay as they are).
     */
    virtual bool SetUpdateThreads(std::size_t threads) = 0;
};

class SingleTrainee final : public Trainee
{
public:
    SingleTrainee(RunSetupNetwork const& network, fs::path const& project, std::uint32_t probeEvery,
        schema::TrainingPlan const& plan)
        : learner_(network, project), probeEvery_(probeEvery), plan_(plan),
          undoesFailedUpdates_(network::UndoesFailedUpdates(network->Info().backend)),
          logProbabilities_(learner_.Environments()), values_(learner_.Environments()),
          nextValues_(learner_.Environments()), observations_(learner_.Environments()),
          actions_(learner_.Environments()), valued_(learner_.Environments())
    {
        if (probeEvery_ != 0) learner_.SetProbeInterval(probeEvery_);
    }

    std::size_t Environments() const override { return values_.size(); }

    /**
     * @brief Every environment's decision from one call: the learner runs its networks once
     *        over all of them and draws the actions in environment order, which gives what
     *        deciding for each in turn gives, bit for bit (network_abi.h). A library without
     *        ppokit_learner_decide_all sees what it always saw: Decide for each environment in turn.
     */
    void Decide(TrainingEnvironments& environments) override
    {
        // The buffers of an environment swap at each step: their addresses are read again.
        for (std::size_t index = 0; index < values_.size(); ++index)
        {
            StepSignals& signals = environments.At(index).signals;
            observations_[index] = signals.current.data();
            actions_[index] = signals.action.data();
        }
        learner_.DecideAll(observations_.data(), actions_.data(), logProbabilities_.data(), values_.data());
    }

    /**
     * @brief Stores each environment's transition as the in-process collector does.
     * @details A library that values several observations in one call (Learner::ValuesAtOnce)
     * is asked once; another sees the calls it always saw, environment after environment.
     */
    void Record(TrainingEnvironments& environments) override
    {
        if (learner_.ValuesAtOnce())
        {
            RecordValuedAtOnce(environments);
        }
        else
        {
            RecordInTurn(environments);
        }
    }
    /**
     * @brief Between two rollouts a single agent's learner holds no step of the episode; only
     *        networks with a memory (a gru block) have something to forget.
     */
    void RestartEpisode() override { learner_.RestartEpisode(); }
    bool Ready() const override { return learner_.Full(); }
    PpokitUpdateStatistics Update() override { return learner_.Update(); }
    void Save(fs::path const& training, fs::path const& policy) override { learner_.Save(training, policy); }
    bool UndoesFailedUpdates() const override { return undoesFailedUpdates_; }
    void Load(fs::path const& trainingFile) override { learner_.Load(trainingFile); }
    std::uint64_t Updates() const override { return learner_.Updates(); }
    runtime::NamedValues SettingsValues(schema::TrainingPlan const& plan) const override
    {
        return runtime::SettingsValues(plan);
    }
    runtime::NamedValues UpdateMetrics(PpokitUpdateStatistics const& statistics) const override
    {
        return Metrics(statistics, plan_);
    }
    std::vector<runtime::ProbeRecord> UpdateProbes(std::uint64_t update) const override
    {
        if (probeEvery_ == 0 || update % probeEvery_ != 0) return {};
        return ProbeRecords(update, learner_.Probes());
    }
    bool SetUpdateThreads(std::size_t threads) override { return learner_.SetUpdateThreads(threads); }

private:
    /** @brief The transition of environment `index`'s step, but for its next value. */
    PpokitTransition TransitionOf(TrainedEnvironment const& entry, std::size_t index) const noexcept
    {
        StepSignals const& signals = entry.signals;
        PpokitTransition transition{};
        transition.observation = signals.current.data();
        transition.action = signals.action.data();
        transition.logProbability = logProbabilities_[index];
        transition.value = values_[index];
        transition.reward = signals.rewards[0];
        transition.end = static_cast<std::uint32_t>(entry.end);
        return transition;
    }

    /**
     * @brief For each environment in turn, environment 0 first: Value of the step it is
     *        bootstrapped on (a step that did not terminate), then Append.
     * @details The calls, and their order, of the libraries written before ValueAll: a
     * library that keeps a state between them sees what it always saw.
     */
    void RecordInTurn(TrainingEnvironments& environments)
    {
        for (std::size_t index = 0; index < values_.size(); ++index)
        {
            TrainedEnvironment const& entry = environments.At(index);
            auto const environment = static_cast<std::uint32_t>(index);
            PpokitTransition transition = TransitionOf(entry, index);
            if (entry.end != runtime::StepEnd::Terminated)
            {
                transition.nextValue = learner_.Value(entry.signals.observation.data(), environment);
            }
            learner_.Append(transition, environment);
        }
    }

    /** @brief One ValueAll for every step that did not terminate, then Append for each environment in turn. */
    void RecordValuedAtOnce(TrainingEnvironments& environments)
    {
        std::size_t bootstrapped = 0;
        for (std::size_t index = 0; index < values_.size(); ++index)
        {
            TrainedEnvironment const& entry = environments.At(index);
            if (entry.end != runtime::StepEnd::Terminated)
            {
                valued_[bootstrapped] = static_cast<std::uint32_t>(index);
                observations_[bootstrapped] = entry.signals.observation.data();
                ++bootstrapped;
            }
        }
        learner_.ValueAll(valued_.data(), observations_.data(), nextValues_.data(), bootstrapped);
        bootstrapped = 0;
        for (std::size_t index = 0; index < values_.size(); ++index)
        {
            TrainedEnvironment const& entry = environments.At(index);
            PpokitTransition transition = TransitionOf(entry, index);
            if (entry.end != runtime::StepEnd::Terminated)
            {
                transition.nextValue = nextValues_[bootstrapped++];
            }
            learner_.Append(transition, static_cast<std::uint32_t>(index));
        }
    }

    network::Learner learner_;
    std::uint32_t const probeEvery_;
    /** @brief Names the metrics of its algorithm. */
    schema::TrainingPlan const plan_;
    /** @brief The backend undoes a failed update (network::UndoesFailedUpdates). */
    bool undoesFailedUpdates_ = false;
    /** @brief What the learner decided for each environment, kept until its step is recorded. */
    std::vector<double> logProbabilities_;
    std::vector<double> values_;
    /** @brief The values the steps being recorded are bootstrapped on, in the order of `valued_`. */
    std::vector<double> nextValues_;
    /** @brief One buffer per environment, as the learner takes them (network_abi.h). */
    std::vector<float const*> observations_;
    std::vector<float*> actions_;
    /** @brief The environments whose step being recorded did not terminate. */
    std::vector<std::uint32_t> valued_;
};

class TeamTrainee final : public Trainee
{
public:
    /**
     * @param network The team's network library.
     * @param project Folder of the project.
     * @param rolloutSteps training.json "rollout_steps": with the PPOKit graph backend, the
     *        steps of all environments together that fill a rollout (the step that fills it
     *        runs the update).
     */
    TeamTrainee(RunSetupNetwork const& network, fs::path const& project, std::size_t rolloutSteps)
        : learner_(network, project), graphBackend_(network->Info().backend != nullptr
              && std::string(network->Info().backend) == PPOKIT_GRAPH_DYNAMIC_BACKEND),
          undoesFailedUpdates_(network::UndoesFailedUpdates(network->Info().backend)),
          stepsPerUpdate_(rolloutSteps / std::max<std::size_t>(learner_.Environments(), 1)),
          observations_(learner_.Environments()), available_(learner_.Environments()),
          actions_(learner_.Environments()), rewards_(learner_.Environments()), ends_(learner_.Environments())
    {
    }

    std::size_t Environments() const override { return ends_.size(); }

    void Decide(TrainingEnvironments& environments) override
    {
        // The buffers of an environment swap at each step: their addresses are read again.
        for (std::size_t index = 0; index < ends_.size(); ++index)
        {
            StepSignals& signals = environments.At(index).signals;
            observations_[index] = signals.current.data();
            available_[index] = signals.currentAvailable.data();
            actions_[index] = signals.action.data();
        }
        learner_.Act(observations_.data(), available_.data(), actions_.data(), false);
    }

    void Record(TrainingEnvironments& environments) override
    {
        for (std::size_t index = 0; index < ends_.size(); ++index)
        {
            TrainedEnvironment const& entry = environments.At(index);
            observations_[index] = entry.signals.observation.data();
            available_[index] = entry.signals.available.data();
            rewards_[index] = entry.signals.rewards.data();
            ends_[index] = static_cast<std::uint32_t>(entry.end);
        }
        try
        {
            updated_ = learner_.Observe(observations_.data(), available_.data(), rewards_.data(), ends_.data());
        }
        catch (std::exception const& failure)
        {
            // A native team learner says nothing of the state a failure leaves it in: the run ends on it.
            if (!undoesFailedUpdates_) throw;
            if (!FillsRollout()) throw std::runtime_error(RefusedStep(failure.what()));
            KeepFailure(failure.what());
        }
        observedSteps_ = updated_ ? 0 : observedSteps_ + 1;
    }
    void RestartEpisode() override { learner_.RestartEpisode(); }
    bool Ready() const override { return updated_; }
    /**
     * @brief The statistics of the update the learner made at its last step.
     * @throws std::runtime_error with the learner's message when that step failed (KeepFailure).
     */
    PpokitUpdateStatistics Update() override
    {
        updated_ = false;
        if (failure_) throw std::runtime_error(*failure_);
        return learner_.Statistics();
    }
    void Save(fs::path const& training, fs::path const& policy) override { learner_.Save(training, policy); }
    bool UndoesFailedUpdates() const override { return undoesFailedUpdates_; }
    void Load(fs::path const& trainingFile) override { learner_.Load(trainingFile); }
    std::uint64_t Updates() const override { return learner_.Updates(); }
    runtime::NamedValues SettingsValues(schema::TrainingPlan const& plan) const override
    {
        auto values = TeamSettingsValues(learner_.Settings());
        core::PpoSettings const settings = plan.Settings();
        if (graphBackend_)
        {
            // These graph optimizer and distribution settings come from training.json;
            // native team backends may instead own their settings independently.
            values.emplace_back("target_kl", settings.targetKl);
            values.emplace_back("max_gradient_norm", settings.maxGradientNorm);
            values.emplace_back("actor_learning_rate", settings.actorLearningRate);
            values.emplace_back("critic_learning_rate", settings.criticLearningRate);
            values.emplace_back("initial_log_std", settings.initialLogStd);
            values.emplace_back("minimum_log_std", settings.minimumLogStd);
            values.emplace_back("maximum_log_std", settings.maximumLogStd);
        }
        return values;
    }
    runtime::NamedValues UpdateMetrics(PpokitUpdateStatistics const& statistics) const override
    {
        return TeamMetrics(statistics);
    }
    std::vector<runtime::ProbeRecord> UpdateProbes(std::uint64_t update) const override
    {
        return ProbeRecords(update, learner_.Probes());
    }
    bool SetUpdateThreads(std::size_t threads) override { return learner_.SetUpdateThreads(threads); }

private:
    /**
     * @brief A team learner updates inside its last Record: a failure there is kept and
     *        thrown by Update, where the run handles an update its learner could not make
     *        (EndAfterFailedUpdate), as for a single agent.
     * @details The PPOKit team learner undid a failed update and then accepts to save the
     * state of the last completed one; after any other failure (a step it refused during the
     * rollout) it refuses the save, and the run ends without one, as it did.
     */
    void KeepFailure(std::string cause)
    {
        failure_ = std::move(cause);
        updated_ = true;
    }

    /**
     * @brief Whether the step being recorded is the one that fills the rollout, so the one
     *        that runs the update: a failure of any other step is a step the learner refused.
     * @details Without a known rollout length every failure is taken for the update's, as before.
     */
    bool FillsRollout() const noexcept { return stepsPerUpdate_ == 0 || observedSteps_ + 1 == stepsPerUpdate_; }

    /** @brief The message of a step the learner refused during a rollout: no update was made nor undone. */
    std::string RefusedStep(std::string const& cause) const
    {
        return "the team learner refused step " + std::to_string(observedSteps_ + 1) + " of the rollout of update "
            + std::to_string(learner_.Updates() + 1) + " (nothing of that rollout is saved): " + cause;
    }

    network::TeamLearner learner_;
    /** @brief The shared graph module: its settings come from training.json (SettingsValues). */
    bool graphBackend_ = false;
    /** @brief The backend undoes a failed update (network::UndoesFailedUpdates). */
    bool undoesFailedUpdates_ = false;
    /** @brief Steps recorded per update (Record calls), 0 when unknown; and those since the last update. */
    std::size_t stepsPerUpdate_ = 0;
    std::size_t observedSteps_ = 0;
    /** @brief What the learner reported when its last Record failed; reported by Update. */
    std::optional<std::string> failure_;
    /** @brief One buffer per environment, as the learner takes them (network_abi.h). */
    std::vector<float const*> observations_;
    std::vector<std::uint8_t const*> available_;
    std::vector<float*> actions_;
    std::vector<double const*> rewards_;
    std::vector<std::uint32_t> ends_;
    bool updated_ = false;
};

std::unique_ptr<Trainee> CreateTrainee(RunSetup const& setup, std::uint32_t probeEvery = 0)
{
    RunSetupNetwork const& network = setup.network;
    fs::path const& project = setup.project.root;
    if (network->Info().agentCapacity > 1)
    {
        return std::make_unique<TeamTrainee>(network, project, setup.rolloutSteps);
    }
    return std::make_unique<SingleTrainee>(network, project, probeEvery, setup.plan);
}

/**
 * @brief Records the step's weighted channels of every agent of an environment that acted;
 *        closes their episodes at its end.
 * @param firstStream Ledger stream of the environment's first agent (its agents follow).
 */
void RecordStep(runtime::RewardLedger& ledger, TrainedEnvironment& entry, std::size_t firstStream)
{
    StepSignals const& signals = entry.signals;
    for (std::size_t agent = 0; agent < signals.agents; ++agent)
    {
        if (signals.currentAvailable[agent] != 0)
        {
            ledger.RecordWeighted(firstStream + agent, signals.channels.data() + agent * signals.channelCount,
                signals.rewards[agent]);
            entry.acted[agent] = 1;
        }
    }
    if (!entry.needsReset)
    {
        return;
    }
    for (std::size_t agent = 0; agent < signals.agents; ++agent)
    {
        if (entry.acted[agent] != 0)
        {
            ledger.EndEpisode(firstStream + agent);
            entry.acted[agent] = 0;
        }
    }
}

/**
 * @brief Forgets the episodes in progress of a training run, abandoned between two rollouts
 *        because the curriculum gave the training environments another stage.
 * @details A stage may rebuild the world (another team, another scenario), so the episodes
 * cannot go on: every environment is reset before its next step. The learner opens new
 * episodes at its next decision, and the journal does not add the rewards of an abandoned
 * episode to the next one. Harmless for an episode that had just ended.
 */
void AbandonEpisodes(Trainee& trainee, runtime::RewardLedger& ledger, TrainingEnvironments& environments)
{
    trainee.RestartEpisode();
    for (std::size_t index = 0; index < environments.Count(); ++index)
    {
        TrainedEnvironment& entry = environments.At(index);
        for (std::size_t agent = 0; agent < entry.acted.size(); ++agent)
        {
            ledger.AbandonEpisode(index * entry.acted.size() + agent);
            entry.acted[agent] = 0;
        }
        entry.shaping.Reset();
    }
    environments.RestartEpisodes();
}

/**
 * @brief The files of a training run: its checkpoint, policy, journal, environment states,
 *        and the BEST of each suite with its generations.
 */
std::vector<fs::path> RunFiles(RunSetup const& setup)
{
    schema::Project const& project = setup.project;
    fs::path const checkpoints = project.Checkpoints();
    std::vector<fs::path> files{project.LatestCheckpoint(), project.TrainingPolicy(), project.Journal(),
        runtime::TrainingStateFolder(checkpoints), checkpoints / "generation.json",
        // The learning history of the run and the timelines made from it: a fresh run starts its own.
        runtime::HistoryFolder(checkpoints), checkpoints / runtime::TimelineFolderName};
    auto const best = eval::BestRunFiles(checkpoints, setup.suites, project.TrainingPolicy());
    files.insert(files.end(), best.begin(), best.end());
    if (!project.externalCurriculumProgress.empty())
        files.push_back(project.root / project.externalCurriculumProgress);
    return files;
}

/**
 * @brief The former run of a project while a run that does not resume takes its place.
 * @details Such a run starts from nothing of an earlier one: Archive() moves the former
 * run's files to checkpoints/archive/run-..., never overwriting them. It is the point of no
 * return of a fresh start, so Train reaches it only after everything that can refuse the
 * new run has been checked. Until Keep(), leaving the scope (the new run could not open its
 * first file) puts the former run back: a run that did not start leaves the project as it
 * found it.
 */
class FormerRunArchive final
{
public:
    explicit FormerRunArchive(RunSetup const& setup)
        : checkpoints_(setup.project.Checkpoints()), files_(RunFiles(setup))
    {
    }
    FormerRunArchive(FormerRunArchive const&) = delete;
    FormerRunArchive& operator=(FormerRunArchive const&) = delete;

    ~FormerRunArchive()
    {
        if (!folder_) return;
        try
        {
            runtime::RestoreArchivedRun(checkpoints_, *folder_, files_);
            std::cerr << "The new run did not start: the former run is back in place.\n";
        }
        catch (std::exception const& error)
        {
            std::cerr << error.what() << '\n';
        }
    }

    /** @brief Archives the former run, if there is one; a move that fails is undone by ArchiveRun. */
    void Archive()
    {
        folder_ = runtime::ArchiveRun(checkpoints_, files_);
        if (folder_) std::cout << "The former run is archived in " << folder_->string() << ".\n";
    }

    /** @brief The new run has started: the former one stays in its archive. */
    void Keep() noexcept { folder_.reset(); }

private:
    fs::path checkpoints_;
    std::vector<fs::path> files_;
    /** @brief Where the former run was moved; empty before Archive, after Keep and without a former run. */
    std::optional<fs::path> folder_;
};

/**
 * @brief Gives a resumed run's environments the states saved with its checkpoint.
 * @throws std::runtime_error when states were saved but none of the checkpoint's update.
 */
void RestoreResumedEnvironments(TrainingEnvironments& environments, fs::path const& checkpoints,
    std::uint64_t updates)
{
    std::vector<runtime::SavedTrainingState> const saved = runtime::ReadTrainingStates(checkpoints);
    if (saved.empty())
    {
        // A checkpoint of an earlier ppokit-run: the environment keeps the state it read itself.
        std::cout << "No environment state saved with this checkpoint: the environment keeps its own.\n";
        return;
    }
    std::optional<std::string> const state = runtime::TrainingStateOfUpdate(saved, updates);
    if (!state)
    {
        throw std::runtime_error(runtime::TrainingStateFolder(checkpoints).string()
            + " has no environment state of update " + std::to_string(updates)
            + ", the update of the checkpoint: the checkpoint and the states are of different runs");
    }
    environments.RestoreTrainingStates(DecodeTrainingState(*state));
}

/**
 * @brief What a generation publishes besides the learner, as it stands at an update boundary.
 * @details Read at every update where a save would read it, saved or not: after a failed
 * update the environments, the reward weights and the curriculum have played its rollout,
 * and the generation of the last completed update is published from this record, exactly
 * as a save at that update would have published it (EndAfterFailedUpdate). An environment's
 * training state is a few counters (environment_abi.h): reading it at each update costs
 * little next to a rollout.
 */
struct UpdateBoundary final
{
    /** @brief EncodeTrainingState of the environments and of the curriculum. */
    std::string state;
    /** @brief Reward weights in force. */
    std::vector<double> weights;
    /** @brief CurriculumEngine::StatusJson of the running curriculum; nothing without one. */
    std::optional<std::string> curriculumStatus;
};

/**
 * @brief Reads the update boundary the run is at.
 * @param environments Environments of the run, for their states.
 * @param weights Reward weights in force.
 * @param curriculum Curriculum of the run, or null.
 * @param paused Curriculum progress carried by a run without curriculum, or null.
 */
UpdateBoundary ReadBoundary(TrainingEnvironments const& environments, std::vector<double> const& weights,
    runtime::CurriculumEngine const* curriculum, PausedCurriculum const* paused)
{
    UpdateBoundary boundary{EncodeTrainingState(environments.TrainingStates(), curriculum, paused), weights, {}};
    if (curriculum != nullptr) boundary.curriculumStatus = curriculum->StatusJson();
    return boundary;
}

/**
 * @brief Stages both artifacts of the learner and publishes them with the state of `boundary`.
 * @param trainee The learner, at the update of `boundary` (or back at it after a failed update).
 * @param campaigns Suites to play on this generation (runtime::PublishedGeneration::pendingCampaigns).
 */
void PublishBoundary(Trainee& trainee, schema::Project const& project, UpdateBoundary const& boundary,
    std::vector<std::string> const& campaigns = {})
{
    runtime::PublishGeneration(project, trainee.Updates(), boundary.state, boundary.weights,
        [&](fs::path const& training, fs::path const& policy) { trainee.Save(training, policy); }, campaigns);
    if (boundary.curriculumStatus) WriteCurriculumStatus(project, *boundary.curriculumStatus);
}

/** @brief Stage both artifacts and publish them with the state of their update. */
void SaveRun(Trainee& trainee, schema::Project const& project, TrainingEnvironments const& environments,
    std::vector<double> const& weights, runtime::CurriculumEngine const* curriculum, PausedCurriculum const* paused,
    std::vector<std::string> const& campaigns = {})
{
    PublishBoundary(trainee, project, ReadBoundary(environments, weights, curriculum, paused), campaigns);
}

/**
 * @brief The curriculum progress a standard run must carry: the one of the resumed generation.
 * @param state State of the resumed generation.
 * @param update Update of that generation.
 * @return Nothing when the generation holds no curriculum progress.
 */
std::optional<PausedCurriculum> CurriculumToCarry(TrainingStateEnvelope const& state, std::uint64_t update)
{
    if (!state.curriculum) return std::nullopt;
    // Already paused: the pause started with the first standard run, not with this one.
    return PausedCurriculum{*state.curriculum, state.curriculumPausedSince.value_or(update)};
}

/**
 * @brief Restores the curriculum progress of the resumed generation.
 * @param curriculum Engine of the plan that runs now.
 * @param state State of the resumed generation.
 * @param startUpdate Update the training resumes from.
 * @param restartChanged --restart-curriculum: a plan that changed since the checkpoint starts
 *        again instead of being refused.
 * @param changed Receives, when the plan changed and starts again, the start of the sentence
 *        that says so ("The curriculum changed since the checkpoint (...)"); the caller ends
 *        it with the stage it starts again at.
 * @return False when the generation holds no progress that applies to this plan: the caller
 *         then starts the plan (at the stage reached when `changed` is set, as for a first
 *         run otherwise).
 * @throws std::runtime_error when an in-flight state belongs to another plan (a changed plan
 *         is refused on resume, unless `restartChanged`); it names the option that keeps the agent.
 */
bool RestoreCurriculumProgress(runtime::CurriculumEngine& curriculum, TrainingStateEnvelope const& state,
    std::uint64_t startUpdate, bool restartChanged, std::string& changed)
{
    if (!state.curriculum) return false;
    if (!state.curriculumPausedSince)
    {
        try
        {
            curriculum.RestoreJson(*state.curriculum);
        }
        catch (std::invalid_argument const& error)
        {
            if (!restartChanged)
                throw std::runtime_error(std::string(error.what())
                    + ". Run again with --restart-curriculum to keep the trained agent.");
            changed = std::string("The curriculum changed since the checkpoint (") + error.what() + ")";
            return false;
        }
        return true;
    }
    // The curriculum was switched off for a while. Its plan may have been edited meanwhile:
    // the saved progress then describes stages that no longer exist as they were.
    try
    {
        curriculum.RestoreJson(*state.curriculum);
    }
    catch (std::invalid_argument const& error)
    {
        changed = std::string("The curriculum changed while it was switched off (") + error.what() + ")";
        return false;
    }
    if (startUpdate < *state.curriculumPausedSince)
        throw std::runtime_error("published curriculum pause is later than the resumed update");
    std::uint64_t const without = startUpdate - *state.curriculumPausedSince;
    curriculum.SkipUpdates(without);
    std::cout << "Curriculum switched on again: "
              << (curriculum.Completed() ? std::string("all its stages are passed")
                      : "it continues at stage '" + curriculum.StageName() + "'")
              << " (" << without << " updates were trained without it).\n";
    return true;
}

/** @brief Apply CI/client selections to configuration before the common engine owns it. */
runtime::OrchestrationPlan SelectedCurriculumPlan(runtime::OrchestrationPlan plan, Options const& options)
{
    if (!options.curriculumLastStage.empty())
    {
        auto const last = std::find_if(plan.stages.begin(), plan.stages.end(), [&](auto const& stage) {
            return stage.name == options.curriculumLastStage;
        });
        if (last == plan.stages.end())
            throw UsageError("unknown --curriculum-last-stage '" + options.curriculumLastStage + "'");
        plan.stages.erase(last + 1, plan.stages.end());
    }
    for (runtime::OrchestrationStage& stage : plan.stages)
    {
        if (options.curriculumThreshold && stage.promotion.source == runtime::PromotionSource::Evaluation)
            stage.promotion.threshold = *options.curriculumThreshold;
        if (options.curriculumHostileZones || !options.curriculumObjectiveLayout.empty())
        {
            nlohmann::json payload = nlohmann::json::parse(stage.payload);
            if (options.curriculumHostileZones) payload["hostileZones"] = *options.curriculumHostileZones;
            if (!options.curriculumObjectiveLayout.empty())
                payload["objectiveLayout"] = options.curriculumObjectiveLayout;
            stage.payload = payload.dump();
        }
    }
    return plan;
}

/**
 * @brief Refuses a curriculum that waits for an evaluation suite the project does not have: its
 *        stage would never be passed.
 */
void RequireStageSuites(runtime::OrchestrationPlan const& plan, RunSetup const& setup)
{
    for (runtime::OrchestrationStage const& stage : plan.stages)
    {
        std::string const& suite = stage.promotion.suite;
        if (stage.promotion.source == runtime::PromotionSource::Evaluation && !suite.empty()
            && FindSuite(setup.suites, suite) == nullptr)
        {
            throw std::runtime_error("PPOKit curriculum: stage '" + stage.name + "' waits for the evaluation suite '" + suite
                + "', which " + setup.project.Evaluations().string() + " does not have" + tools::AvailableSuites(setup.suites));
        }
    }
}

/**
 * @brief Refuses a run whose learner does not collect from the environments training.json asks for.
 * @details The PPOKit graph networks read "environments" themselves; a native network library
 * follows a single environment.
 */
void RequireEnvironments(RunSetup const& setup, Trainee const& trainee)
{
    if (trainee.Environments() == setup.environments)
    {
        return;
    }
    throw std::runtime_error(setup.project.Training().filename().string() + " asks for "
        + std::to_string(setup.environments) + " environments (\"environments\"), but the network library "
        + setup.network->Path().filename().string() + " collects from " + std::to_string(trainee.Environments())
        + ": only the PPOKit graph networks collect from several environments; set \"environments\" to 1");
}

/**
 * @brief Threads that step the environments of a training run.
 * @details Environments that may share state (a library that does not declare parallel
 * instances) take turns on the main thread, whatever --threads says.
 */
std::size_t CollectionThreads(RunSetup const& setup, Options const& options)
{
    if (setup.environment->Info().parallelInstances == 0)
    {
        return 1;
    }
    return runtime::CollectionThreads(options.threads.value_or(0), setup.environments);
}

/**
 * @brief Gives the learner the threads of --threads for its updates (auto: one per processor).
 * @details The threads change the time of an update and nothing it computes; a learner takes
 * them only for the passes large enough to pay, and creates none before. A network library
 * without the option keeps its updates as they are.
 * @return The threads the updates may use.
 */
std::size_t GiveUpdateThreads(Trainee& trainee, Options const& options)
{
    std::size_t const requested = options.threads.value_or(0);
    std::size_t const threads = runtime::UpdateThreadCount(requested);
    return threads > 1 && trainee.SetUpdateThreads(requested) ? threads : 1;
}

/** @brief Says how a run of several environments collects; a run of one prints what it always did. */
void AnnounceCollection(RunSetup const& setup, TrainingEnvironments const& environments)
{
    if (environments.Count() == 1)
    {
        return;
    }
    std::cout << "Collecting from " << environments.Count() << " environments on " << environments.Threads()
              << (environments.Threads() == 1 ? " thread." : " threads.");
    if (environments.ThreadsConsidered() != 0)
    {
        std::cout << " The first steps tell whether " << environments.ThreadsConsidered() << " threads would pay.";
    }
    if (setup.environment->Info().parallelInstances == 0)
    {
        std::cout << " The environment library " << setup.environment->Path().filename().string()
                  << " does not declare parallel instances: its environments step one after the other.";
    }
    std::cout << std::endl;
}

/**
 * @brief Follows the Studio's choice of the environment the observers watch, between two steps.
 * @details The observers are created again when the choice changes: their frames start over,
 * which a view reads as a new run (its trails are cleared) and not as a jump of the world it
 * was showing. Observers only watch, so the training is the same whichever environment they
 * follow. Should the new observers fail to start, the former ones go on with the new environment.
 * @param observed The environment watched; updated to the requested one.
 */
void WatchRequestedEnvironment(ipc::Worker& control, RunSetup const& setup, std::size_t environments,
    std::size_t& observed, std::unique_ptr<runtime::ObserverSet>& observers)
{
    std::size_t const requested = control.ObservedEnvironment();
    // A request read before the environments existed was not checked against their number.
    if (requested == observed || requested >= environments)
    {
        return;
    }
    observed = requested;
    try
    {
        auto restarted = std::make_unique<runtime::ObserverSet>(setup.task, setup.graphs.observers,
            setup.environment->Info().agentCapacity, setup.settings.seed);
        observers = std::move(restarted);
    }
    catch (std::exception const& error)
    {
        std::cerr << "The observers could not restart (" << error.what() << "): they go on with environment "
                  << requested << "." << std::endl;
    }
    std::cout << "The observers now watch environment " << requested << "." << std::endl;
}

/**
 * @brief Gives the curriculum the episode an environment just ended, for a promotion on
 *        training episodes: the stage it was played at, whether the stage's flag metric
 *        measured it, and with what result. Only an episode played at the stage being learned
 *        counts for its promotion: one of a rehearsal block, or begun before any stage was
 *        applied, counts for none.
 * @throws std::runtime_error when the criterion's metric is not a flag of task.json.
 */
runtime::CurriculumDecision RecordCurriculumEpisode(RunSetup const& setup, runtime::CurriculumEngine& curriculum,
    TrainedEnvironment& entry)
{
    std::optional<std::size_t> const played = curriculum.StageIndex(entry.playedStage);
    if (!played)
        return {false, false, "Episode played at no stage of the curriculum ignored."};
    std::vector<double> metrics(setup.task.metrics.size());
    if (!metrics.empty()) entry.environment.EpisodeMetrics(metrics.data());
    std::string metric = curriculum.Criterion().metric;
    if (metric.size() > 5 && metric.compare(metric.size() - 5, 5, ".rate") == 0)
        metric.resize(metric.size() - 5);
    auto const found = std::find_if(setup.task.metrics.begin(), setup.task.metrics.end(),
        [&](schema::EpisodeMetric const& candidate) { return candidate.name == metric; });
    if (found == setup.task.metrics.end())
        throw std::runtime_error("curriculum episode metric '" + metric + "' is absent from task.json");
    if (found->kind != schema::MetricKind::Flag)
        throw std::runtime_error("curriculum episode metric '" + metric + "' must be a task flag");
    std::size_t const index = static_cast<std::size_t>(found - setup.task.metrics.begin());
    bool const eligible = std::isfinite(metrics[index]);
    return curriculum.RecordEpisode(*played, eligible, eligible && metrics[index] >= 0.5);
}

/**
 * @brief Keeps the policy of the current update in the learning history of the run
 *        (--history-every): the policy alone, with the state and the reward weights an
 *        evaluation of it needs, as PublishBoundary publishes them.
 * @details Outside the publication protocol: nothing of the published generation is read or
 * written, and the learner only writes its actor. The history is a convenience: a snapshot
 * that cannot be kept is reported and the training goes on.
 * @param trainee The learner, at the update of `boundary`.
 * @param checkpoints Checkpoints folder of the project.
 * @param boundary State and reward weights of that update.
 * @param settings Period and size of the history.
 */
void SnapshotHistory(Trainee& trainee, fs::path const& checkpoints, UpdateBoundary const& boundary,
    runtime::HistorySettings const& settings)
{
    std::uint64_t const update = trainee.Updates();
    try
    {
        fs::path const stage = runtime::BeginSnapshot(checkpoints, update);
        trainee.Save({}, stage / runtime::HistoryPolicyFile);
        runtime::WriteSnapshotContext(stage, boundary.state, boundary.weights);
        runtime::CommitSnapshot(checkpoints, update, settings);
    }
    catch (runtime::HistoryUpkeepError const& failure)
    {
        std::cerr << "Learning history: " << failure.what() << '\n';
    }
    catch (std::exception const& failure)
    {
        std::cerr << "The history snapshot of update " << update << " was not kept: " << failure.what() << '\n';
    }
}

/**
 * @brief Drops the snapshots of a resumed run beyond its checkpoint: they belong to a
 *        trajectory that no longer exists (a run killed after them).
 * @details The history is a convenience: a history that cannot be tidied now (a folder held on
 * Windows) is reported and the run goes on. A snapshot left beyond the checkpoint is replaced
 * when the run keeps that update again, and the Time machine tells a timeline built on it from
 * the new one by its policy digest.
 * @param checkpoints Checkpoints folder of the project.
 * @param update Update the run resumes at.
 */
void DropAbandonedSnapshots(fs::path const& checkpoints, std::uint64_t update)
{
    try
    {
        runtime::DropHistoryAfter(checkpoints, update);
    }
    catch (std::exception const& failure)
    {
        std::cerr << "The learning history could not be tidied at the resume (snapshots beyond update " << update
                  << " may remain): " << failure.what() << '\n';
    }
}

/** @brief Exit code of a training that ended on an update its learner could not make. */
constexpr int FailedUpdateExitCode = 1;

/** @brief What a failed update's message adds once the last good state is published: what a resume does. */
constexpr char const* ResumeAfterFailureNotice =
    "train --resume restarts from that saved state (learner, environments, curriculum, reward weights): "
    "the rollout of the failed update is dropped, and the resumed run is not bit-identical to a run that "
    "never failed.\n";

/**
 * @brief Ends a training whose learner failed an update (a non-finite loss, gradient or value).
 * @details What is published is exactly the generation of the last completed update, as a
 * save at that update publishes it: the learner undid the failed update (weights, optimizers,
 * statistics, and its generator as that update left it), and the environments' states, the
 * reward weights and the curriculum, which played the failed rollout, are published as
 * `boundary` recorded them at that update. Nothing of the failed update is published nor
 * journaled. A learner that refuses to save in that situation leaves the last published
 * generation as it is, and the message says so. Only the PPOKit graph backends promise that
 * undo (Trainee::UndoesFailedUpdates): the state of any other library after a failure may be
 * half an update, and nothing is saved.
 * @param trainee The learner, after its failed update.
 * @param project Project whose generation is published.
 * @param boundary What the last completed update publishes besides the learner.
 * @param published Update of the generation already published by this run, if any.
 * @param cause What the learner reported.
 * @return FailedUpdateExitCode.
 */
int EndAfterFailedUpdate(Trainee& trainee, schema::Project const& project, UpdateBoundary const& boundary,
    std::optional<std::uint64_t> published, std::string const& cause)
{
    std::uint64_t const good = trainee.Updates();
    std::cout << std::flush;
    std::cerr << "Update " << good + 1 << " failed: " << cause << '\n';
    if (!trainee.UndoesFailedUpdates())
    {
        std::cerr << "This network library does not promise to undo a failed update: its state is not saved. ";
        if (published) std::cerr << "The last checkpoint is the one of update " << *published << ".\n";
        else std::cerr << "This run saved no checkpoint.\n";
        return FailedUpdateExitCode;
    }
    if (published == good)
    {
        std::cerr << "The learner undid it. The last good state, update " << good << ", is already saved: "
                  << ResumeAfterFailureNotice;
        return FailedUpdateExitCode;
    }
    try
    {
        PublishBoundary(trainee, project, boundary);
        std::cerr << "The learner undid it. The last good state, update " << good
                  << ", is saved as a save at that update would have saved it: " << ResumeAfterFailureNotice;
    }
    catch (std::exception const& refusal)
    {
        std::cerr << "The last good state, update " << good << ", could not be saved (" << refusal.what() << "). ";
        if (published) std::cerr << "The last checkpoint is the one of update " << *published << ".\n";
        else std::cerr << "This run saved no checkpoint.\n";
    }
    return FailedUpdateExitCode;
}

/**
 * @brief Exit code of a training stopped on request (Studio Stop, Ctrl+C, SIGTERM).
 * @details 0, as a Studio stop always was; but a run asked to train --until-passed SUITE that
 * stops before SUITE passed did not reach its goal: NotPassedExitCode, as when its budget
 * ends, so that a script never reads an interrupted search for success. (The Studio does
 * not pass --until-passed.)
 */
int StoppedExitCode(Options const& options, std::uint64_t updates)
{
    if (options.untilPassed.empty()) return 0;
    std::cout << "Suite '" << options.untilPassed << "' did not pass by update " << updates << ".\n";
    return NotPassedExitCode;
}

/**
 * @brief `path` as an argument of a line to copy: as it is when it has only letters, digits
 *        and `_ - . /` (the current folder, a file of it), between quotes otherwise.
 */
std::string PathArgument(fs::path const& path)
{
    std::string const text = path.string();
    bool const plain = !text.empty() && text.front() != '-'
        && std::all_of(text.begin(), text.end(), [](unsigned char const character) {
               return std::isalnum(character) != 0 || character == '_' || character == '-' || character == '.'
                   || character == '/';
           });
    return plain ? text : tools::QuotedPath(path);
}

/** @brief The library of the project's Visualiseur, the view ppokit-viewer draws with; empty without one. */
fs::path VisualiserLibrary(RunSetup const& setup)
{
    for (schema::ObserverSpec const& observer : setup.graphs.observers)
    {
        auto const config = nlohmann::json::parse(observer.config, nullptr, false);
        if (observer.component.library && config.is_object() && config.contains("port")) return observer.component.library->Path();
    }
    return {};
}

/**
 * @brief What to do after a training, for someone at a terminal: the lines of the project's
 *        README.md that evaluate the agent and show it, with the project as it was given.
 * @details Evaluated on the suite kept for the final check when there is one (it does not run
 * during training: the confirmation suite of the templates), else on the suites of eval/.
 * Watched, for a project with a Visualiseur: a replay of the suite that followed the
 * training, then the viewer on it. Without one, or without a suite to replay, play prints
 * what each episode returned.
 */
void PrintNextSteps(RunSetup const& setup, Options const& options)
{
    auto const& suites = setup.suites;
    auto const duringTraining = [](eval::EvaluationSuite const& suite) { return suite.everyUpdates != 0; };
    auto const confirmation = std::find_if_not(suites.begin(), suites.end(), duringTraining);
    auto const followed = std::find_if(suites.begin(), suites.end(), duringTraining);
    std::string const project = PathArgument(options.project);
    std::cout << "Next:\n";
    // eval needs a suite; a project without one has play.
    if (!suites.empty())
        std::cout << "  evaluate it:  ppokit-run eval --project " << project
                  << (confirmation == suites.end() ? std::string() : " --suite " + confirmation->name) << '\n';
    fs::path view = VisualiserLibrary(setup);
    if (view.empty() || suites.empty())
    {
        std::cout << "  play it:      ppokit-run play --project " << project << std::endl;
        return;
    }
    // Beside project.json, the viewer finds it by its name, as project.json and network.json do.
    std::error_code error;
    if (fs::equivalent(view.parent_path(), setup.project.root, error)) view = setup.project.root / view.stem();
    std::string const& suite = (followed == suites.end() ? suites.front() : *followed).name;
    std::cout << "  watch it:     ppokit-run eval --replay --xray --project " << project << " --suite " << suite << '\n'
              << "                ppokit-viewer --view " << PathArgument(view.lexically_normal()) << " --replay "
              << PathArgument(eval::EvaluationReportPath(setup.project.Checkpoints(), suite).replace_extension(".ppkr")
                      .lexically_normal())
              << std::endl;
}

/**
 * @brief What a training by imitation learns from, before it starts.
 * @throws std::exception for demonstrations that cannot be used, and for a curriculum, which only changes what is played.
 */
void AnnounceImitation(RunSetup const& setup, Options const& options)
{
    if (!options.noCurriculum && (setup.project.RunsCommonCurriculum() || !options.curriculum.empty()))
    {
        throw UsageError("imitation learns from demonstrations, not from stages: switch the curriculum off (--no-curriculum, or "
                         "its switch in Studio)");
    }
    demonstrations::Demonstrations const lines = demonstrations::LoadDemonstrations(setup.project.root, setup.task);
    std::vector<std::uint8_t> const aside =
        demonstrations::KeptAside(lines, setup.plan.imitation.Whole(core::ImitationParameter::ValidationEvery));
    auto const kept = std::count(aside.begin(), aside.end(), std::uint8_t{1});
    std::cout << "Learning from " << aside.size() - static_cast<std::size_t>(kept) << " demonstrated episodes, " << kept
              << " more kept aside to check the copy:\n";
    tools::PrintDemonstrations(std::cout, lines, setup.task);
    if (kept == 0)
        std::cout << "Nothing is kept aside: the agreement below is measured on what the agent learns from. Only the tests, where it "
                     "plays, will say what the copy is worth. Record several episodes to have a check.\n";
}

/** @brief Updates of this session that only fill the replay memory. */
std::size_t FillingUpdates(RunSetup const& setup, bool resumed)
{
    std::size_t const remembered = setup.plan.improvement.demonstrations
        ? demonstrations::LoadDemonstrations(setup.project.root, setup.task).Lines() : 0;
    return setup.plan.UpdatesBeforeLearning(resumed, remembered);
}

int Evaluate(RunSetup const& setup, Options const& options, ipc::Worker* control);
fs::path ReportPath(RunSetup const& setup, Options const& options, std::string const& suite);

/** @brief Whether `report` says what the present teacher gets on the present suite, in the game as it is trained. */
bool ScoresTeacher(RunSetup const& setup, fs::path const& report, std::string const& teacher, eval::EvaluationSuite const& suite)
{
    std::ifstream in(report, std::ios::binary);
    auto const read = in ? nlohmann::json::parse(in, nullptr, false) : nlohmann::json();
    auto const scenario = setup.project.SettingsFile();
    return read.is_object() && read.value("policy_sha256", std::string()) == teacher
        && read.value("evaluation_suite_sha256", std::string()) == eval::SuiteSha256(suite)
        && !read.contains("curriculum")
        && read.value("scenario_sha256", std::string()) == (scenario ? artifacts::Sha256OfFile(*scenario) : std::string());
}

/**
 * @brief Plays the teacher, when the environment has one, on the suites that follow the training: the score its copy is
 *        compared with.
 * @details A resumed training keeps a report that still holds; a new one always plays the teacher, since a game may read
 * files this program does not know. A teacher that fails stops nothing: the agent learns from the files.
 */
void ScoreTeacher(RunSetup const& setup, bool resume, ipc::Worker* control)
{
    if (!setup.environment->HasTeacher())
    {
        // The score of a teacher that is gone is no longer one to reach.
        Options former;
        former.teacher = true;
        std::error_code ignored;
        for (eval::EvaluationSuite const& suite : setup.suites) fs::remove(ReportPath(setup, former, suite.name), ignored);
        return;
    }
    std::string const digest = artifacts::Sha256OfFile(setup.environment->Path());
    Options asked;
    asked.teacher = true;
    for (eval::EvaluationSuite const& suite : setup.suites)
    {
        if (suite.everyUpdates == 0) continue;
        fs::path const report = ReportPath(setup, asked, suite.name);
        if (resume && ScoresTeacher(setup, report, digest, suite)) continue;
        asked.suite = suite.name;
        std::cout << "The teacher plays the test first: its score is the one to reach.\n";
        try
        {
            (void)Evaluate(setup, asked, control);
        }
        catch (std::exception const& failure)
        {
            std::error_code ignored;
            fs::remove(report, ignored);
            std::cerr << "The teacher could not play the test, so there is no score to compare the agent with: " << failure.what() << '\n';
        }
    }
}

/** @brief Takes the writer lock: at once, or once an eval or a play has finished the interrupted save it holds it for. */
runtime::WriterLock HoldTraining(schema::Project const& project)
{
    constexpr std::chrono::milliseconds patience{3000};
    constexpr std::chrono::milliseconds release{200};
    auto const started = std::chrono::steady_clock::now();
    for (;;)
    {
        try
        {
            return runtime::WriterLock(tools::TrainingOutputs(project));
        }
        catch (runtime::WriterLockHeld const&)
        {
            auto const waited = std::chrono::steady_clock::now() - started;
            if (waited >= (runtime::SaveInProgress(project) ? patience : release)) throw;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds{20});
    }
}

int Train(RunSetup const& setup, Options const& options, ipc::Worker* control)
{
    schema::Project const& project = setup.project;
    // Reject unsupported probes before even creating a lock file or recovering an interrupted publication.
    if (options.probeEvery != 0 && setup.task.maximumAgents > 1)
        throw UsageError("--probe-every is for a single agent and this project is a team. Remove the option and set "
                         "\"probes\": { \"every\": 10 } in training.json.");
    if (options.probeEvery != 0 && !setup.network->SupportsSingleAgentProbes())
        throw UsageError("--probe-every: this network library cannot measure the blocks of a single agent. Remove the "
                         "option (the train command of project.json may hold it). Teams use \"probes\" in training.json.");
    runtime::WriterLock const writer = HoldTraining(project);
    fs::path const checkpoints = project.Checkpoints();
    fs::path const journalPath = project.Journal();
    fs::create_directories(checkpoints);
    runtime::RecoverPublication(project);
    eval::RemoveAbandonedBestFiles(checkpoints);
    bool const haveCheckpoint = fs::is_regular_file(project.LatestCheckpoint());
    if (options.requireResume && !haveCheckpoint)
        throw std::runtime_error("--resume requires the training checkpoint at " + project.LatestCheckpoint().string());
    bool const autoResume = !setup.profile || setup.profile->resumeIfAvailable != 0;
    bool const resume = haveCheckpoint && !options.fresh && (options.requireResume || autoResume);
    // A manifest commits this project to a complete generation. Losing the learner must never
    // turn a requested/default continuation into an implicit fresh run.
    if (!haveCheckpoint && !options.fresh && fs::exists(checkpoints / "generation.json"))
        throw std::runtime_error("published training checkpoint is missing: " + project.LatestCheckpoint().string() + ". Put it back, or start a new training with --fresh");
    // From here to the journal nothing of a former run is moved or written: a run that is
    // refused (learner, curriculum, options, environment, observers) leaves the project as it is.
    if (setup.plan.Imitates()) AnnounceImitation(setup, options);
    std::unique_ptr<Trainee> const trainee = CreateTrainee(setup, options.probeEvery);
    RequireEnvironments(setup, *trainee);
    (void)GiveUpdateThreads(*trainee, options);
    std::optional<runtime::PublishedGeneration> generation;
    if (resume)
    {
        generation = runtime::VerifyPublication(project);
        trainee->Load(project.LatestCheckpoint());
        if (generation && generation->update != trainee->Updates())
            throw std::runtime_error("learner update differs from publication");
        std::cout << "Resuming from " << project.LatestCheckpoint().string() << " at update " << trainee->Updates()
                  << ".\n";
    }
    if (std::size_t const filling = FillingUpdates(setup, resume); filling != 0)
    {
        std::cout << (filling == 1 ? "The first update of this session only fills" : "The first " + std::to_string(filling)
                + " updates of this session only fill")
                  << " the replay memory: the agent plays and learns nothing yet.\n";
    }
    auto const startUpdate = trainee->Updates();
    fs::path curriculumFile = options.curriculum;
    if (!curriculumFile.empty() && curriculumFile.is_relative()) curriculumFile = project.root / curriculumFile;
    if (!options.noCurriculum && curriculumFile.empty() && project.RunsCommonCurriculum())
        curriculumFile = project.root / project.externalCurriculum;
    // No curriculum runs. Whatever switched it off (project.json, --no-curriculum, a run
    // without the --curriculum FILE of the former ones), a resumed generation's progress is
    // carried unchanged; only a run that does not resume (--fresh) forgets it.
    std::optional<PausedCurriculum> pausedCurriculum;
    if (curriculumFile.empty())
    {
        if (generation) pausedCurriculum = CurriculumToCarry(DecodeTrainingState(generation->state), generation->update);
        // A curriculum that never ran and is switched off in project.json, as in every new
        // project, has nothing to say: the line is for a choice of this run, or a progress to keep.
        if (!project.externalCurriculum.empty())
        {
            if (options.noCurriculum || pausedCurriculum)
                std::cout << "Curriculum switched off "
                          << (options.noCurriculum ? "by --no-curriculum" : "in " + project.Manifest().filename().string())
                          << ": standard training (its stages are kept).\n";
        }
        else if (pausedCurriculum)
            std::cout << "No curriculum runs: standard training.\n";
        if (pausedCurriculum)
            std::cout << "Its progress up to update " << pausedCurriculum->since
                      << " is kept for when it is switched on again.\n";
    }
    std::optional<runtime::CurriculumEngine> curriculum;
    if (!curriculumFile.empty())
    {
        runtime::OrchestrationPlan const plan = SelectedCurriculumPlan(runtime::LoadOrchestrationPlan(curriculumFile), options);
        RequireStageSuites(plan, setup);
        curriculum.emplace(plan);
        if (generation)
        {
            TrainingStateEnvelope const state = DecodeTrainingState(generation->state);
            std::string changed;
            if (RestoreCurriculumProgress(*curriculum, state, startUpdate, options.restartCurriculum, changed))
            {
                if (!options.curriculumStage.empty() && curriculum->StageName() != options.curriculumStage)
                    throw UsageError("--curriculum-stage '" + options.curriculumStage
                        + "' differs from resumed stage '" + curriculum->StageName() + "'");
            }
            else
            {
                // The stage named; else, for a plan that changed, the stage the training had
                // reached (the rule the Studio announces, editor::ResumeOfCurriculumState);
                // else the first one.
                std::size_t stage = 0;
                if (!options.curriculumStage.empty())
                    stage = curriculum->StageIndex(options.curriculumStage).value_or(curriculum->Stages());
                else if (!changed.empty())
                    stage = editor::ResumeOfCurriculumState(plan, *state.curriculum).index;
                if (stage == curriculum->Stages())
                    throw UsageError("unknown --curriculum-stage '" + options.curriculumStage + "'");
                curriculum->Restore(stage, 0, 0, startUpdate, startUpdate);
                if (!changed.empty())
                    std::cout << changed << ": the trained agent is kept and the curriculum starts again at stage '"
                              << curriculum->StageName() << "'.\n";
            }
        }
        else if (resume)
        {
            // Historical checkpoints predate the common state envelope. They are a baseline,
            // not an in-flight common curriculum: attach the plan at its first stage now.
            std::size_t const stage = options.curriculumStage.empty() ? 0
                : curriculum->StageIndex(options.curriculumStage).value_or(curriculum->Stages());
            if (stage == curriculum->Stages())
                throw UsageError("unknown --curriculum-stage '" + options.curriculumStage + "'");
            curriculum->Restore(stage, 0, 0, startUpdate, startUpdate);
        }
        else if (!options.curriculumStage.empty())
        {
            auto const stage = curriculum->StageIndex(options.curriculumStage);
            if (!stage) throw UsageError("unknown --curriculum-stage '" + options.curriculumStage + "'");
            curriculum->Restore(*stage, 0, 0, startUpdate, startUpdate);
        }
    }
    if (options.untilCurriculum && !curriculum)
        throw UsageError("--until-curriculum requires a curriculum that is declared and switched on, or --curriculum FILE");
    auto absoluteLimit = options.untilUpdate;
    if (!options.untilCurriculum && !absoluteLimit && !options.updates && setup.profile)
        absoluteLimit = setup.profile->maxUpdates;
    constexpr std::uint64_t defaultAdditionalUpdates = 100;
    constexpr std::uint64_t defaultSaveInterval = 10;
    std::uint64_t const additional = options.updates.value_or(defaultAdditionalUpdates);
    if (!absoluteLimit && additional > std::numeric_limits<std::uint64_t>::max() - startUpdate)
        throw UsageError("requested training update would overflow");
    std::uint64_t const target = options.untilCurriculum ? std::numeric_limits<std::uint64_t>::max()
        : (absoluteLimit ? *absoluteLimit : startUpdate + additional);
    std::uint64_t const saveEvery = options.saveEvery.value_or(setup.profile ? setup.profile->checkpointEvery : defaultSaveInterval);
    std::uint64_t environmentSeed = ResumedSeed(setup.settings.seed + 1, startUpdate);
    if (setup.profile)
    {
        if (setup.profile->randomizeTrainingSeed != 0) environmentSeed = std::random_device{}();
        else if (startUpdate == 0) environmentSeed = setup.profile->trainingSeed;
        else environmentSeed = setup.environment->RunProfile(project.root, startUpdate).trainingSeed;
    }
    // "auto" (nothing, or 0) leaves the choice to the run: it takes the threads only if they pay.
    TrainingEnvironments environments(setup, environmentSeed, setup.environments,
        CollectionThreads(setup, options), options.threads.value_or(0) == 0);
    environments.SetLearning(true);
    if (generation) environments.RestoreTrainingStates(DecodeTrainingState(generation->state));
    else if (resume) RestoreResumedEnvironments(environments, checkpoints, startUpdate);
    else
    {
        // A fresh run: what the environments may have read of an earlier one (a curriculum) goes.
        // The former run is still in place here (it is archived below): the empty state is
        // what makes an environment forget it, as the environment ABI says.
        environments.ForgetTrainingStates();
    }
    if (curriculum)
        environments.ApplyStage(curriculum->ActiveStageName(), curriculum->StagePayload());
    std::uint64_t updates = trainee->Updates();
    std::size_t const initialCurriculumStage = curriculum ? curriculum->Stage() : 0;
    std::size_t const channels = setup.task.rewards.size();
    std::vector<double> restoredWeights;
    // A resumed run keeps the weights it was trained with, but for those --reward-weights names; its journal
    // then records the change (RunLogWriter::Resume).
    if (generation) restoredWeights = generation->rewardWeights;
    else if (resume) restoredWeights = WeightsInForce(journalPath, updates, channels);
    std::vector<double> const formerWeights = restoredWeights;
    if (!options.rewardWeights.empty())
        restoredWeights = RequestedWeights(setup, environments.At(0).environment, std::move(restoredWeights), options.rewardWeights);
    auto const weights = EffectiveTrainingWeights(environments, channels, restoredWeights);

    if (setup.plan.improvement.demonstrations) tools::CheckDemonstratedWeights(project, setup.task, weights, resume);

    runtime::RunHeader header;
    header.task = setup.task.name;
    for (std::size_t channel = 0; channel < channels; ++channel)
    {
        header.channels.push_back(
            {setup.task.rewards[channel].name, setup.task.rewards[channel].label, weights[channel]});
    }
    header.settings = trainee->SettingsValues(setup.plan);
    header.settings.emplace_back("environment_seed", static_cast<double>(environmentSeed));
    header.settings.emplace_back("checkpoint_every", static_cast<double>(saveEvery));
    // A run of one environment keeps the journal it always wrote.
    if (environments.Count() > 1)
        header.settings.emplace_back("environments", static_cast<double>(environments.Count()));
    std::size_t const agents = setup.environment->Info().agentCapacity;
    runtime::RewardLedger ledger(weights, agents * environments.Count());
    // The discount the learner trains with (a team library may own its settings): the ledger's
    // discounted sums and the potential shaping must use it.
    double trainedGamma = setup.settings.gamma;
    for (auto const& [name, value] : header.settings)
    {
        if (name == "gamma") trainedGamma = value;
    }
    ledger.SetDiscount(trainedGamma);
    bool const potentials = std::any_of(setup.task.rewards.begin(), setup.task.rewards.end(),
        [](schema::RewardChannel const& channel) { return channel.potential; });
    if (potentials && std::abs(trainedGamma - setup.settings.gamma) > 1e-6)
    {
        throw std::runtime_error("\"potential\" reward channels are shaped with training.json's gamma "
            + std::to_string(setup.settings.gamma) + ", but the learner trains with " + std::to_string(trainedGamma)
            + ": set the same discount");
    }
    auto observers = std::make_unique<runtime::ObserverSet>(setup.task, setup.graphs.observers, agents,
        setup.settings.seed);
    // The environment the observers watch: the first, until the Studio chooses another.
    std::size_t observed = 0;
    if (control) control->SetObservableEnvironments(static_cast<std::uint32_t>(environments.Count()));
    // Before the files of the former run move: a stop during this test leaves the project as it is.
    if (setup.plan.Imitates() || setup.plan.improvement.Asked()) ScoreTeacher(setup, resume, control);
    // Everything that can refuse the run has accepted it: a run that does not resume now takes
    // the place of the former one, which is put back if the journal cannot be opened.
    FormerRunArchive formerRun(setup);
    if (!resume) formerRun.Archive();
    runtime::RunLogWriter journal = resume ? runtime::RunLogWriter::Resume(journalPath, header, updates, &ledger)
                                           : runtime::RunLogWriter(journalPath, header);
    formerRun.Keep();
    if (auto const& kept = journal.Kept())
        std::cerr << "The journal of the run could not be continued (" << kept->reason << "): it is kept in "
                  << kept->file.string() << " and a new one starts.\n";
    // The Studio reads where the curriculum stands from its status: it is written when the run
    // starts (a new run, a curriculum that starts again) and at each stage it reaches, not only
    // with a checkpoint.
    if (curriculum) WriteCurriculumStatus(project, curriculum->StatusJson());
    std::size_t statusStage = curriculum ? curriculum->Stage() : 0;
    bool statusCompleted = curriculum && curriculum->Completed();
    // Every stage is already passed: the loop below trains nothing, and the run says so.
    bool const nothingLeft = statusCompleted;

    // JSBSim resumes at a new episode. An environment's reset waits until a transition actually
    // needs it (TrainedEnvironment::needsReset), so a boundary checkpoint retains the stream
    // for the next start.
    std::optional<std::uint64_t> published;
    if (resume) published = startUpdate;
    // The new weights belong to the checkpoint from now on: a run killed before its next save keeps them.
    if (resume && !options.rewardWeights.empty() && restoredWeights != formerWeights)
        SaveRun(*trainee, project, environments, ledger.Weights(), curriculum ? &*curriculum : nullptr,
            pausedCurriculum ? &*pausedCurriculum : nullptr, generation ? generation->pendingCampaigns : std::vector<std::string>{});
    runtime::HistorySettings const history{options.historyEvery,
        static_cast<std::size_t>(options.historyKeep.value_or(runtime::DefaultHistoryKeep))};
    // Every resume drops the snapshots beyond its checkpoint, with or without --history-every.
    if (resume) DropAbandonedSnapshots(checkpoints, updates);
    // The generation a failed update publishes: the one of the last completed update.
    UpdateBoundary boundary = ReadBoundary(environments, ledger.Weights(), curriculum ? &*curriculum : nullptr,
        pausedCurriculum ? &*pausedCurriculum : nullptr);
    // A new run starts its history with its untrained policy.
    if (history.every != 0 && !resume) SnapshotHistory(*trainee, checkpoints, boundary, history);
    auto const start = std::chrono::steady_clock::now();
    auto curriculumStageStarted = start;
    if (!setup.plan.Imitates())
    {
        std::cout << "Training environment seed " << environmentSeed << ", checkpoint every " << saveEvery << ".\n";
        AnnounceCollection(setup, environments);
    }
    if (curriculum)
        std::cout << "Curriculum stage " << curriculum->Stage() + 1 << "/" << curriculum->Stages()
                  << " '" << curriculum->StageName() << "'.\n";
    if (nothingLeft)
        std::cout << "The curriculum is completed: nothing is left to train. To train further, change a stage of "
                  << curriculumFile.filename().string() << " or train with --no-curriculum.\n";
    else if (options.untilCurriculum) std::cout << "Training '" << setup.task.name << "' until the curriculum completes.\n";
    else std::cout << "Training '" << setup.task.name << "' up to update " << target << ".\n";
    // One stop decision for the Studio (control channel) and the terminal (Ctrl+C, SIGTERM).
    tools::StopSignals const stopSignals(tools::TrainingStopNotice);
    tools::StopGate<ipc::Worker> stopGate(control);
    // Plays the campaigns due on the generation of this update; false when a stop interrupted one.
    auto const playCampaigns = [&](std::vector<std::string> const& due, bool resumed, CampaignOutcome& outcome) {
        std::size_t const stage = curriculum ? curriculum->Stage() : 0;
        try
        {
            outcome = RunDueCampaigns(setup, options, updates, due, resumed, environments, *observers, journal, control,
                curriculum ? &*curriculum : nullptr, pausedCurriculum ? &*pausedCurriculum : nullptr);
        }
        catch (RunStopped const&)
        {
            // The generation of this update was published before its campaigns; the one
            // stopped is not reported (a partial campaign is no score), the next run plays it.
            std::cout << "Stopped on request during the evaluation at update " << updates
                      << ", checkpoint saved." << std::endl;
            return false;
        }
        // The promotion gave the training environments their new stage after this update's
        // rollout: as after a stage change at an update, the next step starts an episode.
        if (outcome.trainingStageChanged) AbandonEpisodes(*trainee, ledger, environments);
        if (curriculum && curriculum->Stage() != stage) curriculumStageStarted = std::chrono::steady_clock::now();
        return true;
    };
    auto const announceGoal = [&] {
        std::cout << "Suite '" << options.untilPassed << "' passed at update " << updates << ", checkpoint saved."
                  << std::endl;
        // The Studio has its buttons for what comes next.
        if (!control) PrintNextSteps(setup, options);
    };
    bool stagePassed = false;
    if (generation && !generation->pendingCampaigns.empty())
    {
        // The former run was interrupted between this checkpoint and its evaluations.
        auto const due = CampaignsToResume(setup.suites, generation->pendingCampaigns);
        CampaignOutcome outcome;
        if (due.empty()) runtime::SetPendingCampaigns(project, {});
        else std::cout << "Playing the evaluation of update " << updates << " that the former run did not finish." << std::endl;
        if (!due.empty() && !playCampaigns(due, true, outcome)) return StoppedExitCode(options, updates);
        if (outcome.goalReached)
        {
            announceGoal();
            return 0;
        }
        stagePassed = options.oneCurriculumStage && curriculum && curriculum->Stage() != initialCurriculumStage;
        if (stagePassed) std::cout << "The selected curriculum stage passed at update " << updates << "." << std::endl;
    }
    while (!stagePassed && updates < target && (!curriculum || !curriculum->Completed()))
    {
        if (!stopGate.Continue())
        {
            // No transition has been collected for the next update.
            if (published != updates)
            {
                stopGate.Saving();
                SaveRun(*trainee, project, environments, ledger.Weights(), curriculum ? &*curriculum : nullptr,
                    pausedCurriculum ? &*pausedCurriculum : nullptr);
            }
            std::cout << "Stopped on request at update " << updates << "." << std::endl;
            return StoppedExitCode(options, updates);
        }
        CollectionTimes times;
        auto const collectionStarted = std::chrono::steady_clock::now();
        while (!trainee->Ready())
        {
            // One step of every environment: the learner decides for all of them, they step
            // (on the collection threads), then everything shared reads them in their order.
            if (control && environments.Count() > 1)
                WatchRequestedEnvironment(*control, setup, environments.Count(), observed, observers);
            environments.ResetEnded();
            auto const decideStarted = std::chrono::steady_clock::now();
            trainee->Decide(environments);
            auto const stepStarted = std::chrono::steady_clock::now();
            // Without observers nobody watches: every environment then prepares its next step itself.
            environments.Step(*observers, observers->Size() != 0 ? observed : environments.Count());
            for (std::size_t index = 0; index < environments.Count(); ++index)
            {
                // Potential channels become gamma Phi(s') - Phi(s) before the learner and the ledger read them.
                TrainedEnvironment& entry = environments.At(index);
                if (entry.shaping.Enabled())
                {
                    StepSignals& signals = entry.signals;
                    entry.shaping.Apply(signals.rewards.data(), signals.channels.data(), signals.currentAvailable.data(),
                        signals.available.data(), entry.end);
                }
            }
            auto const recordStarted = std::chrono::steady_clock::now();
            trainee->Record(environments);
            auto const recorded = std::chrono::steady_clock::now();
            times.decide += stepStarted - decideStarted;
            times.environment += recordStarted - stepStarted;
            times.record += recorded - recordStarted;
            times.environmentSteps += environments.Count();
            for (std::size_t index = 0; index < environments.Count(); ++index)
            {
                TrainedEnvironment& entry = environments.At(index);
                RecordStep(ledger, entry, index * agents);
                if (entry.needsReset && curriculum
                    && curriculum->Criterion().source == runtime::PromotionSource::Episode
                    && environments.CountsForStage(entry))
                {
                    std::size_t const active = curriculum->ActiveStage();
                    runtime::CurriculumDecision const decision = RecordCurriculumEpisode(setup, *curriculum, entry);
                    // The active stage: after a promotion, the new stage's schedule at this
                    // update; after the completion, the final stage.
                    if (decision.changed || curriculum->ActiveStage() != active)
                        environments.ChangeStage(curriculum->ActiveStageName(), curriculum->StagePayload());
                    if (decision.changed)
                    {
                        curriculumStageStarted = std::chrono::steady_clock::now();
                        std::cout << "curriculum: " << decision.reason << std::endl;
                    }
                }
                // A stage decided while this episode was running applies now that it has ended.
                if (curriculum)
                    environments.ApplyPendingStage(entry, curriculum->ActiveStageName(), curriculum->StagePayload());
                if (!entry.needsReset) entry.signals.Advance();
            }
            // Stop is latched. Publish only after all collected transitions have been optimized.
            (void)stopGate.Continue();
        }
        auto const updateStarted = std::chrono::steady_clock::now();
        PpokitUpdateStatistics statistics{};
        try
        {
            statistics = trainee->Update();
        }
        catch (std::exception const& failure)
        {
            return EndAfterFailedUpdate(*trainee, project, boundary, published, failure.what());
        }
        times.update = std::chrono::steady_clock::now() - updateStarted;
        times.collection = updateStarted - collectionStarted;
        updates = statistics.updates;
        // Before the save of this update: the common engine owns promotion and rehearsal.
        bool curriculumEnded = false;
        // The stage this update trained in (and collected its rewards in), before any promotion.
        std::string const trainedStage = curriculum ? curriculum->ActiveStageName() : std::string();
        if (curriculum)
        {
            std::size_t const active = curriculum->ActiveStage();
            runtime::CurriculumDecision const decision = curriculum->RecordUpdate(updates);
            curriculumEnded = decision.completed;
            if (decision.changed || curriculum->ActiveStage() != active)
            {
                environments.ApplyStage(curriculum->ActiveStageName(), curriculum->StagePayload());
                AbandonEpisodes(*trainee, ledger, environments);
                if (decision.changed) curriculumStageStarted = std::chrono::steady_clock::now();
                std::cout << "curriculum: " << decision.reason << " Active stage '"
                          << curriculum->ActiveStageName() << "'." << std::endl;
            }
        }
        double const elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        runtime::RewardSummary const rewards = ledger.Summarize();
        runtime::UpdateRecord record{updates, elapsed, trainee->UpdateMetrics(statistics), rewards, {}, {}};
        record.stage = trainedStage;
        AppendTimes(record.timing, times);
        journal.WriteUpdate(record);
        for (runtime::ProbeRecord const& probes : trainee->UpdateProbes(updates))
        {
            journal.WriteProbes(probes);
        }
        (void)stopGate.Continue();
        // A run that ends with its curriculum has no last update to count to.
        std::cout << "update " << updates << (options.untilCurriculum ? std::string() : "/" + std::to_string(target));
        if (setup.plan.Imitates())
        {
            std::cout << "  loss " << statistics.policyLoss;
            // Without episodes kept aside both are measured on those learned from: no second loss to read.
            if (!std::isnan(statistics.valueLoss))
                std::cout << "  on the episodes kept aside " << statistics.valueLoss;
            std::cout << "  agreement " << 100.0 * statistics.explainedVariance << " %" << std::endl;
        }
        else std::cout << "  episodes " << rewards.episodes << "  mean return "
                  << rewards.episodeReturnMean << "  explained variance " << statistics.explainedVariance
                  << std::endl;
        if (control)
        {
            if (auto const request = control->TakeWeights())
                control->Answer(ApplyWeights(*request, environments, ledger, journal, updates + 1));
        }
        bool const stop = stopGate.Stopping();
        bool const globalOutOfTime = options.maxSeconds > 0.0 && elapsed >= options.maxSeconds;
        double const stageElapsed = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - curriculumStageStarted).count();
        double const stageLimit = curriculum ? curriculum->MaximumSeconds() : 0.0;
        bool stageOutOfTime = stageLimit > 0.0 && stageElapsed >= stageLimit;
        bool outOfTime = globalOutOfTime || stageOutOfTime;
        bool const last = updates == target || outOfTime || curriculumEnded;
        // Published with the generation: a stop, now or during them, leaves them to the next run.
        std::vector<std::string> const due = DueCampaigns(setup.suites, updates, last);
        bool const campaigns = !stop && !due.empty();
        // Read at every update, saved or not: the generation a later failed update publishes.
        boundary = ReadBoundary(environments, ledger.Weights(), curriculum ? &*curriculum : nullptr,
            pausedCurriculum ? &*pausedCurriculum : nullptr);
        if (updates % saveEvery == 0 || last || stop || campaigns)
        {
            if (stop) stopGate.Saving();
            PublishBoundary(*trainee, project, boundary, due);
            published = updates;
        }
        else if (curriculum && (curriculum->Stage() != statusStage || curriculum->Completed() != statusCompleted))
        {
            // A stage reached between two checkpoints is named at once.
            WriteCurriculumStatus(project, *boundary.curriculumStatus);
        }
        if (curriculum)
        {
            statusStage = curriculum->Stage();
            statusCompleted = curriculum->Completed();
        }
        if (runtime::SnapshotDue(history.every, updates)) SnapshotHistory(*trainee, checkpoints, boundary, history);
        if (stop || stopGate.Stopping())
        {
            // Stop may have arrived after the save decision but before a due campaign.
            if (published != updates)
            {
                stopGate.Saving();
                SaveRun(*trainee, project, environments, ledger.Weights(), curriculum ? &*curriculum : nullptr,
                    pausedCurriculum ? &*pausedCurriculum : nullptr);
            }
            std::cout << "Stopped on request at update " << updates << ", checkpoint saved." << std::endl;
            return StoppedExitCode(options, updates);
        }
        CampaignOutcome campaignOutcome;
        if (campaigns)
        {
            std::size_t const stageBeforeCampaign = curriculum ? curriculum->Stage() : 0;
            if (!playCampaigns(due, false, campaignOutcome)) return StoppedExitCode(options, updates);
            if (curriculum && curriculum->Stage() != stageBeforeCampaign)
            {
                stageOutOfTime = false;
                outOfTime = globalOutOfTime;
            }
        }
        if (campaignOutcome.goalReached)
        {
            announceGoal();
            return 0;
        }
        if (outOfTime)
        {
            double const spentLimit = globalOutOfTime ? options.maxSeconds : stageLimit;
            std::cout << "Time budget of " << spentLimit << " s spent at update " << updates
                      << ", checkpoint saved." << std::endl;
            break;
        }
        if (curriculumEnded || campaignOutcome.curriculumEnded)
        {
            std::cout << "The curriculum ended the training at update " << updates
                      << ", checkpoint saved." << std::endl;
            break;
        }
        if (options.oneCurriculumStage && curriculum && curriculum->Stage() != initialCurriculumStage)
        {
            std::cout << "The selected curriculum stage passed at update " << updates << "." << std::endl;
            break;
        }
    }
    if (!nothingLeft && setup.plan.Imitates())
    {
        std::optional<editor::CopyScore> const score =
            editor::ScoreOfCopy(runtime::LoadRunLog(project.Journal()), project.Evaluations(), project.Checkpoints());
        std::vector<editor::HealthCard> const cards = editor::RunHealth(runtime::LoadRunLog(project.Journal()));
        if (!cards.empty() && cards.front().health == editor::Health::Watch) std::cout << cards.front().message << '\n';
        if (score) std::cout << score->Sentence() << " (" << score->metric << " on '" << score->suite << "')\n";
    }
    if (!nothingLeft)
        std::cout << "Done. " << project.LatestCheckpoint().string() << " resumes training, "
                  << project.TrainingPolicy().string() << " is the policy.\n";
    if (!options.untilPassed.empty())
    {
        std::cout << "Suite '" << options.untilPassed << "' did not pass by update " << updates << ".\n";
        return NotPassedExitCode;
    }
    if (!control) PrintNextSteps(setup, options);
    return 0;
}

/**
 * @brief The update a policy file was saved at, when it is a PPOKit artifact (a team's DLL
 *        may keep its own file format).
 */
std::optional<std::uint64_t> PolicyUpdate(fs::path const& policyFile)
{
    try
    {
        return artifacts::ReadArtifactHeader(policyFile).updates;
    }
    catch (std::exception const&)
    {
        return std::nullopt;
    }
}

/** @brief Policy generation and evaluation context resolved together. */
struct SelectedPolicy final
{
    fs::path file;
    std::optional<std::uint64_t> update;
    std::optional<std::string> state;
    std::string source;
    std::string digest;
    std::string role;
    schema::PolicyReference const* reference = nullptr;
    std::vector<double> weights;
    /** @brief The curriculum stage applied on top of `state`: the one its BEST campaign played, if any. */
    std::optional<CurriculumEvaluationContext> stage;
    /**
     * @brief Set when the BEST loaded is not the one of the suite played, which keeps none: the
     *        suite that keeps it. The model is then announced as "BEST of '<suite>'".
     */
    std::string bestOf;
};

/** @brief Recognize a published file even when the selected path is a symlink or a hard link. */
bool RefersToPublishedFile(fs::path const& selected, fs::path const& published)
{
    return fs::is_regular_file(published) && fs::equivalent(selected, published);
}

/** @brief Resolve checkpoints written before generation manifests from their update-indexed sidecars. */
void ReadLegacyPolicyContext(SelectedPolicy& policy, fs::path const& checkpoints, bool hasExplicitState)
{
    auto const saved = runtime::ReadTrainingStates(checkpoints);
    if (saved.empty()) return;
    if (policy.update) policy.state = runtime::TrainingStateOfUpdate(saved, *policy.update);
    else if (saved.size() == 1) policy.state = saved.front().state;
    if (!policy.state && !hasExplicitState)
        throw std::runtime_error("no matching environment state for the current policy");
    policy.source = "checkpoint";
}

/** @brief Bind a packaged actor to its immutable provenance before opening the native network. */
void SelectReference(SelectedPolicy& policy, schema::PolicyReference const& reference)
{
    if (!fs::is_regular_file(reference.file) || artifacts::Sha256OfFile(reference.file) != reference.sha256)
        throw std::runtime_error(reference.role + " policy missing or SHA-256 mismatch: " + reference.file.string());
    if (auto const header = PolicyUpdate(reference.file); header && reference.artifactUpdate && header != reference.artifactUpdate)
        throw std::runtime_error(reference.role + " declared artifact update differs from policy header");
    policy.file = reference.file;
    policy.update = reference.sourceUpdate;
    policy.state = reference.environmentState;
    policy.source = "reference";
    policy.digest = reference.sha256;
    policy.role = reference.role;
    policy.reference = &reference;
}

schema::PolicyReference const* FindReference(RunSetup const& setup, std::string const& role)
{
    for (auto const& reference : setup.references)
        if (reference.role == role) return &reference;
    return nullptr;
}

/**
 * @brief Resolve a live promotion first. Only its own suite may use the packaged initial BEST.
 * @return False when the project has no BEST for `suite` (any suite when null); `result` is then untouched.
 * @throws std::runtime_error when a BEST exists but cannot be used.
 */
bool SelectBestIfAny(SelectedPolicy& result, RunSetup const& setup, Options const& options,
    eval::EvaluationSuite const* suite)
{
    auto const checkpoints = setup.project.Checkpoints();
    for (auto const& candidate : setup.suites)
    {
        if (suite && candidate.name != suite->name) continue;
        auto const best = eval::ReadBest(checkpoints, candidate.name);
        if (!best)
        {
            if (fs::exists(eval::BestManifest(checkpoints, candidate.name)))
                throw std::runtime_error("unusable BEST publication for " + candidate.name);
            continue;
        }
        result.file = best->policy;
        result.update = best->update;
        result.digest = best->sha256;
        result.state = best->environmentState;
        result.weights = best->rewardWeights;
        if (best->campaignStage)
            result.stage = CurriculumEvaluationContext{best->campaignStage->name, best->campaignStage->payload,
                best->report.curriculum ? best->report.curriculum->index : 0};
        result.source = "best";
        result.role = "BEST";
        if (!result.state && options.evaluationState.empty())
            throw std::runtime_error("historical BEST has no saved context: specify --environment-state FILE");
        // A policy converted from an archive records update 0: it never knew its own update,
        // which only its manifest names. A recorded update must be the manifest's.
        auto const headerUpdate = PolicyUpdate(result.file);
        if (headerUpdate && *headerUpdate != 0 && headerUpdate != result.update)
            throw std::runtime_error("BEST update differs from the policy header");
        std::cout << "BEST of '" << best->report.suite << "': update " << best->update << ".\n";
        return true;
    }
    auto const reference = FindReference(setup, "HISTORICAL_BEST");
    if (reference && FindSuite(setup.suites, reference->suite) && (!suite || reference->suite == suite->name))
    {
        SelectReference(result, *reference);
        return true;
    }
    return false;
}

/**
 * @brief Whether the command plays the BEST when there is one and the latest policy otherwise.
 * @details Inference shows the best policy the project has; a project that was never
 *          promoted still plays what its training last saved. Any explicit selection
 *          (--best, --model, --policy) is taken as it is.
 */
bool PrefersBest(Options const& options) noexcept
{
    return (options.command == "play" || options.command == "improve") && !options.best && options.model.empty() && options.policy.empty();
}

/**
 * @brief The curriculum stage applied on top of the selected context: the one asked
 *        (--curriculum-stage), else the one the selected BEST's campaign applied, else none.
 */
std::optional<CurriculumEvaluationContext> PlayedStage(RunSetup const& setup,
    std::optional<CurriculumEvaluationContext> const& requested, SelectedPolicy const& selected)
{
    if (requested) return requested;
    if (selected.stage)
        std::cout << "Curriculum stage '" << selected.stage->name << "' of the BEST campaign selected.\n";
    else if (!setup.project.externalCurriculum.empty() && setup.project.curriculumEnabled)
        std::cout << "No curriculum stage applied (--curriculum-stage NAME applies one).\n";
    return selected.stage;
}

/**
 * @brief The suite whose BEST `--best` loads for the suite played: the rule the Studio mirrors
 *        to dim its buttons (editor::ChooseBest).
 * @details A suite that keeps no BEST of its own (a quick check beside the suite that ranks
 *          the BEST) loads the BEST of the project when exactly one suite has one.
 * @return `suite` itself when it has or keeps a BEST, or when none is named.
 * @throws std::runtime_error naming the suites when `suite` keeps none and several have one.
 */
eval::EvaluationSuite const* BestOwner(RunSetup const& setup, eval::EvaluationSuite const* suite)
{
    if (suite == nullptr) return nullptr;
    std::vector<std::string> names;
    for (eval::EvaluationSuite const& candidate : setup.suites) names.push_back(candidate.name);
    std::vector<std::string> const withBest = editor::ReadTrainedAgents(setup.project, names, setup.references).best;
    editor::BestChoice const choice = editor::ChooseBest(suite->name, !suite->best.empty(), withBest);
    if (choice.kind == editor::BestChoice::Kind::Several)
        throw std::runtime_error("suite '" + suite->name + "' keeps no BEST and several suites have one ("
            + editor::QuotedNames(choice.candidates, ", ") + "): evaluate one of them (--suite NAME), or name the file (--policy FILE)");
    if (choice.kind == editor::BestChoice::Kind::Found)
        if (eval::EvaluationSuite const* const owner = FindSuite(setup.suites, choice.suite)) return owner;
    return suite;
}

SelectedPolicy ChoosePolicy(RunSetup const& setup, Options const& options, eval::EvaluationSuite const* suite)
{
    SelectedPolicy result;
    auto const checkpoints = setup.project.Checkpoints();
    if (options.best)
    {
        // The suite is named when one is played: an evaluation of several stops at the first without a BEST.
        eval::EvaluationSuite const* const owner = BestOwner(setup, suite);
        if (!SelectBestIfAny(result, setup, options, owner))
            throw std::runtime_error("no BEST policy yet in " + (checkpoints / "best").string()
                + (suite ? " for suite '" + suite->name + "'" : std::string()));
        if (owner != suite) result.bestOf = owner->name;
    }
    else if (PrefersBest(options) && SelectBestIfAny(result, setup, options, suite))
    {
        // Selected above: the BEST of the project.
    }
    else if (!options.model.empty() && options.model != "LATEST")
    {
        auto const reference = FindReference(setup, options.model);
        if (!reference) throw UsageError("no policy role '" + options.model + "' declared in models.json");
        SelectReference(result, *reference);
    }
    else
    {
        result.file = setup.project.Policy();
        if (options.model == "LATEST") result.file = setup.project.TrainingPolicy();
        if (!options.policy.empty()) result.file = setup.project.root / options.policy;
        if (!fs::is_regular_file(result.file))
            throw std::runtime_error("no policy at " + result.file.string());
        result.update = PolicyUpdate(result.file);
        result.source = "project defaults";
        result.role = options.policy.empty() ? "PROJECT" : "CUSTOM";
        for (auto const& reference : setup.references)
            if (RefersToPublishedFile(result.file, reference.file))
            {
                SelectReference(result, reference);
                break;
            }
        // A training checkpoint also contains an actor that the graph backend can open for inference.
        bool const trainingFile = RefersToPublishedFile(result.file, setup.project.LatestCheckpoint());
        if (!result.reference && (trainingFile || RefersToPublishedFile(result.file, setup.project.TrainingPolicy())))
        {
            result.role = "LATEST";
            auto const generation = runtime::VerifyPublication(setup.project);
            if (generation)
            {
                if (result.update && result.update != generation->update)
                    throw std::runtime_error("policy update differs from publication");
                result.update = generation->update;
                result.digest = trainingFile ? generation->trainingDigest : generation->policyDigest;
                result.state = generation->state;
                result.source = "checkpoint";
                result.weights = generation->rewardWeights;
            }
            else
            {
                ReadLegacyPolicyContext(result, checkpoints, !options.evaluationState.empty());
            }
        }
    }
    if (!options.evaluationState.empty())
    {
        std::ifstream input(options.evaluationState);
        if (!input) throw std::runtime_error("cannot open evaluation context " + options.evaluationState.string());
        // Same wrapper as checkpoints/environment_state/<update>.json. The state itself is environment-specific.
        auto const override = nlohmann::json::parse(input);
        result.state = override.at("state").get<std::string>();
        if (override.contains("reward_weights")) result.weights = override.at("reward_weights").get<std::vector<double>>();
        result.source = "explicit";
        // The context given replaces the BEST's, its stage included.
        result.stage.reset();
    }
    if (result.digest.empty()) result.digest = artifacts::Sha256OfFile(result.file);
    if (artifacts::Sha256OfFile(result.file) != result.digest)
        throw std::runtime_error("resolved policy SHA-256 mismatch at " + result.file.string());
    return result;
}

/** @brief Prints which model is played or evaluated. */
void AnnounceModel(RunSetup const& setup, SelectedPolicy const& result)
{
    // Two lines the Studio reads (editor::LoadedModelTracker): the model, then its digest and update.
    // "Model BEST of 'validation'": the BEST of another suite than the one played is said to be so.
    std::cout << "Model " << result.role << (result.bestOf.empty() ? std::string() : " of '" + result.bestOf + "'") << "  "
              << fs::absolute(result.file).lexically_normal().string()
              << "\nSHA-256 " << result.digest << "  update " << (result.update ? std::to_string(*result.update) : "unknown")
              << (setup.task.contract.empty() ? std::string() : "  contract " + setup.task.contract) << std::endl;
}

/**
 * @brief The teacher of the environment, in the place of a policy.
 * @throws UsageError when the environment has none, or for a team.
 */
SelectedPolicy TeacherOf(RunSetup const& setup)
{
    if (setup.task.maximumAgents > 1) throw UsageError("a teacher plays one agent, and this project is a team");
    if (!setup.environment->HasTeacher())
    {
        throw UsageError(environment::IsPythonGame(setup.environment->Path())
                ? "this game has no teacher: add def teacher(game, observation) to " + setup.environment->Path().filename().string()
                    + ", which returns the action to play"
                : "this environment has no teacher: add void Teacher(float* action) to its class and build it again");
    }
    SelectedPolicy teacher;
    teacher.file = setup.environment->Path();
    teacher.digest = artifacts::Sha256OfFile(teacher.file);
    teacher.role = "TEACHER";
    teacher.source = "environment";
    return teacher;
}

/**
 * @brief The policy play or eval uses, chosen and opened together: a training may save a new
 *        generation between the two, or have been killed during its last save
 *        (runtime::ReadPublished).
 */
std::unique_ptr<Actor> OpenSelectedPolicy(RunSetup const& setup, Options const& options, eval::EvaluationSuite const* suite,
    SelectedPolicy& selected)
{
    if (options.teacher)
    {
        // Not a "Model" line: no trained model is loaded.
        selected = TeacherOf(setup);
        std::cout << "Teacher of " << selected.file.filename().u8string() << '\n';
        return std::make_unique<TeacherActor>(setup.task);
    }
    std::unique_ptr<Actor> actor;
    auto const open = [&] {
        selected = {};
        selected = ChoosePolicy(setup, options, suite);
        actor = OpenActor(setup, selected.file, selected.digest);
    };
    try
    {
        bool const published = !options.best && (options.model.empty() || options.model == "LATEST");
        if (published) runtime::ReadPublished(setup.project, tools::TrainingOutputs(setup.project), open);
        else open();
    }
    catch (...)
    {
        if (!selected.digest.empty()) AnnounceModel(setup, selected);
        throw;
    }
    AnnounceModel(setup, selected);
    return actor;
}

/** @brief Plays the policy: deterministic actions, observers called each step. */
int Play(RunSetup const& setup, Options const& options, ipc::Worker* control)
{
    eval::EvaluationSuite const* suite = FindSuite(setup.suites, options.suite);
    SelectedPolicy selected;
    auto const actor = OpenSelectedPolicy(setup, options, suite, selected);
    std::cout << "Policy " << selected.digest << ", context " << selected.source << ".\n";
    auto const episodes = options.episodes.value_or(setup.profile ? setup.profile->inferenceEpisodes : 5U);
    auto const initialSeed = setup.profile ? setup.profile->inferenceSeed : setup.settings.seed + 7919;
    if (setup.profile && (episodes > std::numeric_limits<std::uint32_t>::max()
        || episodes - 1 > std::numeric_limits<std::uint32_t>::max() - initialSeed))
        throw UsageError("inference episode count or seed exceeds the native profile range");
    // A game written in Python plays in its own window, which it opens itself.
    environment::ShowPythonGames(true);
    environment::Environment environment(setup.environment, setup.project.root, initialSeed);
    // Playing shows the policy: what only training moves (a curriculum) stays as it is, at
    // the last save of the training run.
    environment.SetLearning(false);
    if (selected.state)
    {
        environment.RestoreTrainingState(DecodeTrainingState(*selected.state).environment);
    }
    if (auto const stage = PlayedStage(setup, RequestedStage(setup, options), selected))
    {
        environment.ApplyCurriculumStage(stage->name, stage->payload);
    }
    (void)EffectiveWeights(environment, setup.task.rewards.size(), selected.weights);
    runtime::ObserverSet observers(
        setup.task, setup.graphs.observers, setup.environment->Info().agentCapacity, setup.settings.seed);
    StepSignals signals(setup.environment->Info(), setup.task);
    double returnSum = 0.0;
    std::size_t played = 0;
    while (played < episodes)
    {
        CheckPlaying(control);
        if (setup.profile)
        {
            auto const index = static_cast<std::uint32_t>(played);
            environment.ResetInference(initialSeed + index, index, static_cast<std::uint32_t>(episodes),
                signals.current.data(), signals.currentAvailable.data(), signals.World());
        }
        else
        {
            signals.Reset(environment);
        }
        PlayedEpisode const episode =
            PlayEpisode(environment, *actor, signals, observers, Pace{options.realtime, options.stepSeconds}, control);
        returnSum += episode.episodeReturn;
        ++played;
        std::cout << "episode " << played << ": return " << episode.episodeReturn << ", " << episode.steps
                  << " steps, " << (episode.end == runtime::StepEnd::Terminated ? "terminated" : "truncated")
                  << std::endl;
    }
    std::cout << "mean return over " << played << " episodes: " << returnSum / static_cast<double>(played)
              << std::endl;
    for (std::size_t index = 0; index < observers.Size(); ++index)
    {
        if (!observers.Active(index))
        {
            std::cout << "observer '" << observers.Name(index) << "' stopped: " << observers.Error(index) << '\n';
        }
    }
    return 0;
}

/** @brief The replay of a suite's campaign: beside its report, with the extension .ppkr. */
fs::path ReplayPath(fs::path const& report)
{
    return fs::path(report).replace_extension(".ppkr");
}

/** @brief The report of a suite; the one of the teacher has a name of its own, beside the one of the agent. */
fs::path ReportPath(RunSetup const& setup, Options const& options, std::string const& suite)
{
    fs::path const report = eval::EvaluationReportPath(setup.project.Checkpoints(), suite);
    return options.teacher ? report.parent_path() / ("teacher_" + suite + ".json") : report;
}

/**
 * @brief A recorder of world frames at `file`: one port per world group of task.json, named
 *        as the group (ppokit/view/replay.hpp).
 * @param setup Project whose task declares the world.
 * @param file Replay file to write; its folder is created.
 * @return The recorder; null when the task has no world section: there is nothing to record.
 */
std::unique_ptr<view::ReplayWriter> OpenReplayAt(RunSetup const& setup, fs::path const& file)
{
    if (!setup.task.world) return nullptr;
    std::vector<view::ReplayGroup> groups;
    for (schema::ObservationGroup const& group : setup.task.world->groups)
        groups.push_back({group.name, static_cast<std::uint32_t>(group.Size()), group.offset});
    fs::create_directories(file.parent_path());
    return std::make_unique<view::ReplayWriter>(file, std::move(groups), setup.task.world->size,
        setup.environment->Info().agentCapacity);
}

/**
 * @brief The recorder of a campaign's world frames when eval was asked for one (--replay),
 *        beside the report of the suite.
 * @throws UsageError when the task has no world section: there is nothing to record.
 */
std::unique_ptr<view::ReplayWriter> OpenReplay(RunSetup const& setup, Options const& options,
    eval::EvaluationSuite const& suite)
{
    if (!options.replay) return nullptr;
    if (!setup.task.world)
        throw UsageError("--replay records the world groups of task.json, and this task declares none (\"world\")");
    return OpenReplayAt(setup, ReplayPath(ReportPath(setup, options, suite.name)));
}

/** @brief The decision X-ray of one replay: the shadow of the played policy and the file it fills. */
struct XrayRecording final
{
    std::unique_ptr<view::XrayWriter> file;
    std::unique_ptr<tools::XrayProbe> probe;
    /** @brief What compute.json reads and computes; null for a project without one. */
    std::unique_ptr<tools::ValueRecorder> values;

    /** @brief The probe RunCampaign records with; null when there is no X-ray. */
    tools::XrayProbe* Probe() const noexcept { return probe.get(); }
};

/** @brief What the probe of `policyFile` is built from. */
tools::XrayProbeSetup XrayProbeSetupFor(RunSetup const& setup, fs::path const& policyFile)
{
    tools::XrayProbeSetup probe;
    probe.task = &setup.task;
    probe.graphs = &setup.graphs;
    probe.settings = setup.settings;
    probe.sequenceLength = setup.sequenceLength;
    probe.trainsCritic = setup.plan.TrainsCritic();
    probe.imitates = setup.plan.Imitates();
    probe.policyFile = policyFile;
    probe.trainingFile = tools::TrainingArtifactFor(setup.project, policyFile);
    return probe;
}

/** @brief Tells why a replay has no X-ray and removes the X-ray of a former recording of it. */
XrayRecording XrayUnavailable(fs::path const& sidecar, std::string const& reason)
{
    std::cout << "X-ray unavailable: " << reason << std::endl;
    fs::remove(sidecar);
    return {};
}

/**
 * @brief Opens the decision X-ray recorded beside a replay (view::XrayPathFor).
 * @param setup Project, task and libraries.
 * @param asked Whether --xray was given.
 * @param policyFile The policy the network library plays.
 * @param replayFile The replay being recorded; null replay (a task without world): no X-ray.
 * @param announceValue Whether a recording without value says why at once; the timeline says
 *        it once for all its snapshots (TimelineValueNotes).
 * @return The recording; empty when none was asked or when the networks have no shadow (a
 *         network library that is not a PPOKit graph backend, or a policy file the shadow
 *         cannot load): the reason is printed and the evaluation goes on without X-ray.
 * @details Without X-ray, the sidecar of a former recording is removed: it would describe
 * other frames than the replay written now.
 */
XrayRecording OpenXray(RunSetup const& setup, bool asked, fs::path const& policyFile, fs::path const& replayFile,
    bool announceValue = true)
{
    fs::path const sidecar = view::XrayPathFor(replayFile);
    fs::remove(view::ValueTracePathFor(replayFile));
    if (!asked)
    {
        fs::remove(sidecar);
        return {};
    }
    if (!tools::XrayBackendSupported(setup.network->Info().backend))
        return XrayUnavailable(sidecar, "the network library is not a PPOKit graph backend");
    XrayRecording recording;
    try
    {
        recording.probe = std::make_unique<tools::XrayProbe>(XrayProbeSetupFor(setup, policyFile));
    }
    catch (std::exception const& failure)
    {
        return XrayUnavailable(sidecar, failure.what());
    }
    recording.file = std::make_unique<view::XrayWriter>(sidecar, recording.probe->Header());
    recording.probe->RecordTo(recording.file.get());
    if (setup.compute && setup.task.maximumAgents == 1) recording.values = std::make_unique<tools::ValueRecorder>(view::ValueTracePathFor(replayFile), *setup.compute);
    if (announceValue && !recording.probe->Header().hasValue)
        std::cout << "X-ray without value: " << recording.probe->ValueNote() << std::endl;
    return recording;
}

/**
 * @brief Ends an X-ray: writes whether the shadow played, bit for bit, what the library played.
 * @param replayFile The replay it belongs to, where the user finds it: only named, never opened.
 * @throws std::runtime_error when the file can no longer be written.
 */
void FinishXray(XrayRecording const& recording, fs::path const& replayFile)
{
    if (!recording.probe) return;
    if (!recording.probe->Finish()) throw std::runtime_error("the X-ray file can no longer be written");
    if (recording.values) recording.values->Finish();
    std::cout << "X-ray of " << recording.file->Records() << " records ("
              << (recording.probe->Verified() ? "verified" : "NOT verified")
              << "): " << view::XrayPathFor(replayFile).string() << std::endl;
}

/**
 * @brief Runs the suites (or the one of --suite) on the policy, prints each verdict and
 *        writes checkpoints/evaluation_<suite>.json (teacher_<suite>.json for the teacher).
 * @return 0 when every gate passed, NotPassedExitCode otherwise.
 */
int Evaluate(RunSetup const& setup, Options const& options, ipc::Worker* control)
{
    if (setup.suites.empty())
    {
        throw std::runtime_error(setup.project.Evaluations().string()
            + " has no evaluation suite: create one (eval/<suite>.json) to evaluate the policy");
    }
    runtime::ObserverSet observers(
        setup.task, setup.graphs.observers, setup.environment->Info().agentCapacity, setup.settings.seed);
    std::optional<CurriculumEvaluationContext> const requested = RequestedStage(setup, options);
    bool passed = true;
    for (eval::EvaluationSuite const& suite : setup.suites)
    {
        if (!options.suite.empty() && suite.name != options.suite)
        {
            continue;
        }
        SelectedPolicy selected;
        std::unique_ptr<Actor> const actor = OpenSelectedPolicy(setup, options, &suite, selected);
        std::optional<CurriculumEvaluationContext> const stage = PlayedStage(setup, requested, selected);
        auto const& policyFile = selected.file;
        nlohmann::json context = nlohmann::json::object();
        std::unique_ptr<view::ReplayWriter> const replay = OpenReplay(setup, options, suite);
        fs::path const replayFile = ReplayPath(ReportPath(setup, options, suite.name));
        XrayRecording const xray = replay ? OpenXray(setup, options.xray, policyFile, replayFile) : XrayRecording{};
        auto report = RunCampaign(setup, suite, *actor, observers, selected.state, selected.weights, control, &context,
            stage ? &*stage : nullptr, replay.get(), std::numeric_limits<std::uint64_t>::max(), xray.Probe(), xray.values.get());
        if (replay)
            std::cout << "Replay of " << replay->Frames() << " frames: " << replayFile.string() << '\n';
        FinishXray(xray, replayFile);
        report.policySha256 = selected.digest;
        PrintCampaign(report, selected.update, false);
        fs::path const file = ReportPath(setup, options, suite.name);
        fs::create_directories(file.parent_path());
        auto result = nlohmann::json::parse(report.ToJson());
        result.update(context);
        result["evaluation_suite_sha256"] = eval::SuiteSha256(suite);
        result["policy_role"] = selected.role;
        result["policy_file"] = fs::absolute(selected.file).lexically_normal().string();
        if (selected.reference)
            result["policy_origin"] = {{"commit", selected.reference->sourceCommit}, {"path", selected.reference->sourcePath},
                {"sha256", selected.reference->sourceSha256}};
        result["update"] = selected.update ? nlohmann::json(*selected.update) : nlohmann::json(nullptr);
        result["context_source"] = selected.source;
        result["environment_state"] = selected.state ? nlohmann::json(*selected.state) : nlohmann::json(nullptr);
        result["seeds"] = suite.seeds;
        result["environment_scope"] = suite.campaignEnvironment ? "campaign" : "seed";
        result["episodes_per_seed"] = suite.episodesPerSeed;
        result["task_contract"] = setup.task.contract;
        if (auto const settings = setup.project.SettingsFile())
            result["scenario_sha256"] = artifacts::Sha256OfFile(*settings);
        if (fs::is_regular_file(setup.project.Training()))
            result["training_sha256"] = artifacts::Sha256OfFile(setup.project.Training());
        runtime::WriterLock const reportLock({setup.project.Checkpoints() / ".evaluation" / suite.name / "report"});
        std::string const text = result.dump(2) + "\n";
        artifacts::WriteFileAtomically(
            file, [&](std::ostream& out) { out << text; }, artifacts::AtomicWriteOptions{}, "evaluation report");
        passed = passed && report.Passed();
    }
    if (passed)
    {
        return 0;
    }
    return NotPassedExitCode;
}

/**
 * @brief demonstrate: plays episodes with the teacher, or with a trained policy, and records every decision.
 * @details The episodes are those a training meets (Reset), from a seed that no suite uses: a copy is never scored on
 * what it learned from.
 */
int Demonstrate(RunSetup const& setup, Options const& options, ipc::Worker* control)
{
    if (setup.task.maximumAgents > 1) throw UsageError("demonstrate records one agent, and this project is a team");
    for (eval::EvaluationSuite const& suite : setup.suites)
    {
        // A Python game starts episode e of the seed s with s x 1000003 + e, folded to 31 bits (PythonSeed): refused too.
        auto const folded = [](std::uint64_t seed) { return (seed ^ (seed >> 32U)) & 0x7FFFFFFFU; };
        bool const played = std::any_of(suite.seeds.begin(), suite.seeds.end(), [&](std::uint64_t seed) {
            if (options.demonstrationSeed == seed) return true;
            for (std::uint64_t episode = 0; episode < suite.Episodes(); ++episode)
                if (folded(options.demonstrationSeed) == folded(seed * 1000003U + episode)) return true;
            return false;
        });
        if (played)
            throw UsageError("--seed " + std::to_string(options.demonstrationSeed) + " is a seed of the suite '" + suite.name
                + "': the agent would be scored on episodes it was shown");
    }
    Options source = options;
    source.teacher = !options.best && options.model.empty() && options.policy.empty();
    std::string const name = !options.demonstrationName.empty() ? options.demonstrationName : source.teacher ? "teacher" : "model";
    fs::path const file = tools::RecordingPath(setup.project, name);
    tools::RequireRecording(file);
    SelectedPolicy selected;
    std::unique_ptr<Actor> const actor = OpenSelectedPolicy(setup, source, nullptr, selected);

    environment::Environment environment(setup.environment, setup.project.root, options.demonstrationSeed);
    environment.SetLearning(false);
    if (selected.state) environment.RestoreTrainingState(DecodeTrainingState(*selected.state).environment);
    if (selected.stage) environment.ApplyCurriculumStage(selected.stage->name, selected.stage->payload);
    std::vector<double> requestedWeights;
    if (!options.rewardWeights.empty()) requestedWeights = RequestedWeights(setup, environment, {}, options.rewardWeights);
    // The rewards of the file are counted with them.
    std::vector<double> const weights = EffectiveWeights(environment, setup.task.rewards.size(), requestedWeights);
    runtime::ObserverSet observers(setup.task, {}, 1, setup.settings.seed);
    StepSignals signals(setup.environment->Info(), setup.task);
    demonstrations::Recorder recorder(setup.task);
    std::uint64_t const episodes = options.episodes.value_or(DefaultDemonstrationEpisodes);
    double returns = 0.0;
    for (std::uint64_t episode = 0; episode < episodes; ++episode)
    {
        signals.Reset(environment);
        EpisodeRecording recording;
        recording.decisions = &recorder;
        returns += PlayEpisode(environment, *actor, signals, observers, Pace{}, control, recording).episodeReturn;
    }
    returns /= static_cast<double>(episodes);
    tools::SaveRecording(file, recorder, setup.task,
        {source.teacher ? "teacher" : selected.role, selected.digest, options.demonstrationSeed, episodes, returns,
            weights});
    std::cout << "Recorded " << episodes << (episodes == 1 ? " episode" : " episodes") << ", mean return " << returns << ": "
              << file.string() << '\n';
    tools::PrintDemonstrations(std::cout, demonstrations::LoadDemonstrations(setup.project.root, setup.task), setup.task);
    if (!setup.plan.Imitates())
        std::cout << "To learn from them, write \"algorithm\": \"imitation\" in training.json, then ppokit-run train.\n";
    return 0;
}

/** @brief The policy improve starts from: the one named, else the copy the last training made. */
fs::path CopyToImprove(RunSetup const& setup, Options const& options)
{
    if (!options.policy.empty() || !options.model.empty()) return ChoosePolicy(setup, options, nullptr).file;
    fs::path const journal = setup.project.Journal();
    if (!fs::exists(journal)) throw std::runtime_error("there is no copy to improve yet: train one first (ppokit-run train)");
    if (!editor::IsImitationJournal(runtime::LoadRunLog(journal)))
    {
        throw std::runtime_error("the last training did not copy a teacher, so its agent is not a copy: train a copy first (ppokit-run train "
                                 "--fresh), or name the policy to start from, such as --policy " + std::string(tools::CopyPolicyFile));
    }
    // The BEST of that training, else its last policy: never the reference, or the deployed model, of the project.
    SelectedPolicy const chosen = ChoosePolicy(setup, options, nullptr);
    return chosen.role == "BEST" && !chosen.reference ? chosen.file : setup.project.TrainingPolicy();
}

/** @brief improve: makes the copy of a teacher the start of a training that goes further. */
int Improve(RunSetup const& setup, Options const& options, ipc::Worker* control)
{
    if (setup.task.maximumAgents > 1) throw UsageError("improve goes on from the copy of one agent, and this project is a team");
    tools::StopSignals const signals("\nStopping: nothing will have changed.\n");
    schema::Project const& project = setup.project;
    runtime::WriterLock const writer = HoldTraining(project);
    tools::ImproveRequest const request{CopyToImprove(setup, options), options.improveAlgorithm, options.improveSettings};
    tools::PreparedImprovement prepared(project, setup.task, setup.graphs, request);
    if (prepared.Plan().improvement.demonstrations)
    {
        environment::Environment environment(setup.environment, project.root, setup.settings.seed);
        std::vector<double> requested;
        if (!options.rewardWeights.empty()) requested = RequestedWeights(setup, environment, {}, options.rewardWeights);
        tools::CheckDemonstratedWeights(
            project, setup.task, EffectiveWeights(environment, setup.task.rewards.size(), requested), false);
    }
    tools::StopGate<ipc::Worker> gate(control);
    if (!gate.Stopping())
    {
        // The training is made once, as train will make it: what refuses it is said now, and everything is put back.
        prepared.WriteTraining();
        RunSetup next = setup;
        next.plan = prepared.Plan();
        (void)CreateTrainee(next);
    }
    if (gate.Stopping())
    {
        std::cout << "Stopped on request: nothing has changed." << std::endl;
        return 1;
    }
    prepared.Keep();
    prepared.Describe(std::cout);
    std::cout << "Now train it (the copy is archived, not lost):\n  ppokit-run train --project " << tools::QuotedPath(project.root) << " --fresh";
    if (!options.rewardWeights.empty()) std::cout << " --reward-weights " << tools::QuotedPath(options.rewardWeights);
    std::cout << '\n';
    if (control) control->Finish();
    return 0;
}

/** @brief What a snapshot of the history was saved with: the context an evaluation of its policy plays in. */
struct SnapshotContext final
{
    std::optional<std::string> state;
    std::vector<double> weights;
};

/** @brief Why the X-rays of a timeline have no critic value, and for how many snapshots. */
using TimelineValueNotes = std::map<std::string, std::size_t>;

/**
 * @brief Says once, after a timeline --xray, which snapshots have no critic value and why.
 * @details The history keeps the actor of each snapshot (its policy file) and not its critic:
 * a training artifact, which holds the critic with both optimizers, is 6 (pong template) to 15
 * (team template) times larger than the policy, kept as many times as --history-keep says.
 * The critic of the newest update is in the LATEST training checkpoint; the older snapshots
 * are played and shadowed, without V(s).
 */
void ReportTimelineValues(TimelineValueNotes const& notes, std::size_t snapshots)
{
    for (auto const& [note, count] : notes)
    {
        if (note == tools::XrayOtherGenerationNote)
        {
            std::cout << "X-ray: " << count << " of " << snapshots << " snapshots have no critic value V(s): the "
                      << "history keeps their actor alone." << std::endl;
        }
        else
        {
            std::cout << "X-ray without value for " << count << " of " << snapshots << " snapshots: " << note
                      << std::endl;
        }
    }
}

/** @brief Reads history/<update>/context.json, the wrapper --environment-state reads. */
SnapshotContext ReadSnapshotContext(fs::path const& file)
{
    std::ifstream input(file);
    if (!input) throw std::runtime_error("cannot open the snapshot context " + file.string());
    nlohmann::json const context = nlohmann::json::parse(input);
    SnapshotContext result;
    result.state = context.at("state").get<std::string>();
    if (context.contains("reward_weights")) result.weights = context.at("reward_weights").get<std::vector<double>>();
    return result;
}

/**
 * @brief Plays a suite with the policy of one snapshot and records its first episodes.
 * @param setup Project, task and libraries.
 * @param suite Suite played: the score covers all of it.
 * @param snapshot Snapshot of the history to play.
 * @param folder Folder the replay goes to: the staging folder of the suite's timeline.
 * @param recordedEpisodes Episodes recorded in the replay, from the first of the campaign.
 * @param withXray Whether the decision X-ray of the replay is recorded beside it (--xray).
 * @param observers Observers of the project, called at each step.
 * @param control Control channel of the Studio, or null.
 * @param valueNotes Why the X-rays have no value, with the number of snapshots for each reason.
 * @return The entry of the snapshot in timeline.json.
 */
nlohmann::ordered_json TimelineEntry(RunSetup const& setup, eval::EvaluationSuite const& suite,
    runtime::HistorySnapshot const& snapshot, fs::path const& folder, std::uint64_t recordedEpisodes, bool withXray,
    runtime::ObserverSet& observers, ipc::Worker* control, TimelineValueNotes& valueNotes)
{
    fs::path const source = runtime::HistorySnapshotFolder(setup.project.Checkpoints(), snapshot.update);
    fs::path const policy = source / runtime::HistoryPolicyFile;
    std::string const digest = artifacts::Sha256OfFile(policy);
    SnapshotContext const context = ReadSnapshotContext(source / runtime::HistoryContextFile);
    std::unique_ptr<Actor> const actor = OpenActor(setup, policy, digest);
    std::string const replayName = runtime::HistorySnapshotName(snapshot.update) + runtime::TimelineReplayExtension;
    eval::EvaluationReport report;
    {
        // Closed before the entry is returned: the file is complete when timeline.json names it.
        std::unique_ptr<view::ReplayWriter> const replay = OpenReplayAt(setup, folder / replayName);
        // The value needs the critic of the snapshot's own update: only LATEST has its training artifact.
        XrayRecording const xray =
            replay ? OpenXray(setup, withXray, policy, folder / replayName, false) : XrayRecording{};
        if (xray.probe && !xray.probe->Header().hasValue) ++valueNotes[xray.probe->ValueNote()];
        report = RunCampaign(setup, suite, *actor, observers, context.state, context.weights, control, nullptr, nullptr,
            replay.get(), recordedEpisodes, xray.Probe(), xray.values.get());
        // Named where CommitTimeline puts it: the staging folder is gone when the line is read.
        FinishXray(xray, runtime::TimelineFolder(setup.project.Checkpoints(), suite.name) / replayName);
    }
    report.policySha256 = digest;
    std::cout << "update " << snapshot.update << ": mean return " << report.Metric("mean_return") << ", "
              << (report.Passed() ? "passed" : "not passed") << std::endl;
    nlohmann::ordered_json entry;
    entry["update"] = snapshot.update;
    entry["policy_sha256"] = digest;
    entry["replay"] = setup.task.world ? nlohmann::ordered_json(replayName) : nlohmann::ordered_json(nullptr);
    entry["mean_return"] = report.Metric("mean_return");
    entry["mean_length"] = report.Metric("mean_length");
    entry["passed"] = report.Passed();
    entry["report"] = nlohmann::ordered_json::parse(report.ToJson());
    return entry;
}

/**
 * @brief Builds the timeline of one suite: a replay and a score per snapshot of the history,
 *        and timeline.json that lists them.
 * @details The whole timeline is built in a staging folder, then published in place of the
 * former one at once (runtime::CommitTimeline): a build that fails, or is stopped (Studio
 * Stop, Ctrl+C), leaves the former timeline.json with the replays and X-rays it names. The
 * caller holds the project (HoldHistory), so no other build or training runs meanwhile.
 * @throws RunStopped or std::exception as the campaigns throw; the staging folder is then
 *         removed (best effort: the next build removes what is left).
 */
void BuildTimeline(RunSetup const& setup, eval::EvaluationSuite const& suite, runtime::HistoryIndex const& history,
    std::uint64_t recordedEpisodes, bool withXray, runtime::ObserverSet& observers, ipc::Worker* control)
{
    fs::path const checkpoints = setup.project.Checkpoints();
    fs::path const stage = runtime::BeginTimeline(checkpoints, suite.name);
    std::cout << "Timeline of '" << suite.name << "': " << history.snapshots.size() << " snapshots, "
              << suite.Episodes() << " episodes each." << std::endl;
    try
    {
        nlohmann::ordered_json snapshots = nlohmann::ordered_json::array();
        TimelineValueNotes valueNotes;
        for (runtime::HistorySnapshot const& snapshot : history.snapshots)
        {
            snapshots.push_back(
                TimelineEntry(setup, suite, snapshot, stage, recordedEpisodes, withXray, observers, control, valueNotes));
        }
        ReportTimelineValues(valueNotes, history.snapshots.size());
        nlohmann::ordered_json timeline;
        timeline["schema"] = runtime::TimelineSchema;
        timeline["suite"] = suite.name;
        timeline["suite_sha256"] = eval::SuiteSha256(suite);
        timeline["task_contract"] = setup.task.contract;
        timeline["recorded_episodes"] = std::min<std::uint64_t>(recordedEpisodes, suite.Episodes());
        timeline["snapshots"] = std::move(snapshots);
        std::string const text = timeline.dump(2) + "\n";
        // Written last: a staging folder with its timeline.json holds a complete timeline.
        artifacts::WriteFileAtomically(
            stage / runtime::TimelineFile, [&](std::ostream& out) { out << text; }, artifacts::AtomicWriteOptions{},
            "timeline");
        runtime::CommitTimeline(checkpoints, suite.name);
    }
    catch (...)
    {
        // timeline.json goes first: a removal stopped half-way must not leave a stage that
        // looks complete, which the next build would publish over the former timeline.
        std::error_code ignored;
        fs::remove(stage / runtime::TimelineFile, ignored);
        fs::remove_all(stage, ignored);
        throw;
    }
    std::cout << "Timeline: " << (runtime::TimelineFolder(checkpoints, suite.name) / runtime::TimelineFile).string()
              << '\n';
}

/**
 * @brief Holds the project against a training run for the time a timeline reads its history.
 * @throws std::runtime_error when a training run (or another timeline) holds it.
 */
std::unique_ptr<runtime::WriterLock> HoldHistory(schema::Project const& project)
{
    try
    {
        return std::make_unique<runtime::WriterLock>(tools::TrainingOutputs(project));
    }
    catch (std::exception const& held)
    {
        throw std::runtime_error("a training run holds this project (" + std::string(held.what())
            + "): it thins the learning history while it trains. Build the timeline once it has stopped");
    }
}

/**
 * @brief Plays the suites (or the one of --suite) with every snapshot of the learning history
 *        and writes checkpoints/timeline/<suite>/: one replay per snapshot and timeline.json.
 * @details The same seeded episodes for every snapshot, each in the context it was saved
 * with. Writes no evaluation report and promotes no BEST.
 * A training run thins its history while it trains: timeline holds the project as a
 * training does (the same writer lock) for the time it reads the snapshots, so the two never
 * run together; the one that comes second is refused.
 * @return 0.
 * @throws std::runtime_error without a suite or without a history, or while a training run
 *         holds the project.
 */
int Timeline(RunSetup const& setup, Options const& options, ipc::Worker* control)
{
    if (setup.suites.empty())
    {
        throw std::runtime_error(setup.project.Evaluations().string()
            + " has no evaluation suite: create one (eval/<suite>.json) to build a timeline");
    }
    fs::path const checkpoints = setup.project.Checkpoints();
    std::unique_ptr<runtime::WriterLock> const held = HoldHistory(setup.project);
    runtime::HistoryIndex const history = runtime::ReadHistory(checkpoints);
    if (history.snapshots.empty())
    {
        throw std::runtime_error(runtime::HistoryFolder(checkpoints).string()
            + " has no snapshot: train with --history-every N to keep the learning history");
    }
    runtime::ObserverSet observers(
        setup.task, setup.graphs.observers, setup.environment->Info().agentCapacity, setup.settings.seed);
    for (eval::EvaluationSuite const& suite : setup.suites)
    {
        if (!options.suite.empty() && suite.name != options.suite)
        {
            continue;
        }
        BuildTimeline(setup, suite, history, options.episodes.value_or(DefaultTimelineEpisodes), options.xray, observers, control);
    }
    return 0;
}

/**
 * @brief Makes a checkpoint of another environment this project's starting point, on
 *        purpose: copied under this project's contract, then loaded to check it fits.
 */
/** @brief The actions of another actor, moved away from what it learned so that the game shows more of its states. */
class DisturbedActor final : public Actor
{
public:
    DisturbedActor(Actor& actor, schema::TaskSchema const& task) : actor_(actor), task_(task), random_(20'261'228), moves_(task.actionSize) {}
    void Act(StepSignals& signals) override
    {
        actor_.Act(signals);
        if (step_++ % HeldSteps == 0)
            for (double& move : moves_) move = 3.0 * (static_cast<double>(random_()) / 4294967295.0) - 1.5;
        // A choice may be forbidden in a state: only the continuous actions move.
        for (std::size_t agent = 0; agent < signals.agents; ++agent)
        {
            float* const action = signals.action.data() + agent * task_.actionSize;
            // Two agents that move together would stay as they are to each other.
            float const side = agent % 2 == 0 ? 1.F : -1.F;
            for (schema::ActionGroup const& group : task_.actions)
                if (group.head == schema::ActionHead::Gaussian)
                    for (std::size_t axis = group.offset; axis < group.offset + group.componentNames.size(); ++axis)
                        action[axis] += side * static_cast<float>(moves_[axis] * 0.5 * (group.upperBound - group.lowerBound));
        }
    }
    void StartEpisode() override { actor_.StartEpisode(); }

private:
    static constexpr std::size_t HeldSteps = 20;
    Actor& actor_;
    schema::TaskSchema const& task_;
    std::mt19937 random_;
    std::vector<double> moves_;
    std::size_t step_ = 0;
};

/** @brief The project a model comes from, whose game wrote or computed what this model saw. */
struct FormerGame final
{
    schema::Project project;
    compute::ProjectTask task;
    std::shared_ptr<environment::EnvironmentLibrary const> library;

    explicit FormerGame(fs::path const& folder)
        : project(schema::LoadProject(folder)), task(compute::LoadProjectTask(project)),
          library(compute::OpenEnvironment(project, task, RequireLibrary(project, project.environmentLibrary, "environment")))
    {
    }
};

/** @brief The network reads and commands the same thing in both tasks, whatever makes the observation. */
bool SameConvention(schema::TaskSchema former, schema::TaskSchema task)
{
    former.computation = task.computation;
    return schema::SemanticHash(former) == schema::SemanticHash(task);
}

/** @brief One of the two games of a comparison, with an agent of its own. */
struct ComparedGame final
{
    ComparedGame(std::shared_ptr<environment::EnvironmentLibrary const> const& library, fs::path const& root, std::uint32_t seed,
        schema::TaskSchema const& task, Actor& played)
        : environment(library, root, seed), signals(library->Info(), task), observers(task, {}, library->Info().agentCapacity, seed), actor(played)
    {
    }

    environment::Environment environment;
    StepSignals signals;
    runtime::ObserverSet observers;
    Actor& actor;
};

/** @throws std::runtime_error at the first value of an agent present whose bits differ, or when the agents are not the same. */
void RequireSameRows(std::vector<float> const& former, std::vector<std::uint8_t> const& formerAvailable, std::vector<float> const& now,
    std::vector<std::uint8_t> const& available, std::uint64_t state)
{
    std::size_t const agents = available.size();
    std::size_t const size = now.size() / agents;
    for (std::size_t agent = 0; agent < agents; ++agent)
    {
        std::string const of = agents == 1 ? "" : " of agent " + std::to_string(agent);
        if ((formerAvailable[agent] != 0) != (available[agent] != 0))
            throw std::runtime_error("agent " + std::to_string(agent) + " is in one of the two games alone at state " + std::to_string(state));
        if (available[agent] == 0) continue;
        for (std::size_t value = 0, place = agent * size; value < size; ++value, ++place)
            if (std::memcmp(&former[place], &now[place], sizeof(float)) != 0)
                throw std::runtime_error("the value " + std::to_string(value) + of + " of the observation differs at state " + std::to_string(state)
                    + ": the former game shows " + std::to_string(former[place]) + ", this one " + std::to_string(now[place]));
    }
}

/** @brief One episode of both games, already reset, with the same decisions. */
void PlayBeside(ComparedGame& former, ComparedGame& now, std::uint64_t& states)
{
    for (ComparedGame* game : {&former, &now})
    {
        game->actor.Enter(game->environment, game->signals);
        game->actor.StartEpisode();
    }
    RequireSameRows(former.signals.current, former.signals.currentAvailable, now.signals.current, now.signals.currentAvailable, ++states);
    for (std::uint64_t step = 0;; ++step)
    {
        if (step == MaximumEvaluationSteps) throw std::runtime_error("an episode exceeded " + std::to_string(MaximumEvaluationSteps) + " steps");
        former.actor.Act(former.signals);
        now.actor.Act(now.signals);
        runtime::StepEnd const end = former.signals.Step(former.environment, former.observers);
        if (now.signals.Step(now.environment, now.observers) != end)
            throw std::runtime_error("one of the two games ends alone after state " + std::to_string(states));
        RequireSameRows(former.signals.observation, former.signals.available, now.signals.observation, now.signals.available, ++states);
        if (runtime::EndsEpisode(end)) return;
        former.signals.Advance();
        now.signals.Advance();
    }
}

/**
 * @brief Plays `policy` in the game with both observations side by side.
 * @throws std::runtime_error when a value differs, or when a side of the computation was not played and nobody accepted it.
 */
void RequireSameInputs(RunSetup const& setup, Options const& options, fs::path const& policy)
{
    compute::ProjectTask const task = compute::LoadProjectTask(setup.project);
    std::optional<FormerGame> const former = options.former.empty() ? std::nullopt : std::make_optional<FormerGame>(options.former);
    auto const comparison = std::make_shared<compute::InputComparison>(
        former ? compute::InputComparison::SidesOnly(task) : compute::InputComparison(task));
    auto const library = compute::OpenEnvironment(setup.project, task,
        RequireLibrary(setup.project, setup.project.environmentLibrary, "environment"), comparison);
    std::unique_ptr<Actor> const agent = OpenActor(setup, policy, artifacts::Sha256OfFile(policy));
    DisturbedActor disturbed(*agent, setup.task);
    std::unique_ptr<Actor> const formerAgent = former ? OpenActor(setup, policy, artifacts::Sha256OfFile(policy)) : nullptr;
    std::optional<DisturbedActor> formerDisturbed;
    if (former) formerDisturbed.emplace(*formerAgent, setup.task);
    std::uint64_t states = 0;
    std::vector<runtime::OrchestrationStage> stages(1);
    if (setup.project.HasDeclaredCurriculum())
        stages = runtime::LoadOrchestrationPlan(setup.project.root / setup.project.externalCurriculum).stages;
    constexpr std::uint64_t EpisodesPerStage = 10;
    auto const episodes = static_cast<std::uint32_t>(options.episodes.value_or(EpisodesPerStage));
    runtime::ObserverSet observers(setup.task, {}, library->Info().agentCapacity, setup.settings.seed);
    StepSignals signals(library->Info(), setup.task);
    for (runtime::OrchestrationStage const& stage : stages)
    {
        // A game may prepare its training episodes otherwise than its evaluations: both are compared.
        for (unsigned round = 0; round < 4; ++round)
        {
            Actor& actor = round % 2 == 0 ? *agent : static_cast<Actor&>(disturbed);
            bool const learning = round >= 2;
            std::uint32_t const seed = setup.settings.seed + 15'485'863U;
            if (former)
            {
                ComparedGame before(former->library, former->project.root, seed, former->task.effective,
                    round % 2 == 0 ? *formerAgent : static_cast<Actor&>(*formerDisturbed));
                ComparedGame now(library, setup.project.root, seed, setup.task, actor);
                for (ComparedGame* game : {&before, &now})
                {
                    game->environment.SetLearning(learning);
                    if (!stage.name.empty()) game->environment.ApplyCurriculumStage(stage.name, stage.payload);
                }
                for (std::uint32_t episode = 0; episode < episodes; ++episode)
                {
                    for (ComparedGame* game : {&before, &now})
                    {
                        if (learning) game->signals.Reset(game->environment);
                        else game->environment.ResetEvaluation(seed + episode, episode, episodes, game->signals.current.data(),
                            game->signals.currentAvailable.data(), game->signals.World());
                    }
                    PlayBeside(before, now, states);
                }
                continue;
            }
            environment::Environment environment(library, setup.project.root, seed);
            environment.SetLearning(learning);
            if (!stage.name.empty()) environment.ApplyCurriculumStage(stage.name, stage.payload);
            for (std::uint32_t episode = 0; episode < episodes; ++episode)
            {
                if (learning) signals.Reset(environment);
                else environment.ResetEvaluation(seed + episode, episode, episodes, signals.current.data(),
                    signals.currentAvailable.data(), signals.World());
                (void)PlayEpisode(environment, actor, signals, observers, Pace{}, nullptr);
            }
        }
    }
    std::cout << "The computed observation has the same bits as the " << (former ? "former " : "") << "game's on "
              << (former ? states : comparison->States()) << " states.\n";
    std::vector<std::string> unseen = comparison->Unseen();
    if (task.ChangesActions() && former && !former->task.ChangesActions())
        unseen.emplace_back("the sides of the blocks that make the commands: they are not followed");
    if (unseen.empty()) return;
    std::cout << "Never played, so not compared:\n";
    for (std::string const& side : unseen) std::cout << "  " << side << '\n';
    if (!options.acceptUnseen)
        throw std::runtime_error("transfer --same-inputs: the computation has " + std::to_string(unseen.size())
            + " sides that these games never played (above). More --episodes may play them; --accept-unseen keeps the model without that proof");
}

int Transfer(RunSetup const& setup, Options const& options)
{
    fs::path const source = options.from.is_absolute() ? options.from : fs::current_path() / options.from;
    artifacts::ArtifactHeader const header = artifacts::ReadArtifactHeader(source);
    bool const training = header.kind == artifacts::ArtifactKind::Training;
    fs::path const target = training ? setup.project.LatestCheckpoint() : setup.project.Policy();
    runtime::WriterLock const writer({target, setup.project.Checkpoints() / "generation.json"});
    if (fs::exists(target) || fs::exists(setup.project.Checkpoints() / ".publication-ready"))
        throw std::runtime_error("nothing is overwritten: transfer destination is already in use: " + target.string());
    std::string const& contract = setup.task.contract;
    std::optional<std::uint64_t> semantics;
    if (options.sameInputs)
    {
        if (setup.project.compute.empty())
            throw std::runtime_error("--same-inputs is for a project that computes its observation: project.json has no \"compute\"");
        schema::TaskSchema const seen = options.former.empty() ? schema::LoadTaskSchema(setup.project.Task())
                                                               : compute::LoadProjectTask(schema::LoadProject(options.former)).effective;
        if (header.identity.semanticHash != schema::SemanticHash(seen))
            throw std::runtime_error(source.string() + (options.former.empty()
                ? ": it was not trained on the observation this game writes. --former DIR compares with the project it comes from"
                : ": it was not trained on the observation of " + options.former.string()));
        if (!options.former.empty() && !SameConvention(seen, setup.task))
            throw std::runtime_error("the observation or the actions of " + options.former.string() + " are not those of this project");
        if (options.former.empty() && compute::LoadProjectTask(setup.project).ChangesActions())
            throw std::runtime_error("compute.json changes the actions, and this model gave them to the game as they were: it would not play the"
                                     " same. If the former game changed them itself, --former DIR compares with it");
        semantics = schema::SemanticHash(setup.task);
        // Compared under another name: a program stopped before the end leaves no model that looks approved.
        fs::path const candidate = fs::path(target).concat(".unproven");
        std::error_code ignored;
        fs::remove(candidate, ignored);
        try
        {
            artifacts::RetargetArtifact(source, candidate, contract, semantics);
            RequireSameInputs(setup, options, candidate);
        }
        catch (...)
        {
            fs::remove(candidate, ignored);
            throw;
        }
        fs::remove(candidate, ignored);
    }
    artifacts::RetargetArtifact(source, target, contract, semantics);
    try
    {
        if (training)
        {
            CreateTrainee(setup)->Load(target);
        }
        else
        {
            OpenActor(setup, target, artifacts::Sha256OfFile(target));
        }
    }
    catch (...)
    {
        std::error_code ignored;
        fs::remove(target, ignored);
        throw;
    }
    std::cout << "Transferred " << source.string() << " (" << artifacts::ArtifactKindName(header.kind) << ", update "
              << header.updates << ", environment '" << header.identity.contract << "') to " << target.string()
              << " for the environment '" << contract << "'.\n";
    if (!training && !fs::exists(setup.project.LatestCheckpoint()))
        std::cout << "A policy file holds the actor alone: play and eval use it, but the next train starts from zero. "
                     "To train on from that agent, transfer its training checkpoint (latest.ppokit) instead.\n";
    return 0;
}

} // namespace

/** @brief bench: updates measured when --updates does not say. */
constexpr std::uint64_t DefaultBenchUpdates = 10;
/** @brief bench: decisions timed for each inference measure, after BenchWarmupCalls untimed ones. */
constexpr std::size_t BenchInferenceCalls = 20000;
constexpr std::size_t BenchWarmupCalls = 500;
/** @brief bench: states of the collection kept to time the decisions on. */
constexpr std::size_t BenchKeptStates = 64;

/** @brief The value below which `share` (0..1) of the sorted `values` lie (nearest rank); 0 without values. */
double Quantile(std::vector<double> values, double share)
{
    if (values.empty()) return 0.0;
    std::sort(values.begin(), values.end());
    auto const rank = static_cast<std::size_t>(std::ceil(share * static_cast<double>(values.size())));
    return values[std::min(values.size() - 1, rank == 0 ? 0 : rank - 1)];
}

/** @brief Median of `values`: the mean of the two middle ones when their number is even. */
double Median(std::vector<double> values)
{
    if (values.empty()) return 0.0;
    std::sort(values.begin(), values.end());
    std::size_t const middle = values.size() / 2;
    return values.size() % 2 == 1 ? values[middle] : 0.5 * (values[middle - 1] + values[middle]);
}

/**
 * @brief A project copied as sweep and tune copy it (tools::CopyProject: without its
 *        checkpoints, hidden folders and build trees) into a folder of its own, removed at the
 *        end, also when the bench is stopped by a signal (it then ends at an update boundary).
 */
class ProjectCopy final
{
public:
    explicit ProjectCopy(fs::path const& project)
    {
        if (!fs::is_directory(project)) throw std::runtime_error("no project folder at " + project.string());
        std::random_device entropy;
        folder_ = fs::temp_directory_path()
            / ("ppokit-bench-" + std::to_string(entropy()) + "-" + std::to_string(entropy()));
        fs::create_directories(folder_);
        try
        {
            // The runs of the project stay where they are: the bench starts from nothing.
            (void)tools::CopyProject(project, folder_);
        }
        catch (...)
        {
            Remove();
            throw;
        }
    }
    ~ProjectCopy() { Remove(); }
    ProjectCopy(ProjectCopy const&) = delete;
    ProjectCopy& operator=(ProjectCopy const&) = delete;

    fs::path const& Folder() const noexcept { return folder_; }

private:
    void Remove() noexcept
    {
        std::error_code ignored;
        fs::remove_all(folder_, ignored);
    }

    fs::path folder_;
};

/** @brief What bench prints on standard error when the first stop signal arrives. */
constexpr char BenchStopNotice[] = "Stopping the bench after this update (Ctrl+C again to kill)...\n";

/** @brief Latencies of one kind of decision, in microseconds. */
struct BenchLatency final
{
    std::size_t agents = 0;
    double median = 0.0;
    double p99 = 0.0;
    double mean = 0.0;
};

/** @brief A state of the collection kept for the inference measure: what an Actor acts on. */
struct BenchState final
{
    std::vector<float> observation;
    std::vector<std::uint8_t> available;
};

/**
 * @brief Times BenchInferenceCalls decisions of `actor` (the network library's policy, as play
 *        uses it), each on one of the kept states with `available` as its present agents.
 */
BenchLatency TimeDecisions(Actor& actor, StepSignals& signals, std::vector<BenchState> const& states,
    std::vector<std::uint8_t> const& available)
{
    std::vector<double> latencies;
    latencies.reserve(BenchInferenceCalls);
    actor.StartEpisode();
    double sum = 0.0;
    for (std::size_t call = 0; call < BenchWarmupCalls + BenchInferenceCalls; ++call)
    {
        BenchState const& state = states[call % states.size()];
        std::copy(state.observation.begin(), state.observation.end(), signals.current.begin());
        std::copy(available.begin(), available.end(), signals.currentAvailable.begin());
        auto const started = std::chrono::steady_clock::now();
        actor.Act(signals);
        double const microseconds =
            std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - started).count();
        if (call >= BenchWarmupCalls)
        {
            latencies.push_back(microseconds);
            sum += microseconds;
        }
    }
    BenchLatency latency;
    latency.agents = static_cast<std::size_t>(std::count(available.begin(), available.end(), std::uint8_t{1}));
    latency.median = Median(latencies);
    latency.p99 = Quantile(latencies, 0.99);
    latency.mean = sum / static_cast<double>(latencies.size());
    return latency;
}

/**
 * @brief bench: a fixed measure of the project's speed (collection, update, inference).
 * @details A new learner with the seed of training.json collects and updates `--updates`
 * times as train does (same loop, same threads, the curriculum's first stage when the project
 * runs one; an algorithm that fills a replay memory first does so before, untimed), without observers, journal, evaluation nor save; then the policy it reached is
 * saved once and timed through the network library's policy, as play calls it. `setup` is a
 * copy of the project (ProjectCopy): nothing is written into the project itself. Every
 * figure is the median over the updates, so that one slow update (another program on the
 * machine) does not move it.
 */
int Bench(RunSetup const& setup, Options const& options, fs::path const& source)
{
    using Clock = std::chrono::steady_clock;
    auto const seconds = [](Clock::duration duration) { return std::chrono::duration<double>(duration).count(); };
    schema::Project const& project = setup.project;
    if (setup.plan.Imitates())
        throw UsageError("bench times the steps of a training, and imitation makes none: it learns from files");
    std::uint64_t const updates = options.updates.value_or(DefaultBenchUpdates);
    std::unique_ptr<Trainee> const trainee = CreateTrainee(setup);
    RequireEnvironments(setup, *trainee);
    std::size_t const updateThreads = GiveUpdateThreads(*trainee, options);
    // The seed of a fresh training run that does not draw its own.
    std::uint64_t const environmentSeed = setup.profile ? setup.profile->trainingSeed : setup.settings.seed + 1;
    TrainingEnvironments environments(setup, environmentSeed, setup.environments, CollectionThreads(setup, options),
        options.threads.value_or(0) == 0);
    environments.SetLearning(true);
    environments.ForgetTrainingStates();
    if (project.RunsCommonCurriculum())
    {
        runtime::CurriculumEngine curriculum(
            SelectedCurriculumPlan(runtime::LoadOrchestrationPlan(project.root / project.externalCurriculum), options));
        environments.ApplyStage(curriculum.ActiveStageName(), curriculum.StagePayload());
    }
    std::size_t const agents = setup.environment->Info().agentCapacity;
    bool const team = agents > 1;
    runtime::ObserverSet observers(setup.task, {}, agents, setup.settings.seed);
    std::cout << "Benchmark of '" << setup.task.name << "' (" << source.string() << "): " << updates
              << " updates, " << environments.Count() << (environments.Count() == 1 ? " environment" : " environments")
              << ", nothing is written into the project.\n";
    AnnounceCollection(setup, environments);

    std::vector<double> decide, environment, record, collection, update, stepsPerSecond, rowsPerSecond;
    std::vector<BenchState> states;
    std::uint64_t steps = 0;
    std::uint64_t rows = 0;
    std::uint64_t collected = 0;
    // An update that waits for the replay memory computes nothing: its speed would say nothing.
    std::uint64_t const filling = FillingUpdates(setup, false);
    if (filling != 0) std::cout << "First, untimed: " << filling << " updates that fill the replay memory.\n";
    for (std::uint64_t made = 0; made < filling + updates; ++made)
    {
        // Ctrl+C ends the bench here; main removes its copy of the project.
        if (tools::StopSignals::Requested()) throw RunStopped{};
        Clock::duration decideTime{}, environmentTime{}, recordTime{}, updateTime{};
        std::uint64_t updateSteps = 0;
        std::uint64_t agentSteps = 0;
        while (!trainee->Ready())
        {
            environments.ResetEnded();
            if (states.size() < BenchKeptStates && collected % 7 == 0)
            {
                StepSignals const& signals = environments.At(collected % environments.Count()).signals;
                states.push_back({signals.current, signals.currentAvailable});
            }
            auto const decideStarted = Clock::now();
            trainee->Decide(environments);
            auto const stepStarted = Clock::now();
            environments.Step(observers, environments.Count());
            for (std::size_t index = 0; index < environments.Count(); ++index)
            {
                TrainedEnvironment& entry = environments.At(index);
                StepSignals& signals = entry.signals;
                agentSteps += static_cast<std::uint64_t>(
                    std::count_if(signals.currentAvailable.begin(), signals.currentAvailable.end(),
                        [](std::uint8_t present) { return present != 0; }));
                if (entry.shaping.Enabled())
                {
                    entry.shaping.Apply(signals.rewards.data(), signals.channels.data(), signals.currentAvailable.data(),
                        signals.available.data(), entry.end);
                }
            }
            auto const recordStarted = Clock::now();
            trainee->Record(environments);
            auto const recorded = Clock::now();
            decideTime += stepStarted - decideStarted;
            environmentTime += recordStarted - stepStarted;
            // A team learner updates inside the record of the step that fills its rollout.
            if (team && trainee->Ready()) updateTime += recorded - recordStarted;
            else recordTime += recorded - recordStarted;
            updateSteps += environments.Count();
            ++collected;
            for (std::size_t index = 0; index < environments.Count(); ++index)
            {
                TrainedEnvironment& entry = environments.At(index);
                if (!entry.needsReset) entry.signals.Advance();
            }
        }
        auto const updateStarted = Clock::now();
        PpokitUpdateStatistics const statistics = trainee->Update();
        updateTime += Clock::now() - updateStarted;
        if (made < filling) continue;
        std::uint64_t const updateRows = team ? (statistics.learnableRows != 0 ? statistics.learnableRows : agentSteps)
                                              : updateSteps;
        double const collectionSeconds = seconds(decideTime) + seconds(environmentTime) + seconds(recordTime);
        decide.push_back(seconds(decideTime));
        environment.push_back(seconds(environmentTime));
        record.push_back(seconds(recordTime));
        collection.push_back(collectionSeconds);
        update.push_back(seconds(updateTime));
        stepsPerSecond.push_back(collectionSeconds > 0.0 ? static_cast<double>(updateSteps) / collectionSeconds : 0.0);
        rowsPerSecond.push_back(seconds(updateTime) > 0.0 ? static_cast<double>(updateRows) / seconds(updateTime) : 0.0);
        steps = updateSteps;
        rows = updateRows;
    }

    // Inference: the policy the bench reached, through the network library's policy as play opens it.
    fs::path const policyFile = project.root / "bench-policy.ppokit";
    trainee->Save({}, policyFile);
    std::unique_ptr<Actor> actor;
    if (team) actor = std::make_unique<TeamActor>(setup.network, project.root, policyFile);
    else actor = std::make_unique<SingleActor>(setup.network, project.root, policyFile);
    StepSignals signals(setup.environment->Info(), setup.task);
    std::vector<std::uint8_t> one(agents, 0);
    one[0] = 1;
    BenchLatency const single = TimeDecisions(*actor, signals, states, one);
    std::optional<BenchLatency> whole;
    if (team) whole = TimeDecisions(*actor, signals, states, std::vector<std::uint8_t>(agents, 1));

    double const collectionMedian = Median(collection);
    auto const share = [collectionMedian](double part) { return collectionMedian > 0.0 ? 100.0 * part / collectionMedian : 0.0; };
    std::ostringstream table;
    table << std::fixed;
    table << "  collection   " << std::setprecision(0) << Median(stepsPerSecond) << " environment steps/s  ("
          << std::setprecision(4) << collectionMedian << " s for " << steps << " steps)\n"
          << "    decide       " << std::setprecision(4) << Median(decide) << " s  " << std::setprecision(1)
          << share(Median(decide)) << " %\n"
          << "    environment  " << std::setprecision(4) << Median(environment) << " s  " << std::setprecision(1)
          << share(Median(environment)) << " %\n"
          << "    record       " << std::setprecision(4) << Median(record) << " s  " << std::setprecision(1)
          << share(Median(record)) << " %\n"
          << "  update       " << std::setprecision(4) << Median(update) << " s/update  " << std::setprecision(0)
          << Median(rowsPerSecond) << " rows/s  (" << rows << " rows)\n"
          << "  inference    1 agent: median " << std::setprecision(2) << single.median << " us, p99 " << single.p99
          << " us";
    if (whole)
        table << "; " << whole->agents << " agents: median " << whole->median << " us, p99 " << whole->p99 << " us";
    table << "  (" << BenchInferenceCalls << " calls)\n";
    std::cout << table.str() << "Medians over " << updates << (updates == 1 ? " update" : " updates")
              << "; collection on " << environments.Threads() << (environments.Threads() == 1 ? " thread" : " threads")
              << ", updates on up to " << updateThreads << ", " << std::max(1U, std::thread::hardware_concurrency()) << " processors." << std::endl;

    if (!options.json.empty())
    {
        using Json = nlohmann::ordered_json;
        auto const latency = [](BenchLatency const& measured) {
            return Json{{"agents", measured.agents}, {"median_us", measured.median}, {"p99_us", measured.p99},
                {"mean_us", measured.mean}};
        };
        Json document;
        document["schema"] = "ppokit.bench/1";
        document["task"] = setup.task.name;
        document["project"] = fs::absolute(source).lexically_normal().generic_string();
        document["learner"] = setup.plan.AlgorithmFor(team);
        document["seed"] = setup.settings.seed;
        document["updates"] = updates;
        document["environments"] = environments.Count();
        document["agents"] = agents;
        document["threads"] = Json{{"requested", options.threads.value_or(0) == 0 ? Json("auto") : Json(*options.threads)},
            {"collection", environments.Threads()}, {"update", updateThreads},
            {"processors", std::max(1U, std::thread::hardware_concurrency())}};
        document["collection"] = Json{{"steps", steps}, {"steps_per_second", Median(stepsPerSecond)},
            {"seconds", collectionMedian}, {"decide_seconds", Median(decide)},
            {"environment_seconds", Median(environment)}, {"record_seconds", Median(record)}};
        document["update"] = Json{{"rows", rows}, {"seconds", Median(update)},
            {"minimum_seconds", *std::min_element(update.begin(), update.end())},
            {"maximum_seconds", *std::max_element(update.begin(), update.end())},
            {"rows_per_second", Median(rowsPerSecond)}};
        document["inference"] = Json{{"calls", BenchInferenceCalls}, {"single", latency(single)},
            {"team", whole ? latency(*whole) : Json(nullptr)}};
        fs::path const file = fs::absolute(options.json);
        tools::WriteText(file, document.dump(2) + "\n", "bench measures");
        std::cout << "Measures written to " << file.string() << "." << std::endl;
    }
    return 0;
}

int main(int argc, char** argv)
{
    std::unique_ptr<ipc::Worker> control;
    try
    {
        std::string_view const first = argc > 1 ? argv[1] : "--help";
        // `ppokit-run train --help` too: nobody should have to guess where the help is.
        bool const asked = std::any_of(argv + std::min(argc, 2), argv + argc,
            [](std::string_view const argument) { return argument == "--help" || argument == "-h"; });
        if (asked || first == "--help" || first == "-h" || first == "help")
        {
            // Without a command, the same text is the answer to a mistake.
            PrintUsage(argc > 1 ? std::cout : std::cerr);
            return argc > 1 ? 0 : 2;
        }
        if (first == "--version")
        {
            std::cout << "ppokit-run " PPOSTUDIO_VERSION "\n";
            return 0;
        }
        if (tools::IsTool(argc, argv))
        {
            return tools::RunTool(argc, argv);
        }
        Options options = ParseOptions(argc, argv);
        if (options.command == "bench")
        {
            // Measured on a copy: the project keeps its checkpoints and journal untouched.
            fs::path const source = options.project;
            if (!options.json.empty()) options.json = fs::absolute(options.json);
            // Asked of the project itself: its copy would name a folder that is gone when the message is read.
            tools::RequireBuilt(schema::LoadProject(source));
            // Installed before the copy, destroyed after it: a signal never leaves the copy behind.
            tools::StopSignals const stopSignals(BenchStopNotice);
            ProjectCopy const copy(source);
            options.project = copy.Folder();
            RunSetup const setup = Prepare(options);
            try
            {
                return Bench(setup, options, source);
            }
            catch (RunStopped const&)
            {
                std::cout << "Bench stopped on request; its copy of the project is removed." << std::endl;
                return 0;
            }
        }
        if (!options.controlEndpoint.empty())
            control = std::make_unique<ipc::Worker>(options.controlEndpoint, options.command == "train");
        RunSetup const setup = Prepare(options);
        if (options.command == "transfer") return Transfer(setup, options);
        if (options.command == "improve") return Improve(setup, options, control.get());
        int result = 0;
        try
        {
            if (options.command == "train") result = Train(setup, options, control.get());
            else if (options.command == "eval") result = Evaluate(setup, options, control.get());
            else if (options.command == "demonstrate") result = Demonstrate(setup, options, control.get());
            else if (options.command == "timeline") result = Timeline(setup, options, control.get());
            else result = Play(setup, options, control.get());
        }
        catch (RunStopped const&)
        {
            std::cout << "Stopped on request at a simulation step." << std::endl;
        }
        catch (environment::GameWindowClosed const&)
        {
            std::cout << "The window of the game was closed." << std::endl;
        }
        if (control) control->Finish();
        return result;
    }
    catch (UsageError const& error)
    {
        if (control) control->Fail(error.what());
        std::cerr << "ppokit-run: " << error.what() << "\nEvery command and option: ppokit-run --help\n";
        return 2;
    }
    catch (tools::ToolUsageError const& error)
    {
        std::cerr << "ppokit-run: " << error.what() << "\nEvery command and option: ppokit-run --help\n";
        return 2;
    }
    catch (std::exception const& error)
    {
        if (control) control->Fail(error.what());
        std::cerr << "ppokit-run: " << error.what() << '\n';
        return 1;
    }
}
