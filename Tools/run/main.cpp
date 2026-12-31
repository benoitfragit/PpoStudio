// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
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
 * ppokit-run eval  --project DIR [--suite NAME] [--best | --model ROLE | --policy FILE] [--replay [--xray] | --report-file FILE]
 *                  [--threads auto|N]
 * ppokit-run play  --project DIR [--episodes N] [--best [--suite NAME] | --model ROLE | --policy FILE] [--realtime [--step-seconds S]]
 * ppokit-run timeline --project DIR [--suite NAME] [--episodes E] [--xray]
 * ppokit-run improve --project DIR [--algorithm sac|ppo] [--settings FILE] [--best | --policy FILE]
 * ppokit-run transfer --project DIR --from FILE
 * ppokit-run bench --project DIR [--updates N] [--threads auto|N] [--computers] [--json FILE]
 * @endverbatim
 *
 * Decision X-ray: `eval --replay --xray` and `timeline --xray` record, beside each replay, what
 * the policy saw and had in mind at every frame (ppokit/view/xray.hpp), read from a host-side
 * shadow of the played policy (xray_probe.hpp). The shadow only reads the signals of the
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
 * first unless the Studio chooses another. Play uses one environment.
 *
 * Campaigns: the seeds of a suite are shared between the threads of `--threads` (train and eval;
 * auto: one per processor), each with its own environment and its own policy (campaign_player.hpp).
 * The report is the same, byte for byte, whatever the number of threads. One thread plays a suite whose
 * seeds share one environment, a library that does not declare parallel instances, a Python game, the
 * teacher, and a campaign that is recorded (--replay, timeline).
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
 * `--until-passed SUITE` whose suite has not passed: exit 3, as when its budget ends. An eval has
 * nothing to save: the signal ends it, with `--replay` once the unfinished recording is removed, and with `--computers` once
 * what the others were sent is.
 */
#include "actors.hpp"
#include "campaign.hpp"
#include "campaign_helpers.hpp"
#include "campaign_player.hpp"
#include "collection_training.hpp"
#if PPOSTUDIO_DISTRIBUTED
#include "campaign_server.hpp"
#include "collection_computers.hpp"
#include "collection_server.hpp"
#include "computers_check.hpp"
#include "computers_command.hpp"
#include "computers_measure.hpp"
#include "shared_campaigns.hpp"
#include "trial_server.hpp"
#endif
#include "demonstration_tools.hpp"
#include "improve_tools.hpp"
#include "measured_training.hpp"
#include "ppokit_run_tools.hpp"
#include "process_control.hpp"
#include "run_setup.hpp"
#include "step_signals.hpp"
#include "temporary_folder.hpp"
#include "stop_request.hpp"
#include "trainee.hpp"
#include "training_environments.hpp"
#include "training_state.hpp"
#include "xray_probe.hpp"
#include "ppokit/editor/curriculum_document.hpp"
#include "ppokit/editor/evaluation_replay.hpp"
#include "ppokit/editor/imitation_progress.hpp"
#include "ppokit/editor/run_health.hpp"
#include "opponents.hpp"
#include "ppokit/editor/run_training_state.hpp"
#include "ppokit/editor/trained_agents.hpp"
#include "ppokit/artifacts/artifact.hpp"
#include "ppokit/artifacts/atomic_file.hpp"
#include "ppokit/component/native_module.hpp"
#include "ppokit/demonstrations/demonstrations.hpp"
#include "ppokit/environment/environment_library.hpp"
#include "ppokit/environment/python_game.hpp"
#include "ppokit/environment/python_requests.hpp"
#include "ppokit/eval/best_store.hpp"
#include "ppokit/eval/evaluation.hpp"
#include "ppokit/ipc/control.hpp"
#include "ppokit/live/datagram.hpp"
#include "ppokit/network/network_library.hpp"
#include "ppokit/runtime/history.hpp"
#include "ppokit/runtime/potential_shaping.hpp"
#include "ppokit/runtime/observers.hpp"
#include "ppokit/view/frames.hpp"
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
using namespace ppokit::tools;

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
    std::uint32_t teamEvery = 0;
    std::string teamRoles, teamIdentities;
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
    /** @brief Single-suite evaluation for a separate check, leaving the ordinary report alone. */
    fs::path reportFile;
    std::string controlEndpoint;
    /** @brief Updates between two campaigns of the suites run during training; 0 keeps theirs. */
    std::uint64_t evaluateEvery = 0;
    /** @brief Training time budget in seconds; 0 for none. */
    double maxSeconds = 0.0;
    /** @brief Override the project's declared common curriculum (legacy Blue files are accepted). */
    fs::path curriculum;
    /** @brief Continue across stages until the common curriculum reports completion, or the number of updates given with it. */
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
    /** @brief improve: the algorithm that goes on, and a training.json that holds its settings. */
    std::string improveAlgorithm;
    fs::path improveSettings;
    /** @brief train, bench: threads that step the environments; train, eval: threads that play the campaigns (--threads N); nothing or 0 for "auto". */
    std::optional<std::size_t> threads;
    /** @brief train, eval, bench: share the work with the computers added (--computers). */
    bool computers = false;
    /** @brief eval: record the world frames of the campaign's episodes beside its report (--replay). */
    bool replay = false;
    /** @brief train: updates between two snapshots of the learning history (--history-every N); 0 keeps none. */
    std::uint64_t historyEvery = 0;
    fs::path competition;
    fs::path opponent;
    /** @brief train: most snapshots the history keeps (--history-keep K); nothing for the default. */
    std::optional<std::uint64_t> historyKeep;
    /** @brief eval --replay, timeline: record the decision X-ray beside each replay (--xray). */
    bool xray = false;
    /** @brief bench: also write the measures to this file (--json FILE, ppokit.bench/1). */
    fs::path json;
    /** @brief computers estimate: answer with one line of JSON (--json). */
    bool answerJson = false;
    /**
     * @brief train: the reward weights the run starts with (--reward-weights FILE, a JSON
     *        object {"Channel": weight}); the channels it does not name keep the weights of
     *        the environment library, or those a resumed run was trained with.
     */
    fs::path rewardWeights;
};

/** @brief timeline: episodes of each snapshot's campaign recorded in its replay, when --episodes does not say. */
constexpr std::uint64_t DefaultTimelineEpisodes = 1;

/** @brief What an evaluation that has something to remove prints on standard error when the first stop signal arrives. */
constexpr char EvaluationStopNotice[] = "Stopping the evaluation (Ctrl+C again to kill)...\n";

/** @brief Exit code of a training that never passed its --until-passed suite, or an evaluation that failed. */
constexpr int NotPassedExitCode = 3;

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

/** @brief The two words a user types; the other `computers` commands are those of tools::RunComputers. */
constexpr char EstimateName[] = "computers estimate";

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

struct OptionScope final
{
    std::string_view name;
    /** @brief The commands that read the option; the others refuse it. */
    unsigned commands;
};

/** @brief Every option of ParseOptions and the commands it applies to. */
constexpr OptionScope OptionScopes[] = {
    {"--project", TrainCommand | EvalCommand | PlayCommand | TimelineCommand | TransferCommand | BenchCommand
            | DemonstrateCommand | ImproveCommand | ServeEpisodesCommand | ServeCollectionCommand | EstimateCommand},
    {"--control", TrainCommand | EvalCommand | PlayCommand | TimelineCommand | DemonstrateCommand | ImproveCommand},
    {"--updates", TrainCommand | BenchCommand},
    {"--threads", TrainCommand | EvalCommand | BenchCommand | ServeEpisodesCommand | ServeCollectionCommand | EstimateCommand},
    {"--computers", TrainCommand | EvalCommand | BenchCommand},
    {"--until-update", TrainCommand},
    {"--save-every", TrainCommand},
    {"--fresh", TrainCommand},
    {"--resume", TrainCommand},
    {"--until-passed", TrainCommand},
    {"--evaluate-every", TrainCommand},
    {"--max-seconds", TrainCommand},
    {"--probe-every", TrainCommand},
    {"--team-diagnostics-every", TrainCommand},
    {"--team-roles", TrainCommand},
    {"--team-identities", TrainCommand},
    {"--competition", TrainCommand},
    {"--opponent", EvalCommand},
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
    {"--episodes", PlayCommand | TimelineCommand | DemonstrateCommand},
    {"--realtime", PlayCommand},
    {"--step-seconds", PlayCommand},
    {"--replay", EvalCommand},
    {"--report-file", EvalCommand},
    {"--xray", EvalCommand | TimelineCommand},
    {"--from", TransferCommand},
    {"--algorithm", ImproveCommand},
    {"--settings", ImproveCommand},
    {"--json", BenchCommand | EstimateCommand},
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

/** @brief The first option given that chooses a stage, or changes or ends a curriculum: it needs one that runs. Empty without. */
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
        else if (argument == "--computers")
        {
            options.computers = true;
        }
        else if (argument == "--json" && command->command == EstimateCommand)
        {
            options.answerJson = true;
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
        else if (argument == "--competition" || argument == "--opponent")
        {
            auto& path = argument == "--competition" ? options.competition : options.opponent;
            if (!path.empty() || !*argv[index + 1] || std::string_view(argv[index + 1]).rfind("--", 0) == 0)
                throw UsageError("supply one file for " + argument);
            path = argv[++index];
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
        else if (argument == "--report-file")
        {
            options.reportFile = fs::u8path(argv[++index]);
            if (options.reportFile.empty()) throw UsageError("--report-file requires a path");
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
        else if (argument == "--team-diagnostics-every")
        {
            auto const count = ReadCount(argument, argv[++index]);
            if (count > std::numeric_limits<std::uint32_t>::max() || options.teamEvery)
                throw UsageError("Provide --team-diagnostics-every once, with a positive 32-bit interval.");
            options.teamEvery = static_cast<std::uint32_t>(count);
        }
        else if (argument == "--team-roles" || argument == "--team-identities")
        {
            auto& labels = argument == "--team-roles" ? options.teamRoles : options.teamIdentities;
            if (!labels.empty() || !argv[index + 1][0])
                throw UsageError(argument + " needs one comma-separated list of slot labels.");
            labels = argv[++index];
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
    RequireCoherentOptions(options);
    if (options.model == "BEST") options.best = true;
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
    tools::PrintToolUsage(stream);
#if PPOSTUDIO_DISTRIBUTED
    tools::PrintComputersUsage(stream);
#endif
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
    setup.task = schema::LoadTaskSchema(setup.project.Task());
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
    setup.environment = environment::EnvironmentLibrary::OpenFor(setup.project, environment);
    setup.network = network::NetworkLibrary::Open(
        RequireLibrary(setup.project, setup.project.networkLibrary, "network").string(), {}, &setup.task);
    PpokitEnvironmentInfo const& world = setup.environment->Info();
    PpokitNetworkInfo const& networks = setup.network->Info();
    std::size_t const worldSize = setup.task.world ? setup.task.world->size : 0;
    bool const fits = world.task && networks.task && setup.task.name == world.task && setup.task.name == networks.task
        && world.observationSize == setup.task.observation.size && world.actionSize == setup.task.actionSize
        && world.rewardChannels == setup.task.rewards.size() && world.worldSize == worldSize
        && networks.observationSize == world.observationSize && networks.actionSize == world.actionSize
        && world.metricCount == setup.task.metrics.size() && world.agentCapacity == setup.task.maximumAgents
        && networks.agentCapacity == world.agentCapacity;
    if (!fits)
    {
        throw std::runtime_error("the environment (" + std::string(world.task ? world.task : "<unnamed>") + "), the networks ("
            + std::string(networks.task ? networks.task : "<unnamed>") + ") and task.json do not have the same sizes or agents: rebuild the libraries");
    }
    auto const taskContract = schema::SemanticHash(setup.task);
    setup.environment->VerifyTaskContract(taskContract);
    setup.network->VerifyTaskContract(taskContract);
    if (setup.project.environmentRunProfile)
        setup.profile = setup.environment->RunProfile(setup.project.root, 0);
    setup.references = schema::LoadPolicyReferences(setup.project.root);
    setup.suites = tools::ProjectSuites(setup.project, setup.task);
    tools::RequireOneRanking(setup.project, setup.suites);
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

/** @brief The studio's weights, applied to every environment of the run, the ledger and the journal. */
runtime::WeightAnswer ApplyWeights(runtime::WeightRequest const& request, TrainedEnvironments& environments,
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

/** @brief The reward weights of the environment library, as an environment of the run reports them. */
std::vector<double> LibraryWeights(RunSetup const& setup, environment::Environment& environment)
{
    std::vector<double> weights(setup.task.rewards.size());
    environment.Weights(weights.data());
    return weights;
}

/**
 * @brief The weights --reward-weights FILE asks for: those the run would have without it, with
 *        the ones the file names replaced.
 * @param weights The weights of the resumed run, or the library's (LibraryWeights) for a new one.
 * @param file A JSON object {"Channel": weight}: channels of task.json, finite numbers.
 * @throws std::runtime_error for a file that is not such an object.
 */
std::vector<double> RequestedWeights(RunSetup const& setup, std::vector<double> weights, fs::path const& file)
{
    std::vector<schema::RewardChannel> const& rewards = setup.task.rewards;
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

/** @brief The campaign played with `helpers`, or by this computer alone when it is null. */
CampaignResult PlayWith(CampaignHelpers* helpers, Campaign const& campaign, CampaignFiles const& files,
    CampaignPlayers const& players, std::size_t threads, PlayControl& control)
{
    if (helpers != nullptr) return helpers->Play(campaign, files, players, threads, control);
    return PlayCampaign(campaign, players, threads, control);
}

/**
 * @brief Evaluate the just-published generation with its own actor, environment state and weights,
 *        and report each result to the common curriculum engine.
 * @details The generation names the campaigns it still waits for: each one is struck off once
 * its results are recorded, in the publication of the curriculum state it changed, so that a
 * run interrupted at any point plays the others again and counts none twice.
 * @param due Suites to play (DueCampaigns, or CampaignsToResume).
 * @param resumed The campaigns of an interrupted run: it may have recorded a result already.
 * @param helpers Those of the training, asked again for each suite: a stage applied after one may lose a computer. May be null.
 * @return Whether the requested suite or the common curriculum ended training, and whether a
 *         promotion changed the stage of the training environments (the caller then abandons
 *         the episodes in progress).
 */
CampaignOutcome RunDueCampaigns(RunSetup const& setup, Options const& options, std::uint64_t updates,
    std::vector<std::string> due, bool resumed,
    TrainedEnvironments& training, runtime::ObserverSet& observers, runtime::RunLogWriter& journal,
    ipc::Worker* control, runtime::CurriculumEngine* curriculum, PausedCurriculum const* paused, RolloutHelpers* helpers)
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
        CampaignPlayers players{*actor, observers};
        players.another = [&] { return CampaignSeat{OpenActor(setup, file, generation->policyDigest), {}}; };
        ProcessControl playing(control);
        auto report = PlayWith(helpers ? helpers->Campaigns() : nullptr, {setup, suite, generation->state, generation->rewardWeights, evaluationContext},
            {file, generation->policyDigest, {}, {}}, players, options.threads.value_or(0), playing).report;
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
        std::string const state = EncodeTrainingState(training.TrainingStates(), curriculum, paused, training.competition.get());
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
 * @brief Forgets the episodes in progress of a training run, abandoned between two rollouts
 *        because the curriculum gave the training environments another stage.
 * @details A stage may rebuild the world (another team, another scenario), so the episodes
 * cannot go on: every environment is reset before its next step. The learner opens new
 * episodes at its next decision, and the journal does not add the rewards of an abandoned
 * episode to the next one. Harmless for an episode that had just ended.
 */
void AbandonEpisodes(Trainee& trainee, runtime::RewardLedger& ledger, TrainedEnvironments& environments)
{
    trainee.RestartEpisode();
    environments.AbandonEpisodes(ledger);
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
    if (tools::Competition::Managed(checkpoints / "opponents")) files.push_back(checkpoints / "opponents");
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
 * @brief The states saved beside a checkpoint that was published without them.
 * @return Nothing when none was ever saved: the environments keep the state they read themselves.
 * @throws std::runtime_error when states were saved but none of the checkpoint's update.
 */
std::optional<TrainingStateEnvelope> StatesBesideCheckpoint(fs::path const& checkpoints, std::uint64_t updates)
{
    std::vector<runtime::SavedTrainingState> const saved = runtime::ReadTrainingStates(checkpoints);
    if (saved.empty())
    {
        // A checkpoint of an earlier ppokit-run: the environment keeps the state it read itself.
        std::cout << "No environment state saved with this checkpoint: the environment keeps its own.\n";
        return std::nullopt;
    }
    std::optional<std::string> const state = runtime::TrainingStateOfUpdate(saved, updates);
    if (!state)
    {
        throw std::runtime_error(runtime::TrainingStateFolder(checkpoints).string()
            + " has no environment state of update " + std::to_string(updates)
            + ", the update of the checkpoint: the checkpoint and the states are of different runs");
    }
    return DecodeTrainingState(*state);
}

/**
 * @brief The environments of a training whose generators are its own (training.json "random"), as they start.
 * @param resumed A training that goes on; a new one forgets what the environments may have read of an earlier one.
 * @param saved What its environments were at; nothing for those that keep the state they read themselves.
 */
CollectionStart StartOfEnvironments(RunSetup const& setup, std::uint64_t seed, bool resumed,
    std::optional<TrainingStateEnvelope> const& saved, runtime::CurriculumEngine const* curriculum)
{
    CollectionStart start;
    start.span = {0, setup.environments};
    start.seed = seed;
    start.states.assign(setup.environments, resumed && !saved ? std::nullopt : std::optional<std::string>(std::string()));
    if (saved)
    {
        start.states.front() = saved->environment;
        for (std::size_t index = 1; index < std::min(start.states.size(), saved->otherEnvironments.size() + 1); ++index)
            start.states[index] = saved->otherEnvironments[index - 1];
    }
    if (curriculum) start.stage = StageToPlay{curriculum->ActiveStageName(), curriculum->StagePayload()};
    return start;
}

/** @brief Seed of the environments of a training that starts, or starts again, at update `update`. */
std::uint64_t EnvironmentSeedAt(RunSetup const& setup, std::uint64_t update)
{
    if (!setup.profile) return ResumedSeed(setup.settings.seed + 1, update);
    if (setup.profile->randomizeTrainingSeed != 0) return std::random_device{}();
    return update == 0 ? setup.profile->trainingSeed : setup.environment->RunProfile(setup.project.root, update).trainingSeed;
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
UpdateBoundary ReadBoundary(TrainedEnvironments const& environments, std::vector<double> const& weights,
    runtime::CurriculumEngine const* curriculum, PausedCurriculum const* paused)
{
    UpdateBoundary boundary{EncodeTrainingState(environments.TrainingStates(), curriculum, paused, environments.competition.get()), weights, {}};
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
void SaveRun(Trainee& trainee, schema::Project const& project, TrainedEnvironments const& environments,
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
 * @brief Refuses a curriculum that waits for an evaluation suite the project does not have, or for a
 *        metric that its evaluations or its episodes do not measure: its stage would never be passed.
 */
void RequireStagePromotions(runtime::OrchestrationPlan const& plan, RunSetup const& setup)
{
    std::vector<std::string> const measured = eval::MetricNames(setup.task.metrics);
    for (runtime::OrchestrationStage const& stage : plan.stages)
    {
        runtime::PromotionCriterion const& promotion = stage.promotion;
        if (promotion.source == runtime::PromotionSource::Episode)
            (void)PromotionFlag(setup.task, stage.name, promotion.metric);
        if (promotion.source != runtime::PromotionSource::Evaluation) continue;
        if (!promotion.suite.empty() && FindSuite(setup.suites, promotion.suite) == nullptr)
        {
            throw std::runtime_error("PPOKit curriculum: stage '" + stage.name + "' waits for the evaluation suite '" + promotion.suite
                + "', which " + setup.project.Evaluations().string() + " does not have" + tools::AvailableSuites(setup.suites));
        }
        // Without a metric, the stage is passed with the gates of the suite.
        if (promotion.metric.empty() || std::find(measured.begin(), measured.end(), promotion.metric) != measured.end()) continue;
        std::string names;
        for (std::string const& name : measured) names += (names.empty() ? "" : ", ") + name;
        throw std::runtime_error("PPOKit curriculum: stage '" + stage.name + "': unknown metric '" + promotion.metric
            + "' (available: " + names + ")");
    }
}

/**
 * @brief Refuses a training that could never pass one of its stages: the evaluation suite it waits for does not run during
 *        training.
 * @details Two trainings may stay at such a stage, and one line says why: the practice of the last stage, and a training told
 * how many updates to make or how long to last. --until-curriculum asks for every stage to be passed. The stages before the
 * current one, those after it in a run of one stage, and those that never advance by themselves wait for nothing.
 */
void RequireStageEvaluations(runtime::OrchestrationPlan const& plan, runtime::CurriculumEngine const& curriculum,
    RunSetup const& setup, Options const& options)
{
    if (curriculum.Completed()) return;
    std::size_t const end = options.oneCurriculumStage ? curriculum.Stage() + 1 : plan.stages.size();
    for (std::size_t index = curriculum.Stage(); index < end; ++index)
    {
        runtime::OrchestrationStage const& stage = plan.stages[index];
        std::string const& name = stage.promotion.suite;
        if (stage.promotion.source != runtime::PromotionSource::Evaluation || !stage.autoAdvance
            || std::any_of(setup.suites.begin(), setup.suites.end(), [&name](eval::EvaluationSuite const& suite) {
                   return suite.everyUpdates != 0 && (name.empty() || suite.name == name);
               }))
            continue;
        std::string const reason = "stage '" + stage.name + "' waits for "
            + (name.empty() ? "an evaluation, and no suite of " + setup.project.Evaluations().string() + " runs during training: give one"
                            : "the evaluation suite '" + name + "', which does not run during training: give it")
            + " \"during_training\": {\"every_updates\": N}";
        bool const practice = index + 1 == plan.stages.size() || options.updates || options.untilUpdate || options.maxSeconds > 0.0;
        if (options.untilCurriculum || !practice) throw std::runtime_error("PPOKit curriculum: " + reason);
        std::cout << "Curriculum: " << reason << ".\n";
        return;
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

/**
 * @brief Why the environments of this project cannot be shared between computers; empty when they can.
 * @param keyToCome The key they need is not asked for: it is about to be added.
 */
std::string WhyNotShared(RunSetup const& setup, bool keyToCome = false)
{
    std::string const file = setup.project.Training().filename().string();
    std::string const algorithm = setup.plan.AlgorithmFor(setup.task.maximumAgents > 1);
    if (algorithm != "ppo" && algorithm != "mappo")
        return "a training with \"" + algorithm + "\" is not shared between computers: PPO and MAPPO are";
    if (!setup.plan.randomPerEnvironment && !keyToCome)
        return "the environments share one random generator: the result would depend on who plays them. Add \"random\": \"per_environment\" at "
               "the top of " + file;
    return {};
}

/** @brief Refuses a training with a generator per environment that its network library cannot play apart. */
void RequireCollectionApart(RunSetup const& setup)
{
    if (setup.network->CollectsApart()) return;
    throw std::runtime_error(setup.project.Training().filename().string() + " asks for \"random\": \"per_environment\", but the network library "
        + setup.network->Path().filename().string() + " does not play its environments apart: build it with this PPOStudio, or remove the key");
}

/** @brief Whether an observer is the project's Visualiseur: it sends what it reads to a "port". */
bool SendsFrames(schema::ObserverSpec const& observer)
{
    auto const config = nlohmann::json::parse(observer.config, nullptr, false);
    return config.is_object() && config.contains("port");
}

/**
 * @brief Says that the live view will show nothing of this project: a frame of its world is larger
 *        than a datagram, so none is sent. A replay takes it.
 */
void AnnounceLiveView(RunSetup const& setup)
{
    for (schema::ObserverSpec const& observer : setup.graphs.observers)
    {
        if (!SendsFrames(observer)) continue;
        std::vector<view::FramePort> ports;
        for (schema::ObservedInput const& input : observer.inputs)
            ports.push_back({input.port, static_cast<std::uint32_t>(input.size)});
        std::size_t const bytes = view::FrameWriter::SizeOf(ports, setup.environment->Info().agentCapacity);
        if (bytes <= live::MaximumDatagram) continue;
        std::cout << "The live view cannot show this world (" << bytes << " bytes per frame, " << live::MaximumDatagram
                  << " at most): record a replay." << std::endl;
        return;
    }
}

/** @brief Says how many threads play the environments of a training apart from its learner. */
void AnnounceApart(std::size_t environments, std::size_t threads)
{
    std::cout << "Collecting from " << environments << " environments, each with its own random generator, on " << threads
              << (threads == 1 ? " thread." : " threads.") << std::endl;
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
        if (observer.component.library && SendsFrames(observer)) return observer.component.library->Path();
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
    if (!options.teamEvery && (!options.teamRoles.empty() || !options.teamIdentities.empty()))
        throw UsageError("Team labels require --team-diagnostics-every N.");
    if (options.teamEvery && setup.task.maximumAgents < 2)
        throw UsageError("--team-diagnostics-every requires a MAPPO team.");
    if (options.computers)
        if (std::string const reason = WhyNotShared(setup); !reason.empty()) throw UsageError("--computers: " + reason + ".");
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
    // A run that goes on keeps the BEST it finds; one that starts again archives it.
    for (eval::EvaluationSuite const& suite : setup.suites)
        if (resume && suite.everyUpdates != 0 && !suite.best.empty())
            eval::RequireFreeBest(checkpoints, suite.name, {project.TrainingPolicy(), project.LatestCheckpoint(), {}});
    // From here to the journal nothing of a former run is moved or written: a run that is
    // refused (learner, curriculum, options, environment, observers) leaves the project as it is.
    if (setup.plan.Imitates()) AnnounceImitation(setup, options);
    std::unique_ptr<Trainee> const trainee = CreateTrainee(setup, {options.probeEvery, options.teamEvery, options.teamRoles, options.teamIdentities});
    RequireEnvironments(setup, *trainee);
    if (setup.plan.randomPerEnvironment) RequireCollectionApart(setup);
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
        RequireStagePromotions(plan, setup);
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
        RequireStageEvaluations(plan, *curriculum, setup, options);
    }
    // --restart-curriculum is no such choice: it only says what a curriculum that runs does, and the Studio adds it by itself.
    if (std::string const option = CurriculumOption(options); !curriculum && !option.empty())
        throw UsageError(option + " requires a curriculum that is declared and switched on, or --curriculum FILE");
    auto absoluteLimit = options.untilUpdate;
    if (!options.untilCurriculum && !absoluteLimit && !options.updates && setup.profile)
        absoluteLimit = setup.profile->maxUpdates;
    constexpr std::uint64_t defaultAdditionalUpdates = 100;
    constexpr std::uint64_t defaultSaveInterval = 10;
    std::uint64_t const additional = options.updates.value_or(defaultAdditionalUpdates);
    if (!absoluteLimit && additional > std::numeric_limits<std::uint64_t>::max() - startUpdate)
        throw UsageError("requested training update would overflow");
    // Without a number of updates, a training that goes on until its curriculum is completed has no last update.
    bool const unlimited = options.untilCurriculum && !absoluteLimit && !options.updates;
    std::uint64_t const target = unlimited ? std::numeric_limits<std::uint64_t>::max()
        : (absoluteLimit ? *absoluteLimit : startUpdate + additional);
    // More updates than the run makes ask for no evaluation: a sweep trains so, whatever the suites of the project.
    if (options.evaluateEvery != 0 && options.evaluateEvery <= target
        && std::none_of(setup.suites.begin(), setup.suites.end(), [](eval::EvaluationSuite const& suite) { return suite.everyUpdates != 0; }))
        throw UsageError("--evaluate-every requires a suite that runs during training: give one of "
            + setup.project.Evaluations().string() + " \"during_training\": {\"every_updates\": N}");
    std::uint64_t const saveEvery = options.saveEvery.value_or(setup.profile ? setup.profile->checkpointEvery : defaultSaveInterval);
    // One stop decision for the Studio (control channel) and the terminal (Ctrl+C, SIGTERM). Waiting for the computers can be stopped too.
    std::optional<tools::StopSignals> stopSignals;
    std::unique_ptr<RolloutHelpers> helpers;
    std::error_code noStatus;
    fs::remove(checkpoints / "computers.json", noStatus);
#if PPOSTUDIO_DISTRIBUTED
    if (options.computers)
    {
        if (setup.environment->Info().parallelInstances == 0)
            std::cout << "The environment library " << setup.environment->Path().filename().string()
                      << " does not declare parallel instances: one thread plays on each computer. Should its environments share something "
                         "that changes, such as one random generator, the result depends on who plays them.\n";
        stopSignals.emplace(tools::TrainingStopNotice);
        helpers = std::make_unique<TrainingComputers>(setup, CollectionThreads(setup, options), checkpoints / "computers.json",
            distributed::ProgressListener{[](std::string const& line) { std::cout << line << std::endl; },
                [control] { return tools::StopGate<ipc::Worker>(control).Stopping(); }});
    }
#endif
    std::uint64_t const environmentSeed = EnvironmentSeedAt(setup, startUpdate);
    std::optional<TrainingStateEnvelope> savedStates;
    if (generation) savedStates = DecodeTrainingState(generation->state);
    else if (resume) savedStates = StatesBesideCheckpoint(checkpoints, startUpdate);
    // With a generator per environment the rollouts are played apart from the learner; otherwise it decides at each step.
    std::unique_ptr<TrainingEnvironments> stepped;
    std::unique_ptr<MergedRollouts> merged;
    std::size_t const threads = CollectionThreads(setup, options);
    if (setup.plan.randomPerEnvironment)
    {
        merged = std::make_unique<MergedRollouts>(setup, *trainee,
            StartOfEnvironments(setup, environmentSeed, resume, savedStates, curriculum ? &*curriculum : nullptr),
            [&setup](std::uint64_t update) { return EnvironmentSeedAt(setup, update); }, threads, checkpoints / "opponents", helpers.get());
    }
    else
    {
        // "auto" (nothing, or 0) leaves the choice to the run: it takes the threads only if they pay.
        stepped = std::make_unique<TrainingEnvironments>(setup, environmentSeed, setup.environments, threads,
            options.threads.value_or(0) == 0);
        stepped->SetLearning(true);
        if (savedStates) stepped->RestoreTrainingStates(*savedStates);
        // A fresh run: what the environments may have read of an earlier one (a curriculum) goes.
        // The former run is still in place here (it is archived below): the empty state is
        // what makes an environment forget it, as the environment ABI says.
        else if (!resume) stepped->ForgetTrainingStates();
        if (curriculum) stepped->ApplyStage(curriculum->ActiveStageName(), curriculum->StagePayload());
    }
    TrainedEnvironments& environments = merged ? static_cast<TrainedEnvironments&>(*merged) : *stepped;
    std::uint64_t updates = trainee->Updates();
    nlohmann::json matchState;
    if (generation)
    {
        auto const state = nlohmann::json::parse(generation->state, nullptr, false);
        // A legacy single-environment state is opaque, even when it happens to contain this key.
        if (state.contains("competition") && state.contains("schema")
            && state.at("schema") == editor::RunTrainingStateSchema)
        {
            if (options.competition.empty())
                throw UsageError("this agent trains with self-play: turn it on (--competition FILE) or start from scratch (--fresh)");
            matchState = state.at("competition");
        }
    }
    if (!options.competition.empty())
    {
        if (setup.plan.Imitates()) throw UsageError("self-play requires a learner that collects episodes");
        if (resume && matchState.is_null())
            throw UsageError("this agent trained without self-play: start from scratch (--fresh)");
        auto const plan = runtime::LoadCompetition(project.root / options.competition);
        environments.competition = std::make_unique<tools::Competition>(project, *setup.environment, setup.network,
            setup.environments, plan, setup.settings.seed, matchState, updates,
            tools::SparePoliciesWithin(tools::SpareMemory, setup.graphs));
        // A script name belongs to the game. Check it before archiving the previous run,
        // on a disposable instance so neither the training episodes nor the match draws advance.
        if (!resume && plan.scripted > 0)
        {
            environment::Environment probe(setup.environment, project.root, environmentSeed);
            probe.SetLearning(true);
            probe.RestoreTrainingState({});
            if (curriculum) probe.ApplyCurriculumStage(curriculum->ActiveStageName(), curriculum->StagePayload());
            tools::Opponent opponent(*setup.environment, setup.network, project.root);
            opponent.Begin(probe, environmentSeed, plan.script);
        }
    }
    auto* const competition = environments.competition.get();
    std::size_t const initialCurriculumStage = curriculum ? curriculum->Stage() : 0;
    std::size_t const channels = setup.task.rewards.size();
    std::vector<double> restoredWeights;
    // A resumed run keeps the weights it was trained with, but for those --reward-weights names; its journal
    // then records the change (RunLogWriter::Resume).
    if (generation) restoredWeights = generation->rewardWeights;
    else if (resume) restoredWeights = WeightsInForce(journalPath, updates, channels);
    std::vector<double> const formerWeights = restoredWeights;
    if (!options.rewardWeights.empty())
    {
        if (restoredWeights.empty() && stepped) restoredWeights = LibraryWeights(setup, stepped->At(0).environment);
        else if (restoredWeights.empty())
        {
            environment::Environment probe(setup.environment, project.root, environmentSeed);
            restoredWeights = LibraryWeights(setup, probe);
        }
        restoredWeights = RequestedWeights(setup, std::move(restoredWeights), options.rewardWeights);
    }
    auto const weights = merged ? merged->Prepare(restoredWeights) : EffectiveTrainingWeights(*stepped, channels, restoredWeights);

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
    auto const snapshot = [&](fs::path const& path) { trainee->Save({}, path); };
    if (competition && !resume) competition->Start(snapshot);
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
    // A new run starts its history with its untrained policy. One that resumes a history takes the due snapshot
    // that a run killed right after its save did not take.
    bool const missed = resume && runtime::SnapshotDue(history.every, updates) && fs::exists(runtime::HistoryFolder(checkpoints))
        && !runtime::HistorySnapshotComplete(runtime::HistorySnapshotFolder(checkpoints, updates));
    if (missed || (history.every != 0 && !resume)) SnapshotHistory(*trainee, checkpoints, boundary, history);
    auto const start = std::chrono::steady_clock::now();
    auto curriculumStageStarted = start;
    if (!setup.plan.Imitates())
    {
        std::cout << "Training environment seed " << environmentSeed << ", checkpoint every " << saveEvery << ".\n";
        if (stepped) AnnounceCollection(setup, *stepped);
        else AnnounceApart(environments.Count(), merged->Threads());
        AnnounceLiveView(setup);
    }
    if (curriculum)
        std::cout << "Curriculum stage " << curriculum->Stage() + 1 << "/" << curriculum->Stages()
                  << " '" << curriculum->StageName() << "'.\n";
    if (nothingLeft)
        std::cout << "The curriculum is completed: nothing is left to train. To train further, change a stage of "
                  << curriculumFile.filename().string() << " or train with --no-curriculum.\n";
    else if (options.untilCurriculum)
        std::cout << "Training '" << setup.task.name << "' until the curriculum completes"
                  << (unlimited ? std::string() : ", up to update " + std::to_string(target) + " at most") << ".\n";
    else std::cout << "Training '" << setup.task.name << "' up to update " << target << ".\n";
    if (!stopSignals) stopSignals.emplace(tools::TrainingStopNotice);
    tools::StopGate<ipc::Worker> stopGate(control);
    // Plays the campaigns due on the generation of this update; false when a stop interrupted one.
    auto const playCampaigns = [&](std::vector<std::string> const& due, bool resumed, CampaignOutcome& outcome) {
        std::size_t const stage = curriculum ? curriculum->Stage() : 0;
        try
        {
            outcome = RunDueCampaigns(setup, options, updates, due, resumed, environments, *observers, journal, control,
                curriculum ? &*curriculum : nullptr, pausedCurriculum ? &*pausedCurriculum : nullptr,
                helpers.get());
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
    RolloutReaders const readers{setup, *trainee, ledger, curriculum ? &*curriculum : nullptr, observers, observed,
        [&] {
            if (control && environments.Count() > 1)
                WatchRequestedEnvironment(*control, setup, environments.Count(), observed, observers);
        },
        // Stop is latched. Publish only after all collected transitions have been optimized.
        [&] { (void)stopGate.Continue(); },
        [&](runtime::CurriculumDecision const& decision) {
            curriculumStageStarted = std::chrono::steady_clock::now();
            std::cout << "curriculum: " << decision.reason << std::endl;
        }};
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
        // The stage a merged rollout is played at, before an episode of it decides another.
        std::string const playedStage = curriculum ? curriculum->ActiveStageName() : std::string();
        auto const collectionStarted = std::chrono::steady_clock::now();
        bool stageDecided = false;
        try
        {
            if (merged) stageDecided = merged->Play(readers, times);
            else PlayWithLearner(*stepped, readers, times);
        }
        catch (std::exception const&)
        {
            // The learner is in the middle of a rollout: nothing is saved. The reason comes after, on the last line.
            std::cout << std::flush;
            std::cerr << "Update " << updates + 1 << " was not finished: "
                      << (published ? "the last checkpoint is the one of update " + std::to_string(*published)
                                    : std::string("this run saved no checkpoint")) << ".\n";
            throw;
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
        if (merged) merged->Learned(statistics.updates, times.update);
        updates = statistics.updates;
        // Before the save of this update: the common engine owns promotion and rehearsal.
        bool curriculumEnded = false;
        // The stage this update trained in (and collected its rewards in), before any promotion.
        std::string const trainedStage = merged || !curriculum ? playedStage : curriculum->ActiveStageName();
        if (curriculum)
        {
            std::size_t const active = curriculum->ActiveStage();
            runtime::CurriculumDecision const decision = curriculum->RecordUpdate(updates);
            curriculumEnded = decision.completed;
            if (stageDecided || decision.changed || curriculum->ActiveStage() != active)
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
        if (options.teamEvery && updates % options.teamEvery == 0) record.team = trainee->TeamSample();
        AppendTimes(record.timing, times);
        if (merged) record.computers = merged->TakeNews();
        journal.WriteUpdate(record);
        for (runtime::ProbeRecord const& probes : trainee->UpdateProbes(updates))
        {
            journal.WriteProbes(probes);
        }
        (void)stopGate.Continue();
        std::cout << "update " << updates << (unlimited ? std::string() : "/" + std::to_string(target));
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
        // A run of one stage ends with the update that passed it, whether a checkpoint was due or not.
        bool const stageDone = options.oneCurriculumStage && curriculum && curriculum->Stage() != initialCurriculumStage;
        // Published with the generation: a stop, now or during them, leaves them to the next run.
        std::vector<std::string> const due = DueCampaigns(setup.suites, updates, last);
        bool const campaigns = !stop && !due.empty();
        bool const snapshotDue = competition && competition->Due(updates);
        if (snapshotDue) competition->Snapshot(updates, snapshot);
        // Read at every update, saved or not: the generation a later failed update publishes.
        boundary = ReadBoundary(environments, ledger.Weights(), curriculum ? &*curriculum : nullptr,
            pausedCurriculum ? &*pausedCurriculum : nullptr);
        if (snapshotDue || updates % saveEvery == 0 || last || stageDone || stop || campaigns)
        {
            if (stop) stopGate.Saving();
            PublishBoundary(*trainee, project, boundary, due);
            if (competition) competition->Prune();
            published = updates;
            if (merged && !last && !stageDone && !stop) merged->Saved();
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
    // Not a failure: the run ended where it was told to.
    if (options.untilCurriculum && curriculum && !curriculum->Completed())
        std::cout << "The curriculum is not completed: it is at stage " << curriculum->Stage() + 1 << "/"
                  << curriculum->Stages() << " '" << curriculum->StageName() << "'.\n";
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
    AnnounceLiveView(setup);
    StepSignals signals(setup.environment->Info(), setup.task);
    ProcessControl playing(control);
    double returnSum = 0.0;
    std::size_t played = 0;
    while (played < episodes)
    {
        playing.Check();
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
            PlayEpisode(environment, *actor, signals, observers, Pace{options.realtime, options.stepSeconds}, playing);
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
    if (!options.reportFile.empty()) return fs::absolute(options.reportFile);
    fs::path const report = eval::EvaluationReportPath(setup.project.Checkpoints(), suite);
    if (!options.opponent.empty()) return report.parent_path() / ("match_" + suite + ".json");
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

/** @brief What the names of a StagedRecording start with. */
constexpr char StagedRecordingPrefix[] = ".stage-";

/** @brief What a program locks (runtime::WriterLock) while it records the evaluation of `suite` or writes its report. */
fs::path LockedReport(schema::Project const& project, std::string const& suite)
{
    return project.Checkpoints() / ".evaluation" / suite / "report";
}

/**
 * @brief The replay of a campaign and its X-ray while they are recorded: beside the former ones, under names of their own.
 * @details A recording that does not reach its end (a stop, a failure) removes them, and leaves the former ones whole.
 * What a killed one leaves goes with the next evaluation (RemoveAbandonedRecordings).
 */
class StagedRecording final
{
public:
    /** @param replay Where a complete recording goes. */
    explicit StagedRecording(fs::path replay)
        : published_(std::move(replay)), staged_(published_.parent_path() / StagedRecordingPrefix)
    {
        staged_ += published_.filename();
    }
    StagedRecording(StagedRecording const&) = delete;
    StagedRecording& operator=(StagedRecording const&) = delete;
    ~StagedRecording()
    {
        std::error_code ignored;
        fs::remove(staged_, ignored);
        fs::remove(view::XrayPathFor(staged_), ignored);
    }

    /** @brief The replay to write; the X-ray goes beside it (view::XrayPathFor). */
    fs::path const& Replay() const noexcept { return staged_; }

    /**
     * @brief Puts the complete recording in place of the former one. Its files must be closed: Windows renames no open file.
     * @throws std::filesystem::filesystem_error when a former file stays held, on Windows, by a program that reads it.
     */
    void Publish() const
    {
        // The former X-ray goes first: it describes other frames than the new replay.
        fs::path const xray = view::XrayPathFor(published_);
        std::error_code const held = artifacts::RetryWhileHeld(
            [&xray] {
                std::error_code failure;
                fs::remove(xray, failure);
                return failure;
            },
            &artifacts::HeldForAMoment);
        if (held) throw fs::filesystem_error("cannot replace the X-ray", xray, held);
        artifacts::RenameWhileHeld(staged_, published_);
        if (fs::exists(view::XrayPathFor(staged_))) artifacts::RenameWhileHeld(view::XrayPathFor(staged_), xray);
    }

private:
    fs::path published_;
    fs::path staged_;
};

/**
 * @brief Removes what killed programs left of their recordings (StagedRecording) in the checkpoints of the project.
 * @details A program that records holds the lock of its suite (LockedReport): the files of one that still runs stay.
 */
void RemoveAbandonedRecordings(schema::Project const& project)
{
    try
    {
        // .stage-evaluation_SUITE.ppkr, and the other names of ReportPath: the suite follows the first '_'.
        std::map<std::string, std::vector<fs::path>> left;
        for (fs::directory_entry const& entry : fs::directory_iterator(project.Checkpoints()))
        {
            std::string const name = entry.path().stem().u8string();
            std::size_t const kind = name.find('_');
            if (name.rfind(StagedRecordingPrefix, 0) == 0 && kind != std::string::npos && entry.is_regular_file())
                left[name.substr(kind + 1)].push_back(entry.path());
        }
        for (auto const& [suite, files] : left)
        {
            try
            {
                runtime::WriterLock const nobodyRecords({LockedReport(project, suite)});
                std::error_code ignored;
                for (fs::path const& file : files) fs::remove(file, ignored);
            }
            catch (runtime::WriterLockHeld const&)
            {
            }
        }
    }
    catch (std::exception const&)
    {
        // They only take space: a folder that cannot be read stops no evaluation.
    }
}

/**
 * @brief The recorder of a campaign's world frames at `file`, when eval was asked for one (--replay).
 * @throws UsageError when the task has no world section: there is nothing to record.
 */
std::unique_ptr<view::ReplayWriter> OpenReplay(RunSetup const& setup, fs::path const& file)
{
    if (!setup.task.world)
        throw UsageError("--replay records the world groups of task.json, and this task declares none (\"world\")");
    return OpenReplayAt(setup, file);
}

/** @brief The decision X-ray of one replay: the shadow of the played policy and the file it fills. */
struct XrayRecording final
{
    std::unique_ptr<view::XrayWriter> file;
    std::unique_ptr<tools::XrayProbe> probe;

    /** @brief The probe PlayCampaign records with; null when there is no X-ray. */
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
    fs::path const opponentFile = setup.project.root / options.opponent;
    std::string const opponentDigest = options.opponent.empty() ? std::string() : artifacts::Sha256OfFile(opponentFile);
    auto const openOpponent = [&] {
        std::unique_ptr<tools::Opponent> opened;
        if (options.opponent.empty()) return opened;
        opened = std::make_unique<tools::Opponent>(*setup.environment, setup.network, setup.project.root);
        opened->Load(opponentFile, opponentDigest);
        return opened;
    };
    std::unique_ptr<tools::Opponent> const opponent = openOpponent();
    RemoveAbandonedRecordings(setup.project);
    // Caught so that a stop also removes the unfinished replay, and the copy of the project that was sent.
    std::optional<tools::StopSignals> stopSignals;
    if (options.replay || options.computers) stopSignals.emplace(EvaluationStopNotice);
    std::unique_ptr<CampaignHelpers> helpers;
#if PPOSTUDIO_DISTRIBUTED
    if (options.computers)
    {
        helpers = std::make_unique<EvaluationComputers>(setup.project.root,
            distributed::ProgressListener{[](std::string const& line) { std::cout << line << std::endl; },
                [control] { return tools::StopGate<ipc::Worker>(control).Stopping(); }});
    }
#endif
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
        // A second recording must not replace the frames before this one's hashes are published.
        std::optional<runtime::WriterLock> reportLock;
        fs::path const output = LockedReport(setup.project, suite.name);
        if (options.replay) reportLock.emplace(std::vector<fs::path>{output});
        fs::path const replayFile = ReplayPath(ReportPath(setup, options, suite.name));
        // Declared before the writers of its files: they are closed when it removes them.
        std::optional<StagedRecording> recording;
        if (options.replay) recording.emplace(replayFile);
        auto replay = recording ? OpenReplay(setup, recording->Replay()) : nullptr;
        XrayRecording xray = replay ? OpenXray(setup, options.xray, policyFile, recording->Replay()) : XrayRecording{};
        CampaignPlayers players{*actor, observers, opponent.get()};
        players.recording.replay = replay.get();
        players.recording.xray = xray.Probe();
        // The teacher is part of the environment: only the threads of a policy can open it again.
        if (!options.teacher)
            players.another = [&] { return CampaignSeat{OpenActor(setup, selected.file, selected.digest), openOpponent()}; };
        Campaign const campaign{setup, suite, selected.state, selected.weights, stage};
        std::string const alone = WhyOneThread(campaign, players);
        if (!helpers && options.threads.value_or(1) > 1 && !alone.empty())
            std::cout << "One thread plays the suite '" << suite.name << "': " << alone << "." << std::endl;
        ProcessControl playing(control);
        CampaignResult played = PlayWith(helpers.get(), campaign, {selected.file, selected.digest, opponentFile, opponentDigest},
            players, options.threads.value_or(0), playing);
        auto& report = played.report;
        context["effective_environment_state"] = played.context.environmentState;
        context["reward_weights"] = played.context.rewardWeights;
        if (opponent)
            context["opponent"] = {{"sha256", opponent->Digest()}, {"wins", played.matches.wins},
                {"draws", played.matches.draws}, {"losses", played.matches.losses}};
        if (replay)
        {
            std::cout << "Replay of " << replay->Frames() << " frames: " << replayFile.string() << '\n';
            replay.reset();
        }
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
        if (!reportLock && options.reportFile.empty()) reportLock.emplace(std::vector<fs::path>{output});
        std::string const text = result.dump(2) + "\n";
        artifacts::WriteFileAtomically(
            file, [&](std::ostream& out) { out << text; }, artifacts::AtomicWriteOptions{}, "evaluation report");
        if (recording)
        {
            xray = {};
            recording->Publish();
            editor::SaveEvaluationReplaySource(file, selected.digest);
        }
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
    if (!options.rewardWeights.empty()) requestedWeights = RequestedWeights(setup, LibraryWeights(setup, environment), options.rewardWeights);
    // The rewards of the file are counted with them.
    std::vector<double> const weights = EffectiveWeights(environment, setup.task.rewards.size(), requestedWeights);
    runtime::ObserverSet observers(setup.task, {}, 1, setup.settings.seed);
    StepSignals signals(setup.environment->Info(), setup.task);
    demonstrations::Recorder recorder(setup.task);
    std::uint64_t const episodes = options.episodes.value_or(DefaultDemonstrationEpisodes);
    ProcessControl playing(control);
    double returns = 0.0;
    for (std::uint64_t episode = 0; episode < episodes; ++episode)
    {
        signals.Reset(environment);
        EpisodeRecording recording;
        recording.decisions = &recorder;
        returns += PlayEpisode(environment, *actor, signals, observers, Pace{}, playing, recording).episodeReturn;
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
        if (!options.rewardWeights.empty()) requested = RequestedWeights(setup, LibraryWeights(setup, environment), options.rewardWeights);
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
        ProcessControl playing(control);
        // One thread: the recording follows the episodes.
        report = PlayCampaign({setup, suite, context.state, context.weights, {}},
            {*actor, observers, nullptr, {replay.get(), recordedEpisodes, xray.Probe()}, {}}, 1, playing).report;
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
    artifacts::RetargetArtifact(source, target, contract);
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

/**
 * @brief A project copied as sweep and tune copy it (tools::CopyProject: without its
 *        checkpoints, hidden folders and build trees) into a folder of its own, removed at the
 *        end, also when the bench is stopped by a signal (it then ends at an update boundary).
 */
class ProjectCopy final
{
public:
    /** @param notes Told what is not copied. */
    explicit ProjectCopy(fs::path const& project, std::ostream& notes = std::cout)
    {
        if (!fs::is_directory(project)) throw std::runtime_error("no project folder at " + project.string());
        // The runs of the project stay where they are: the bench starts from nothing.
        tools::PackedProject const copy = tools::CopyProject(project, folder_.Path() / "project");
        notes << copy.notes << std::flush;
        project_ = copy.loaded.root;
    }
    ProjectCopy(ProjectCopy const&) = delete;
    ProjectCopy& operator=(ProjectCopy const&) = delete;

    /** @brief The copied project, in the folder this removes. */
    fs::path const& Project() const noexcept { return project_; }

private:
    tools::TemporaryFolder folder_{"bench"};
    fs::path project_;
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

/** @brief The seed of a fresh training run that does not draw its own. */
std::uint64_t BenchSeed(RunSetup const& setup) { return setup.profile ? setup.profile->trainingSeed : setup.settings.seed + 1; }

/** @brief The stage a new training of this project starts with; nothing without a curriculum. */
std::optional<StageToPlay> FirstStage(RunSetup const& setup, Options const& options)
{
    if (!setup.project.RunsCommonCurriculum()) return std::nullopt;
    runtime::CurriculumEngine const curriculum(
        SelectedCurriculumPlan(runtime::LoadOrchestrationPlan(setup.project.root / setup.project.externalCurriculum), options));
    return StageToPlay{curriculum.ActiveStageName(), curriculum.StagePayload()};
}

#if PPOSTUDIO_DISTRIBUTED
/** @brief A new learner of `setup`, on the threads asked for. */
std::unique_ptr<Trainee> MeasuredTrainee(RunSetup const& setup, Options const& options)
{
    std::unique_ptr<Trainee> trainee = CreateTrainee(setup);
    RequireEnvironments(setup, *trainee);
    RequireCollectionApart(setup);
    (void)GiveUpdateThreads(*trainee, options);
    return trainee;
}

/** @brief bench --computers: the same training by one computer, then by one more each time. */
int BenchShared(RunSetup const& setup, Options const& options)
{
    if (std::string const reason = WhyNotShared(setup); !reason.empty()) throw UsageError("--computers: " + reason + ".");
    std::unique_ptr<Trainee> const trainee = MeasuredTrainee(setup, options);
    tools::BenchComputers({setup, *trainee, BenchSeed(setup), FirstStage(setup, options), CollectionThreads(setup, options)},
        options.updates.value_or(DefaultBenchUpdates), options.json,
        {[](std::string const& line) { std::cout << line << std::endl; }, &tools::StopSignals::Requested});
    return 0;
}

/** @brief computers estimate: what the other computers would bring to a training of this project, measured on a copy. */
int Estimate(Options options)
{
    tools::RequireBuilt(schema::LoadProject(options.project));
    tools::StopSignals const stopSignals("Stopping the estimate (Ctrl+C again to kill)...\n");
    tools::ComputersEstimate estimate;
    try
    {
        // With --json, only the answer goes to the standard output.
        std::ostream& notes = options.answerJson ? std::cerr : std::cout;
        ProjectCopy const copy(options.project, notes);
        options.project = copy.Project();
        auto setup = std::make_unique<RunSetup const>(Prepare(options));
        estimate.refused = WhyNotShared(*setup, true);
        if (estimate.refused.empty())
        {
            bool const lacksKey = !setup->plan.randomPerEnvironment;
            if (lacksKey)
            {
                tools::AddRandomKey(setup->project);
                setup = std::make_unique<RunSetup const>(Prepare(options));
            }
            std::unique_ptr<Trainee> const trainee = MeasuredTrainee(*setup, options);
            estimate = tools::EstimateComputers({*setup, *trainee, BenchSeed(*setup), FirstStage(*setup, options), CollectionThreads(*setup, options)},
                {[&notes](std::string const& line) { notes << line << std::endl; }, &tools::StopSignals::Requested});
            estimate.needsRandomKey = lacksKey;
        }
        else estimate.sentence = estimate.refused;
    }
    catch (RunStopped const&)
    {
        std::cerr << "Estimate stopped on request." << std::endl;
        return 1;
    }
    if (options.answerJson) std::cout << tools::EstimateJson(estimate) << std::endl;
    else
    {
        std::cout << estimate.sentence << std::endl;
        if (estimate.needsRandomKey)
            std::cout << "To share its training, add \"random\": \"per_environment\" at the top of its training settings." << std::endl;
    }
    return 0;
}
#endif

/** @brief What the updates of a bench took, one value for each. */
struct BenchUpdates final
{
    std::vector<double> decide, environment, record, collection, update, stepsPerSecond, rowsPerSecond;
    /** @brief Of the last update. */
    std::uint64_t steps = 0;
    std::uint64_t rows = 0;

    void Add(CollectionTimes const& times, std::uint64_t learnedRows)
    {
        auto const seconds = [](std::chrono::steady_clock::duration duration) { return std::chrono::duration<double>(duration).count(); };
        steps = times.environmentSteps;
        rows = learnedRows;
        decide.push_back(seconds(times.decide));
        environment.push_back(seconds(times.environment));
        record.push_back(seconds(times.record));
        collection.push_back(seconds(times.collection));
        update.push_back(seconds(times.update));
        stepsPerSecond.push_back(collection.back() > 0.0 ? static_cast<double>(steps) / collection.back() : 0.0);
        rowsPerSecond.push_back(update.back() > 0.0 ? static_cast<double>(rows) / update.back() : 0.0);
    }
};

/** @brief bench: new environments that step with their learner, as those of a training without "random". */
class BenchSteps final
{
public:
    BenchSteps(RunSetup const& setup, Trainee& trainee, Options const& options)
        : trainee_(trainee), team_(setup.environment->Info().agentCapacity > 1),
          environments_(setup, BenchSeed(setup), setup.environments, CollectionThreads(setup, options), options.threads.value_or(0) == 0),
          observers_(setup.task, {}, setup.environment->Info().agentCapacity, setup.settings.seed)
    {
        environments_.SetLearning(true);
        environments_.ForgetTrainingStates();
        if (std::optional<StageToPlay> const stage = FirstStage(setup, options)) environments_.ApplyStage(stage->name, stage->payload);
    }

    TrainingEnvironments const& Environments() const noexcept { return environments_; }
    /** @brief Some states of the collection: what the inference is timed on. */
    std::vector<BenchState> const& States() const noexcept { return states_; }

    /** @brief One step of every environment, recorded by the learner. */
    void Step(CollectionTimes& times)
    {
        using Clock = std::chrono::steady_clock;
        environments_.ResetEnded();
        if (states_.size() < BenchKeptStates && steps_ % 7 == 0)
        {
            StepSignals const& signals = environments_.At(steps_ % environments_.Count()).signals;
            states_.push_back({signals.current, signals.currentAvailable});
        }
        auto const decideStarted = Clock::now();
        trainee_.Decide(environments_);
        auto const stepStarted = Clock::now();
        environments_.Step(observers_, environments_.Count());
        for (std::size_t index = 0; index < environments_.Count(); ++index)
        {
            StepSignals const& signals = environments_.At(index).signals;
            agentSteps_ += static_cast<std::uint64_t>(
                std::count(signals.currentAvailable.begin(), signals.currentAvailable.end(), std::uint8_t{1}));
        }
        environments_.ShapeRewards();
        auto const recordStarted = Clock::now();
        trainee_.Record(environments_);
        auto const recorded = Clock::now();
        times.decide += stepStarted - decideStarted;
        times.environment += recordStarted - stepStarted;
        // A team learner updates inside the record of the step that fills its rollout.
        (team_ && trainee_.Ready() ? times.update : times.record) += recorded - recordStarted;
        times.environmentSteps += environments_.Count();
        ++steps_;
        for (std::size_t index = 0; index < environments_.Count(); ++index)
        {
            TrainedEnvironment& entry = environments_.At(index);
            if (!entry.needsReset) entry.signals.Advance();
        }
    }

    TimedUpdate Update()
    {
        TimedUpdate update;
        agentSteps_ = 0;
        while (!trainee_.Ready()) Step(update.times);
        update.times.collection = update.times.decide + update.times.environment + update.times.record;
        auto const started = std::chrono::steady_clock::now();
        update.statistics = trainee_.Update();
        update.times.update += std::chrono::steady_clock::now() - started;
        // An algorithm that does not count its rows learns from every step of an agent.
        if (update.statistics.learnableRows == 0) update.statistics.learnableRows = agentSteps_;
        return update;
    }

    /** @brief Steps until there are enough states, for a bench that timed other environments; the rollout in progress is of no use then. */
    void KeepStates()
    {
        trainee_.RestartEpisode();
        CollectionTimes ignored;
        while (states_.size() < BenchKeptStates && !trainee_.Ready()) Step(ignored);
    }

private:
    Trainee& trainee_;
    bool team_;
    TrainingEnvironments environments_;
    runtime::ObserverSet observers_;
    std::vector<BenchState> states_;
    std::uint64_t steps_ = 0;
    std::uint64_t agentSteps_ = 0;
};

/**
 * @brief bench: a fixed measure of the project's speed (collection, update, inference).
 * @details A new learner with the seed of training.json collects and updates `--updates`
 * times as train does (with its learner or apart from it, on the same threads, the curriculum's first stage when the project
 * runs one; an algorithm that fills a replay memory first does so before, untimed), without observers, journal, evaluation nor save; then the policy it reached is
 * saved once and timed through the network library's policy, as play calls it. `setup` is a
 * copy of the project (ProjectCopy): nothing is written into the project itself. Every
 * figure is the median over the updates, so that one slow update (another program on the
 * machine) does not move it.
 */
int Bench(RunSetup const& setup, Options const& options, fs::path const& source)
{
    schema::Project const& project = setup.project;
    if (setup.plan.Imitates())
        throw UsageError("bench times the steps of a training, and imitation makes none: it learns from files");
    std::uint64_t const updates = options.updates.value_or(DefaultBenchUpdates);
    std::unique_ptr<Trainee> const trainee = CreateTrainee(setup);
    RequireEnvironments(setup, *trainee);
    if (setup.plan.randomPerEnvironment) RequireCollectionApart(setup);
    std::size_t const updateThreads = GiveUpdateThreads(*trainee, options);
    std::size_t const agents = setup.environment->Info().agentCapacity;
    bool const team = agents > 1;
    std::cout << "Benchmark of '" << setup.task.name << "' (" << source.string() << "): " << updates
              << " updates, " << setup.environments << (setup.environments == 1 ? " environment" : " environments")
              << ", nothing is written into the project.\n";
    // With a generator per environment, train plays the rollouts apart from the learner: so does this.
    MeasuredProject const measured{setup, *trainee, BenchSeed(setup), FirstStage(setup, options), CollectionThreads(setup, options)};
    std::unique_ptr<tools::MeasuredTraining> apart;
    std::unique_ptr<BenchSteps> stepped;
    if (setup.plan.randomPerEnvironment)
    {
        apart = std::make_unique<tools::MeasuredTraining>(measured, nullptr, &tools::StopSignals::Requested);
        AnnounceApart(setup.environments, apart->Threads());
    }
    else
    {
        stepped = std::make_unique<BenchSteps>(setup, *trainee, options);
        AnnounceCollection(setup, stepped->Environments());
    }

    BenchUpdates measures;
    // An update that waits for the replay memory computes nothing: its speed would say nothing.
    std::uint64_t const filling = FillingUpdates(setup, false);
    if (filling != 0) std::cout << "First, untimed: " << filling << " updates that fill the replay memory.\n";
    for (std::uint64_t made = 0; made < filling + updates; ++made)
    {
        // Ctrl+C ends the bench here; main removes its copy of the project.
        if (tools::StopSignals::Requested()) throw RunStopped{};
        TimedUpdate const update = apart ? apart->Update() : stepped->Update();
        if (made >= filling) measures.Add(update.times, team ? update.statistics.learnableRows : update.times.environmentSteps);
    }
    std::size_t const threads = apart ? apart->Threads() : stepped->Environments().Threads();

    // Inference: the policy the bench reached, through the network library's policy as play opens it.
    fs::path const policyFile = project.root / "bench-policy.ppokit";
    trainee->Save({}, policyFile);
    if (apart)
    {
        apart.reset();
        stepped = std::make_unique<BenchSteps>(setup, *trainee, options);
        stepped->KeepStates();
    }
    std::vector<BenchState> const& states = stepped->States();
    std::unique_ptr<Actor> actor;
    if (team) actor = std::make_unique<TeamActor>(setup.network, project.root, policyFile);
    else actor = std::make_unique<SingleActor>(setup.network, project.root, policyFile);
    StepSignals signals(setup.environment->Info(), setup.task);
    std::vector<std::uint8_t> one(agents, 0);
    one[0] = 1;
    BenchLatency const single = TimeDecisions(*actor, signals, states, one);
    std::optional<BenchLatency> whole;
    if (team) whole = TimeDecisions(*actor, signals, states, std::vector<std::uint8_t>(agents, 1));

    double const collectionMedian = Median(measures.collection);
    auto const share = [collectionMedian](double part) { return collectionMedian > 0.0 ? 100.0 * part / collectionMedian : 0.0; };
    std::ostringstream table;
    table << std::fixed;
    table << "  collection   " << std::setprecision(0) << Median(measures.stepsPerSecond) << " environment steps/s  ("
          << std::setprecision(4) << collectionMedian << " s for " << measures.steps << " steps)\n"
          << "    decide       " << std::setprecision(4) << Median(measures.decide) << " s  " << std::setprecision(1)
          << share(Median(measures.decide)) << " %\n"
          << "    environment  " << std::setprecision(4) << Median(measures.environment) << " s  " << std::setprecision(1)
          << share(Median(measures.environment)) << " %\n"
          << "    record       " << std::setprecision(4) << Median(measures.record) << " s  " << std::setprecision(1)
          << share(Median(measures.record)) << " %\n"
          << "  update       " << std::setprecision(4) << Median(measures.update) << " s/update  " << std::setprecision(0)
          << Median(measures.rowsPerSecond) << " rows/s  (" << measures.rows << " rows)\n"
          << "  inference    1 agent: median " << std::setprecision(2) << single.median << " us, p99 " << single.p99
          << " us";
    if (whole)
        table << "; " << whole->agents << " agents: median " << whole->median << " us, p99 " << whole->p99 << " us";
    table << "  (" << BenchInferenceCalls << " calls)\n";
    std::cout << table.str() << "Medians over " << updates << (updates == 1 ? " update" : " updates")
              << "; collection on " << threads << (threads == 1 ? " thread" : " threads")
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
        document["environments"] = setup.environments;
        document["agents"] = agents;
        document["threads"] = Json{{"requested", options.threads.value_or(0) == 0 ? Json("auto") : Json(*options.threads)},
            {"collection", threads}, {"update", updateThreads},
            {"processors", std::max(1U, std::thread::hardware_concurrency())}};
        document["collection"] = Json{{"steps", measures.steps}, {"steps_per_second", Median(measures.stepsPerSecond)},
            {"seconds", collectionMedian}, {"decide_seconds", Median(measures.decide)},
            {"environment_seconds", Median(measures.environment)}, {"record_seconds", Median(measures.record)}};
        document["update"] = Json{{"rows", measures.rows}, {"seconds", Median(measures.update)},
            {"minimum_seconds", *std::min_element(measures.update.begin(), measures.update.end())},
            {"maximum_seconds", *std::max_element(measures.update.begin(), measures.update.end())},
            {"rows_per_second", Median(measures.rowsPerSecond)}};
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
#if PPOSTUDIO_DISTRIBUTED
        std::string estimate = EstimateName;
        if (first == "computers" && argc > 2 && argv[2] == std::string_view("estimate"))
        {
            // Its options are those of a command that opens a project.
            argv[2] = estimate.data();
            --argc;
            ++argv;
        }
        else if (first == "computers") return tools::RunComputers(argc, argv);
        if (first == "serve-trial") return tools::ServeTrials(argc, argv);
#endif
        Options options = ParseOptions(argc, argv);
#if PPOSTUDIO_DISTRIBUTED
        if (options.command == EstimateName) return Estimate(options);
#endif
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
            options.project = copy.Project();
            RunSetup const setup = Prepare(options);
            try
            {
#if PPOSTUDIO_DISTRIBUTED
                if (options.computers) return BenchShared(setup, options);
#endif
                return Bench(setup, options, source);
            }
            catch (RunStopped const&)
            {
                std::cout << "Bench stopped on request; its copy of the project is removed." << std::endl;
                return 0;
            }
        }
#if PPOSTUDIO_DISTRIBUTED
        if (options.command == "serve-episodes")
        {
            // First of all: what is printed from here on is no message.
            distributed::ProgramMessages messages;
            return ServeEpisodes(Prepare(options), options.threads.value_or(1), messages);
        }
        if (options.command == "serve-collection")
        {
            distributed::ProgramMessages messages;
            return ServeCollection(Prepare(options), options.threads.value_or(1), messages);
        }
#endif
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
            // With --replay or --computers a signal is caught, to remove what is of no use: 0 would say that the suite passed.
            if (options.command == "eval" && StopSignals::Last() != 0) EndAsSignal(StopSignals::Last());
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
