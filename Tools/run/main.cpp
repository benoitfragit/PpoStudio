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
 * This file chooses the command, and answers its errors and its stops with an exit code. Each command is in its
 * own file (train_command.cpp, play_command.cpp, eval_command.cpp, ...); what follows holds for all of them.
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
#include "bench_command.hpp"
#include "bench_project.hpp"
#include "demonstrate_command.hpp"
#include "eval_command.hpp"
#include "improve_command.hpp"
#include "play_command.hpp"
#include "play_control.hpp"
#include "ppokit_run_tools.hpp"
#include "project_setup.hpp"
#include "run_options.hpp"
#include "run_setup.hpp"
#include "stop_request.hpp"
#include "timeline_command.hpp"
#include "train_command.hpp"
#include "transfer_command.hpp"
#include "ppokit/environment/python_game.hpp"
#include "ppokit/ipc/control.hpp"
#include "ppokit/schema/project.hpp"

#if PPOSTUDIO_DISTRIBUTED
#include "campaign_server.hpp"
#include "collection_server.hpp"
#include "computers_command.hpp"
#include "estimate_command.hpp"
#include "ppokit/distributed/program_messages.hpp"
#include "trial_server.hpp"
#endif

#include <algorithm>
#include <exception>
#include <filesystem>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <string_view>

namespace fs = std::filesystem;
using namespace ppokit;
using namespace ppokit::tools;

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
            std::ostream& stream = argc > 1 ? std::cout : std::cerr;
            PrintUsage(stream);
            tools::PrintToolUsage(stream);
#if PPOSTUDIO_DISTRIBUTED
            tools::PrintComputersUsage(stream);
#endif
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
    catch (std::exception const& error)
    {
        if (control) control->Fail(error.what());
        std::cerr << "ppokit-run: " << error.what() << '\n';
        return 1;
    }
}
