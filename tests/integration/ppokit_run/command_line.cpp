// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The command line of `ppokit-run`: options, refusals, contracts, what a user reads.
 */
#include "integration/ppokit_run/support.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <future>
#include <string>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "ppokit/artifacts/artifact.hpp"
#include "ppokit/artifacts/sha256.hpp"
#include "ppokit/editor/program_failure.hpp"

#if !defined(_WIN32)
#include <sys/stat.h>
#endif

namespace run_tests {

void CliNumbersAreStrict()
{
    for (std::string const value : {"0.1junk", "nan", "inf", " 0.1"})
    {
        Outcome const outcome = Run("play --project missing --step-seconds \"" + value + "\"");
        Check(outcome.code == 2 && Contains(outcome.output, "--step-seconds requires one finite number"),
            "malformed --step-seconds is a usage error with complete consumption: " + value + " / " + outcome.output);
    }
}

/**
 * @brief Every flag without a value is accepted as the last argument: the run gets past the
 *        command line (a missing project is then an error of the run, exit 1, not a usage error).
 */
void FlagsWithoutValueEndTheCommandLine()
{
    std::vector<std::string> const lines{"train --project missing --fresh", "train --project missing --resume",
        "train --project missing --until-curriculum", "train --project missing --curriculum-stage s --one-curriculum-stage",
        "train --project missing --no-curriculum", "train --project missing --curriculum-hostile-zones",
        "train --project missing --curriculum-no-hostile-zones", "play --project missing --realtime",
        "play --project missing --best", "eval --project missing --replay", "eval --project missing --replay --xray",
        "timeline --project missing --xray"};
    for (std::string const& line : lines)
    {
        Outcome const outcome = Run(line);
        Check(outcome.code == 1 && !Contains(outcome.output, "missing value"),
            "a flag without value is accepted in last position: " + line + " / " + outcome.output);
    }
}

/** @brief A command refuses an option it does not read, naming the commands that do, before anything runs. */
void OptionsBelongToTheirCommands()
{
    std::vector<std::pair<std::string, std::string>> const refused{
        {"eval --episodes 500", "--episodes applies only to play, timeline and demonstrate"},
        {"eval --realtime", "--realtime applies only to play"},
        {"eval --step-seconds 0.1", "--step-seconds applies only to play"},
        {"eval --updates 5", "--updates applies only to train and bench"},
        {"play --max-seconds 5", "--max-seconds applies only to train"},
        {"play --save-every 5", "--save-every applies only to train"},
        {"play --evaluate-every 5", "--evaluate-every applies only to train"},
        {"play --until-passed s", "--until-passed applies only to train"},
        {"train --suite s", "--suite applies only to eval, play and timeline"},
        {"train --episodes 5", "--episodes applies only to play, timeline and demonstrate"},
        {"train --realtime", "--realtime applies only to play"},
        {"timeline --curriculum-stage no_such_stage", "--curriculum-stage applies only to train, eval and play"},
        {"timeline --best", "--best applies only to eval, play, demonstrate and improve"},
        {"bench --suite s", "--suite applies only to eval, play and timeline"},
        {"bench --curriculum-stage s", "--curriculum-stage applies only to train, eval and play"},
        {"transfer --from f --updates 5", "--updates applies only to train and bench"},
        {"transfer --from f --suite s", "--suite applies only to eval, play and timeline"},
        {"train --from f", "--from applies only to transfer"}, {"transfer", "transfer takes --from FILE"},
        {"train --no-curriculum --curriculum-stage s", "--no-curriculum cannot be combined with curriculum selection"},
        {"train --no-curriculum --curriculum-threshold 0.5", "--no-curriculum cannot be combined with curriculum selection"},
        {"train --no-curriculum --curriculum-no-hostile-zones", "--no-curriculum cannot be combined with curriculum selection"},
        {"train --no-curriculum --curriculum-objective-layout l", "--no-curriculum cannot be combined with curriculum selection"}};
    for (auto const& [line, reason] : refused)
    {
        Outcome const outcome = Run(line + " --project missing");
        Check(outcome.code == 2 && Contains(outcome.output, reason), "refused: " + line + " / " + outcome.output);
    }
    // What the Studio, the project files and the scripts of the projects pass gets past the command line.
    std::vector<std::string> const accepted{"train --until-curriculum --curriculum-last-stage s --max-seconds 5",
        "train --resume --curriculum-stage s", "train --updates 5 --until-passed s --evaluate-every 5 --max-seconds 5 --fresh",
        "train --until-update 5 --threads auto --history-every 5 --history-keep 4 --probe-every 5 --save-every 5",
        "train --no-curriculum --reward-weights w.json", "train --curriculum c.json --curriculum-threshold 0.5",
        "train --restart-curriculum --curriculum-objective-layout l", "eval --best --suite s",
        "eval --policy p --curriculum-stage s --environment-state e", "eval --model LATEST --suite s --replay --xray", "eval --suite s --threads 4", "eval --threads auto",
        "play --episodes 1000000 --realtime --step-seconds 0.2 --model LATEST --suite s", "play --best --suite s",
        "timeline --suite s --episodes 3 --xray", "bench --updates 1 --threads 1 --json b.json", "transfer --from f"};
    for (std::string const& line : accepted)
    {
        Outcome const outcome = Run(line + " --project missing");
        Check(outcome.code == 1, "accepted: " + line + " / " + outcome.output);
    }
}

/**
 * @brief A project made by ppokit-new and not built yet: every command says so in plain words,
 *        with the three lines to copy (those ppokit-new printed), before anything about
 *        network.json; the commands that work on a copy name the project, not their copy.
 */
void NotBuiltYet(fs::path const& root)
{
    fs::path const reach(PPOKIT_REACH_DIR);
    fs::path const folder = root / "my_game";
    fs::create_directories(folder);
    for (char const* file : {"task.json", "training.json"})
    {
        fs::copy_file(reach / file, folder / file, fs::copy_options::overwrite_existing);
    }
    // As the pong, team and memory templates: network.json names a Visualiseur the build makes.
    Json network = ReadJson(reach / "network.json");
    network["components"] = Json::array({"my_game_visualiser"});
    WriteJson(folder / "network.json", network);
    Json project;
    project["schema"] = "ppokit.project/1";
    project["name"] = "my_game";
    project["libraries"] = {{"environment", "my_game_environment"}, {"network", PPOKIT_REACH_NETWORK}};
    project["program"] = {{"executable", "ppokit-run"}, {"train", {"train", "--project", "{project}"}},
        {"evaluate", {"eval", "--project", "{project}"}}, {"inference", {"play", "--project", "{project}"}}};
    WriteJson(folder / "project.json", project);
    std::string const at = " --project \"" + folder.string() + "\"";
    // The three lines, as ppokit-new prints them: the folder between quotes, whatever its name holds.
    std::string const enter = "\nBuild it:\n  cd \"" + folder.string() + "\"\n  cmake -S . -B build -DCMAKE_BUILD_TYPE=Release "
                              "-DCMAKE_PREFIX_PATH=\"";
    std::string const build = "\"\n  cmake --build build --config Release\n";
    fs::path const spec = root / "not-built-sweep.json";
    WriteSuite(folder, "smoke", ">= 0", 1000, {}, false);
    WriteJson(spec, Json{{"schema", "ppokit.sweep/1"}, {"updates", 1}, {"seeds", {1}}, {"suite", "smoke"},
                        {"rank_by", "mean_return"}, {"settings", Json::array({{{"name", "base"}}})}});
    auto const files = [&root] {
        std::vector<std::string> names;
        for (auto const& entry : fs::recursive_directory_iterator(root)) names.push_back(entry.path().string());
        std::sort(names.begin(), names.end());
        return names;
    };

    std::ofstream(folder / "CMakeLists.txt") << "cmake_minimum_required(VERSION 3.21)\nproject(MyGame LANGUAGES CXX)\n";
    auto const before = files();
    // bench, tune and sweep train copies of the project: the lines are those of the project itself.
    for (std::string const& command : {std::string("train"), std::string("eval"), std::string("play"),
             std::string("bench --updates 1 --threads 1"), std::string("tune --budget-updates 1 --seeds 2 --parallel 1"),
             "sweep --spec \"" + spec.string() + "\""})
    {
        Outcome const alone = Run(command + at);
        std::size_t const entered = alone.output.find("  cd \"");
        Check(alone.code == 1 && Contains(alone.output, "ppokit-run: the project 'my_game' is not built yet")
                && Contains(alone.output, "my_game_environment") && Contains(alone.output, enter)
                && Contains(alone.output, build) && entered != std::string::npos
                && alone.output.find("  cd \"", entered + 1) == std::string::npos
                && !Contains(alone.output, "components[0]") && !Contains(alone.output, "add_subdirectory"),
            command + " of a project that is not built gives the three lines of its own folder: " + alone.output);
    }
    // export loads no environment: it needs the libraries its network names, here a Visualiseur the build makes.
    Json const graph = ReadJson(folder / "network.json");
    Json watched = graph;
    watched["components"] = Json::array({"my_game_visualiser"});
    WriteJson(folder / "network.json", watched);
    Outcome const exported = Run("export" + at + " --output \"" + (root / "not-built.h").string() + "\"");
    Check(exported.code == 1 && Contains(exported.output, "the project 'my_game' is not built yet")
            && Contains(exported.output, enter) && !Contains(exported.output, "components[0]"),
        "export of a project that is not built gives the same lines: " + exported.output);
    WriteJson(folder / "network.json", graph);
    Check(files() == before, "a command refused because the project is not built leaves no copy and no output behind");

    // A CMakeLists.txt of an older ppokit-new declares no project: it is built from the folder above.
    std::ofstream(folder / "CMakeLists.txt") << "add_library(my_game_environment SHARED environment.cpp)\n";
    Outcome const above = Run("train" + at);
    Check(above.code == 1 && Contains(above.output, "the project 'my_game' is not built yet")
            && Contains(above.output, "\nBuild it from the folder above, with a CMakeLists.txt that has "
                                      "add_subdirectory(my_game): see \"Build it once\" in its README.md.\n")
            && !Contains(above.output, "cmake -S . -B build") && !Contains(above.output, "  cd \"")
            && !Contains(above.output, "components[0]"),
        "a project of an older ppokit-new is built from the folder above: " + above.output);

    // Without a CMakeLists.txt nothing says how the library is made: the library that is missing, as before.
    fs::remove(folder / "CMakeLists.txt");
    Outcome const foreign = Run("train" + at);
    Check(foreign.code == 1
            && Contains(foreign.output, "environment library 'my_game_environment' not found in the project folder nor "
                                        "among the libraries of the build")
            && !Contains(foreign.output, "not built yet"),
        "a project without CMakeLists.txt names the missing library: " + foreign.output);
}

/**
 * @brief After the kind of an action changes in task.json (the Studio's Actions page), nothing
 *        runs until the actor has a head of that kind and the environment was rebuilt for it.
 */
void ActionKindChange(fs::path const& root)
{
    fs::path const project = MakeProject(root / "action_kind", 100.0);
    std::string const at = " --project \"" + project.string() + "\"";
    Json task = ReadJson(project / "task.json");
    Json& move = task["actions"]["move"];
    move["head"] = "bernoulli";
    move.erase("bounds");
    move.erase("map");
    WriteJson(project / "task.json", task);
    Outcome const formerHead = Run("train --updates 1 --fresh" + at);
    Check(formerHead.code != 0 && Contains(formerHead.output, "the task has no Gaussian action"),
        "an actor that still has the head of the former kind is refused: " + formerHead.output);

    Json network = ReadJson(project / "network.json");
    network["actor"]["nodes"]["policy"]["type"] = "bernoulli_head";
    WriteJson(project / "network.json", network);
    Outcome const formerEnvironment = Run("train --updates 1 --fresh" + at);
    Check(formerEnvironment.code != 0
            && Contains(formerEnvironment.output, "compiled task contract differs from task.json"),
        "an environment built for the former kind is refused: " + formerEnvironment.output);
    Check(!fs::exists(project / "checkpoints" / "latest.ppokit"), "and nothing was trained or saved");
}

namespace {

/** @brief Sets task.json "contract" of a project (removes it when empty). */
void SetContract(fs::path const& project, std::string const& contract)
{
    Json task = ReadJson(project / "task.json");
    if (contract.empty())
    {
        task.erase("contract");
    }
    else
    {
        task["contract"] = contract;
    }
    WriteJson(project / "task.json", task);
}

} // namespace

/**
 * @brief Checkpoints keep their environment (audit P1-04): the same shapes trained in
 *        another environment are refused, a transfer is explicit, an older checkpoint without
 *        a contract still loads.
 */
void Contracts(fs::path const& root)
{
    fs::path const first = MakeProject(root / "contract_a", 100.0);
    SetContract(first, "plane_a@1");
    Check(Run("train --updates 1 --fresh --project \"" + first.string() + "\"").code == 0, "a project trains");
    Check(ppokit::artifacts::ReadArtifactHeader(first / "checkpoints" / "latest.ppokit").identity.contract
            == "plane_a@1",
        "its checkpoints carry its contract");

    // The same shapes in another environment: its checkpoint copied by mistake is refused.
    fs::path const second = MakeProject(root / "contract_b", 100.0);
    SetContract(second, "plane_b@1");
    fs::create_directories(second / "checkpoints");
    fs::copy_file(first / "checkpoints" / "latest.ppokit", second / "checkpoints" / "latest.ppokit");
    fs::copy_file(first / "checkpoints" / "policy.ppokit", second / "checkpoints" / "policy.ppokit");
    std::string const atSecond = " --project \"" + second.string() + "\"";
    Outcome const resumed = Run("train --updates 1" + atSecond);
    Check(resumed.code != 0 && Contains(resumed.output, "trained in the environment 'plane_a@1'")
            && Contains(resumed.output, "ppokit-run transfer"),
        "train refuses a checkpoint of another environment: " + resumed.output);
    Outcome const played = Run("play --episodes 1" + atSecond);
    Check(played.code != 0 && Contains(played.output, "plane_a@1"), "play refuses it too: " + played.output);

    // An explicit transfer: never over an existing checkpoint, then the project's own.
    Outcome const refused = Run("transfer --from \"" + (first / "checkpoints" / "latest.ppokit").string() + "\"" + atSecond);
    Check(refused.code != 0 && Contains(refused.output, "nothing is overwritten"),
        "transfer never overwrites: " + refused.output);
    fs::remove(second / "checkpoints" / "latest.ppokit");
    fs::remove(second / "checkpoints" / "policy.ppokit");
    Outcome const transferred =
        Run("transfer --from \"" + (first / "checkpoints" / "latest.ppokit").string() + "\"" + atSecond);
    Check(transferred.code == 0 && Contains(transferred.output, "for the environment 'plane_b@1'"),
        "transfer starts the project from the checkpoint of another environment: " + transferred.output);
    Check(!Contains(transferred.output, "starts from zero"), "a transferred training checkpoint is trained on");
    fs::path const actorOnly = MakeProject(root / "contract_actor", 100.0);
    SetContract(actorOnly, "plane_b@1");
    std::string const atActor = " --project \"" + actorOnly.string() + "\"";
    Outcome const policy = Run("transfer --from \"" + (first / "checkpoints" / "policy.ppokit").string() + "\"" + atActor);
    Outcome const next = Run("train --updates 1" + atActor);
    Check(policy.code == 0 && Contains(policy.output, "the next train starts from zero") && next.code == 0
            && !Contains(next.output, "Resuming from") && Contains(next.output, "update 1/1"),
        "a transferred policy file says that train starts from zero, as it does: " + policy.output + next.output);
    Check(CheckpointBody(first / "checkpoints/latest.ppokit") == CheckpointBody(second / "checkpoints/latest.ppokit"),
        "transferring the checkpoint preserves the original payload byte for byte");
    Check(Run("train --updates 1" + atSecond).code == 0
            && ppokit::artifacts::ReadArtifactHeader(second / "checkpoints" / "latest.ppokit").identity.contract
                == "plane_b@1",
        "and the project trains on from it, under its contract");

    // A checkpoint written before contracts existed: nothing tells its environment.
    fs::path const third = MakeProject(root / "contract_none", 100.0);
    Check(Run("train --updates 1 --fresh --project \"" + third.string() + "\"").code == 0, "a task without contract");
    SetContract(third, "plane_c@1");
    Check(Run("train --updates 1 --project \"" + third.string() + "\"").code == 0,
        "a checkpoint without a contract still loads in a project with one");
}

/**
 * @brief The refusals a beginner meets, as the Studio reads them from the last line ppokit-run
 *        signs (editor::ExplainFailure): each one keeps the words the Studio knows it by, with exit code 1.
 */
void RefusalsTheStudioExplains(fs::path const& root)
{
    using ppokit::editor::FailureCause;
    fs::path const project = MakeProject(root / "refusals", 100.0);
    WriteSuite(project, "smoke", ">= 0", 1);
    WriteSuite(project, "extra", ">= 0", 1, {}, false);
    std::string const at = " --project \"" + project.string() + "\"";
    auto const explained = [&](std::string const& command) {
        Outcome const outcome = Run(command + at);
        auto failure = ppokit::editor::ExplainFailure("Run", outcome.code, Lines(outcome.output), project);
        // Whatever the cause, the sentence never repeats the folder of the project.
        Check(outcome.code == 1 && !Contains(failure.text, project.string()), command + " is refused with exit code 1: " + outcome.output);
        return failure;
    };
    for (char const* const command : {"eval", "play", "play --model LATEST", "eval --model LATEST"})
    {
        auto const failure = explained(command);
        Check(failure.cause == FailureCause::NoPolicy && fs::path(failure.detail) == fs::path("checkpoints") / "policy.ppokit",
            std::string(command) + " before any training: no policy, named from the project: " + failure.text);
    }
    auto const anyBest = explained("play --best");
    Check(anyBest.cause == FailureCause::NoBest && anyBest.detail.empty(), "play --best before any BEST: " + anyBest.text);
    auto const suiteBest = explained("eval --model BEST --suite extra");
    Check(suiteBest.cause == FailureCause::NoBest && suiteBest.detail == "extra",
        "eval of a suite without BEST names the suite: " + suiteBest.text);

    // A training promotes the BEST of 'smoke'; 'extra' keeps none of its own: the BEST of the project is evaluated for both.
    Check(Run("train --updates 1" + at).code == 0, "the project of the refusals trains");
    Outcome const mixed = Run("eval --best" + at);
    Check(mixed.code == 0 && Contains(mixed.output, "Model BEST of 'smoke'  ") && !Contains(mixed.output, "no BEST policy yet"),
        "a suite that keeps no BEST is evaluated with the one BEST of the project: " + mixed.output);

    ppokit::ipc::Supervisor supervisor;
    auto owner = std::async(std::launch::async, [&] {
        return Run("train --updates 100000 --max-seconds 15 --control " + supervisor.Endpoint() + at); });
    Check(PollUntil(supervisor, [&] { return supervisor.Connected() && JournaledUpdates(project) >= 2; }),
        "the training that holds the project started");
    Check(explained("train --updates 1").cause == FailureCause::AlreadyTraining, "a second training on the project: already training");
    Check(explained("timeline").cause == FailureCause::AlreadyTraining, "a timeline during a training: already training");
    supervisor.Request(ppokit::ipc::Command::Stop);
    Check(PollUntil(supervisor, [&] { return owner.wait_for(std::chrono::seconds(0)) == std::future_status::ready; })
            && owner.get().code == 0,
        "the training that held the project stops");

    for (char const* const file : {"training.json", "task.json", "eval/smoke.json"})
    {
        std::string const kept = ReadText(project / file);
        std::ofstream(project / file) << "{ \"schema\": ,,, }";
        for (char const* const command : {"train --updates 1", "eval", "play"})
        {
            auto const failure = explained(command);
            Check(failure.cause == FailureCause::UnreadableFile && failure.detail == fs::path(file).filename().string()
                    && Contains(failure.text, "line 1") && !Contains(failure.text, "json.exception"),
                std::string(command) + " with a broken " + file + ": the file and the place: " + failure.text);
        }
        std::ofstream(project / file) << kept;
    }
}

/** @brief An explicit manifest keeps its checkpoints and journal separate from the default run. */
void SeparateManifestRuns(fs::path const& root)
{
    fs::path const project = MakeProject(root / "separate_manifests", 100.0);
    Json alternate = ReadJson(project / "project.json");
    alternate["checkpoints"] = {{"root", "checkpoints/alternate"}};
    fs::path const manifest = project / "project.legacy.json";
    WriteJson(manifest, alternate);
    std::string const atAlternate = " --project \"" + manifest.string() + "\"";
    std::string const atDefault = " --project \"" + project.string() + "\"";
    Outcome const first = Run("train --fresh --updates 1" + atAlternate);
    auto const alternateCheckpoint = project / "checkpoints/alternate/latest.ppokit";
    auto const defaultCheckpoint = project / "checkpoints/latest.ppokit";
    Check(first.code == 0 && fs::exists(alternateCheckpoint)
            && fs::exists(project / "checkpoints/alternate/metrics.jsonl") && !fs::exists(defaultCheckpoint),
        "explicit manifest trains into its own checkpoint root: " + first.output);
    if (first.code != 0 || !fs::exists(alternateCheckpoint)) return;
    Outcome const normal = Run("train --fresh --updates 1" + atDefault);
    Check(normal.code == 0 && fs::exists(defaultCheckpoint), "default project trains independently: " + normal.output);
    if (normal.code != 0 || !fs::exists(defaultCheckpoint)) return;
    auto const defaultDigest = ppokit::artifacts::Sha256OfFile(defaultCheckpoint);
    Outcome const resumed = Run("train --resume --updates 1" + atAlternate);
    Check(resumed.code == 0 && ppokit::artifacts::ReadArtifactHeader(alternateCheckpoint).updates == 2
            && ppokit::artifacts::Sha256OfFile(defaultCheckpoint) == defaultDigest,
        "resuming the explicit manifest leaves the default checkpoint untouched: " + resumed.output);
}

/** @brief The same declared actor is verified by role and by explicit path; LATEST stays independent. */
void ModelRoles(fs::path const& project, std::string const& at)
{
    auto const fixed = project / "packaged.ppokit";
    fs::copy_file(project / "checkpoints/policy.ppokit", fixed);
    auto const digest = ppokit::artifacts::Sha256OfFile(fixed);
    Json const ref = {{"path", "packaged.ppokit"}, {"sha256", digest}, {"suite", "smoke"},
        {"source", {{"commit", std::string(40, 'a')}, {"path", "original"}, {"sha256", digest}, {"update", 4}}}};
    WriteJson(project / "models.json", {{"schema", "ppokit.models/1"}, {"policies", {{"PROD", ref}}}});
    auto const policy = Run("play --model PROD --episodes 1" + at);
    Check(policy.code == 0 && Contains(policy.output, "Model PROD") && Contains(policy.output, digest),
        "selected reference exposes its confirmed digest: " + policy.output);
    Check(Run("train --model PROD --updates 1" + at).code == 2, "train refuses an inference-only reference");
    Check(Run("play --model NONEXISTENT" + at).code == 2, "unknown role fails before inference");
    auto original = ReadJson(project / "project.json");
    auto manifest = original;
    manifest["program"]["inference"].push_back("--model");
    manifest["program"]["inference"].push_back("PROD");
    WriteJson(project / "project.json", manifest);
    auto const bare = Run("play --episodes 1" + at);
    Check(bare.code == 0 && Contains(bare.output, "Model PROD"), "bare CLI follows the declared inference model");
    std::ofstream(fixed, std::ios::app) << "modified";
    Check(Run("play --episodes 1" + at).code == 1, "a bad declared policy cannot silently fall back to LATEST");
    Check(Run("play --model PROD" + at).code == 1 && Run("play --policy packaged.ppokit" + at).code == 1,
        "both ways of naming a modified immutable actor are rejected");
    Check(Run("play --model LATEST --episodes 1" + at).code == 0, "mutable training actor has its own selection");
    fs::remove(project / "models.json");
    WriteJson(project / "project.json", original);
}

namespace {

/** @brief `ppokit-artifact check` of `file`, whole then cut short: it fits, then it is refused. */
void CheckWholeAndCut(fs::path const& file, fs::path const& project, std::string const& kind)
{
    std::string const files = " \"" + (project / "task.json").string() + "\" \"" + (project / "network.json").string() + "\"";
    Outcome const whole = RunProgram(PPOKIT_ARTIFACT, "check \"" + file.string() + "\"" + files);
    Check(whole.code == 0 && Contains(whole.output, "fits task.json and network.json"),
        "artifact: a whole checkpoint fits, " + kind + ": " + whole.output);
    std::string const bytes = ReadText(file);
    fs::path const cut = file.parent_path() / "cut.ppokit";
    std::size_t const header = bytes.find('\n') + 1;
    for (std::size_t const size : {header, header + (bytes.size() - header) / 2, bytes.size() - 40})
    {
        std::ofstream(cut, std::ios::binary) << bytes.substr(0, size);
        Outcome const outcome = RunProgram(PPOKIT_ARTIFACT, "check \"" + cut.string() + "\"" + files);
        Check(outcome.code == 1 && Contains(outcome.output, "cut.ppokit") && !Contains(outcome.output, "fits"),
            "artifact: a checkpoint cut at " + std::to_string(size) + " of " + std::to_string(bytes.size())
                + " bytes is refused, " + kind + ": " + outcome.output);
    }
    fs::remove(cut);
}

} // namespace

/** @brief `ppokit-artifact check` loads what it accepts: policy and training, of one agent and of a team. */
void ArtifactCheckLoadsTheFile(fs::path const& root)
{
    fs::path const reach = MakeProject(root / "artifact-reach", 100.0);
    fs::path const normalized = MakeProject(root / "artifact-normalized", 100.0);
    Json training = ReadJson(normalized / "training.json");
    training["ppo"]["value_normalization"] = "running";
    WriteJson(normalized / "training.json", training);
    fs::path const team = MakeTeamGraphProject(root / "artifact-team", 1);
    for (fs::path const& project : {reach, normalized, team})
    {
        Outcome const trained = Run("train --updates 2 --fresh --project \"" + project.string() + "\"");
        Check(trained.code == 0, "artifact: the project trains: " + trained.output);
        if (trained.code != 0) return;
        for (char const* const kind : {"latest", "policy"})
        {
            CheckWholeAndCut(project / "checkpoints" / (std::string(kind) + ".ppokit"), project,
                project.filename().string() + " " + kind);
        }
    }
    // The networks of another engine: nothing here can load them, and the answer says it.
    fs::path const file = reach / "checkpoints" / "policy.ppokit";
    std::string bytes = ReadText(file);
    std::string const backend = "\"backend\":\"graph\"";
    bytes.replace(bytes.find(backend), backend.size(), "\"backend\":\"other\"");
    std::ofstream(reach / "other.ppokit", std::ios::binary) << bytes;
    Outcome const other = RunProgram(PPOKIT_ARTIFACT, "check \"" + (reach / "other.ppokit").string() + "\" \""
        + (reach / "task.json").string() + "\" \"" + (reach / "network.json").string() + "\"");
    Check(other.code == 0 && Contains(other.output, "Only its header was checked"),
        "artifact: networks it cannot load are said to be checked by their header alone: " + other.output);
}

/** @brief ppokit-run export writes the C header of the trained actor and leaves the project as it was. */
void ExportHeader(fs::path const& root)
{
    fs::path const project = MakeProject(root / "export-source", 100.0);
    std::string const at = " --project \"" + project.string() + "\"";
    fs::path const header = root / "export-out" / "reach_policy.h";
    fs::create_directories(header.parent_path());
    std::string const to = " --output \"" + header.string() + "\"";
    Outcome const untrained = Run("export" + at + to);
    Check(untrained.code == 1 && Contains(untrained.output, "no policy at") && !fs::exists(header),
        "export: a project without policy is refused: " + untrained.output);
    Outcome const trained = Run("train --updates 1 --fresh" + at);
    Check(trained.code == 0, "export: the project trains: " + trained.output);
    auto const before = Snapshot(project);
    Outcome const exported = Run("export --name reach" + at + to);
    std::string const text = fs::exists(header) ? Snapshot(header.parent_path()).at("reach_policy.h") : std::string();
    Check(exported.code == 0 && Contains(exported.output, "REACH_IMPLEMENTATION")
            && Contains(text, "#define REACH_OBSERVATION_SIZE 3") && Contains(text, "#define REACH_ACTION_SIZE 2")
            && Contains(text, "int reach_act(reach_state* state, const float* observation, float* action);")
            && Contains(text, "update 1") && Contains(text, "[0] target.dx"),
        "export: the header of the latest policy is written: " + exported.output);
    Check(Snapshot(project) == before, "export: the project is left as it was");
    auto const written = Snapshot(header.parent_path());
    Check(written.count("reach_policy_test.c") == 1 && written.count("reach_policy_report.md") == 1
            && Contains(written.at("reach_policy_test.c"), "#include \"reach_policy.h\"")
            && Contains(exported.output, "bytes of constants") && Contains(exported.output, "reach_policy_report.md"),
        "export: the test and the report are written beside the header: " + exported.output);
    fs::path const own = root / "export-own";
    fs::create_directories(own);
    std::ofstream(own / "mine_test.c", std::ios::binary) << "/* my file */\n";
    Outcome const refused = Run("export" + at + " --output \"" + (own / "mine.h").string() + "\"");
    Check(refused.code == 1 && Contains(refused.output, "mine_test.c") && !fs::exists(own / "mine.h")
            && Snapshot(own).at("mine_test.c") == "/* my file */\n",
        "export: a file of the user under the name of the test is kept, and nothing is written: " + refused.output);
    std::ofstream(own / "hand.h", std::ios::binary) << "/* my header */\n";
    auto const mine = Snapshot(own);
    Outcome const kept = Run("export" + at + " --output \"" + (own / "hand.h").string() + "\"");
    Check(kept.code == 1 && Contains(kept.output, "hand.h, which it did not write: move it, or choose another --output")
            && Snapshot(own) == mine,
        "export: a header that the user wrote is kept as well, and nothing is written: " + kept.output);
    fs::create_directories(own / "folder.h");
    Outcome const folder = Run("export" + at + " --output \"" + (own / "folder.h").string() + "\"");
    Check(folder.code == 1 && Contains(folder.output, "folder.h is not one: choose another --output"),
        "export: an output that is no file is named: " + folder.output);
#if !defined(_WIN32)
    Check(mkfifo((own / "pipe.h").c_str(), 0600) == 0, "export: a pipe is made");
    Outcome const pipe = Run("export" + at + " --output \"" + (own / "pipe.h").string() + "\"");
    Check(pipe.code == 1 && Contains(pipe.output, "pipe.h is not one: choose another --output"),
        "export: a pipe is not waited for: " + pipe.output);
#endif
    // An empty file holds nothing to keep.
    std::ofstream(own / "empty.h", std::ios::binary).flush();
    std::ofstream(own / "empty_test.c", std::ios::binary).flush();
    Outcome const filled = Run("export" + at + " --output \"" + (own / "empty.h").string() + "\"");
    Check(filled.code == 0 && Contains(Snapshot(own).at("empty.h"), "int policy_act(policy_state* state")
            && Contains(Snapshot(own).at("empty_test.c"), "#include \"empty.h\""),
        "export: an empty file is written: " + filled.output);
    Check(Run("export --name reach" + at + to).code == 0, "export: its own files are written again");
    Outcome const latest = Run("export --model LATEST" + at + " --output \"" + (root / "export-out" / "latest.h").string() + "\"");
    Check(latest.code == 0 && Contains(Snapshot(header.parent_path()).at("latest.h"), "int policy_act(policy_state* state"),
        "export: --model LATEST exports the policy of the last save, named 'policy' by default: " + latest.output);
    Outcome const best = Run("export --model BEST" + at + to);
    Check(best.code == 1 && Contains(best.output, "no BEST policy yet"), "export: --model BEST needs a BEST: " + best.output);
    Check(Run("export" + at).code == 2 && Run("export --model OTHER" + at + to).code == 2
            && Run("export --model LATEST --policy checkpoints/policy.ppokit" + at + to).code == 2,
        "export: an output is required, the model is BEST or LATEST, and one selection is given");
    Outcome const badName = Run("export --name Reach-1" + at + to);
    Check(badName.code == 1 && Contains(badName.output, "C identifier"), "export: a prefix is a C identifier: " + badName.output);

    // A weight changed after the save: refused as by play and eval, whichever way the policy is chosen.
    fs::path const policy = project / "checkpoints" / "policy.ppokit";
    std::string altered = Snapshot(policy.parent_path()).at("policy.ppokit");
    std::size_t const digit = altered.find_last_of("0123456789");
    altered[digit] = altered[digit] == '1' ? '2' : '1';
    std::ofstream(policy, std::ios::binary) << altered;
    for (std::string const selection : {"", " --model LATEST", " --policy checkpoints/policy.ppokit"})
    {
        fs::path const never = root / "export-out" / "altered.h";
        Outcome const mismatch = Run("export" + selection + at + " --output \"" + never.string() + "\"");
        Check(mismatch.code == 1 && Contains(mismatch.output, "generation digest mismatch") && !fs::exists(never),
            "export: a policy changed after its save is refused," + selection + ": " + mismatch.output);
    }
    fs::path const copy = root / "copied.ppokit";
    fs::copy_file(policy, copy);
    Check(Run("export --policy \"" + copy.string() + "\"" + at + to).code == 0,
        "export: a file that no training published has nothing to be compared with");
}

namespace {

/** @brief Declares `file` in models.json as the HISTORICAL_BEST of `suite`, with this digest. */
void DeclareHistoricalBest(fs::path const& project, fs::path const& file, std::string const& suite, std::string const& sha256)
{
    nlohmann::json const source{{"path", "runs/kept.ppokit"}, {"sha256", sha256}, {"commit", std::string(40, 'a')}, {"update", 1}};
    nlohmann::json const entry{{"suite", suite}, {"path", file.generic_string()}, {"sha256", sha256}, {"source", source}};
    nlohmann::json const models{{"schema", "ppokit.models/1"}, {"policies", {{"HISTORICAL_BEST", entry}}}};
    std::ofstream(project / "models.json", std::ios::binary) << models.dump(2);
}

} // namespace

/**
 * @brief The BEST a project comes with (HISTORICAL_BEST of models.json) is the one both exports write until a
 *        campaign promotes another: the rule of play and of the Studio.
 */
void ExportPackagedBest(fs::path const& root)
{
    fs::path const project = MakeProject(root / "export-packaged", 100.0);
    WriteSuite(project, "validation", ">= 0", 1000, {}, false);
    std::string const at = " --project \"" + project.string() + "\"";
    Check(Run("train --updates 1 --fresh" + at).code == 0, "export: the packaged project trains");
    fs::create_directories(project / "models");
    fs::path const kept = fs::path("models") / "kept.ppokit";
    fs::copy_file(project / "checkpoints" / "policy.ppokit", project / kept);
    Check(Run("train --updates 1 --resume" + at).code == 0, "export: LATEST moves on from the packaged BEST");
    std::string const best = ppokit::artifacts::Sha256OfFile(project / kept);
    std::string const latest = ppokit::artifacts::Sha256OfFile(project / "checkpoints" / "policy.ppokit");
    Check(best != latest, "export: the packaged BEST and LATEST are two policies");
    fs::path const out = root / "export-packaged-out";
    fs::create_directories(out);

    int count = 0;
    // The C header names the digest of its policy; an ONNX model gives its policy back byte for byte.
    auto const exported = [&](bool onnx, std::string const& selection) {
        fs::path const file = out / ("agent" + std::to_string(count++) + (onnx ? ".onnx" : ".h"));
        Outcome const outcome =
            Run((onnx ? "export-onnx" : "export") + selection + at + " --output \"" + file.string() + "\"");
        if (outcome.code != 0) return outcome.output;
        if (!onnx)
        {
            std::string const text = Snapshot(out).at(file.filename().string());
            return Contains(text, best) ? best : Contains(text, latest) ? latest : text;
        }
        fs::path back = file;
        back.replace_extension(".ppokit");
        Outcome const imported =
            Run("import-onnx" + at + " --input \"" + file.string() + "\" --output \"" + back.string() + "\"");
        return imported.code == 0 ? ppokit::artifacts::Sha256OfFile(back) : imported.output;
    };
    DeclareHistoricalBest(project, kept, "validation", best);
    for (bool const onnx : {false, true})
    {
        std::string const format = onnx ? "ONNX" : "C99";
        std::string const asked = exported(onnx, " --model BEST");
        Check(asked == best, format + ": --model BEST writes the BEST of models.json: " + asked);
        std::string const byDefault = exported(onnx, "");
        Check(byDefault == best, format + ": without a choice, that BEST comes before LATEST: " + byDefault);
        std::string const last = exported(onnx, " --model LATEST");
        Check(last == latest, format + ": --model LATEST still writes the last save: " + last);
    }
    DeclareHistoricalBest(project, kept, "validation", latest);
    for (bool const onnx : {false, true})
        for (std::string const selection : {"", " --model BEST"})
        {
            std::string const refused = exported(onnx, selection);
            Check(Contains(refused, "HISTORICAL_BEST policy missing or SHA-256 mismatch"),
                "a BEST of models.json that is not the one declared is refused, never replaced by LATEST: " + refused);
        }
    DeclareHistoricalBest(project, kept, "another", best);
    Check(exported(false, "") == latest, "the BEST of a suite the project does not have is not its BEST");
    std::ofstream(project / "models.json", std::ios::binary) << "{";
    Check(exported(false, " --model LATEST") == latest, "LATEST does not depend on models.json");
    std::string const unread = exported(false, "");
    Check(Contains(unread, "models.json"), "without a choice, a models.json that cannot be read is said: " + unread);
    fs::remove(project / "models.json");
    std::ofstream(project / "models" / "cut_012.ppokit", std::ios::binary) << "cut";
    std::string const cut = exported(false, " --policy models/cut_012.ppokit");
    Check(Contains(cut, "cut_012.ppokit"), "a policy that cannot be loaded is named as the user did: " + cut);

    // A file replaced while it is exported: the header is the one of a single policy, weights and digest.
    auto const header = [&](fs::path const& policy) {
        fs::path const file = out / "raced.h";
        Outcome const outcome = Run("export --policy " + policy.generic_string() + at + " --output \"" + file.string() + "\"");
        return outcome.code == 0 ? Snapshot(out).at("raced.h") : std::string();
    };
    fs::path const last = fs::path("checkpoints") / "policy.ppokit";
    std::string const whole[] = {header(kept), header(last)};
    Check(!whole[0].empty() && !whole[1].empty() && whole[0] != whole[1], "export: the two policies give two headers");
    fs::path const moving = fs::path("models") / "moving.ppokit";
    fs::copy_file(project / kept, project / moving);
    std::atomic<bool> finished{false};
    std::future<void> const writer = std::async(std::launch::async, [&] {
        fs::path const next = project / "models" / "next.ppokit";
        for (bool second = true; !finished; second = !second)
        {
            // Windows refuses to replace a file while it is read: the next turn will.
            std::error_code refused;
            fs::copy_file(project / (second ? last : kept), next, fs::copy_options::overwrite_existing, refused);
            if (!refused) fs::rename(next, project / moving, refused);
        }
    });
    // Whatever happens below, the writer ends.
    struct Ending final
    {
        std::atomic<bool>& flag;
        ~Ending() { flag = true; }
    } const ending{finished};
    int mixed = 0;
    int written = 0;
    for (int attempt = 0; attempt < 12; ++attempt)
    {
        std::string const text = header(moving);
        if (text.empty()) continue;
        ++written;
        if (text != whole[0] && text != whole[1]) ++mixed;
    }
    finished = true;
    writer.wait();
    Check(written > 0 && mixed == 0, "export: " + std::to_string(mixed) + " of " + std::to_string(written)
        + " headers mix the weights of a policy and the digest of another");
}

} // namespace run_tests
