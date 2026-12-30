// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file tests/ppokit_run_tests.cpp
 * @brief ppokit-run on a project made of the reach environment DLL and the reach network
 *        DLL: it trains, resumes, plays, and calls the observers of network.json with the
 *        world state after every step. Several environments stepped together give the same
 *        run on any number of threads.
 */
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <chrono>
#include <thread>
#include <fstream>
#include <functional>
#include <iostream>
#include <iterator>
#include <limits>
#include <map>
#include <future>
#include <sstream>
#include <stdexcept>
#include <vector>
#include <string>
#include <utility>

#include <nlohmann/json.hpp>

#if !defined(_WIN32)
#include <csignal>
#include <fcntl.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

#include "ppokit/artifacts/artifact.hpp"
#include "ppokit/artifacts/sha256.hpp"
#include "ppokit/editor/evaluation_replay.hpp"
#include "ppokit/editor/program_failure.hpp"
#include "ppokit/runtime/run_log.hpp"
#include "ppokit/runtime/writer_lock.hpp"
#include "ppokit/ipc/control.hpp"
#include "ppokit/view/replay.hpp"
#include "ppokit/view/xray.hpp"

namespace {

namespace fs = std::filesystem;
using Json = nlohmann::ordered_json;

int failures = 0;

void Check(bool condition, std::string const& description)
{
    if (!condition)
    {
        std::cerr << "FAILED: " << description << '\n';
        ++failures;
    }
}

bool Contains(std::string const& text, std::string const& part)
{
    return text.find(part) != std::string::npos;
}

Json ReadJson(fs::path const& path)
{
    std::ifstream stream(path);
    return Json::parse(stream);
}

void WriteJson(fs::path const& path, Json const& json)
{
    std::ofstream(path) << json.dump(2) << '\n';
}

/** @brief Read every byte after an artifact's JSON header, including its original line endings. */
std::string CheckpointBody(fs::path const& path)
{
    std::ifstream input(path, std::ios::binary);
    std::string header;
    if (!std::getline(input, header)) throw std::runtime_error("missing checkpoint header: " + path.string());
    return {std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
}

/** @brief Output and exit code of a command. */
struct Outcome final
{
    int code = -1;
    std::string output;
};

/** @brief Runner under test; an override lets qualification use a non-conflicting output path. */
std::string Runner()
{
    char const* const overridePath = std::getenv("PPOKIT_RUN_TEST_EXECUTABLE");
    return overridePath != nullptr && *overridePath != '\0' ? overridePath : PPOKIT_RUN;
}

Outcome RunProgram(std::string const& program, std::string const& arguments)
{
    std::string const command = "\"" + program + "\" " + arguments + " 2>&1";
#if defined(_WIN32)
    FILE* const pipe = _popen(("\"" + command + "\"").c_str(), "r");
#else
    FILE* const pipe = popen(command.c_str(), "r");
#endif
    Outcome outcome;
    if (pipe == nullptr)
    {
        return outcome;
    }
    char buffer[512];
    while (std::fgets(buffer, sizeof(buffer), pipe) != nullptr)
    {
        outcome.output += buffer;
    }
#if defined(_WIN32)
    outcome.code = _pclose(pipe);
#else
    int const status = pclose(pipe);
    outcome.code = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
#endif
    return outcome;
}

Outcome Run(std::string const& arguments)
{
    return RunProgram(Runner(), arguments);
}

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
        {"train --from f", "--from applies only to transfer"}, {"transfer", "transfer takes --from FILE"}};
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

/** @brief Pump the supervisor with a deadline while the real runner is executing in another process. */
template<class Done>
bool PollUntil(ppokit::ipc::Supervisor& supervisor, Done done, std::chrono::seconds timeout = std::chrono::seconds(6))
{
    auto const end = std::chrono::steady_clock::now() + timeout;
    do
    {
        supervisor.Tick();
        if (done()) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    } while (std::chrono::steady_clock::now() < end);
    return false;
}

/**
 * @brief The reach project for ppokit-run: task.json with a world (agent and target
 *        positions), network.json with a "bounded" observer on the world, and project.json
 *        naming the two libraries.
 */
fs::path MakeProject(fs::path const& folder, double observerLimit)
{
    fs::path const reach(PPOKIT_REACH_DIR);
    fs::create_directories(folder);
    Json task = ReadJson(reach / "task.json");
    task["world"] = Json{{"agent", {{"fields", {"agent_x", "agent_y"}}}}, {"target", {{"fields", {"target_x", "target_y"}}}}};
    task["metrics"] = Json{{"reached", {{"kind", "flag"}}}, {"distance", {{"kind", "number"}}}};
    WriteJson(folder / "task.json", task);
    fs::copy_file(reach / "training.json", folder / "training.json", fs::copy_options::overwrite_existing);
    Json network = ReadJson(reach / "network.json");
    network["components"] = Json::array({PPOKIT_TEST_COMPONENTS});
    network["observers"] = Json{{"nodes",
                                    {{"target", {{"type", "input"}, {"from", "world.target"}}},
                                        {"watch",
                                            {{"type", "component:bounded@1"},
                                                {"config", {{"limit", observerLimit}}}}}}},
        {"edges", Json::array({Json::array({"target", "watch"})})}};
    WriteJson(folder / "network.json", network);
    Json project;
    project["schema"] = "ppokit.project/1";
    project["name"] = "reach_run";
    project["libraries"] = {{"environment", PPOKIT_REACH_ENVIRONMENT}, {"network", PPOKIT_REACH_NETWORK}};
    project["program"] = {{"executable", "ppokit-run"}, {"train", {"train", "--project", "{project}"}},
        {"evaluate", {"eval", "--project", "{project}"}}, {"inference", {"play", "--project", "{project}"}}};
    WriteJson(folder / "project.json", project);
    return folder;
}

void WriteSuite(fs::path const& project, std::string const& name, std::string const& gate, std::size_t every,
    std::string const& goal, bool ranksBest);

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
    for (std::string const command : {std::string("train"), std::string("eval"), std::string("play"),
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
 * @brief An evaluation suite of the project, run during training every `every` updates.
 * @param goal Condition on reached.rate for the training to be finished; empty for none.
 * @param ranksBest Whether the suite declares "best": a project keeps one BEST, so one suite ranks it.
 */
void WriteSuite(fs::path const& project, std::string const& name, std::string const& gate, std::size_t every,
    std::string const& goal = {}, bool ranksBest = true)
{
    Json suite;
    suite["schema"] = "ppokit.eval/1";
    suite["suite"] = name;
    suite["seeds"] = {{"first", 101}, {"count", 3}};
    suite["episodes"] = 2;
    suite["gates"] = {{"reached.rate", gate}};
    suite["during_training"] = {{"every_updates", every}};
    if (!goal.empty())
    {
        suite["goal"] = {{"reached.rate", goal}};
    }
    if (ranksBest)
    {
        suite["best"] = Json::array({{{"metric", "reached.rate"}, {"prefer", "higher"}},
            {{"metric", "distance.mean"}, {"prefer", "lower"}}});
    }
    fs::create_directories(project / "eval");
    WriteJson(project / "eval" / (name + ".json"), suite);
}

/** @brief Attach a canonical common curriculum to a generated integration-test project. */
void WriteCurriculum(fs::path const& project, Json const& stages)
{
    WriteJson(project / "curriculum.json",
        Json{{"schema", "ppokit.curriculum/1"}, {"id", "reach-integration"}, {"stages", stages}});
    Json manifest = ReadJson(project / "project.json");
    manifest["externalCurriculum"] = "curriculum.json";
    manifest["externalCurriculumProgress"] = "checkpoints/curriculum-status.json";
    WriteJson(project / "project.json", manifest);
}

/** @brief Equivalent decision observations must produce the same complete PPO update across rollout boundaries. */
void DecisionBootstrap(fs::path const& root)
{
    auto const immediate = MakeProject(root / "immediate-clock", 100.0);
    auto const deferred = MakeProject(root / "deferred-clock", 100.0);
    if (!std::ofstream(deferred / "defer-clock.fixture").put('1'))
        throw std::runtime_error("cannot enable the deferred clock fixture");
    for (auto const& project : {immediate, deferred})
    {
        auto const run = Run("train --fresh --updates 2 --project \"" + project.string() + "\"");
        Check(run.code == 0, "decision-clock training completed: " + run.output);
        if (run.code != 0) return;
    }
    auto const file = fs::path("checkpoints") / "latest.ppokit";
    auto expected = ppokit::artifacts::ReadArtifactHeader(immediate / file);
    auto const actual = ppokit::artifacts::ReadArtifactHeader(deferred / file);
    expected.created = actual.created; // Independent runs may publish in different UTC seconds.
    Check(expected.updates == 2 && ppokit::artifacts::HeaderLine(expected) == ppokit::artifacts::HeaderLine(actual)
            && CheckpointBody(immediate / file) == CheckpointBody(deferred / file),
        "PPO bootstraps on the same decision clock whether Step or BeginStep supplies it");
}

/** @brief An update-budget common curriculum ends training after that update's campaigns. */
void CurriculumEndsTraining(fs::path const& root)
{
    fs::path const project = MakeProject(root / "curriculum", 100.0);
    WriteSuite(project, "campaign", ">= 0", 3);
    WriteCurriculum(project, Json::array({{{"name", "bounded"}, {"payload", Json::object()},
        {"promotion", {{"source", "updates"}, {"updates", 3}}}}}));
    Outcome const finished = Run("train --updates 10 --fresh --project \"" + project.string() + "\"");
    Check(finished.code == 0 && Contains(finished.output, "curriculum ended the training at update 3")
            && Contains(finished.output, "evaluation 'campaign' at update 3") && !Contains(finished.output, "update 4/")
            && ppokit::artifacts::ReadArtifactHeader(project / "checkpoints" / "latest.ppokit").updates == 3,
        "a curriculum that ends runs the update's campaigns, saves and stops: " + finished.output);
}

/** @brief Rewrites only the "curriculumEnabled" key of a project.json, as the studio's switch does. */
void SwitchCurriculum(fs::path const& project, bool enabled)
{
    Json manifest = ReadJson(project / "project.json");
    if (enabled) manifest.erase("curriculumEnabled");
    else manifest["curriculumEnabled"] = false;
    WriteJson(project / "project.json", manifest);
}

/**
 * @brief The same project trains with or without its curriculum: switched off, Train is a
 *        standard run that keeps the stages; evaluation, checkpoints and resume still work;
 *        switched on again, the same stages run.
 */
void CurriculumIsOptional(fs::path const& root)
{
    fs::path const project = MakeProject(root / "optional-curriculum", 100.0);
    WriteSuite(project, "campaign", ">= 0", 2);
    WriteCurriculum(project, Json::array({{{"name", "bounded"}, {"payload", Json::object()},
        {"promotion", {{"source", "updates"}, {"updates", 2}}}}}));
    Json const stages = ReadJson(project / "curriculum.json");

    SwitchCurriculum(project, false);
    Outcome const standard = Run("train --updates 4 --fresh --project \"" + project.string() + "\"");
    // As every new project: its stages never ran and nobody asked for them, so nothing is said of them.
    Check(standard.code == 0 && !Contains(standard.output, "Curriculum switched off")
            && !Contains(standard.output, "Curriculum ") && !Contains(standard.output, "curriculum ended the training")
            && Contains(standard.output, "evaluation 'campaign' at update 4")
            && ppokit::artifacts::ReadArtifactHeader(project / "checkpoints" / "latest.ppokit").updates == 4,
        "switched off, training is a standard run with its evaluations and checkpoints: " + standard.output);
    Check(ReadJson(project / "curriculum.json") == stages && !fs::exists(project / "checkpoints" / "curriculum-status.json"),
        "a standard run keeps the stages and writes no curriculum progress");
    Outcome const resumed = Run("train --updates 2 --project \"" + project.string() + "\"");
    Check(resumed.code == 0 && Contains(resumed.output, "Resuming from")
            && ppokit::artifacts::ReadArtifactHeader(project / "checkpoints" / "latest.ppokit").updates == 6,
        "a standard run resumes from its checkpoint: " + resumed.output);
    Outcome const untilCurriculum =
        Run("train --until-curriculum --fresh --project \"" + project.string() + "\"");
    Check(untilCurriculum.code != 0 && Contains(untilCurriculum.output, "switched on"),
        "--until-curriculum is refused while the curriculum is switched off: " + untilCurriculum.output);

    SwitchCurriculum(project, true);
    Outcome const staged = Run("train --updates 10 --fresh --project \"" + project.string() + "\"");
    Check(staged.code == 0 && Contains(staged.output, "curriculum ended the training at update 2")
            && !Contains(staged.output, "Curriculum switched off")
            && ppokit::artifacts::ReadArtifactHeader(project / "checkpoints" / "latest.ppokit").updates == 2,
        "switched on again, the same stages run: " + staged.output);
}

/** @brief The published training state of a project: the envelope ppokit-run wrote with its last generation. */
Json PublishedState(fs::path const& project)
{
    return Json::parse(ReadJson(project / "checkpoints" / "generation.json").at("state").get<std::string>());
}

/** @brief The curriculum progress inside a published training state. */
Json PublishedCurriculum(fs::path const& project)
{
    return Json::parse(PublishedState(project).at("curriculum").get<std::string>());
}

/**
 * @brief Under a common curriculum the BEST follows the stage being learned: a promotion
 *        changes what a campaign plays, so a campaign of a later stage replaces the BEST of
 *        an earlier one whatever its metrics; within a stage the suite's criteria decide.
 */
void BestFollowsTheCurriculumStage(fs::path const& root)
{
    fs::path const project = MakeProject(root / "best-by-stage", 100.0);
    WriteSuite(project, "campaign", ">= 0", 1);
    WriteCurriculum(project, Json::array({
        {{"name", "first"}, {"payload", Json::object()}, {"promotion", {{"source", "updates"}, {"updates", 3}}}},
        {{"name", "second"}, {"payload", Json::object()}, {"promotion", {{"source", "updates"}, {"updates", 100}}}}}));
    std::string const at = " --project \"" + project.string() + "\"";
    fs::path const manifestPath = project / "checkpoints" / "best" / "campaign.json";

    Outcome const first = Run("train --updates 1 --fresh" + at);
    Json manifest = ReadJson(manifestPath);
    Check(first.code == 0 && manifest.at("update") == 1
            && manifest.at("report").at("curriculum") == Json{{"stage", 0}, {"name", "first"}},
        "the BEST records the curriculum stage its campaign was played at: " + first.output);

    // A report of the first stage that no campaign can equal on the suite's criteria.
    manifest["report"]["aggregates"]["reached.rate"] = 2.0;
    manifest["report"]["aggregates"]["distance.mean"] = -1.0;
    WriteJson(manifestPath, manifest);
    Outcome const same = Run("train --updates 1" + at);
    Check(same.code == 0 && PublishedCurriculum(project).at("stage") == "first" && ReadJson(manifestPath).at("update") == 1,
        "within a stage the criteria decide: the better report stays the BEST: " + same.output);

    Outcome const later = Run("train --updates 2" + at);
    Json const best = ReadJson(manifestPath);
    Check(later.code == 0 && PublishedCurriculum(project).at("stage") == "second"
            && best.at("update").get<std::uint64_t>() >= 3
            && best.at("report").at("curriculum") == Json{{"stage", 1}, {"name", "second"}},
        "a campaign of the next stage replaces the BEST of the stage before, whatever its metrics: " + later.output
            + best.dump());
    Check(ppokit::artifacts::ReadArtifactHeader(project / "checkpoints" / "best" / "policy.ppokit").updates
            == best.at("update").get<std::uint64_t>(),
        "and the BEST files are those of that campaign");

    // The BEST of the stage left is kept whole, not overwritten.
    fs::path const kept = project / "checkpoints" / "best" / "stages" / "first";
    Check(fs::exists(kept / "campaign.json") && ReadJson(kept / "campaign.json") == manifest
            && ppokit::artifacts::ReadArtifactHeader(kept / "policy.ppokit").updates == 1
            && ppokit::artifacts::Sha256OfFile(kept / "policy.ppokit") == manifest.at("sha256")
            && ppokit::artifacts::Sha256OfFile(kept / "training.ppokit") == manifest.at("training_sha256"),
        "the BEST of the first stage is kept in best/stages/first: manifest, policy and training checkpoint");

    Outcome const fresh = Run("train --updates 1 --fresh" + at);
    bool archived = false;
    for (auto const& entry : fs::directory_iterator(project / "checkpoints" / "archive"))
    {
        archived = archived || fs::exists(entry.path() / "best" / "stages" / "first" / "campaign.json");
    }
    Check(fresh.code == 0 && !fs::exists(project / "checkpoints" / "best" / "stages") && archived
            && ReadJson(manifestPath).at("update") == 1,
        "a fresh run archives the stage BESTs with the BEST of the former run: " + fresh.output);
}

/**
 * @brief Switching the curriculum off and on again continues it where it stopped: the standard
 *        runs carry its progress, and their updates count for no stage. A plan edited meanwhile
 *        starts again instead of blocking the training.
 */
void CurriculumProgressSurvivesAPause(fs::path const& root)
{
    fs::path const project = MakeProject(root / "paused-curriculum", 100.0);
    WriteCurriculum(project, Json::array({
        {{"name", "first"}, {"payload", Json::object()}, {"promotion", {{"source", "updates"}, {"updates", 2}}}},
        {{"name", "second"}, {"payload", Json::object()}, {"promotion", {{"source", "updates"}, {"updates", 100}}}}}));
    std::string const at = " --project \"" + project.string() + "\"";

    Outcome const staged = Run("train --updates 3 --fresh" + at);
    Json const before = PublishedCurriculum(project);
    Check(staged.code == 0 && before.at("stage") == "second" && before.at("stage_start_update") == 2
            && !PublishedState(project).contains("curriculum_paused_since"),
        "the curriculum reaches its second stage at update 2: " + staged.output);
    {
        // The journal names the stage each update trained in: the promoting update is still "first".
        std::ifstream journal(project / "checkpoints" / "metrics.jsonl");
        std::map<std::uint64_t, std::string> stages;
        for (std::string line; std::getline(journal, line);)
        {
            Json const event = Json::parse(line);
            if (event.value("event", "") == "update") stages[event.at("update").get<std::uint64_t>()] = event.value("stage", "");
        }
        Check(stages[1] == "first" && stages[2] == "first" && stages[3] == "second",
            "the journal gives each update the stage it trained in");
    }

    SwitchCurriculum(project, false);
    Outcome const standard = Run("train --updates 4" + at);
    Check(standard.code == 0 && Contains(standard.output, "Curriculum switched off")
            && Contains(standard.output, "Its progress up to update 3 is kept")
            && ppokit::artifacts::ReadArtifactHeader(project / "checkpoints" / "latest.ppokit").updates == 7,
        "switched off, the standard run says that it keeps the progress: " + standard.output);
    Check(PublishedCurriculum(project) == before && PublishedState(project).at("curriculum_paused_since") == 3,
        "the standard run publishes the curriculum progress unchanged, marked as paused since update 3");
    Outcome const again = Run("train --updates 1" + at);
    Check(again.code == 0 && PublishedCurriculum(project) == before
            && PublishedState(project).at("curriculum_paused_since") == 3,
        "a second standard run keeps the same progress and the same start of the pause: " + again.output);

    SwitchCurriculum(project, true);
    Outcome const resumed = Run("train --updates 2" + at);
    Json const after = PublishedCurriculum(project);
    Check(resumed.code == 0
            && Contains(resumed.output, "Curriculum switched on again: it continues at stage 'second' (5 updates")
            && Contains(resumed.output, "Curriculum stage 2/2 'second'"),
        "switched on again, the curriculum continues at its second stage: " + resumed.output);
    Check(after.at("stage") == "second" && after.at("stage_start_update") == 7 && after.at("last_update") == 10
            && !PublishedState(project).contains("curriculum_paused_since")
            && ppokit::artifacts::ReadArtifactHeader(project / "checkpoints" / "latest.ppokit").updates == 10,
        "the five standard updates count for no stage, and the pause mark is gone: " + after.dump());

    // The plan is edited while the curriculum is off: its saved progress no longer applies.
    SwitchCurriculum(project, false);
    Outcome const pausedAgain = Run("train --updates 1" + at);
    WriteCurriculum(project, Json::array({
        {{"name", "easier"}, {"payload", Json::object()}, {"promotion", {{"source", "updates"}, {"updates", 50}}}},
        {{"name", "second"}, {"payload", Json::object()}, {"promotion", {{"source", "updates"}, {"updates", 100}}}}}));
    SwitchCurriculum(project, true);
    Outcome const edited = Run("train --updates 1" + at);
    Check(pausedAgain.code == 0 && edited.code == 0 && Contains(edited.output, "changed while it was switched off")
            && Contains(edited.output, "the trained agent is kept and the curriculum starts again at stage 'second'")
            && Contains(edited.output, "Curriculum stage 2/2 'second'")
            && PublishedCurriculum(project).at("stage") == "second"
            && PublishedCurriculum(project).at("stage_start_update") == 11
            && ppokit::artifacts::ReadArtifactHeader(project / "checkpoints" / "latest.ppokit").updates == 12,
        "an edited plan starts again at the stage the training had reached, at the resumed update, without blocking: "
            + edited.output);

    // The same edit while the curriculum runs is still refused, as before.
    WriteCurriculum(project, Json::array({
        {{"name", "other"}, {"payload", Json::object()}, {"promotion", {{"source", "updates"}, {"updates", 50}}}}}));
    Outcome const refused = Run("train --updates 1" + at);
    Check(refused.code == 1 && Contains(refused.output, "another curriculum plan")
            && Contains(refused.output, "Run again with --restart-curriculum to keep the trained agent.")
            && ppokit::artifacts::ReadArtifactHeader(project / "checkpoints" / "latest.ppokit").updates == 12,
        "a plan changed while the curriculum runs is refused on resume, with the way out: " + refused.output);

    // --restart-curriculum: the learner is kept; the stage reached is gone, so the changed plan starts at its first stage.
    Outcome const restarted = Run("train --updates 1 --restart-curriculum" + at);
    Check(restarted.code == 0 && Contains(restarted.output, "Resuming from")
            && Contains(restarted.output, "The curriculum changed since the checkpoint")
            && Contains(restarted.output, "another curriculum plan")
            && Contains(restarted.output, "Curriculum stage 1/1 'other'")
            && PublishedCurriculum(project).at("stage") == "other"
            && PublishedCurriculum(project).at("stage_start_update") == 12
            && !PublishedState(project).contains("curriculum_paused_since")
            && ppokit::artifacts::ReadArtifactHeader(project / "checkpoints" / "latest.ppokit").updates == 13,
        "--restart-curriculum resumes the learner and starts the changed plan again: " + restarted.output);
    Outcome const unchanged = Run("train --updates 1 --restart-curriculum" + at);
    Check(unchanged.code == 0 && !Contains(unchanged.output, "changed since the checkpoint")
            && PublishedCurriculum(project).at("stage_start_update") == 12
            && ppokit::artifacts::ReadArtifactHeader(project / "checkpoints" / "latest.ppokit").updates == 14,
        "with an unchanged plan the option changes nothing: the curriculum continues: " + unchanged.output);
    // The stage to start again at can be named: the one the training had reached, as the Studio does.
    WriteCurriculum(project, Json::array({
        {{"name", "first"}, {"payload", Json::object()}, {"promotion", {{"source", "updates"}, {"updates", 50}}}},
        {{"name", "other"}, {"payload", Json::object()}, {"promotion", {{"source", "updates"}, {"updates", 60}}}}}));
    Outcome const named = Run("train --updates 1 --restart-curriculum --curriculum-stage other" + at);
    Check(named.code == 0 && Contains(named.output, "changed since the checkpoint")
            && Contains(named.output, "Curriculum stage 2/2 'other'")
            && PublishedCurriculum(project).at("stage") == "other"
            && PublishedCurriculum(project).at("stage_start_update") == 14
            && ppokit::artifacts::ReadArtifactHeader(project / "checkpoints" / "latest.ppokit").updates == 15,
        "--restart-curriculum starts again at the stage --curriculum-stage names: " + named.output);
    Outcome const without = Run("train --updates 1 --restart-curriculum --no-curriculum" + at);
    Check(without.code == 2 && Contains(without.output, "--no-curriculum cannot be combined")
            && ppokit::artifacts::ReadArtifactHeader(project / "checkpoints" / "latest.ppokit").updates == 15,
        "the option is refused with --no-curriculum, which runs no curriculum: " + without.output);
    Outcome const evaluated = Run("eval --restart-curriculum" + at);
    Check(evaluated.code == 2 && Contains(evaluated.output, "curriculum options apply only to train"),
        "the option applies to train only: " + evaluated.output);
}

/**
 * @brief --no-curriculum pauses the curriculum exactly as the project switch does: the
 *        command line, the Studio and the CI keep the same progress, a resumed run carries it
 *        however it was switched off, and only a run that does not resume forgets it.
 */
void NoCurriculumOptionKeepsTheProgress(fs::path const& root)
{
    fs::path const project = MakeProject(root / "no-curriculum-option", 100.0);
    Json const plan = Json::array({
        {{"name", "first"}, {"payload", Json::object()}, {"promotion", {{"source", "updates"}, {"updates", 2}}}},
        {{"name", "second"}, {"payload", Json::object()}, {"promotion", {{"source", "updates"}, {"updates", 100}}}}});
    WriteCurriculum(project, plan);
    std::string const at = " --project \"" + project.string() + "\"";
    auto const updates = [&project] {
        return ppokit::artifacts::ReadArtifactHeader(project / "checkpoints" / "latest.ppokit").updates;
    };

    Outcome const staged = Run("train --updates 3 --fresh" + at);
    Json const before = PublishedCurriculum(project);
    Check(staged.code == 0 && before.at("stage") == "second" && before.at("stage_start_update") == 2,
        "the curriculum reaches its second stage at update 2: " + staged.output);

    Outcome const option = Run("train --updates 2 --no-curriculum" + at);
    Check(option.code == 0 && Contains(option.output, "Curriculum switched off by --no-curriculum")
            && Contains(option.output, "Its progress up to update 3 is kept") && updates() == 5,
        "--no-curriculum says that it keeps the progress: " + option.output);
    Check(PublishedCurriculum(project) == before && PublishedState(project).at("curriculum_paused_since") == 3,
        "--no-curriculum publishes the curriculum progress unchanged, paused since update 3");

    // Repeated, then through the other interface: one pause, started at update 3.
    Outcome const repeated = Run("train --updates 1 --no-curriculum" + at);
    SwitchCurriculum(project, false);
    Outcome const switched = Run("train --updates 2" + at);
    Check(repeated.code == 0 && switched.code == 0 && Contains(switched.output, "Curriculum switched off in project.json")
            && PublishedCurriculum(project) == before && PublishedState(project).at("curriculum_paused_since") == 3
            && updates() == 8,
        "the option and the project switch continue the same pause: " + switched.output);

    SwitchCurriculum(project, true);
    Outcome const resumed = Run("train --updates 2" + at);
    Json const after = PublishedCurriculum(project);
    Check(resumed.code == 0
            && Contains(resumed.output, "Curriculum switched on again: it continues at stage 'second' (5 updates")
            && after.at("stage") == "second" && after.at("stage_start_update") == 7 && after.at("last_update") == 10
            && !PublishedState(project).contains("curriculum_paused_since") && updates() == 10,
        "switched on again, the stage continues and the five updates without it count for no stage: " + after.dump());
    Json const status = ReadJson(project / "checkpoints" / "curriculum-status.json");
    Check(status.dump().find("second") != std::string::npos,
        "the curriculum status of the Studio is published again: " + status.dump());

    // A plan edited during a pause made on the command line starts again, as for the switch.
    Outcome const pausedAgain = Run("train --updates 1 --no-curriculum" + at);
    WriteCurriculum(project, Json::array({
        {{"name", "easier"}, {"payload", Json::object()}, {"promotion", {{"source", "updates"}, {"updates", 50}}}},
        {{"name", "second"}, {"payload", Json::object()}, {"promotion", {{"source", "updates"}, {"updates", 100}}}}}));
    Outcome const edited = Run("train --updates 1" + at);
    Check(pausedAgain.code == 0 && edited.code == 0 && Contains(edited.output, "changed while it was switched off")
            && PublishedCurriculum(project).at("stage") == "second"
            && PublishedCurriculum(project).at("stage_start_update") == 11 && updates() == 12,
        "a plan edited during the pause starts again at the stage the training had reached: " + edited.output);

    // A real reset is another matter: a run that does not resume carries nothing.
    Outcome const fresh = Run("train --updates 1 --fresh --no-curriculum" + at);
    Check(fresh.code == 0 && !PublishedState(project).contains("curriculum") && updates() == 1,
        "--fresh --no-curriculum starts over without any curriculum progress: " + fresh.output);
    Outcome const plain = Run("train --updates 1 --no-curriculum" + at);
    Check(plain.code == 0 && !PublishedState(project).contains("curriculum")
            && !Contains(plain.output, "Its progress"),
        "a generation without curriculum progress publishes none: " + plain.output);

    // A project without any curriculum: the same envelope as ever, nothing announced.
    fs::path const bare = MakeProject(root / "no-curriculum-at-all", 100.0);
    std::string const bareAt = " --project \"" + bare.string() + "\"";
    Outcome const first = Run("train --updates 1 --fresh" + bareAt);
    Outcome const second = Run("train --updates 1" + bareAt);
    Json const envelope = Json::parse(ReadJson(bare / "checkpoints" / "generation.json").at("state").get<std::string>());
    Check(first.code == 0 && second.code == 0 && !envelope.contains("curriculum")
            && !envelope.contains("curriculum_paused_since") && !Contains(second.output, "Curriculum"),
        "a project without curriculum publishes no curriculum state: " + second.output);
}

/** @brief Text of a file and lines of an output (defined with the refusal tests below). */
std::string ReadText(fs::path const& path);

void WriteText(fs::path const& path, std::string const& text)
{
    fs::create_directories(path.parent_path());
    std::ofstream(path, std::ios::binary) << text;
}

/** @brief From a teacher to its copy, by the commands: recording, training, scores, and what must be left alone. */
void ImprovesACopy(fs::path const& root)
{
    fs::path const project = MakeProject(root / "improve", 100.0);
    std::string const at = " --project \"" + project.string() + "\"";
    Json const copying{{"schema", "ppokit.train/1"}, {"algorithm", "imitation"}, {"imitation", {{"gradient_steps", 20}, {"minibatch", 32}}}};
    WriteJson(project / "training.json", copying);
    WriteSuite(project, "validation", ">= 0", 2);
    std::string const before = ReadText(project / "training.json");
    fs::path const folder = project / "demonstrations";
    Check(Run("demonstrate --episodes 10" + at).code == 0 && Run("train --updates 2 --fresh" + at).code == 0, "a copy is made");

    // A choice that cannot train the project changes nothing.
    Outcome const refused = Run("improve --algorithm sac" + at);
    Check(refused.code == 1 && ReadText(project / "training.json") == before && !fs::exists(folder / "copy.ppokit")
            && !fs::exists(folder / "copy.training.json"),
        "SAC refuses this network, and the project is as it was: " + refused.output);
    WriteJson(root / "sac.json", Json{{"schema", "ppokit.train/1"}, {"algorithm", "sac"}});
    Outcome const other = Run("improve --settings \"" + (root / "sac.json").string() + "\"" + at);
    Check(other.code == 1 && Contains(other.output, "settings of \"sac\"") && ReadText(project / "training.json") == before,
        "nor do the settings of another algorithm: " + other.output);

    // Studio starts it with its control channel, as every command it runs.
    Outcome const watched = Run("improve --control 1/none" + at);
    Check(watched.code != 2 && !Contains(watched.output, "applies only to"), "the option of Studio is taken: " + watched.output);
    Check(ReadText(project / "training.json") == before, "a Studio that does not answer changes nothing");

    // What the recording counted, and what the training would pay.
    Json paid = ReadJson(project / "task.json").at("rewards");
    Json weights = Json::object();
    for (auto const& [name, channel] : paid.items()) weights[name] = 3.5;
    WriteJson(root / "weights.json", weights);
    std::string const weighted = " --reward-weights \"" + (root / "weights.json").string() + "\"";
    Check(Run("demonstrate --episodes 10 --name weighted" + weighted + at).code == 0, "a recording with other weights");
    Json const counted = ReadJson(folder / "weighted.json").at("reward_weights");
    for (auto const& [name, weight] : counted.items())
        Check(weight == 3.5, "which it says: " + name);
    fs::remove(folder / "weighted.csv");
    fs::remove(folder / "weighted.json");

    // The settings need not name the policy that improve is about to put in its place.
    WriteJson(root / "ppo.json", Json{{"schema", "ppokit.train/1"}, {"algorithm", "ppo"}, {"improve", {{"deviation", 0.3}}}});
    Outcome const given = Run("improve --settings \"" + (root / "ppo.json").string() + "\"" + weighted + at);
    Check(given.code == 0 && ReadJson(project / "training.json").at("improve").at("deviation") == 0.3
            && Contains(given.output, "--fresh --reward-weights"),
        "the settings of a file, and the command to go on with: " + given.output);
    WriteJson(project / "training.json", Json::parse(before));
    Check(ReadText(project / "training.json") == before, "the settings of the copy again");

    // Settings that Studio kept when the project left this algorithm for another one, before it turned to imitation.
    WriteJson(project / "training.ppo.json", Json{{"schema", "ppokit.train/1"}, {"algorithm", "ppo"}, {"ppo", {{"gamma", 0.8}}}});
    Outcome const recalled = Run("improve" + at);
    Check(recalled.code == 0 && Contains(recalled.output, "training.ppo.json")
            && ReadJson(project / "training.json").at("ppo").at("gamma") == 0.8,
        "the settings left in Studio are found again: " + recalled.output);
    Check(ReadText(project / "training.imitation.json") == before, "and those of the copy wait for Studio");
    WriteText(project / "training.json", before);
    WriteText(project / "training.ppo.json", "{ damaged");
    Outcome const damaged = Run("improve" + at);
    Check(damaged.code == 1 && Contains(damaged.output, "training.ppo.json: this file of former settings is not valid JSON")
            && ReadText(project / "training.json") == before, "a damaged file is named: " + damaged.output);
    fs::remove(project / "training.ppo.json");

    // The settings of before the copy, when they are for this algorithm.
    WriteJson(folder / "former.training.json", Json{{"schema", "ppokit.train/1"}, {"ppo", {{"gamma", 0.9}}},
        {"improve", {{"policy", "elsewhere.ppokit"}, {"deviation", 0.1}, {"critic_updates", 2}}}});
    Outcome const prepared = Run("improve" + at);
    Json const written = ReadJson(project / "training.json");
    Check(prepared.code == 0 && Contains(prepared.output, "with PPO") && Contains(prepared.output, "--fresh"),
        "PPO goes on, as the network says: " + prepared.output);
    Check(written.at("algorithm") == "ppo" && written.at("improve") == Json{{"policy", "demonstrations/copy.ppokit"}, {"deviation", 0.1}, {"critic_updates", 2}}
            && written.at("ppo").at("gamma") == 0.9 && Contains(prepared.output, "former.training.json")
            && ReadText(folder / "copy.training.json") == before,
        "training.json starts from the copy, whose settings are kept: " + written.dump());
    Outcome const twice = Run("improve" + at);
    Check(twice.code == 1 && Contains(twice.output, "already goes on from a copy"), "once is enough: " + twice.output);

    Outcome const trained = Run("train --updates 2 --fresh" + at);
    Check(trained.code == 0 && Contains(trained.output, "The teacher plays the test first"),
        "the agent is trained, and compared with the teacher: " + trained.output);
    Check(Contains(ReadText(project / "checkpoints" / "metrics.jsonl"), "\"improve_critic_updates\":2"), "the journal says where it started");
    Check(Run("train --updates 1" + at).code == 0, "and resumes");

    // Back to the settings of the copy: the last training is not a copy, and must not take its place.
    std::string const kept = ReadText(folder / "copy.ppokit");
    fs::copy_file(folder / "copy.training.json", project / "training.json", fs::copy_options::overwrite_existing);
    Outcome const notACopy = Run("improve" + at);
    Check(notACopy.code == 1 && Contains(notACopy.output, "did not copy a teacher") && ReadText(folder / "copy.ppokit") == kept
            && ReadText(project / "training.json") == before,
        "an agent that is no copy is refused: " + notACopy.output);
    Check(Run("improve --policy demonstrations/copy.ppokit" + at).code == 0 && ReadText(folder / "copy.ppokit") == kept,
        "the copy that was kept is taken when it is named");
}

void CopiesATeacher(fs::path const& root)
{
    fs::path const project = MakeProject(root / "imitation", 100.0);
    std::string const at = " --project \"" + project.string() + "\"";
    WriteJson(project / "training.json", Json{{"schema", "ppokit.train/1"}, {"algorithm", "imitation"},
        {"imitation", {{"gradient_steps", 20}, {"minibatch", 32}}}});
    WriteSuite(project, "validation", ">= 0", 2);
    fs::path const folder = project / "demonstrations";
    fs::path const report = project / "checkpoints" / "teacher_validation.json";

    Outcome const nothing = Run("train --updates 1 --fresh" + at);
    Check(nothing.code == 1 && Contains(nothing.output, "no demonstration to learn from") && !fs::exists(project / "checkpoints" / "metrics.jsonl"),
        "nothing to copy is said before anything is written: " + nothing.output);
    Outcome const recorded = Run("demonstrate --episodes 10" + at);
    Check(recorded.code == 0 && Contains(recorded.output, "Recorded 10 episodes"), "the teacher is recorded: " + recorded.output);
    Outcome const checked = Run("demonstrations" + at);
    Check(checked.code == 0 && Contains(checked.output, "10 episodes to learn from") && Contains(checked.output, "observation.target.dx  -")
            && Contains(checked.output, "action.move.vx  -1 to 1"),
        "the files are described, with the range of each column: " + checked.output);

    Outcome const trained = Run("train --updates 4 --fresh" + at);
    Check(trained.code == 0 && Contains(trained.output, "8 demonstrated episodes, 2 more kept aside")
            && Contains(trained.output, "on the episodes kept aside") && Contains(trained.output, "Teacher: "),
        "the copy is trained and compared with its teacher: " + trained.output);
    Check(fs::exists(report) && Contains(trained.output, "The teacher plays the test first"), "after the teacher played the same test");
    Outcome const resumed = Run("train --updates 2" + at);
    Check(resumed.code == 0 && !Contains(resumed.output, "The teacher plays the test first"), "whose score is kept by a resume");

    // A score of another game is not the one to reach.
    for (auto const& [key, value] : {std::pair<char const*, Json>{"scenario_sha256", "another scenario"},
             std::pair<char const*, Json>{"curriculum", Json{{"stage", 0}, {"name", "easy"}}}})
    {
        Json stale = ReadJson(report);
        stale[key] = value;
        WriteJson(report, stale);
        Outcome const replayed = Run("train --updates 1" + at);
        Check(replayed.code == 0 && Contains(replayed.output, "The teacher plays the test first"),
            std::string("unless it was that of another ") + key + ": " + replayed.output);
    }

    // A teacher that fails: the files are enough to learn from.
    WriteText(project / "fail-teacher.fixture", "");
    Outcome const ill = Run("train --updates 1 --fresh" + at);
    Check(ill.code == 0 && Contains(ill.output, "the teacher is ill") && !fs::exists(report) && !Contains(ill.output, "Teacher: "),
        "a teacher that fails stops nothing, and no score is shown for it: " + ill.output);
    fs::remove(project / "fail-teacher.fixture");

    // A teacher that answers what is no command replaces no good recording.
    std::string const recording = ReadText(folder / "teacher.csv");
    WriteText(project / "nan-teacher.fixture", "");
    Outcome const wrong = Run("demonstrate --episodes 2" + at);
    Check(wrong.code == 1 && Contains(wrong.output, "the teacher gives nan for action.move") && ReadText(folder / "teacher.csv") == recording,
        "an impossible answer is said, and the recording there was stays: " + wrong.output);
    Check(Run("eval --teacher" + at).code == 1, "nor is it scored");
    fs::remove(project / "nan-teacher.fixture");

    // Recorded before task.json changed: said, not refused.
    Json origin = ReadJson(folder / "teacher.json");
    std::string const contract = origin.at("task_hash");
    Check(!Contains(Run("demonstrations" + at).output, "recorded before task.json changed"), "nothing changed: nothing is said");
    origin["task_hash"] = "0000000000000000";
    WriteJson(folder / "teacher.json", origin);
    Check(Contains(Run("demonstrations" + at).output, "recorded before task.json changed"), "a recording of another task.json is told");
    origin["task_hash"] = contract;
    WriteJson(folder / "teacher.json", origin);

    // What the user wrote is never replaced.
    WriteText(folder / "expert.json", "{\"notes\": \"mine\"}");
    Outcome const kept = Run("demonstrate --episodes 1 --name expert" + at);
    Check(kept.code == 1 && ReadText(folder / "expert.json") == "{\"notes\": \"mine\"}" && !fs::exists(folder / "expert.csv"),
        "a file that is not a recording is refused, not replaced: " + kept.output);
    Outcome const again = Run("demonstrate --episodes 3" + at);
    Check(again.code == 0 && Contains(Run("demonstrations" + at).output, "3 episodes to learn from"), "a recording is: " + again.output);
    Check(Run("demonstrate --seed 101" + at).code != 0 && Run("demonstrate --seed 101000304" + at).code != 0,
        "nor may the copy be shown the episodes of a test");
    Check(Run("eval --teacher --environment-state x.json" + at).code != 0, "a teacher has no saved state");

    // One episode, without its number: nothing can be kept aside, and nothing pretends otherwise.
    std::string lines = ReadText(folder / "teacher.csv");
    std::string one;
    std::istringstream rows(lines);
    for (std::string row; std::getline(rows, row);)
        if (one.empty() || row.rfind("1,", 0) == 0) one += row.substr(row.find(',') + 1) + "\n";
    fs::remove(folder / "teacher.csv");
    fs::remove(folder / "teacher.json");
    WriteText(folder / "MINE.CSV", one);
    Outcome const alone = Run("train --updates 2 --fresh" + at);
    Check(alone.code == 0 && Contains(alone.output, "no column 'episode'") && Contains(alone.output, "Nothing is kept aside")
            && !Contains(alone.output, "on the episodes kept aside") && !Contains(ReadText(project / "checkpoints" / "metrics.jsonl"), "validation_loss"),
        "a single episode has no check, and it is said: " + alone.output);

    // A library without a teacher loads as ever, and learns from files.
    Json manifest = ReadJson(project / "project.json");
    manifest["libraries"]["environment"] = PPOKIT_REACH_SERIAL_ENVIRONMENT;
    WriteJson(project / "project.json", manifest);
    Outcome const none = Run("eval --teacher" + at);
    Check(none.code != 0 && Contains(none.output, "has no teacher"), "the missing teacher is said: " + none.output);
    Outcome const files = Run("train --updates 1 --fresh" + at);
    Check(files.code == 0 && !fs::exists(report) && !Contains(files.output, "Teacher: "), "and none is shown: " + files.output);
}
std::vector<std::string> Lines(std::string const& output);
std::size_t JournaledUpdates(fs::path const& project);

/** @brief A stage of a test curriculum that is passed after `updates` updates. */
Json UpdateStage(std::string const& name, std::uint64_t updates)
{
    return {{"name", name}, {"payload", Json::object()}, {"promotion", {{"source", "updates"}, {"updates", updates}}}};
}

/**
 * @brief A curriculum that changed starts again at the stage the training had reached, by its
 *        name, whether it ran or was switched off meanwhile; the refusal names the option that
 *        keeps the agent. The status the Studio reads follows the restart at once.
 */
void ChangedCurriculumRestartsAtTheStageReached(fs::path const& root)
{
    fs::path const project = MakeProject(root / "restart-at-stage", 100.0);
    WriteCurriculum(project, Json::array({UpdateStage("first", 2), UpdateStage("second", 100)}));
    std::string const at = " --project \"" + project.string() + "\"";
    auto const updates = [&project] {
        return ppokit::artifacts::ReadArtifactHeader(project / "checkpoints" / "latest.ppokit").updates;
    };
    fs::path const statusFile = project / "checkpoints" / "curriculum-status.json";

    Outcome const staged = Run("train --updates 3 --fresh" + at);
    Check(staged.code == 0 && PublishedCurriculum(project).at("stage") == "second", "the second stage is reached: " + staged.output);

    // The rule of the stage reached changes: refused as before, and the refusal says how to go on.
    WriteCurriculum(project, Json::array({UpdateStage("first", 2), UpdateStage("second", 50)}));
    Outcome const refused = Run("train --updates 1" + at);
    Check(refused.code == 1 && Contains(refused.output, "saved state belongs to another curriculum plan")
            && Contains(refused.output, "Run again with --restart-curriculum to keep the trained agent.") && updates() == 3,
        "a changed plan is refused with exit code 1 and the option that keeps the agent: " + refused.output);
    // Killed before its first checkpoint, a restarted run would leave the old status: it is written when the run starts.
    Outcome const restarted = Run("train --updates 1 --save-every 100 --restart-curriculum" + at);
    Check(restarted.code == 0 && Contains(restarted.output, "The curriculum changed since the checkpoint")
            && Contains(restarted.output, "the trained agent is kept and the curriculum starts again at stage 'second'")
            && Contains(restarted.output, "Curriculum stage 2/2 'second'")
            && PublishedCurriculum(project).at("stage") == "second"
            && PublishedCurriculum(project).at("stage_start_update") == 3 && updates() == 4,
        "--restart-curriculum alone starts again at the stage the training had reached: " + restarted.output);

    // The same change while the curriculum is switched off: the stage reached is kept too.
    SwitchCurriculum(project, false);
    Outcome const standard = Run("train --updates 1" + at);
    WriteCurriculum(project, Json::array({UpdateStage("first", 2), UpdateStage("second", 60)}));
    SwitchCurriculum(project, true);
    Outcome const switchedOn = Run("train --updates 1" + at);
    Check(standard.code == 0 && switchedOn.code == 0 && Contains(switchedOn.output, "changed while it was switched off")
            && Contains(switchedOn.output, "starts again at stage 'second'")
            && Contains(switchedOn.output, "Curriculum stage 2/2 'second'")
            && PublishedCurriculum(project).at("stage") == "second"
            && PublishedCurriculum(project).at("stage_start_update") == 5 && updates() == 6,
        "a plan changed while it was switched off starts again at the stage reached, not at the first: " + switchedOn.output);

    // A stage named on the command line wins; a stage that no longer exists sends back to the first.
    WriteCurriculum(project, Json::array({UpdateStage("first", 2), UpdateStage("second", 70)}));
    Outcome const named = Run("train --updates 1 --restart-curriculum --curriculum-stage first" + at);
    Check(named.code == 0 && Contains(named.output, "starts again at stage 'first'")
            && PublishedCurriculum(project).at("stage") == "first",
        "--curriculum-stage still names the stage to start again at: " + named.output);
    WriteCurriculum(project, Json::array({UpdateStage("alpha", 50), UpdateStage("beta", 50)}));
    Outcome const renamed = Run("train --updates 1 --restart-curriculum" + at);
    Check(renamed.code == 0 && Contains(renamed.output, "starts again at stage 'alpha'")
            && Contains(renamed.output, "Curriculum stage 1/2 'alpha'") && PublishedCurriculum(project).at("stage") == "alpha",
        "without a stage of the name reached, the changed plan starts at its first stage: " + renamed.output);
    Json const status = ReadJson(statusFile);
    Check(status.at("stage") == "alpha" && status.at("index") == 0, "the status names the stage of the restart: " + status.dump());

    // A file that is not JSON: the refusal names the file, as for the other files of a project.
    std::string const kept = ReadText(project / "curriculum.json");
    std::ofstream(project / "curriculum.json") << "{ \"schema\": \"ppokit.curriculum/1\",\n  \"stages\": [ ,,, ]\n}\n";
    Outcome const broken = Run("train --updates 1" + at);
    auto const failure = ppokit::editor::ExplainFailure("Train", broken.code, Lines(broken.output), project);
    Check(broken.code == 1 && Contains(broken.output, "curriculum.json: invalid JSON: ")
            && failure.cause == ppokit::editor::FailureCause::UnreadableFile && failure.detail == "curriculum.json"
            && Contains(failure.text, "line 2") && !Contains(failure.text, "json.exception") && updates() == 8,
        "a curriculum file that is not JSON is refused with its name and the line: " + broken.output + " / " + failure.text);
    std::ofstream(project / "curriculum.json") << kept;
}

/**
 * @brief A completed curriculum trains nothing more and says so, also after a pause; a stage
 *        appended to it is the one that trains, not the stages already passed.
 */
void CompletedCurriculumSaysNothingIsLeft(fs::path const& root)
{
    fs::path const project = MakeProject(root / "completed-curriculum", 100.0);
    WriteCurriculum(project, Json::array({UpdateStage("first", 1), UpdateStage("second", 1)}));
    std::string const at = " --project \"" + project.string() + "\"";
    auto const updates = [&project] {
        return ppokit::artifacts::ReadArtifactHeader(project / "checkpoints" / "latest.ppokit").updates;
    };
    Outcome const completed = Run("train --updates 5 --fresh" + at);
    Check(completed.code == 0 && Contains(completed.output, "curriculum ended the training at update 2") && updates() == 2
            && Contains(completed.output, "Done. "),
        "the curriculum completes at update 2: " + completed.output);

    Outcome const again = Run("train --updates 5" + at);
    Check(again.code == 0 && Contains(again.output, "The curriculum is completed: nothing is left to train.")
            && Contains(again.output, "change a stage of curriculum.json or train with --no-curriculum")
            && !Contains(again.output, "Training '") && !Contains(again.output, "Done.") && updates() == 2,
        "a Train on a completed curriculum says that nothing is left to train, with exit code 0 as before: " + again.output);
    Outcome const goal = Run("train --updates 5 --until-curriculum" + at);
    Check(goal.code == 0 && Contains(goal.output, "nothing is left to train") && updates() == 2,
        "--until-curriculum on a completed curriculum says the same: " + goal.output);

    // Switched off, trained further, switched on again: the curriculum is still completed.
    SwitchCurriculum(project, false);
    Outcome const standard = Run("train --updates 1" + at);
    SwitchCurriculum(project, true);
    Outcome const switchedOn = Run("train --updates 5" + at);
    Check(standard.code == 0 && switchedOn.code == 0 && Contains(switchedOn.output, "Curriculum switched on again")
            && Contains(switchedOn.output, "The curriculum is completed: nothing is left to train.")
            && !Contains(switchedOn.output, "Done.") && updates() == 3,
        "after a pause a completed curriculum does not end without a word: " + switchedOn.output);

    // A stage appended to a completed curriculum: the stages already passed are not trained again.
    WriteCurriculum(project, Json::array({UpdateStage("first", 1), UpdateStage("second", 1), UpdateStage("third", 2)}));
    Outcome const appended = Run("train --updates 10 --restart-curriculum" + at);
    Check(appended.code == 0 && Contains(appended.output, "starts again at stage 'third'")
            && Contains(appended.output, "Curriculum stage 3/3 'third'")
            && Contains(appended.output, "curriculum ended the training at update 5") && updates() == 5
            && Contains(appended.output, "Done. "),
        "a stage appended to a completed curriculum is the one that trains: " + appended.output);
    // The last stage itself changed: it is the one that trains again.
    WriteCurriculum(project, Json::array({UpdateStage("first", 1), UpdateStage("second", 1), UpdateStage("third", 3)}));
    Outcome const lastChanged = Run("train --updates 10 --restart-curriculum" + at);
    Check(lastChanged.code == 0 && Contains(lastChanged.output, "starts again at stage 'third'")
            && Contains(lastChanged.output, "curriculum ended the training at update 8") && updates() == 8,
        "a completed curriculum whose last stage changed trains that stage again: " + lastChanged.output);
}

/**
 * @brief `--best` (or `--model BEST`) for a suite that keeps no BEST of its own loads the one
 *        BEST of the project and says whose it is; it is refused, with their names, when
 *        several suites have one, and "no BEST policy yet" is said only when there is none.
 */
void BestOfTheProjectForASuiteWithoutOne(fs::path const& root)
{
    fs::path const project = MakeProject(root / "best-of-the-project", 100.0);
    WriteSuite(project, "validation", ">= 0", 2);
    WriteSuite(project, "smoke", ">= 0", 1000, {}, false);
    std::string const at = " --project \"" + project.string() + "\"";

    Outcome const none = Run("eval --best --suite smoke" + at);
    Check(none.code == 1 && Contains(none.output, "no BEST policy yet in ") && Contains(none.output, " for suite 'smoke'"),
        "before any BEST the refusal is the one the Studio knows: " + none.output);

    Outcome const trained = Run("train --updates 2 --fresh" + at);
    Check(trained.code == 0 && fs::exists(project / "checkpoints" / "best" / "validation.json"),
        "the training keeps the BEST of 'validation': " + trained.output);
    fs::path const report = project / "checkpoints" / "evaluation_smoke.json";
    for (char const* const selection : {"--best", "--model BEST"})
    {
        fs::remove(report);
        Outcome const evaluated = Run(std::string("eval ") + selection + " --suite smoke" + at);
        Check(evaluated.code == 0 && Contains(evaluated.output, "Model BEST of 'validation'  ")
                && Contains(evaluated.output, "BEST of 'validation': update 2.") && fs::exists(report)
                && ReadJson(report).at("policy_role") == "BEST" && ReadJson(report).at("update") == 2,
            std::string("eval ") + selection + " of a suite that keeps no BEST evaluates the BEST of the project and says whose: "
                + evaluated.output);
    }
    Outcome const both = Run("eval --best" + at);
    Check(both.code == 0 && Contains(both.output, "Model BEST  ") && Contains(both.output, "Model BEST of 'validation'  ")
            && fs::exists(project / "checkpoints" / "evaluation_validation.json"),
        "eval --best of every suite: its own BEST for the suite that keeps one, the same for the other: " + both.output);
    Outcome const played = Run("play --episodes 1 --best --suite smoke" + at);
    Check(played.code == 0 && Contains(played.output, "Model BEST of 'validation'  "),
        "play --best of such a suite plays the BEST of the project: " + played.output);

    // A second suite has a BEST (left by an earlier version of the project): nothing is guessed.
    WriteSuite(project, "other", ">= 0", 1000, {}, false);
    Json manifest = ReadJson(project / "checkpoints" / "best" / "validation.json");
    manifest["suite"] = "other";
    WriteJson(project / "checkpoints" / "best" / "other.json", manifest);
    Outcome const several = Run("eval --best --suite smoke" + at);
    Check(several.code == 1 && Contains(several.output, "suite 'smoke' keeps no BEST and several suites have one ('other', 'validation')")
            && !Contains(several.output, "no BEST policy yet"),
        "with several BESTs the refusal names the suites that have one: " + several.output);
    fs::remove(project / "checkpoints" / "best" / "other.json");
    fs::remove(project / "eval" / "other.json");

    // The suite that keeps the BEST has none yet: for it, there is really none.
    fs::path const unpromoted = MakeProject(root / "best-not-yet", 100.0);
    WriteSuite(unpromoted, "validation", ">= 2", 1);
    WriteSuite(unpromoted, "smoke", ">= 0", 1000, {}, false);
    std::string const there = " --project \"" + unpromoted.string() + "\"";
    Outcome const failedGate = Run("train --updates 1 --fresh" + there);
    Outcome const noBest = Run("eval --best --suite smoke" + there);
    Check(failedGate.code == 0 && noBest.code == 1 && Contains(noBest.output, "no BEST policy yet in ")
            && Contains(noBest.output, " for suite 'smoke'"),
        "no BEST policy yet is said when the project really has none: " + noBest.output);
}

/** @brief The archived runs of a project (defined with the run-state tests below). */
std::vector<fs::path> Archives(fs::path const& project);

/** @brief SHA-256 of every file under `folder`, by path relative to it. */
std::map<std::string, std::string> Fingerprint(fs::path const& folder)
{
    std::map<std::string, std::string> files;
    for (fs::directory_entry const& entry : fs::recursive_directory_iterator(folder))
    {
        if (entry.is_regular_file())
        {
            files[entry.path().lexically_relative(folder).generic_string()] = ppokit::artifacts::Sha256OfFile(entry.path());
        }
    }
    return files;
}

/**
 * @brief A fresh run that is refused leaves the former run where it was: checkpoint, policy,
 *        BEST, journal and manifest, byte for byte, and no archive. Only a fresh run that
 *        starts archives the former one.
 */
void RefusedFreshRunKeepsTheFormerRun(fs::path const& root)
{
    fs::path const project = MakeProject(root / "refused-fresh", 100.0);
    std::string const at = " --project \"" + project.string() + "\"";
    WriteSuite(project, "campaign", ">= 0", 2);
    Json const plan = Json::array({{{"name", "only"}, {"payload", Json::object()},
        {"promotion", {{"source", "updates"}, {"updates", 100}}}}});
    WriteCurriculum(project, plan);
    Outcome const former = Run("train --updates 2 --fresh" + at);
    fs::path const checkpoints = project / "checkpoints";
    Check(former.code == 0 && fs::exists(checkpoints / "latest.ppokit") && fs::exists(checkpoints / "policy.ppokit")
            && fs::exists(checkpoints / "best" / "campaign.json") && fs::exists(checkpoints / "metrics.jsonl")
            && fs::exists(checkpoints / "generation.json"),
        "the former run has a checkpoint, a policy, a BEST, a journal and a manifest: " + former.output);
    std::map<std::string, std::string> const before = Fingerprint(checkpoints);

    auto const refused = [&](std::string const& arguments, std::string const& expected, std::string const& what) {
        Outcome const outcome = Run("train --fresh --updates 1 " + arguments + at);
        Check(outcome.code != 0 && Contains(outcome.output, expected), what + " is refused: " + outcome.output);
        Check(Fingerprint(checkpoints) == before && Archives(project).empty()
                && !Contains(outcome.output, "The former run is archived"),
            what + ": the former run is where it was, byte for byte, and nothing is archived");
    };

    // The curriculum file cannot be read as a plan.
    WriteJson(project / "curriculum.json", Json{{"schema", "ppokit.curriculum/1"}, {"id", "broken"}});
    refused("", "stages", "a curriculum without stages");
    // A stage that no evaluation of the project could ever pass, or whose rule is misspelt.
    WriteCurriculum(project, Json::array({{{"name", "only"},
        {"promotion", {{"source", "evaluation"}, {"suite", "campain"}, {"threshold", 1.0}}}}}));
    refused("", "stage 'only' waits for the evaluation suite 'campain'", "an evaluation suite the project does not have");
    WriteCurriculum(project, Json::array({{{"name", "only"},
        {"promotion", {{"source", "updates"}, {"updates", 100}, {"treshold", 1.0}}}}}));
    refused("", "stage 'only'.promotion.treshold: unknown key", "a misspelt promotion rule");
    WriteCurriculum(project, plan);
    // A stage that the plan does not have.
    refused("--curriculum-stage nowhere", "unknown --curriculum-stage 'nowhere'", "an unknown stage");
    refused("--curriculum-last-stage nowhere", "unknown --curriculum-last-stage 'nowhere'", "an unknown last stage");
    // The environment refuses to be created.
    std::ofstream(project / "refuse-creation.fixture").put('1');
    refused("", "refuses to start", "an environment that cannot be created");
    fs::remove(project / "refuse-creation.fixture");
    // An option that the configuration cannot honour.
    SwitchCurriculum(project, false);
    refused("--until-curriculum", "--until-curriculum requires", "--until-curriculum without a running curriculum");
    SwitchCurriculum(project, true);
    // An observer block that cannot be built.
    Json const network = ReadJson(project / "network.json");
    Json withoutLibrary = network;
    withoutLibrary["components"] = Json::array({(project / "missing_components").string()});
    WriteJson(project / "network.json", withoutLibrary);
    Outcome const observers = Run("train --fresh --updates 1" + at);
    Check(observers.code != 0 && Fingerprint(checkpoints) == before && Archives(project).empty(),
        "observers that cannot be built are refused and leave the former run in place: " + observers.output);
    WriteJson(project / "network.json", network);

    // The former run is still a coherent publication: it resumes as if nothing had been tried.
    Outcome const resumed = Run("train --updates 1" + at);
    Check(resumed.code == 0 && Contains(resumed.output, "Resuming from") && Contains(resumed.output, "at update 2")
            && ppokit::artifacts::ReadArtifactHeader(checkpoints / "latest.ppokit").updates == 3
            && Archives(project).empty(),
        "after the refusals the former run resumes from its own update: " + resumed.output);

    // A fresh run that starts takes its place, and the archive holds the former run complete.
    std::map<std::string, std::string> const formerRun = Fingerprint(checkpoints);
    Outcome const fresh = Run("train --fresh --updates 1" + at);
    std::vector<fs::path> const archives = Archives(project);
    Check(fresh.code == 0 && Contains(fresh.output, "The former run is archived in") && archives.size() == 1
            && ppokit::artifacts::ReadArtifactHeader(checkpoints / "latest.ppokit").updates == 1,
        "a fresh run that starts archives the former one: " + fresh.output);
    if (archives.size() == 1)
    {
        std::map<std::string, std::string> const archived = Fingerprint(archives.front());
        bool complete = true;
        for (char const* file : {"latest.ppokit", "policy.ppokit", "metrics.jsonl", "generation.json", "best/campaign.json"})
        {
            complete = complete && archived.count(file) != 0 && archived.at(file) == formerRun.at(file);
        }
        Check(complete, "the archive holds the former checkpoint, policy, journal, manifest and BEST, byte for byte");
    }
}

/** @brief A curriculum completed by an evaluation stops at that update and publishes its state. */
void CampaignEndsTraining(fs::path const& root)
{
    auto const project = MakeProject(root / "campaign-curriculum", 100.0);
    WriteSuite(project, "first", ">= 0", 2);
    WriteSuite(project, "second", ">= 0", 2, {}, false);
    WriteCurriculum(project, Json::array({{{"name", "evaluated"}, {"payload", Json::object()},
        {"promotion", {{"source", "evaluation"}, {"suite", "first"},
            {"metric", "reached.rate"}, {"threshold", 0.0}}}}}));
    auto const finished = Run("train --updates 10 --fresh --project \"" + project.string() + "\"");
    Check(finished.code == 0 && Contains(finished.output, "curriculum ended the training at update 2")
            && Contains(finished.output, "evaluation 'first' at update 2")
            && Contains(finished.output, "evaluation 'second' at update 2")
            && !Contains(finished.output, "update 3/"),
        "a campaign ends training without another rollout, even if a later campaign returns false: " + finished.output);
    auto const checkpoints = project / "checkpoints";
    auto const generation = ReadJson(checkpoints / "generation.json");
    auto const state = generation.at("state").get<std::string>();
    Check(generation.at("update") == 2 && Contains(state, "ppokit.curriculum-state/2")
            && Contains(state, "\\\"completed\\\":true")
            && ReadJson(checkpoints / "environment_state/2.json").at("state") == state,
        "the completed campaign's curriculum state is published at the same update");
    Check(ppokit::artifacts::ReadArtifactHeader(checkpoints / "latest.ppokit").updates == 2
            && ppokit::artifacts::Sha256OfFile(checkpoints / "latest.ppokit") == generation.at("training_sha256")
            && ppokit::artifacts::Sha256OfFile(checkpoints / "policy.ppokit") == generation.at("policy_sha256"),
        "the published generation retains both complete artifacts at update 2");
    auto const first = ReadJson(checkpoints / "best/first.json");
    Check(first.at("sha256") == generation.at("policy_sha256")
            && first.at("training_sha256") == generation.at("training_sha256")
            && first.at("environment_state") != generation.at("state"),
        "the BEST retains the original evaluation context, the actor bytes and the training checkpoint of its update");
    Check(ppokit::artifacts::Sha256OfFile(checkpoints / "best/policy.ppokit") == generation.at("policy_sha256")
            && ppokit::artifacts::Sha256OfFile(checkpoints / "best/training.ppokit") == generation.at("training_sha256"),
        "the BEST files hold the published policy and training checkpoint under their fixed names");
    Check(!fs::exists(checkpoints / "best/second.json"), "a suite that does not declare \"best\" keeps none");
}

/** @brief Campaigns during training, the BEST, --until-passed, eval of the suites and play --best. */
void Evaluations(fs::path const& root)
{
    fs::path const project = MakeProject(root / "evaluated", 100.0);
    std::string const at = " --project \"" + project.string() + "\"";
    WriteSuite(project, "campaign", ">= 0", 2);

    Outcome const trained = Run("train --updates 4 --fresh" + at);
    Check(trained.code == 0 && Contains(trained.output, "evaluation 'campaign' at update 2: 6 episodes, passed")
            && Contains(trained.output, "evaluation 'campaign' at update 4"),
        "campaigns run every 2 updates and after the last one: " + trained.output);
    // What a newcomer reads: one line about the run, and after "Done." the lines to copy next.
    // The project is named as it was given, between quotes when it is not a plain path.
    std::string const given = project.string().find_first_of(" \\:~()&") == std::string::npos
        ? project.string() : "\"" + project.string() + "\"";
    std::string const next = "\nNext:\n  evaluate it:  ppokit-run eval --project " + given
                             + "\n  play it:      ppokit-run play --project " + given + "\n";
    Check(Contains(trained.output, "Training environment seed ") && Contains(trained.output, ", checkpoint every 10.\n")
            && !Contains(trained.output, "budget "),
        "the line about the run says nothing of how its updates are counted: " + trained.output);
    Check(trained.output.size() > next.size()
            && trained.output.compare(trained.output.size() - next.size(), next.size(), next) == 0,
        "a finished training ends with the lines that evaluate and play it: " + trained.output);
    ppokit::runtime::RunLog const log = ppokit::runtime::LoadRunLog(project / "checkpoints" / "metrics.jsonl");
    Check(log.evaluations.size() == 2 && log.evaluations[0].update == 2 && log.evaluations[0].promoted
            && log.evaluations[0].episodes == 6,
        "the journal records the campaigns, the first one becoming the BEST");
    bool aggregates = false;
    for (auto const& [name, value] : log.evaluations[0].metrics)
    {
        aggregates = aggregates || (name == "distance.mean" && value >= 0.0);
    }
    Check(aggregates, "the campaign reports the aggregates of the episode metrics");
    Json const best = ReadJson(project / "checkpoints" / "best" / "campaign.json");
    Check(best.at("report").at("policy_sha256") == best.at("sha256"),
        "the training campaign reports the digest of the actor promoted to BEST");
    Check(best.at("suite") == "campaign" && fs::exists(project / "checkpoints" / "best" / best.at("policy").get<std::string>()),
        "the BEST manifest names a policy kept beside it");
    fs::path const bestTraining = project / "checkpoints" / "best" / best.at("training").get<std::string>();
    Check(ppokit::artifacts::Sha256OfFile(bestTraining) == best.at("training_sha256")
            && ppokit::artifacts::ReadArtifactHeader(bestTraining).kind == ppokit::artifacts::ArtifactKind::Training
            && ppokit::artifacts::ReadArtifactHeader(bestTraining).updates == best.at("update"),
        "the BEST keeps the training checkpoint of its update: networks and optimizers");

    Outcome const goal = Run("train --updates 6 --until-passed campaign" + at);
    Check(goal.code == 0 && Contains(goal.output, "Suite 'campaign' passed at update 6"),
        "--until-passed ends the training at the first passing campaign: " + goal.output);
    Check(Contains(goal.output, ", checkpoint saved." + next),
        "a training that passed its suite says what to do next: " + goal.output);

    WriteSuite(project, "unreachable", ">= 0", 1, ">= 2", false);
    Outcome const unreached = Run("train --updates 1 --until-passed unreachable" + at);
    Check(unreached.code == 3 && Contains(unreached.output, "goal not reached") && !Contains(unreached.output, "Next:"),
        "a campaign that passes its gates but not its goal does not end the training: " + unreached.output);
    fs::remove(project / "eval" / "unreachable.json");
    {
        // A suite kept for the final check (it does not run during training) is the one to evaluate on.
        WriteSuite(project, "final", ">= 0", 1, {}, false);
        Json final = ReadJson(project / "eval" / "final.json");
        final.erase("during_training");
        WriteJson(project / "eval" / "final.json", final);
        Outcome const confirmed = Run("train --updates 1" + at);
        Check(confirmed.code == 0
                && Contains(confirmed.output, "\nNext:\n  evaluate it:  ppokit-run eval --project " + given + " --suite final\n"),
            "the suite of the final check is the one the next line evaluates on: " + confirmed.output);
        Outcome const checked = Run("eval --suite final" + at);
        Check(checked.code == 0, "that line works as printed: " + checked.output);
        fs::remove(project / "eval" / "final.json");
        fs::remove(project / "checkpoints" / "evaluation_final.json");
    }

    Outcome const budget = Run("train --updates 100000000 --max-seconds 1 --evaluate-every 1000000" + at);
    Check(budget.code == 0 && Contains(budget.output, "Time budget of 1 s spent")
            && Contains(budget.output, "evaluation 'campaign'"),
        "--max-seconds ends the training like a last update, campaigns included: "
            + budget.output.substr(budget.output.size() > 400 ? budget.output.size() - 400 : 0));

    WriteSuite(project, "impossible", ">= 2", 1, {}, false);
    Outcome const never = Run("train --updates 1 --until-passed impossible" + at);
    Check(never.code == 3 && Contains(never.output, "did not pass"), "a goal never reached exits with 3: " + never.output);

    Outcome const evaluated = Run("eval --suite campaign" + at);
    Check(evaluated.code == 0 && fs::exists(project / "checkpoints" / "evaluation_campaign.json"),
        "eval runs a suite and writes its report: " + evaluated.output);
    {
        // The model, in the two lines the Studio reads; no path of a library, and no label without a value.
        std::size_t const model = evaluated.output.find("Model LATEST  ");
        std::size_t const digest = evaluated.output.find("\nSHA-256 ", model == std::string::npos ? 0 : model);
        std::size_t const end = digest == std::string::npos ? digest : evaluated.output.find('\n', digest + 1);
        std::string const line = end == std::string::npos ? std::string() : evaluated.output.substr(digest + 1, end - digest - 1);
        Check(model != std::string::npos && !line.empty() && Contains(line, "  update ") && line.back() != ' '
                && evaluated.output.find('\n', model) == digest
                && !Contains(evaluated.output, "\nEnvironment ") && !Contains(evaluated.output, "\nNetwork "),
            "eval names the model in two lines: " + evaluated.output);
    }
    Outcome const failed = Run("eval --suite impossible" + at);
    Check(failed.code == 3 && Contains(failed.output, "not passed"), "eval exits with 3 when a gate fails");
    Outcome const unknown = Run("eval --suite nothing" + at);
    Check(unknown.code == 2 && Contains(unknown.output, "no evaluation suite 'nothing'") && Contains(unknown.output, "Available: "),
        "an unknown suite is a usage error that names the others: " + unknown.output);

    Outcome const best_played = Run("play --episodes 1 --best --suite campaign" + at);
    Check(best_played.code == 0 && Contains(best_played.output, "BEST of 'campaign'"),
        "play --best plays the BEST policy: " + best_played.output);

    // Selecting an actor must not silently expand the declared evaluation campaign.
    auto manifest = ReadJson(project / "project.json");
    manifest["program"]["evaluate"].push_back("--suite");
    manifest["program"]["evaluate"].push_back("campaign");
    manifest["program"]["inference"].push_back("--suite");
    manifest["program"]["inference"].push_back("campaign");
    WriteJson(project / "project.json", manifest);
    auto const unwantedReport = project / "checkpoints" / "evaluation_impossible.json";
    for (std::string const arguments : {"eval", "eval --model LATEST", "eval --policy checkpoints/policy.ppokit",
            "eval --best"})
    {
        fs::remove(unwantedReport);
        auto const result = Run(arguments + at);
        Check(result.code == 0 && !fs::exists(unwantedReport),
            arguments + " retains the project's evaluation suite: " + result.output);
    }
    auto const explicitSuite = Run("eval --model LATEST --suite impossible" + at);
    Check(explicitSuite.code == 3 && fs::exists(unwantedReport),
        "an explicit suite overrides the manifest independently of the policy");
    auto const declaredBest = Run("play --episodes 1 --best" + at);
    Check(declaredBest.code == 0 && Contains(declaredBest.output, "BEST of 'campaign'"),
        "explicit BEST uses the declared inference suite: " + declaredBest.output);

    // Without a selection, inference plays the BEST the project has; an explicit one is kept.
    auto const preferred = Run("play --episodes 1" + at);
    Check(preferred.code == 0 && Contains(preferred.output, "Model BEST"),
        "play without a selection plays the BEST: " + preferred.output);
    auto const latest = Run("play --episodes 1 --model LATEST" + at);
    Check(latest.code == 0 && Contains(latest.output, "Model LATEST"),
        "play --model LATEST still plays the latest policy: " + latest.output);
    auto const evaluatedLatest = Run("eval" + at);
    Check(evaluatedLatest.code == 0 && Contains(evaluatedLatest.output, "Model LATEST"),
        "eval without a selection keeps evaluating the latest policy: " + evaluatedLatest.output);

    // A project keeps one BEST: a second suite that ranks it is refused before anything runs.
    WriteSuite(project, "rival", ">= 0", 1);
    auto const rival = Run("play --episodes 1" + at);
    Check(rival.code != 0 && Contains(rival.output, "both declare \"best\""),
        "two suites that rank the BEST are refused: " + rival.output);
    fs::remove(project / "eval" / "rival.json");
}

/** @brief The environment states saved with the run, by update: their texts (episodes trained). */
std::map<std::uint64_t, std::uint64_t> SavedStates(fs::path const& project)
{
    std::map<std::uint64_t, std::uint64_t> states;
    fs::path const folder = project / "checkpoints" / "environment_state";
    if (!fs::exists(folder))
    {
        return states;
    }
    for (fs::directory_entry const& entry : fs::directory_iterator(folder))
    {
        Json const state = ReadJson(entry.path());
        std::string environment = state.at("state").get<std::string>();
        Json const envelope = Json::parse(environment, nullptr, false);
        if (envelope.is_object() && envelope.value("schema", std::string{}) == "ppokit.run-training-state/1")
            environment = envelope.at("environment").get<std::string>();
        states[state.at("update").get<std::uint64_t>()] = std::stoull(environment);
    }
    return states;
}

/** @brief The archives of former runs (checkpoints/archive/run-*). */
std::vector<fs::path> Archives(fs::path const& project)
{
    std::vector<fs::path> archives;
    fs::path const folder = project / "checkpoints" / "archive";
    if (fs::exists(folder))
    {
        for (fs::directory_entry const& entry : fs::directory_iterator(folder))
        {
            archives.push_back(entry.path());
        }
    }
    return archives;
}

/**
 * @brief The environment's training state follows the run (audit P0-03, P1-02): saved with
 *        each checkpoint, restored on resume, empty for a fresh run whose predecessor is
 *        archived, never mixed with the state of another checkpoint.
 */
void ConcurrentWriters(fs::path const& root)
{
    auto const first = MakeProject(root / "writer-a", 100.0);
    auto const other = MakeProject(root / "writer-b", 100.0);
    for (auto const& project : {first, other})
    {
        auto manifest = ReadJson(project / "project.json");
        manifest["checkpoints"] = {{"training", "../shared/latest.ppokit"},
            {"training_policy", "../shared/./policy.ppokit"}, {"policy", "deployed/eval.ppokit"}};
        WriteJson(project / "project.json", manifest);
        fs::create_directories(project / "deployed");
        std::ofstream(project / "deployed/eval.ppokit") << "protected";
    }
    auto const args = " --project \"" + first.string() + "\"";
    ppokit::ipc::Supervisor supervisor;
    auto owner = std::async(std::launch::async, [&] { return Run("train --fresh --updates 100000 --max-seconds 15 --control "
        + supervisor.Endpoint() + args); });
    auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (!fs::exists(first / "checkpoints/metrics.jsonl") && std::chrono::steady_clock::now() < deadline)
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    Check(Contains(Run("train --fresh --updates 1" + args).output, "writer lock"), "same project already owned");
    Check(Contains(Run("train --fresh --updates 1 --project \"" + other.string() + "\"").output, "writer lock"),
        "two project roots cannot overwrite shared model paths");
    Check(PollUntil(supervisor, [&] { return supervisor.Connected(); }), "the training handshake completes");
    Check(supervisor.SetRewards({17, {{0, -2.0}}}), "queue a reward edit");
    std::optional<ppokit::runtime::WeightAnswer> answer;
    Check(PollUntil(supervisor, [&] { answer = supervisor.TakeAnswer(); return answer.has_value(); })
        && answer->id == 17 && answer->applied, "the learner confirms the edit at an update boundary");
    supervisor.Request(ppokit::ipc::Command::Stop);
    Check(PollUntil(supervisor, [&] { return owner.wait_for(std::chrono::seconds(0)) == std::future_status::ready; }),
        "cooperative training stop finishes within its deadline");
    Check(owner.get().code == 0, "owner stops cleanly after refused competing writers");
    auto const stoppedAt = ReadJson(first / "checkpoints/generation.json").at("update").get<std::uint64_t>();
    Check(stoppedAt > 0 && ppokit::artifacts::ReadArtifactHeader(root / "shared/latest.ppokit").updates == stoppedAt,
        "a Stop arriving during collection publishes the completed update");

    for (auto const& project : {first, other})
    {
        std::string reference;
        std::ifstream(project / "deployed/eval.ppokit") >> reference;
        Check(reference == "protected", "fresh does not archive or overwrite deployed evaluation weights");
    }
}

void RunState(fs::path const& root)
{
    fs::path const project = MakeProject(root / "run_state", 100.0);
    std::string const at = " --project \"" + project.string() + "\"";
    WriteSuite(project, "campaign", ">= 0", 2);

    Check(Run("train --updates 3 --fresh" + at).code == 0, "a first run trains");
    auto const manifestPath = project / "checkpoints/best/campaign.json";
    auto const promotedBest = ReadJson(manifestPath);
    // A later promotion replaces the BEST files: keep this BEST whole to put it back below.
    auto const keptBest = project / "kept_best";
    fs::copy(project / "checkpoints/best", keptBest);
    auto const first = SavedStates(project);
    Check(first.size() == 1 && first.count(3) == 1 && first.at(3) > 0,
        "the environment state of the checkpoint's update is saved beside it, and only it");

    // An interruption between the state of a later save and its checkpoint leaves a state ahead.
    fs::copy_file(project / "checkpoints" / "environment_state" / "3.json",
        project / "checkpoints" / "environment_state" / "4.json");
    Json ahead = ReadJson(project / "checkpoints" / "environment_state" / "4.json");
    ahead["update"] = 4;
    ahead["state"] = "1000000";
    WriteJson(project / "checkpoints" / "environment_state" / "4.json", ahead);
    Outcome const resumed = Run("train --resume --updates 1" + at);
    auto const second = SavedStates(project);
    Check(resumed.code == 0 && second.size() == 1 && second.count(4) == 1 && second.at(4) > first.at(3)
            && second.at(4) < 1000000,
        "a resumed run continues the state of its own checkpoint's update: " + resumed.output);

    // Preserve an older BEST while the current checkpoint advances. A different state is opt-in.
    fs::remove_all(project / "checkpoints/best");
    fs::copy(keptBest, project / "checkpoints/best");
    Check(promotedBest.at("update").get<unsigned>() < 4, "the selected BEST predates latest");
    auto const reportPath = project / "checkpoints/evaluation_campaign.json";
    Check(Run("eval --best --suite campaign" + at).code == 0, "evaluate an older generation");
    auto report = ReadJson(reportPath);
    Check(report.at("policy_sha256") == promotedBest.at("sha256") && report.at("update") == promotedBest.at("update")
            && report.at("environment_state") == promotedBest.at("environment_state")
            && report.at("reward_weights") == promotedBest.at("reward_weights")
            && report.at("evaluation_suite_sha256").get<std::string>().size() == 64, "BEST carries its own state and digest");
    auto const overridePath = project / "override.json";
    WriteJson(overridePath, Json{{"state", "17"}});
    Check(Run("eval --best --suite campaign --environment-state \"" + overridePath.string() + "\"" + at).code == 0,
        "evaluate a BEST at another explicit difficulty");
    report = ReadJson(reportPath);
    Check(report.at("context_source") == "explicit" && report.at("environment_state") == "17"
            && report.at("policy_sha256") == promotedBest.at("sha256"), "override changes only the evaluation state");
    Outcome const fresh = Run("train --updates 1 --fresh" + at);
    auto const third = SavedStates(project);
    std::vector<fs::path> const archives = Archives(project);
    Check(fresh.code == 0 && Contains(fresh.output, "The former run is archived in") && archives.size() == 1,
        "a fresh run archives the former one: " + fresh.output);
    Check(third.size() == 1 && third.count(1) == 1 && third.at(1) < second.at(4),
        "a fresh run starts its environment state afresh");
    if (archives.size() == 1)
    {
        fs::path const archive = archives.front();
        Check(fs::exists(archive / "latest.ppokit") && fs::exists(archive / "policy.ppokit")
                && fs::exists(archive / "metrics.jsonl") && fs::exists(archive / "environment_state" / "4.json")
                && fs::exists(archive / "best" / "campaign.json"),
            "the archive keeps the former checkpoint, policy, journal, environment state and BEST");
        Check(ppokit::artifacts::ReadArtifactHeader(archive / "latest.ppokit").updates == 4,
            "the archived checkpoint is the former run's, untouched");
    }
    Json const best = ReadJson(project / "checkpoints" / "best" / "campaign.json");
    Check(best.at("update") == 1, "the BEST of the fresh run is its own, not the former run's");

    auto const generation = ReadJson(project / "checkpoints/generation.json");
    Check(generation.at("schema") == "ppokit.generation/2", "new publications include their reward coefficients");
    // The journal can be unavailable when an operator moves the complete generation for evaluation.
    fs::remove(project / "checkpoints/metrics.jsonl");
    auto const evaluation = Run("eval --suite campaign --policy checkpoints/latest.ppokit" + at);
    Check(evaluation.code == 0, "the actor in the current training checkpoint can be evaluated: " + evaluation.output);
    report = ReadJson(reportPath);
    Check(report.at("policy_sha256") == generation.at("training_sha256")
            && report.at("environment_state") == generation.at("state") && report.at("context_source") == "checkpoint",
        "the report identifies the selected training file and uses its published environment state");

    Check(report.at("reward_weights") == generation.at("reward_weights"),
        "evaluation uses the reward weights published with the loaded actor");
    auto damaged = generation;
    damaged.erase("reward_weights");
    WriteJson(project / "checkpoints/generation.json", damaged);
    Check(Run("train --resume --updates 1" + at).code != 0, "a native generation with missing weights is refused");
    WriteText(project / "checkpoints/generation.json", "{ cut");
    Outcome const cut = Run("train --resume --updates 1" + at);
    Check(cut.code != 0 && Contains(cut.output, "generation.json is damaged") && !Contains(cut.output, "parse_error"),
        "a damaged generation is named, with what to do: " + cut.output);
    WriteJson(project / "checkpoints/generation.json", generation);

    // A checkpoint and states of different runs are refused, not mixed.
    fs::rename(project / "checkpoints" / "environment_state" / "1.json",
        project / "checkpoints" / "environment_state" / "7.json");
    Json other = ReadJson(project / "checkpoints" / "environment_state" / "7.json");
    other["update"] = 7;
    WriteJson(project / "checkpoints" / "environment_state" / "7.json", other);
    Outcome const mixed = Run("train --updates 1" + at);
    Check(mixed.code != 0 && Contains(mixed.output, "no environment state of update 1"),
        "a checkpoint whose update has no saved state is not resumed: " + mixed.output);

    for (std::string const command : {"play", "eval"})
    {
        for (std::string const file : {"policy.ppokit", "latest.ppokit"})
        {
            Outcome const mixedAlias = Run(command + " --policy checkpoints/../checkpoints/" + file + at);
            Check(mixedAlias.code == 1 && Contains(mixedAlias.output, "no environment state of update"),
                command + " checks the generation of " + file + ": " + mixedAlias.output);
        }
    }

    // A checkpoint of an earlier ppokit-run, saved without any state or generation manifest.
    fs::remove(project / "checkpoints/generation.json");
    fs::remove_all(project / "checkpoints" / "environment_state");
    Outcome const former = Run("train --updates 1" + at);
    Check(former.code == 0 && Contains(former.output, "No environment state saved with this checkpoint")
            && SavedStates(project).count(2) == 1,
        "a checkpoint saved without a state resumes, and its next save has one: " + former.output);

    // Before the runner envelope, the single environment owned every key in the published text.
    for (auto const* name : {"generation.json", "environment_state/2.json"})
    {
        auto const file = project / "checkpoints" / name;
        auto record = ReadJson(file);
        record["state"] = R"({"competition":"season-1"})";
        WriteJson(file, record);
    }
    Outcome const legacy = Run("train --resume --updates 1" + at);
    Check(legacy.code == 0 && SavedStates(project).count(3) == 1,
        "an opaque environment state can name a competition without enabling self-play: " + legacy.output);
}

/**
 * @brief A fresh run archives the BEST and what earlier stores left beside it, once, even after
 *        overlapping suites were renamed or removed.
 * @details Earlier ppokit-run versions kept one BEST per suite, each policy named by its content:
 *          such manifests and generations may still be in best/ next to the fixed-name BEST.
 */
void FreshAfterSuiteEdits(fs::path const& root)
{
    auto const project = MakeProject(root / "fresh_suites", 100.0);
    auto const command = "train --fresh --updates 1 --project \"" + project.string() + "\"";
    WriteSuite(project, "approach", ">= 0", 1);
    WriteSuite(project, "approach_wind", ">= 0", 1, {}, false);
    Check(Run(command).code == 0, "train the project, the suite 'approach' ranking its BEST");
    auto const best = project / "checkpoints/best";
    Json const current = ReadJson(best / "approach.json");
    Check(current.at("policy") == "policy.ppokit" && current.at("training") == "training.ppokit",
        "the BEST is kept under its fixed names");
    // Stores of two other suites as an earlier version left them: a generation named by its
    // content for a suite that still exists, one with a historical extension for a removed suite.
    auto const formerStore = [&](std::string const& suite, std::string const& policyName) {
        fs::copy_file(best / "policy.ppokit", best / policyName);
        Json manifest = current;
        manifest["suite"] = suite;
        manifest["policy"] = policyName;
        manifest.erase("training");
        manifest.erase("training_sha256");
        WriteJson(best / (suite + ".json"), manifest);
        return manifest;
    };
    std::string const digits = current.at("sha256").get<std::string>().substr(0, 16);
    formerStore("approach_wind", "approach_wind_1_" + digits + ".ppokit");
    Json const retired = formerStore("retired", "retired_1_" + digits + ".policy");
    // An older generation of the removed suite, and a file that only looks like one (no digest).
    std::string const olderGeneration = "retired_0_" + digits + ".policy";
    fs::copy_file(best / "policy.ppokit", best / olderGeneration);
    fs::copy_file(best / "policy.ppokit", best / "retired_0.policy");
    // Older, externally managed gate winners and unrelated files share the parent directory.
    fs::create_directories(best / "2v2");
    WriteJson(best / "2v2/champion.json", Json{{"owner", "native"}});
    std::ofstream(best / "approach_notes.txt") << "operator notes";
    std::ofstream(best / "approach_1.txt") << "operator notes from update 1";
    WriteJson(best / "operator.json", Json{{"owner", "operator"}});
    auto const fresh = Run(command);
    auto const archives = Archives(project);
    Check(fresh.code == 0 && archives.size() == 1,
        "fresh start succeeds with two suite names sharing a prefix: " + fresh.output);
    if (archives.size() != 1) return;
    auto const archived = archives.front() / "best";
    for (auto const* suite : {"approach", "approach_wind", "retired"})
    {
        auto const manifest = ReadJson(archived / (std::string(suite) + ".json"));
        Check(fs::is_regular_file(archived / manifest.at("policy").get<std::string>()),
            "each former BEST is archived with the exact file its manifest names");
    }
    Check(fs::is_regular_file(archived / "training.ppokit"), "the training checkpoint of the BEST is archived with it");
    Check(fs::is_regular_file(archived / olderGeneration), "older generations retain their historical extension");
    Check(ReadJson(archived / "retired.json") == retired && !fs::exists(best / "retired.json")
            && !fs::exists(best / retired.at("policy").get<std::string>()),
        "a removed suite cannot bring the previous run's BEST back when it is reintroduced");
    Check(ReadJson(best / "approach.json").at("update") == 1
            && ppokit::artifacts::Sha256OfFile(best / "policy.ppokit") == ReadJson(best / "approach.json").at("sha256"),
        "the fresh run has its own BEST under the fixed names");
    Check(fs::is_regular_file(best / "2v2/champion.json") && fs::is_regular_file(best / "approach_notes.txt")
            && fs::is_regular_file(best / "operator.json") && fs::is_regular_file(best / "approach_1.txt")
            && fs::is_regular_file(best / "retired_0.policy"),
        "native champions, operator notes and files without a digest remain in place even if their name contains an update");
}

/**
 * @brief After the kind of an action changes in task.json (the Studio's Task page), nothing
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
 * @brief The team_line project: three agent rows, two agents present (one leaves during
 *        each episode), its networks only in the team DLL (no network.json), one suite.
 * @param maximumAgents task.json "agents" max (3 matches the DLLs).
 */
fs::path MakeTeamProject(fs::path const& folder, std::size_t maximumAgents)
{
    fs::create_directories(folder);
    Json task = ReadJson(PPOKIT_TEAM_LINE_TASK);
    task["agents"]["max"] = maximumAgents;
    WriteJson(folder / "task.json", task);
    Json project;
    project["schema"] = "ppokit.project/1";
    project["name"] = "team_line";
    project["libraries"] = {{"environment", PPOKIT_TEAM_LINE_ENVIRONMENT}, {"network", PPOKIT_TEAM_LINE_NETWORK}};
    project["program"] = {{"executable", "ppokit-run"}, {"train", {"train", "--project", "{project}"}},
        {"evaluate", {"eval", "--project", "{project}"}}, {"inference", {"play", "--project", "{project}"}}};
    WriteJson(folder / "project.json", project);
    Json suite;
    suite["schema"] = "ppokit.eval/1";
    suite["suite"] = "line";
    suite["seeds"] = {{"first", 11}, {"count", 2}};
    suite["episodes"] = 2;
    // begin_step comes before every step but an episode's first: "begun" is 0 in every episode.
    suite["gates"] = {{"reached.rate", ">= 0"}, {"begun.mean", "<= 0"}};
    suite["during_training"] = {{"every_updates", 2}};
    suite["best"] = Json::array({{{"metric", "reached.rate"}, {"prefer", "higher"}}});
    fs::create_directories(folder / "eval");
    WriteJson(folder / "eval" / "line.json", suite);
    return folder;
}

/** @brief First word and update count of a team_line state file. */
std::pair<std::string, std::uint64_t> ReadTeamState(fs::path const& file)
{
    std::ifstream in(file);
    std::string tag;
    double gain = 0.0;
    std::uint64_t updates = 0;
    in >> tag >> gain >> updates;
    return {tag, updates};
}

/** @brief ppokit-run with a team: training (saves between rollouts only), resume, campaigns, eval, play. */
void Team(fs::path const& root)
{
    fs::path const project = MakeTeamProject(root / "team", 3);
    std::string const at = " --project \"" + project.string() + "\"";

    Outcome const trained = Run("train --updates 3 --fresh" + at);
    Check(trained.code == 0 && Contains(trained.output, "update 3/3")
            && Contains(trained.output, "evaluation 'line' at update 2: 4 episodes, passed"),
        "ppokit-run trains a team and runs its campaigns: " + trained.output);
    if (trained.code != 0) return;
    auto const [trainingTag, trainingUpdates] = ReadTeamState(project / "checkpoints" / "latest.ppokit");
    auto const [policyTag, policyUpdates] = ReadTeamState(project / "checkpoints" / "policy.ppokit");
    Check(trainingTag == "team_line_training" && trainingUpdates == 3 && policyTag == "team_line_policy"
            && policyUpdates == 3,
        "the team DLL saved its training state and policy in its own format at update 3");
    ppokit::runtime::RunLog const log = ppokit::runtime::LoadRunLog(project / "checkpoints" / "metrics.jsonl");
    std::size_t episodes = 0;
    bool sawBoundedReturn = false;
    for (auto const& update : log.updates)
    {
        episodes += update.rewards.episodes;
        if (update.rewards.episodes && update.rewards.channels.size() == 2)
        {
            auto const channelSum = update.rewards.channels[0].episodeMean + update.rewards.channels[1].episodeMean;
            sawBoundedReturn = sawBoundedReturn || std::abs(channelSum - update.rewards.episodeReturnMean) > 1e-6;
        }
    }
    Check(sawBoundedReturn, "the CLI journals the bounded team-line reward fed to the learner");
    Check(log.updates.size() == 3 && log.header.channels.size() == 2 && episodes > 0 && log.evaluations.size() == 2
            && log.evaluations[0].promoted,
        "the journal has the team's updates, episodes and campaigns, the first one the BEST");
    bool teamMetrics = false;
    for (auto const& [name, value] : log.updates[0].ppo)
    {
        teamMetrics = teamMetrics || (name == "learnable_rows" && value == 16.0);
    }
    bool teamSettings = false;
    for (auto const& [name, value] : log.header.settings)
    {
        teamSettings = teamSettings || (name == "gamma" && value == 0.5);
    }
    Check(teamMetrics && teamSettings, "the journal has the team learner's own metrics and settings");
    Check(log.probes.size() == 2 && log.probes[0].update == 2 && log.probes[0].network == "actor"
            && log.probes[1].network == "critic" && log.probes[0].blocks.size() == 1,
        "the journal has the probes of the updates the team learner probed");

    Outcome const resumed = Run("train --resume --updates 1" + at);
    Check(resumed.code == 0 && Contains(resumed.output, "Resuming from") && Contains(resumed.output, "update 4/4"),
        "a team's training resumes: " + resumed.output);
    Outcome const until = Run("train --until-update 5" + at);
    Check(until.code == 0 && Contains(until.output, "update 5/5") && !Contains(until.output, "update 6"),
        "--until-update trains up to an absolute update: " + until.output);
    Outcome const reached = Run("train --until-update 5" + at);
    Check(reached.code == 0 && !Contains(reached.output, "update 6"), "--until-update past the target trains no more");

    Outcome const evaluated = Run("eval" + at);
    Check(evaluated.code == 0 && Contains(evaluated.output, "evaluation 'line' at update 5: 4 episodes, passed")
            && fs::exists(project / "checkpoints" / "evaluation_line.json"),
        "eval plays the team policy, whose file is the DLL's own: " + evaluated.output);

    Outcome const played = Run("play --episodes 2 --best" + at);
    Check(played.code == 0 && Contains(played.output, "BEST of 'line'") && Contains(played.output, "episode 2:"),
        "play --best plays the team's BEST policy: " + played.output);

    // A policy file of the project's own, e.g. a production policy kept apart.
    fs::copy_file(project / "checkpoints" / "policy.ppokit", project / "production_policy.txt");
    Outcome const production = Run("eval --policy production_policy.txt" + at);
    Check(production.code == 0 && Contains(production.output, "evaluation 'line': 4 episodes"),
        "eval --policy evaluates a policy file named relative to the project: " + production.output);
    Outcome const both = Run("play --best --policy production_policy.txt" + at);
    Check(both.code == 2 && Contains(both.output, "select one of"), "--best and --policy together are refused");

    fs::path const changed = MakeTeamProject(root / "team_contract", 3);
    Json changedTask = ReadJson(changed / "task.json");
    changedTask["actions"]["move"]["bounds"] = {-0.5, 1.0};
    WriteJson(changed / "task.json", changedTask);
    Outcome const wrongContract = Run("train --updates 1 --project \"" + changed.string() + "\"");
    Check(wrongContract.code == 1 && Contains(wrongContract.output, "compiled task contract differs")
        && !fs::exists(changed / "checkpoints"), "same-sized incompatible task is refused before training");

    fs::path const mismatch = MakeTeamProject(root / "team_mismatch", 2);
    Outcome const refused = Run("train --updates 1 --project \"" + mismatch.string() + "\"");
    Check(refused.code == 1 && Contains(refused.output, "same sizes or agents"),
        "a task.json with another number of agents than the DLLs is refused: " + refused.output);
}

/** @brief A stage of the team_line curriculum: `present` agents at the start of its episodes. */
Json TeamStage(std::string const& name, std::size_t present, Json const& promotion)
{
    return Json{{"name", name}, {"payload", {{"present", present}}}, {"promotion", promotion}};
}

/**
 * @brief A curriculum stage that changes the team between two rollouts, as the BlueDefense
 *        stages do: the environment starts a new episode and the team learner is told, whether
 *        the stage changes at an update (budget) or after an evaluation campaign (promotion).
 * @details The team_line environment refuses a step after a stage without a new episode, and
 * its learner refuses a decision that is not the one it observed unless the episode restarted:
 * either omission fails the run.
 */
void TeamCurriculumChangesTheTeam(fs::path const& root)
{
    // At an update: two agents, then one (the team shrinks), then three (it grows).
    fs::path const budgeted = MakeTeamProject(root / "team_budget_curriculum", 3);
    Json const budget{{"source", "updates"}, {"updates", 2}};
    WriteCurriculum(budgeted, Json::array({TeamStage("pair", 2, budget), TeamStage("solo", 1, budget),
        TeamStage("trio", 3, budget)}));
    Outcome const byBudget = Run("train --until-curriculum --fresh --project \"" + budgeted.string() + "\"");
    Check(byBudget.code == 0 && Contains(byBudget.output, "Active stage 'solo'")
            && Contains(byBudget.output, "Active stage 'trio'")
            && Contains(byBudget.output, "curriculum ended the training at update 6"),
        "a team trains across update-budget stages of other team sizes: " + byBudget.output);
    if (byBudget.code == 0)
    {
        // Episodes cut by a stage change count for none: every journaled episode is a whole one.
        ppokit::runtime::RunLog const log = ppokit::runtime::LoadRunLog(budgeted / "checkpoints" / "metrics.jsonl");
        Check(log.updates.size() == 6, "the journal has the six updates of the three stages");
    }

    // After a campaign: one agent, then three.
    fs::path const promoted = MakeTeamProject(root / "team_evaluation_curriculum", 3);
    Json const evaluation{{"source", "evaluation"}, {"suite", "line"}, {"threshold", 1.0}};
    WriteCurriculum(promoted, Json::array({TeamStage("solo", 1, evaluation), TeamStage("trio", 3, evaluation)}));
    std::string const at = " --project \"" + promoted.string() + "\"";
    Outcome const oneStage = Run("train --fresh --curriculum-stage solo --one-curriculum-stage" + at);
    Json const status = ReadJson(promoted / "checkpoints" / "curriculum-status.json");
    Check(oneStage.code == 0 && Contains(oneStage.output, "The selected curriculum stage passed at update 2")
            && status.at("stage") == "trio" && PublishedCurriculum(promoted).at("stage") == "trio",
        "a promotion by evaluation is published with its status: " + oneStage.output);
    Outcome const byEvaluation = Run("train --until-curriculum --fresh" + at);
    Check(byEvaluation.code == 0 && Contains(byEvaluation.output, "Promoted by independent evaluation")
            && Contains(byEvaluation.output, "update 4  episodes")
            && Contains(byEvaluation.output, "curriculum ended the training at update 4")
            && ReadJson(promoted / "checkpoints" / "curriculum-status.json").at("completed") == true,
        "a team goes on training after a promotion by evaluation changed its size: " + byEvaluation.output);
}

/**
 * @brief eval --replay records the world groups of every step of the campaign beside its
 *        report; without the option nothing is written, and a task without world is refused.
 */
void EvaluationReplay(fs::path const& root)
{
    fs::path const project = MakeProject(root / "replay", 100.0);
    WriteSuite(project, "smoke", ">= 0", 1000);
    std::string const at = " --project \"" + project.string() + "\"";
    Check(Run("train --fresh --updates 2" + at).code == 0, "the reach project trains");
    fs::path const file = project / "checkpoints" / "evaluation_smoke.ppkr";
    Outcome const plain = Run("eval --suite smoke" + at);
    Check((plain.code == 0 || plain.code == 3) && !fs::exists(file), "without --replay no replay is written");
    Outcome const recorded = Run("eval --suite smoke --replay" + at);
    Check((recorded.code == 0 || recorded.code == 3) && Contains(recorded.output, "Replay of")
            && fs::exists(file),
        "eval --replay writes the replay beside the report: " + recorded.output);
    if (fs::exists(file))
    {
        std::vector<ppokit::view::ReplayFrame> const frames = ppokit::view::ReadReplay(file);
        fs::path const path = project / "checkpoints" / "evaluation_smoke.json";
        Json const report = ReadJson(path);
        auto const digest = ppokit::artifacts::Sha256OfFile(path);
        auto const policy = report.at("policy_sha256").get<std::string>();
        auto const problem = [&](std::string const& model) {
            return ppokit::editor::EvaluationReplayProblem(path, digest, model);
        };
        Check(problem(policy).empty(), "Watch accepts the recording of this exact campaign");
        auto const opened = ppokit::schema::LoadProject(project);
        auto const record = ppokit::editor::EvaluationRecordingArguments(opened, "smoke", digest);
        Check(std::find(record.begin(), record.end(), "--replay") != record.end()
                && record.back() == opened.Policy().u8string(), "Record plays the same policy file");
        WriteSuite(project, "smoke", ">= 0.9", 1000);
        bool refused = false;
        try { (void)ppokit::editor::EvaluationRecordingArguments(opened, "smoke", digest); }
        catch (std::runtime_error const& error) { refused = Contains(error.what(), "suite"); }
        Check(refused && ppokit::artifacts::Sha256OfFile(path) == digest, "a changed suite cannot replace the report");
        Check(!problem(std::string(64, '0')).empty(), "Watch refuses another model");
        Check(!ppokit::editor::EvaluationReplayProblem(path, "older report", policy).empty(),
            "Watch refuses a report replaced since the list was drawn");
        std::size_t steps = 0;
        for (Json const& episode : report.at("episodes")) steps += episode.at("length").get<std::size_t>();
        std::size_t const episodes = report.at("episodes").size();
        Check(!frames.empty() && frames.size() == steps + episodes,
            "the replay holds the first state and every step of every episode");
        Check(frames.front().episode == 0 && frames.front().step == 0 && frames.back().episode == episodes - 1,
            "frames name their episode and their step");
        std::vector<unsigned char> bytes;
        frames.back().Unpack(bytes);
        auto const frame = ppokit::view::ReadFrame(bytes.data(), bytes.size());
        Check(frame && frame->agents == 1 && frame->ports.size() == 2 && frame->ports[0].name == "agent"
                && frame->ports[1].name == "target" && frame->ports[1].size == 2,
            "a frame carries the world groups of task.json under their names");
        std::ofstream(file, std::ios::binary | std::ios::app) << "another recording";
        Check(!problem(policy).empty(), "Watch refuses a different replay with the right filename");
        fs::remove(file);
        Check(!problem(policy).empty(), "Watch offers to record a missing replay");
    }
    Outcome const elsewhere = Run("play --episodes 1 --replay" + at);
    Check(elsewhere.code == 2 && Contains(elsewhere.output, "--replay applies only to eval"),
        "--replay is an option of eval: " + elsewhere.output);
    // The team_line task declares no world: there is nothing to record.
    fs::path const team = MakeTeamProject(root / "replay_without_world", 3);
    std::string const teamAt = " --project \"" + team.string() + "\"";
    Check(Run("train --fresh --updates 2" + teamAt).code == 0, "the team project trains");
    Outcome const noWorld = Run("eval --replay" + teamAt);
    Check(noWorld.code == 2 && Contains(noWorld.output, "this task declares none"),
        "a task without world section cannot be replayed: " + noWorld.output);
}

/**
 * @brief play and eval play the stage they are asked (--curriculum-stage NAME), whatever the
 *        stage the training run stands at; the other curriculum options stay training options.
 */
void PlayAndEvalAtAStage(fs::path const& root)
{
    fs::path const project = MakeTeamProject(root / "team_stage_selection", 3);
    Json const budget{{"source", "updates"}, {"updates", 1000}};
    // The last stage asks for more agents than the environment holds: it refuses it by name.
    WriteCurriculum(project, Json::array({TeamStage("solo", 1, budget), TeamStage("trio", 3, budget),
        TeamStage("crowd", 99, budget)}));
    std::string const at = " --project \"" + project.string() + "\"";
    Outcome const trained = Run("train --fresh --updates 2" + at);
    Check(trained.code == 0 && PublishedCurriculum(project).at("stage") == "solo",
        "the training run stands at its first stage: " + trained.output);
    Outcome const played = Run("play --episodes 1 --curriculum-stage trio" + at);
    Check(played.code == 0 && Contains(played.output, "Curriculum stage 'trio' selected")
            && Contains(played.output, "mean return over 1 episodes"),
        "play plays the stage it is asked: " + played.output);
    Outcome const evaluated = Run("eval --curriculum-stage trio" + at);
    Check((evaluated.code == 0 || evaluated.code == 3) && Contains(evaluated.output, "Curriculum stage 'trio' selected")
            && Contains(evaluated.output, "4 episodes"),
        "eval plays its campaign at the stage it is asked: " + evaluated.output);
    auto const reported = [&project] { return ReadJson(project / "checkpoints" / "evaluation_line.json"); };
    Json const stage = reported().value("curriculum", Json::object());
    Check(stage.value("name", "") == "trio" && stage.value("stage", 0) == 1,
        "the report says at which stage it was played");
    Outcome const unstaged = Run("eval" + at);
    Check(Contains(unstaged.output, "No curriculum stage applied") && !reported().contains("curriculum"),
        "and records none when none is applied: " + unstaged.output);
    Check(PublishedCurriculum(project).at("stage") == "solo", "playing a stage leaves the training run where it stands");
    Outcome const refused = Run("play --episodes 1 --curriculum-stage crowd" + at);
    Check(refused.code != 0 && Contains(refused.output, "crowd"),
        "the stage reaches the environment, which refuses a payload it cannot play: " + refused.output);
    Outcome const unknown = Run("eval --curriculum-stage nowhere" + at);
    Check(unknown.code == 2 && Contains(unknown.output, "unknown --curriculum-stage 'nowhere'"),
        "an unknown stage is refused by name: " + unknown.output);
    Outcome const trainingOption = Run("play --until-curriculum" + at);
    Check(trainingOption.code == 2 && Contains(trainingOption.output, "curriculum options apply only to train"),
        "the other curriculum options still apply only to train: " + trainingOption.output);
    // Without a curriculum the option has nothing to read.
    fs::path const plain = MakeTeamProject(root / "team_without_curriculum", 3);
    std::string const plainAt = " --project \"" + plain.string() + "\"";
    Check(Run("train --fresh --updates 2" + plainAt).code == 0, "a project without curriculum trains");
    Outcome const noCurriculum = Run("play --episodes 1 --curriculum-stage solo" + plainAt);
    Check(noCurriculum.code == 2 && Contains(noCurriculum.output, "needs a curriculum declared by project.json"),
        "without a declared curriculum the option is refused: " + noCurriculum.output);
}

/** @brief The reach project of MakeProject, collecting from `environments` environments of `library`. */
fs::path MakeEnvironmentsProject(fs::path const& folder, std::size_t environments,
    std::string const& library = PPOKIT_REACH_ENVIRONMENT)
{
    fs::path const project = MakeProject(folder, 100.0);
    Json training = ReadJson(project / "training.json");
    training["ppo"]["environments"] = environments;
    WriteJson(project / "training.json", training);
    Json manifest = ReadJson(project / "project.json");
    manifest["libraries"]["environment"] = library;
    WriteJson(project / "project.json", manifest);
    return project;
}

/** @brief A checkpoint without what differs from one run to the next: the creation time of its header. */
std::string CheckpointWithoutDate(fs::path const& path)
{
    auto header = ppokit::artifacts::ReadArtifactHeader(path);
    header.created.clear();
    return ppokit::artifacts::HeaderLine(header) + CheckpointBody(path);
}

/** @brief The events of a run journal without their wall-clock measures (elapsed_s, timing). */
std::vector<std::string> JournalEvents(fs::path const& project)
{
    std::ifstream journal(project / "checkpoints" / "metrics.jsonl");
    std::vector<std::string> events;
    for (std::string line; std::getline(journal, line);)
    {
        Json event = Json::parse(line);
        event.erase("elapsed_s");
        event.erase("timing");
        events.push_back(event.dump());
    }
    return events;
}

/**
 * @brief Whether two training runs produced the same thing: learner and policy (weights,
 *        optimizers, generator, update count), published state and reward weights, journal.
 */
bool SameRun(fs::path const& first, fs::path const& second)
{
    for (char const* file : {"latest.ppokit", "policy.ppokit"})
    {
        if (CheckpointWithoutDate(first / "checkpoints" / file) != CheckpointWithoutDate(second / "checkpoints" / file))
            return false;
    }
    Json const published = ReadJson(first / "checkpoints" / "generation.json");
    Json const other = ReadJson(second / "checkpoints" / "generation.json");
    return published.at("state") == other.at("state") && published.at("reward_weights") == other.at("reward_weights")
        && published.at("update") == other.at("update") && JournalEvents(first) == JournalEvents(second);
}

/** @brief Single-agent graph probes are opt-in per invocation and use absolute update numbers. */
void SingleAgentProbes(fs::path const& root)
{
    auto fixture = [&](char const* name) {
        auto const project = MakeProject(root / name, 100.0);
        auto training = ReadJson(project / "training.json");
        training["ppo"]["rollout_steps"] = 32;
        training["ppo"]["minibatch"] = 16;
        training["probes"]["every"] = 1; // A legacy configuration alone must not enable new journal events.
        WriteJson(project / "training.json", training);
        return project;
    };
    auto const plain = fixture("probes-off");
    auto const sampled = fixture("probes-on");
    auto const at = [](fs::path const& project) { return " --project \"" + project.string() + "\""; };
    auto const runPair = [&](std::string const& args, std::string const& option) {
        auto const reference = Run("train " + args + at(plain));
        auto const measured = Run("train " + args + option + at(sampled));
        Check(reference.code == 0 && measured.code == 0,
            "paired probe training " + args + ": " + reference.output + measured.output);
        return reference.code == 0 && measured.code == 0;
    };
    auto const journal = [](fs::path const& project) {
        return ppokit::runtime::LoadRunLog(project / "checkpoints" / "metrics.jsonl");
    };
    if (!runPair("--fresh --updates 3", " --probe-every 2")) return;
    Check(journal(sampled).probes.size() == 2, "one pair of probe records after three updates");
    if (!runPair("--resume --updates 1", " --probe-every 2")) return;
    auto const log = journal(sampled);
    Check(log.updates.size() == 4 && log.probes.size() == 4, "resuming adds one pair at update four");
    for (std::size_t i = 0; i < log.probes.size(); ++i)
    {
        auto const& record = log.probes[i];
        Check(record.update == 2 * (1 + i / 2) && record.network == (i % 2 == 0 ? "actor" : "critic")
                && std::any_of(record.blocks.begin(), record.blocks.end(), [](auto const& block) {
                       return block.samples > 0 && std::isfinite(block.deviation) && block.deviation > 0.0
                           && block.hasGradient && std::isfinite(block.gradientNorm) && block.gradientNorm > 0.0;
                   }),
            "scheduled actor and critic records contain measured outputs and parameter gradients");
    }
    if (!runPair("--resume --updates 2", "")) return;
    auto const disabled = journal(sampled);
    Check(disabled.updates.size() == 6 && disabled.probes.size() == 4 && journal(plain).probes.empty(),
        "omitting the option preserves past records and disables further single-agent probes");
    for (char const* file : {"latest.ppokit", "policy.ppokit"})
    {
        Check(CheckpointWithoutDate(plain / "checkpoints" / file) == CheckpointWithoutDate(sampled / "checkpoints" / file),
            std::string("probes preserve the resumed checkpoint: ") + file);
    }
    auto const before = Fingerprint(sampled / "checkpoints");
    for (std::string const value : {"", " 0", " -1", " 2junk", " 4294967296"})
    {
        auto const result = Run("train --fresh --updates 1" + at(sampled) + " --probe-every" + value);
        Check(result.code == 2 && Contains(result.output, "--probe-every"),
            "invalid probe interval is a usage error: " + value + " / " + result.output);
    }
    auto const wrongCommand = Run("play --episodes 1 --probe-every 1" + at(sampled));
    Check(wrongCommand.code == 2 && Contains(wrongCommand.output, "--probe-every"), "only train accepts a probe interval");
    auto const upper = Run("train --updates 1 --probe-every 4294967295" + at(root / "absent-probe-project"));
    Check(upper.code == 1, "the largest uint32 interval passes parsing and reaches project loading: " + upper.output);
    Check(Fingerprint(sampled / "checkpoints") == before && Archives(sampled).empty(),
        "invalid probe intervals leave the run untouched");
}

/** @brief A request the loaded network cannot honour must fail before --fresh archives the existing run. */
void RefuseUnsupportedProbes(fs::path const& project)
{
    auto const before = Fingerprint(project);
    auto const result = Run("train --fresh --updates 1 --probe-every 1 --project \"" + project.string() + "\"");
    Check(result.code > 0 && Contains(result.output, "--probe-every") && !before.empty()
            && Fingerprint(project) == before && Archives(project).empty(),
        "unsupported probe request preserves " + project.filename().string() + ": " + result.output);
}

/** @brief The trained episodes each environment of the published state counts (the reach test environment's state). */
std::vector<unsigned long long> PublishedEpisodes(fs::path const& project)
{
    Json const state = PublishedState(project);
    std::vector<unsigned long long> episodes{std::stoull(state.at("environment").get<std::string>())};
    if (state.contains("other_environments"))
    {
        for (Json const& other : state.at("other_environments"))
            episodes.push_back(std::stoull(other.get<std::string>()));
    }
    return episodes;
}

/**
 * @brief Several environments stepped together: the threads change nothing, an environment
 *        library that does not declare parallel instances takes turns, and a rollout the
 *        environments cannot share equally is refused before anything runs.
 */
void SeveralEnvironmentsThreads(fs::path const& root)
{
    fs::path const oneThread = MakeEnvironmentsProject(root / "environments-1-thread", 4);
    fs::path const threads = MakeEnvironmentsProject(root / "environments-3-threads", 4);
    fs::path const serial =
        MakeEnvironmentsProject(root / "environments-serial", 4, PPOKIT_REACH_SERIAL_ENVIRONMENT);
    Outcome const first = Run("train --updates 6 --fresh --threads 1 --project \"" + oneThread.string() + "\"");
    Outcome const second = Run("train --updates 6 --fresh --threads 3 --project \"" + threads.string() + "\"");
    Outcome const third = Run("train --updates 6 --fresh --threads 3 --project \"" + serial.string() + "\"");
    Check(first.code == 0 && Contains(first.output, "Collecting from 4 environments on 1 thread.")
            && Contains(first.output, "update 6/6"),
        "four environments on one thread train: " + first.output);
    Check(second.code == 0 && Contains(second.output, "Collecting from 4 environments on 3 threads."),
        "four environments on three threads train: " + second.output);
    Check(third.code == 0 && Contains(third.output, "Collecting from 4 environments on 1 thread.")
            && Contains(third.output, "does not declare parallel instances"),
        "environments that do not declare parallel instances step one after the other: " + third.output);
    if (first.code != 0 || second.code != 0 || third.code != 0) return;
    Check(SameRun(oneThread, threads), "the number of threads changes no weight, state or journal value");
    Check(SameRun(oneThread, serial), "environments that take turns give the same run as on threads");
    auto const log = ppokit::runtime::LoadRunLog(oneThread / "checkpoints" / "metrics.jsonl");
    bool journaled = false;
    for (auto const& [name, value] : log.header.settings)
    {
        journaled = journaled || (name == "environments" && value == 4.0);
    }
    Check(journaled && log.updates.size() == 6 && log.updates.front().rewards.steps == 512,
        "the journal says how many environments collected, and an update still has the rollout's steps");
    auto const episodes = PublishedEpisodes(oneThread);
    Check(episodes.size() == 4 && std::all_of(episodes.begin(), episodes.end(), [](auto count) { return count > 0; }),
        "the published state keeps the training state of every environment");

    // "auto" needs no option: it times the first steps and takes threads only when they pay.
    // (A machine of one processor has nothing to choose: one thread from the start.)
    fs::path const automatic = MakeEnvironmentsProject(root / "environments-auto", 4);
    Outcome const fourth = Run("train --updates 6 --fresh --threads auto --project \"" + automatic.string() + "\"");
    Check(fourth.code == 0 && SameRun(oneThread, automatic), "--threads auto gives the same run: " + fourth.output);
    bool const oneProcessor = Contains(fourth.output, "Collecting from 4 environments on 1 thread.\n");
    Check(oneProcessor || Contains(fourth.output, "Collection stays on one thread"),
        "steps that cost next to nothing stay on one thread: " + fourth.output);
    fs::path const slow = MakeEnvironmentsProject(root / "environments-auto-slow", 4);
    fs::path const slowOneThread = MakeEnvironmentsProject(root / "environments-slow-1-thread", 4);
    for (fs::path const& project : {slow, slowOneThread}) std::ofstream(project / "slow-step.fixture") << "";
    Outcome const fifth = Run("train --updates 2 --fresh --project \"" + slow.string() + "\"");
    Outcome const sixth = Run("train --updates 2 --fresh --threads 1 --project \"" + slowOneThread.string() + "\"");
    Check(fifth.code == 0 && (oneProcessor || Contains(fifth.output, "Collection goes on on ")),
        "steps that cost enough take the threads after the first ones: " + fifth.output);
    Check(sixth.code == 0 && SameRun(slow, slowOneThread),
        "taking the threads during the run changes nothing in it: " + fifth.output);
    Check(Run("play --threads 2 --project \"" + automatic.string() + "\"").code == 2,
        "--threads is a training option");

    fs::path const uneven = MakeEnvironmentsProject(root / "environments-uneven", 3);
    Outcome const refused = Run("train --updates 1 --fresh --project \"" + uneven.string() + "\"");
    Check(refused.code == 1 && Contains(refused.output, "3 environments cannot share 512 rollout steps equally")
            && Contains(refused.output, "rollout_steps 510 or 513")
            && !fs::exists(uneven / "checkpoints" / "latest.ppokit"),
        "a rollout the environments cannot share equally is refused with the nearest ones: " + refused.output);
}

/** @brief A run of one environment writes what it always did: no trace of several environments. */
void OneEnvironmentIsUnchanged(fs::path const& root)
{
    fs::path const implicit = MakeProject(root / "environments-implicit", 100.0);
    fs::path const explicitOne = MakeEnvironmentsProject(root / "environments-explicit-one", 1);
    Outcome const first = Run("train --updates 4 --fresh --project \"" + implicit.string() + "\"");
    Outcome const second = Run("train --updates 4 --fresh --threads 4 --project \"" + explicitOne.string() + "\"");
    Check(first.code == 0 && second.code == 0 && !Contains(first.output, "Collecting from")
            && !Contains(second.output, "Collecting from"),
        "one environment says nothing of threads: " + second.output);
    if (first.code != 0 || second.code != 0) return;
    Check(SameRun(implicit, explicitOne),
        "\"environments\": 1 is the run without the setting, whatever --threads says");
    Check(!PublishedState(implicit).contains("other_environments"),
        "the published state of one environment has no other environment");
    auto const log = ppokit::runtime::LoadRunLog(implicit / "checkpoints" / "metrics.jsonl");
    bool journaled = false;
    for (auto const& setting : log.header.settings) journaled = journaled || setting.first == "environments";
    Check(!journaled, "the journal of one environment has the settings it always had");
}

/**
 * @brief Resuming with several environments: each one gets its state back; a checkpoint of
 *        a single environment gives it to the first, and the others start afresh; fewer
 *        environments than saved drop the last ones.
 */
void SeveralEnvironmentsResume(fs::path const& root)
{
    fs::path const project = MakeEnvironmentsProject(root / "environments-resume", 1);
    std::string const at = " --project \"" + project.string() + "\"";
    auto const setEnvironments = [&project](std::size_t environments) {
        Json training = ReadJson(project / "training.json");
        training["ppo"]["environments"] = environments;
        WriteJson(project / "training.json", training);
    };
    Check(Run("train --updates 2 --fresh" + at).code == 0, "a run of one environment trains");
    auto const single = PublishedEpisodes(project);
    setEnvironments(4);
    // What the journal's header says of the environments (0: nothing, a run of one).
    auto const journaled = [&project] {
        double environments = 0.0;
        auto const log = ppokit::runtime::LoadRunLog(project / "checkpoints" / "metrics.jsonl");
        for (auto const& [name, value] : log.header.settings)
        {
            if (name == "environments") environments = value;
        }
        return environments;
    };
    Check(journaled() == 0.0, "the journal of one environment does not mention environments");
    Outcome const widened = Run("train --updates 2" + at);
    auto const four = PublishedEpisodes(project);
    Check(journaled() == 4.0
            && ppokit::runtime::LoadRunLog(project / "checkpoints" / "metrics.jsonl").updates.size() == 4,
        "the resumed journal keeps its history and says how many environments now collect");
    Check(widened.code == 0 && Contains(widened.output, "Resuming from") && single.size() == 1 && four.size() == 4
            && four[0] > single[0] && four[1] < four[0] && four[1] > 0,
        "a single-environment checkpoint resumes with four: the first continues its state, the others start theirs: "
            + widened.output);
    Outcome const continued = Run("train --updates 2" + at);
    auto const later = PublishedEpisodes(project);
    bool grew = continued.code == 0 && later.size() == 4;
    for (std::size_t index = 0; grew && index < 4; ++index) grew = later[index] > four[index];
    Check(grew && ppokit::artifacts::ReadArtifactHeader(project / "checkpoints" / "latest.ppokit").updates == 6,
        "four environments resume each with its own state: " + continued.output);
    setEnvironments(2);
    Outcome const narrowed = Run("train --updates 1" + at);
    auto const two = PublishedEpisodes(project);
    Check(narrowed.code == 0 && two.size() == 2 && two[0] > later[0] && two[1] > later[1] && journaled() == 2.0,
        "fewer environments keep the states of the first ones: " + narrowed.output);
    setEnvironments(1);
    Outcome const back = Run("train --updates 1" + at);
    Check(back.code == 0 && !PublishedState(project).contains("other_environments")
            && PublishedEpisodes(project)[0] > two[0] && journaled() == 0.0,
        "back to one environment, the state is a single environment's again: " + back.output);
}

/** @brief The sentence of a training that names the seed its environments started from. */
std::string SeedLine(Outcome const& run)
{
    for (std::string const& line : Lines(run.output))
    {
        if (line.rfind("Training environment seed ", 0) == 0) return line;
    }
    return {};
}

/** @brief The evaluation events of a journal, as "suite@update", in order. */
std::vector<std::string> JournaledCampaigns(fs::path const& project)
{
    std::vector<std::string> campaigns;
    for (auto const& record : ppokit::runtime::LoadRunLog(project / "checkpoints" / "metrics.jsonl").evaluations)
        campaigns.push_back(record.suite + "@" + std::to_string(record.update));
    return campaigns;
}

/** @brief The training.json key that seeds a run; the environment takes the next number. */
std::uint64_t RunSeed(fs::path const& project)
{
    return ReadJson(project / "training.json").at("ppo").value("seed", std::uint64_t{1});
}

/**
 * @brief Each resume draws episodes of its own, decided by the run's seed and the update it
 *        starts from: never those a fresh run or another resume began with.
 */
void ResumesDrawNewEpisodes(fs::path const& root)
{
    fs::path const project = MakeEnvironmentsProject(root / "resume-seeds", 2);
    fs::path const twin = root / "resume-seeds-twin";
    std::string const at = " --project \"" + project.string() + "\"";
    Outcome const fresh = Run("train --updates 2 --fresh" + at);
    fs::copy(project, twin, fs::copy_options::recursive);
    Outcome const second = Run("train --updates 2" + at);
    Outcome const third = Run("train --updates 2" + at);
    Outcome const again = Run("train --updates 2 --project \"" + twin.string() + "\"");
    Check(Contains(SeedLine(fresh), "seed " + std::to_string(RunSeed(project) + 1) + ","),
        "a fresh run keeps the seed of training.json plus one: " + fresh.output);
    Check(!SeedLine(second).empty() && SeedLine(second) != SeedLine(fresh) && SeedLine(third) != SeedLine(fresh)
            && SeedLine(third) != SeedLine(second),
        "every resume has its own environment seed: " + SeedLine(fresh) + SeedLine(second) + SeedLine(third));
    Check(SeedLine(again) == SeedLine(second), "the same resume draws the same episodes: " + SeedLine(again));
}

/** @brief Puts a complete generation back in the state of a save the system killed halfway. */
void LeavePublicationPending(fs::path const& project)
{
    fs::path const checkpoints = project / "checkpoints";
    fs::path const ready = checkpoints / ".publication-ready";
    fs::create_directories(ready);
    fs::copy_file(checkpoints / "latest.ppokit", ready / "training");
    fs::copy_file(checkpoints / "policy.ppokit", ready / "policy");
    fs::copy_file(checkpoints / "generation.json", ready / "generation.json");
    fs::remove(checkpoints / "generation.json");
}

/**
 * @brief eval and play finish the save a killed training left halfway; they never do it while
 *        a training holds the project, nor in a folder they cannot write.
 */
void InterruptedSaveIsFinishedByReaders(fs::path const& root)
{
    fs::path const project = MakeProject(root / "pending-save", 100.0);
    std::string const at = " --project \"" + project.string() + "\"";
    WriteSuite(project, "campaign", ">= 0", 100);
    Check(Run("train --updates 1 --fresh" + at).code == 0, "a run saves its generation");
    fs::path const ready = project / "checkpoints" / ".publication-ready";
    for (std::string const command : {"eval", "play --episodes 1 --model LATEST"})
    {
        LeavePublicationPending(project);
        Outcome const read = Run(command + at);
        Check(read.code == 0 && !fs::exists(ready) && fs::exists(project / "checkpoints" / "generation.json"),
            command + " finishes a save interrupted by a kill: " + read.output);
        if (fs::exists(ready))
        {
            fs::remove_all(project / "checkpoints" / "generation.json");
            fs::copy_file(ready / "generation.json", project / "checkpoints" / "generation.json");
            fs::remove_all(ready);
        }
    }
    std::ofstream(ready) << "not a save";
    Outcome const file = Run("eval" + at);
    Check(file.code == 1 && Contains(file.output, "publication in progress"), "a file in the place of a save is an error, not a wait: " + file.output);
    fs::remove(ready);
    LeavePublicationPending(project);
    {
        ppokit::runtime::WriterLock const training({project / "checkpoints" / "generation.json"});
        Outcome const held = Run("eval" + at);
        Check(held.code == 1 && Contains(held.output, "publication in progress") && fs::exists(ready),
            "the save of a training that is alive is left to it: " + held.output);
    }
    fs::path const lock = project / "checkpoints" / ".ppokit-writer.lock";
    fs::remove(lock);
    fs::create_directory(lock);
    Outcome const readOnly = Run("eval" + at);
    Check(readOnly.code == 1 && Contains(readOnly.output, "was interrupted")
            && Contains(readOnly.output, "cannot be written") && fs::exists(ready),
        "a folder that cannot be written says why the policy is not read: " + readOnly.output);
}

/** @brief A journal a resume cannot read is kept under another name, never erased, and the run says so. */
void UnreadableJournalIsKept(fs::path const& root)
{
    fs::path const project = MakeProject(root / "kept-journal", 100.0);
    std::string const at = " --project \"" + project.string() + "\"";
    fs::path const journal = project / "checkpoints" / "metrics.jsonl";
    Check(Run("train --updates 3 --fresh" + at).code == 0, "a run writes its journal");
    std::vector<std::string> damaged;
    for (int time = 0; time < 2; ++time)
    {
        std::string text = ReadText(journal);
        std::size_t const line = text.find('\n') + 1;
        text.replace(line, text.find('\n', line) - line, "garbage " + std::to_string(time));
        std::ofstream(journal, std::ios::binary | std::ios::trunc) << text;
        damaged.push_back(text);
        Outcome const resumed = Run("train --updates 1" + at);
        std::string const name = "metrics.kept-" + std::to_string(time + 1) + ".jsonl";
        Check(resumed.code == 0 && Contains(resumed.output, name) && Contains(resumed.output, "line 2"),
            "a resume says that the journal could not be read and where it is kept: " + resumed.output);
        Check(ReadText(project / "checkpoints" / name) == text && JournaledUpdates(project) == 1,
            "the unreadable journal is kept byte for byte and a new one starts");
    }
    Check(ReadText(project / "checkpoints" / "metrics.kept-1.jsonl") == damaged[0],
        "a journal kept earlier is not overwritten");
}

/** @brief What a killed run left half written goes at the next training; nothing else does. */
void LeftoversOfKilledRunsAreRemoved(fs::path const& root)
{
    fs::path const project = MakeProject(root / "leftovers", 100.0);
    std::string const at = " --project \"" + project.string() + "\"";
    WriteSuite(project, "campaign", ">= 0", 1);
    Check(Run("train --updates 1 --fresh" + at).code == 0, "a run saves its generation and its BEST");
    fs::path const checkpoints = project / "checkpoints";
    std::vector<fs::path> const left{checkpoints / "latest.ppokit.installing.4321.7",
        checkpoints / "policy.ppokit.installing.4321.8", checkpoints / "generation.json.tmp.4321.9",
        checkpoints / "metrics.jsonl.tmp.4321.10", checkpoints / "environment_state" / "3.json.tmp.4321.11",
        checkpoints / "best" / "policy.ppokit.new.partial.4321.12", checkpoints / "best" / "campaign.json.tmp.4321.13"};
    std::vector<fs::path> const others{checkpoints / "latest.ppokit.installing", checkpoints / "latest.ppokit.installing.4321",
        checkpoints / "latest.ppokit.installing.4321.x", checkpoints / "notes.txt.tmp.1.2",
        checkpoints / "my-policy.ppokit.installing.1.2", checkpoints / "evaluation_campaign.json.tmp.1.2",
        checkpoints / "best" / "notes.partial.1.2"};
    for (auto const& files : {left, others})
        for (fs::path const& file : files) std::ofstream(file) << "half";
    Outcome const resumed = Run("train --updates 1" + at);
    Check(resumed.code == 0, "the run resumes: " + resumed.output);
    for (fs::path const& file : left) Check(!fs::exists(file), "a half-written file is removed: " + file.filename().string());
    for (fs::path const& file : others) Check(fs::exists(file), "a file of another name stays: " + file.filename().string());
}

/**
 * @brief The campaigns a generation says are still to run are played by the resume, once, and
 *        a campaign whose results were already written is not counted a second time.
 */
void PendingCampaignsOfAGeneration(fs::path const& root)
{
    fs::path const project = MakeProject(root / "pending-campaigns", 100.0);
    std::string const at = " --project \"" + project.string() + "\"";
    fs::path const manifest = project / "checkpoints" / "generation.json";
    WriteSuite(project, "campaign", ">= 0", 2);
    Check(Run("train --until-update 2 --fresh" + at).code == 0, "a run plays its campaign");
    Json generation = ReadJson(manifest);
    Check(!generation.contains("pending_campaigns"), "a generation whose campaigns are complete names none");

    // Killed between the journal and the manifest: the BEST and the event are there already.
    generation["pending_campaigns"] = {"campaign", "a suite since removed"};
    WriteJson(manifest, generation);
    Json const best = ReadJson(project / "checkpoints" / "best" / "campaign.json");
    Outcome const resumed = Run("train --until-update 2" + at);
    Check(resumed.code == 0 && Contains(resumed.output, "evaluation 'campaign' at update 2")
            && Contains(resumed.output, "new BEST") && !Contains(resumed.output, "update 3/"),
        "the campaign plays without another update: " + resumed.output);
    Check(JournaledCampaigns(project) == std::vector<std::string>{"campaign@2"}
            && ReadJson(project / "checkpoints" / "best" / "campaign.json") == best
            && !ReadJson(manifest).contains("pending_campaigns"),
        "its results are recorded once, and nothing is left to run");
    Check(!Contains(Run("train --until-update 2" + at).output, "evaluation 'campaign'"), "a complete campaign is not replayed");
}

/** @brief An environment that fails during a step ends the run with its reason, on one thread or several. */
void SeveralEnvironmentsFailure(fs::path const& root)
{
    for (char const* threads : {"1", "3"})
    {
        fs::path const project = MakeEnvironmentsProject(root / (std::string("environments-failure-") + threads), 4);
        if (!(std::ofstream(project / "fail-step.fixture") << 5))
            throw std::runtime_error("cannot write the failing step fixture");
        Outcome const failed = Run(std::string("train --updates 2 --fresh --threads ") + threads + " --project \""
            + project.string() + "\"");
        Check(failed.code == 1 && Contains(failed.output, "the reach environment fails at step 5")
                && !fs::exists(project / "checkpoints" / "latest.ppokit"),
            std::string("a step that fails ends the run with its reason (threads ") + threads + "): " + failed.output);
    }
}

/**
 * @brief The curriculum with several environments. A promotion decided when an episode ends
 *        reaches each other environment at the end of its own episode, and those episodes,
 *        begun under the former stage, do not count for the new one; nor do the episodes of
 *        its rehearsal blocks.
 */
void SeveralEnvironmentsCurriculum(fs::path const& root)
{
    constexpr std::size_t FirstWindow = 5;
    Json const stages = Json::array({
        {{"name", "first"}, {"payload", Json::object()},
            {"promotion", {{"source", "episode"}, {"metric", "reached"}, {"window", FirstWindow}, {"threshold", 0.0}}}},
        {{"name", "second"}, {"payload", Json::object()},
            {"promotion", {{"source", "episode"}, {"metric", "reached"}, {"window", 100000}, {"threshold", 1.0}}}}});
    // Episodes of the journal, and those the second stage counted, for one and for four environments.
    std::size_t counted[2] = {0, 0};
    std::size_t completed[2] = {0, 0};
    fs::path projects[2];
    for (std::size_t index = 0; index < 2; ++index)
    {
        projects[index] = MakeEnvironmentsProject(root / (index == 0 ? "curriculum-one" : "curriculum-four"),
            index == 0 ? 1 : 4);
        WriteCurriculum(projects[index], stages);
        Outcome const trained = Run("train --updates 4 --fresh --project \"" + projects[index].string() + "\"");
        Check(trained.code == 0 && Contains(trained.output, "Promoted after 5 eligible episodes"),
            "the episodes of the environments promote the stage: " + trained.output);
        if (trained.code != 0) return;
        Json const curriculum = PublishedCurriculum(projects[index]);
        Check(curriculum.at("stage") == "second", "the second stage is the one in force");
        counted[index] = curriculum.at("episodes").get<std::size_t>();
        auto const log = ppokit::runtime::LoadRunLog(projects[index] / "checkpoints" / "metrics.jsonl");
        for (auto const& update : log.updates)
            completed[index] += update.rewards.episodes;
    }
    Check(counted[0] == completed[0] - FirstWindow,
        "one environment: every episode after the promotion counts for the new stage");
    // The three other environments were in an episode begun under the first stage: those do not count.
    Check(counted[1] < completed[1] - FirstWindow && counted[1] + 3 >= completed[1] - FirstWindow,
        "four environments: the episodes begun under the former stage do not count for the new one ("
            + std::to_string(counted[1]) + " of " + std::to_string(completed[1]) + ")");
    fs::path const threads = MakeEnvironmentsProject(root / "curriculum-four-threads", 4);
    WriteCurriculum(threads, stages);
    Outcome const again = Run("train --updates 4 --fresh --threads 3 --project \"" + threads.string() + "\"");
    Check(again.code == 0 && SameRun(projects[1], threads),
        "the curriculum advances the same way on several threads: " + again.output);

    // PS02: "second" rehearses "first" one block out of two (blocks of one update). The
    // episodes of its rehearsal blocks train but never enter its promotion window.
    fs::path const rehearsed = MakeEnvironmentsProject(root / "curriculum-four-rehearsals", 4);
    Json weighted = stages;
    weighted[1]["rehearsal_weights"] = {{"first", 1}, {"second", 1}};
    WriteJson(rehearsed / "curriculum.json", Json{{"schema", "ppokit.curriculum/1"}, {"id", "reach-rehearsals"},
                                                 {"block_updates", 1}, {"stages", weighted}});
    Json manifest = ReadJson(rehearsed / "project.json");
    manifest["externalCurriculum"] = "curriculum.json";
    manifest["externalCurriculumProgress"] = "checkpoints/curriculum-status.json";
    WriteJson(rehearsed / "project.json", manifest);
    Outcome const rehearsing = Run("train --updates 8 --fresh --threads 2 --project \"" + rehearsed.string() + "\"");
    Check(rehearsing.code == 0 && Contains(rehearsing.output, "Promoted after 5 eligible episodes"),
        "a curriculum with rehearsals of episodes trains: " + rehearsing.output);
    if (rehearsing.code != 0) return;
    Json const window = PublishedCurriculum(rehearsed);
    std::uint64_t const promotion = window.at("stage_start_update").get<std::uint64_t>();
    std::size_t ownEpisodes = 0;
    std::size_t rehearsalEpisodes = 0;
    auto const journal = ppokit::runtime::LoadRunLog(rehearsed / "checkpoints" / "metrics.jsonl");
    for (auto const& update : journal.updates)
    {
        if (update.update <= promotion + 1) continue;
        (update.stage == "second" ? ownEpisodes : rehearsalEpisodes) += update.rewards.episodes;
    }
    Check(window.at("stage") == "second" && rehearsalEpisodes > 0
            && window.at("episodes").get<std::size_t>() <= ownEpisodes,
        "the episodes of a rehearsal block do not count for the stage being learned ("
            + window.at("episodes").dump() + " counted, " + std::to_string(ownEpisodes) + " of its own, "
            + std::to_string(rehearsalEpisodes) + " rehearsed)");
}

/**
 * @brief The last evaluation completes the curriculum while training plays a rehearsal: the
 *        environments take the final stage before LATEST is published, and the BEST keeps the
 *        stage its campaign played, so that `eval --best` replays the score it recorded.
 *        The reach environment keeps its stage in its training state (stage-state.fixture),
 *        and its stage "near" ends every episode after 3 steps.
 */
void CompletionDuringARehearsal(fs::path const& root)
{
    fs::path const project = MakeProject(root / "completion-rehearsal", 100.0);
    if (!std::ofstream(project / "stage-state.fixture").put('1'))
        throw std::runtime_error("cannot enable the stage-state fixture");
    fs::create_directories(project / "eval");
    WriteJson(project / "eval" / "validation.json",
        Json{{"schema", "ppokit.eval/1"}, {"suite", "validation"}, {"seeds", {{"first", 1001}, {"count", 5}}},
            {"episodes", 4}, {"gates", {{"mean_length", ">= 0"}}}, {"during_training", {{"every_updates", 1}}},
            {"best", Json::array({{{"metric", "mean_length"}, {"prefer", "higher"}}})}});
    Json const evaluation{{"source", "evaluation"}, {"suite", "validation"}, {"metric", "mean_length"}, {"threshold", 0.0}};
    WriteJson(project / "curriculum.json",
        Json{{"schema", "ppokit.curriculum/1"}, {"id", "completion-rehearsal"}, {"block_updates", 10},
            {"stages", Json::array({{{"name", "near"}, {"promotion", evaluation}},
                           {{"name", "far"}, {"promotion", evaluation}, {"rehearsal_weights", {{"near", 1}, {"far", 1}}}}})}});
    Json manifest = ReadJson(project / "project.json");
    manifest["externalCurriculum"] = "curriculum.json";
    manifest["externalCurriculumProgress"] = "checkpoints/curriculum-status.json";
    WriteJson(project / "project.json", manifest);
    std::string const at = " --project \"" + project.string() + "\"";
    Outcome const trained = Run("train --updates 6 --fresh" + at);
    Check(trained.code == 0 && Contains(trained.output, "curriculum ended the training at update 2"),
        "the curriculum completes at the evaluation of update 2: " + trained.output);
    if (trained.code != 0) return;
    Json const state = PublishedState(project);
    Json const curriculum = Json::parse(state.at("curriculum").get<std::string>());
    Check(curriculum.at("completed") == true && curriculum.at("active_stage") == "far"
            && state.at("environment").get<std::string>().find(" far") != std::string::npos,
        "LATEST: the completed curriculum and the environment state name the same final stage: " + state.dump());

    Json const best = ReadJson(project / "checkpoints" / "best" / "validation.json");
    Check(best.contains("campaign_stage") && best.at("campaign_stage").at("name") == "far"
            && best.at("report").at("curriculum").at("name") == "far",
        "BEST: the manifest keeps the stage its campaign played: " + best.dump());
    if (!best.contains("campaign_stage")) return;
    double const recorded = best.at("report").at("metrics").at("mean_length").get<double>();
    fs::path const report = project / "checkpoints" / "evaluation_validation.json";
    Outcome const replayed = Run("eval --best --suite validation" + at);
    double const replayedLength = ReadJson(report).at("metrics").at("mean_length").get<double>();
    Check(replayed.code == 0 && replayedLength == recorded,
        "eval --best without an override replays the score its campaign recorded (" + std::to_string(replayedLength)
            + " vs " + std::to_string(recorded) + "): " + replayed.output);
    auto const previous = ppokit::artifacts::Sha256OfFile(report);
    fs::path const bestManifest = project / "checkpoints" / "best" / "validation.json";
    auto const bestDigest = ppokit::artifacts::Sha256OfFile(bestManifest);
    fs::path const separate = project / "stage check.json";
    std::string const output = " --report-file \"" + separate.string() + "\"";
    Outcome const checkStage = Run("eval --model LATEST --suite validation --curriculum-stage near" + output + at);
    Check((checkStage.code == 0 || checkStage.code == 3) && fs::is_regular_file(separate)
            && ReadJson(separate).at("curriculum").at("name") == "near"
            && ppokit::artifacts::Sha256OfFile(report) == previous
            && ppokit::artifacts::Sha256OfFile(bestManifest) == bestDigest,
        "an earlier stage has its own report, preserving evaluation and BEST: " + checkStage.output);
    Check(Run("eval" + output + at).code == 2 && Run("eval --suite validation --replay" + output + at).code == 2,
        "a separate report is for one suite without recording");
    Check(Run("eval --suite validation --report-file \"" + bestManifest.string() + "\"" + at).code == 2
            && ppokit::artifacts::Sha256OfFile(bestManifest) == bestDigest,
        "a separate report cannot replace an existing BEST manifest");
    Outcome const near = Run("eval --best --suite validation --curriculum-stage near" + at);
    Check(near.code == 0 && ReadJson(report).at("metrics").at("mean_length").get<double>() < recorded,
        "--curriculum-stage still overrides the BEST's stage (near ends its episodes early): " + near.output);
}

/**
 * @brief The observers watch one environment and only watch: a run is the same with or
 *        without them, and whichever environment the Studio chooses, even while paused.
 */
void SeveralEnvironmentsObservers(fs::path const& root)
{
    fs::path const watched = MakeEnvironmentsProject(root / "environments-watched", 4);
    fs::path const unwatched = MakeEnvironmentsProject(root / "environments-unwatched", 4);
    Json network = ReadJson(unwatched / "network.json");
    network.erase("observers");
    network.erase("components");
    WriteJson(unwatched / "network.json", network);
    Outcome const first = Run("train --updates 4 --fresh --project \"" + watched.string() + "\"");
    Outcome const second = Run("train --updates 4 --fresh --project \"" + unwatched.string() + "\"");
    Check(first.code == 0 && second.code == 0,
        "runs with and without observers train: " + first.output + second.output);
    if (first.code != 0 || second.code != 0) return;
    Check(SameRun(watched, unwatched), "a run is the same with its observers attached or without any");

    // The Studio chooses environment 2 while the run is paused at its first step, then lets it go on.
    fs::path const chosen = MakeEnvironmentsProject(root / "environments-chosen", 4);
    std::ofstream(chosen / "slow-step.fixture") << ""; // four updates last long enough for the pause to arrive
    ppokit::ipc::Supervisor supervisor;
    auto child = std::async(std::launch::async, [&] {
        return Run("train --updates 4 --fresh --control " + supervisor.Endpoint() + " --project \"" + chosen.string()
            + "\"");
    });
    Check(supervisor.Request(ppokit::ipc::Command::Pause), "pause can be queued before the run starts");
    bool const paused = PollUntil(supervisor, [&] { return supervisor.LastState() == ppokit::ipc::State::Paused; });
    Check(paused, "the run pauses before its first collection step");
    auto const applied = [&supervisor](ppokit::ipc::Command command, ppokit::ipc::CommandState state) {
        auto const result = supervisor.LastCommandResult();
        return result && result->command == command && result->state == state;
    };
    bool const waited = PollUntil(supervisor, [&] {
        return applied(ppokit::ipc::Command::Pause, ppokit::ipc::CommandState::Applied);
    });
    Check(waited && !supervisor.Request(ppokit::ipc::Command::Observe),
        "Observe needs its environment: the plain request is refused");
    Check(supervisor.Observe(9), "an Observe request is queued");
    bool const rejected = PollUntil(supervisor, [&] {
        return applied(ppokit::ipc::Command::Observe, ppokit::ipc::CommandState::Rejected);
    });
    Check(rejected && Contains(supervisor.LastCommandResult()->message, "4 environment(s)"),
        "an environment the run does not have is refused with their number");
    Check(supervisor.Observe(2), "another Observe request is queued");
    bool const observed = PollUntil(supervisor, [&] {
        return applied(ppokit::ipc::Command::Observe, ppokit::ipc::CommandState::Applied);
    });
    supervisor.Tick();
    Check(observed && supervisor.LastState() == ppokit::ipc::State::Paused,
        "choosing the watched environment is applied and leaves the run paused");
    supervisor.Request(ppokit::ipc::Command::Resume);
    Check(PollUntil(supervisor, [&] { return child.wait_for(std::chrono::seconds(0)) == std::future_status::ready; },
              std::chrono::seconds(60)),
        "the resumed run finishes");
    Outcome const third = child.get();
    Check(third.code == 0 && Contains(third.output, "The observers now watch environment 2."),
        "the run follows the chosen environment: " + third.output);
    // The Studio has its buttons: a run it supervises prints no line to copy; the same run from a terminal does.
    Check(!Contains(third.output, "Next:") && Contains(second.output, "\nNext:\n  play it:      ppokit-run play --project "),
        "only a run from a terminal ends with what to do next: " + third.output + second.output);
    if (third.code != 0) return;
    // The learner and the published state tell whether watching changed the training.
    bool sameLearner = true;
    for (char const* file : {"latest.ppokit", "policy.ppokit"})
    {
        sameLearner = sameLearner && CheckpointWithoutDate(watched / "checkpoints" / file)
                                         == CheckpointWithoutDate(chosen / "checkpoints" / file);
    }
    Check(sameLearner && ReadJson(watched / "checkpoints" / "generation.json").at("state")
            == ReadJson(chosen / "checkpoints" / "generation.json").at("state"),
        "watching another environment changes nothing in the training");
}

/**
 * @brief Environments of a library that does not declare parallel instances may share state:
 *        they are called in the same order whether observers watch one of them or not.
 */
void SeveralEnvironmentsTakeTurns(fs::path const& root)
{
    fs::path const watched =
        MakeEnvironmentsProject(root / "environments-turns-watched", 2, PPOKIT_REACH_SERIAL_ENVIRONMENT);
    fs::path const unwatched =
        MakeEnvironmentsProject(root / "environments-turns-unwatched", 2, PPOKIT_REACH_SERIAL_ENVIRONMENT);
    Json network = ReadJson(unwatched / "network.json");
    network.erase("observers");
    network.erase("components");
    WriteJson(unwatched / "network.json", network);
    auto const calls = [](fs::path const& project) {
        std::ifstream file(project / "calls.txt");
        return std::string(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
    };
    for (fs::path const& project : {watched, unwatched})
    {
        std::ofstream(project / "call-order.fixture") << "";
        Outcome const run = Run("train --updates 2 --fresh --project \"" + project.string() + "\"");
        Check(run.code == 0, "environments that take turns train: " + run.output);
    }
    std::string const order = calls(watched);
    Check(order.rfind("0 step\n1 step\n0 begin\n1 begin\n", 0) == 0,
        "environments that take turns all step, then all prepare their next step: " + order.substr(0, 60));
    Check(!order.empty() && order == calls(unwatched),
        "the order of their calls does not depend on the observers");
}

/** @brief A paused run of several environments stops cleanly and publishes every environment's state. */
void SeveralEnvironmentsStop(fs::path const& root)
{
    fs::path const project = MakeEnvironmentsProject(root / "environments-stop", 4);
    ppokit::ipc::Supervisor supervisor;
    auto child = std::async(std::launch::async, [&] {
        return Run("train --updates 100000 --fresh --threads 3 --control " + supervisor.Endpoint() + " --project \""
            + project.string() + "\"");
    });
    // Let it collect and update for a while, then pause it between two steps and stop it.
    bool const running = PollUntil(supervisor, [&] {
        return supervisor.Connected() && supervisor.LastState() == ppokit::ipc::State::Running
            && fs::exists(project / "checkpoints" / "generation.json");
    }, std::chrono::seconds(60));
    Check(running, "the run of four environments trains under supervision");
    supervisor.Request(ppokit::ipc::Command::Pause);
    bool const paused = PollUntil(supervisor, [&] { return supervisor.LastState() == ppokit::ipc::State::Paused; },
        std::chrono::seconds(60));
    Check(paused, "the run pauses between two steps of its environments");
    supervisor.Request(ppokit::ipc::Command::Stop);
    Check(PollUntil(supervisor, [&] { return child.wait_for(std::chrono::seconds(0)) == std::future_status::ready; },
              std::chrono::seconds(60)),
        "stop during pause ends the run");
    Outcome const stopped = child.get();
    Check(stopped.code == 0 && Contains(stopped.output, "Stopped on request at update"),
        "a stopped run of several environments saves and exits: " + stopped.output);
    if (stopped.code != 0) return;
    auto const header = ppokit::artifacts::ReadArtifactHeader(project / "checkpoints" / "latest.ppokit");
    Check(header.updates >= 1 && ReadJson(project / "checkpoints" / "generation.json").at("update") == header.updates
            && PublishedEpisodes(project).size() == 4,
        "the checkpoint of the stop is a complete update with the state of every environment");
    Outcome const resumed = Run("train --updates 1 --project \"" + project.string() + "\"");
    Check(resumed.code == 0 && Contains(resumed.output, "Resuming from"), "the stopped run resumes: " + resumed.output);
}

/** @brief The updates journaled so far by a run in progress (0 before its journal exists). */
std::size_t JournaledUpdates(fs::path const& project)
{
    std::ifstream journal(project / "checkpoints" / "metrics.jsonl");
    std::size_t updates = 0;
    for (std::string line; std::getline(journal, line);)
    {
        if (Contains(line, "\"event\":\"update\"")) ++updates;
    }
    return updates;
}

std::string ReadText(fs::path const& path)
{
    std::ifstream stream(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>()};
}

/** @brief The lines of an output, in order. */
std::vector<std::string> Lines(std::string const& output)
{
    std::vector<std::string> lines;
    std::istringstream stream(output);
    for (std::string line; std::getline(stream, line);) lines.push_back(line);
    return lines;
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

/** @brief The sentence of the report on the evaluation X-ray, as report.html of `project` holds it. */
std::string XraySentenceOfTheReport(fs::path const& project)
{
    Outcome const report = Run("report --project \"" + project.string() + "\"");
    std::string const page = ReadText(project / "checkpoints" / "report.html");
    std::size_t const start = page.find("X-ray");
    Check(report.code == 0 && start != std::string::npos, "the report speaks of the X-ray: " + report.output);
    return start == std::string::npos ? std::string() : page.substr(start, page.find('<', start) - start);
}

/**
 * @brief The report says how to record a missing evaluation X-ray with a command for this very
 *        project (one of its suites) that names no folder of this machine, since the page is shared:
 *        run as written in the project folder, it records what the audit then looks at.
 */
void XrayCommandIsTheOneOfTheProject(fs::path const& root)
{
    fs::path const project = MakeProject(root / "xray command", 100.0);
    WriteSuite(project, "extra", ">= 0", 0, {}, false);
    WriteSuite(project, "smoke", ">= 0", 1);
    // "extra" comes first in eval/ but runs on demand only: the suite of the training is the one to record.
    Json extra = ReadJson(project / "eval" / "extra.json");
    extra.erase("during_training");
    WriteJson(project / "eval" / "extra.json", extra);
    std::string const at = " --project \"" + project.string() + "\"";
    Check(Run("train --updates 1" + at).code == 0, "the project of the X-ray command trains");
    std::string const missing = XraySentenceOfTheReport(project);
    std::string const command = "eval --project . --suite smoke --model LATEST --replay --xray";
    Check(Contains(missing, "To record one, in the project folder: ppokit-run " + command) && !Contains(missing, "DIR")
            && !Contains(missing, "NAME"),
        "the command to record the X-ray is whole, with a suite of the project: " + missing);
    Check(!Contains(ReadText(project / "checkpoints" / "report.html"), root.string()),
        "the page, which is shared, names no folder of this machine");
    fs::path const before = fs::current_path();
    fs::current_path(project);
    Outcome const recorded = Run(command);
    fs::current_path(before);
    Check(recorded.code == 0 && fs::exists(project / "checkpoints" / "evaluation_smoke.xray"),
        "run as written in the project folder, the command records the X-ray: " + recorded.output);
    // The action of this task is continuous, which the audit does not replay: recording again would
    // change nothing, so the answer is the reason and no longer the command.
    std::string const after = XraySentenceOfTheReport(project);
    Check(Contains(after, "X-ray unavailable: this check requires one agent") && !Contains(after, "To record"),
        "once recorded, the X-ray of a task the audit cannot replay says why: " + after);
}

#ifndef _WIN32
/** @brief Longest wait for a child process, in polls of ChildPoll. */
constexpr int ChildPolls = 12000;
constexpr std::chrono::milliseconds ChildPoll(10);

/**
 * @brief Starts the runner as a direct child, so that a signal reaches it and not a shell.
 * @param arguments Arguments of ppokit-run, one per element.
 * @param output File that receives its standard output and error.
 * @return Process id of the runner; -1 when it could not be started.
 */
pid_t StartRunner(std::vector<std::string> const& arguments, fs::path const& output)
{
    std::string const runner = Runner();
    std::vector<char*> argv{const_cast<char*>(runner.c_str())};
    for (std::string const& argument : arguments) argv.push_back(const_cast<char*>(argument.c_str()));
    argv.push_back(nullptr);
    pid_t const child = fork();
    if (child != 0) return child;
    int const file = open(output.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (file < 0) _exit(126);
    dup2(file, STDOUT_FILENO);
    dup2(file, STDERR_FILENO);
    close(file);
    // The test may itself run with these signals ignored (a background job): the runner must not inherit that.
    std::signal(SIGINT, SIG_DFL);
    std::signal(SIGTERM, SIG_DFL);
    execv(runner.c_str(), argv.data());
    _exit(127);
}

/** @brief Whether the child has ended; its exit code then goes to `code` (-1 when a signal killed it). */
bool ChildEnded(pid_t child, int& code)
{
    int status = 0;
    if (waitpid(child, &status, WNOHANG) != child) return false;
    code = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
    return true;
}

/**
 * @brief Waits for a started runner; kills it when it does not end in time.
 * @param tick Called between two polls (a supervisor to pump); may be empty.
 * @return Its exit code and what it printed.
 */
Outcome FinishRunner(pid_t child, fs::path const& output, std::function<void()> const& tick = {})
{
    Outcome outcome;
    bool ended = false;
    for (int poll = 0; poll < ChildPolls && !ended; ++poll)
    {
        if (tick) tick();
        ended = ChildEnded(child, outcome.code);
        if (!ended) std::this_thread::sleep_for(ChildPoll);
    }
    if (!ended)
    {
        kill(child, SIGKILL);
        waitpid(child, nullptr, 0);
    }
    outcome.output = ReadText(output);
    return outcome;
}

/** @brief Waits until a run in progress has journaled `updates` updates. */
bool WaitForUpdates(fs::path const& project, std::size_t updates, std::function<void()> const& tick = {})
{
    for (int poll = 0; poll < ChildPolls; ++poll)
    {
        if (tick) tick();
        if (JournaledUpdates(project) >= updates) return true;
        std::this_thread::sleep_for(ChildPoll);
    }
    return false;
}

/** @brief What a run stopped by a signal must leave: exit 0, the message, a generation of its last update that resumes. */
void CheckGracefulStop(fs::path const& project, Outcome const& stopped, std::string const& what)
{
    Check(stopped.code == 0, what + ": a run stopped by a signal exits 0 like a Studio stop: " + stopped.output);
    Check(Contains(stopped.output, "Stopping after this update (Ctrl+C again to kill)"),
        what + ": the signal is answered: " + stopped.output);
    if (stopped.code != 0) return;
    std::uint64_t const saved = ppokit::artifacts::ReadArtifactHeader(project / "checkpoints" / "latest.ppokit").updates;
    Check(Contains(stopped.output, "Stopped on request at update " + std::to_string(saved) + ", checkpoint saved."),
        what + ": the run says where it stopped and that it saved: " + stopped.output);
    Check(saved >= 2 && saved < 100000 && ReadJson(project / "checkpoints" / "generation.json").at("update") == saved
            && JournaledUpdates(project) == saved,
        what + ": the generation is the one of the last journaled update, saved by the stop alone");
    Outcome const resumed = Run("train --resume --updates 1 --project \"" + project.string() + "\"");
    std::string const next = std::to_string(saved + 1);
    Check(resumed.code == 0 && Contains(resumed.output, "Resuming from")
            && Contains(resumed.output, "update " + next + "/" + next),
        what + ": train --resume continues from the saved update: " + resumed.output);
}

/** @brief Waits until `file` exists. */
bool WaitForFile(fs::path const& file)
{
    for (int poll = 0; poll < ChildPolls; ++poll)
    {
        if (fs::exists(file)) return true;
        std::this_thread::sleep_for(ChildPoll);
    }
    return false;
}

/** @brief Whether `runs` holds the copies of several runs and none of them holds `name`. */
bool NoCopyHolds(fs::path const& runs, std::string const& name)
{
    std::size_t copies = 0;
    bool clean = fs::is_directory(runs);
    for (fs::directory_entry const& run : fs::directory_iterator(runs))
    {
        if (!fs::is_directory(run.path() / "project")) continue;
        ++copies;
        clean = clean && !fs::exists(run.path() / "project" / name);
    }
    return clean && copies > 1;
}

/**
 * @brief A search and a sweep copy the project once, before any run, into a base snapshot
 *        that every run copies: a file added while the first run trains reaches no run.
 */
void SearchesCopyOneSnapshot(fs::path const& root)
{
    fs::path const project = MakeProject(root / "snapshot-source", 100.0);
    WriteSuite(project, "smoke", ">= 0", 1000, {}, false);
    std::string const late = "edited-during-the-search.txt";
    fs::path const log = root / "snapshot-tune.txt";
    pid_t const search = StartRunner({"tune", "--budget-updates", "1", "--seeds", "2", "--parallel", "1", "--project",
        project.string()}, log);
    fs::path const tune = project / "checkpoints" / "tune";
    bool const started = WaitForFile(tune / "runs" / "current__seed1" / "project" / "project.json");
    std::ofstream(project / late) << "an edit made while the search runs\n";
    Outcome const searched = FinishRunner(search, log);
    Check(started && searched.code == 0 && NoCopyHolds(tune / "runs", late)
            && fs::is_regular_file(tune / "base" / "project.json") && !fs::exists(tune / "base" / late),
        "tune: every run copies the snapshot made before the first run: " + searched.output);
    fs::remove(project / late);

    fs::path const spec = root / "snapshot.json";
    WriteJson(spec, Json{{"schema", "ppokit.sweep/1"}, {"updates", 1}, {"seeds", {1, 2}}, {"suite", "smoke"},
                        {"rank_by", "mean_return"},
                        {"settings", Json::array({{{"name", "base"}}, {{"name", "fast"}, {"ppo", {{"clip", 0.3}}}}})}});
    fs::path const output = root / "snapshot.sweep";
    fs::path const sweepLog = root / "snapshot-sweep.txt";
    pid_t const sweep = StartRunner({"sweep", "--parallel", "1", "--project", project.string(), "--spec", spec.string()},
        sweepLog);
    bool const swept = WaitForFile(output / "base__base__seed1" / "project" / "project.json");
    std::ofstream(project / late) << "an edit made while the sweep runs\n";
    Outcome const finished = FinishRunner(sweep, sweepLog);
    Check(swept && finished.code == 0 && NoCopyHolds(output, late) && fs::is_regular_file(output / "base" / "project.json"),
        "sweep: every run copies the snapshot made before the first run: " + finished.output);
    fs::remove(project / late);
}

/**
 * @brief Ctrl+C (SIGINT) and SIGTERM stop a training at its next update boundary with a save,
 *        with and without the control channel of the Studio.
 */
void SignalStopsTrainingWithASave(fs::path const& root)
{
    // Nothing is saved before the stop: --save-every is far beyond what the run reaches.
    std::vector<std::string> const train{"train", "--updates", "100000", "--save-every", "100000", "--fresh", "--project"};

    fs::path const interrupted = MakeProject(root / "signal-interrupt", 100.0);
    std::vector<std::string> arguments = train;
    arguments.push_back(interrupted.string());
    pid_t child = StartRunner(arguments, root / "signal-interrupt.txt");
    Check(child > 0 && WaitForUpdates(interrupted, 2), "a long training starts");
    kill(child, SIGINT);
    CheckGracefulStop(interrupted, FinishRunner(child, root / "signal-interrupt.txt"), "SIGINT");

    fs::path const terminated = MakeProject(root / "signal-terminate", 100.0);
    arguments.back() = terminated.string();
    child = StartRunner(arguments, root / "signal-terminate.txt");
    Check(child > 0 && WaitForUpdates(terminated, 2), "a second long training starts");
    kill(child, SIGTERM);
    CheckGracefulStop(terminated, FinishRunner(child, root / "signal-terminate.txt"), "SIGTERM");

    // Under the Studio's control channel the signal stops the run the same way.
    fs::path const supervised = MakeProject(root / "signal-supervised", 100.0);
    ppokit::ipc::Supervisor supervisor;
    std::function<void()> const tick = [&supervisor] { supervisor.Tick(); };
    arguments.back() = supervised.string();
    arguments.push_back("--control");
    arguments.push_back(supervisor.Endpoint());
    child = StartRunner(arguments, root / "signal-supervised.txt");
    Check(child > 0 && WaitForUpdates(supervised, 2, tick) && supervisor.Connected(), "a supervised training starts");
    kill(child, SIGINT);
    CheckGracefulStop(supervised, FinishRunner(child, root / "signal-supervised.txt", tick), "SIGINT under --control");
}

/**
 * @brief A signal received while the Studio pauses the run ends the pause: the run stops with
 *        a save, without waiting to be resumed.
 */
void SignalEndsAPause(fs::path const& root)
{
    fs::path const project = MakeProject(root / "signal-paused", 100.0);
    ppokit::ipc::Supervisor supervisor;
    std::function<void()> const tick = [&supervisor] { supervisor.Tick(); };
    pid_t const child = StartRunner({"train", "--updates", "100000", "--save-every", "100000", "--fresh", "--project",
            project.string(), "--control", supervisor.Endpoint()}, root / "signal-paused.txt");
    Check(child > 0 && WaitForUpdates(project, 2, tick), "a supervised training starts before its pause");
    supervisor.Request(ppokit::ipc::Command::Pause);
    Check(PollUntil(supervisor, [&] { return supervisor.LastState() == ppokit::ipc::State::Paused; },
              std::chrono::seconds(60)),
        "the run pauses");
    std::size_t const paused = JournaledUpdates(project);
    kill(child, SIGTERM);
    Outcome const stopped = FinishRunner(child, root / "signal-paused.txt", tick);
    Check(stopped.code == 0 && Contains(stopped.output, "Stopped on request at update "),
        "a signal stops a paused run without waiting for its resume: " + stopped.output);
    if (stopped.code != 0) return;
    std::uint64_t const saved = ppokit::artifacts::ReadArtifactHeader(project / "checkpoints" / "latest.ppokit").updates;
    // The pause may hold the run during a collection: the update it then completes is saved too.
    Check(saved >= paused && saved <= paused + 1 && JournaledUpdates(project) == saved
            && ReadJson(project / "checkpoints" / "generation.json").at("update") == saved,
        "the paused run saves the generation of its last update before it stops");
    Outcome const resumed = Run("train --resume --updates 1 --project \"" + project.string() + "\"");
    Check(resumed.code == 0 && Contains(resumed.output, "Resuming from"),
        "train --resume continues from the update saved by the interrupted pause: " + resumed.output);
}

/**
 * @brief Rollout, minibatch and epochs (the most training.json accepts) of an update of
 *        millions of optimizer steps: long enough for two signals to arrive during it.
 */
constexpr std::size_t LongUpdateRollout = 65536;
constexpr std::size_t LongUpdateMinibatch = 1;
constexpr std::size_t LongUpdateEpochs = 100;
/** @brief Time left to a run whose journal exists to reach its loop, and to a signal to be handled. */
constexpr std::chrono::milliseconds SignalSettle(300);

/**
 * @brief A second signal is not caught: it ends at once a run that has not reached its
 *        boundary (here, in the middle of a very long update).
 */
void SecondSignalEndsTheRun(fs::path const& root)
{
    fs::path const project = MakeProject(root / "signal-twice", 100.0);
    Json training = ReadJson(project / "training.json");
    training["ppo"]["rollout_steps"] = LongUpdateRollout;
    training["ppo"]["minibatch"] = LongUpdateMinibatch;
    training["ppo"]["epochs"] = LongUpdateEpochs;
    WriteJson(project / "training.json", training);
    pid_t const child = StartRunner({"train", "--updates", "100000", "--save-every", "100000", "--fresh", "--project",
            project.string()}, root / "signal-twice.txt");
    bool started = false;
    for (int poll = 0; poll < ChildPolls && !started; ++poll)
    {
        started = fs::exists(project / "checkpoints" / "metrics.jsonl");
        if (!started) std::this_thread::sleep_for(ChildPoll);
    }
    Check(child > 0 && started, "a training with a very long update starts");
    std::this_thread::sleep_for(SignalSettle);
    kill(child, SIGINT);
    std::this_thread::sleep_for(SignalSettle);
    int code = 0;
    Check(!ChildEnded(child, code) && JournaledUpdates(project) == 0,
        "the first signal waits for the update in progress");
    Check(Contains(ReadText(root / "signal-twice.txt"), "Stopping after this update (Ctrl+C again to kill)"),
        "the first signal is answered at once, before the update in progress ends");
    kill(child, SIGINT);
    Outcome const ended = FinishRunner(child, root / "signal-twice.txt");
    Check(ended.code == -1 && !Contains(ended.output, "Stopped on request"),
        "the second signal has its default action: the process ends without a save: " + ended.output);
}

/** @brief The bench copies of projects (ppokit-bench-*) in the temporary folder. */
std::vector<fs::path> BenchCopies()
{
    std::vector<fs::path> copies;
    for (fs::directory_entry const& entry : fs::directory_iterator(fs::temp_directory_path()))
    {
        if (entry.path().filename().string().rfind("ppokit-bench-", 0) == 0) copies.push_back(entry.path());
    }
    std::sort(copies.begin(), copies.end());
    return copies;
}

/** @brief Ctrl+C during a bench ends it at an update boundary and removes its copy of the project. */
void SignalEndsABenchWithoutLeftovers(fs::path const& root)
{
    fs::path const project = MakeProject(root / "bench-signal", 100.0);
    std::vector<fs::path> const before = BenchCopies();
    fs::path const output = root / "bench-signal.txt";
    pid_t const child = StartRunner({"bench", "--updates", "100000", "--threads", "1", "--project", project.string()},
        output);
    bool started = false;
    for (int poll = 0; poll < ChildPolls && !started; ++poll)
    {
        started = BenchCopies().size() > before.size();
        if (!started) std::this_thread::sleep_for(ChildPoll);
    }
    Check(child > 0 && started, "a long bench starts");
    std::this_thread::sleep_for(SignalSettle);
    kill(child, SIGINT);
    Outcome const stopped = FinishRunner(child, output);
    Check(stopped.code == 0 && Contains(stopped.output, "Bench stopped on request") && BenchCopies() == before,
        "Ctrl+C ends a bench and leaves no copy of the project in the temporary folder: " + stopped.output);
}

/** @brief Episodes per seed and seeds of a campaign far longer than any test waits for. */
constexpr std::size_t EndlessCampaignEpisodes = 1000;
constexpr std::size_t EndlessCampaignSeeds = 100000;

/** @brief Interrupt the first evaluation step. The journal update precedes the checkpoint it evaluates. */
Outcome SignalDuringCampaign(fs::path const& project, std::vector<std::string> const& arguments, int signal)
{
    fs::path const hold = project / "hold-evaluation.fixture";
    fs::path const output = project / "interrupted.txt";
    WriteText(hold, "");
    pid_t const child = StartRunner(arguments, output);
    if (child <= 0) throw std::runtime_error("could not start the campaign in " + project.string());

    bool const evaluating = WaitForFile(project / "held.txt");
    bool const sent = kill(child, evaluating ? signal : SIGKILL) == 0;
    std::ofstream(project / "release.txt") << "";
    Outcome const stopped = FinishRunner(child, output);
    fs::remove(hold);
    if (!evaluating || !sent)
        throw std::runtime_error("could not interrupt the evaluation in " + project.string() + ": " + stopped.output);
    return stopped;
}

/**
 * @brief A stop signal during an evaluation campaign of a training is heard at the next step
 *        of the campaign, not after it; and a run asked to train --until-passed that is
 *        stopped before its suite passed does not exit 0 (success), at a campaign or at an
 *        update boundary.
 */
void SignalStopsACampaignAndIsNoSuccess(fs::path const& root)
{
    fs::path const project = MakeProject(root / "signal-campaign", 100.0);
    // A gate no run passes, played after every update.
    WriteSuite(project, "endless", ">= 2", 1, {}, false);
    Json suite = ReadJson(project / "eval" / "endless.json");
    suite["seeds"]["count"] = EndlessCampaignSeeds;
    suite["episodes"] = EndlessCampaignEpisodes;
    WriteJson(project / "eval" / "endless.json", suite);
    Outcome const stopped = SignalDuringCampaign(project,
        {"train", "--updates", "100000", "--fresh", "--until-passed", "endless", "--project", project.string()}, SIGTERM);
    Check(stopped.code == 3 && Contains(stopped.output, "Stopped on request during the evaluation at update 1")
            && Contains(stopped.output, "Suite 'endless' did not pass by update 1")
            && JournaledUpdates(project) == 1 && ReadJson(project / "checkpoints" / "generation.json").at("update") == 1,
        "a signal stops a campaign at its next step; the run is not reported as passed: " + stopped.output);

    // At an update boundary (the suite is not due): the same exit code.
    fs::path const boundary = MakeProject(root / "signal-until-passed", 100.0);
    WriteSuite(boundary, "late", ">= 2", 100000, {}, false);
    fs::path const boundaryOutput = root / "signal-until-passed.txt";
    pid_t const child = StartRunner({"train", "--updates", "100000", "--save-every", "100000", "--fresh", "--until-passed", "late",
            "--project", boundary.string()}, boundaryOutput);
    Check(child > 0 && WaitForUpdates(boundary, 2), "a training --until-passed starts");
    kill(child, SIGTERM);
    Outcome const atBoundary = FinishRunner(child, boundaryOutput);
    Check(atBoundary.code == 3 && Contains(atBoundary.output, "checkpoint saved.")
            && Contains(atBoundary.output, "Suite 'late' did not pass by update "),
        "SIGTERM before --until-passed is reached exits 3, not 0: " + atBoundary.output);
}

/** @brief A campaign suite that lasts far longer than the test (`endless`), or its usual few episodes. */
void SetCampaignLength(fs::path const& project, bool endless)
{
    fs::path const file = project / "eval" / "campaign.json";
    Json suite = ReadJson(file);
    suite["seeds"]["count"] = endless ? EndlessCampaignSeeds : 3;
    suite["episodes"] = endless ? EndlessCampaignEpisodes : 2;
    WriteJson(file, suite);
}

/** @brief Trains to `update` with an endless campaign there, and interrupts that campaign with `signal`. */
void InterruptCampaign(fs::path const& project, std::uint64_t update, int signal)
{
    SetCampaignLength(project, true);
    SignalDuringCampaign(project, {"train", "--until-update", std::to_string(update), "--project", project.string()}, signal);
    SetCampaignLength(project, false);
    Json const generation = ReadJson(project / "checkpoints" / "generation.json");
    Check(JournaledUpdates(project) == update && generation.at("update") == update && JournaledCampaigns(project).empty()
            && generation.value("pending_campaigns", Json()) == Json::array({"campaign"}),
        "the update is saved and its campaign is not");
}

/**
 * @brief A campaign interrupted after its update was saved is played by the next training,
 *        once, even when no update is left to train; so is the promotion it decides.
 */
void InterruptedCampaignIsPlayedByTheResume(fs::path const& root)
{
    for (int const signal : {SIGTERM, SIGKILL})
    {
        std::string const name = "signal " + std::to_string(signal);
        fs::path const project = MakeProject(root / ("interrupted-campaign-" + std::to_string(signal)), 100.0);
        std::string const at = " --until-update 2 --project \"" + project.string() + "\"";
        WriteSuite(project, "campaign", ">= 0", 2);
        InterruptCampaign(project, 2, signal);
        Outcome const resumed = Run("train" + at);
        fs::path const best = project / "checkpoints" / "best" / "campaign.json";
        Check(resumed.code == 0 && Contains(resumed.output, "evaluation 'campaign' at update 2") && fs::exists(best)
                && ReadJson(best).at("update") == 2,
            name + ": the final policy is evaluated and becomes the BEST: " + resumed.output);
        Outcome const again = Run("train" + at);
        Check(again.code == 0 && JournaledCampaigns(project) == std::vector<std::string>{"campaign@2"},
            name + ": the campaign is played once: " + again.output);
    }

    // The promotion of a curriculum on evaluations: a campaign counted twice would pass two stages.
    fs::path const staged = MakeProject(root / "interrupted-promotion", 100.0);
    std::string const at = " --until-update 1 --project \"" + staged.string() + "\"";
    WriteSuite(staged, "campaign", ">= 0", 1);
    Json stages = Json::array();
    for (char const* const stage : {"first", "second", "third"})
        stages.push_back({{"name", stage}, {"payload", Json::object()}, {"promotion", {{"source", "evaluation"},
            {"suite", "campaign"}, {"metric", "reached.rate"}, {"threshold", 0.0}}}});
    WriteCurriculum(staged, stages);
    InterruptCampaign(staged, 1, SIGKILL);
    Check(PublishedCurriculum(staged).at("stage") == "first", "the interrupted campaign promotes nothing");
    Outcome const resumed = Run("train" + at);
    Check(resumed.code == 0 && PublishedCurriculum(staged).at("stage") == "second",
        "the resume plays the campaign and its promotion: " + resumed.output);
    Outcome const again = Run("train" + at);
    Check(again.code == 0 && PublishedCurriculum(staged).at("stage") == "second"
            && JournaledCampaigns(staged) == std::vector<std::string>{"campaign@1"},
        "and never a second time: " + again.output);
}

/** @brief A stop heard before the campaigns of an update leaves them to the next training. */
void StoppedUpdateKeepsItsCampaign(fs::path const& root)
{
    fs::path const project = MakeProject(root / "stopped-campaign", 100.0);
    WriteSuite(project, "campaign", ">= 0", 1);
    fs::path const output = root / "stopped-campaign.txt";
    pid_t const child = StartRunner({"train", "--updates", "100000", "--fresh", "--project", project.string()}, output);
    Check(child > 0 && WaitForUpdates(project, 2), "a training with a campaign at each update starts");
    kill(child, SIGTERM);
    Outcome const stopped = FinishRunner(child, output);
    std::uint64_t const saved = ReadJson(project / "checkpoints" / "generation.json").at("update").get<std::uint64_t>();
    Outcome const resumed = Run("train --until-update " + std::to_string(saved) + " --project \"" + project.string() + "\"");
    std::vector<std::string> expected;
    for (std::uint64_t update = 1; update <= saved; ++update) expected.push_back("campaign@" + std::to_string(update));
    Check(stopped.code == 0 && resumed.code == 0 && JournaledCampaigns(project) == expected,
        "every update has its campaign, once: " + stopped.output.substr(stopped.output.size() / 2) + resumed.output);
}

/** @brief A stop that comes while the next update is collected leaves its campaign to the next run. */
void StoppedCollectionLeavesItsCampaign(fs::path const& root)
{
    fs::path const project = MakeProject(root / "stopped-collection", 100.0);
    WriteSuite(project, "campaign", ">= 0", 1);
    // The training waits in the middle of its second collection, once the first campaign is played.
    auto const rollout = ReadJson(project / "training.json").at("ppo").at("rollout_steps").get<std::uint64_t>();
    std::ofstream(project / "hold-step.fixture") << rollout + rollout / 2;
    fs::path const output = root / "stopped-collection.txt";
    pid_t const child = StartRunner({"train", "--updates", "100000", "--fresh", "--project", project.string()}, output);
    for (int poll = 0; poll < ChildPolls && child > 0 && !fs::exists(project / "held.txt"); ++poll)
        std::this_thread::sleep_for(ChildPoll);
    Check(JournaledCampaigns(project) == std::vector<std::string>{"campaign@1"}, "the first update has its campaign");
    kill(child, SIGTERM);
    std::ofstream(project / "release.txt") << "";
    Outcome const stopped = FinishRunner(child, output);
    Json const generation = ReadJson(project / "checkpoints" / "generation.json");
    Check(stopped.code == 0 && generation.at("update") == 2
            && generation.value("pending_campaigns", Json()) == Json::array({"campaign"}),
        "the checkpoint of the stop names the campaign it still waits for: " + generation.dump() + stopped.output);
}

/**
 * @brief The status the Studio reads says where the curriculum stands from the start of the
 *        run and at each stage it reaches, without waiting for a checkpoint.
 */
void CurriculumStatusFollowsTheRun(fs::path const& root)
{
    fs::path const project = MakeProject(root / "status-follows", 100.0);
    WriteJson(project / "curriculum.json", Json{{"schema", "ppokit.curriculum/1"}, {"id", "status"},
        {"stages", Json::array({{{"name", "first"}, {"payload", Json::object()}, {"promotion", {{"source", "updates"}, {"updates", 2}}}},
            {{"name", "second"}, {"payload", Json::object()}, {"promotion", {{"source", "updates"}, {"updates", 1000000}}}}})}});
    Json manifest = ReadJson(project / "project.json");
    manifest["externalCurriculum"] = "curriculum.json";
    manifest["externalCurriculumProgress"] = "checkpoints/curriculum-status.json";
    WriteJson(project / "project.json", manifest);
    fs::path const status = project / "checkpoints" / "curriculum-status.json";
    fs::path const output = root / "status-follows.txt";
    // No checkpoint before the stop: --save-every is far beyond what the run reaches.
    pid_t const child = StartRunner({"train", "--updates", "1000000", "--save-every", "1000000", "--fresh", "--project",
            project.string()}, output);
    bool const started = child > 0 && WaitForUpdates(project, 1);
    bool const atStart = fs::exists(status);
    bool const reached = WaitForUpdates(project, 3) && WaitForFile(status);
    // The status of the second stage is written right after the update that passes the first.
    bool second = false;
    for (int poll = 0; poll < ChildPolls && reached && !second; ++poll)
    {
        std::ifstream stream(status);
        Json const read = Json::parse(stream, nullptr, false);
        second = read.is_object() && read.value("stage", "") == "second" && read.value("index", 0) == 1;
        if (!second) std::this_thread::sleep_for(ChildPoll);
    }
    bool const unsaved = !fs::exists(project / "checkpoints" / "generation.json");
    kill(child, SIGTERM);
    Outcome const stopped = FinishRunner(child, output);
    Check(started && atStart, "the status of the curriculum exists from the first update, before any checkpoint");
    Check(second && unsaved, "a stage reached between two checkpoints is in the status at once: " + stopped.output);
    Check(stopped.code == 0, "the run stops as asked: " + stopped.output);
}
#endif

/**
 * @brief An update the learner cannot make (here a value error that overflows, after the
 *        Studio gave a reward channel an absurd weight) ends the run with exit code 1, but
 *        not the work since the last --save-every: the learner undid the update and the
 *        last good state is saved.
 */
void FailedUpdateSavesTheLastGoodState(fs::path const& root)
{
    fs::path const project = MakeProject(root / "failed-update", 100.0);
    ppokit::ipc::Supervisor supervisor;
    auto child = std::async(std::launch::async, [&] {
        return Run("train --updates 100000 --save-every 100000 --fresh --control " + supervisor.Endpoint() + " --project \""
            + project.string() + "\"");
    });
    bool const running = PollUntil(supervisor, [&] { return supervisor.Connected() && JournaledUpdates(project) >= 2; },
        std::chrono::seconds(60));
    Check(running, "the supervised training makes its first updates");
    constexpr double absurdWeight = 1.0e300;
    constexpr std::size_t timeChannel = 1;
    supervisor.SetRewards({1, {{timeChannel, absurdWeight}}});
    Check(PollUntil(supervisor, [&] { return child.wait_for(std::chrono::seconds(0)) == std::future_status::ready; },
              std::chrono::seconds(120)),
        "the run ends on the update it cannot make");
    if (child.wait_for(std::chrono::seconds(0)) != std::future_status::ready)
    {
        supervisor.Request(ppokit::ipc::Command::Stop);
    }
    Outcome const failed = child.get();
    fs::path const latest = project / "checkpoints" / "latest.ppokit";
    Check(failed.code == 1 && fs::exists(latest), "a failed update exits 1 and leaves a checkpoint: " + failed.output);
    if (failed.code != 1 || !fs::exists(latest)) return;
    std::uint64_t const good = ppokit::artifacts::ReadArtifactHeader(latest).updates;
    Check(Contains(failed.output, "Update " + std::to_string(good + 1) + " failed: ")
            && Contains(failed.output, "The last good state, update " + std::to_string(good) + ", is saved"),
        "the message names the update, the cause and the state saved: " + failed.output);
    Check(good >= 2 && good < 100000 && ReadJson(project / "checkpoints" / "generation.json").at("update") == good
            && JournaledUpdates(project) == good,
        "the generation saved is the last update that succeeded, the one the journal ends with");
    Check(ppokit::artifacts::ReadArtifactHeader(project / "checkpoints" / "policy.ppokit").updates == good,
        "the policy saved is the one of that update");

    // The weight is part of the run: resumed as it is, the next update fails again, with nothing more to save.
    Outcome const again = Run("train --resume --updates 1 --project \"" + project.string() + "\"");
    Check(again.code == 1 && Contains(again.output, "Resuming from")
            && Contains(again.output, "Update " + std::to_string(good + 1) + " failed: ")
            && Contains(again.output, "is already saved"),
        "the saved state resumes, and a failure right after a save says the state is already saved: " + again.output);
}

/** @brief The team_line task with a centralized critic, trained by the PPOKit graph networks (MAPPO). */
fs::path MakeTeamGraphProject(fs::path const& folder, std::size_t environments)
{
    fs::create_directories(folder);
    fs::path const fixture(PPOKIT_TEAM_LINE_GRAPH_PROJECT);
    for (char const* file : {"task.json", "network.json"})
        fs::copy_file(fixture / file, folder / file, fs::copy_options::overwrite_existing);
    Json training = ReadJson(fixture / "training.json");
    training["ppo"]["environments"] = environments;
    WriteJson(folder / "training.json", training);
    Json project;
    project["schema"] = "ppokit.project/1";
    project["name"] = "team_line_graph";
    project["libraries"] = {{"environment", PPOKIT_TEAM_LINE_GRAPH_ENVIRONMENT}, {"network", PPOKIT_REACH_NETWORK}};
    project["program"] = {{"executable", "ppokit-run"}, {"train", {"train", "--project", "{project}"}},
        {"evaluate", {"eval", "--project", "{project}"}}, {"inference", {"play", "--project", "{project}"}}};
    WriteJson(folder / "project.json", project);
    return folder;
}

/**
 * @brief A team (MAPPO, PPOKit graph networks) on several environments: the threads change
 *        nothing; curriculum stages that change the team reach every environment between two
 *        of its episodes; a network library of a single environment refuses several.
 * @details The team_line environment refuses a step after a stage without a new episode: a
 * stage given to an environment in the middle of an episode, or an environment left without
 * its reset, fails the run.
 */
void TeamOnSeveralEnvironments(fs::path const& root)
{
    fs::path const oneThread = MakeTeamGraphProject(root / "team-environments-1-thread", 2);
    fs::path const threads = MakeTeamGraphProject(root / "team-environments-2-threads", 2);
    Outcome const first = Run("train --updates 6 --fresh --threads 1 --project \"" + oneThread.string() + "\"");
    Outcome const second = Run("train --updates 6 --fresh --threads 2 --project \"" + threads.string() + "\"");
    Check(first.code == 0 && second.code == 0
            && Contains(second.output, "Collecting from 2 environments on 2 threads."),
        "a team trains on two environments: " + first.output + second.output);
    if (first.code != 0 || second.code != 0) return;
    Check(SameRun(oneThread, threads), "a team's run does not depend on the number of threads");
    RefuseUnsupportedProbes(oneThread);
    fs::path const sampled = MakeTeamGraphProject(root / "team-diagnostics", 2);
    std::string const at = " --project \"" + sampled.string() + "\"";
    auto const refusedLabels = Run("train --updates 1 --team-diagnostics-every 1 --team-roles left,right" + at);
    Check(refusedLabels.code != 0 && !fs::exists(sampled / "checkpoints" / "metrics.jsonl"),
        "wrong number of roles rejected before the journal");
    auto const measured = Run("train --updates 6 --fresh --threads 2 --team-diagnostics-every 2"
        " --team-roles lead,wing,wing --team-identities alpha,bravo,charlie" + at);
    Check(measured.code == 0, "CLI team diagnostics: " + measured.output);
    if (measured.code == 0)
    {
        auto const observed = ppokit::runtime::LoadRunLog(sampled / "checkpoints" / "metrics.jsonl");
        Check(observed.updates.size() == 6, "sampled run retains every update");
        for (auto const& update : observed.updates)
        {
            Check(bool(update.team) == (update.update % 2 == 0), "diagnostics sampled only at absolute multiples");
            if (update.team)
                Check(update.team->slots.size() == 3 && update.team->slots.front().identity == "alpha"
                        && update.team->roles.size() == 2, "labels survive CLI and journal");
        }
        for (char const* name : {"policy.ppokit", "latest.ppokit"})
            Check(CheckpointWithoutDate(oneThread / "checkpoints" / name) ==
                    CheckpointWithoutDate(sampled / "checkpoints" / name),
                "threaded MAPPO diagnostics preserve the baseline checkpoint");
    }
    auto const log = ppokit::runtime::LoadRunLog(oneThread / "checkpoints" / "metrics.jsonl");
    Check(log.updates.size() == 6 && log.updates.front().rewards.steps > 0,
        "the journal of a team on several environments has its updates");

    // At an update: two agents, then one, then three, in both environments at once.
    fs::path const budgeted = MakeTeamGraphProject(root / "team-environments-budget", 2);
    Json const budget{{"source", "updates"}, {"updates", 2}};
    WriteCurriculum(budgeted, Json::array({TeamStage("pair", 2, budget), TeamStage("solo", 1, budget),
        TeamStage("trio", 3, budget)}));
    Outcome const byBudget =
        Run("train --until-curriculum --fresh --threads 2 --project \"" + budgeted.string() + "\"");
    Check(byBudget.code == 0 && Contains(byBudget.output, "Active stage 'solo'")
            && Contains(byBudget.output, "Active stage 'trio'")
            && Contains(byBudget.output, "curriculum ended the training at update 6"),
        "a team on two environments trains across stages of other team sizes: " + byBudget.output);

    // When an episode ends: the other environment takes the new team at the end of its own episode.
    fs::path const promoted = MakeTeamGraphProject(root / "team-environments-episodes", 2);
    Json const episodes{{"source", "episode"}, {"metric", "reached"}, {"window", 3}, {"threshold", 0.0}};
    Json const forever{{"source", "updates"}, {"updates", 100000}};
    WriteCurriculum(promoted, Json::array({TeamStage("pair", 2, episodes), TeamStage("solo", 1, forever)}));
    Outcome const byEpisodes = Run("train --updates 8 --fresh --threads 2 --project \"" + promoted.string() + "\"");
    Check(byEpisodes.code == 0 && Contains(byEpisodes.output, "Promoted after 3 eligible episodes")
            && PublishedCurriculum(promoted).at("stage") == "solo",
        "a stage decided at the end of an episode reaches each environment between two of its episodes: "
            + byEpisodes.output);

    // The test team network (team_sdk.hpp) follows one environment.
    fs::path const native = MakeTeamProject(root / "team-environments-native", 3);
    WriteJson(native / "training.json",
        Json{{"schema", "ppokit.train/1"}, {"ppo", {{"rollout_steps", 16}, {"environments", 2}}}});
    Outcome const refused = Run("train --updates 1 --fresh --project \"" + native.string() + "\"");
    Check(refused.code == 1 && Contains(refused.output, "asks for 2 environments")
            && Contains(refused.output, "collects from 1") && !fs::exists(native / "checkpoints" / "latest.ppokit"),
        "a network library of a single environment refuses several: " + refused.output);
}

/**
 * @brief Trains a team under supervision and, after its first updates, gives its "Progress"
 *        channel a weight the run cannot survive.
 * @param weight The weight: from UnboundedRewardWeight on, the team_line environment no longer
 *        bounds its reward.
 * @return The outcome of the run, once it ended.
 */
Outcome TrainTeamUntilWeightFails(fs::path const& project, double weight)
{
    ppokit::ipc::Supervisor supervisor;
    auto child = std::async(std::launch::async, [&] {
        return Run("train --updates 100000 --save-every 100000 --fresh --control " + supervisor.Endpoint()
            + " --project \"" + project.string() + "\"");
    });
    bool const running = PollUntil(supervisor, [&] { return supervisor.Connected() && JournaledUpdates(project) >= 2; },
        std::chrono::seconds(60));
    Check(running, "the supervised team training makes its first updates");
    constexpr std::size_t progressChannel = 0;
    supervisor.SetRewards({1, {{progressChannel, weight}}});
    Check(PollUntil(supervisor, [&] { return child.wait_for(std::chrono::seconds(0)) == std::future_status::ready; },
              std::chrono::seconds(120)),
        "the team's run ends on the weight it cannot survive");
    if (child.wait_for(std::chrono::seconds(0)) != std::future_status::ready)
    {
        supervisor.Request(ppokit::ipc::Command::Stop);
    }
    return child.get();
}

/**
 * @brief The same for a team (MAPPO, PPOKit graph networks), whose learner updates by itself
 *        at the step that fills its rollout: the update it cannot make is undone, the last
 *        good state is published, the run exits with code 1, and that state resumes.
 */
void FailedTeamUpdateSavesTheLastGoodState(fs::path const& root)
{
    fs::path const project = MakeTeamGraphProject(root / "team-failed-update", 1);
    std::string const at = " --project \"" + project.string() + "\"";
    // Rewards that are finite but overflow the value error: the update fails, not the steps.
    constexpr double overflowingWeight = 1.0e30;
    Outcome const failed = TrainTeamUntilWeightFails(project, overflowingWeight);
    fs::path const latest = project / "checkpoints" / "latest.ppokit";
    Check(failed.code == 1 && fs::exists(latest),
        "a team's failed update exits 1 and leaves a checkpoint: " + failed.output);
    if (failed.code != 1 || !fs::exists(latest)) return;
    std::uint64_t const good = ppokit::artifacts::ReadArtifactHeader(latest).updates;
    Check(Contains(failed.output, "Update " + std::to_string(good + 1) + " failed: ")
            && Contains(failed.output, "non-finite")
            && Contains(failed.output, "The last good state, update " + std::to_string(good) + ", is saved"),
        "the message names the team's update, the cause and the state saved: " + failed.output);
    Check(good >= 2 && good < 100000 && ReadJson(project / "checkpoints" / "generation.json").at("update") == good
            && JournaledUpdates(project) == good
            && ppokit::artifacts::ReadArtifactHeader(project / "checkpoints" / "policy.ppokit").updates == good,
        "the team's generation saved is the last update that succeeded, the one the journal ends with");

    // The weight is part of the run: resumed as it is, the next update fails again, with nothing more to save.
    Outcome const again = Run("train --resume --updates 1" + at);
    Check(again.code == 1 && Contains(again.output, "Resuming from")
            && Contains(again.output, "Update " + std::to_string(good + 1) + " failed: ")
            && Contains(again.output, "is already saved"),
        "the team's saved state resumes, and a failure right after a save says so: " + again.output);

    // With the weight put right, the run goes on from the state saved after the failure.
    Json generation = ReadJson(project / "checkpoints" / "generation.json");
    generation["reward_weights"] = Json::array({1.0, 1.0});
    WriteJson(project / "checkpoints" / "generation.json", generation);
    Outcome const resumed = Run("train --resume --updates 2" + at);
    Check(resumed.code == 0 && Contains(resumed.output, "Resuming from")
            && ppokit::artifacts::ReadArtifactHeader(latest).updates == good + 2
            && JournaledUpdates(project) == good + 2,
        "a team resumed from the state saved after a failed update trains on: " + resumed.output);

    // A reward that is not finite is refused at its step, during the rollout: no update failed,
    // the learner undid nothing and saves nothing, and the run says what was refused.
    fs::path const refusing = MakeTeamGraphProject(root / "team-refused-step", 1);
    constexpr double infiniteRewardWeight = 1.0e300;
    Outcome const refused = TrainTeamUntilWeightFails(refusing, infiniteRewardWeight);
    Check(refused.code == 1 && Contains(refused.output, "non-finite reward")
            && Contains(refused.output, "the team learner refused step ")
            && Contains(refused.output, "nothing of that rollout is saved") && !Contains(refused.output, " failed: ")
            && !fs::exists(refusing / "checkpoints" / "latest.ppokit"),
        "a team whose step is refused during the rollout ends with code 1, is not reported as a failed update "
        "and saves no rollout in progress: " + refused.output);
}

/** @brief A JSON value with its keys sorted, to compare documents written with different key orders. */
nlohmann::json Sorted(Json const& value)
{
    return nlohmann::json::parse(value.dump());
}

/** @brief The updates of the snapshots history/index.json lists. */
std::vector<std::uint64_t> HistoryUpdates(fs::path const& project)
{
    std::vector<std::uint64_t> updates;
    Json const index = ReadJson(project / "checkpoints" / "history" / "index.json");
    for (Json const& snapshot : index.at("snapshots"))
        updates.push_back(snapshot.at("update").get<std::uint64_t>());
    return updates;
}

/** @brief Updates a failure test lets succeed before the one that fails. */
constexpr std::uint64_t GoodUpdates = 2;
/** @brief Options of the failing runs and of their twins: one save at the end, a snapshot at every update. */
constexpr char const* FailureRunOptions = " --save-every 100000 --history-every 1";

/**
 * @brief The update GoodUpdates + 1 of a project fails: its environment's rewards overflow the
 *        value error from the first step of that update's rollout (unbounded-step.fixture).
 */
void FailUpdateAfterGoodOnes(fs::path const& project)
{
    std::size_t const rolloutSteps = ReadJson(project / "training.json").at("ppo").at("rollout_steps").get<std::size_t>();
    if (!(std::ofstream(project / "unbounded-step.fixture") << GoodUpdates * rolloutSteps + 1))
        throw std::runtime_error("cannot write the unbounded step fixture");
}

/** @brief A curriculum whose window moves with every training episode and never promotes in a test. */
Json WatchingStage(Json stage)
{
    stage["promotion"] = Json{{"source", "episode"}, {"metric", "reached"}, {"window", 1000}, {"threshold", 1.0}};
    return stage;
}

/**
 * @brief After a failed update, a project holds what a save at the last completed update holds,
 *        and resumes as that save does.
 * @details `failing` trains until its update GoodUpdates + 1 fails; `twin`, the same project,
 * trains GoodUpdates updates and stops. Their learner, policy, generation (environment states,
 * curriculum, reward weights), journal (no line of the failed update), curriculum status and
 * history are then the same, the creation time of the artifacts aside; so are they after both
 * resume (train --resume) with bounded rewards.
 * @param what The kind of run, for the messages.
 */
void CheckFailureMatchesTwin(fs::path const& failing, fs::path const& twin, std::string const& what)
{
    FailUpdateAfterGoodOnes(failing);
    FailUpdateAfterGoodOnes(twin);
    std::string const options = std::string(FailureRunOptions) + " --project \"";
    Outcome const failed = Run("train --fresh --updates 100000" + options + failing.string() + "\"");
    Outcome const stopped =
        Run("train --fresh --updates " + std::to_string(GoodUpdates) + options + twin.string() + "\"");
    std::string const good = std::to_string(GoodUpdates);
    Check(failed.code == 1 && Contains(failed.output, "Update " + std::to_string(GoodUpdates + 1) + " failed: ")
            && Contains(failed.output, "The last good state, update " + good + ", is saved as a save at that update")
            && Contains(failed.output, "not bit-identical"),
        what + ": the failed update exits 1 and says what resuming restarts from: " + failed.output);
    Check(stopped.code == 0, what + ": the twin trains to the last good update: " + stopped.output);
    if (failed.code != 1 || stopped.code != 0) return;
    fs::path const status = fs::path("checkpoints") / "curriculum-status.json";
    Check(SameRun(failing, twin) && JournaledUpdates(failing) == GoodUpdates,
        what + ": learner, policy, environment states, curriculum, reward weights and journal published after the "
               "failure are those of a save at the last good update");
    Check(!ReadText(failing / status).empty() && ReadText(failing / status) == ReadText(twin / status)
            && HistoryUpdates(failing) == HistoryUpdates(twin),
        what + ": the curriculum status and the history are those of that save");

    for (fs::path const& project : {failing, twin}) fs::remove(project / "unbounded-step.fixture");
    Outcome const resumed = Run("train --resume --updates 2" + options + failing.string() + "\"");
    Outcome const twinResumed = Run("train --resume --updates 2" + options + twin.string() + "\"");
    Check(resumed.code == 0 && twinResumed.code == 0
            && Contains(resumed.output, "Resuming from") && Contains(resumed.output, "at update " + good)
            && SameRun(failing, twin) && JournaledUpdates(failing) == GoodUpdates + 2,
        what + ": train --resume continues from the last good update as from its save: " + resumed.output);
}

/** @brief A single agent (PPO, PPOKit graph networks) whose curriculum counts its training episodes. */
void FailedUpdatePublishesTheLastUpdate(fs::path const& root)
{
    std::vector<fs::path> projects;
    for (char const* name : {"failed-update-exact", "failed-update-twin"})
    {
        projects.push_back(MakeProject(root / name, 100.0));
        WriteCurriculum(projects.back(), Json::array({WatchingStage({{"name", "watched"}, {"payload", Json::object()}})}));
    }
    CheckFailureMatchesTwin(projects[0], projects[1], "PPO");
}

/** @brief The same for a team (MAPPO), whose learner updates at the step that fills its rollout. */
void FailedTeamUpdatePublishesTheLastUpdate(fs::path const& root)
{
    std::vector<fs::path> projects;
    for (char const* name : {"team-failed-update-exact", "team-failed-update-twin"})
    {
        projects.push_back(MakeTeamGraphProject(root / name, 1));
        WriteCurriculum(projects.back(), Json::array({WatchingStage(TeamStage("pair", 2, Json::object()))}));
    }
    CheckFailureMatchesTwin(projects[0], projects[1], "MAPPO");
}

/**
 * @brief What `timeline` must give for a suite: the same files when run twice, and for the
 *        snapshot of the published update the score `eval` gives the LATEST policy.
 * @param updates Updates of the snapshots the timeline must list.
 * @return The timeline document (empty when the command failed).
 */
Json CheckTimeline(fs::path const& project, std::vector<std::uint64_t> const& updates, std::string const& what)
{
    std::string const at = " --project \"" + project.string() + "\"";
    fs::path const folder = project / "checkpoints" / "timeline" / "smoke";
    Outcome const built = Run("timeline --suite smoke --episodes 2" + at);
    Check(built.code == 0 && Contains(built.output, (folder / "timeline.json").string()),
        what + ": timeline plays every snapshot and prints its file: " + built.output);
    if (built.code != 0) return {};
    std::map<std::string, std::string> const first = Fingerprint(folder);
    Outcome const again = Run("timeline --suite smoke --episodes 2" + at);
    Check(again.code == 0 && Fingerprint(folder) == first, what + ": timeline run twice gives identical files");
    Check(!fs::exists(project / "checkpoints" / "evaluation_smoke.json") && !fs::exists(project / "checkpoints" / "best"),
        what + ": timeline writes no evaluation report and no BEST");

    Json const timeline = ReadJson(folder / "timeline.json");
    std::vector<std::uint64_t> listed;
    for (Json const& snapshot : timeline.at("snapshots")) listed.push_back(snapshot.at("update").get<std::uint64_t>());
    Check(timeline.at("schema") == "ppokit.timeline/1" && timeline.at("suite") == "smoke"
            && timeline.at("suite_sha256").get<std::string>().size() == 64 && timeline.contains("task_contract")
            && timeline.at("recorded_episodes") == 2 && listed == updates,
        what + ": timeline.json is the documented schema and lists the snapshots of the history");

    // The newest snapshot is the published update: eval of the LATEST policy scores the same.
    Outcome const evaluated = Run("eval --suite smoke" + at);
    Check(evaluated.code == 0 || evaluated.code == 3, what + ": eval runs: " + evaluated.output);
    Json const evaluation = ReadJson(project / "checkpoints" / "evaluation_smoke.json");
    Json const& newest = timeline.at("snapshots").back();
    Check(evaluation.at("update") == newest.at("update")
            && Sorted(newest.at("report").at("metrics")) == Sorted(evaluation.at("metrics"))
            && Sorted(newest.at("report").at("episodes")) == Sorted(evaluation.at("episodes"))
            && Sorted(newest.at("report").at("aggregates")) == Sorted(evaluation.at("aggregates"))
            && newest.at("report").at("episodes").size() == evaluation.at("episodes").size()
            && newest.at("mean_return") == evaluation.at("metrics").at("mean_return")
            && newest.at("mean_length") == evaluation.at("metrics").at("mean_length")
            && newest.at("passed") == evaluation.at("passed"),
        what + ": the newest snapshot's score is the score eval gives the LATEST policy");
    fs::remove(project / "checkpoints" / "evaluation_smoke.json");
    return timeline;
}

/**
 * @brief The learning history (train --history-every) changes nothing of the training, and
 *        `timeline` replays its snapshots on the same seeded episodes (single agent, PPO).
 */
void HistoryAndTimeline(fs::path const& root)
{
    fs::path const plain = MakeProject(root / "history-plain", 100.0);
    fs::path const kept = MakeProject(root / "history-kept", 100.0);
    for (fs::path const& project : {plain, kept}) WriteSuite(project, "smoke", ">= 0", 1000, {}, false);
    std::string const atPlain = " --project \"" + plain.string() + "\"";
    std::string const at = " --project \"" + kept.string() + "\"";
    fs::path const history = kept / "checkpoints" / "history";

    Outcome const without = Run("train --fresh --updates 6" + atPlain);
    Outcome const with = Run("train --fresh --updates 6 --history-every 2 --history-keep 3" + at);
    Check(without.code == 0 && with.code == 0, "the reach project trains with and without a history: " + with.output);
    Check(SameRun(plain, kept), "the history changes no weight, optimizer, generator, state or journal value");
    Check(CheckpointBody(plain / "checkpoints" / "latest.ppokit") == CheckpointBody(kept / "checkpoints" / "latest.ppokit")
            && CheckpointBody(plain / "checkpoints" / "policy.ppokit")
                == CheckpointBody(kept / "checkpoints" / "policy.ppokit"),
        "the payloads of the training checkpoint and of the policy are the same bytes");
    Check(!fs::exists(plain / "checkpoints" / "history"), "without --history-every no history is written");

    // Snapshots at updates 0, 2, 4 and 6, three kept: 4 has the closest neighbours and goes.
    Check(HistoryUpdates(kept) == std::vector<std::uint64_t>{0, 2, 6}, "the history keeps update 0 and thins to its limit");
    Json const index = ReadJson(history / "index.json");
    Check(index.at("schema") == "ppokit.history/1" && index.at("every") == 2 && index.at("keep") == 3
            && index.at("snapshots").back().at("policy_sha256")
                == ppokit::artifacts::Sha256OfFile(history / "00000006" / "policy.ppokit"),
        "the index records the run's settings and the digest of each policy");
    std::size_t entries = 0;
    for (fs::directory_entry const& entry : fs::directory_iterator(history))
    {
        (void)entry;
        ++entries;
    }
    Check(entries == 4 && !fs::exists(history / "00000004"), "the history folder holds three snapshots and the index");
    auto const header = ppokit::artifacts::ReadArtifactHeader(history / "00000006" / "policy.ppokit");
    Check(header.updates == 6 && ppokit::artifacts::ReadArtifactHeader(history / "00000000" / "policy.ppokit").updates == 0
            && CheckpointWithoutDate(history / "00000006" / "policy.ppokit")
                == CheckpointWithoutDate(kept / "checkpoints" / "policy.ppokit"),
        "a snapshot is the policy artifact of its update; the newest is the published policy");
    Json const generation = ReadJson(kept / "checkpoints" / "generation.json");
    Json const context = ReadJson(history / "00000006" / "context.json");
    Check(context.at("state") == generation.at("state") && context.at("reward_weights") == generation.at("reward_weights"),
        "its context is the state and the reward weights published with that update");

    Json const timeline = CheckTimeline(kept, {0, 2, 6}, "reach");
    if (timeline.is_null()) return;
    fs::path const folder = kept / "checkpoints" / "timeline" / "smoke";
    Json const& second = timeline.at("snapshots").at(1);
    Check(second.at("replay") == "00000002.ppkr" && fs::exists(folder / "00000002.ppkr")
            && fs::exists(folder / "00000000.ppkr") && fs::exists(folder / "00000006.ppkr"),
        "each snapshot has its replay, named after its update");
    std::vector<ppokit::view::ReplayFrame> const frames = ppokit::view::ReadReplay(folder / "00000002.ppkr");
    std::size_t const recordedSteps = second.at("report").at("episodes").at(0).at("length").get<std::size_t>()
        + second.at("report").at("episodes").at(1).at("length").get<std::size_t>();
    Check(second.at("report").at("episodes").size() == 6 && !frames.empty() && frames.back().episode == 1
            && frames.size() == recordedSteps + 2,
        "the score covers the whole suite, the replay its first two episodes");

    // A snapshot is an ordinary policy with its context: eval plays it as timeline did.
    Outcome const single = Run("eval --suite smoke --policy checkpoints/history/00000002/policy.ppokit --environment-state \""
        + (history / "00000002" / "context.json").string() + "\"" + at);
    Check(single.code == 0 || single.code == 3, "eval plays a snapshot of the history: " + single.output);
    if (single.code == 0 || single.code == 3)
    {
        Json const evaluation = ReadJson(kept / "checkpoints" / "evaluation_smoke.json");
        Check(Sorted(evaluation.at("metrics")) == Sorted(second.at("report").at("metrics"))
                && Sorted(evaluation.at("episodes")) == Sorted(second.at("report").at("episodes")),
            "eval of a snapshot with its context gives the score of the timeline");
    }

    // A resumed run goes on, still identical to the run without history.
    Outcome const resumedPlain = Run("train --resume --updates 2" + atPlain);
    Outcome const resumed = Run("train --resume --updates 2 --history-every 2 --history-keep 3" + at);
    Check(resumedPlain.code == 0 && resumed.code == 0 && SameRun(plain, kept),
        "a resumed run is the same with a history: " + resumed.output);
    Check(HistoryUpdates(kept) == std::vector<std::uint64_t>{0, 2, 8}, "the history goes on across sessions");
    Outcome const refreshed = Run("timeline --suite smoke" + at);
    Check(refreshed.code == 0 && !fs::exists(folder / "00000006.ppkr") && fs::exists(folder / "00000008.ppkr")
            && ReadJson(folder / "timeline.json").at("recorded_episodes") == 1,
        "a timeline rebuilt after thinning drops the replays of the snapshots removed; one episode by default");

    // A rebuild that fails half-way (the context of its last snapshot no longer reads, after
    // the replays of the first two were recorded again with two episodes) publishes nothing:
    // the former timeline.json, replays and X-rays stay together, and nothing is left staged.
    std::map<std::string, std::string> const published = Fingerprint(folder);
    fs::path const lastContext = history / "00000008" / "context.json";
    std::string const context8 = ReadText(lastContext);
    std::ofstream(lastContext, std::ios::binary | std::ios::trunc) << "{ cut";
    Outcome const failedBuild = Run("timeline --suite smoke --episodes 2" + at);
    std::ofstream(lastContext, std::ios::binary | std::ios::trunc) << context8;
    std::vector<std::string> timelineFolders;
    for (fs::directory_entry const& entry : fs::directory_iterator(kept / "checkpoints" / "timeline"))
        timelineFolders.push_back(entry.path().filename().string());
    Check(failedBuild.code == 1 && Fingerprint(folder) == published
            && timelineFolders == std::vector<std::string>{"smoke"},
        "a timeline build that fails leaves the former timeline whole: " + failedBuild.output);
    // A build interrupted outright (Ctrl+C) leaves its staging folder: the next build sweeps it.
    fs::create_directories(kept / "checkpoints" / "timeline" / ".stage-smoke");
    std::ofstream(kept / "checkpoints" / "timeline" / ".stage-smoke" / "00000000.ppkr", std::ios::binary) << "cut";
    Check(Run("timeline --suite smoke" + at).code == 0 && Fingerprint(folder) == published
            && !fs::exists(kept / "checkpoints" / "timeline" / ".stage-smoke"),
        "the next build removes what an interrupted one left, and publishes the same files");

    // A run killed after a snapshot beyond its last checkpoint left it: a resume without
    // --history-every drops it, since that trajectory no longer exists.
    fs::copy(history / "00000008", history / "00000012", fs::copy_options::recursive);
    Outcome const withoutHistory = Run("train --resume --updates 1" + at);
    Check(withoutHistory.code == 0 && HistoryUpdates(kept) == std::vector<std::uint64_t>{0, 2, 8}
            && !fs::exists(history / "00000012") && ReadJson(history / "index.json").at("snapshots").size() == 3,
        "a resume without --history-every drops the snapshots beyond its checkpoint: " + withoutHistory.output);

    // The history is a convenience: a resume that cannot tidy it (its index cannot be written
    // here; a folder held on Windows) says so and trains on.
    fs::copy(history / "00000008", history / "00000012", fs::copy_options::recursive);
    fs::remove(history / "index.json");
    fs::create_directories(history / "index.json");
    Outcome const untidy = Run("train --resume --updates 1" + at);
    fs::remove_all(history / "index.json");
    Check(untidy.code == 0 && Contains(untidy.output, "The learning history could not be tidied")
            && Contains(untidy.output, "update 10/10"),
        "a resume whose history cannot be tidied reports it and trains: " + untidy.output);

    // Options and commands that do not apply.
    Outcome const none = Run("timeline" + atPlain);
    Check(none.code == 1 && Contains(none.output, "--history-every"), "timeline without a history says how to keep one: " + none.output);
    Check(Run("eval --history-every 2" + at).code == 2 && Run("train --history-keep 4" + at).code == 2
            && Run("train --history-every 2 --history-keep 1" + at).code == 2 && Run("train --history-every 0" + at).code == 2,
        "the history options are checked");

    // A fresh run starts its own history: the former one is archived with its run.
    Outcome const fresh = Run("train --fresh --updates 2 --history-every 1" + at);
    Check(fresh.code == 0 && HistoryUpdates(kept) == std::vector<std::uint64_t>{0, 1, 2}
            && !fs::exists(kept / "checkpoints" / "timeline"),
        "a fresh run starts a new history and leaves no timeline of the former run: " + fresh.output);
    std::vector<fs::path> const archives = Archives(kept);
    Check(!archives.empty() && fs::exists(archives.back() / "history" / "00000008" / "policy.ppokit")
            && fs::exists(archives.back() / "timeline" / "smoke" / "timeline.json"),
        "the former history and its timeline are archived with the former run");
}

/**
 * @brief timeline and a training run never work on a project together: the training thins
 *        the history timeline reads. timeline is refused while a training holds the project,
 *        leaves no timeline behind, and works once the training has stopped.
 */
void TimelineWaitsForTheTraining(fs::path const& root)
{
    fs::path const project = MakeProject(root / "timeline-during-training", 100.0);
    WriteSuite(project, "smoke", ">= 0", 100000, {}, false);
    std::string const at = " --project \"" + project.string() + "\"";
    ppokit::ipc::Supervisor supervisor;
    auto training = std::async(std::launch::async, [&] {
        return Run("train --fresh --updates 100000 --history-every 1 --history-keep 2 --control " + supervisor.Endpoint() + at);
    });
    bool const running = PollUntil(supervisor, [&] { return supervisor.Connected() && JournaledUpdates(project) >= 3; },
        std::chrono::seconds(60));
    Check(running, "a training that thins its history at every update is running");
    Outcome const during = Run("timeline --suite smoke" + at);
    Check(during.code == 1 && Contains(during.output, "a training run holds this project")
            && Contains(during.output, "once it has stopped")
            && !fs::exists(project / "checkpoints" / "timeline"),
        "timeline is refused while a training run holds the project: " + during.output);
    supervisor.Request(ppokit::ipc::Command::Stop);
    Check(PollUntil(supervisor, [&] { return training.wait_for(std::chrono::seconds(0)) == std::future_status::ready; },
              std::chrono::seconds(60)),
        "the training stops");
    Outcome const trained = training.get();
    Check(trained.code == 0 && !Contains(trained.output, "was not kept"),
        "the refused timeline disturbed no snapshot of the training: " + trained.output);
    Outcome const after = Run("timeline --suite smoke" + at);
    Check(after.code == 0 && fs::exists(project / "checkpoints" / "timeline" / "smoke" / "timeline.json")
            && ReadJson(project / "checkpoints" / "timeline" / "smoke" / "timeline.json").at("snapshots").size() == 2,
        "once the training has stopped, timeline plays the snapshots it kept: " + after.output);
}

/** @brief The same for a team (MAPPO, PPOKit graph networks): its task has no world, so no replay. */
void TeamHistoryAndTimeline(fs::path const& root)
{
    fs::path const plain = MakeTeamGraphProject(root / "team-history-plain", 2);
    fs::path const kept = MakeTeamGraphProject(root / "team-history-kept", 2);
    for (fs::path const& project : {plain, kept}) WriteSuite(project, "smoke", ">= 0", 1000, {}, false);
    Outcome const without = Run("train --fresh --updates 6 --project \"" + plain.string() + "\"");
    Outcome const with = Run("train --fresh --updates 6 --history-every 3 --project \"" + kept.string() + "\"");
    Check(without.code == 0 && with.code == 0, "the team trains with and without a history: " + with.output);
    Check(SameRun(plain, kept), "a team's history changes no weight, optimizer, generator, state or journal value");
    Check(CheckpointBody(plain / "checkpoints" / "latest.ppokit") == CheckpointBody(kept / "checkpoints" / "latest.ppokit")
            && CheckpointBody(plain / "checkpoints" / "policy.ppokit")
                == CheckpointBody(kept / "checkpoints" / "policy.ppokit"),
        "the payloads of the team's training checkpoint and policy are the same bytes");
    Check(HistoryUpdates(kept) == std::vector<std::uint64_t>{0, 3, 6}, "a team's history keeps its snapshots");
    Check(CheckpointWithoutDate(kept / "checkpoints" / "history" / "00000006" / "policy.ppokit")
            == CheckpointWithoutDate(kept / "checkpoints" / "policy.ppokit"),
        "the newest snapshot of a team is its published policy");
    Json const timeline = CheckTimeline(kept, {0, 3, 6}, "team");
    if (timeline.is_null()) return;
    Check(timeline.at("snapshots").at(0).at("replay").is_null()
            && !fs::exists(kept / "checkpoints" / "timeline" / "smoke" / "00000000.ppkr"),
        "a task without a world has scores and no replay");
}

/** @brief The world group the team_line environments built with a world publish: each agent's position. */
Json TeamLineWorld()
{
    return Json{{"place", {{"fields", {"position"}}}}};
}

/** @brief Gives a project another environment library and a world section in its task.json. */
void GiveWorld(fs::path const& project, std::string const& environment, Json const& world)
{
    Json task = ReadJson(project / "task.json");
    task["world"] = world;
    WriteJson(project / "task.json", task);
    Json manifest = ReadJson(project / "project.json");
    manifest["libraries"]["environment"] = environment;
    WriteJson(project / "project.json", manifest);
}

/** @brief A suite "smoke" of two seeds and two episodes each, with one gate that always passes. */
void WriteSmokeSuite(fs::path const& project, std::string const& metric)
{
    Json suite;
    suite["schema"] = "ppokit.eval/1";
    suite["suite"] = "smoke";
    suite["seeds"] = {{"first", 301}, {"count", 2}};
    suite["episodes"] = 2;
    suite["gates"] = {{metric, ">= 0"}};
    fs::create_directories(project / "eval");
    WriteJson(project / "eval" / "smoke.json", suite);
}

/** @brief The pong game (a categorical action) with the environment that publishes a world. */
fs::path MakePongProject(fs::path const& folder)
{
    fs::path const pong(PPOKIT_PONG_DIR);
    fs::create_directories(folder);
    for (char const* file : {"task.json", "network.json", "training.json"})
        fs::copy_file(pong / file, folder / file, fs::copy_options::overwrite_existing);
    Json project;
    project["schema"] = "ppokit.project/1";
    project["name"] = "pong_xray";
    project["libraries"] = {{"environment", PPOKIT_PONG_WORLD_ENVIRONMENT}, {"network", PPOKIT_REACH_NETWORK}};
    project["program"] = {{"executable", "ppokit-run"}, {"train", {"train", "--project", "{project}"}},
        {"evaluate", {"eval", "--project", "{project}"}}, {"inference", {"play", "--project", "{project}"}}};
    WriteJson(folder / "project.json", project);
    GiveWorld(folder, PPOKIT_PONG_WORLD_ENVIRONMENT,
        Json{{"ball", {{"fields", {"world_ball_x", "world_ball_y", "world_ball_vx", "world_ball_vy"}}}},
            {"paddle", {{"fields", {"world_paddle_x"}}}}});
    WriteSmokeSuite(folder, "success.rate");
    return folder;
}

/**
 * @brief eval --replay --xray on a trained project: the X-ray is verified, has one record per
 *        replay frame, is the same bytes when recorded twice, and changes neither the replay
 *        nor the evaluation report.
 * @param project Trained project with a suite "smoke" and a world.
 * @param what Name of the project in the messages.
 * @return The X-ray read back; without records when the evaluation failed.
 */
ppokit::view::Xray CheckEvaluationXray(fs::path const& project, std::string const& what)
{
    std::string const at = " --project \"" + project.string() + "\"";
    fs::path const replay = project / "checkpoints" / "evaluation_smoke.ppkr";
    fs::path const report = project / "checkpoints" / "evaluation_smoke.json";
    fs::path const sidecar = project / "checkpoints" / "evaluation_smoke.xray";
    Outcome const plain = Run("eval --suite smoke --replay" + at);
    Check(plain.code == 0 && fs::exists(replay) && !fs::exists(sidecar) && !Contains(plain.output, "X-ray"),
        what + ": without --xray no X-ray is written: " + plain.output);
    std::string const plainReplay = ReadText(replay);
    std::string const plainReport = ReadText(report);

    Outcome const first = Run("eval --suite smoke --replay --xray" + at);
    Check(first.code == 0 && fs::exists(sidecar) && Contains(first.output, "records (verified)")
            && Contains(first.output, sidecar.string()),
        what + ": eval --replay --xray writes the X-ray beside the replay: " + first.output);
    if (first.code != 0 || !fs::exists(sidecar)) return {};
    Check(ReadText(replay) == plainReplay && ReadText(report) == plainReport,
        what + ": the replay and the evaluation report are the same bytes with and without --xray");
    std::string const firstBytes = ReadText(sidecar);
    Outcome const second = Run("eval --suite smoke --replay --xray" + at);
    Check(second.code == 0 && ReadText(sidecar) == firstBytes && ReadText(replay) == plainReplay
            && ReadText(report) == plainReport,
        what + ": recorded twice, the X-ray is the same bytes");

    ppokit::view::Xray const xray = ppokit::view::ReadXray(sidecar);
    std::size_t const frames = ppokit::view::ReadReplay(replay).size();
    Check(xray.header.verified, what + ": the shadow played, bit for bit, the actions of the network library");
    Check(frames != 0 && xray.records.size() == frames, what + ": the X-ray has one record per replay frame");
    Check(xray.header.policySha256 == ReadJson(report).at("policy_sha256").get<std::string>(),
        what + ": the X-ray names the policy of the report");
    return xray;
}

/** @brief Shift the recorded paddle input without writing to the project or trusting a different policy. */
void CheckPongShift(fs::path const& project, ppokit::view::Xray const& xray)
{
    fs::path const folder = project / "checkpoints";
    fs::path const source = folder / "evaluation_smoke.xray";
    fs::path const mismatch = folder / "mismatched.xray";
    std::string bytes = ReadText(source);
    char& digit = bytes.at(bytes.find(xray.header.policySha256));
    digit = digit == '0' ? '1' : '0';
    std::ofstream(mismatch, std::ios::binary) << bytes;
    Check(ppokit::view::ReadXray(mismatch).header.policySha256 != xray.header.policySha256,
        "shift: the second recording is readable and differs only in the policy digest");

    auto command = [&](fs::path const& file) {
        return "xray-shift --project \"" + project.string() + "\" --policy \"" + (folder / "policy.ppokit").string()
            + "\" --xray-file \"" + file.string() + "\" --record 0 --coordinate 4 --delta 0.1 --lower -1";
    };
    auto const before = Fingerprint(project);
    std::string const base = command(source);
    Outcome const result = Run(base + " --upper 1");
    Json const report = Json::parse(result.output, nullptr, false);
    Check(result.code == 0 && report.is_object(), "shift: expected a JSON decision pair: " + result.output);
    if (report.is_object())
    {
        auto const& record = xray.records.front();
        float const* row = record.Row(xray.layout, 0);
        float const paddle = row[ppokit::view::XrayLayout::Observation + 4];
        auto const& original = report.at("original");
        auto const& shifted = report.at("shifted");
        Check(report.at("record") == 0 && report.at("coordinate") == 4 && report.at("episode") == record.episode
                && report.at("step") == record.step && original.at("input").get<float>() == paddle
                && shifted.at("input").get<float>() == paddle + 0.1F,
            "shift: zero-based decision and paddle coordinate, with the requested offset");
        auto const expected = ppokit::view::CategoricalProbabilities(row + xray.layout.CategoricalLogit(), nullptr, 3);
        auto const actual = original.at("probabilities").get<std::vector<double>>();
        auto const changed = shifted.at("probabilities").get<std::vector<double>>();
        Check(original.at("action") == row[xray.layout.Action()] && actual == expected,
            "shift: the reference action and distribution match the recording");
        auto const mode = std::distance(changed.begin(), std::max_element(changed.begin(), changed.end()));
        Check(changed.size() == 3 && std::abs(changed[0] + changed[1] + changed[2] - 1.0) < 1e-12
                && shifted.at("action") == mode,
            "shift: the reported action is a mode of the shifted distribution");
    }
    Outcome const relative = Run("xray-shift --project \"" + project.string()
        + "\" --policy checkpoints/policy.ppokit --xray-file checkpoints/evaluation_smoke.xray"
          " --record 0 --coordinate 4 --delta 0.1 --lower -1 --upper 1");
    Check(relative.code == 0 && relative.output == result.output, "shift: resolve files relative to the project");
    Check(Run(base).code == 2 && Run(base + " --upper 1 --record 0").code == 2,
        "shift: missing and duplicate arguments are usage errors");
    Outcome const outside = Run(base + " --upper 0.01");
    Check(outside.code == 1 && Contains(outside.output, "bounds"), "shift: the paddle must stay inside the bounds");
    Outcome const wrong = Run(command(mismatch) + " --upper 1");
    Check(wrong.code == 1 && Contains(wrong.output, "SHA-256"), "shift: refuse an unrelated policy digest");
    Check(Fingerprint(project) == before, "shift: accepted and rejected requests leave all project files unchanged");
    // An offline analyst need not have the DLLs of the project's observers.
    fs::path const offline = project.parent_path() / "offline-shift";
    fs::create_directories(offline);
    for (auto const* name : {"project.json", "task.json", "training.json"})
        fs::copy_file(project / name, offline / name, fs::copy_options::overwrite_existing);
    auto graph = ReadJson(project / "network.json");
    graph["components"] = {"uninstalled_observer"};
    WriteJson(offline / "network.json", graph);
    auto offlineCommand = base;
    offlineCommand.replace(offlineCommand.find(project.string()), project.string().size(), offline.string());
    Outcome const offlineResult = Run(offlineCommand + " --upper 1");
    Check(offlineResult.code == 0 && offlineResult.output == result.output,
        "shift: offline analysis opens no observer library: " + offlineResult.output);
}

/** @brief Audit every decision of a recorded Pong evaluation with the original policy. */
void CheckPongAudit(fs::path const& project, ppokit::view::Xray const& xray)
{
    fs::path const folder = project / "checkpoints";
    fs::path const source = folder / "evaluation_smoke.xray";
    fs::path const policy = folder / "policy.ppokit";
    fs::path const variants = project.parent_path() / "xray-audit-inputs";
    fs::create_directories(variants);
    auto const before = Fingerprint(project);
    std::string const base = "xray-audit --project \"" + project.string() + "\" --policy \"" + policy.string() + "\"";
    auto const command = [&](fs::path const& file) {
        return base + " --xray-file \"" + file.string() + "\"";
    };

    std::vector<std::size_t> actionCounts(3, 0);
    std::size_t lastDecision = 0;
    std::size_t decisions = 0;
    for (std::size_t index = 0; index < xray.records.size(); ++index)
    {
        auto const& record = xray.records[index];
        if (record.terminal) continue;
        auto const* row = record.Row(xray.layout, 0);
        ++actionCounts.at(static_cast<std::size_t>(row[xray.layout.Action()]));
        lastDecision = index;
        ++decisions;
    }
    Outcome const strict = Run(command(source) + " --require-critic-values");
    Check(strict.code != 0 && Contains(strict.output, "needs a team recording"),
        "audit: critic values cannot be required of a single agent: " + strict.output);
    Outcome const twice = Run(command(source) + " --require-critic-values --require-critic-values");
    Check(twice.code == 2 && Contains(twice.output, "duplicate xray-audit argument: --require-critic-values"),
        "audit: a repeated flag is named: " + twice.output);
    Check(decisions > 1 && xray.records.back().terminal,
        "audit: the fixture has a later decision and a terminal record to remove");
    Outcome const result = Run(command(source));
    Json const report = Json::parse(result.output, nullptr, false);
    Check(result.code == 0 && report.is_object(), "audit: expected a JSON report: " + result.output);
    if (report.is_object())
    {
        Check(report.at("records") == xray.records.size() && report.at("episodes") == xray.episodes.size()
                && report.at("decisions") == decisions && report.at("action_counts") == Json(actionCounts),
            "audit: counts match the recorded decisions, episodes and actions");
        Check(report.at("policy_sha256") == ppokit::artifacts::Sha256OfFile(policy)
                && report.at("task_contract").is_string() && report.at("task_contract") == xray.header.taskContract
                && report.at("xray_sha256") == ppokit::artifacts::Sha256OfFile(source),
            "audit: the report identifies the task, policy and recording");
    }

    auto const write = [&](fs::path const& file, ppokit::view::Xray const& copy, std::size_t count) {
        ppokit::view::XrayWriter writer(file, copy.header);
        for (std::size_t index = 0; index < count; ++index)
        {
            auto const& row = copy.records[index];
            Check(writer.Write(row.episode, row.step, row.end, row.terminal, row.rows.data()),
                "audit: write a variant record");
        }
        Check(writer.Finish(copy.header.verified), "audit: write the variant header");
    };
    auto const refuse = [&](fs::path const& file, std::string const& diagnostic) {
        Outcome const rejected = Run(command(file));
        Check(rejected.code == 1 && Contains(rejected.output, diagnostic),
            "audit: expected " + diagnostic + ": " + rejected.output);
    };
    fs::path const mismatch = variants / "wrong-policy.xray";
    auto copy = xray;
    char& digit = copy.header.policySha256.at(0);
    digit = digit == '0' ? '1' : '0';
    write(mismatch, copy, copy.records.size());
    refuse(mismatch, "SHA-256");

    for (bool changeAction : {true, false})
    {
        copy = xray;
        auto& row = copy.records[lastDecision].rows;
        auto& value = row[changeAction ? xray.layout.Action() : xray.layout.CategoricalLogit()];
        value = value == 0.F ? 1.F : 0.F;
        fs::path const changed = variants / (changeAction ? "late-action.xray" : "late-logit.xray");
        write(changed, copy, copy.records.size());
        refuse(changed, "action or logits mismatch");
    }
    auto const invalid = [&](auto change, std::string const& diagnostic) {
        auto variant = xray;
        change(variant);
        auto const path = variants / "invalid.xray";
        write(path, variant, variant.records.size());
        refuse(path, diagnostic);
    };
    invalid([](auto& trace) {
        for (auto& record : trace.records) ++record.episode;
    }, "chronology");
    invalid([&](auto& trace) { ++trace.records[lastDecision].step; }, "chronology");
    invalid([](auto& trace) { trace.records.back().end = PPOKIT_STEP_RUNNING; }, "chronology");
    invalid([](auto& trace) { ++trace.header.update.value(); }, "header mismatch");
    refuse(variants, "regular file");
    invalid([&](auto& trace) {
        trace.records[lastDecision].rows[ppokit::view::XrayLayout::Available] = 0.F;
    }, "unavailable");
    invalid([](auto& trace) {
        trace.records.back().rows.front() = std::numeric_limits<float>::quiet_NaN();
    }, "non-finite");
    auto const counted = command(source) + " --expected-episodes ";
    auto const complete = Run(counted + std::to_string(xray.episodes.size()));
    Check(complete.code == 0 && complete.output == result.output,
        "audit: a matching campaign count accepts the same recording");
    auto const incomplete = Run(counted + std::to_string(xray.episodes.size() + 1));
    Check(incomplete.code == 1 && Contains(incomplete.output, "episode count mismatch"),
        "audit: a complete prefix is not a full campaign");
    Check(Run(counted + "0").code == 2 && Run(counted + "1x").code == 2,
        "audit: the expected episode count must be a positive integer");
    fs::path const cut = variants / "missing-terminal.xray";
    write(cut, xray, xray.records.size() - 1);
    refuse(cut, "cut before the end of episode");

    Check(Run(base).code == 2 && Run(command(source) + " --xray-file \"" + source.string() + "\"").code == 2,
        "audit: missing and duplicate arguments are usage errors");
    Check(Fingerprint(project) == before, "audit: accepted and rejected requests leave all project files unchanged");
}

/**
 * @brief The decision X-ray (eval --replay --xray, timeline --xray): PPO (reach), a
 *        categorical action (pong), MAPPO (team_line with a world); the options checked; a
 *        network library without shadow evaluates without X-ray.
 */
void DecisionXray(fs::path const& root)
{
    // PPO, Gaussian action: the scaffold project.
    fs::path const reach = MakeProject(root / "xray-reach", 100.0);
    WriteSuite(reach, "smoke", ">= 0", 1000, {}, false);
    std::string const at = " --project \"" + reach.string() + "\"";
    Outcome const trained = Run("train --fresh --updates 4 --history-every 2" + at);
    Check(trained.code == 0, "the reach project trains: " + trained.output);
    if (trained.code != 0) return;
    ppokit::view::Xray const single = CheckEvaluationXray(reach, "reach");
    Check(single.header.hasValue && single.header.update == std::optional<std::uint64_t>(4)
            && single.header.heads.gaussianAxes.size() == 2 && single.header.agentCapacity == 1,
        "the X-ray of the LATEST policy has the value of its critic and the Gaussian head");

    Outcome const noReplay = Run("eval --suite smoke --xray" + at);
    Check(noReplay.code == 2 && Contains(noReplay.output, "--xray goes with --replay"),
        "--xray without --replay is a usage error: " + noReplay.output);
    Check(Run("play --episodes 1 --xray" + at).code == 2 && Run("train --updates 1 --xray" + at).code == 2,
        "--xray is an option of eval and timeline");
    fs::path const sidecar = reach / "checkpoints" / "evaluation_smoke.xray";
    Outcome const replayed = Run("eval --suite smoke --replay" + at);
    Check(replayed.code == 0 && !fs::exists(sidecar),
        "a replay recorded again without --xray does not keep the X-ray of the former one");
    fs::remove(reach / "checkpoints" / "evaluation_smoke.json");
    fs::remove(reach / "checkpoints" / "evaluation_smoke.ppkr");

    // timeline --xray: one X-ray per snapshot replay; the value only where LATEST holds the critic.
    fs::path const folder = reach / "checkpoints" / "timeline" / "smoke";
    Outcome const plainTimeline = Run("timeline --suite smoke --episodes 2" + at);
    Check(plainTimeline.code == 0 && !fs::exists(folder / "00000004.xray"), "timeline without --xray writes no X-ray");
    std::map<std::string, std::string> const plainFiles = Fingerprint(folder);
    Outcome const timeline = Run("timeline --suite smoke --episodes 2 --xray" + at);
    std::string const once = "X-ray: 2 of 3 snapshots have no critic value V(s): the history keeps their actor alone";
    Check(timeline.code == 0 && Contains(timeline.output, once) && !Contains(timeline.output, "X-ray without value")
            && timeline.output.find(once) == timeline.output.rfind(once),
        "timeline --xray plays every snapshot and says once that the older ones have no critic value: "
            + timeline.output);
    if (timeline.code != 0) return;
    std::size_t named = 0;
    for (std::string const& line : Lines(timeline.output))
    {
        if (line.rfind("X-ray of ", 0) != 0) continue;
        std::string const file = line.substr(line.find("): ") + 3);
        named += fs::is_regular_file(file) ? 1 : 0;
        Check(fs::is_regular_file(file), "timeline names X-rays that are there once it has ended: " + file);
    }
    Check(named == 3, "timeline names the X-ray of each snapshot: " + timeline.output);
    std::map<std::string, std::string> const withXray = Fingerprint(folder);
    Check(withXray.size() == plainFiles.size() + 3, "timeline --xray adds one X-ray per snapshot replay");
    for (auto const& [name, digest] : plainFiles)
        Check(withXray.count(name) != 0 && withXray.at(name) == digest,
            "timeline --xray changes neither the replays nor timeline.json: " + name);
    Check(Run("timeline --suite smoke --episodes 2 --xray" + at).code == 0 && Fingerprint(folder) == withXray,
        "timeline --xray run twice gives identical files");
    for (char const* snapshot : {"00000000", "00000002", "00000004"})
    {
        fs::path const replay = folder / (std::string(snapshot) + ".ppkr");
        ppokit::view::Xray const xray = ppokit::view::ReadXray(ppokit::view::XrayPathFor(replay));
        bool const latest = std::string(snapshot) == "00000004";
        Check(xray.header.verified && xray.records.size() == ppokit::view::ReadReplay(replay).size()
                && xray.header.hasValue == latest && !xray.episodes.empty() && xray.records.back().episode == 1,
            std::string("the X-ray of snapshot ") + snapshot
                + " is verified, follows its replay, and has a value only with the critic of its update");
    }
    Outcome const without = Run("timeline --suite smoke --episodes 2" + at);
    Check(without.code == 0 && Fingerprint(folder) == plainFiles,
        "a timeline rebuilt without --xray keeps no X-ray of the former one");

    // A categorical action: the pong game.
    fs::path const pong = MakePongProject(root / "xray-pong");
    Outcome const pongTrained = Run("train --fresh --updates 2 --project \"" + pong.string() + "\"");
    Check(pongTrained.code == 0, "the pong project trains: " + pongTrained.output);
    if (pongTrained.code == 0)
    {
        ppokit::view::Xray const xray = CheckEvaluationXray(pong, "pong");
        Check(xray.header.hasValue && xray.header.heads.categorical.size() == 1
                && xray.header.heads.categorical.front().categories == 3,
            "the X-ray of a categorical policy has its three logits and the value");
        if (!xray.records.empty())
        {
            CheckPongShift(pong, xray);
            CheckPongAudit(pong, xray);
        }
    }

    // MAPPO: the team with a centralized critic, in the environment that publishes a world.
    fs::path const team = MakeTeamGraphProject(root / "xray-team", 1);
    GiveWorld(team, PPOKIT_TEAM_LINE_WORLD_ENVIRONMENT, TeamLineWorld());
    WriteSmokeSuite(team, "reached.rate");
    Outcome const teamTrained = Run("train --fresh --updates 3 --project \"" + team.string() + "\"");
    Check(teamTrained.code == 0, "the team with a world trains: " + teamTrained.output);
    if (teamTrained.code == 0)
    {
        ppokit::view::Xray const xray = CheckEvaluationXray(team, "team");
        Check(xray.header.hasValue && xray.header.agentCapacity == 3 && !xray.header.criticGroups.empty()
                && xray.header.hasCriticInput,
            "the X-ray of a team has a row per agent, the centralized critic's input and its value");
        std::vector<std::size_t> counts(xray.layout.agents);
        std::size_t total = 0;
        for (auto const& record : xray.records)
        {
            if (record.terminal) continue;
            for (std::size_t agent = 0; agent < counts.size(); ++agent)
            {
                if (record.Row(xray.layout, agent)[ppokit::view::XrayLayout::Available] == 1.F)
                {
                    ++counts[agent];
                    ++total;
                }
            }
        }
        Outcome const audit = Run("xray-audit --project \"" + team.string() + "\" --policy checkpoints/policy.ppokit"
            " --xray-file checkpoints/evaluation_smoke.xray");
        Json const report = Json::parse(audit.output, nullptr, false);
        Check(audit.code == 0 && report.is_object() && report.at("agent_decisions") == Json(counts)
                && report.at("decisions") == total && report.at("episodes") == xray.episodes.size()
                && report.at("critic_values_checked") == true && !report.contains("action_counts"),
            "team audit: count available decisions by slot across episodes: " + audit.output);
        // The same audit is the X-ray line of the report, which finds the recording by itself.
        Outcome const page = Run("report --project \"" + team.string() + "\"");
        Check(page.code == 0
                && Contains(ReadText(team / "checkpoints" / "report.html"),
                    "the agent of update 3 makes the same " + std::to_string(total) + " decisions again. Critic values checked."),
            "the report of the team reads its evaluation X-ray: " + page.output);
        std::string const strict = "xray-audit --require-critic-values --project \"" + team.string()
            + "\" --policy checkpoints/policy.ppokit --xray-file checkpoints/evaluation_smoke.xray";
        Outcome const verified = Run(strict);
        Check(verified.code == 0 && verified.output == audit.output,
            "team audit: requiring critic values changes nothing when they were checked: " + verified.output);
        // An unreadable training artifact beside the policy hides the matching one of the project.
        fs::path const unreadable = team / "checkpoints" / "training.ppokit";
        std::ofstream(unreadable) << "not an artifact";
        Outcome const tolerant = Run("xray-audit --project \"" + team.string() + "\" --policy checkpoints/policy.ppokit"
            " --xray-file checkpoints/evaluation_smoke.xray");
        Check(tolerant.code == 0 && Contains(tolerant.output, "\"critic_values_checked\":false"),
            "team audit: critic values stay optional by default: " + tolerant.output);
        Outcome const unverified = Run(strict);
        fs::remove(unreadable);
        Check(unverified.code != 0 && Contains(unverified.output, "critic values not checked"),
            "team audit: requiring critic values fails without a usable training checkpoint: " + unverified.output);
    }

    // A native network library has no shadow: the evaluation goes on, without X-ray.
    fs::path const native = MakeTeamProject(root / "xray-native", 3);
    GiveWorld(native, PPOKIT_TEAM_LINE_NATIVE_WORLD_ENVIRONMENT, TeamLineWorld());
    std::string const nativeAt = " --project \"" + native.string() + "\"";
    Check(Run("train --fresh --updates 2" + nativeAt).code == 0, "the native team with a world trains");
    Outcome const unavailable = Run("eval --suite line --replay --xray" + nativeAt);
    Check(unavailable.code == 0
            && Contains(unavailable.output, "X-ray unavailable: the network library is not a PPOKit graph backend")
            && fs::exists(native / "checkpoints" / "evaluation_line.ppkr")
            && fs::exists(native / "checkpoints" / "evaluation_line.json")
            && !fs::exists(native / "checkpoints" / "evaluation_line.xray"),
        "a network library without shadow evaluates and replays without X-ray: " + unavailable.output);
}

/**
 * @brief The team_line project whose actor block "embed", the one the centralized critic is
 *        built from, is a memory (gru block), trained through sequences of 4 steps.
 */
fs::path MakeTeamMemoryProject(fs::path const& folder, std::size_t environments)
{
    fs::path const project = MakeTeamGraphProject(folder, environments);
    Json network = ReadJson(project / "network.json");
    network["actor"]["nodes"]["embed"] = Json{{"type", "gru"}, {"width", 4}};
    WriteJson(project / "network.json", network);
    Json training = ReadJson(project / "training.json");
    training["ppo"]["sequence_length"] = 4;
    WriteJson(project / "training.json", training);
    return project;
}

/**
 * @brief A team whose actor remembers, through ppokit-run: every agent of every environment
 *        keeps its memory and the threads change nothing; the training resumes; the saved
 *        policy plays, its memory cleared at each episode; stages that change the team start
 *        from cleared memories; a memory in the critic is refused with its reason.
 */
void TeamMemoryOnSeveralEnvironments(fs::path const& root)
{
    fs::path const oneThread = MakeTeamMemoryProject(root / "team-memory-1-thread", 2);
    fs::path const threads = MakeTeamMemoryProject(root / "team-memory-2-threads", 2);
    Outcome const first = Run("train --updates 4 --fresh --threads 1 --project \"" + oneThread.string() + "\"");
    Outcome const second = Run("train --updates 4 --fresh --threads 2 --project \"" + threads.string() + "\"");
    Check(first.code == 0 && second.code == 0 && Contains(first.output, "update 4/4"),
        "a team with memory trains on two environments: " + first.output + second.output);
    if (first.code != 0 || second.code != 0) return;
    Check(SameRun(oneThread, threads), "a team with memory: the number of threads changes no weight, state or journal value");

    Outcome const resumed = Run("train --resume --updates 2 --threads 1 --project \"" + oneThread.string() + "\"");
    Outcome const alsoResumed = Run("train --resume --updates 2 --threads 2 --project \"" + threads.string() + "\"");
    Check(resumed.code == 0 && Contains(resumed.output, "update 6/6") && alsoResumed.code == 0
            && SameRun(oneThread, threads),
        "a team training with memory resumes, the same on one thread and on two: " + resumed.output);
    std::string const at = " --project \"" + oneThread.string() + "\"";
    Outcome const played = Run("play --episodes 3" + at);
    Outcome const again = Run("play --episodes 3" + at);
    Check(played.code == 0 && Contains(played.output, "episode 3:") && played.output == again.output,
        "a team policy with memory plays its episodes, the same each time: " + played.output);

    // Two agents, then one, then three: every stage opens its episodes from cleared memories.
    fs::path const budgeted = MakeTeamMemoryProject(root / "team-memory-curriculum", 2);
    Json const budget{{"source", "updates"}, {"updates", 2}};
    WriteCurriculum(budgeted, Json::array({TeamStage("pair", 2, budget), TeamStage("solo", 1, budget),
        TeamStage("trio", 3, budget)}));
    Outcome const byBudget = Run("train --until-curriculum --fresh --threads 2 --project \"" + budgeted.string() + "\"");
    Check(byBudget.code == 0 && Contains(byBudget.output, "Active stage 'trio'")
            && Contains(byBudget.output, "curriculum ended the training at update 6"),
        "a team with memory trains across stages of other team sizes: " + byBudget.output);

    fs::path const critic = MakeTeamMemoryProject(root / "team-memory-critic", 1);
    Json network = ReadJson(critic / "network.json");
    network["critic"]["nodes"]["trunk"] = Json{{"type", "gru"}, {"width", 16}};
    WriteJson(critic / "network.json", network);
    Outcome const refused = Run("train --updates 1 --fresh --project \"" + critic.string() + "\"");
    Check(refused.code != 0 && Contains(refused.output, "the critic of a team keeps no memory")
            && !fs::exists(critic / "checkpoints" / "latest.ppokit"),
        "a memory in the critic of a team is refused with its reason: " + refused.output);
}

/**
 * @brief The reach project with a memory (gru block) after the trunk of the actor and of the
 *        critic, trained through sequences of 8 steps on `environments` environments.
 */
fs::path MakeMemoryProject(fs::path const& folder, std::size_t environments)
{
    fs::path const project = MakeEnvironmentsProject(folder, environments);
    Json network = ReadJson(project / "network.json");
    for (auto const& [section, head] : {std::pair<char const*, char const*>{"actor", "policy"}, {"critic", "value"}})
    {
        network[section]["nodes"]["memory"] = Json{{"type", "gru"}, {"width", 8}};
        network[section]["edges"] = Json::array({Json::array({"target", "features.in1"}),
            Json::array({"clock", "features.in2"}), Json::array({"features", "trunk"}),
            Json::array({"trunk", "memory"}), Json::array({"memory", head})});
    }
    WriteJson(project / "network.json", network);
    Json training = ReadJson(project / "training.json");
    training["ppo"]["sequence_length"] = 8;
    WriteJson(project / "training.json", training);
    return project;
}

/**
 * @brief Networks with a memory through ppokit-run: several environments each keep their
 *        memory and the threads change nothing; the training resumes; the saved policy plays
 *        and is evaluated, its memory cleared at each episode.
 */
void MemoryOnSeveralEnvironments(fs::path const& root)
{
    fs::path const oneThread = MakeMemoryProject(root / "memory-1-thread", 4);
    fs::path const threads = MakeMemoryProject(root / "memory-3-threads", 4);
    Outcome const first = Run("train --updates 4 --fresh --threads 1 --project \"" + oneThread.string() + "\"");
    Outcome const second = Run("train --updates 4 --fresh --threads 3 --project \"" + threads.string() + "\"");
    Check(first.code == 0 && Contains(first.output, "update 4/4"), "networks with memory train: " + first.output);
    Check(second.code == 0 && Contains(second.output, "Collecting from 4 environments on 3 threads."),
        "networks with memory train on three threads: " + second.output);
    if (first.code != 0 || second.code != 0) return;
    Check(SameRun(oneThread, threads), "with memories too, the number of threads changes no weight, state or journal value");

    std::string const at = " --project \"" + oneThread.string() + "\"";
    Outcome const resumed = Run("train --resume --updates 2 --threads 1" + at);
    Outcome const alsoResumed = Run("train --resume --updates 2 --threads 3 --project \"" + threads.string() + "\"");
    Check(resumed.code == 0 && Contains(resumed.output, "update 6/6") && alsoResumed.code == 0
            && SameRun(oneThread, threads),
        "a training with memories resumes, the same on one thread and on three: " + resumed.output);
    Outcome const played = Run("play --episodes 3" + at);
    Outcome const again = Run("play --episodes 3" + at);
    Check(played.code == 0 && Contains(played.output, "episode 3:") && played.output == again.output,
        "a policy with memory plays its episodes, the same each time: " + played.output);

    // A single environment takes the same path as several.
    fs::path const single = MakeMemoryProject(root / "memory-single", 1);
    Outcome const alone = Run("train --updates 2 --fresh --project \"" + single.string() + "\"");
    Check(alone.code == 0 && Contains(alone.output, "update 2/2"),
        "networks with memory train on one environment: " + alone.output);
}

/**
 * @brief The audit of the evaluation X-ray does not replay a network with memory: once recorded, the
 *        report says so and gives no command, since recording again would end the same way.
 */
void XrayOfANetworkWithMemory(fs::path const& root)
{
    fs::path const project = MakeMemoryProject(root / "memory-xray", 1);
    WriteSuite(project, "smoke", ">= 0", 1);
    std::string const at = " --project \"" + project.string() + "\"";
    Check(Run("train --updates 1 --fresh" + at).code == 0, "the project with memory of the X-ray trains");
    Outcome const recorded = Run("eval" + at + " --suite smoke --model LATEST --replay --xray");
    Check(recorded.code == 0 && fs::exists(project / "checkpoints" / "evaluation_smoke.xray"),
        "the X-ray of a network with memory is recorded: " + recorded.output);
    std::string const said = XraySentenceOfTheReport(project);
    Check(said.rfind("X-ray unavailable: this check does not replay a network with memory (gru, lstm).", 0) == 0
            && !Contains(said, "To record"),
        "the X-ray of a network with memory says why it is not checked, without a command to run again: " + said);
}

/** @brief A learner call written down by tests/networks/recording_network.cpp: its name and numbers. */
struct RecordedCall final
{
    std::string name;
    std::vector<std::uint32_t> numbers;

    bool Is(char const* expected, std::vector<std::uint32_t> const& expectedNumbers) const
    {
        return name == expected && numbers == expectedNumbers;
    }

    bool IsUpdate() const { return name == "update"; }
};

/** @brief Environments and steps of a rollout of the recording networks, and the end code of a terminated step (step_end.h). */
constexpr std::uint32_t RecordedEnvironments = 3;
constexpr std::uint32_t RecordedRolloutSteps = 12;
constexpr std::uint32_t TerminatedEnd = 1;

/** @brief The learner calls of a run of the recording networks, in their order. */
std::vector<RecordedCall> RecordedCalls(fs::path const& project)
{
    std::ifstream in(project / "abi-calls.txt");
    std::vector<RecordedCall> calls;
    for (std::string line; std::getline(in, line);)
    {
        std::istringstream words(line);
        RecordedCall call;
        words >> call.name;
        for (std::uint32_t number = 0; words >> number;)
        {
            call.numbers.push_back(number);
        }
        calls.push_back(call);
    }
    return calls;
}

/** @brief Whether calls[at] appends the step of `environment`; `terminated` receives whether it ended the episode. */
bool AppendsStepOf(std::vector<RecordedCall> const& calls, std::size_t at, std::uint32_t environment, bool& terminated)
{
    if (at >= calls.size() || calls[at].name != "append" || calls[at].numbers.size() != 2
        || calls[at].numbers[0] != environment)
    {
        return false;
    }
    terminated = calls[at].numbers[1] == TerminatedEnd;
    return true;
}

/** @brief The first call from `at` on that is not an update (a step that fills the rollout is followed by one). */
std::size_t AfterUpdates(std::vector<RecordedCall> const& calls, std::size_t at)
{
    while (at < calls.size() && calls[at].IsUpdate())
    {
        ++at;
    }
    return at;
}

/**
 * @brief Whether `calls` are the steps of the historical host, one after the other (an
 *        update after a step that fills the rollout): decide for each environment in turn, environment 0 first, then for
 *        each in turn value its next state (unless the step terminated) and append its step.
 * @param steps, values Receive the steps and the value calls read.
 */
bool CallsInTurn(std::vector<RecordedCall> const& calls, std::size_t& steps, std::size_t& values)
{
    for (std::size_t at = 0; at < calls.size(); ++steps)
    {
        for (std::uint32_t environment = 0; environment < RecordedEnvironments; ++environment, ++at)
        {
            if (at >= calls.size() || !calls[at].Is("decide", {environment})) return false;
        }
        for (std::uint32_t environment = 0; environment < RecordedEnvironments; ++environment, ++at)
        {
            bool const valued = at < calls.size() && calls[at].Is("value", {environment});
            values += valued ? 1 : 0;
            at += valued ? 1 : 0;
            bool terminated = false;
            if (!AppendsStepOf(calls, at, environment, terminated) || valued == terminated) return false;
        }
        at = AfterUpdates(calls, at);
    }
    return true;
}

/**
 * @brief Whether `calls` are the steps of a host that batches: decide_all, then one value_all
 *        for the environments whose step did not terminate, then append for each in turn.
 * @param steps, values Receive the steps and the states valued.
 */
bool CallsAtOnce(std::vector<RecordedCall> const& calls, std::size_t& steps, std::size_t& values)
{
    for (std::size_t at = 0; at < calls.size(); ++steps)
    {
        if (at + 1 >= calls.size() || !calls[at].Is("decide_all", {RecordedEnvironments})
            || calls[at + 1].name != "value_all")
        {
            return false;
        }
        std::vector<std::uint32_t> const& valued = calls[at + 1].numbers;
        values += valued.size();
        at += 2;
        std::vector<std::uint32_t> continuing;
        for (std::uint32_t environment = 0; environment < RecordedEnvironments; ++environment, ++at)
        {
            bool terminated = false;
            if (!AppendsStepOf(calls, at, environment, terminated)) return false;
            if (!terminated) continuing.push_back(environment);
        }
        if (continuing != valued) return false;
        at = AfterUpdates(calls, at);
    }
    return true;
}

/**
 * @brief A network library written before ppokit_learner_decide_all and ppokit_learner_value_all
 *        sees the calls ppokit-run always made, in their order (a library that keeps a state
 *        between them behaves as it did); one that exports them is asked once per step.
 */
void LibrariesSeeTheirCallOrder(fs::path const& root)
{
    struct Case final
    {
        char const* name;
        char const* library;
        bool (*expected)(std::vector<RecordedCall> const&, std::size_t&, std::size_t&);
        char const* description;
    };
    for (Case const& item : {Case{"recording_old", PPOKIT_RECORDING_NETWORK, &CallsInTurn,
                                 "a library without the batch functions sees decide in turn, then value and append in turn"},
             Case{"recording_batch", PPOKIT_RECORDING_BATCH_NETWORK, &CallsAtOnce,
                 "a library with the batch functions sees decide_all, value_all, then append in turn"}})
    {
        fs::path const project = MakeProject(root / item.name, 100.0);
        fs::remove(project / "network.json");
        Json description = ReadJson(project / "project.json");
        description["libraries"]["network"] = item.library;
        WriteJson(project / "project.json", description);
        Json training = ReadJson(project / "training.json");
        training["ppo"]["environments"] = RecordedEnvironments;
        training["ppo"]["rollout_steps"] = RecordedRolloutSteps;
        training["ppo"]["minibatch"] = RecordedRolloutSteps;
        WriteJson(project / "training.json", training);
        // Even constructing this learner creates abi-calls.txt.
        RefuseUnsupportedProbes(project);
        Outcome const trained = Run("train --updates 3 --fresh --project \"" + project.string() + "\"");
        std::vector<RecordedCall> const calls = RecordedCalls(project);
        std::size_t steps = 0;
        std::size_t values = 0;
        bool const ordered = item.expected(calls, steps, values);
        std::size_t const updates = static_cast<std::size_t>(
            std::count_if(calls.begin(), calls.end(), [](RecordedCall const& call) { return call.IsUpdate(); }));
        Check(trained.code == 0 && ordered && updates == 3 && steps == 3 * RecordedRolloutSteps / RecordedEnvironments && values > 0,
            std::string(item.description) + " (" + std::to_string(steps) + " steps, " + std::to_string(values)
                + " values): " + trained.output);
        if (trained.code == 0) RefuseUnsupportedProbes(project);
    }
}

/**
 * @brief The threads of the updates (--threads) change no byte of a training: PPO with dense
 *        trunks, with a convolution and with a memory (gru), and MAPPO, each trained on 1, 2
 *        and 4 threads, leave the same checkpoints, published state and journal.
 * @details The trunks are 128 wide: their passes of 64 rows are large enough for the learner
 * to share them between its threads (ppokit/graph/parallel.hpp), where the reach scaffold's
 * networks would stay on one.
 */
void UpdateThreadsChangeNothing(fs::path const& root)
{
    auto const widen = [](fs::path const& project, std::function<void(Json&)> const& change) {
        Json network = ReadJson(project / "network.json");
        change(network);
        WriteJson(project / "network.json", network);
        return project;
    };
    auto const wideTrunks = [](Json& network) {
        for (char const* section : {"actor", "critic"}) network[section]["nodes"]["trunk"]["width"] = 128;
    };
    auto const dense = [&](fs::path const& folder) { return widen(MakeProject(folder, 100.0), wideTrunks); };
    auto const convolution = [&](fs::path const& folder) {
        return widen(MakeProject(folder, 100.0), [&](Json& network) {
            wideTrunks(network);
            for (auto const& [section, head] : {std::pair<char const*, char const*>{"actor", "policy"}, {"critic", "value"}})
            {
                network[section]["nodes"]["lifted"] = Json{{"type", "dense"}, {"width", 12}, {"activation", "tanh"}};
                network[section]["nodes"]["scan"] = Json{{"type", "conv1d"}, {"channels", 2}, {"filters", 3},
                    {"kernel", 3}, {"padding", "circular"}, {"activation", "tanh"}};
                network[section]["edges"] = Json::array({Json::array({"target", "features.in1"}),
                    Json::array({"clock", "features.in2"}), Json::array({"features", "lifted"}),
                    Json::array({"lifted", "scan"}), Json::array({"scan", "trunk"}), Json::array({"trunk", head})});
            }
        });
    };
    auto const memory = [&](fs::path const& folder) { return widen(MakeMemoryProject(folder, 4), wideTrunks); };
    auto const team = [&](fs::path const& folder) {
        fs::path const project = widen(MakeTeamGraphProject(folder, 2), [](Json& network) {
            network["actor"]["nodes"]["trunk"] = Json{{"type", "mlp"}, {"layers", 2}, {"width", 128}, {"activation", "tanh"}};
            network["critic"]["nodes"]["trunk"] = Json{{"type", "mlp"}, {"layers", 2}, {"width", 128}, {"activation", "relu"}};
        });
        Json training = ReadJson(project / "training.json");
        training["ppo"]["rollout_steps"] = 128;
        training["ppo"]["minibatch"] = 96;
        WriteJson(project / "training.json", training);
        return project;
    };
    struct Case final
    {
        char const* name;
        std::function<fs::path(fs::path const&)> make;
    };
    for (Case const& item : {Case{"dense", dense}, Case{"convolution", convolution}, Case{"memory", memory},
             Case{"team", team}})
    {
        std::vector<fs::path> projects;
        bool trained = true;
        for (char const* threads : {"1", "2", "4"})
        {
            projects.push_back(item.make(root / (std::string("update-threads-") + item.name + "-" + threads)));
            Outcome const outcome = Run(std::string("train --updates 3 --fresh --threads ") + threads + " --project \""
                + projects.back().string() + "\"");
            trained = trained && outcome.code == 0 && Contains(outcome.output, "update 3/3");
            Check(outcome.code == 0, std::string(item.name) + " networks train on " + threads + " thread(s): "
                + outcome.output);
        }
        if (!trained) continue;
        Check(SameRun(projects[0], projects[1]) && SameRun(projects[0], projects[2]),
            std::string("the threads of the updates change no checkpoint byte, state or journal value: ") + item.name);
        Check(CheckpointBody(projects[0] / "checkpoints" / "latest.ppokit")
                == CheckpointBody(projects[2] / "checkpoints" / "latest.ppokit")
                && CheckpointBody(projects[0] / "checkpoints" / "policy.ppokit")
                    == CheckpointBody(projects[2] / "checkpoints" / "policy.ppokit"),
            std::string("the checkpoint payloads of 1 and 4 threads are the same bytes: ") + item.name);
    }
}

/**
 * @brief The threads of a campaign change nothing: the reports of `eval` are the same bytes on
 *        1, 2, 4 and "auto" threads, with observers and with a team; so are the journal and the
 *        BEST of a training that plays campaigns. A suite that needs one thread says why.
 */
void CampaignThreadsChangeNothing(fs::path const& root)
{
    auto const manySeeds = [](fs::path const& project, std::string const& name) {
        Json suite = ReadJson(project / "eval" / (name + ".json"));
        suite["seeds"]["count"] = 24;
        WriteJson(project / "eval" / (name + ".json"), suite);
    };
    auto const reach = [&](fs::path const& folder) {
        fs::path const project = MakeProject(folder, 100.0);
        WriteSuite(project, "line", ">= 0", 2);
        manySeeds(project, "line");
        return project;
    };
    auto const team = [&](fs::path const& folder) {
        fs::path const project = MakeTeamGraphProject(folder, 2);
        fs::create_directories(project / "eval");
        fs::copy_file(MakeTeamProject(folder.string() + "-suite", 3) / "eval" / "line.json", project / "eval" / "line.json");
        manySeeds(project, "line");
        return project;
    };
    struct Case final
    {
        char const* name;
        std::function<fs::path(fs::path const&)> make;
    };
    for (Case const& item : {Case{"reach", reach}, Case{"team", team}})
    {
        std::vector<fs::path> projects;
        for (char const* threads : {"1", "4"})
        {
            projects.push_back(item.make(root / (std::string("campaign-threads-") + item.name + "-" + threads)));
            Outcome const outcome = Run(std::string("train --updates 4 --fresh --threads ") + threads + " --project \""
                + projects.back().string() + "\"");
            Check(outcome.code == 0 && Contains(outcome.output, "evaluation 'line' at update 4"),
                std::string(item.name) + " plays its campaigns while training: " + outcome.output);
            if (outcome.code != 0) return;
        }
        Check(SameRun(projects[0], projects[1])
                && ReadJson(projects[0] / "checkpoints" / "best" / "line.json").at("report").at("episodes")
                    == ReadJson(projects[1] / "checkpoints" / "best" / "line.json").at("report").at("episodes"),
            std::string("the threads of the campaigns change neither the journal nor the BEST: ") + item.name);

        std::string expected;
        for (char const* threads : {"1", "2", "4", "40", "auto"})
        {
            Outcome const outcome = Run(std::string("eval --suite line --threads ") + threads + " --project \""
                + projects[0].string() + "\"");
            Check(outcome.code == 0 && !Contains(outcome.output, "One thread plays"),
                std::string(item.name) + " is evaluated on " + threads + " thread(s): " + outcome.output);
            std::string const report = ReadText(projects[0] / "checkpoints" / "evaluation_line.json");
            if (expected.empty()) expected = report;
            Check(!report.empty() && report == expected,
                std::string("the report is the same, byte for byte, on ") + threads + " thread(s): " + item.name);
        }
        Check(Json::parse(expected).at("episodes").size() == 48, "every seed is played");
    }

    // A library that does not declare parallel instances: the same report, and the reason.
    fs::path const project = root / "campaign-threads-reach-1";
    std::string const expected = ReadText(project / "checkpoints" / "evaluation_line.json");
    Json manifest = ReadJson(project / "project.json");
    manifest["libraries"]["environment"] = PPOKIT_REACH_SERIAL_ENVIRONMENT;
    WriteJson(project / "project.json", manifest);
    std::string const at = " --project \"" + project.string() + "\"";
    Outcome const alone = Run("eval --suite line --threads 4" + at);
    Check(alone.code == 0 && Contains(alone.output, "One thread plays the suite 'line': ")
            && Json::parse(ReadText(project / "checkpoints" / "evaluation_line.json")).at("episodes")
                == Json::parse(expected).at("episodes"),
        "a library without parallel instances is played by one thread, which says why: " + alone.output);
    Outcome const automatic = Run("eval --suite line" + at);
    Check(automatic.code == 0 && !Contains(automatic.output, "One thread plays"),
        "nothing is said when no thread count was asked: " + automatic.output);
}

/** @brief Every regular file under `folder`, with its size and last write time. */
std::map<std::string, std::pair<std::uintmax_t, fs::file_time_type>> FilesOf(fs::path const& folder)
{
    std::map<std::string, std::pair<std::uintmax_t, fs::file_time_type>> files;
    for (fs::directory_entry const& entry : fs::recursive_directory_iterator(folder))
    {
        if (entry.is_regular_file())
            files[entry.path().lexically_relative(folder).generic_string()] = {entry.file_size(), entry.last_write_time()};
    }
    return files;
}

/** @brief Whether `document` is a ppokit.bench/1 report with sane measures (no timing is asserted). */
bool SaneBenchReport(Json const& document, std::string const& learner, std::uint64_t updates, std::size_t agents)
{
    auto const positive = [](Json const& value) {
        return value.is_number() && std::isfinite(value.get<double>()) && value.get<double>() > 0.0;
    };
    auto const notNegative = [](Json const& value) {
        return value.is_number() && std::isfinite(value.get<double>()) && value.get<double>() >= 0.0;
    };
    auto const latency = [&](Json const& measured, std::size_t expectedAgents) {
        return measured.is_object() && measured.at("agents") == expectedAgents && positive(measured.at("median_us"))
            && positive(measured.at("mean_us")) && measured.at("p99_us").get<double>() >= measured.at("median_us").get<double>();
    };
    for (char const* key : {"schema", "task", "project", "learner", "seed", "updates", "environments", "agents",
             "threads", "collection", "update", "inference"})
    {
        if (!document.contains(key)) return false;
    }
    Json const& collection = document.at("collection");
    Json const& update = document.at("update");
    Json const& threads = document.at("threads");
    Json const& inference = document.at("inference");
    bool const split = notNegative(collection.at("decide_seconds")) && notNegative(collection.at("environment_seconds"))
        && notNegative(collection.at("record_seconds")) && positive(collection.at("seconds"));
    return document.at("schema") == "ppokit.bench/1" && document.at("learner") == learner
        && document.at("updates") == updates && document.at("agents") == agents
        && positive(document.at("environments")) && positive(threads.at("collection"))
        && positive(threads.at("update")) && positive(threads.at("processors"))
        && (threads.at("requested") == "auto" || positive(threads.at("requested")))
        && positive(collection.at("steps")) && positive(collection.at("steps_per_second")) && split
        && positive(update.at("rows")) && positive(update.at("seconds")) && positive(update.at("rows_per_second"))
        && update.at("minimum_seconds").get<double>() <= update.at("seconds").get<double>()
        && update.at("seconds").get<double>() <= update.at("maximum_seconds").get<double>()
        && inference.at("calls").get<std::uint64_t>() > 0 && latency(inference.at("single"), 1)
        && (agents == 1 ? inference.at("team").is_null() : latency(inference.at("team"), agents));
}

/**
 * @brief bench measures a project (PPO: the reach scaffold; MAPPO: the team fixture) and
 *        leaves it as it was: a table, and the ppokit.bench/1 report asked with --json.
 */
void Bench(fs::path const& root)
{
    fs::path const reach = MakeProject(root / "bench-reach", 100.0);
    Outcome const trained = Run("train --updates 1 --fresh --project \"" + reach.string() + "\"");
    Check(trained.code == 0, "the project to bench trains: " + trained.output);
    auto const before = FilesOf(reach);
    fs::path const report = root / "bench-reports" / "reach.json";
    Outcome const measured = Run("bench --updates 2 --threads 1 --json \"" + report.string() + "\" --project \""
        + reach.string() + "\"");
    Check(measured.code == 0 && Contains(measured.output, "environment steps/s") && Contains(measured.output, "decide")
            && Contains(measured.output, "s/update") && Contains(measured.output, "inference")
            && Contains(measured.output, "nothing is written into the project"),
        "bench prints the table of a project: " + measured.output);
    Check(FilesOf(reach) == before, "bench leaves the project, its checkpoints and its journal untouched");
#ifndef _WIN32
    // A build tree and hidden folders are not copied: here they could not even be (a dangling link).
    for (char const* folder : {"build", ".git"})
    {
        fs::create_directories(reach / folder);
        fs::create_symlink("/nonexistent/ppokit-bench-target", reach / folder / "dangling");
    }
    Outcome const withBuildTree = Run("bench --updates 1 --threads 1 --project \"" + reach.string() + "\"");
    Check(withBuildTree.code == 0, "bench copies neither the build tree nor hidden folders: " + withBuildTree.output);
    for (char const* folder : {"build", ".git"}) fs::remove_all(reach / folder);
#endif
    Check(fs::exists(report) && SaneBenchReport(ReadJson(report), "ppo", 2, 1),
        "bench writes a ppokit.bench/1 report of a PPO project");
    if (fs::exists(report))
        Check(ReadJson(report).at("threads").at("requested") == 1 && ReadJson(report).at("collection").at("steps") == 512,
            "the report names the threads asked and the steps of a rollout");

    fs::path const team = MakeTeamGraphProject(root / "bench-team", 2);
    fs::path const teamReport = root / "bench-reports" / "team.json";
    Outcome const teamMeasured =
        Run("bench --updates 3 --json \"" + teamReport.string() + "\" --project \"" + team.string() + "\"");
    Check(teamMeasured.code == 0 && Contains(teamMeasured.output, "3 agents: median")
            && !fs::exists(team / "checkpoints"),
        "bench measures a team project without writing into it: " + teamMeasured.output);
    Check(fs::exists(teamReport) && SaneBenchReport(ReadJson(teamReport), "mappo", 3, 3),
        "bench writes a ppokit.bench/1 report of a MAPPO project");

    Check(Run("bench --updates 0 --project \"" + reach.string() + "\"").code == 2, "bench needs at least one update");
    Check(Run("train --json x.json --updates 1 --project \"" + reach.string() + "\"").code == 2,
        "--json is a bench option");
    Check(Run("bench --fresh --project \"" + reach.string() + "\"").code == 2, "bench takes no training mode");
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

} // namespace

/** @brief Files of a folder with their contents, to check that a command left it as it was. */
std::map<std::string, std::string> Snapshot(fs::path const& folder)
{
    std::map<std::string, std::string> files;
    for (fs::directory_entry const& entry : fs::recursive_directory_iterator(folder))
    {
        if (entry.is_regular_file())
        {
            std::ifstream in(entry.path(), std::ios::binary);
            files[fs::relative(entry.path(), folder).generic_string()] =
                std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
        }
    }
    return files;
}

/** @brief ppokit-run sweep trains generated copies, ranks them on a suite; ppokit-run rewards reads a journal. */
/** @brief The SHA-256 of the policy a sweep run trained. */
std::string SweptPolicy(fs::path const& output, std::string const& run)
{
    return ppokit::artifacts::Sha256OfFile(output / run / "project" / "checkpoints" / "policy.ppokit");
}

/**
 * @brief A sweep's weight variants train with their weights (the library's compiled weights
 *        are replaced), and a sweep ranks by a metric of the task (an aggregate of the suite).
 */
void SweepWeightsAndTaskMetrics(fs::path const& root, fs::path const& project)
{
    fs::path const spec = root / "weights.json";
    WriteJson(spec, Json{{"schema", "ppokit.sweep/1"}, {"updates", 2}, {"seeds", {1}}, {"suite", "smoke"},
                        {"rank_by", "reached.rate"},
                        {"weights", Json::array({{{"name", "base"}}, {{"name", "no-progress"},
                                                     {"rewards", {{"Progress", 0.0}}}}})}});
    Outcome const sweep = Run("sweep --project \"" + project.string() + "\" --spec \"" + spec.string() + "\"");
    fs::path const output = root / "weights.sweep";
    Check(sweep.code == 0 && Contains(sweep.output, "Ranked by reached.rate (higher is better"),
        "sweep: a weights variant and a task metric: " + sweep.output);
    if (sweep.code != 0) return;
    Check(SweptPolicy(output, "base__base__seed1") != SweptPolicy(output, "base__no-progress__seed1"),
        "sweep: a weights variant trains another policy");
    auto const log = ppokit::runtime::LoadRunLog(output / "base__no-progress__seed1" / "project" / "checkpoints"
        / "metrics.jsonl");
    Check(!log.header.channels.empty() && log.header.channels.front().name == "Progress"
            && log.header.channels.front().weight == 0.0,
        "sweep: the run of a weights variant journals its weights");
    bool evaluated = true;
    Json const ranked = ReadJson(output / "summary.json");
    for (Json const& configuration : ranked.at("configurations"))
        evaluated = evaluated && configuration.at("evaluated") == 1 && configuration.at("failed") == 0;
    Check(evaluated, "sweep: a metric of the task ranks every run: " + ranked.dump());

    WriteJson(spec, Json{{"schema", "ppokit.sweep/1"}, {"updates", 1}, {"seeds", {1}}, {"suite", "smoke"},
                        {"rank_by", "no.such"}, {"output", "unknown.sweep"}});
    Outcome const unknown = Run("sweep --project \"" + project.string() + "\" --spec \"" + spec.string() + "\"");
    Check(unknown.code == 1 && Contains(unknown.output, "'no.such' is not a metric") && !fs::exists(root / "unknown.sweep"),
        "sweep: an unknown rank_by is refused before anything runs: " + unknown.output);
    fs::path const trained = output / "base__base__seed1" / "project";
    Outcome const resumed = Run("train --reward-weights \"" + (output / "base__no-progress__seed1" / "reward_weights.json").string()
        + "\" --project \"" + trained.string() + "\" --resume --updates 1");
    ppokit::runtime::RunLog const continued = ppokit::runtime::LoadRunLog(trained / "checkpoints" / "metrics.jsonl");
    Check(resumed.code == 0 && !continued.weightChanges.empty() && continued.weightChanges.back().weights.at(0) == 0.0
            && continued.weightChanges.back().fromUpdate == continued.updates.back().update,
        "train: --reward-weights changes the weights of a resumed run, and its journal says from which update: " + resumed.output);
    Outcome const kept = Run("train --project \"" + trained.string() + "\" --resume --updates 1");
    ppokit::runtime::RunLog const after = ppokit::runtime::LoadRunLog(trained / "checkpoints" / "metrics.jsonl");
    Check(kept.code == 0 && after.weightChanges.size() == continued.weightChanges.size(),
        "train: the next resume keeps them, with nothing new to record: " + kept.output);
    // Nothing left to train: the weights are in the checkpoint all the same, for the run after.
    fs::path const changed = root / "changed_weights.json";
    std::string const channel = after.header.channels.at(0).name;
    WriteJson(changed, Json{{channel, 3.0}});
    std::string const last = std::to_string(after.updates.back().update);
    Outcome const idle = Run("train --project \"" + trained.string() + "\" --resume --until-update " + last
        + " --reward-weights \"" + changed.string() + "\"");
    Json const published = ReadJson(trained / "checkpoints" / "generation.json");
    Check(idle.code == 0 && published.at("reward_weights").at(0) == 3.0 && published.at("update") == after.updates.back().update,
        "train: the weights are saved before the first update: " + idle.output + published.dump());
}

/**
 * @brief PS03: a sweep ranks by `rank_by` in the direction the suite gives that metric: its
 *        gate "<=" makes lower better even though the BEST ranks another metric (tune ranks
 *        through the same function).
 */
void SweepRanksInTheSuiteDirection(fs::path const& root, fs::path const& project)
{
    fs::path const suite = project / "eval" / "smoke.json";
    Json const original = ReadJson(suite);
    Json gated = original;
    gated["gates"]["truncation_rate"] = "<= 1";
    gated["best"] = Json::array({{{"metric", "reached.rate"}, {"prefer", "higher"}}});
    WriteJson(suite, gated);
    fs::path const spec = root / "direction.json";
    WriteJson(spec, Json{{"schema", "ppokit.sweep/1"}, {"updates", 1}, {"seeds", {1}}, {"suite", "smoke"},
                        {"rank_by", "truncation_rate"}, {"output", "direction.sweep"}});
    Outcome const sweep = Run("sweep --project \"" + project.string() + "\" --spec \"" + spec.string() + "\"");
    WriteJson(suite, original);
    Check(sweep.code == 0 && Contains(sweep.output, "Ranked by truncation_rate (lower is better"),
        "sweep: a gate '<=' on rank_by makes lower better, whatever the BEST ranks: " + sweep.output);
    if (sweep.code != 0) return;
    Check(ReadJson(root / "direction.sweep" / "summary.json").at("prefer") == "lower",
        "sweep: the summary records the direction of the gate");
}

/** @brief "reference": every other configuration is compared with it over the same training seeds. */
void SweepComparesWithAReference(fs::path const& root, fs::path const& project)
{
    fs::path const spec = root / "reference.json";
    Json const settings = Json::array({{{"name", "fast"}, {"ppo", {{"actor_learning_rate", 0.001}}}}, {{"name", "base"}}});
    Json document{{"schema", "ppokit.sweep/1"}, {"updates", 1}, {"seeds", {1, 2}}, {"suite", "smoke"},
        {"rank_by", "mean_return"}, {"settings", settings}, {"reference", {{"settings", "base"}}}};
    auto const sweep = [&](Json const& content, std::string const& options = {}) {
        WriteJson(spec, content);
        return Run("sweep " + options + "--project \"" + project.string() + "\" --spec \"" + spec.string() + "\"");
    };
    fs::path const output = root / "reference.sweep";
    std::vector<std::pair<char const*, Json>> const refused = {{"reference", "base"}, {"reference", {{"settings", "slow"}}},
        {"reference", Json::object()}, {"reference", {{"settings", "base"}, {"seed", 1}}}, {"seeds", {1, 1}},
        {"settings", Json::array({{{"name", "base"}}})}};
    for (auto const& [key, value] : refused)
    {
        Json wrong = document;
        wrong[key] = value;
        Outcome const outcome = sweep(wrong);
        Check(outcome.code == 1 && Contains(outcome.output, "\"reference\"") && !fs::exists(output),
            "sweep: refused before anything runs, " + std::string(key) + " " + value.dump() + ": " + outcome.output);
    }

    Outcome const compared = sweep(document, "--parallel 2 ");
    Check(compared.code == 0 && Contains(compared.output, "Against base / base")
            && Contains(compared.output, "fast / base: no difference shown")
            && Contains(compared.output, "2 seeds cannot show a difference: list at least 6."),
        "sweep: the reference and what two seeds are worth: " + compared.output);
    if (compared.code != 0) return;
    Json const row = ReadJson(output / "summary.json").at("reference").at("comparisons").at(0);
    double difference = 0.0;
    for (char const* const seed : {"1", "2"})
    {
        difference += 0.5 * (ReadJson(output / ("fast__base__seed" + std::string(seed)) / "result.json").at("metrics").at("mean_return").get<double>()
            - ReadJson(output / ("base__base__seed" + std::string(seed)) / "result.json").at("metrics").at("mean_return").get<double>());
    }
    Check(row.at("settings") == "fast" && std::abs(row.at("median_difference").get<double>() - difference) < 1e-9,
        "sweep: the difference is fast - base over the same seeds: " + row.dump());

    // Results written by hand: the verdict follows the seeds, a run without score counts as failed.
    document["seeds"] = {1, 2, 3, 4, 5, 6};
    for (int seed = 1; seed <= 6; ++seed)
    {
        for (std::string const name : {"fast", "base"})
        {
            fs::path const folder = output / (name + "__base__seed" + std::to_string(seed));
            fs::create_directories(folder);
            Json result{{"updates", 1}, {"metrics", {{"mean_return", seed + (name == "fast" ? 0.5 * seed : 0.0)}}}};
            if (name == "base" && seed == 6) result.erase("metrics");
            WriteJson(folder / "result.json", result);
        }
    }
    Outcome const better = sweep(document, "--resume ");
    Check(better.code == 0 && Contains(better.output, "fast / base: better (better on 6, worse on 0, equal on 0; median difference 1.5; p 0.0312)")
            && !Contains(better.output, "cannot show") && Contains(better.output, "do not record what they were asked"),
        "sweep: six agreeing seeds conclude: " + better.output);
    // A run that did not try its settings as planned is no evidence: killed, refused at its start,
    // stopped before the budget, or with an evaluation that failed.
    fs::path const base6 = output / "base__base__seed6" / "result.json";
    for (Json const& untried : {Json{{"train_exit", 137}, {"transitions", 64}}, Json{{"train_exit", 1}},
             Json{{"train_exit", 0}, {"updates", 0}, {"transitions", 0}}, Json{{"updates", 1}, {"eval_exit", 1}}})
    {
        WriteJson(base6, untried);
        Outcome const none = sweep(document, "--resume ");
        Check(none.code == 0 && Contains(none.output, "fast / base: not compared, 1 of its runs"),
            "sweep: no verdict on a run that was not carried out: " + none.output);
    }
    WriteJson(base6, Json{{"train_exit", 1}, {"transitions", 0}});
    Check(Contains(sweep(document, "--resume ").output, "fast / base: better (better on 6"),
        "sweep: a training that diverged, at its first update too, counts against its settings");
    // The finished runs keep what they were asked: another budget is not comparable.
    fs::remove(base6);
    Outcome const recorded = sweep(document, "--resume ");
    Json changed = document;
    changed["updates"] = 2;
    Outcome const budget = sweep(changed, "--resume ");
    Check(recorded.code == 0 && budget.code == 1 && Contains(budget.output, "base__base__seed6 was run with other"),
        "sweep: a finished run of another budget is refused: " + budget.output);
    document.erase("reference");
    Outcome const plain = sweep(document, "--resume ");
    Check(plain.code == 0 && !Contains(plain.output, "Against") && !ReadJson(output / "summary.json").contains("reference"),
        "sweep: without a reference, the summary is the ranking alone: " + plain.output);
}

/** @brief "rank_by": "first_pass_update": the update of the first pass during training, the budget plus one without. */
void SweepRanksByLearningSpeed(fs::path const& root, fs::path const& project)
{
    fs::path const spec = root / "speed.json";
    Json document{{"schema", "ppokit.sweep/1"}, {"updates", 4}, {"seeds", {1, 2}}, {"suite", "easy"},
        {"rank_by", "first_pass_update"}, {"output", "easy.sweep"}};
    auto const sweep = [&](std::string const& options = {}) {
        WriteJson(spec, document);
        return Run("sweep " + options + "--project \"" + project.string() + "\" --spec \"" + spec.string() + "\"");
    };
    WriteSuite(project, "easy", ">= 0", 2, {}, false);
    WriteSuite(project, "impossible", "<= -1", 2, {}, false);
    Outcome const easy = sweep();
    Check(easy.code == 0 && Contains(easy.output, "Ranked by first_pass_update (lower is better")
            && !Contains(easy.output, "never passed"),
        "sweep: ranks by learning speed: " + easy.output);
    if (easy.code != 0) return;
    Json const result = ReadJson(root / "easy.sweep" / "base__base__seed1" / "result.json");
    Check(result.at("first_pass_update") == 2, "sweep: passed at the first evaluation, update 2: " + result.dump());

    document["suite"] = "impossible";
    document["output"] = "impossible.sweep";
    Outcome const never = sweep();
    Json const row = ReadJson(root / "impossible.sweep" / "summary.json").at("configurations").at(0);
    Check(never.code == 0 && Contains(never.output, "2 runs never passed within 4 updates: counted as 5")
            && row.at("never_passed") == 2 && row.at("mean") == 5.0 && row.at("failed") == 0,
        "sweep: a run that never passes has a score, the worst: " + never.output);
    // Runs made for their final score did not evaluate during training: they cannot tell the speed.
    document["rank_by"] = "mean_return";
    document["output"] = "final.sweep";
    Outcome const final = sweep();
    Check(final.code == 0, "sweep: the same suite ranks final scores: " + final.output);
    document["rank_by"] = "first_pass_update";
    Outcome const other = sweep("--resume ");
    Check(other.code == 1 && Contains(other.output, "was run with other"), "sweep: runs of another question are refused: " + other.output);

    // Faster on 7 seeds, never there on the 8th: a loss of unknown size, not of one update.
    document["output"] = "censored.sweep";
    document["suite"] = "easy";
    document["rank_by"] = "first_pass_update";
    document["seeds"] = {1, 2, 3, 4, 5, 6, 7, 8};
    document["updates"] = 200;
    document["settings"] = Json::array({{{"name", "base"}}, {{"name", "fast"}, {"ppo", {{"actor_learning_rate", 0.001}}}}});
    document["reference"] = {{"settings", "base"}};
    auto const write = [&](int seed, bool fast, int passed) {
        fs::path const folder = root / "censored.sweep" / ((fast ? "fast" : "base") + ("__base__seed" + std::to_string(seed)));
        fs::create_directories(folder);
        WriteJson(folder / "result.json", Json{{"request", {{"updates", 200}, {"suite", "easy"},
            {"ppo", fast ? Json{{"actor_learning_rate", 0.001}} : Json::object()}, {"rewards", Json::object()},
            {"evaluates_during_training", true}}}, {"train_exit", 0}, {"eval_exit", 0}, {"updates", 200}, {"transitions", 1},
            {"metrics", {{"mean_return", 0.0}}}, {"first_pass_update", passed}});
    };
    for (int seed = 1; seed <= 8; ++seed)
    {
        write(seed, false, 200);
        write(seed, true, seed == 8 ? 201 : 200 - 10 * seed);
    }
    Outcome const censored = sweep("--resume ");
    Check(censored.code == 0 && Contains(censored.output, "fast / base: no difference shown (better on 7, worse on 1")
            && Contains(censored.output, "p 0.195") && Contains(censored.output, "a run that never passed"),
        "sweep: a run that never passed is the largest loss: " + censored.output);
    for (char const* const key : {"settings", "reference"}) document.erase(key);
    document["seeds"] = {1, 2};
    document["updates"] = 4;

    // Results of an older version do not say when the suite passed, and must not count as failures.
    fs::path const old = root / "easy.sweep" / "base__base__seed1" / "result.json";
    Json stripped = ReadJson(old);
    stripped.erase("request");
    WriteJson(old, stripped);
    document["suite"] = "easy";
    document["output"] = "easy.sweep";
    Outcome const older = sweep("--resume ");
    Check(older.code == 1 && Contains(older.output, "older version"), "sweep: older results cannot be timed: " + older.output);
    document["updates"] = 1;
    document["output"] = "short.sweep";
    Outcome const brief = sweep();
    Check(brief.code == 1 && Contains(brief.output, "runs every 2 updates"), "sweep: a budget below the rhythm: " + brief.output);
    document["updates"] = 4;

    // The snapshot of a sweep keeps the suite it started with: repairing the project is not enough.
    Json manual = ReadJson(project / "eval" / "easy.json");
    manual.erase("during_training");
    WriteJson(project / "eval" / "easy.json", manual);
    document["suite"] = "easy";
    document["rank_by"] = "first_pass_update";
    document["output"] = "manual.sweep";
    Outcome const refused = sweep();
    Check(refused.code == 1 && Contains(refused.output, "during_training") && !fs::exists(root / "manual.sweep"),
        "sweep: a suite that never runs during training is refused with the line to add: " + refused.output);
    document["rank_by"] = "mean_return";
    document["output"] = "kept.sweep";
    Outcome const scored = sweep();
    WriteSuite(project, "easy", ">= 0", 2, {}, false);
    for (int seed = 1; seed <= 2; ++seed)
        fs::remove(root / "kept.sweep" / ("base__base__seed" + std::to_string(seed)) / "result.json");
    document["rank_by"] = "first_pass_update";
    Outcome const kept = sweep("--resume ");
    Check(scored.code == 0 && kept.code == 1 && Contains(kept.output, "keeps the copy it started from"),
        "sweep: the suite of the snapshot decides: " + kept.output);
    fs::remove(project / "eval" / "easy.json");
    fs::remove(project / "eval" / "impossible.json");
}

/** @brief A spec with a key nobody reads, or two runs in one folder, is refused before anything is written. */
void SweepSpecsAreChecked(fs::path const& root, fs::path const& project)
{
    fs::path const spec = root / "checked.json";
    Json const document{{"schema", "ppokit.sweep/1"}, {"updates", 1}, {"seeds", {1}}, {"suite", "smoke"}};
    auto const entry = [](char const* name) { return Json{{"name", name}}; };
    std::vector<std::pair<Json, std::string>> const refused{
        {{{"settings", {{{"name", "lr"}, {"pppo", {{"actor_learning_rate", 0.1}}}}}}}, "unknown key 'pppo'"},
        {{{"weights", {{{"name", "w"}, {"reward", {{"progress", 2.0}}}}}}}, "unknown key 'reward'"},
        {{{"settings", {{{"name", "lr"}, {"rewards", Json::object()}}}}}, "unknown key 'rewards'"},
        {{{"seeds", {1, 2, 1}}}, "\"seeds\" lists 1 twice"},
        {{{"settings", Json::array({entry("a"), entry("a__b")})}, {"weights", Json::array({entry("b__c"), entry("c")})}},
            "a / b__c and a__b / c would share the folder a__b__c__seed1"}};
    for (auto const& [change, reason] : refused)
    {
        Json wrong = document;
        wrong.update(change);
        WriteJson(spec, wrong);
        Outcome const outcome = Run("sweep --project \"" + project.string() + "\" --spec \"" + spec.string() + "\"");
        Check(outcome.code == 1 && Contains(outcome.output, reason) && !fs::exists(root / "checked.sweep"),
            "sweep: refused before anything runs, " + change.dump() + ": " + outcome.output);
    }
}

/**
 * @brief --resume publishes only results that answer the spec as it is now, says when a result
 *        cannot tell, and names what changed in the project since its copy was made.
 */
void SweepResumeAnswersTheSpec(fs::path const& root, fs::path const& source)
{
    fs::path const project = root / "resumed-source";
    fs::copy(source, project, fs::copy_options::recursive);
    fs::path const spec = root / "resumed.json";
    fs::path const output = root / "resumed.sweep";
    auto const settings = [](Json const& ppo) { return Json::array({{{"name", "base"}}, {{"name", "lr"}, {"ppo", ppo}}}); };
    Json const document{{"schema", "ppokit.sweep/1"}, {"updates", 1}, {"seeds", {1}}, {"suite", "smoke"},
        {"rank_by", "mean_return"}, {"settings", settings({{"actor_learning_rate", 0.001}, {"epochs", 2}})}};
    auto const sweep = [&](Json const& content, fs::path const& of, std::string const& options = "--resume ") {
        WriteJson(spec, content);
        return Run("sweep " + options + "--project \"" + of.string() + "\" --spec \"" + spec.string() + "\"");
    };
    Outcome const first = sweep(document, project, "");
    Check(first.code == 0, "sweep: the runs to resume: " + first.output);
    if (first.code != 0) return;
    std::string const summary = ReadText(output / "summary.json");

    std::vector<Json> const changes{{{"settings", settings({{"actor_learning_rate", 0.1}, {"epochs", 2}})}}, {{"updates", 2}},
        {{"settings", Json::array({{{"name", "base"}, {"ppo", {{"epochs", 3}}}}})}}};
    for (Json const& change : changes)
    {
        Json edited = document;
        edited.update(change);
        Outcome const outcome = sweep(edited, project);
        Check(outcome.code == 1 && Contains(outcome.output, "was run with other") && !Contains(outcome.output, "time limit")
                && ReadText(output / "summary.json") == summary,
            "sweep: finished runs of another request are not published, " + change.dump() + ": " + outcome.output);
    }
    Json reordered = document;
    reordered["settings"] = settings({{"epochs", 2}, {"actor_learning_rate", 0.001}});
    Outcome const same = sweep(reordered, project);
    Check(same.code == 0 && Contains(same.output, "0 to run") && !Contains(same.output, "do not record")
            && !Contains(same.output, "project changed") && ReadText(output / "summary.json") == summary,
        "sweep: the same request resumes, whatever the order of its keys: " + same.output);

    // An older version did not record the request: its results are used, and the output says so.
    fs::path const old = output / "lr__base__seed1" / "result.json";
    Json const recorded = ReadJson(old);
    Json stripped = recorded;
    stripped.erase("request");
    WriteJson(old, stripped);
    Json longer = document;
    longer["updates"] = 2;
    fs::rename(output / "base__base__seed1" / "result.json", root / "resumed-kept.json");
    Outcome const older = sweep(longer, project);
    Check(older.code == 0 && Contains(older.output, "1 finished run does not record what they were asked")
            && Contains(older.output, "or fewer updates asked by an older version"),
        "sweep: a result without its request is used and announced: " + older.output);
    WriteJson(old, recorded);
    fs::remove(output / "base__base__seed1" / "result.json");
    fs::rename(root / "resumed-kept.json", output / "base__base__seed1" / "result.json");

    // The runs keep the copy of the project they started from.
    Json training = ReadJson(project / "training.json");
    training["ppo"]["epochs"] = 7;
    WriteJson(project / "training.json", training);
    Outcome const edited = sweep(document, project);
    Check(edited.code == 0 && Contains(edited.output, "The project changed since this sweep started (training.json)"),
        "sweep: an edit of the project since the sweep started is named: " + edited.output);
    Json description = ReadJson(project / "project.json");
    description["name"] = "another_project";
    WriteJson(project / "project.json", description);
    Outcome const other = sweep(document, project);
    Check(other.code == 1 && Contains(other.output, "not of 'another_project'"),
        "sweep: the runs of another project are not published: " + other.output);
}

/** @brief A sweep whose trainings are all refused ranks nothing: exit 1; one that evaluated some runs keeps exit 0. */
void SweepWithoutAnyScoreFails(fs::path const& root, fs::path const& project)
{
    fs::path const spec = root / "typo.json";
    Json document{{"schema", "ppokit.sweep/1"}, {"updates", 1}, {"seeds", {1}}, {"suite", "smoke"},
        {"settings", Json::array({{{"name", "typo"}, {"ppo", {{"learning_rat", 0.1}}}}})}};
    WriteJson(spec, document);
    std::string const line = " --project \"" + project.string() + "\" --spec \"" + spec.string() + "\"";
    Outcome const none = Run("sweep" + line);
    Check(none.code == 1 && Contains(none.output, "no run was evaluated") && fs::exists(root / "typo.sweep" / "summary.json"),
        "sweep: exit 1 when nothing was evaluated: " + none.output);
    document["settings"].push_back({{"name", "base"}});
    WriteJson(spec, document);
    Outcome const some = Run("sweep --resume" + line);
    Check(some.code == 0 && !Contains(some.output, "no run was evaluated"), "sweep: one evaluated run is a ranking: " + some.output);
}

/** @brief Two files of eval/ that name their suite alike are refused by name: their reports would be one file. */
void SuitesHaveTheirOwnNames(fs::path const& root, fs::path const& source)
{
    fs::path const project = root / "same-suites";
    fs::copy(source, project, fs::copy_options::recursive);
    fs::copy_file(project / "eval" / "smoke.json", project / "eval" / "strict.json");
    fs::path const spec = root / "same-suites.json";
    WriteJson(spec, Json{{"schema", "ppokit.sweep/1"}, {"updates", 1}, {"seeds", {1}}, {"suite", "smoke"}});
    for (std::string const& command : {std::string("train --updates 1"), std::string("eval --suite smoke"),
             "sweep --spec \"" + spec.string() + "\""})
    {
        Outcome const outcome = Run(command + " --project \"" + project.string() + "\"");
        Check(outcome.code == 1 && Contains(outcome.output, "smoke.json and strict.json both name their suite 'smoke'"),
            "two suites of one name are refused, " + command + ": " + outcome.output);
    }
}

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

void SweepAndRewards(fs::path const& root)
{
    fs::path const project = MakeProject(root / "sweep-source", 100.0);
    WriteSuite(project, "smoke", ">= 0", 1000, {}, false);
    auto const before = Snapshot(project);
    fs::path const spec = root / "lr.json";
    WriteJson(spec, Json{{"schema", "ppokit.sweep/1"}, {"updates", 2}, {"seeds", {1, 2}}, {"suite", "smoke"},
                        {"rank_by", "mean_return"},
                        {"settings", Json::array({{{"name", "base"}},
                                         {{"name", "fast"}, {"ppo", {{"actor_learning_rate", 0.001}}}}})}});
    Outcome const sweep = Run("sweep --parallel 2 --project \"" + project.string() + "\" --spec \"" + spec.string() + "\"");
    Check(sweep.code == 0 && Contains(sweep.output, "4 runs (2 settings x 1 weight sets x 2 seeds)"),
        "sweep: two settings, two seeds: " + sweep.output);
    fs::path const output = root / "lr.sweep";
    Json const summary = ReadJson(output / "summary.json");
    bool complete = summary.at("configurations").size() == 2;
    for (Json const& configuration : summary.at("configurations"))
    {
        complete = complete && configuration.at("evaluated") == 2 && configuration.at("transitions").get<double>() > 0.0;
    }
    Check(complete, "sweep: every configuration trained and evaluated on its two seeds: " + summary.dump());
    Json const fast = ReadJson(output / "fast__base__seed2" / "project" / "training.json");
    Check(fast.at("ppo").at("actor_learning_rate") == 0.001 && fast.at("ppo").at("seed") == 2,
        "sweep: the copy carries the settings and the seed of its run");
    Check(Snapshot(project) == before, "sweep: the source project is left as it was");
    Outcome const again = Run("sweep --project \"" + project.string() + "\" --spec \"" + spec.string() + "\"");
    Check(again.code == 1 && Contains(again.output, "--resume"), "sweep: an existing output needs --resume: " + again.output);
    fs::remove(output / "base__base__seed1" / "result.json");
    Outcome const resumed =
        Run("sweep --resume --project \"" + project.string() + "\" --spec \"" + spec.string() + "\"");
    Check(resumed.code == 0 && Contains(resumed.output, "1 to run"), "sweep: --resume runs only the unfinished: " + resumed.output);

    Outcome const rewards =
        Run("rewards --journal \"" + (output / "fast__base__seed1" / "project" / "checkpoints" / "metrics.jsonl").string() + "\"");
    Check(rewards.code == 0 && Contains(rewards.output, "Updates 1-2") && Contains(rewards.output, "share"),
        "rewards: the analyzer reads a journal: " + rewards.output);
    Check(Run("rewards").code == 2, "rewards: a journal or a project is required");

    // A spec kept in the project would write its output there: refused, the project unchanged.
    fs::path const inside = project / "sweeps" / "inside.json";
    fs::create_directories(inside.parent_path());
    WriteJson(inside, Json{{"schema", "ppokit.sweep/1"}, {"updates", 1}, {"seeds", {1}}, {"suite", "smoke"}});
    auto const withSpec = Snapshot(project);
    Outcome const refused = Run("sweep --project \"" + project.string() + "\" --spec \"" + inside.string() + "\"");
    Check(refused.code == 1 && Contains(refused.output, "inside the project") && Snapshot(project) == withSpec
            && !fs::exists(project / "sweeps" / "inside.sweep"),
        "sweep: an output inside the project is refused: " + refused.output);
    // Its checkpoints folder may hold one, in a folder of its own: never among the checkpoints or in a search.
    for (std::string const name : {".", "tune", "tune/mine", "sweeps/ok"})
    {
        fs::path const output = project / "checkpoints" / name;
        WriteJson(spec, Json{{"schema", "ppokit.sweep/1"}, {"updates", 1}, {"seeds", {1}}, {"suite", "smoke"}, {"output", output.string()}});
        Outcome const kept = Run("sweep --project \"" + project.string() + "\" --spec \"" + spec.string() + "\"");
        bool const accepted = name == "sweeps/ok";
        Check(kept.code == (accepted ? 0 : 1) && fs::exists(output / "summary.txt") == accepted,
            "sweep: output checkpoints/" + name + (accepted ? " is accepted: " : " is refused: ") + kept.output);
    }
    WriteJson(spec, Json{{"schema", "ppokit.sweep/1"}, {"updates", 1}, {"seeds", {5000000000ULL}}, {"suite", "smoke"}});
    Outcome const seed = Run("sweep --project \"" + project.string() + "\" --spec \"" + spec.string() + "\"");
    Check(seed.code == 1 && Contains(seed.output, "4294967295"), "sweep: a seed beyond 32 bits is refused: " + seed.output);
    Check(!fs::exists(output / "base__base__seed5000000000"), "sweep: nothing is run for a refused spec");
    SweepWeightsAndTaskMetrics(root, project);
    SweepRanksInTheSuiteDirection(root, project);
    SweepComparesWithAReference(root, project);
    SweepRanksByLearningSpeed(root, project);
    SweepSpecsAreChecked(root, project);
    SweepResumeAnswersTheSpec(root, project);
    SweepWithoutAnyScoreFails(root, project);
    SuitesHaveTheirOwnNames(root, project);
}

/** @brief The files of a project that a search must leave alone: everything outside checkpoints/tune. */
std::map<std::string, std::string> SnapshotOutsideTune(fs::path const& project)
{
    std::map<std::string, std::string> files;
    for (auto const& [name, content] : Snapshot(project))
    {
        if (name.rfind("checkpoints/tune/", 0) != 0)
        {
            files.emplace(name, content);
        }
    }
    return files;
}

/**
 * @brief Moves training.json and the checkpoints folder of `project` to `shared` and puts
 *        symbolic links in their place, as a project may keep them elsewhere.
 * @return False, the project left half linked, when this system refuses to create symbolic
 *         links (Windows without the privilege): the caller then skips its checks.
 */
bool LinkToShared(fs::path const& project, fs::path const& shared)
{
    fs::create_directories(shared / "checkpoints");
    std::ofstream(shared / "checkpoints" / "notes.txt") << "kept by the original\n";
    fs::rename(project / "training.json", shared / "training.json");
    fs::remove_all(project / "checkpoints");
    std::error_code error;
    fs::create_symlink(shared / "training.json", project / "training.json", error);
    if (!error) fs::create_directory_symlink(shared / "checkpoints", project / "checkpoints", error);
    if (error) std::cout << "symbolic links cannot be created here, their checks are skipped: " << error.message() << '\n';
    return !error;
}

/** @brief Whether the copy of a run holds a real training.json and checkpoints folder, not links. */
bool HoldsRealFiles(fs::path const& copy)
{
    return fs::is_regular_file(copy / "training.json") && !fs::is_symlink(copy / "training.json")
        && fs::is_directory(copy / "checkpoints") && !fs::is_symlink(copy / "checkpoints")
        && !fs::exists(copy / "checkpoints" / "notes.txt");
}

/**
 * @brief A sweep and a search copy a project whose training.json and checkpoints folder are
 *        symbolic links as real files and folders: the copies train into their own checkpoints
 *        and the linked originals stay byte for byte; a link that loops back is refused.
 */
void CopiesResolveLinks(fs::path const& root)
{
    fs::path const project = MakeProject(root / "linked-source", 100.0);
    WriteSuite(project, "smoke", ">= 0", 1000, {}, false);
    fs::path const shared = root / "linked-shared";
    if (!LinkToShared(project, shared)) return;
    auto const before = Snapshot(shared);
    fs::path const spec = root / "linked.json";
    WriteJson(spec, Json{{"schema", "ppokit.sweep/1"}, {"updates", 1}, {"seeds", {3}}, {"suite", "smoke"},
                        {"rank_by", "mean_return"},
                        {"settings", Json::array({{{"name", "fast"}, {"ppo", {{"actor_learning_rate", 0.001}}}}})}});
    Outcome const sweep = Run("sweep --project \"" + project.string() + "\" --spec \"" + spec.string() + "\"");
    fs::path const copy = root / "linked.sweep" / "fast__base__seed3" / "project";
    Check(sweep.code == 0 && Snapshot(shared) == before,
        "sweep: the linked training.json and checkpoints of the project are left as they were: " + sweep.output);
    Check(HoldsRealFiles(copy) && ReadJson(copy / "training.json").at("ppo").at("seed") == 3
            && fs::is_regular_file(copy / "checkpoints" / "policy.ppokit"),
        "sweep: the copy holds real files and trains into its own checkpoints");

    Outcome const searched = Run("tune --budget-updates 1 --seeds 2 --parallel 2 --project \"" + project.string() + "\"");
    Check(searched.code == 0 && SnapshotOutsideTune(shared) == before,
        "tune: the linked training.json and checkpoints are left as they were outside tune/: " + searched.output);
    bool real = fs::is_directory(shared / "checkpoints" / "tune" / "runs");
    for (fs::directory_entry const& run : fs::directory_iterator(shared / "checkpoints" / "tune" / "runs"))
    {
        real = real && HoldsRealFiles(run.path() / "project");
    }
    Check(real, "tune: every copy holds real files and its own checkpoints");

    std::error_code error;
    fs::create_directory_symlink(project, project / "eval" / "loop", error);
    Check(!error, "a link to a folder can be created where a link to a file can: " + error.message());
    WriteJson(spec, Json{{"schema", "ppokit.sweep/1"}, {"updates", 1}, {"seeds", {3}}, {"suite", "smoke"},
                        {"rank_by", "mean_return"}, {"output", "loop.sweep"}});
    Outcome const loop = Run("sweep --project \"" + project.string() + "\" --spec \"" + spec.string() + "\"");
    Check(loop.code == 1 && Contains(loop.output, "loop")
            && !fs::exists(root / "loop.sweep" / "base__base__seed3" / "result.json"),
        "sweep: a link back into the project is refused as a loop: " + loop.output);
}

/**
 * @brief A project whose project.json would make a throw-away copy write outside itself is
 *        refused, the key named and the original untouched: a path climbing out with ".."
 *        (here, from the copy of a run back to the journal of the original), and an
 *        absolute path (refused as soon as the project is read).
 */
void CopiesStayInside(fs::path const& root)
{
    fs::path const project = MakeProject(root / "escape-source", 100.0);
    WriteSuite(project, "smoke", ">= 0", 1000, {}, false);
    fs::create_directories(project / "checkpoints");
    std::ofstream(project / "checkpoints" / "metrics.jsonl") << "the journal of the original\n";
    Json manifest = ReadJson(project / "project.json");
    // From escape.sweep/base__base__seed1/project, the copy of the run: the original's journal.
    manifest["journal"] = "../../../escape-source/checkpoints/metrics.jsonl";
    WriteJson(project / "project.json", manifest);
    auto const before = Snapshot(project);
    fs::path const spec = root / "escape.json";
    WriteJson(spec, Json{{"schema", "ppokit.sweep/1"}, {"updates", 1}, {"seeds", {1}}, {"suite", "smoke"},
                        {"rank_by", "mean_return"}});
    Outcome const escaping = Run("sweep --project \"" + project.string() + "\" --spec \"" + spec.string() + "\"");
    Check(escaping.code == 1 && Contains(escaping.output, "\"journal\"") && Contains(escaping.output, "outside")
            && Snapshot(project) == before
            && !fs::exists(root / "escape.sweep" / "base__base__seed1" / "project" / "checkpoints"),
        "sweep: a journal that leads out of the copy is refused before it trains: " + escaping.output);
    Outcome const again = Run("sweep --project \"" + project.string() + "\" --spec \"" + spec.string() + "\"");
    Check(!fs::exists(root / "escape.sweep" / "base.partial") && !fs::exists(root / "escape.sweep" / "base")
            && again.code == 1 && Contains(again.output, "\"journal\"") && !Contains(again.output, "already holds runs"),
        "sweep: a refused start leaves no partial snapshot, and the next start is not told the output holds runs: "
            + again.output);

    manifest["checkpoints"] = Json{{"root", (project / "checkpoints").string()}};
    manifest.erase("journal");
    WriteJson(project / "project.json", manifest);
    auto const absolute = Snapshot(project);
    WriteJson(spec, Json{{"schema", "ppokit.sweep/1"}, {"updates", 1}, {"seeds", {1}}, {"suite", "smoke"},
                        {"rank_by", "mean_return"}, {"output", "absolute.sweep"}});
    Outcome const refused = Run("sweep --project \"" + project.string() + "\" --spec \"" + spec.string() + "\"");
    Check(refused.code == 1 && Contains(refused.output, "root: must be a file of the project folder")
            && Snapshot(project) == absolute,
        "sweep: an absolute checkpoints root is refused: " + refused.output);
}

/** @brief Whether every candidate of a tune summary names its settings, and every scored seed is one of `seeds`. */
bool TuneCandidatesAreComplete(Json const& summary, std::size_t seeds)
{
    bool complete = !summary.at("candidates").empty();
    for (Json const& candidate : summary.at("candidates"))
    {
        complete = complete && candidate.contains("settings") && candidate.contains("changes")
            && !candidate.at("rungs").empty() && candidate.at("rungs").at(0).at("scores").size() == seeds;
    }
    return complete;
}

/**
 * @brief ppokit-run tune searches around training.json with a tiny budget: the same summary
 *        each time, the project untouched until --apply, which keeps the former settings.
 */
/**
 * @brief Without --suite, tune ranks on the suite that runs during training (the validation
 *        suite --until-passed names), not on a suite played on demand that sorts first (a
 *        confirmation suite); two seeds by default.
 */
void TuneRanksOnTheValidationSuite(fs::path const& root)
{
    fs::path const project = MakeProject(root / "tune-suites", 100.0);
    WriteSuite(project, "a_confirmation", ">= 0", 1000, {}, false);
    Json confirmation = ReadJson(project / "eval" / "a_confirmation.json");
    confirmation.erase("during_training");
    WriteJson(project / "eval" / "a_confirmation.json", confirmation);
    WriteSuite(project, "b_validation", ">= 0", 1000, {}, false);
    Outcome const searched = Run("tune --budget-updates 1 --project \"" + project.string() + "\"");
    Check(searched.code == 0 && Contains(searched.output, "x 2 seeds")
            && Contains(searched.output, "on suite 'b_validation'"),
        "tune: the validation suite ranks by default, on two seeds: " + searched.output);
}

void Tune(fs::path const& root)
{
    fs::path const project = MakeProject(root / "tune-source", 100.0);
    std::string const at = " --project \"" + project.string() + "\"";
    Outcome const unranked = Run("tune --budget-updates 3" + at);
    Check(unranked.code == 1 && Contains(unranked.output, "suite"), "tune: a project without suite is refused: " + unranked.output);
    Check(Run("tune --apply" + at).code == 1, "tune: --apply before a search is refused");
    Check(Run("tune --apply --seeds 2" + at).code == 2, "tune: --apply takes no search option");
    Check(Run("tune --budget-updates 0" + at).code == 2, "tune: a budget of zero is a usage error");
    Outcome const oneSeed = Run("tune --seeds 1" + at);
    Check(oneSeed.code == 2 && Contains(oneSeed.output, "--seeds is at least 2"),
        "tune: one seed per candidate, which could never name a winner, is refused before the search: " + oneSeed.output);

    WriteSuite(project, "smoke", ">= 0", 1000, {}, true);
    auto const before = SnapshotOutsideTune(project);
    Outcome const first = Run("tune --budget-updates 3 --seeds 2 --parallel 2" + at);
    Check(first.code == 0 && Contains(first.output, "Rung 1/3") && Contains(first.output, "Rung 3/3")
            && Contains(first.output, "Ranked by reached.rate on suite 'smoke'"),
        "tune: three rungs and a leaderboard on the goal metric of the project: " + first.output);
    fs::path const file = project / "checkpoints" / "tune" / "summary.json";
    Json const summary = ReadJson(file);
    Check(summary.at("schema") == "ppokit.tune/1" && summary.at("state") == "complete"
            && summary.at("rung_updates") == Json::array({1, 2, 3}) && summary.at("seeds") == Json::array({1, 2})
            && summary.at("continuation") == "resume" && summary.at("rank_by") == "reached.rate"
            && summary.at("prefer") == "higher",
        "tune: the summary names its schema, rungs, seeds and ranking: " + summary.dump().substr(0, 400));
    Check(TuneCandidatesAreComplete(summary, 2), "tune: every candidate has its settings and a score per seed");
    Json const& rungs = summary.at("rungs");
    Check(rungs.size() == 3 && rungs.at(0).at("candidates").size() == summary.at("candidates").size()
            && rungs.at(1).at("candidates").size() < rungs.at(0).at("candidates").size()
            && rungs.at(2).at("candidates").size() < rungs.at(1).at("candidates").size()
            && rungs.at(0).at("kept") == rungs.at(1).at("candidates") && rungs.at(2).at("kept").empty(),
        "tune: each rung keeps fewer candidates: " + rungs.dump());
    Check(summary.at("winner").at("name").is_string() && summary.at("winner").at("updates") == 3,
        "tune: the winner trained to the budget: " + summary.at("winner").dump());
    Check(summary.at("winner_is_current") == (summary.at("winner").at("name") == "current")
            && (summary.at("margin").is_null() || summary.at("margin").get<double>() > 0.0)
            && summary.contains("challenger") && summary.contains("difference"),
        "tune: the summary says whether the current settings stay, and the margin a challenger needed: "
            + summary.dump().substr(0, 300));
    if (summary.at("margin").is_number() && summary.at("winner_is_current") == false)
        Check(summary.at("difference").get<double>() > summary.at("margin").get<double>(),
            "tune: a challenger wins only by more than the margin");
    Check(SnapshotOutsideTune(project) == before, "tune: the project is left as it was outside checkpoints/tune");
    fs::path const run = project / "checkpoints" / "tune" / "runs" / "current__seed2" / "project";
    Check(fs::exists(run / "training.json") && ReadJson(run / "training.json").at("ppo").at("seed") == 2,
        "tune: each run trains a copy with its seed");

    std::string const firstText = Snapshot(file.parent_path()).at("summary.json");
    Outcome const second = Run("tune --budget-updates 3 --seeds 2 --parallel 3" + at);
    Check(second.code == 0 && Snapshot(file.parent_path()).at("summary.json") == firstText,
        "tune: the same seeds give the same summary, whatever the parallelism");

    // Apply the best candidate that changes something: the winner itself, or (when the current
    // settings won) the first other candidate, written as the winner the way the search does.
    Json edited = summary;
    if (edited.at("winner").at("changes").empty())
    {
        Outcome const nothing = Run("tune --apply" + at);
        Check(nothing.code == 1 && Contains(nothing.output, "nothing to apply") && SnapshotOutsideTune(project) == before,
            "tune: --apply when the current settings won changes nothing: " + nothing.output);
        for (Json const& candidate : edited.at("candidates"))
        {
            if (!candidate.at("changes").empty())
            {
                edited["winner"]["name"] = candidate.at("name");
                edited["winner"]["changes"] = candidate.at("changes");
                break;
            }
        }
        WriteJson(file, edited);
    }
    // The search is tied to what it measured: a suite, a task or a setting it did not try that
    // changed since is refused, and the project is left as it is; put back, it applies.
    struct Edited
    {
        fs::path file;
        std::function<void(Json&)> edit;
        char const* named;
    };
    std::vector<Edited> const edits{
        {project / "eval" / "smoke.json", [](Json& suite) { suite["episodes"] = 3; }, "smoke"},
        {project / "task.json", [](Json& task) { task["rewards"]["Progress"]["weight"] = 0.5; }, "task.json"},
        {project / "training.json", [](Json& training) { training["ppo"]["target_kl"] = 0.02; }, "training.json"}};
    for (Edited const& input : edits)
    {
        std::string const original = ReadText(input.file);
        Json changed = ReadJson(input.file);
        input.edit(changed);
        WriteJson(input.file, changed);
        auto const untouched = SnapshotOutsideTune(project);
        Outcome const stale = Run("tune --apply" + at);
        Check(stale.code == 1 && Contains(stale.output, "changed since the search") && Contains(stale.output, input.named)
                && SnapshotOutsideTune(project) == untouched,
            "tune: --apply refuses a search measured before " + input.file.filename().string() + " changed: "
                + stale.output);
        std::ofstream(input.file, std::ios::binary | std::ios::trunc) << original;
    }
    Check(summary.contains("inputs") && summary.at("inputs").at("training_sha256").is_string()
            && summary.at("inputs").at("suite_sha256").is_string(),
        "tune: the summary records the digests of what it measured: " + summary.dump().substr(0, 300));

    Json const change = edited.at("winner").at("changes").at(0);
    Outcome const applied = Run("tune --apply" + at);
    Check(applied.code == 0 && Contains(applied.output, "training.json.before-tune"),
        "tune: --apply writes the winner and names the copy: " + applied.output);
    Check(Snapshot(project).count("training.json.before-tune") == 1
            && Snapshot(project).at("training.json.before-tune") == before.at("training.json"),
        "tune: the former training.json is kept byte for byte");
    Check(ReadJson(project / "training.json").at("ppo").at(change.at("parameter").get<std::string>()) == change.at("to"),
        "tune: training.json holds the value of the winner");
    Check(Run("train --updates 1 --fresh" + at).code == 0, "tune: the project trains with the applied settings");
    Outcome const twice = Run("tune --apply" + at);
    Check(twice.code == 1 && Contains(twice.output, "already holds"), "tune: applying twice is refused: " + twice.output);
    TuneRanksOnTheValidationSuite(root);
}

/** @brief Folders a throw-away copy of a project leaves out, and one it keeps. */
void FillWithLeftOuts(fs::path const& project)
{
    for (char const* folder : {".git", ".hg", ".svn", "build", "cmake-build-debug", "runs/archive"})
    {
        fs::create_directories(project / folder);
        std::ofstream(project / folder / "heavy.bin") << "left out of every copy\n";
    }
    fs::create_directories(project / "data");
    std::ofstream(project / "data" / "level.txt") << "read by the environment\n";
}

/** @brief Whether a copy of FillWithLeftOuts's project holds its data and none of the left-out folders. */
bool LeavesOut(fs::path const& copy)
{
    // The copy trains into its own "runs": only the original's are absent.
    bool kept = fs::is_regular_file(copy / "data" / "level.txt") && fs::is_regular_file(copy / "project.json");
    for (char const* folder : {".git", ".hg", ".svn", "build", "cmake-build-debug", "runs/archive"})
    {
        kept = kept && !fs::exists(copy / folder);
    }
    return kept;
}

/**
 * @brief sweep, tune and bench make their copies with one rule: the project's real
 *        checkpoints root (here "runs", not "checkpoints"), version-control folders and build
 *        trees are left out, the rest is copied.
 */
void CopiesLeaveOutRunsAndBuildTrees(fs::path const& root)
{
    fs::path const project = MakeProject(root / "left-out-source", 100.0);
    WriteSuite(project, "smoke", ">= 0", 1000, {}, false);
    Json manifest = ReadJson(project / "project.json");
    manifest["checkpoints"] = Json{{"root", "runs"}};
    WriteJson(project / "project.json", manifest);
    FillWithLeftOuts(project);
    fs::path const spec = root / "left-out.json";
    WriteJson(spec, Json{{"schema", "ppokit.sweep/1"}, {"updates", 1}, {"seeds", {1}}, {"suite", "smoke"},
                        {"rank_by", "mean_return"}});
    Outcome const sweep = Run("sweep --project \"" + project.string() + "\" --spec \"" + spec.string() + "\"");
    Check(sweep.code == 0 && LeavesOut(root / "left-out.sweep" / "base__base__seed1" / "project"),
        "sweep: the copy leaves out the checkpoints root, version control and build trees: " + sweep.output);
    Outcome const searched = Run("tune --budget-updates 1 --seeds 2 --parallel 4 --project \"" + project.string() + "\"");
    Check(searched.code == 0 && LeavesOut(project / "runs" / "tune" / "runs" / "current__seed1" / "project"),
        "tune: the copy leaves out the checkpoints root, version control and build trees: " + searched.output);
#ifndef _WIN32
    // Bench left out "checkpoints" by name: the runs of a project kept elsewhere were copied, here a dangling link.
    fs::create_symlink("/nonexistent/ppokit-bench-target", project / "runs" / "archive" / "dangling");
    Outcome const bench = Run("bench --updates 1 --threads 1 --project \"" + project.string() + "\"");
    Check(bench.code == 0, "bench leaves out the project's own checkpoints root: " + bench.output);
    fs::remove(project / "runs" / "archive" / "dangling");
#endif
    // The copy of bench is guarded as the others: a file of a run that leads outside is refused, named.
    manifest["journal"] = "../bench-escape/metrics.jsonl";
    WriteJson(project / "project.json", manifest);
    Outcome const escaping = Run("bench --updates 1 --threads 1 --project \"" + project.string() + "\"");
    Check(escaping.code == 1 && Contains(escaping.output, "\"journal\"") && Contains(escaping.output, "outside"),
        "bench: a copy whose journal leads outside itself is refused: " + escaping.output);
}

/** @brief A curriculum whose only stage ends the training at update `updates`. */
void EndCurriculumAt(fs::path const& project, std::uint64_t updates)
{
    WriteCurriculum(project, Json::array({{{"name", "short"}, {"payload", Json::object()},
        {"promotion", {{"source", "updates"}, {"updates", updates}}}}}));
}

/** @brief The scores of the rung `rung` (from 0) of every candidate of a tune summary that reached it. */
std::vector<Json> ScoresAtRung(fs::path const& summary, std::size_t rung)
{
    std::vector<Json> scores;
    if (!fs::exists(summary)) return scores;
    Json const document = ReadJson(summary);
    for (Json const& candidate : document.at("candidates"))
    {
        Json const& rungs = candidate.at("rungs");
        if (rungs.size() <= rung) continue;
        for (Json const& score : rungs.at(rung).at("scores")) scores.push_back(score);
    }
    return scores;
}

/**
 * @brief A training whose curriculum completes before its budget (its last stage passed its
 *        promotion, here at update 2) has succeeded: sweep and tune evaluate it where it ended
 *        and score it like any run, and say so.
 */
void CompletedCurriculaAreScored(fs::path const& root)
{
    fs::path const project = MakeProject(root / "completed-source", 100.0);
    WriteSuite(project, "smoke", ">= 0", 1000, {}, false);
    EndCurriculumAt(project, 2);
    fs::path const spec = root / "completed.json";
    WriteJson(spec, Json{{"schema", "ppokit.sweep/1"}, {"updates", 3}, {"seeds", {1}}, {"suite", "smoke"},
                        {"rank_by", "mean_return"}});
    Outcome const sweep = Run("sweep --project \"" + project.string() + "\" --spec \"" + spec.string() + "\"");
    fs::path const output = root / "completed.sweep";
    Json const configuration = fs::exists(output / "summary.json")
        ? ReadJson(output / "summary.json").at("configurations").at(0) : Json::object();
    Json const result = fs::exists(output / "base__base__seed1" / "result.json")
        ? ReadJson(output / "base__base__seed1" / "result.json") : Json::object();
    Check(sweep.code == 0 && configuration.value("evaluated", 0) == 1 && configuration.value("failed", 9) == 0
            && configuration.value("stopped_early", 9) == 0 && configuration.value("curriculum_completed", 0) == 1
            && result.value("updates", 0) == 2 && result.value("curriculum_completed", false)
            && result.contains("metrics") && Contains(sweep.output, "completed the curriculum before update 3"),
        "sweep: a run whose curriculum completed at update 2 of 3 is evaluated there and noted: " + sweep.output
            + configuration.dump());

    Outcome const searched = Run("tune --budget-updates 9 --seeds 2 --parallel 4 --project \"" + project.string() + "\"");
    fs::path const summary = project / "checkpoints" / "tune" / "summary.json";
    std::vector<Json> const second = ScoresAtRung(summary, 1);
    std::vector<Json> const third = ScoresAtRung(summary, 2);
    bool scored = !second.empty() && !third.empty();
    for (std::vector<Json> const* rung : {&second, &third})
    {
        for (Json const& score : *rung)
        {
            scored = scored && score.at("score").is_number() && score.value("curriculum_completed_at", 0) == 2
                && !score.contains("stopped_at");
        }
    }
    Check(searched.code == 0 && scored && Contains(searched.output, "curriculum completed at update 2 of 3")
            && ReadJson(summary).at("state") == "complete",
        "tune: runs whose curriculum completed at update 2 are scored there at the later rungs, and the summary "
        "says where: " + searched.output);
}

/** @brief A curriculum whose only stage never promotes, and whose time limit ends the training after one update. */
void EndStageTimeAfterOneUpdate(fs::path const& project)
{
    WriteCurriculum(project, Json::array({{{"name", "slow"}, {"payload", Json::object()}, {"max_seconds", 1e-6},
        {"promotion", {{"source", "updates"}, {"updates", 1000}}}}}));
}

/**
 * @brief A training that stops before its budget with exit code 0 for another reason than a
 *        completed curriculum (here a stage's max_seconds) is not scored as if it had reached
 *        it: sweep and tune count it as a failed seed and say where it stopped.
 */
void ShortRunsCountAsFailed(fs::path const& root)
{
    fs::path const project = MakeProject(root / "short-source", 100.0);
    WriteSuite(project, "smoke", ">= 0", 1000, {}, false);
    EndStageTimeAfterOneUpdate(project);
    fs::path const spec = root / "short.json";
    WriteJson(spec, Json{{"schema", "ppokit.sweep/1"}, {"updates", 3}, {"seeds", {1}}, {"suite", "smoke"},
                        {"rank_by", "mean_return"}});
    Outcome const sweep = Run("sweep --project \"" + project.string() + "\" --spec \"" + spec.string() + "\"");
    fs::path const output = root / "short.sweep";
    Json const configuration = fs::exists(output / "summary.json")
        ? ReadJson(output / "summary.json").at("configurations").at(0) : Json::object();
    Check(sweep.code == 1 && Contains(sweep.output, "no run was evaluated") && configuration.value("evaluated", 9) == 0
            && configuration.value("failed", 0) == 1
            && configuration.value("stopped_early", 0) == 1 && configuration.value("curriculum_completed", 9) == 0
            && Contains(sweep.output, "stopped before update 3 (a time limit)")
            && ReadJson(output / "base__base__seed1" / "result.json").value("updates", 0) == 1,
        "sweep: a run that a time limit stopped at update 1 of 3 counts as failed and is reported: " + sweep.output
            + configuration.dump());

    Outcome const searched = Run("tune --budget-updates 9 --seeds 2 --parallel 4 --project \"" + project.string() + "\"");
    // Rung 1 trains to update 1, which the time limit lets each run reach; rung 2 resumes them
    // to update 3, and the limit stops each at update 2.
    std::vector<Json> const second = ScoresAtRung(project / "checkpoints" / "tune" / "summary.json", 1);
    bool marked = !second.empty();
    for (Json const& score : second) marked = marked && score.at("score").is_null() && score.value("stopped_at", 0) == 2;
    Check(searched.code == 1 && Contains(searched.output, "stopped at update 2 of 3 (a time limit)") && marked,
        "tune: runs that a time limit stopped are failed seeds, and the summary says where: " + searched.output);
}

/**
 * @brief A search or a sweep holds its folder: a second one on the same folder is refused
 *        with a clear message and leaves the first one's results alone.
 */
void SearchesHoldTheirFolder(fs::path const& root)
{
    fs::path const project = MakeProject(root / "held-source", 100.0);
    WriteSuite(project, "smoke", ">= 0", 1000, {}, false);
    std::string const at = " --project \"" + project.string() + "\"";
    Outcome const first = Run("tune --budget-updates 1 --seeds 2 --parallel 4" + at);
    Check(first.code == 0, "tune: a first search: " + first.output);
    fs::path const tune = project / "checkpoints" / "tune";
    fs::path const spec = root / "held.json";
    WriteJson(spec, Json{{"schema", "ppokit.sweep/1"}, {"updates", 1}, {"seeds", {1}}, {"suite", "smoke"},
                        {"rank_by", "mean_return"}});
    std::string const sweep = "sweep --resume --project \"" + project.string() + "\" --spec \"" + spec.string() + "\"";
    Check(Run(sweep).code == 0, "sweep: a first sweep");
    fs::path const output = root / "held.sweep";
    auto const searched = Snapshot(tune);
    auto const swept = Snapshot(output);
    {
        // Another process holds them, as a running search or sweep does.
        ppokit::runtime::WriterLock const held({tune / "summary.json", output / "summary.json"});
        Outcome const second = Run("tune --budget-updates 1 --seeds 2" + at);
        Check(second.code == 1 && Contains(second.output, "another search or sweep") && Snapshot(tune) == searched,
            "tune: a second search on the same project is refused, the first one's runs kept: " + second.output);
        Outcome const resumed = Run(sweep);
        Check(resumed.code == 1 && Contains(resumed.output, "another search or sweep") && Snapshot(output) == swept,
            "sweep: a second sweep into the same output is refused: " + resumed.output);
    }
    Check(Run("tune --budget-updates 1 --seeds 2 --parallel 4" + at).code == 0,
        "tune: the folder is free again once its holder has ended");
    // A lock file that cannot be opened (here a folder holds its name) is no other search.
    fs::path const lock = tune / ppokit::runtime::WriterLockFileName;
    fs::remove(lock);
    fs::create_directory(lock);
    auto const kept = Snapshot(tune);
    Outcome const unlockable = Run("tune --budget-updates 1 --seeds 2" + at);
    Check(unlockable.code == 1 && Contains(unlockable.output, "cannot lock") && !Contains(unlockable.output, "another search")
            && Snapshot(tune) == kept,
        "tune: a folder that cannot be locked is reported with the system's reason, not as another search: "
            + unlockable.output);
    fs::remove(lock);
}

/**
 * @brief A sweep reads the update a run reached from what ppokit-run publishes for every
 *        learner (generation.json), not from a PPOKit checkpoint header: a network library that
 *        keeps its own checkpoint format (network ABI 6, here the recording network) is swept.
 */
void SweepsReadTheReachedUpdateOfAnyNetwork(fs::path const& root)
{
    fs::path const project = MakeProject(root / "own-format-source", 100.0);
    WriteSuite(project, "smoke", ">= 0", 1000, {}, false);
    fs::remove(project / "network.json");
    Json description = ReadJson(project / "project.json");
    description["libraries"]["network"] = PPOKIT_RECORDING_NETWORK;
    WriteJson(project / "project.json", description);
    Json training = ReadJson(project / "training.json");
    training["ppo"]["environments"] = RecordedEnvironments;
    training["ppo"]["rollout_steps"] = RecordedRolloutSteps;
    training["ppo"]["minibatch"] = RecordedRolloutSteps;
    WriteJson(project / "training.json", training);
    fs::path const spec = root / "own-format.json";
    WriteJson(spec, Json{{"schema", "ppokit.sweep/1"}, {"updates", 2}, {"seeds", {1}}, {"suite", "smoke"},
                        {"rank_by", "mean_return"}});
    Outcome const sweep = Run("sweep --project \"" + project.string() + "\" --spec \"" + spec.string() + "\"");
    fs::path const result = root / "own-format.sweep" / "base__base__seed1" / "result.json";
    Json const recorded = fs::exists(result) ? ReadJson(result) : Json::object();
    Check(recorded.value("train_exit", -1) == 0 && recorded.value("updates", 0) == 2
            && !recorded.value("curriculum_completed", false),
        "sweep: a network with its own checkpoint format reaches update 2 of 2: " + sweep.output + recorded.dump());
}

/**
 * @brief A copy keeps every folder that holds a file project.json names, build trees
 *        included, leaves out only folders named as build trees (not `buildings/`), and
 *        refuses up front, the key named, a named file that lies in its checkpoints.
 */
void CopiesKeepWhatProjectJsonNames(fs::path const& root)
{
    fs::path const project = MakeProject(root / "named-source", 100.0);
    WriteSuite(project, "smoke", ">= 0", 1000, {}, false);
    fs::path const library(PPOKIT_REACH_ENVIRONMENT);
    fs::create_directories(project / "build" / "Release");
    fs::copy_file(library, project / "build" / "Release" / library.filename());
    fs::create_directories(project / "build-debug");
    std::ofstream(project / "build-debug" / "heavy.bin") << "left out of every copy\n";
    fs::create_directories(project / "buildings");
    std::ofstream(project / "buildings" / "map.txt") << "read by the environment\n";
    Json manifest = ReadJson(project / "project.json");
    manifest["libraries"]["environment"] = (fs::path("build") / "Release" / library.filename()).generic_string();
    WriteJson(project / "project.json", manifest);
    fs::path const spec = root / "named.json";
    WriteJson(spec, Json{{"schema", "ppokit.sweep/1"}, {"updates", 1}, {"seeds", {1}}, {"suite", "smoke"},
                        {"rank_by", "mean_return"}});
    Outcome const sweep = Run("sweep --project \"" + project.string() + "\" --spec \"" + spec.string() + "\"");
    fs::path const copy = root / "named.sweep" / "base__base__seed1" / "project";
    Check(sweep.code == 0 && fs::is_regular_file(copy / "build" / "Release" / library.filename())
            && fs::is_regular_file(copy / "buildings" / "map.txt") && !fs::exists(copy / "build-debug"),
        "sweep: the build folder of the environment library is copied, buildings/ too, build-debug/ is not: "
            + sweep.output);

    fs::create_directories(project / "checkpoints");
    WriteJson(project / "checkpoints" / "curriculum.json", Json{{"schema", "ppokit.curriculum/1"}});
    manifest["externalCurriculum"] = "checkpoints/curriculum.json";
    WriteJson(project / "project.json", manifest);
    WriteJson(spec, Json{{"schema", "ppokit.sweep/1"}, {"updates", 1}, {"seeds", {1}}, {"suite", "smoke"},
                        {"rank_by", "mean_return"}, {"output", "named-in-checkpoints.sweep"}});
    Outcome const refused = Run("sweep --project \"" + project.string() + "\" --spec \"" + spec.string() + "\"");
    Check(refused.code == 1 && Contains(refused.output, "\"externalCurriculum\"") && Contains(refused.output, "leaves out")
            && !fs::exists(root / "named-in-checkpoints.sweep" / "base"),
        "sweep: a file project.json names in the checkpoints, which no copy holds, is refused before any copy: "
            + refused.output);
}

/**
 * @brief A project that plays with the one beside it, which reads it back, is swept, searched,
 *        checked and benched on private copies of both; the originals are never written.
 */
void CompanionsAreCopiedToo(fs::path const& root)
{
    fs::path const folder = root / "companions";
    fs::path const project = MakeProject(folder / "Mission", 100.0);
    WriteSuite(project, "smoke", ">= 0", 1000, {}, false);
    fs::path const pilot = MakeProject(folder / "Pilot", 100.0);
    fs::create_directories(project / "config");
    fs::create_directories(pilot / "config");
    WriteJson(project / "config" / "control.json",
        Json{{"pilot", {{"project", "../Pilot"}, {"policy", "checkpoints/policy.ppokit"}}}});
    WriteJson(pilot / "config" / "pilot.json", Json{{"game", "../Mission"}});
    Outcome const flown = Run("train --updates 1 --fresh --project \"" + pilot.string() + "\"");
    Check(flown.code == 0, "the companion trains by itself: " + flown.output);
    // The game refuses to start when one is missing: the copy has what the original has.
    WriteText(project / "read-files.fixture", "../Pilot/config/pilot.json\n../Pilot/checkpoints/policy.ppokit\n"
                                              "../Pilot/../Mission/training.json\n");
    auto const before = Snapshot(folder);
    std::string const at = " --project \"" + project.string() + "\"";
    std::string const found = "config/control.json reads ../Pilot, beside the project";

    Outcome const bench = Run("bench --updates 1 --threads 1" + at);
    Check(bench.code == 0 && Contains(bench.output, found), "bench copies the companion, and says so: " + bench.output);
    Outcome const checked = Run("check" + at);
    Check(!Contains(checked.output, "does not find"), "check plays a copy that has its companion: " + checked.output);

    fs::path const spec = root / "companions.json";
    WriteJson(spec, Json{{"schema", "ppokit.sweep/1"}, {"updates", 1}, {"seeds", {1, 2}}, {"suite", "smoke"},
                        {"rank_by", "mean_return"}, {"settings", Json::array({{{"name", "slow"}, {"ppo", {{"clip", 0.1}}}}})}});
    std::string const sweep = "sweep --parallel 2 --spec \"" + spec.string() + "\"" + at;
    Outcome const swept = Run(sweep);
    fs::path const output = root / "companions.sweep";
    fs::path const run = output / "slow__base__seed1" / "project";
    Check(swept.code == 0 && Contains(swept.output, found) && fs::exists(output / "base" / "Pilot" / "project.json")
            && fs::exists(run / "Mission" / "checkpoints" / "policy.ppokit") && fs::exists(run / "Pilot" / "checkpoints" / "policy.ppokit")
            && !fs::exists(run / "Pilot" / "checkpoints" / "latest.ppokit"),
        "sweep: every run has its own copy of both projects: " + swept.output);
    Check(Snapshot(folder) == before, "neither project is written by the bench, the check and the sweep");
    WriteJson(pilot / "config" / "pilot.json", Json{{"game", "../Mission"}, {"gain", 2}});
    fs::remove(output / "slow__base__seed2" / "result.json");
    Outcome const resumed = Run(sweep + " --resume");
    Check(resumed.code == 0 && Contains(resumed.output, "changed since this sweep started (../Pilot)"),
        "sweep: a companion that changed is told, and the sweep goes on with its own: " + resumed.output);

    Outcome const searched = Run("tune --budget-updates 1 --seeds 2 --parallel 4" + at);
    Check(searched.code == 0 && fs::exists(project / "checkpoints" / "tune" / "base" / "Pilot" / "project.json"),
        "tune: the search runs on copies of both projects: " + searched.output);
    Outcome const applied = Run("tune --apply" + at);
    Check(!Contains(applied.output, "changed since the search"), "tune: the search still answers for the project: " + applied.output);
}

/**
 * @brief A link to nothing that no run reads (an editor's lock file such as `.#task.json`) is
 *        left out of the copies with a note; one that project.json names is refused, named.
 */
void CopiesSkipLinksToNothing(fs::path const& root)
{
    fs::path const project = MakeProject(root / "dangling-source", 100.0);
    WriteSuite(project, "smoke", ">= 0", 1000, {}, false);
    std::error_code error;
    // Emacs marks a file being edited so: a link to "user@host.pid", which exists nowhere.
    fs::create_symlink("user@host.4242", project / ".#task.json", error);
    if (error)
    {
        std::cout << "symbolic links cannot be created here, their checks are skipped: " << error.message() << '\n';
        return;
    }
    fs::create_directories(project / "data");
    fs::create_symlink(root / "nowhere" / "old-level.txt", project / "data" / "old-level.txt");
    std::string const at = " --project \"" + project.string() + "\"";
    fs::path const spec = root / "dangling.json";
    WriteJson(spec, Json{{"schema", "ppokit.sweep/1"}, {"updates", 1}, {"seeds", {1}}, {"suite", "smoke"},
                        {"rank_by", "mean_return"}});
    Outcome const sweep = Run("sweep --spec \"" + spec.string() + "\"" + at);
    fs::path const copy = root / "dangling.sweep" / "base__base__seed1" / "project";
    Check(sweep.code == 0 && Contains(sweep.output, "is a link to nothing") && fs::is_regular_file(copy / "task.json")
            && !fs::exists(fs::symlink_status(copy / ".#task.json")) && fs::is_directory(copy / "data"),
        "sweep: links to nothing are left out of the copies, with a note: " + sweep.output);
    Outcome const bench = Run("bench --updates 1 --threads 1" + at);
    Check(bench.code == 0, "bench: a link to nothing does not stop it: " + bench.output);
    Outcome const searched = Run("tune --budget-updates 1 --seeds 2 --parallel 4" + at);
    Check(searched.code == 0, "tune: a link to nothing does not stop it: " + searched.output);

    fs::create_symlink(root / "nowhere" / "curriculum.json", project / "curriculum.json");
    Json manifest = ReadJson(project / "project.json");
    manifest["externalCurriculum"] = "curriculum.json";
    WriteJson(project / "project.json", manifest);
    WriteJson(spec, Json{{"schema", "ppokit.sweep/1"}, {"updates", 1}, {"seeds", {1}}, {"suite", "smoke"},
                        {"rank_by", "mean_return"}, {"output", "dangling-named.sweep"}});
    Outcome const refused = Run("sweep --spec \"" + spec.string() + "\"" + at);
    Check(refused.code == 1 && Contains(refused.output, "\"externalCurriculum\"") && Contains(refused.output, "link to nothing"),
        "sweep: a link to nothing that project.json names is refused, the key named: " + refused.output);
}

/**
 * @brief A search whose copy of the project is refused (here a journal that would lead out of
 *        it) leaves the former search whole: its summary and its runs.
 */
void RefusedSearchKeepsTheFormer(fs::path const& root)
{
    fs::path const project = MakeProject(root / "former-source", 100.0);
    WriteSuite(project, "smoke", ">= 0", 1000, {}, false);
    std::string const at = " --project \"" + project.string() + "\"";
    Outcome const first = Run("tune --budget-updates 1 --seeds 2 --parallel 4" + at);
    fs::path const tune = project / "checkpoints" / "tune";
    Check(first.code == 0 && fs::exists(tune / "summary.json"), "tune: a first search: " + first.output);
    auto const former = Snapshot(tune);
    Json manifest = ReadJson(project / "project.json");
    manifest["journal"] = "../escape/metrics.jsonl";
    WriteJson(project / "project.json", manifest);
    Outcome const refused = Run("tune --budget-updates 1 --seeds 2" + at);
    Check(refused.code == 1 && Contains(refused.output, "\"journal\"") && Snapshot(tune) == former
            && !fs::exists(tune / "base.partial"),
        "tune: a search whose copy is refused leaves the former search as it was: " + refused.output);
}

/**
 * @brief A run that the system ends (here the environment of every second seed kills its own
 *        training, as a kill for lack of memory would) is no result of its candidate's
 *        settings: the search stops with a clear error instead of ranking the candidates on it.
 */
void InfrastructureFailuresStopTheSearch(fs::path const& root)
{
    fs::path const project = MakeProject(root / "killed-source", 100.0);
    WriteSuite(project, "smoke", ">= 0", 1000, {}, false);
    // Seeds 1 and 2 of training.json: their environments take seeds 2 and 3.
    std::ofstream(project / "kill-seed.fixture") << 3;
    std::string const at = " --project \"" + project.string() + "\"";
    Outcome const searched = Run("tune --budget-updates 1 --seeds 2 --parallel 2" + at);
    fs::path const summary = project / "checkpoints" / "tune" / "summary.json";
    Json const document = fs::exists(summary) ? ReadJson(summary) : Json::object();
    Check(searched.code == 1 && Contains(searched.output, "ended by the system") && Contains(searched.output, "search stops")
            && document.value("state", "") == "running" && document.value("rungs", Json::array()).empty(),
        "tune: a run killed by the system stops the search, its rung unranked: " + searched.output);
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

int main()
{
    fs::path const root = fs::temp_directory_path() / "ppokit_run_tests";
    std::error_code ignored;
    fs::remove_all(root, ignored);
    try
    {
        CliNumbersAreStrict();
        SingleAgentProbes(root);
        FlagsWithoutValueEndTheCommandLine();
        OptionsBelongToTheirCommands();
        ArtifactCheckLoadsTheFile(root);
        NotBuiltYet(root / "not_built");
        fs::path const project = MakeProject(root / "reach", 100.0);
        std::string const at = " --project \"" + project.string() + "\"";

        Outcome const usage = Run("trian" + at);
        Check(usage.code == 2 && Contains(usage.output, "unknown command 'trian'") && Contains(usage.output, "ppokit-run --help")
                && !Contains(usage.output, "ppokit-run eval"),
            "a usage error says what is wrong, not every option: " + usage.output);
        for (char const* const help : {"--help", "-h", "help"})
        {
            Outcome const shown = Run(help);
            Check(shown.code == 0 && Contains(shown.output, "start here when it does not learn")
                    && Contains(shown.output, "ppokit-run sweep")
                    && Contains(shown.output, "  play        run a policy and print what each episode returned\n"),
                std::string("the help, ") + help + ": " + shown.output);
        }

        for (char const* const command : {"train --help", "compare --help", "sweep -h"})
        {
            Outcome const shown = Run(command);
            Check(shown.code == 0 && Contains(shown.output, "start here when it does not learn"),
                std::string("the help after a command, ") + command + ": " + shown.output);
        }
        for (std::string const command : {"report", "rewards"})
        {
            Outcome const untrained = Run(command + at);
            Check(untrained.code == 1 && Contains(untrained.output, "has no training journal")
                    && Contains(untrained.output, "train it first"),
                command + " of an untrained project says to train it: " + untrained.output);
        }

        Outcome const absent = Run("train --resume --updates 1" + at);
        Check(absent.code == 1 && Contains(absent.output, "--resume requires")
                && !fs::exists(project / "checkpoints/latest.ppokit"),
            "explicit resume cannot create a random learner");
        Check(Run("train --fresh --resume" + at).code == 2, "contradictory training modes are refused");
        Check(Run("play --fresh" + at).code == 2, "training mode is refused for inference");

        Outcome const trained = Run("train --updates 3 --fresh" + at);
        Check(trained.code == 0 && Contains(trained.output, "update 3/3"), "ppokit-run trains: " + trained.output);
        Check(ppokit::artifacts::ReadArtifactHeader(project / "checkpoints" / "latest.ppokit").updates == 3,
            "the training checkpoint holds 3 updates");
        ppokit::runtime::RunLog const log = ppokit::runtime::LoadRunLog(project / "checkpoints" / "metrics.jsonl");
        Check(log.updates.size() == 3 && log.header.channels.size() == 3,
            "the journal has the updates and the task's channels");

        Outcome const resumed = Run("train --resume --updates 1" + at);
        Check(resumed.code == 0 && Contains(resumed.output, "Resuming from") && Contains(resumed.output, "update 4/4"),
            "a second session resumes: " + resumed.output);
        Outcome const mistyped = Run("compare" + at + at + " --suite nope");
        Check(mistyped.code == 1 && Contains(mistyped.output, "no evaluation suite named 'nope'")
                && Contains(mistyped.output, "The project has none"),
            "compare says which suites exist when the name is wrong: " + mistyped.output);
        auto const continuedLog = ppokit::runtime::LoadRunLog(project / "checkpoints/metrics.jsonl");
        auto const& currentRewards = continuedLog.updates.back().rewards;
        for (std::size_t i = 0; i < currentRewards.channels.size(); ++i)
        {
            auto const& channel = currentRewards.channels[i];
            double const expected = log.updates.back().rewards.channels[i].cumulative
                + channel.weightedStepMean * static_cast<double>(currentRewards.steps);
            Check(std::abs(channel.cumulative - expected) < 1e-9, "the CLI continues each weighted channel total after resume");
        }

        Outcome const reported = Run("report" + at);
        fs::path const report = project / "checkpoints" / "report.html";
        // Read whole and closed at once: on Windows an open stream would hold the file that the
        // checks below replace.
        std::string const html = ReadText(report);
        Check(reported.code == 0 && Contains(reported.output, report.string()) && Contains(html, "reach_run")
                && Contains(html, "id=\"verdict\"") && Contains(html, "id=\"curves\""),
            "report writes the HTML page next to the journal and prints its path: " + reported.output);
        fs::path const named = root / "named-report.html";
        Outcome const again = Run("report --output \"" + named.string() + "\"" + at);
        Check(again.code == 0 && ReadText(named) == html,
            "the same journal gives the same report at the --output path");
        Check(Run("report").code == 2, "report without a project or a journal is a usage error");
        // The report goes through the atomic writer: a page that cannot take its place (a
        // folder holds its name) fails and leaves no temporary file; a file named like its
        // backup is the user's and stays.
        fs::path const blocked = root / "blocked-report.html";
        fs::create_directories(blocked / "inside");
        std::ofstream(named.string() + ".bak", std::ios::binary) << "the user's copy";
        Outcome const refusedReport = Run("report --output \"" + blocked.string() + "\"" + at);
        Outcome const rewritten = Run("report --output \"" + named.string() + "\"" + at);
        std::vector<std::string> reportFiles;
        for (fs::directory_entry const& entry : fs::directory_iterator(root))
        {
            std::string const name = entry.path().filename().string();
            if (name.find("report.html") != std::string::npos) reportFiles.push_back(name);
        }
        std::sort(reportFiles.begin(), reportFiles.end());
        std::string listed;
        for (std::string const& name : reportFiles) listed += name + " ";
        Check(refusedReport.code == 1 && fs::is_directory(blocked / "inside") && rewritten.code == 0
                && reportFiles
                    == std::vector<std::string>({"blocked-report.html", "named-report.html", "named-report.html.bak"})
                && ReadText(named.string() + ".bak") == "the user's copy",
            "a report that cannot be written leaves no temporary, and a file named like a backup is kept: exit "
                + std::to_string(refusedReport.code) + " then " + std::to_string(rewritten.code) + ", files "
                + listed + ": " + refusedReport.output + rewritten.output);

        ModelRoles(project, at);
        Outcome const played = Run("play --episodes 2" + at);
        Check(played.code == 0 && Contains(played.output, "episode 2:") && !Contains(played.output, "stopped"),
            "play runs the policy and the observer sees what it expects: " + played.output);

        // A paused, real-time play must accept Stop before even the first episode ends.
        ppokit::ipc::Supervisor supervisor;
        auto child = std::async(std::launch::async, [&] {
            return Run("play --episodes 1 --realtime --step-seconds 0.1 --control " + supervisor.Endpoint() + at);
        });
        Check(supervisor.Request(ppokit::ipc::Command::Pause), "pause can be queued before HELLO");
        bool const paused = PollUntil(supervisor, [&] { return supervisor.LastState() == ppokit::ipc::State::Paused; });
        Check(paused, "the child confirms pause at a simulation boundary");
        supervisor.Request(ppokit::ipc::Command::Stop);
        Check(PollUntil(supervisor, [&] { return child.wait_for(std::chrono::seconds(0)) == std::future_status::ready; }),
            "stop during pause exits at the next safe point");
        auto const stopped = child.get();
        Check(stopped.code == 0 && Contains(stopped.output, "Stopped on request at a simulation step")
            && !Contains(stopped.output, "episode 1:"), "a partial episode is never reported: " + stopped.output);

        // The observer receives the world: with a tiny limit, the target position exceeds it.
        fs::path const strict = MakeProject(root / "strict", 1.0e-6);
        fs::copy(project / "checkpoints", strict / "checkpoints", fs::copy_options::recursive);
        Outcome const watched = Run("play --episodes 1 --project \"" + strict.string() + "\"");
        Check(watched.code == 0 && Contains(watched.output, "observer 'watch' stopped")
                && Contains(watched.output, "above the limit"),
            "the observer is called with the world and switched off when it fails: " + watched.output);

        DecisionBootstrap(root);
        SweepAndRewards(root);
        CopiesResolveLinks(root);
        CopiesStayInside(root);
        ExportHeader(root);
        Tune(root);
        CopiesLeaveOutRunsAndBuildTrees(root);
        CompletedCurriculaAreScored(root);
        CompletionDuringARehearsal(root);
        ShortRunsCountAsFailed(root);
        SweepsReadTheReachedUpdateOfAnyNetwork(root);
        CopiesKeepWhatProjectJsonNames(root);
        CopiesSkipLinksToNothing(root);
        CompanionsAreCopiedToo(root);
        RefusedSearchKeepsTheFormer(root);
        InfrastructureFailuresStopTheSearch(root);
        SearchesHoldTheirFolder(root);
        Evaluations(root);
        CurriculumEndsTraining(root);
        CurriculumIsOptional(root);
        BestFollowsTheCurriculumStage(root);
        CurriculumProgressSurvivesAPause(root);
        NoCurriculumOptionKeepsTheProgress(root);
        ChangedCurriculumRestartsAtTheStageReached(root);
        CompletedCurriculumSaysNothingIsLeft(root);
        BestOfTheProjectForASuiteWithoutOne(root);
        RefusedFreshRunKeepsTheFormerRun(root);
        CampaignEndsTraining(root);
        RunState(root);
        FreshAfterSuiteEdits(root);
        ConcurrentWriters(root);
        RefusalsTheStudioExplains(root);
        XrayCommandIsTheOneOfTheProject(root);
        Contracts(root);
        ActionKindChange(root);
        Team(root);
        TeamCurriculumChangesTheTeam(root);
        PlayAndEvalAtAStage(root);
        EvaluationReplay(root);
        CopiesATeacher(root);
        ImprovesACopy(root);
        OneEnvironmentIsUnchanged(root);
        SeveralEnvironmentsThreads(root);
        SeveralEnvironmentsResume(root);
        ResumesDrawNewEpisodes(root);
        InterruptedSaveIsFinishedByReaders(root);
        UnreadableJournalIsKept(root);
        LeftoversOfKilledRunsAreRemoved(root);
        PendingCampaignsOfAGeneration(root);
        SeveralEnvironmentsFailure(root);
        SeveralEnvironmentsCurriculum(root);
        SeveralEnvironmentsObservers(root);
        SeveralEnvironmentsTakeTurns(root);
        SeveralEnvironmentsStop(root);
#ifndef _WIN32
        SignalStopsTrainingWithASave(root);
        SignalEndsAPause(root);
        SecondSignalEndsTheRun(root);
        SignalStopsACampaignAndIsNoSuccess(root);
        InterruptedCampaignIsPlayedByTheResume(root);
        StoppedUpdateKeepsItsCampaign(root);
        StoppedCollectionLeavesItsCampaign(root);
        CurriculumStatusFollowsTheRun(root);
        SignalEndsABenchWithoutLeftovers(root);
        SearchesCopyOneSnapshot(root);
#endif
        FailedUpdateSavesTheLastGoodState(root);
        FailedTeamUpdateSavesTheLastGoodState(root);
        FailedUpdatePublishesTheLastUpdate(root);
        FailedTeamUpdatePublishesTheLastUpdate(root);
        HistoryAndTimeline(root);
        TimelineWaitsForTheTraining(root);
        TeamHistoryAndTimeline(root);
        DecisionXray(root);
        TeamOnSeveralEnvironments(root);
        MemoryOnSeveralEnvironments(root);
        XrayOfANetworkWithMemory(root);
        TeamMemoryOnSeveralEnvironments(root);
        SeparateManifestRuns(root);
        Bench(root);
        CampaignThreadsChangeNothing(root);
        UpdateThreadsChangeNothing(root);
        LibrariesSeeTheirCallOrder(root);

        fs::remove(project / "project.json");
        Outcome const missing = Run("play" + at);
        Check(missing.code == 1 && Contains(missing.output, "not a PPOStudio project"), "a folder without project.json");
    }
    catch (std::exception const& error)
    {
        std::cerr << "FAILED: " << error.what() << '\n';
        ++failures;
    }
    fs::remove_all(root, ignored);
    if (failures != 0)
    {
        std::cerr << failures << " ppokit-run check(s) failed\n";
        return EXIT_FAILURE;
    }
    std::cout << "ppokit-run tests passed\n";
    return EXIT_SUCCESS;
}
