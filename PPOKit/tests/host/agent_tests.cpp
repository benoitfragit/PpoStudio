// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief An agent inside a loop that is not PPOStudio's: learning, saves, resume, and a
 *        supervisor that pauses and stops the learning while the loop goes on.
 */
#include "ppokit/host/agent.hpp"
#include "ppokit/ipc/control.hpp"
#include "ppokit/runtime/competition.hpp"
#include "ppokit/runtime/publication.hpp"
#include "ppokit/runtime/run_log.hpp"
#include "ppokit/runtime/writer_lock.hpp"
#include "ppokit/schema/project.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <iterator>
#include <limits>
#include <locale>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>

namespace {

using namespace ppokit;
using namespace std::chrono_literals;
namespace fs = std::filesystem;

void Check(bool condition, char const* message)
{
    if (!condition)
    {
        throw std::runtime_error(message);
    }
}

/** @brief `action` throws an exception whose text holds `part`. */
template<class Error, class Action>
void CheckThrows(Action const& action, std::string const& part, char const* message)
{
    try
    {
        action();
    }
    catch (Error const& error)
    {
        if (std::string(error.what()).find(part) == std::string::npos)
        {
            throw std::runtime_error(std::string(message) + ": " + error.what());
        }
        return;
    }
    throw std::runtime_error(message);
}

void Write(fs::path const& path, std::string const& text)
{
    std::ofstream(path, std::ios::binary) << text;
}

constexpr char Task[] = R"({"schema": "ppokit.task/1", "name": "side", "namespace": "side",
 "observation": {"game": {"fields": ["target"]}},
 "actions": {"move": {"head": "categorical", "names": ["key"], "categories": 2}},
 "rewards": {"Right": {"weight": 1.0}, "Wrong": {"weight": -1.0}}})";

constexpr char ContinuousTask[] = R"({"schema": "ppokit.task/1", "name": "side", "namespace": "side",
 "observation": {"game": {"fields": ["target"]}},
 "actions": {"move": {"head": "gaussian", "names": ["push"], "map": "clip", "bounds": [-0.1, 0.1]}},
 "rewards": {"Right": {"weight": 1.0}, "Wrong": {"weight": -1.0}}})";

std::string Network(std::string const& block, std::string const& head)
{
    auto const graph = [&](std::string const& output, std::string const& type) {
        return R"({"nodes": {"in": {"type": "input", "from": "observation.game"}, "trunk": )" + block + R"(, ")" + output
            + R"(": {"type": ")" + type + R"("}}, "edges": [["in", "trunk"], ["trunk", ")" + output + R"("]]})";
    };
    return R"({"schema": "ppokit.graph/2", "actor": )" + graph("move", head) + R"(, "critic": )" + graph("value", "value")
        + "}";
}

std::string const Dense = R"({"type": "mlp", "layers": 1, "width": 16, "activation": "tanh"})";
std::string const Memory = R"({"type": "gru", "width": 8})";

constexpr char Training[] = R"({"schema": "ppokit.train/1", "probes": {"every": 5},
 "ppo": {"rollout_steps": 64, "minibatch": 32, "actor_learning_rate": 0.01, "critic_learning_rate": 0.01}})";

/** @brief A project folder, removed at the end. */
class ProjectFolder final
{
public:
    explicit ProjectFolder(std::string const& name, std::string const& network = Network(Dense, "categorical_head"),
        std::string const& task = Task, std::string const& training = Training)
        : path_(fs::temp_directory_path()
              / (name + "-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count())))
    {
        fs::create_directories(path_);
        Write(path_ / "task.json", task);
        Write(path_ / "network.json", network);
        Write(path_ / "training.json", training);
    }
    ~ProjectFolder()
    {
        std::error_code ignored;
        fs::remove_all(path_, ignored);
    }
    ProjectFolder(ProjectFolder const&) = delete;
    ProjectFolder& operator=(ProjectFolder const&) = delete;

    host::AgentOptions Options() const
    {
        host::AgentOptions options;
        options.project = path_;
        return options;
    }
    schema::Project Project() const
    {
        schema::Project project;
        project.root = path_;
        return project;
    }
    fs::path const& Path() const noexcept { return path_; }

private:
    fs::path path_;
};

/** @brief The program: it shows -1 or 1, and the key of that side is the right one. */
class Loop final
{
public:
    explicit Loop(host::Agent& agent) : agent_(agent) {}

    /** @brief One turn of the loop. @return Whether the key was right. */
    bool Turn()
    {
        float key = -1.F;
        agent_.Act(&target_, &key);
        Check(key == 0.F || key == 1.F, "a choice is its number");
        bool const right = (key == 1.F) == (target_ > 0.F);
        double const rewards[2] = {right ? 1.0 : 0.0, right ? 0.0 : 1.0};
        target_ = std::uniform_int_distribution<int>(0, 1)(dice_) == 0 ? -1.F : 1.F;
        ++turns_;
        bool const over = turns_ % 10 == 0;
        agent_.Learn(rewards, over ? host::StepEnd::Terminated : host::StepEnd::Running, &target_);
        return right;
    }

    void TurnUntil(std::function<bool()> const& done, char const* message)
    {
        auto const deadline = std::chrono::steady_clock::now() + 20s;
        while (!done())
        {
            Check(std::chrono::steady_clock::now() < deadline, message);
            Turn();
        }
    }

    int RightOf(int turns)
    {
        int right = 0;
        for (int turn = 0; turn < turns; ++turn)
        {
            right += Turn() ? 1 : 0;
        }
        return right;
    }

private:
    host::Agent& agent_;
    std::mt19937 dice_{3};
    float target_ = 1.F;
    int turns_ = 0;
};

void TestLearnSaveResumePlay()
{
    ProjectFolder const folder("ppokit-host-learn");
    host::AgentOptions options = folder.Options();
    options.updates = 30;
    {
        host::Agent agent(options);
        Check(agent.ObservationSize() == 1 && agent.ActionSize() == 1 && agent.RewardCount() == 2, "sizes of task.json");
        Check(agent.Learning() && !agent.Paused() && agent.Updates() == 0, "a new run learns from nothing");
        CheckThrows<std::exception>([&] { host::Agent other(options); }, "", "two trainings share a project");
        Loop loop(agent);
        loop.TurnUntil([&] { return !agent.Learning(); }, "the learning does not end at the limit");
        Check(agent.Updates() == 30, "the limit is an update count");
        Check(loop.RightOf(200) == 200, "the program goes on with what was learned");
        Check(agent.Updates() == 30, "nothing is learned after the end");
        // The project is free although the program still runs.
        runtime::WriterLock free({folder.Project().Journal()});
    }
    schema::Project const project = folder.Project();
    std::optional<runtime::PublishedGeneration> const generation = runtime::VerifyPublication(project);
    Check(generation && generation->update == 30, "the last update is published");
    runtime::RunLog const log = runtime::LoadRunLog(project.Journal());
    Check(log.updates.size() == 30 && log.updates.back().rewards.channels.size() == 2, "every update is in the journal");
    Check(!log.probes.empty() && log.probes.front().update == 5, "the probes of training.json are recorded");

    options.learn = false;
    {
        host::Agent player(options);
        Loop loop(player);
        Check(!player.Learning() && loop.RightOf(200) == 200, "a player uses the saved policy");
        Check(player.Updates() == 0, "a player counts no update of its own");
        player.Save();
        player.Finish();
    }
    options.learn = true;
    options.updates = 32;
    {
        host::Agent agent(options);
        Check(agent.Updates() == 30, "a run resumes at its last save");
        Loop loop(agent);
        loop.TurnUntil([&] { return !agent.Learning(); }, "a resumed run does not end");
    }
    Check(runtime::LoadRunLog(project.Journal()).updates.size() == 32, "a resumed run continues its journal");
    options.resume = false;
    {
        host::Agent agent(options);
        Check(agent.Updates() == 0, "a run without resume starts from nothing");
    }
    Check(fs::exists(project.Checkpoints() / "archive") && !fs::exists(project.LatestCheckpoint()),
        "the former run is archived");
}

void TestSupervisor(std::string const& network)
{
    ProjectFolder const folder("ppokit-host-control", network);
    ipc::Supervisor studio;
    host::AgentOptions options = folder.Options();
    options.control = studio.Endpoint();
    host::Agent agent(options);
    Loop loop(agent);
    auto const until = [&](std::function<bool()> const& done, char const* message) {
        loop.TurnUntil([&] { studio.Tick(); return done(); }, message);
    };
    until([&] { return studio.Connected() && agent.Updates() >= 2; }, "the run does not reach the studio");

    Check(studio.SetRewards({1, {{0, 2.0}}}), "the weights are not sent");
    std::optional<runtime::WeightAnswer> answer;
    until([&] { return (answer = studio.TakeAnswer()).has_value(); }, "the weights are not answered");
    Check(answer->applied && agent.RewardWeights()[0] == 2.0 && agent.RewardWeights()[1] == -1.0, "live weights");

    Check(studio.Request(ipc::Command::Pause), "the pause is not sent");
    until([&] { return agent.Paused(); }, "the learning is not held");
    until([&] { return studio.LastState() == ipc::State::Paused; }, "the pause is not reported");
    std::uint64_t const held = agent.Updates();
    loop.RightOf(500);
    Check(agent.Learning() && agent.Updates() == held, "the program goes on and nothing is learned");

    // Answered at once, although no update comes while the learning is held.
    // The state may come before the acknowledgement of the pause, and one command is sent at a time.
    until([&] { return studio.SetRewards({2, {{1, -3.0}}}); }, "the weights are not sent during the pause");
    until([&] { return (answer = studio.TakeAnswer()).has_value(); }, "the weights are not answered during the pause");
    Check(answer->applied && agent.Paused() && agent.RewardWeights()[1] == -3.0, "live weights during the pause");

    Check(studio.Request(ipc::Command::Resume), "the resume is not sent");
    until([&] { return agent.Updates() > held; }, "the learning does not go on");
    Check(!agent.Paused(), "the pause is over");

    Check(studio.Request(ipc::Command::Stop), "the stop is not sent");
    until([&] { return !agent.Learning(); }, "the learning does not stop");
    std::uint64_t const last = agent.Updates();
    loop.RightOf(500);
    Check(agent.Updates() == last, "the program goes on after the stop");
    until([&] { return studio.LastState() == ipc::State::Stopped; }, "the end is not reported");
    std::optional<runtime::PublishedGeneration> const generation = runtime::VerifyPublication(folder.Project());
    Check(generation && generation->update == last && generation->rewardWeights[0] == 2.0, "the stop saves the agent");
}

void TestStopWhilePaused()
{
    ProjectFolder const folder("ppokit-host-paused-stop");
    ipc::Supervisor studio;
    host::AgentOptions options = folder.Options();
    options.control = studio.Endpoint();
    host::Agent agent(options);
    Loop loop(agent);
    auto const until = [&](std::function<bool()> const& done, char const* message) {
        loop.TurnUntil([&] { studio.Tick(); return done(); }, message);
    };
    until([&] { return studio.Connected(); }, "the run does not reach the studio");
    studio.Request(ipc::Command::Pause);
    until([&] { return agent.Paused() && studio.LastState() == ipc::State::Paused; }, "the learning is not held");
    studio.Request(ipc::Command::Stop);
    until([&] { return !agent.Learning(); }, "a held learning does not stop");
    Check(!agent.Paused(), "a finished learning is not held");
}

/** @brief The program ends the learning in the middle of a step: its loop goes on as it is. */
void TestFinishInsideAStep()
{
    ProjectFolder const folder("ppokit-host-finish");
    host::Agent agent(folder.Options());
    float const observation = 1.F;
    float key = 0.F;
    double const rewards[2] = {1.0, 0.0};
    agent.Act(&observation, &key);
    agent.Finish();
    Check(!agent.Learn(rewards, host::StepEnd::Running, &observation) && !agent.Learning(), "the step after Finish");
}

/** @brief A reward no update can learn from: the learning ends with a reason and a saved agent, the program goes on. */
void TestFailedUpdate()
{
    ProjectFolder const folder("ppokit-host-failure");
    host::Agent agent(folder.Options());
    Loop loop(agent);
    loop.TurnUntil([&] { return agent.Updates() == 3; }, "the run does not start");
    float const observation = 1.F;
    float key = 0.F;
    double const rewards[2] = {1e300, 0.0};
    CheckThrows<std::runtime_error>(
        [&] {
            for (int turn = 0; turn < 64; ++turn)
            {
                agent.Act(&observation, &key);
                agent.Learn(rewards, host::StepEnd::Running, &observation);
            }
        },
        "", "a reward out of range is learned");
    Check(!agent.Learning() && agent.Updates() == 3, "a failed update ends the learning at the last good one");
    loop.RightOf(100);
    std::optional<runtime::PublishedGeneration> const generation = runtime::VerifyPublication(folder.Project());
    Check(generation && generation->update == 3, "the last good agent is saved");
}

/** @brief The updates learned here count for no stage of a curriculum that ppokit-run trained before. */
void TestCurriculumIsKeptPaused()
{
    ProjectFolder const folder("ppokit-host-curriculum");
    schema::Project const project = folder.Project();
    host::AgentOptions options = folder.Options();
    options.updates = 2;
    {
        host::Agent agent(options);
        Loop loop(agent);
        loop.TurnUntil([&] { return !agent.Learning(); }, "the run does not end");
    }
    fs::path const copies = folder.Path() / "copies";
    fs::create_directories(copies);
    fs::copy_file(project.LatestCheckpoint(), copies / "training");
    fs::copy_file(project.TrainingPolicy(), copies / "policy");
    runtime::PublishGeneration(project, 2,
        R"({"schema":"ppokit.run-training-state/1","environment":"door","curriculum":"stage 2"})", {4.0, -1.0},
        [&](fs::path const& training, fs::path const& policy) {
            fs::copy_file(copies / "training", training, fs::copy_options::overwrite_existing);
            fs::copy_file(copies / "policy", policy, fs::copy_options::overwrite_existing);
        });
    options.updates = 3;
    {
        host::Agent agent(options);
        Check(agent.RewardWeights()[0] == 4.0, "a resumed run keeps its weights");
        Loop loop(agent);
        loop.TurnUntil([&] { return !agent.Learning(); }, "the resumed run does not end");
    }
    std::string const state = runtime::VerifyPublication(project)->state;
    Check(state.find("\"curriculum\":\"stage 2\"") != std::string::npos
            && state.find("\"curriculum_paused_since\":2") != std::string::npos
            && state.find("\"environment\":\"door\"") != std::string::npos,
        "the progress of the curriculum is kept, paused");
}

/** @brief A run saved without its generation, as earlier versions did, resumes with the weights its journal had in force. */
void TestWeightsOfTheJournal()
{
    ProjectFolder const folder("ppokit-host-journal");
    schema::Project const project = folder.Project();
    host::AgentOptions options = folder.Options();
    options.updates = 2;
    {
        host::Agent agent(options);
        Loop loop(agent);
        loop.TurnUntil([&] { return !agent.Learning(); }, "the run does not end");
    }
    fs::remove(project.Checkpoints() / "generation.json");
    {
        std::ofstream journal(project.Journal(), std::ios::binary | std::ios::app);
        journal << R"({"event":"weights","from_update":3,"previous":[1.0,-1.0],"weights":[4.0,-1.0]})" << '\n'
                << R"({"event":"weights","from_update":4,"previous":[4.0,-1.0],"weights":[9.0,-1.0]})" << '\n';
    }
    options.updates = 3;
    host::Agent const agent(options);
    Check(agent.Updates() == 2 && agent.RewardWeights()[0] == 4.0 && agent.RewardWeights()[1] == -1.0,
        "the weights in force at the next update are those of the journal");
}

/**
 * @brief An eval that finishes a save interrupted by a kill holds the project for a moment: the agent waits for it, as
 *        ppokit-run does, and does not refuse to open.
 */
void TestWaitsForAnInterruptedSave()
{
    ProjectFolder const folder("ppokit-host-interrupted-save");
    schema::Project const project = folder.Project();
    fs::path const generation = project.Checkpoints() / "generation.json";
    fs::path const pending = project.Checkpoints() / ".publication-ready";
    host::AgentOptions options = folder.Options();
    options.updates = 1;
    {
        host::Agent agent(options);
        Loop loop(agent);
        loop.TurnUntil([&] { return !agent.Learning(); }, "the run does not end");
    }
    fs::create_directory(pending);
    fs::copy_file(project.LatestCheckpoint(), pending / "training");
    fs::copy_file(project.TrainingPolicy(), pending / "policy");
    fs::rename(generation, pending / "generation.json");
    auto held = std::make_unique<runtime::WriterLock>(std::vector<fs::path>{generation});
    std::thread eval([&held] {
        std::this_thread::sleep_for(300ms);
        held.reset();
    });
    std::string refusal;
    try
    {
        host::Agent const agent(options);
        Check(agent.Updates() == 1, "the agent resumes the save that was interrupted");
    }
    catch (std::exception const& error)
    {
        refusal = error.what();
    }
    eval.join();
    Check(refusal.empty(), ("the agent does not wait for the save: " + refusal).c_str());
    Check(!fs::exists(pending) && fs::exists(generation), "the interrupted save is finished");
}

/**
 * @brief A run that starts from nothing takes the whole former run to the archive, with what only ppokit-run adds to it:
 *        the opponents of a self-play, and the BEST that an early version named after its suite, without a manifest.
 */
void TestArchiveOfTheWholeRun()
{
    ProjectFolder const folder("ppokit-host-archive");
    schema::Project const project = folder.Project();
    fs::path const checkpoints = project.Checkpoints();
    fs::path const opponents = fs::path("opponents") / runtime::OpponentPoolMarker;
    fs::path const best = fs::path("best") / "validation_5_0123456789abcdef.ppokit";
    host::AgentOptions options = folder.Options();
    options.updates = 1;
    {
        host::Agent agent(options);
        Loop loop(agent);
        loop.TurnUntil([&] { return !agent.Learning(); }, "the run does not end");
    }
    for (char const* const name : {"opponents", "best"}) fs::create_directories(checkpoints / name);
    Write(checkpoints / opponents, std::string(runtime::MatchmakingSchema) + "\n");
    Write(checkpoints / best, "the BEST of update 5");
    Write(checkpoints / "best" / "notes.txt", "mine");
    fs::create_directory(project.Evaluations());
    Write(project.Evaluations() / "validation.json",
        R"({"schema": "ppokit.eval/1", "suite": "validation", "seeds": [7], "episodes": 1})");
    options.resume = false;
    {
        host::Agent const agent(options);
    }
    fs::path const archive = fs::directory_iterator(checkpoints / "archive")->path();
    Check(fs::exists(archive / opponents) && !fs::exists(checkpoints / "opponents"), "the opponents are archived with their run");
    Check(fs::exists(archive / best) && !fs::exists(checkpoints / best), "a BEST without a manifest is archived with its run");
    Check(fs::exists(checkpoints / "best" / "notes.txt"), "a file that is not of the run stays");

    // The agent plays no suite: one that cannot be read is no reason to refuse.
    Write(project.Evaluations() / "damaged.json", "{");
    host::Agent const agent(options);
    Check(agent.Learning(), "a damaged suite does not stop the program");
}

/** @brief Numbers as a French or German program writes them: a decimal comma, digits grouped by three. */
class CommaNumbers final : public std::numpunct<char>
{
protected:
    char do_decimal_point() const override { return ','; }
    char do_thousands_sep() const override { return '.'; }
    std::string do_grouping() const override { return "\3"; }
};

/** @brief The global locale of the program, until the end of the scope. */
class ProgramLocale final
{
public:
    ProgramLocale() : former_(std::locale::global(std::locale(std::locale::classic(), new CommaNumbers))) {}
    ~ProgramLocale() { std::locale::global(former_); }
    ProgramLocale(ProgramLocale const&) = delete;
    ProgramLocale& operator=(ProgramLocale const&) = delete;

private:
    std::locale former_;
};

/** @brief The bytes of an agent after its first line, which holds the date. */
std::string Payload(fs::path const& file)
{
    std::ifstream stream(file, std::ios::binary);
    std::string header;
    std::getline(stream, header);
    return {std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>()};
}

/** @brief A program with its own locale writes the same agent as any other, and reads those of any other. */
void TestLocaleOfTheProgram()
{
    // Running statistics and value normalization: every kind of section a checkpoint may hold.
    std::string const task = R"({"schema": "ppokit.task/1", "name": "side", "namespace": "side",
 "observation": {"game": {"fields": ["target"], "normalize": "running"}},
 "actions": {"move": {"head": "categorical", "names": ["key"], "categories": 2}},
 "rewards": {"Right": {"weight": 1.0}, "Wrong": {"weight": -1.0}}})";
    std::string const training = R"({"schema": "ppokit.train/1", "ppo": {"rollout_steps": 64, "minibatch": 32,
 "value_normalization": "running", "learning_rate_schedule": "kl_adaptive", "target_kl": 0.02}})";
    ProjectFolder const plain("ppokit-host-locale", Network(Dense, "categorical_head"), task, training);
    ProjectFolder const comma("ppokit-host-comma", Network(Dense, "categorical_head"), task, training);
    auto const learn = [](ProjectFolder const& folder, std::uint64_t updates) {
        host::AgentOptions options = folder.Options();
        options.updates = updates;
        host::Agent agent(options);
        Loop loop(agent);
        loop.TurnUntil([&] { return !agent.Learning(); }, "the run does not end");
        return agent.Updates();
    };
    auto const same = [&] {
        return Payload(plain.Project().LatestCheckpoint()) == Payload(comma.Project().LatestCheckpoint())
            && Payload(plain.Project().TrainingPolicy()) == Payload(comma.Project().TrainingPolicy());
    };
    learn(plain, 20);
    {
        ProgramLocale const locale;
        learn(comma, 20);
    }
    Check(same(), "the locale of the program changes the bytes of the agent");
    Check(learn(plain, 22) == 22, "the run resumes");
    {
        ProgramLocale const locale;
        Check(learn(comma, 22) == 22, "the run resumes under the locale of the program");
        host::AgentOptions options = comma.Options();
        options.learn = false;
        host::Agent player(options);
        float const observation = 1.F;
        float key = -1.F;
        player.Act(&observation, &key);
        Check(key == 0.F || key == 1.F, "the policy plays under the locale of the program");
    }
    Check(same(), "the locale of the program changes the resumed agent");
}

void TestBounds()
{
    ProjectFolder const folder("ppokit-host-bounds", Network(Dense, "gaussian_head"), ContinuousTask);
    host::Agent agent(folder.Options());
    float const observation = 0.5F;
    double const rewards[2] = {1.0, 0.0};
    bool reached = false;
    for (int turn = 0; turn < 200; ++turn)
    {
        float push = 0.F;
        agent.Act(&observation, &push);
        Check(std::fabs(push) <= 0.1F, "a clipped action is within its bounds");
        reached = reached || std::fabs(push) == 0.1F;
        agent.Learn(rewards, host::StepEnd::Running, &observation);
    }
    Check(reached, "the tried actions reach the bounds");
}

/** @brief SAC in a program: it receives commands between the bounds, learns, and plays what it learned. */
void TestSacCommands()
{
    std::string const task = R"({"schema": "ppokit.task/1", "name": "side", "namespace": "side",
 "observation": {"game": {"fields": ["target"]}},
 "actions": {"move": {"head": "gaussian", "names": ["push"], "map": "tanh", "bounds": [2, 6]}},
 "rewards": {"Right": {"weight": 1.0}, "Wrong": {"weight": -1.0}}})";
    std::string const network = R"({"schema": "ppokit.graph/2",
 "actor": {"nodes": {"in": {"type": "input", "from": "observation.game"}, "trunk": )" + Dense + R"(,
   "move": {"type": "gaussian_head", "log_std": "state", "log_std_min": -20, "log_std_max": 2}},
   "edges": [["in", "trunk"], ["trunk", "move"]]},
 "critic": {"nodes": {"in": {"type": "input", "from": "observation.game"}, "act": {"type": "input", "from": "action"},
   "all": {"type": "concat"}, "trunk": {"type": "mlp", "layers": 2, "width": 32, "activation": "relu"}, "value": {"type": "value"}},
   "edges": [["in", "all.in1"], ["act", "all.in2"], ["all", "trunk"], ["trunk", "value"]]}})";
    ProjectFolder const folder("ppokit-host-sac", network, task, R"({"schema": "ppokit.train/1", "algorithm": "sac", "probes": {"every": 5},
 "sac": {"rollout_steps": 32, "gradient_steps": 32, "minibatch": 32, "random_steps": 100, "learning_rate": 0.003,
   "critic_learning_rate": 0.003}})");
    host::AgentOptions options = folder.Options();
    options.updates = 40;
    // The command that pays is 5 for a target of 1, 3 for -1.
    auto const turn = [](host::Agent& agent, float target) {
        float push = 0.F;
        agent.Act(&target, &push);
        Check(push >= 2.F && push <= 6.F, "a command is within its bounds");
        double const rewards[2] = {0.0, std::pow(push - (4.0 + target), 2)};
        agent.Learn(rewards, host::StepEnd::Terminated, &target);
        return std::fabs(push - (4.0 + target));
    };
    {
        host::Agent agent(options);
        for (int step = 0; agent.Learning(); ++step) (void)turn(agent, step % 2 == 0 ? 1.F : -1.F);
    }
    runtime::RunLog const log = runtime::LoadRunLog(folder.Project().Journal());
    auto const& metrics = log.updates.back().ppo;
    auto const has = [&](char const* name) {
        return std::any_of(metrics.begin(), metrics.end(), [&](auto const& metric) { return metric.first == name; });
    };
    Check(has("temperature") && has("entropy") && has("actor_loss") && has("critic_loss") && has("action_value_mean"),
        "the journal names the metrics of SAC");
    options.learn = false;
    host::Agent player(options);
    Check(turn(player, 1.F) < 0.4 && turn(player, -1.F) < 0.4, "the saved policy plays the commands that pay");

    // A copy is made from recordings: a program that plays has nothing to teach it.
    ProjectFolder const copy("ppokit-host-imitation", network, task, R"({"schema": "ppokit.train/1", "algorithm": "imitation"})");
    try
    {
        host::Agent const agent(copy.Options());
        Check(false, "imitation is refused when the agent opens to learn");
    }
    catch (std::exception const& error)
    {
        Check(std::string(error.what()).find("ppokit-run train") != std::string::npos,
            (std::string("and the command that trains it is named: ") + error.what()).c_str());
    }
}

void TestMisuse()
{
    ProjectFolder const folder("ppokit-host-misuse");
    host::Agent agent(folder.Options());
    float const observation = 1.F;
    float const wrong = std::numeric_limits<float>::quiet_NaN();
    float key = 0.F;
    double const rewards[2] = {1.0, 0.0};
    double const broken[2] = {1.0, std::numeric_limits<double>::infinity()};
    CheckThrows<std::logic_error>([&] { agent.Learn(rewards, host::StepEnd::Running, &observation); }, "Act",
        "a step without action is learned");
    agent.Act(&observation, &key);
    CheckThrows<std::logic_error>([&] { agent.Act(&observation, &key); }, "Learn", "an action is lost");
    CheckThrows<std::invalid_argument>([&] { agent.Learn(broken, host::StepEnd::Running, &observation); }, "Wrong",
        "an infinite reward is learned");
    CheckThrows<std::invalid_argument>([&] { agent.Learn(rewards, host::StepEnd::Running, &wrong); }, "observation",
        "a broken observation is learned");
    agent.Learn(rewards, host::StepEnd::Running, &observation);

    ProjectFolder const several("ppokit-host-several", Network(Dense, "categorical_head"), Task,
        R"({"schema": "ppokit.train/1", "ppo": {"environments": 4}})");
    CheckThrows<std::invalid_argument>([&] { host::Agent refused(several.Options()); }, "environments",
        "several environments are accepted");
    ProjectFolder const potential("ppokit-host-potential", Network(Dense, "categorical_head"),
        R"({"schema": "ppokit.task/1", "name": "side", "namespace": "side",
 "observation": {"game": {"fields": ["target"]}},
 "actions": {"move": {"head": "categorical", "names": ["key"], "categories": 2}},
 "rewards": {"Near": {"weight": 1.0, "potential": true}}})");
    CheckThrows<std::invalid_argument>([&] { host::Agent refused(potential.Options()); }, "Near",
        "a potential is accepted");
    CheckThrows<std::exception>(
        [&] {
            ProjectFolder const empty("ppokit-host-empty");
            host::AgentOptions options = empty.Options();
            options.learn = false;
            host::Agent refused(options);
        },
        "no saved agent", "a player without policy starts");

    char const* const given[] = {"game", "--fast", "--control", "1/ab"};
    char const* const missing[] = {"game", "--control"};
    Check(host::ControlArgument(4, given) == "1/ab" && host::ControlArgument(2, given).empty(), "--control VALUE");
    CheckThrows<std::invalid_argument>([&] { host::ControlArgument(2, missing); }, "--control", "--control alone");
}

} // namespace

int main()
{
    try
    {
        TestLearnSaveResumePlay();
        TestSupervisor(Network(Dense, "categorical_head"));
        TestSupervisor(Network(Memory, "categorical_head"));
        TestStopWhilePaused();
        TestFinishInsideAStep();
        TestFailedUpdate();
        TestCurriculumIsKeptPaused();
        TestWeightsOfTheJournal();
        TestWaitsForAnInterruptedSave();
        TestArchiveOfTheWholeRun();
        TestLocaleOfTheProgram();
        TestBounds();
        TestSacCommands();
        TestMisuse();
        std::cout << "PPOKitHostAgentTests: OK\n";
        return 0;
    }
    catch (std::exception const& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
