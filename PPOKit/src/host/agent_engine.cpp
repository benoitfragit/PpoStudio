// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file agent_engine.cpp
 * @brief The run of ppokit-run for one agent, turned inside out: the program calls it, through agent.cpp.
 */
#include "ppokit/host/agent.hpp"

#define PPOKIT_HOST_BUILD 1
#include "agent_abi.h"

#include "ppokit/algorithms/registry.hpp"
#include "ppokit/eval/best_store.hpp"
#include "ppokit/graph/graph_learner.hpp"
#include "ppokit/ipc/control.hpp"
#include "ppokit/runtime/history.hpp"
#include "ppokit/runtime/publication.hpp"
#include "ppokit/runtime/reward_ledger.hpp"
#include "ppokit/runtime/run_log.hpp"
#include "ppokit/runtime/run_state.hpp"
#include "ppokit/runtime/writer_lock.hpp"
#include "ppokit/schema/action_commands.hpp"
#include "ppokit/schema/block_graph_schema.hpp"
#include "ppokit/schema/project.hpp"
#include "ppokit/schema/task_schema.hpp"
#include "ppokit/schema/train_schema.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <new>
#include <optional>
#include <stdexcept>
#include <utility>

namespace ppokit::host {
namespace {

namespace fs = std::filesystem;
using Learner = graph::GraphLearnerCore;
using algorithms::SingleAgentAlgorithm;
using Clock = std::chrono::steady_clock;

/** @brief State published with a run whose environment keeps its own (the reader of ppokit-run and the Studio). */
constexpr char NoEnvironmentState[] = R"({"environment":"","schema":"ppokit.run-training-state/1"})";

schema::Project OpenProject(fs::path const& folder)
{
    if (fs::exists(folder / "project.json"))
    {
        return schema::LoadProject(folder);
    }
    schema::Project project;
    project.root = folder;
    return project;
}

schema::TaskSchema LoadTask(schema::Project const& project)
{
    if (!project.compute.empty())
    {
        throw std::invalid_argument(project.Manifest().string()
            + ": \"compute\": ppokit::host::Agent receives the observation from the program, which has no signals to compute it from");
    }
    schema::TaskSchema task = schema::LoadTaskSchema(project.Task());
    if (task.maximumAgents > 1)
    {
        throw std::invalid_argument(project.Task().string() + ": ppokit::host::Agent drives one agent, not a team");
    }
    if (task.rewards.empty())
    {
        throw std::invalid_argument(project.Task().string() + ": ppokit::host::Agent needs at least one reward");
    }
    for (schema::RewardChannel const& reward : task.rewards)
    {
        if (reward.potential)
        {
            throw std::invalid_argument(project.Task().string() + ": reward \"" + reward.name
                + "\" is a potential, which only ppokit-run shapes");
        }
    }
    return task;
}

schema::TrainingPlan LoadPlan(schema::Project const& project)
{
    if (!fs::exists(project.Training()))
    {
        return {};
    }
    schema::TrainingPlan plan = schema::LoadTrainingPlan(project.Training());
    if (plan.Environments() != 1)
    {
        throw std::invalid_argument(project.Training().string()
            + ": the program steps one environment, \"environments\" must be 1");
    }
    return plan;
}

/** @brief The files whose writer lock says that a training runs in the project, as ppokit-run takes them. */
std::vector<fs::path> TrainingOutputs(schema::Project const& project)
{
    return {project.Checkpoints() / "generation.json", project.LatestCheckpoint(), project.TrainingPolicy(),
        project.Journal()};
}

/** @brief The files of a run, archived together when another one starts from nothing. */
std::vector<fs::path> RunFiles(schema::Project const& project)
{
    fs::path const checkpoints = project.Checkpoints();
    std::vector<fs::path> files{project.LatestCheckpoint(), project.TrainingPolicy(), project.Journal(),
        runtime::TrainingStateFolder(checkpoints), checkpoints / "generation.json",
        runtime::HistoryFolder(checkpoints), checkpoints / runtime::TimelineFolderName};
    std::vector<fs::path> const best = eval::BestRunFiles(checkpoints, {}, project.TrainingPolicy());
    files.insert(files.end(), best.begin(), best.end());
    if (!project.externalCurriculumProgress.empty())
    {
        files.push_back(project.root / project.externalCurriculumProgress);
    }
    return files;
}

/**
 * @brief The state of the resumed generation, for a run without curriculum.
 * @details The progress of a curriculum stays in it, marked as paused since `update`, as after
 *          `ppokit-run train --no-curriculum`: the updates learned here count for no stage.
 */
std::string StateToCarry(std::string const& state, std::uint64_t update)
{
    nlohmann::json envelope = nlohmann::json::parse(state, nullptr, false);
    if (!envelope.is_object() || !envelope.contains("curriculum") || envelope.contains("curriculum_paused_since"))
    {
        return state;
    }
    envelope["curriculum_paused_since"] = update;
    return envelope.dump();
}

/** @brief Weights of a checkpoint saved without its generation: those its journal had in force; empty when unknown. */
std::vector<double> WeightsOfJournal(fs::path const& journal, std::uint64_t updates, std::size_t channels)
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

double Seconds(Clock::duration duration)
{
    return std::chrono::duration<double>(duration).count();
}

/** @brief See ppokit::host::Agent. */
struct EngineAgent final
{
    explicit EngineAgent(AgentOptions const& given)
        : options(given), project(OpenProject(given.project)), task(LoadTask(project)),
          graphs(schema::LoadBlockGraph(project.Network(), task)), plan(LoadPlan(project)),
          identity(schema::ArtifactIdentityOf(task, graphs)), commands(task), ledger(DefaultWeights(task), 1)
    {
        observed.resize(task.observation.size);
        tried.resize(task.actionSize);
        if (!options.learn)
        {
            if (!fs::exists(project.Policy()))
            {
                throw std::runtime_error(
                    "no saved agent at " + project.Policy().string() + ": learn once first (AgentOptions::learn)");
            }
            policy.emplace(schema::BuildGraph(graphs.actor), schema::BuildGraph(graphs.critic),
                schema::MakePolicyLayout(graphs, task), core::InferenceSettings(plan.Settings()),
                task.observation.size, task.actionSize);
            policy->LoadPolicy(project.Policy(), identity);
            return;
        }
        if (plan.Imitates())
        {
            throw std::invalid_argument(project.Training().string() + ": \"algorithm\": \"imitation\" learns from recordings, "
                "not from what your program plays: train it with ppokit-run train, then open the agent without AgentOptions::learn");
        }
        learner = algorithms::MakeSingleAgent({task, graphs, plan, project.root});
        ledger.SetDiscount(plan.Settings().gamma);
        if (plan.probeEvery != 0)
        {
            actorProbes.emplace(learner->ActorProbes());
            std::optional<graph::GraphProbes> critic = learner->CriticProbes();
            if (critic) criticProbes.emplace(std::move(*critic));
        }
        OpenRun();
        if (!options.control.empty())
        {
            control = std::make_unique<ipc::Worker>(options.control, true);
        }
        learning = true;
        started = Clock::now();
        collectionStarted = started;
        if (AtLimit())
        {
            Finish();
        }
    }

    static std::vector<double> DefaultWeights(schema::TaskSchema const& task)
    {
        std::vector<double> weights;
        for (schema::RewardChannel const& reward : task.rewards)
        {
            weights.push_back(reward.weight);
        }
        return weights;
    }

    /** @brief Takes the checkpoints, resumes or archives the former run, and opens the journal. */
    void OpenRun()
    {
        fs::create_directories(project.Checkpoints());
        writer = std::make_unique<runtime::WriterLock>(TrainingOutputs(project));
        runtime::RecoverPublication(project);
        bool const saved = fs::is_regular_file(project.LatestCheckpoint());
        if (!saved && options.resume && fs::exists(project.Checkpoints() / "generation.json"))
        {
            throw std::runtime_error("published training checkpoint is missing: " + project.LatestCheckpoint().string());
        }
        bool const resumes = saved && options.resume;
        if (resumes)
        {
            std::optional<runtime::PublishedGeneration> const generation = runtime::VerifyPublication(project);
            learner->LoadTraining(project.LatestCheckpoint(), identity);
            if (generation)
            {
                if (generation->update != learner->Updates())
                {
                    throw std::runtime_error("learner update differs from publication");
                }
                state = StateToCarry(generation->state, learner->Updates());
            }
            std::vector<double> const weights = generation
                ? generation->rewardWeights
                : WeightsOfJournal(project.Journal(), learner->Updates(), ledger.Channels());
            if (weights.size() == ledger.Channels())
            {
                ledger.SetWeights(weights);
            }
            savedUpdate = learner->Updates();
        }
        runtime::RunHeader header;
        header.task = task.name;
        for (std::size_t channel = 0; channel < task.rewards.size(); ++channel)
        {
            header.channels.push_back(
                {task.rewards[channel].name, task.rewards[channel].label, ledger.Weights()[channel]});
        }
        header.settings = runtime::SettingsValues(plan);
        header.settings.emplace_back("checkpoint_every", static_cast<double>(options.saveEvery));
        if (resumes)
        {
            journal.emplace(runtime::RunLogWriter::Resume(project.Journal(), header, learner->Updates(), &ledger));
            try
            {
                runtime::DropHistoryAfter(project.Checkpoints(), learner->Updates());
            }
            catch (std::exception const&)
            {
                // Snapshots of updates this run no longer has, in a folder held elsewhere: the
                // history is a convenience, the training goes on without it.
            }
            return;
        }
        std::vector<fs::path> const files = RunFiles(project);
        std::optional<fs::path> const archive = runtime::ArchiveRun(project.Checkpoints(), files);
        try
        {
            journal.emplace(project.Journal(), header);
        }
        catch (...)
        {
            // A run that did not start leaves the project as it found it.
            if (archive)
            {
                runtime::RestoreArchivedRun(project.Checkpoints(), *archive, files);
            }
            throw;
        }
    }

    void Act(float const* observation, float* action)
    {
        if (!learning || paused)
        {
            if (policy) policy->Mean(observation, action);
            else learner->Best(observation, action);
            acted = Acted::Best;
        }
        else
        {
            if (acted == Acted::Tried)
            {
                throw std::logic_error("ppokit::host::Agent: Act needs the Learn of the previous action (end an "
                                       "episode the program gives up with StepEnd::Truncated)");
            }
            learner->Decide(observation, tried.data(), step.logProbability, step.value, 0);
            std::copy_n(observation, observed.size(), observed.begin());
            std::copy(tried.begin(), tried.end(), action);
            acted = Acted::Tried;
        }
        commands.Apply(action);
        for (schema::ActionGroup const& group : task.actions)
        {
            if (group.head != schema::ActionHead::Gaussian || group.mapping != schema::ActionMapping::Clip)
            {
                continue;
            }
            for (std::size_t component = group.offset; component < group.offset + group.Size(); ++component)
            {
                action[component] = std::clamp(action[component], static_cast<float>(group.lowerBound),
                    static_cast<float>(group.upperBound));
            }
        }
    }

    bool Learn(double const* rewards, StepEnd end, float const* nextObservation)
    {
        if (acted == Acted::Nothing)
        {
            throw std::logic_error("ppokit::host::Agent: Learn needs a previous Act");
        }
        if (acted == Acted::Best)
        {
            acted = Acted::Nothing;
            partialEpisode = !runtime::EndsEpisode(end);
            if (!partialEpisode)
            {
                if (policy) policy->StartEpisodes();
                else learner->StartEpisodes();
            }
            if (learning)
            {
                Obey();
            }
            return false;
        }
        double reward = 0.0;
        for (std::size_t channel = 0; channel < ledger.Channels(); ++channel)
        {
            if (!std::isfinite(rewards[channel]))
            {
                throw std::invalid_argument(
                    "ppokit::host::Agent: reward \"" + task.rewards[channel].name + "\" is not finite");
            }
            reward += ledger.Weights()[channel] * rewards[channel];
        }
        // Refused before anything is recorded: the caller may correct the step.
        if (!std::all_of(nextObservation, nextObservation + task.observation.size,
                [](float value) { return std::isfinite(value); }))
        {
            throw std::invalid_argument("ppokit::host::Agent: the next observation is not finite");
        }
        // The steps played while the learning is held are not recorded: the trajectory is cut
        // here, as by a time limit, instead of being joined to a step it does not precede.
        ipc::Directive const order = control ? control->Poll() : ipc::Directive::Run;
        if (AtLimit())
        {
            // The save of the last update failed: it is tried again, nothing more is learned.
            acted = Acted::Nothing;
            Finish();
            return false;
        }
        bool const cut = order != ipc::Directive::Run && !runtime::EndsEpisode(end);
        step.observation = observed.data();
        step.action = tried.data();
        step.reward = reward;
        step.end = cut ? StepEnd::Truncated : end;
        step.nextValue = end == StepEnd::Terminated ? 0.0 : learner->Value(nextObservation, 0);
        learner->Append(step, 0);
        acted = Acted::Nothing;
        ledger.Record(0, rewards);
        if (cut || (partialEpisode && runtime::EndsEpisode(end)))
        {
            // An episode of which a part was not recorded has no return.
            ledger.AbandonEpisode(0);
            partialEpisode = false;
        }
        else if (runtime::EndsEpisode(end))
        {
            ledger.EndEpisode(0);
        }
        bool const updated = learner->Full();
        if (updated)
        {
            Update();
        }
        if (learning)
        {
            ChangeWeights();
            Follow(order);
        }
        return updated;
    }

    /** @brief While the learning is held: takes what the Studio asks now. */
    void Obey()
    {
        if (control)
        {
            ChangeWeights();
            Follow(control->Poll());
        }
    }

    void Follow(ipc::Directive order)
    {
        if (order == ipc::Directive::Stop)
        {
            Finish();
            return;
        }
        bool const holds = order == ipc::Directive::Pause;
        if (holds != paused)
        {
            paused = holds;
            // The memory of the networks belongs to the trajectory that was cut.
            learner->StartEpisodes();
        }
    }

    void Update()
    {
        auto const begun = Clock::now();
        std::uint64_t const next = learner->Updates() + 1;
        bool const probed = schema::ProbesDue(plan.probeEvery, next);
        learner->SetProbes(probed ? &*actorProbes : nullptr, probed && criticProbes ? &*criticProbes : nullptr);
        core::UpdateStatistics statistics;
        try
        {
            statistics = learner->Update();
        }
        catch (std::exception const& error)
        {
            GiveUp(error.what());
        }
        auto const ended = Clock::now();
        runtime::UpdateRecord record;
        record.update = learner->Updates();
        record.elapsedSeconds = Seconds(ended - started);
        record.ppo = runtime::UpdateMetrics(plan, statistics);
        record.rewards = ledger.Summarize();
        double const total = Seconds(ended - collectionStarted);
        record.timing = {{"collection_seconds", Seconds(begun - collectionStarted)},
            {"update_seconds", Seconds(ended - begun)},
            {"environment_steps_per_second",
                total > 0.0 ? static_cast<double>(learner->StepsPerUpdate()) / total : 0.0}};
        journal->WriteUpdate(record);
        if (probed)
        {
            journal->WriteProbes({record.update, "actor", actorProbes->Summary()});
            if (criticProbes) journal->WriteProbes({record.update, "critic", criticProbes->Summary()});
        }
        collectionStarted = Clock::now();
        if (AtLimit())
        {
            Finish();
        }
        else if (options.saveEvery != 0 && learner->Updates() % options.saveEvery == 0)
        {
            Save();
        }
    }

    /**
     * @brief The weights the Studio asked for, from the next step on.
     * @details Not only at an update: a program in real time may take longer to fill a rollout
     *          than the Studio waits for its answer. A step keeps the reward it was given.
     */
    void ChangeWeights()
    {
        std::optional<runtime::WeightRequest> const request =
            control ? control->TakeWeights() : std::optional<runtime::WeightRequest>{};
        if (!request)
        {
            return;
        }
        std::vector<double> const previous = ledger.Weights();
        std::vector<double> weights = previous;
        for (auto const& [channel, weight] : request->weights)
        {
            if (channel >= weights.size() || !std::isfinite(weight))
            {
                control->Answer({request->id, false, "Refused: unknown channel or non-finite weight"});
                return;
            }
            weights[channel] = weight;
        }
        std::uint64_t const from = learner->Updates() + 1;
        ledger.SetWeights(weights);
        journal->WriteWeights({from, previous, weights});
        weightsChanged = true;
        control->Answer({request->id, true, "Applied from update " + std::to_string(from)});
    }

    bool AtLimit() const noexcept { return options.updates != 0 && learner->Updates() >= options.updates; }

    void Save()
    {
        if (!learning)
        {
            return;
        }
        // Between two updates the networks are those of the last one: the same agent is not written twice.
        if (savedUpdate == learner->Updates() && !weightsChanged)
        {
            return;
        }
        runtime::PublishGeneration(project, learner->Updates(), state, ledger.Weights(),
            [this](fs::path const& training, fs::path const& policy) {
                learner->SaveTraining(training, identity);
                learner->SavePolicy(policy, identity);
            });
        savedUpdate = learner->Updates();
        weightsChanged = false;
    }

    void Finish()
    {
        if (!learning)
        {
            return;
        }
        if (control)
        {
            control->Saving();
        }
        Save();
        Close();
        if (control)
        {
            control->Finish();
        }
    }

    /** @brief An update that failed was undone: the agent of the last good one is kept, and the learning ends. */
    [[noreturn]] void GiveUp(std::string reason)
    {
        try
        {
            Save();
        }
        catch (std::exception const& error)
        {
            reason += "; the last good agent could not be saved: ";
            reason += error.what();
        }
        if (control)
        {
            control->Fail(reason);
        }
        Close();
        control.reset();
        throw std::runtime_error(reason);
    }

    /** @brief The learning is over: the program goes on alone and another training may take the project. */
    void Close()
    {
        learning = false;
        paused = false;
        if (acted == Acted::Tried)
        {
            // Ended between an Act and its Learn: that Learn is still welcome, and ignored.
            acted = Acted::Best;
        }
        learner->StartEpisodes();
        writer.reset();
    }

    enum class Acted
    {
        Nothing,
        /** @brief An action tried to learn from: the step after it is recorded. */
        Tried,
        /** @brief The best action, while the learning is held or over. */
        Best,
    };

    AgentOptions options;
    schema::Project project;
    schema::TaskSchema task;
    schema::BlockGraphSchema graphs;
    schema::TrainingPlan plan;
    artifacts::ArtifactIdentity identity;
    schema::ActionCommands commands;
    /** @brief One of the two: what learns (AgentOptions::learn), or the saved agent that plays. */
    std::unique_ptr<SingleAgentAlgorithm> learner;
    std::optional<Learner> policy;
    runtime::RewardLedger ledger;
    /** @brief The step in progress: what the agent saw, what it tried, and what came of it. */
    std::vector<float> observed;
    std::vector<float> tried;
    algorithms::AlgorithmStep step;
    std::optional<graph::GraphProbes> actorProbes;
    std::optional<graph::GraphProbes> criticProbes;
    std::unique_ptr<runtime::WriterLock> writer;
    std::optional<runtime::RunLogWriter> journal;
    std::unique_ptr<ipc::Worker> control;
    /** @brief State published with the generations: the one of a resumed run is carried unchanged. */
    std::string state = NoEnvironmentState;
    std::optional<std::uint64_t> savedUpdate;
    bool weightsChanged = false;
    bool learning = false;
    bool paused = false;
    /** @brief The running episode began while the learning was held: its return would be wrong. */
    bool partialEpisode = false;
    Acted acted = Acted::Nothing;
    Clock::time_point started;
    Clock::time_point collectionStarted;
};

thread_local std::string lastError;

/** @brief Runs a call of the program and turns what it throws into a status. */
template <typename Call>
int Guarded(Call const& call) noexcept
{
    auto const failed = [](int status, char const* message) noexcept {
        try
        {
            lastError = message;
        }
        catch (...)
        {
            return static_cast<int>(PPOKIT_HOST_NO_MEMORY);
        }
        return status;
    };
    try
    {
        call();
        return PPOKIT_HOST_OK;
    }
    catch (std::bad_alloc const&)
    {
        return PPOKIT_HOST_NO_MEMORY;
    }
    catch (std::invalid_argument const& error)
    {
        return failed(PPOKIT_HOST_INVALID_ARGUMENT, error.what());
    }
    catch (std::logic_error const& error)
    {
        return failed(PPOKIT_HOST_LOGIC_ERROR, error.what());
    }
    catch (std::exception const& error)
    {
        return failed(PPOKIT_HOST_RUNTIME_ERROR, error.what());
    }
    catch (...)
    {
        return failed(PPOKIT_HOST_RUNTIME_ERROR, "ppokit::host::Agent: unknown error");
    }
}

} // namespace
} // namespace ppokit::host

struct PpokitHostAgent final
{
    ppokit::host::EngineAgent engine;
};

extern "C" {

PPOKIT_HOST_FUNCTION int ppokit_host_open(PpokitHostOptions const* options, PpokitHostAgent** agent, PpokitHostSizes* sizes)
{
    return ppokit::host::Guarded([&] {
        ppokit::host::AgentOptions given;
        given.project = std::filesystem::u8path(options->project);
        given.control = options->control;
        given.updates = options->updates;
        given.saveEvery = options->saveEvery;
        given.learn = options->learn != 0;
        given.resume = options->resume != 0;
        *agent = new PpokitHostAgent{ppokit::host::EngineAgent(given)};
        ppokit::host::EngineAgent const& engine = (*agent)->engine;
        *sizes = {engine.task.observation.size, engine.task.actionSize, engine.ledger.Channels()};
    });
}

PPOKIT_HOST_FUNCTION void ppokit_host_close(PpokitHostAgent* agent) { delete agent; }

PPOKIT_HOST_FUNCTION int ppokit_host_act(PpokitHostAgent* agent, float const* observation, float* action)
{
    return ppokit::host::Guarded([&] { agent->engine.Act(observation, action); });
}

PPOKIT_HOST_FUNCTION int ppokit_host_learn(PpokitHostAgent* agent, double const* rewards, int32_t end,
    float const* nextObservation, int32_t* updated)
{
    return ppokit::host::Guarded([&] {
        *updated = agent->engine.Learn(rewards, static_cast<ppokit::host::StepEnd>(end), nextObservation) ? 1 : 0;
    });
}

PPOKIT_HOST_FUNCTION int ppokit_host_save(PpokitHostAgent* agent)
{
    return ppokit::host::Guarded([&] { agent->engine.Save(); });
}

PPOKIT_HOST_FUNCTION int ppokit_host_finish(PpokitHostAgent* agent)
{
    return ppokit::host::Guarded([&] { agent->engine.Finish(); });
}

PPOKIT_HOST_FUNCTION int ppokit_host_learning(PpokitHostAgent const* agent) { return agent->engine.learning ? 1 : 0; }

PPOKIT_HOST_FUNCTION int ppokit_host_paused(PpokitHostAgent const* agent) { return agent->engine.paused ? 1 : 0; }

PPOKIT_HOST_FUNCTION uint64_t ppokit_host_updates(PpokitHostAgent const* agent) { return agent->engine.learner ? agent->engine.learner->Updates() : agent->engine.policy->Updates(); }

PPOKIT_HOST_FUNCTION void ppokit_host_weights(PpokitHostAgent const* agent, double* weights)
{
    std::vector<double> const& inForce = agent->engine.ledger.Weights();
    std::copy(inForce.begin(), inForce.end(), weights);
}

PPOKIT_HOST_FUNCTION char const* ppokit_host_error(void) { return ppokit::host::lastError.c_str(); }

} // extern "C"
