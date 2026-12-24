// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file agent.cpp
 * @brief The run of ppokit-run for one agent, turned inside out: the program calls it.
 */
#include "ppokit/host/agent.hpp"

#include "ppokit/graph/graph_learner.hpp"
#include "ppokit/ipc/control.hpp"
#include "ppokit/runtime/history.hpp"
#include "ppokit/runtime/publication.hpp"
#include "ppokit/runtime/reward_ledger.hpp"
#include "ppokit/runtime/run_log.hpp"
#include "ppokit/runtime/run_state.hpp"
#include "ppokit/runtime/writer_lock.hpp"
#include "ppokit/schema/block_graph_schema.hpp"
#include "ppokit/schema/project.hpp"
#include "ppokit/schema/task_schema.hpp"
#include "ppokit/schema/train_schema.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <utility>

namespace ppokit::host {
namespace {

namespace fs = std::filesystem;
using Learner = graph::GraphLearnerCore;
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
    if (plan.ppo.Environments() != 1)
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
    return {project.LatestCheckpoint(), project.TrainingPolicy(), project.Journal(),
        runtime::TrainingStateFolder(checkpoints), checkpoints / "generation.json",
        runtime::HistoryFolder(checkpoints), checkpoints / runtime::TimelineFolderName, checkpoints / "best"};
}

double Seconds(Clock::duration duration)
{
    return std::chrono::duration<double>(duration).count();
}

} // namespace

std::string ControlArgument(int argc, char const* const* argv)
{
    for (int index = 1; index < argc; ++index)
    {
        if (std::strcmp(argv[index], "--control") != 0)
        {
            continue;
        }
        if (index + 1 == argc)
        {
            throw std::invalid_argument("--control needs the address the Studio gives");
        }
        return argv[index + 1];
    }
    return {};
}

struct Agent::Impl final
{
    explicit Impl(AgentOptions const& given)
        : options(given), project(OpenProject(given.project)), task(LoadTask(project)),
          graphs(schema::LoadBlockGraph(project.Network(), task)), plan(LoadPlan(project)),
          settings(given.learn ? plan.ppo.Settings() : core::InferenceSettings(plan.ppo.Settings())),
          identity(schema::ArtifactIdentityOf(task, graphs)),
          learner(schema::BuildGraph(graphs.actor), schema::BuildGraph(graphs.critic),
              schema::MakePolicyLayout(graphs, task), settings, task.observation.size, task.actionSize),
          ledger(DefaultWeights(task), 1)
    {
        learner.SetSequenceLength(plan.ppo.SequenceLength());
        row.observation.resize(task.observation.size);
        row.action.resize(task.actionSize);
        if (!options.learn)
        {
            learner.LoadPolicy(project.Policy(), identity);
            return;
        }
        ledger.SetDiscount(settings.gamma);
        learner.ReserveRollout(plan.ppo.RolloutSteps());
        rollout.emplace(plan.ppo.RolloutSteps(), task.observation.size, task.actionSize);
        if (plan.probeEvery != 0)
        {
            actorProbes.emplace(learner.ActorProbes());
            criticProbes.emplace(learner.CriticProbes());
        }
        OpenRun();
        if (!options.control.empty())
        {
            control = std::make_unique<ipc::Worker>(options.control, true);
        }
        learning = true;
        started = Clock::now();
        collectionStarted = started;
        EndAtLimit();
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
            learner.LoadTraining(project.LatestCheckpoint(), identity);
            if (generation)
            {
                if (generation->update != learner.Updates())
                {
                    throw std::runtime_error("learner update differs from publication");
                }
                if (generation->rewardWeights.size() == ledger.Channels())
                {
                    ledger.SetWeights(generation->rewardWeights);
                }
                state = generation->state;
            }
            savedUpdate = learner.Updates();
        }
        runtime::RunHeader header;
        header.task = task.name;
        for (std::size_t channel = 0; channel < task.rewards.size(); ++channel)
        {
            header.channels.push_back(
                {task.rewards[channel].name, task.rewards[channel].label, ledger.Weights()[channel]});
        }
        header.settings = runtime::PpoSettingsValues(settings);
        header.settings.emplace_back("checkpoint_every", static_cast<double>(options.saveEvery));
        if (resumes)
        {
            journal.emplace(runtime::RunLogWriter::Resume(project.Journal(), header, learner.Updates(), &ledger));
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
            learner.Mean(observation, action);
            acted = Acted::Best;
        }
        else
        {
            if (acted == Acted::Tried)
            {
                throw std::logic_error("ppokit::host::Agent: Act needs the Learn of the previous action (end an "
                                       "episode the program gives up with StepEnd::Truncated)");
            }
            learner.Decide(observation, row.action.data(), row.logProbability, row.value);
            std::copy_n(observation, row.observation.size(), row.observation.begin());
            std::copy(row.action.begin(), row.action.end(), action);
            acted = Acted::Tried;
        }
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
            if (runtime::EndsEpisode(end))
            {
                learner.StartEpisodes();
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
        bool const cut = order != ipc::Directive::Run && !runtime::EndsEpisode(end);
        row.reward = reward;
        row.end = cut ? StepEnd::Truncated : end;
        row.nextValue = end == StepEnd::Terminated ? 0.0 : learner.Value(nextObservation);
        rollout->Append(row);
        if (learner.Recurrent())
        {
            learner.RecordStep(rollout->Size() - 1, 0, row.end);
        }
        acted = Acted::Nothing;
        ledger.Record(0, rewards);
        if (cut)
        {
            ledger.AbandonEpisode(0);
        }
        else if (runtime::EndsEpisode(end))
        {
            ledger.EndEpisode(0);
        }
        bool const updated = rollout->Full();
        if (updated)
        {
            Update();
        }
        if (learning)
        {
            Follow(order);
        }
        return updated;
    }

    /** @brief While the learning is held: takes what the Studio asks now. */
    void Obey()
    {
        if (control)
        {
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
            learner.StartEpisodes();
        }
    }

    void Update()
    {
        auto const begun = Clock::now();
        std::uint64_t const next = learner.Updates() + 1;
        bool const probed = schema::ProbesDue(plan.probeEvery, next);
        learner.SetProbes(probed ? &*actorProbes : nullptr, probed ? &*criticProbes : nullptr);
        core::UpdateStatistics statistics;
        try
        {
            statistics = learner.Update(*rollout);
        }
        catch (std::exception const& error)
        {
            GiveUp(error.what());
            throw;
        }
        rollout->Clear();
        auto const ended = Clock::now();
        runtime::UpdateRecord record;
        record.update = learner.Updates();
        record.elapsedSeconds = Seconds(ended - started);
        record.ppo = runtime::PpoMetrics(statistics);
        record.rewards = ledger.Summarize();
        double const total = Seconds(ended - collectionStarted);
        record.timing = {{"collection_seconds", Seconds(begun - collectionStarted)},
            {"update_seconds", Seconds(ended - begun)},
            {"environment_steps_per_second",
                total > 0.0 ? static_cast<double>(rollout->Capacity()) / total : 0.0}};
        journal->WriteUpdate(record);
        if (probed)
        {
            journal->WriteProbes({record.update, "actor", actorProbes->Summary()});
            journal->WriteProbes({record.update, "critic", criticProbes->Summary()});
        }
        ChangeWeights();
        collectionStarted = Clock::now();
        if (options.saveEvery != 0 && learner.Updates() % options.saveEvery == 0)
        {
            Save();
        }
        EndAtLimit();
    }

    /** @brief The weights the Studio asked for, from the next rollout on. */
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
        std::uint64_t const from = learner.Updates() + 1;
        ledger.SetWeights(weights);
        journal->WriteWeights({from, previous, weights});
        weightsChanged = true;
        control->Answer({request->id, true, "Applied from update " + std::to_string(from)});
    }

    void EndAtLimit()
    {
        if (options.updates != 0 && learner.Updates() >= options.updates)
        {
            Finish();
        }
    }

    void Save()
    {
        if (!learning)
        {
            return;
        }
        // Between two updates the networks are those of the last one: the same agent is not written twice.
        if (savedUpdate == learner.Updates() && !weightsChanged)
        {
            return;
        }
        runtime::PublishGeneration(project, learner.Updates(), state, ledger.Weights(),
            [this](fs::path const& training, fs::path const& policy) {
                learner.SaveTraining(training, identity);
                learner.SavePolicy(policy, identity);
            });
        savedUpdate = learner.Updates();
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

    /** @brief An update that failed was undone: the agent of the last good one is kept. */
    void GiveUp(std::string const& reason)
    {
        if (control)
        {
            control->Fail(reason);
        }
        try
        {
            Save();
        }
        catch (std::exception const&)
        {
            // The reason the learning ends is the failed update, thrown by the caller.
        }
        Close();
        control.reset();
    }

    /** @brief The learning is over: the program goes on alone and another training may take the project. */
    void Close()
    {
        learning = false;
        paused = false;
        acted = Acted::Nothing;
        learner.StartEpisodes();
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
    core::PpoSettings settings;
    artifacts::ArtifactIdentity identity;
    Learner learner;
    runtime::RewardLedger ledger;
    std::optional<runtime::DynamicRolloutBuffer> rollout;
    runtime::DynamicTransition row;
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
    Acted acted = Acted::Nothing;
    Clock::time_point started;
    Clock::time_point collectionStarted;
};

Agent::Agent(AgentOptions const& options) : impl_(std::make_unique<Impl>(options)) {}
Agent::~Agent() = default;

std::size_t Agent::ObservationSize() const noexcept { return impl_->task.observation.size; }
std::size_t Agent::ActionSize() const noexcept { return impl_->task.actionSize; }
std::size_t Agent::RewardCount() const noexcept { return impl_->ledger.Channels(); }
void Agent::Act(float const* observation, float* action) { impl_->Act(observation, action); }
bool Agent::Learn(double const* rewards, StepEnd end, float const* nextObservation)
{
    return impl_->Learn(rewards, end, nextObservation);
}
bool Agent::Learning() const noexcept { return impl_->learning; }
bool Agent::Paused() const noexcept { return impl_->paused; }
std::uint64_t Agent::Updates() const noexcept { return impl_->learner.Updates(); }
std::vector<double> const& Agent::RewardWeights() const noexcept { return impl_->ledger.Weights(); }
void Agent::Save() { impl_->Save(); }
void Agent::Finish() { impl_->Finish(); }

} // namespace ppokit::host
