// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Times the collection, the updates and the decisions of a project, by one computer or by several.
 */
#include "bench_command.hpp"

#include "actors.hpp"
#include "bench_project.hpp"
#include "collection.hpp"
#include "collection_training.hpp"
#include "json_files.hpp"
#include "measured_training.hpp"
#include "play_control.hpp"
#include "ppokit_run_tools.hpp"
#include "step_signals.hpp"
#include "stop_request.hpp"
#include "trainee.hpp"
#include "training_checks.hpp"
#include "training_environments.hpp"
#include "training_messages.hpp"
#include "ppokit/environment/environment_library.hpp"
#include "ppokit/network/network_library.hpp"
#include "ppokit/runtime/observers.hpp"
#include "ppokit/schema/project.hpp"
#include "ppokit/schema/task_schema.hpp"
#include "ppokit/schema/train_schema.hpp"

#if PPOSTUDIO_DISTRIBUTED
#include "computers_measure.hpp"
#endif

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <memory>
#include <optional>
#include <ratio>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace ppokit::tools {

namespace fs = std::filesystem;

namespace {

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
 * @brief Gives the slots without an agent the observation of the first agent present: the measure makes any number of
 *        agents decide, and nothing says what the slot of an absent one holds (a dynamic range refuses it).
 * @return False when nobody is present.
 */
bool EveryAgentPresent(BenchState& state)
{
    std::size_t const agents = state.available.size();
    if (agents <= 1) return true;
    auto const present = static_cast<std::size_t>(
        std::find_if(state.available.begin(), state.available.end(), [](std::uint8_t one) { return one != 0; })
        - state.available.begin());
    if (present == agents) return false;
    std::size_t const size = state.observation.size() / agents;
    for (std::size_t agent = 0; agent < agents; ++agent)
    {
        if (state.available[agent] == 0)
            std::copy_n(state.observation.data() + present * size, size, state.observation.data() + agent * size);
    }
    return true;
}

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
            BenchState state{signals.current, signals.currentAvailable};
            if (EveryAgentPresent(state)) states_.push_back(std::move(state));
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

} // namespace

#if PPOSTUDIO_DISTRIBUTED
int BenchShared(RunSetup const& setup, Options const& options)
{
    if (std::string const reason = WhyNotShared(setup); !reason.empty()) throw UsageError("--computers: " + reason + ".");
    std::unique_ptr<Trainee> const trainee = MeasuredTrainee(setup, options);
    tools::BenchComputers({setup, *trainee, BenchSeed(setup), FirstStage(setup, options), CollectionThreads(setup, options)},
        options.updates.value_or(DefaultBenchUpdates), options.json,
        {[](std::string const& line) { std::cout << line << std::endl; }, &tools::StopSignals::Requested});
    return 0;
}
#endif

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

} // namespace ppokit::tools
