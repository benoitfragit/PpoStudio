// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file tests/network_library_tests.cpp
 * @brief The network DLL of the reach project (ppokit_add_network_library): its C API gives
 *        exactly what the in-process graph learner gives — same decisions, same updates, same
 *        policy after a save — and reports its errors in words.
 *
 * Deciding at once: a learner that decides and values for all its environments in one call
 * (DecideAll, ValueAll) writes the actions, log-probabilities and values of the calls in turn,
 * byte for byte, and trains to the same checkpoint: dense networks, more environments than a
 * batch holds, a convolution, networks with a memory.
 */
#include "task.hpp"

#include "ppokit/network/network_library.hpp"
#include "ppokit/component/native_module.hpp"
#include "ppokit/graph/graph_learner.hpp"
#include "ppokit/runtime/collector.hpp"
#include "ppokit/schema/block_graph_schema.hpp"
#include "ppokit/schema/task_schema.hpp"
#include "ppokit/schema/train_schema.hpp"

#include <cstdlib>
#include <vector>
#include <utility>
#include <random>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <iterator>
#include <memory>
#include <string>

namespace {

using namespace ppokit;
using reach_example::ActionSize;
using reach_example::ObservationSize;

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

/** @brief Task, networks and PPO parameters of a project, read as its network DLL reads them. */
struct Setup final
{
    schema::TaskSchema task;
    schema::BlockGraphSchema graphs;
    core::PpoParameterValues ppo;
};

Setup ReadSetup(std::filesystem::path const& project)
{
    Setup setup;
    setup.task = schema::LoadTaskSchema(project / "task.json");
    setup.graphs = schema::LoadBlockGraph(project / "network.json", setup.task);
    setup.ppo = schema::LoadTrainingPlan(project / "training.json").ppo;
    return setup;
}

/** @brief The in-process learner the DLL must match, with the same seed. */
graph::GraphLearner<ObservationSize, ActionSize> InProcess(Setup setup, std::uint64_t seed)
{
    setup.ppo.Set(core::PpoParameter::Seed, static_cast<double>(seed));
    return graph::GraphLearner<ObservationSize, ActionSize>(schema::BuildGraph(setup.graphs.actor),
        schema::BuildGraph(setup.graphs.critic), schema::MakePolicyLayout(setup.graphs, setup.task),
        setup.ppo.Settings());
}

/**
 * @brief Collects one rollout of the reach task through the DLL, exactly as the in-process
 *        collector does (decide, step, critic value of the next observation unless terminated).
 */
/**
 * @brief A copy of the reach project in `folder` whose actor keeps a memory: a gru block
 *        between its trunk and its head.
 * @return The folder of the copy.
 */
std::filesystem::path CopyWithActorMemory(std::filesystem::path const& project, std::filesystem::path const& folder)
{
    std::filesystem::copy(project, folder, std::filesystem::copy_options::recursive);
    std::ifstream input(folder / "network.json");
    std::string network((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
    input.close();
    std::string const head = R"("policy":   { "type": "gaussian_head" })";
    std::string const edge = R"(["trunk", "policy"])";
    network.replace(network.find(head), head.size(), R"("memory": { "type": "gru", "width": 8 }, )" + head);
    network.replace(network.find(edge), edge.size(), R"(["trunk", "memory"], ["memory", "policy"])");
    std::ofstream(folder / "network.json") << network;
    return folder;
}

void CollectThroughDll(network::Learner& learner, reach_example::ReachTask& task)
{
    auto observation = task.Reset();
    while (!learner.Full())
    {
        std::array<float, ActionSize> action{};
        double logProbability = 0.0;
        double value = 0.0;
        learner.Decide(observation.data(), action.data(), logProbability, value);
        std::array<float, ObservationSize> next{};
        auto const outcome = task.Step(action, next);
        PpokitTransition transition{};
        transition.observation = observation.data();
        transition.action = action.data();
        transition.logProbability = logProbability;
        transition.value = value;
        transition.reward = outcome.reward;
        transition.end = static_cast<std::uint32_t>(outcome.end);
        if (outcome.end != runtime::StepEnd::Terminated)
        {
            transition.nextValue = learner.Value(next.data());
        }
        learner.Append(transition);
        observation = runtime::EndsEpisode(outcome.end) ? task.Reset() : next;
    }
}

/** @brief Bytes of a file after its first line (an artifact's header holds its creation time). */
std::string BodyOf(std::filesystem::path const& path)
{
    std::ifstream input(path, std::ios::binary);
    std::string header;
    std::getline(input, header);
    return {std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
}

/**
 * @brief Two learners of `project` with the same seed collect the same steps, one deciding and
 *        valuing environment after environment, the other for all of them at once, and update
 *        twice.
 * @details Synthetic steps: an environment continues on a new observation, which is valued
 * as the next value and again at the next decision (the value the learner keeps), or ends
 * (terminated: no next value; truncated) and starts again from another observation.
 * @return Whether every action, log-probability and value, both updates' statistics and the
 *         final training state and policy were the same bytes.
 */
bool AtOnceIsInTurn(std::shared_ptr<network::NetworkLibrary const> const& library,
    std::filesystem::path const& project, std::filesystem::path const& folder)
{
    network::Learner inTurn(library, project, 0);
    network::Learner atOnce(library, project, 0);
    std::size_t const environments = inTurn.Environments();
    std::mt19937 rng(97);
    std::uniform_real_distribution<float> uniform(-1.F, 1.F);
    auto const draw = [&] {
        std::vector<float> observation(ObservationSize);
        for (float& value : observation) value = uniform(rng);
        return observation;
    };
    std::vector<std::vector<float>> current(environments);
    for (auto& observation : current) observation = draw();
    std::vector<std::vector<float>> next(environments);
    std::vector<std::vector<float>> actions(environments, std::vector<float>(ActionSize));
    std::vector<std::vector<float>> actionsAtOnce = actions;
    std::vector<double> logProbabilities(environments), values(environments), nextValues(environments);
    std::vector<double> logProbabilitiesAtOnce(environments), valuesAtOnce(environments), nextValuesAtOnce(environments);
    std::vector<float const*> observationRows(environments);
    std::vector<float*> actionRows(environments);
    std::vector<std::uint32_t> valued(environments);
    bool same = true;
    for (int update = 0; update < 2; ++update)
    {
        while (!inTurn.Full())
        {
            for (std::size_t environment = 0; environment < environments; ++environment)
            {
                inTurn.Decide(current[environment].data(), actions[environment].data(), logProbabilities[environment],
                    values[environment], static_cast<std::uint32_t>(environment));
                observationRows[environment] = current[environment].data();
                actionRows[environment] = actionsAtOnce[environment].data();
            }
            atOnce.DecideAll(observationRows.data(), actionRows.data(), logProbabilitiesAtOnce.data(), valuesAtOnce.data());
            same = same && actions == actionsAtOnce
                && std::memcmp(logProbabilities.data(), logProbabilitiesAtOnce.data(), environments * sizeof(double)) == 0
                && std::memcmp(values.data(), valuesAtOnce.data(), environments * sizeof(double)) == 0;
            std::vector<std::uint32_t> ends(environments);
            std::size_t bootstrapped = 0;
            for (std::size_t environment = 0; environment < environments; ++environment)
            {
                unsigned const chance = rng() % 16;
                ends[environment] = chance == 0 ? PPOKIT_STEP_TERMINATED : chance == 1 ? PPOKIT_STEP_TRUNCATED : PPOKIT_STEP_RUNNING;
                next[environment] = draw();
                if (ends[environment] != PPOKIT_STEP_TERMINATED)
                {
                    valued[bootstrapped] = static_cast<std::uint32_t>(environment);
                    observationRows[bootstrapped] = next[environment].data();
                    ++bootstrapped;
                }
            }
            atOnce.ValueAll(valued.data(), observationRows.data(), nextValuesAtOnce.data(), bootstrapped);
            bootstrapped = 0;
            for (std::size_t environment = 0; environment < environments; ++environment)
            {
                PpokitTransition transition{};
                transition.observation = current[environment].data();
                transition.action = actions[environment].data();
                transition.logProbability = logProbabilities[environment];
                transition.value = values[environment];
                transition.reward = uniform(rng);
                transition.end = ends[environment];
                PpokitTransition other = transition;
                if (ends[environment] != PPOKIT_STEP_TERMINATED)
                {
                    transition.nextValue = inTurn.Value(next[environment].data(), static_cast<std::uint32_t>(environment));
                    other.nextValue = nextValuesAtOnce[bootstrapped++];
                    same = same && std::memcmp(&transition.nextValue, &other.nextValue, sizeof(double)) == 0;
                }
                inTurn.Append(transition, static_cast<std::uint32_t>(environment));
                atOnce.Append(other, static_cast<std::uint32_t>(environment));
                // A continuing episode decides next on the observation just valued; an ended one starts elsewhere.
                current[environment] = ends[environment] == PPOKIT_STEP_RUNNING ? next[environment] : draw();
            }
        }
        PpokitUpdateStatistics const first = inTurn.Update();
        PpokitUpdateStatistics const second = atOnce.Update();
        same = same && std::memcmp(&first, &second, sizeof first) == 0;
    }
    std::filesystem::create_directories(folder);
    inTurn.Save(folder / "in-turn-training.ppokit", folder / "in-turn-policy.ppokit");
    atOnce.Save(folder / "at-once-training.ppokit", folder / "at-once-policy.ppokit");
    return same && BodyOf(folder / "in-turn-training.ppokit") == BodyOf(folder / "at-once-training.ppokit")
        && BodyOf(folder / "in-turn-policy.ppokit") == BodyOf(folder / "at-once-policy.ppokit")
        && !BodyOf(folder / "at-once-training.ppokit").empty();
}

/** @brief A copy of the reach project in `folder`, with another training.json and, when given, network.json edited. */
std::filesystem::path CopyWith(std::filesystem::path const& project, std::filesystem::path const& folder,
    std::string const& training, std::vector<std::pair<std::string, std::string>> const& networkEdits = {})
{
    if (!std::filesystem::exists(folder))
        std::filesystem::copy(project, folder, std::filesystem::copy_options::recursive);
    std::ofstream(folder / "training.json") << training;
    std::ifstream input(folder / "network.json");
    std::string network((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
    input.close();
    for (auto const& [from, to] : networkEdits)
    {
        for (std::size_t at = network.find(from); at != std::string::npos; at = network.find(from, at + to.size()))
            network.replace(at, from.size(), to);
    }
    std::ofstream(folder / "network.json") << network;
    return folder;
}

/**
 * @brief Deciding for all the environments at once is deciding for each in turn, byte for
 *        byte, through the shared graph library: every kind of network, few and many environments.
 */
void DecidingAtOnceIsDecidingInTurn(std::shared_ptr<network::NetworkLibrary const> const& shared,
    std::filesystem::path const& project, std::filesystem::path const& folder)
{
    auto const training = [](std::size_t environments, std::size_t steps, std::string const& more = {}) {
        return R"({"schema":"ppokit.train/1","ppo":{"rollout_steps":)" + std::to_string(environments * steps)
            + R"(,"minibatch":32,"epochs":2,"seed":5,"environments":)" + std::to_string(environments) + more + "}}";
    };
    std::vector<std::pair<std::string, std::string>> const wide{{R"("width": 32)", R"("width": 96)"}};
    Check(AtOnceIsInTurn(shared, CopyWith(project, folder / "at-once-3", training(3, 40)), folder / "at-once-3-out"),
        "deciding at once: three environments (rows computed one by one) decide and train as in turn");
    Check(AtOnceIsInTurn(shared, CopyWith(project, folder / "at-once-16", training(16, 12), wide), folder / "at-once-16-out"),
        "deciding at once: sixteen environments of wider networks decide and train as in turn");
    Check(AtOnceIsInTurn(shared, CopyWith(project, folder / "at-once-70", training(70, 3)), folder / "at-once-70-out"),
        "deciding at once: more environments than a batch holds decide and train as in turn");
    std::vector<std::pair<std::string, std::string>> const convolution{
        {R"("trunk":    { "type": "mlp")", R"("lifted": { "type": "dense", "width": 12, "activation": "tanh" },
      "scan": { "type": "conv1d", "channels": 2, "filters": 3, "kernel": 3, "padding": "circular" },
      "trunk":    { "type": "mlp")"},
        {R"(["features", "trunk"])", R"(["features", "lifted"], ["lifted", "scan"], ["scan", "trunk"])"}};
    Check(AtOnceIsInTurn(shared, CopyWith(project, folder / "at-once-convolution", training(8, 16), convolution),
              folder / "at-once-convolution-out"),
        "deciding at once: networks with a convolution decide and train as in turn");
    std::filesystem::path const memory = CopyWithActorMemory(project, folder / "at-once-memory");
    Check(AtOnceIsInTurn(shared, CopyWith(memory, memory, training(6, 16, R"(,"sequence_length":8)")),
              folder / "at-once-memory-out"),
        "deciding at once: networks with a memory (decided in turn inside) decide and train as in turn");
}

} // namespace

int main()
{
    std::filesystem::path const project(PPOKIT_REACH_DIR);
    std::filesystem::path const folder = std::filesystem::temp_directory_path() / "ppokit_network_library_tests";
    std::error_code ignored;
    std::filesystem::remove_all(folder, ignored);
    std::filesystem::create_directories(folder);
    try
    {
        auto const library = network::NetworkLibrary::Open(PPOKIT_REACH_NETWORK);
        library->VerifyTaskContract(reach_example::TaskLayout::SemanticHash);
        Check(!library->CollectsApart(), "a library without the optional functions says that it does not collect apart");
        try
        {
            network::Collector const none(library, project, 1);
            Check(false, "a collector of such a library is refused");
        }
        catch (std::runtime_error const&)
        {
        }
        // Only a backend that undoes a failed update may have its state saved after one (ppokit-run).
        Check(network::UndoesFailedUpdates(library->Info().backend)
                && network::UndoesFailedUpdates(PPOKIT_GRAPH_DYNAMIC_BACKEND)
                && !network::UndoesFailedUpdates("native/my-learner") && !network::UndoesFailedUpdates(nullptr)
                && !network::UndoesFailedUpdates("graph/dynamic/1"),
            "the PPOKit graph backends undo a failed update; another library is not trusted to");
        bool refusedContract = false;
        try
        {
            library->VerifyTaskContract(reach_example::TaskLayout::SemanticHash ^ 1U);
        }
        catch (std::runtime_error const& error)
        {
            refusedContract = std::string(error.what()).find("compiled task contract differs") != std::string::npos;
        }
        Check(refusedContract, "the network library checks its own compiled task contract");
        std::filesystem::path const oldModule(PPOKIT_NOT_A_NETWORK);
        std::unique_ptr<void, decltype(&component::CloseNativeModule)> const missing(
            component::OpenNativeModule(oldModule), &component::CloseNativeModule);
        bool refusedUnversioned = false;
        try
        {
            component::RequireNativeTaskContract(missing.get(), oldModule, reach_example::TaskLayout::SemanticHash);
        }
        catch (std::runtime_error const& error)
        {
            refusedUnversioned = std::string(error.what()).find("missing compiled task contract") != std::string::npos;
        }
        Check(refusedUnversioned, "a module without a semantic identity requires an explicit rebuild");
        PpokitNetworkInfo const& info = library->Info();
        Check(info.abi == PPOKIT_NETWORK_ABI && info.observationSize == ObservationSize
                && info.actionSize == ActionSize && std::string(info.task) == "reach"
                && std::string(info.backend) == "graph",
            "the DLL says what it computes");

        // A native caller receives the settings validation error across the DLL boundary.
        auto const invalidProject = folder / "invalid";
        std::filesystem::copy(project, invalidProject, std::filesystem::copy_options::recursive);
        std::ofstream(invalidProject / "training.json")
            << R"({"schema":"ppokit.train/1","ppo":{"initial_log_std":1,"maximum_log_std":0}})";
        bool refused = false;
        try { network::Learner invalid(library, invalidProject, 11); }
        catch (std::exception const& error) { refused = Contains(error.what(), "initial_log_std"); }
        Check(refused, "DLL reports inconsistent PPO settings");

        Setup const setup = ReadSetup(project);
        constexpr std::uint64_t Seed = 11;

        // Same seed, same decisions.
        network::Learner dll(library, project, Seed);
        auto local = InProcess(setup, Seed);
        std::array<float, ObservationSize> const observation{0.3F, -0.2F, 0.5F};
        std::array<float, ActionSize> action{};
        double logProbability = 0.0;
        double value = 0.0;
        dll.Decide(observation.data(), action.data(), logProbability, value);
        auto const expected = local.Decide(observation);
        Check(action == expected.action && logProbability == expected.logProbability && value == expected.value,
            "a decision of the DLL is the in-process learner's, bit for bit");

        // Same rollout, same update.
        network::Learner trained(library, project, Seed);
        auto reference = InProcess(setup, Seed);
        auto task = reach_example::MakeTask(3);
        CollectThroughDll(trained, task);
        PpokitUpdateStatistics const statistics = trained.Update();
        auto referenceTask = reach_example::MakeTask(3);
        decltype(reference)::Buffer buffer(setup.ppo.RolloutSteps());
        runtime::RolloutCollector<reach_example::ReachTask, decltype(reference), decltype(buffer)> collector(
            referenceTask, reference);
        collector.Collect(buffer);
        core::UpdateStatistics const expectedUpdate = reference.Update(buffer);
        Check(statistics.updates == 1 && trained.Updates() == 1, "the update is counted");
        Check(statistics.policyLoss == expectedUpdate.policyLoss && statistics.valueLoss == expectedUpdate.valueLoss
                && statistics.approximateKl == expectedUpdate.approximateKl,
            "an update through the DLL is the in-process update, bit for bit");

        // Save, then infer: the policy gives the mean of the trained actor.
        std::filesystem::path const training = folder / "latest.ppokit";
        std::filesystem::path const policyFile = folder / "policy.ppokit";
        trained.Save(training, policyFile);
        network::Policy policy(library, project, policyFile);
        std::array<float, ActionSize> mean{};
        policy.Act(observation.data(), mean.data(), true);
        Check(mean == reference.Mean(observation), "the saved policy acts as the trained actor's mean");
        network::Learner resumed(library, project, Seed);
        resumed.Load(training);
        Check(resumed.Updates() == 1, "a training state resumes with its update count");

        // The same shared module accepts independent contracts, not a global task setting.
        auto const graphTask = schema::LoadTaskSchema(project / "task.json");
        auto const shared = network::NetworkLibrary::Open(PPOKIT_SHARED_GRAPH_NETWORK, {}, &graphTask);
        auto const differentTask = schema::ParseTaskSchema(R"({
            "schema": "ppokit.task/1", "name": "other",
            "observation": {"state": {"fields": ["x"]}},
            "actions": {"move": {"head": "gaussian", "names": ["position"]}},
            "rewards": {"R": {}}
        })", "other/task.json");
        auto const other = network::NetworkLibrary::Open(PPOKIT_SHARED_GRAPH_NETWORK, {}, &differentTask);
        shared->VerifyTaskContract(schema::SemanticHash(graphTask));
        other->VerifyTaskContract(schema::SemanticHash(differentTask));
        {
            // Exercise the raw optional ABI, including failures hidden by the C++ wrapper.
            std::unique_ptr<void, decltype(&component::CloseNativeModule)> const module(
                component::OpenNativeModule(PPOKIT_SHARED_GRAPH_NETWORK), &component::CloseNativeModule);
            auto const read = reinterpret_cast<PpokitReadProbeV1>(
                component::NativeSymbol(module.get(), "ppokit_learner_probe_v1"));
            auto const& api = shared->Functions();
            char error[512]{};
            std::unique_ptr<PpokitLearner, decltype(api.learnerDestroy)> const raw(
                api.graphLearnerCreate(project.string().c_str(), Seed, schema::SemanticHash(graphTask), error,
                    sizeof(error)), api.learnerDestroy);
            Check(read && raw, "open a raw learner for probe error checks");
            if (read && raw)
            {
                auto invalid = [&] {
                    PpokitBlockProbe output{};
                    return read(raw.get(), 0, &output) != 0;
                };
                auto otherReader = std::async(std::launch::async, invalid);
                bool const invalidRefused = invalid();
                Check(otherReader.get() && invalidRefused && Contains(api.learnerError(raw.get()), "probe"),
                    "concurrent out-of-range reads leave a diagnostic after both readers finish");
                PpokitUpdateStatistics empty{};
                Check(api.learnerUpdate(raw.get(), &empty) != 0 && Contains(api.learnerError(raw.get()), "full rollout"),
                    "a later update failure replaces the probe diagnostic");
            }
        }
        Check(std::string(shared->Info().task) == graphTask.name && std::string(other->Info().task) == differentTask.name
                && shared->Info().observationSize == graphTask.observation.size
                && other->Info().observationSize == differentTask.observation.size,
            "one DLL retains independent per-client task dimensions");
        network::Learner sharedLearner(shared, project, Seed);
        auto sharedTask = reach_example::MakeTask(3);
        CollectThroughDll(sharedLearner, sharedTask);
        auto const sharedUpdate = sharedLearner.Update();
        Check(sharedUpdate.policyLoss == statistics.policyLoss && sharedUpdate.valueLoss == statistics.valueLoss
                && sharedUpdate.approximateKl == statistics.approximateKl,
            "shared graph DLL matches the fixed-contract update");
        network::Policy sharedPolicy(shared, project, policyFile);
        sharedPolicy.Act(observation.data(), mean.data(), true);
        Check(mean == reference.Mean(observation), "shared graph DLL opens the unchanged policy format");
        network::Learner sharedResumed(shared, project, Seed);
        Check(sharedLearner.Probes().empty(), "single-agent probes are off by default");
        sharedResumed.SetProbeInterval(2);
        sharedResumed.Load(training);
        Check(sharedResumed.Updates() == 1, "shared graph DLL resumes the unchanged training format");

        auto nextUpdate = [&] {
            auto probeTask = reach_example::MakeTask(3);
            CollectThroughDll(sharedResumed, probeTask);
            return sharedResumed.Update().updates;
        };
        Check(sharedResumed.Probes().empty(), "no probes before the first resumed update");
        Check(nextUpdate() == 2, "resume schedules probes from the loaded counter");
        // Share the first read of a fresh snapshot. In a race-enabled build both
        // readers must see the same storage even when neither has read a block yet.
        std::promise<void> start;
        auto reading = std::async(std::launch::async, [&sharedResumed, gate = start.get_future()] {
            gate.wait();
            return sharedResumed.Probes();
        });
        start.set_value();
        auto const probes = sharedResumed.Probes();
        auto const concurrent = reading.get();
        Check(probes.size() == concurrent.size() && !probes.empty()
                && probes.front().block == concurrent.front().block && probes.back().type == concurrent.back().type
                && probes.front().mean == concurrent.front().mean && probes.back().samples == concurrent.back().samples,
            "concurrent first reads share stable actor and critic summaries");
        Check(probes.size() >= 2 && probes.front().network && probes.back().network
                && std::string(probes.front().network) == "actor"
                && std::string(probes.back().network) == "critic" && probes.front().samples > 0
                && probes.back().samples > 0,
            "update two publishes both networks, with names valid after reading all blocks");
        bool emptyRefused = false;
        try { sharedResumed.Update(); }
        catch (std::exception const& error) { emptyRefused = Contains(error.what(), "full rollout"); }
        Check(emptyRefused && sharedResumed.Updates() == 2 && sharedResumed.Probes().empty(),
            "a rejected update hides old probes without advancing the schedule");
        Check(nextUpdate() == 3 && sharedResumed.Probes().empty(), "the odd update has no probes");
        Check(nextUpdate() == 4 && !sharedResumed.Probes().empty(), "the next even update is probed");
        sharedResumed.Load(training);
        Check(sharedResumed.Probes().empty(), "loading invalidates the previous update's probes");
        Check(nextUpdate() == 2 && !sharedResumed.Probes().empty(), "the interval survives loading");
        sharedResumed.SetProbeInterval(0);
        Check(sharedResumed.Probes().empty(), "disabling clears the published probes");
        sharedResumed.Load(training);
        Check(nextUpdate() == 2 && sharedResumed.Probes().empty(), "disabled probes stay off on even updates");

        // A partially collected rollout belongs to the current policy and must not be
        // silently dropped by a save or combined with the weights of another checkpoint.
        network::Learner partial(shared, project, Seed);
        partial.Decide(observation.data(), action.data(), logProbability, value);
        PpokitTransition pending{};
        pending.observation = observation.data();
        pending.action = action.data();
        pending.logProbability = logProbability;
        pending.value = value;
        pending.nextValue = value;
        pending.end = PPOKIT_STEP_RUNNING;
        partial.Append(pending);
        auto const unsaved = folder / "partial.ppokit";
        bool partialSaveRefused = false;
        try { partial.Save(unsaved, {}); }
        catch (std::exception const& error) { partialSaveRefused = Contains(error.what(), "update boundary"); }
        Check(partialSaveRefused && !std::filesystem::exists(unsaved), "partial training save is rejected before writing");
        bool partialLoadRefused = false;
        try { partial.Load(training); }
        catch (std::exception const& error) { partialLoadRefused = Contains(error.what(), "update boundary"); }
        Check(partialLoadRefused && partial.Updates() == 0, "partial training load cannot mix policies");
        auto const partialPolicy = folder / "partial_policy.ppokit";
        partial.Save({}, partialPolicy);
        network::Policy readable(shared, project, partialPolicy);
        readable.Act(observation.data(), mean.data(), true);
        DecidingAtOnceIsDecidingInTurn(shared, project, folder);
        // Several environments (training.json "environments"): the learner says how many it
        // collects from, they append in turn, and each is named when it decides.
        Check(sharedLearner.Environments() == 1, "a learner collects from one environment without the setting");
        auto const twoEnvironments = folder / "two-environments";
        std::filesystem::copy(project, twoEnvironments, std::filesystem::copy_options::recursive);
        std::ofstream(twoEnvironments / "training.json")
            << R"({"schema":"ppokit.train/1","ppo":{"rollout_steps":64,"environments":2}})";
        network::Learner together(shared, twoEnvironments, Seed);
        Check(together.Environments() == 2, "a learner collects from the environments of training.json");
        together.Decide(observation.data(), action.data(), logProbability, value, 0);
        pending.logProbability = logProbability;
        pending.value = value;
        pending.nextValue = value;
        together.Append(pending, 0);
        bool outOfTurn = false;
        try { together.Append(pending, 0); }
        catch (std::exception const& error) { outOfTurn = Contains(error.what(), "appended out of turn"); }
        Check(outOfTurn, "the environments of a learner append in turn");
        together.Append(pending, 1);
        bool unknownEnvironment = false;
        try { together.Decide(observation.data(), action.data(), logProbability, value, 2); }
        catch (std::exception const& error) { unknownEnvironment = Contains(error.what(), "environment 2 of 2"); }
        Check(unknownEnvironment, "a decision names an environment the learner has");
        // Abandoning the episodes during a rollout: a learner without memory has nothing to
        // forget; one with memory refuses, since the collected steps would run into the new episodes.
        partial.RestartEpisode();
        network::Learner remembering(shared, CopyWithActorMemory(project, folder / "memory"), Seed);
        remembering.RestartEpisode();
        remembering.Decide(observation.data(), action.data(), logProbability, value);
        pending.logProbability = logProbability;
        pending.value = value;
        pending.nextValue = value;
        remembering.Append(pending);
        bool memoryRestartRefused = false;
        try { remembering.RestartEpisode(); }
        catch (std::exception const& error) { memoryRestartRefused = Contains(error.what(), "update boundary"); }
        Check(memoryRestartRefused, "a learner with memory restarts its episodes between two rollouts only");
        bool wrongBoundTask = false;
        try { network::Learner invalid(other, project, Seed); }
        catch (std::exception const& error) { wrongBoundTask = Contains(error.what(), "bound graph task contract differs"); }
        Check(wrongBoundTask, "shared graph DLL rejects a project different from its bound task");
        bool missingTask = false;
        try { network::NetworkLibrary::Open(PPOKIT_SHARED_GRAPH_NETWORK); }
        catch (std::exception const& error) { missingTask = Contains(error.what(), "requires a valid task"); }
        Check(missingTask, "shared graph DLL cannot be used without a task contract");
        auto const multiAgent = schema::LoadTaskSchema(PPOKIT_SAMPLE_TASK);
        auto const teamBackend = network::NetworkLibrary::Open(PPOKIT_SHARED_GRAPH_NETWORK, {}, &multiAgent);
        bool teamKept = teamBackend->Info().agentCapacity == multiAgent.maximumAgents;
        try { network::Learner single(teamBackend, project, Seed); teamKept = false; }
        catch (std::exception const& error) { teamKept = teamKept && Contains(error.what(), "single-agent"); }
        Check(teamKept, "the shared backend opens a team task as a team (team_graph_learner_tests)");

        // Errors in words.
        std::filesystem::path const wrong = folder / "wrong";
        std::filesystem::create_directories(wrong);
        std::filesystem::copy_file(PPOKIT_SAMPLE_TASK, wrong / "task.json");
        std::string message;
        try
        {
            network::Learner refused(library, wrong);
        }
        catch (std::exception const& error)
        {
            message = error.what();
        }
        Check(Contains(message, "is not the task this network DLL was built for (reach): rebuild the DLL"),
            "another task is refused with the reason: " + message);
        message.clear();
        try
        {
            network::NetworkLibrary::Open(PPOKIT_NOT_A_NETWORK);
        }
        catch (std::exception const& error)
        {
            message = error.what();
        }
        Check(Contains(message, "not a PPOKit network library"), "another DLL is refused: " + message);

        // A team DLL has the team functions only, a single-agent DLL the others only.
        auto const team = network::NetworkLibrary::Open(PPOKIT_TEAM_LINE_NETWORK);
        Check(team->Info().agentCapacity == 3 && team->Functions().teamLearnerCreate != nullptr
                && team->Functions().learnerCreate == nullptr,
            "a team DLL binds the team functions");
        Check(library->Info().agentCapacity == 1 && library->Functions().teamLearnerCreate == nullptr,
            "a single-agent DLL has no team functions");
        message.clear();
        try
        {
            network::Learner single(team, folder);
        }
        catch (std::exception const& error)
        {
            message = error.what();
        }
        Check(Contains(message, "have no single-agent policy or learner"), "a team DLL refuses a learner: " + message);
        message.clear();
        try
        {
            network::TeamLearner wrong(library, folder);
        }
        catch (std::exception const& error)
        {
            message = error.what();
        }
        Check(Contains(message, "single-agent networks have no team"), "a single DLL refuses a team learner: " + message);
    }
    catch (std::exception const& error)
    {
        std::cerr << "FAILED: " << error.what() << '\n';
        ++failures;
    }
    std::filesystem::remove_all(folder, ignored);
    if (failures != 0)
    {
        std::cerr << failures << " network library check(s) failed\n";
        return EXIT_FAILURE;
    }
    std::cout << "PPOKit network library tests passed\n";
    return EXIT_SUCCESS;
}
