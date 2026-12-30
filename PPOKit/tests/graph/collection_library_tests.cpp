// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file tests/graph/collection_library_tests.cpp
 * @brief Collectors and learners as a program uses them, through the shared network library and its C
 *        functions: the same training as the learner that plays alone.
 */
#include "collection_support.hpp"

#include "ppokit/network/network_library.hpp"

#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <iterator>
#include <memory>
#include <thread>

namespace {

using namespace ppokit;
using namespace ppokit::tests::collection;
namespace fs = std::filesystem;

int failures = 0;

void Check(bool condition, std::string const& description)
{
    if (!condition)
    {
        std::cerr << "FAILED: " << description << '\n';
        ++failures;
    }
}

void Refused(std::function<void()> const& body, std::string const& part, std::string const& description)
{
    try
    {
        body();
        Check(false, description + ": accepted");
    }
    catch (std::exception const& error)
    {
        Check(std::string(error.what()).find(part) != std::string::npos, description + ": " + error.what());
    }
}

/** @brief The folder of a project on the disk. */
fs::path Folder(fs::path const& root, std::string const& name, bool team, Variant const& variant, bool perEnvironment)
{
    fs::path const folder = root / name;
    fs::create_directories(folder);
    std::ofstream(folder / "task.json") << TaskText(team, variant);
    std::ofstream(folder / "network.json") << NetworkText(team, variant);
    std::ofstream(folder / "training.json") << TrainingText(variant, perEnvironment);
    return folder;
}

std::string ContentOf(fs::path const& file)
{
    std::ifstream in(file, std::ios::binary);
    std::string text{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
    std::size_t const date = text.find("\"created\":\"");
    return date == std::string::npos ? text : text.erase(date, text.find('"', date + 11) - date);
}

std::vector<std::uint32_t> EndsOf(Buffers const& buffers)
{
    std::vector<std::uint32_t> ends;
    for (runtime::StepEnd const end : buffers.ends)
        ends.push_back(end == runtime::StepEnd::Running ? PPOKIT_STEP_RUNNING
                : end == runtime::StepEnd::Terminated ? PPOKIT_STEP_TERMINATED : PPOKIT_STEP_TRUNCATED);
    return ends;
}

/** @brief One rollout by collectors of 3 and 5 environments, each on its thread. */
std::vector<std::string> Collect(std::vector<std::unique_ptr<network::Collector>>& collectors, std::vector<std::string> const& snapshots,
    std::vector<Game*> const& games)
{
    std::vector<std::string> segments(collectors.size());
    std::vector<std::exception_ptr> errors(collectors.size());
    std::vector<std::thread> threads;
    std::size_t first = 0;
    for (std::size_t index = 0; index < collectors.size(); ++index)
    {
        std::size_t const count = collectors[index]->Environments();
        std::vector<Game*> const mine(games.begin() + static_cast<std::ptrdiff_t>(first), games.begin() + static_cast<std::ptrdiff_t>(first + count));
        first += count;
        threads.emplace_back([&, index, mine] {
            try
            {
                network::Collector& collector = *collectors[index];
                collector.Load(snapshots[index]);
                Buffers buffers(mine);
                while (!collector.Full())
                {
                    // One agent has nobody to announce.
                    collector.Act(buffers.observations.data(), collector.Info().agentCapacity > 1 ? buffers.available.data() : nullptr, buffers.actions.data());
                    StepAll(mine, buffers);
                    collector.Observe(buffers.observations.data(), collector.Info().agentCapacity > 1 ? buffers.available.data() : nullptr,
                        buffers.rewards.data(), EndsOf(buffers).data());
                    GoOn(mine);
                }
                segments[index] = std::string(collector.Segment());
            }
            catch (...)
            {
                errors[index] = std::current_exception();
            }
        });
    }
    for (std::thread& thread : threads) thread.join();
    for (std::exception_ptr const& error : errors)
        if (error) std::rethrow_exception(error);
    return segments;
}

/** @brief One rollout by the learner itself, updated. */
void PlayAlone(network::Learner& learner, std::vector<Game*> const& games)
{
    Buffers buffers(games);
    std::vector<double> logProbabilities(games.size());
    std::vector<double> values(games.size());
    while (!learner.Full())
    {
        std::vector<std::vector<float>> seen;
        for (Game const* const game : games) seen.push_back(game->observations);
        learner.DecideAll(buffers.observations.data(), buffers.actions.data(), logProbabilities.data(), values.data());
        StepAll(games, buffers);
        std::vector<std::uint32_t> const ends = EndsOf(buffers);
        for (std::uint32_t environment = 0; environment < games.size(); ++environment)
        {
            PpokitTransition step{};
            step.observation = seen[environment].data();
            step.action = buffers.actions[environment];
            step.logProbability = logProbabilities[environment];
            step.value = values[environment];
            step.reward = buffers.rewards[environment][0];
            step.end = ends[environment];
            if (step.end != PPOKIT_STEP_TERMINATED) step.nextValue = learner.Value(buffers.observations[environment], environment);
            learner.Append(step, environment);
        }
        GoOn(games);
    }
    learner.Update();
}

void PlayAlone(network::TeamLearner& learner, std::vector<Game*> const& games)
{
    Buffers buffers(games);
    bool updated = false;
    while (!updated)
    {
        learner.Act(buffers.observations.data(), buffers.available.data(), buffers.actions.data(), false);
        StepAll(games, buffers);
        updated = learner.Observe(buffers.observations.data(), buffers.available.data(), buffers.rewards.data(), EndsOf(buffers).data());
        GoOn(games);
    }
}

std::string AfterUpdate(network::Learner&) { return {}; }
std::string AfterUpdate(network::TeamLearner& learner)
{
    PpokitUpdateStatistics const statistics = learner.Statistics();
    return learner.Diagnostics() + ' ' + std::to_string(statistics.updates) + ' ' + std::to_string(statistics.policyLoss) + ' '
        + std::to_string(statistics.learnableRows) + ' ' + std::to_string(learner.Probes().size());
}

template<typename Learner>
void TestLibrary(fs::path const& root, bool team, Variant const& variant)
{
    std::string const name = team ? "team" : "one agent";
    fs::path const folder = Folder(root, team ? "team" : "agent", team, variant, true);
    Project const project(team, variant);
    auto const library = network::NetworkLibrary::Open(PPOKIT_SHARED_GRAPH_NETWORK, {}, &project.task);
    Check(library->CollectsApart(), name + ": the shared network library collects apart");
    Learner alone(library, folder);
    Learner shared(library, folder);
    if constexpr (std::is_same_v<Learner, network::TeamLearner>)
    {
        alone.SetDiagnostics(2);
        shared.SetDiagnostics(2);
    }
    std::vector<Game> first;
    for (std::size_t number = 0; number < Environments; ++number) first.emplace_back(project, number);
    std::vector<Game> second = first;
    std::vector<Game*> ofAlone;
    std::vector<Game*> ofShared;
    for (Game& game : first) ofAlone.push_back(&game);
    for (Game& game : second) ofShared.push_back(&game);
    std::vector<std::unique_ptr<network::Collector>> collectors;
    for (std::size_t const count : {3, 5}) collectors.push_back(std::make_unique<network::Collector>(library, folder, count));
    for (int update = 0; update < 3; ++update)
    {
        PlayAlone(alone, ofAlone);
        std::vector<std::string> const snapshots{std::string(shared.Snapshot(0, 3)), std::string(shared.Snapshot(3, 5))};
        std::vector<std::string> const segments = Collect(collectors, snapshots, ofShared);
        Refused([&] { shared.Merge({segments[0]}); }, "environment 3 is missing", name + ": a segment missing");
        shared.Merge({segments[1], segments[0]});
        shared.Update();
        Check(AfterUpdate(alone) == AfterUpdate(shared), name + ": the same reports after the update");
    }
    alone.Save(root / "alone.ppokit", {});
    shared.Save(root / "shared.ppokit", {});
    Check(shared.Updates() == 3 && ContentOf(root / "alone.ppokit") == ContentOf(root / "shared.ppokit"), name + ": the same checkpoint through the library");

    Refused([&] { (void)shared.Snapshot(6, 3); }, "of a learner of 8", name + ": environments the learner does not have");
    Refused([&] { collectors[0]->Load("nothing"); }, "cut short", name + ": a snapshot that is not one");
    fs::path const keyless = Folder(root, team ? "team-keyless" : "agent-keyless", team, variant, false);
    Learner without(library, keyless);
    Refused([&] { (void)without.Snapshot(0, 1); }, "\"random\": \"per_environment\"", name + ": a snapshot without the key");
    Refused([&] { network::Collector{library, keyless, 1}; }, "\"random\": \"per_environment\"", name + ": a collector without the key");
    Refused([&] { network::Collector{library, folder, 9}; }, "9 environments", name + ": a collector of more than there are");
}

} // namespace

int main()
{
    fs::path const root = fs::temp_directory_path() / ("ppokit-collection-library-" + std::to_string(std::random_device{}()));
    try
    {
        Variant variant;
        variant.memory = "gru";
        TestLibrary<network::Learner>(root, false, variant);
        TestLibrary<network::TeamLearner>(root, true, variant);
    }
    catch (std::exception const& error)
    {
        std::cerr << "FAILED: " << error.what() << '\n';
        ++failures;
    }
    fs::remove_all(root);
    std::cout << (failures == 0 ? "All collection library tests passed\n" : "Some collection library tests failed\n");
    return failures == 0 ? 0 : 1;
}
