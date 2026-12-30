// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Tools/tests/run/reach_campaign.hpp
 * @brief What the tests of campaigns play: the reach game, small suites and scripted policies.
 */
#pragma once

#include "campaign_player.hpp"
#include "ppokit/environment/environment_library.hpp"
#include "ppokit/network/network_library.hpp"

#include <nlohmann/json.hpp>

#include <atomic>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

namespace ppokit::test {

namespace fs = std::filesystem;
using Json = nlohmann::ordered_json;

inline int failures = 0;

inline void Check(bool condition, std::string const& description)
{
    if (!condition)
    {
        std::cerr << "FAILED: " << description << '\n';
        ++failures;
    }
}

template<typename Call>
std::string FailureOf(Call const& call)
{
    try
    {
        call();
    }
    catch (std::exception const& failure)
    {
        return failure.what();
    }
    return {};
}

inline bool Contains(std::string const& text, std::string const& part)
{
    return text.find(part) != std::string::npos;
}

/** @brief Goes towards the target of the reach task, and does `before` before each decision. */
class Walker final : public tools::Actor
{
public:
    explicit Walker(std::function<void()> before = {}) : before_(std::move(before)) {}
    void Act(tools::StepSignals& signals) override
    {
        if (before_) before_();
        for (std::size_t axis = 0; axis < signals.action.size(); ++axis) signals.action[axis] = 0.7F * signals.current[axis];
    }
    void StartEpisode() override {}

private:
    std::function<void()> before_;
};

/** @brief A control that never pauses, and stops the campaign once `stops` says so. */
class TestControl : public tools::PlayControl
{
public:
    explicit TestControl(std::function<bool()> stops = {}) : stops_(std::move(stops)) {}
    bool Paused() override
    {
        if (stops_ && stops_()) throw tools::RunStopped{};
        return false;
    }
    void WaitForResume() override {}

private:
    std::function<bool()> stops_;
};

/** @brief The reach task on the environment library `environment`, its files in `folder`. */
inline tools::RunSetup MakeSetup(fs::path const& folder, std::string const& environment, std::string const& network)
{
    fs::create_directories(folder);
    fs::path const reach(PPOKIT_REACH_DIR);
    Json task;
    std::ifstream(reach / "task.json") >> task;
    task["world"] = Json{{"agent", {{"fields", {"agent_x", "agent_y"}}}}, {"target", {{"fields", {"target_x", "target_y"}}}}};
    task["metrics"] = Json{{"reached", {{"kind", "flag"}}}, {"distance", {{"kind", "number"}}}};
    std::ofstream(folder / "task.json") << task.dump(2);
    for (char const* const file : {"network.json", "training.json"})
        fs::copy_file(reach / file, folder / file, fs::copy_options::overwrite_existing);
    std::ofstream(folder / "project.json") << R"({"schema": "ppokit.project/1", "name": "reach"})";
    tools::RunSetup setup;
    setup.project = schema::LoadProject(folder);
    setup.task = schema::LoadTaskSchema(setup.project.Task());
    setup.graphs = schema::LoadBlockGraph(setup.project.Network(), setup.task);
    setup.environment = environment::EnvironmentLibrary::Open(environment, {});
    setup.network = network::NetworkLibrary::Open(network, {}, &setup.task);
    return setup;
}

inline eval::EvaluationSuite MakeSuite(tools::RunSetup const& setup, std::size_t seeds, std::size_t episodes, bool shared = false)
{
    Json suite{{"schema", "ppokit.eval/1"}, {"suite", "check"}, {"seeds", {{"first", 101}, {"count", seeds}}},
        {"episodes", episodes}, {"policy", "deterministic"}, {"gates", {{"reached.rate", ">= 0"}}}};
    if (shared) suite["environment_scope"] = "campaign";
    return eval::ParseEvaluationSuite(suite.dump(), "check.json", setup.task.metrics);
}

/** @brief A setup, an observer set that watches nothing and the actors of the threads. */
struct Fixture final
{
    explicit Fixture(tools::RunSetup made)
        : setup(std::move(made)), observers(setup.task, {}, setup.environment->Info().agentCapacity, 0)
    {
    }

    /** @brief Players whose other threads act with `other`. */
    tools::CampaignPlayers Players(std::function<void()> other = {})
    {
        tools::CampaignPlayers players{actor, observers};
        players.another = [this, other] {
            ++opened;
            return tools::CampaignSeat{std::make_unique<Walker>(other), {}};
        };
        return players;
    }

    tools::RunSetup setup;
    runtime::ObserverSet observers;
    Walker actor;
    std::atomic<int> opened{0};
};

/** @brief Everything a campaign gives, as text. */
inline std::string TextOf(tools::CampaignResult const& result)
{
    std::string text = result.report.ToJson() + result.context.environmentState;
    for (double const weight : result.context.rewardWeights) text += " " + std::to_string(weight);
    return text;
}

} // namespace ppokit::test
