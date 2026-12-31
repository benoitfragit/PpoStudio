// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Tools/tests/run/opponents_tests.cpp
 * @brief The policies met in self-play stay open between two matches, and play as if each match had opened its own.
 */
#include "opponents.hpp"
#include "ppokit/artifacts/sha256.hpp"
#include "ppokit/environment/environment_library.hpp"
#include "ppokit/network/network_library.hpp"
#include "ppokit/schema/task_schema.hpp"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <thread>
#include <vector>

namespace {

namespace fs = std::filesystem;
using namespace ppokit;

int failures = 0;

void Check(bool condition, std::string const& description)
{
    if (!condition)
    {
        std::cerr << "FAILED: " << description << '\n';
        ++failures;
    }
}

/** @brief A policy that remembers the match: one that kept a former match would play other moves. */
constexpr char Network[] = R"({
  "schema": "ppokit.graph/2",
  "actor": {
    "nodes": {
      "state": {"type": "input", "from": "observation.state"},
      "memory": {"type": "gru", "width": 8},
      "move": {"type": "categorical_head"}
    },
    "edges": [["state", "memory"], ["memory", "move"]]
  },
  "critic": {
    "nodes": {
      "state": {"type": "input", "from": "observation.state"},
      "memory": {"type": "gru", "width": 8},
      "value": {"type": "value"}
    },
    "edges": [["state", "memory"], ["memory", "value"]]
  }
})";

constexpr std::size_t Rounds = 8;

/** @brief The duel, and three policies that never learned, each in a file named by its digest. */
struct Duel final
{
    explicit Duel(fs::path const& root) : project(root / "duel"), folder(root / "opponents")
    {
        fs::create_directories(root);
        fs::copy(PPOKIT_DUEL_PROJECT, project, fs::copy_options::recursive);
        std::ofstream(project / "network.json") << Network;
        fs::create_directories(folder);
        task = schema::LoadTaskSchema(project / "task.json");
        game = environment::EnvironmentLibrary::Open(PPOKIT_DUEL_ENVIRONMENT);
        network = network::NetworkLibrary::Open(PPOKIT_SHARED_GRAPH_NETWORK, {}, &task);
        for (std::uint64_t seed : {3U, 5U, 8U})
        {
            fs::path const file = root / "policy.ppokit";
            network::Learner(network, project, seed).Save({}, file);
            pool.push_back(artifacts::Sha256OfFile(file));
            fs::rename(file, File(pool.back()));
        }
        for (std::uint64_t seed = 0; seed < 2; ++seed) games.push_back(std::make_unique<environment::Environment>(game, project, seed));
    }

    fs::path File(std::string const& digest) const { return folder / (digest + ".ppokit"); }

    /** @param first Number of the first environment, for the draws. */
    std::unique_ptr<tools::RangeOpponents> Opponents(
        std::vector<std::uint64_t> draws, tools::SparePolicies& spare, std::size_t first = 0) const
    {
        auto opponents = std::make_unique<tools::RangeOpponents>(
            *game, network, project, tools::MatchTerms{0.0, "practice", 7}, first, std::move(draws), folder, spare);
        opponents->SetPool(pool);
        return opponents;
    }

    /**
     * @brief One match in each environment of `opponents` at the same time: who was met, and every move of theirs.
     * @param first The first of `games` that they play.
     */
    std::string Match(tools::RangeOpponents& opponents, std::size_t number, std::size_t first = 0)
    {
        std::size_t const environments = opponents.Draws().size();
        std::vector<float> observation(game->Info().observationSize);
        std::uint8_t available = 1;
        for (std::size_t index = 0; index < environments; ++index)
        {
            opponents.Begin(index, *games[first + index]);
            games[first + index]->Reset(observation.data(), &available, nullptr);
        }
        std::vector<std::string> moves(environments);
        for (std::size_t round = 0; round < Rounds; ++round)
            for (std::size_t index = 0; index < environments; ++index)
            {
                opponents.Decide(index, *games[first + index]);
                float const action = static_cast<float>((number * (round + 1) + round / 3 + index) % 3);
                double reward = 0.0;
                double channel = 0.0;
                games[first + index]->Step(&action, observation.data(), &available, nullptr, &reward, &channel);
                // The last move of the opponent, as the game shows it.
                moves[index] += std::to_string(static_cast<int>(observation[1] * 2.F));
            }
        std::string text;
        for (std::size_t index = 0; index < environments; ++index)
            text += opponents.Finish(index, *games[first + index]).opponent.substr(0, 4) + " " + moves[index] + "\n";
        return text;
    }

    fs::path project, folder;
    schema::TaskSchema task;
    std::shared_ptr<environment::EnvironmentLibrary const> game;
    std::shared_ptr<network::NetworkLibrary const> network;
    std::vector<std::string> pool;
    std::vector<std::unique_ptr<environment::Environment>> games;
};

/** @brief Two environments, which may meet the same opponent at the same time. */
void SameMatches(Duel& duel)
{
    tools::SparePolicies spare;
    auto const kept = duel.Opponents({0, 0}, spare);
    std::set<std::string> different;
    bool same = true;
    for (std::size_t match = 0; match < 60; ++match)
    {
        std::vector<std::uint64_t> const draws = kept->Draws();
        std::string const played = duel.Match(*kept, match);
        tools::SparePolicies none;
        same = same && played == duel.Match(*duel.Opponents(draws, none), match);
        different.insert(played);
    }
    Check(same, "a policy that stayed open plays as one opened for the match");
    Check(different.size() > 10, "the matches differ (" + std::to_string(different.size()) + ")");
}

/** @brief Two threads, each with its environment, take their policies from the same place. */
void SameMatchesOnTwoThreads(Duel& duel)
{
    constexpr std::size_t Matches = 60;
    auto const play = [&](std::size_t environment, tools::SparePolicies& spare) {
        auto const opponents = duel.Opponents({0}, spare, environment);
        std::string played;
        for (std::size_t match = 0; match < Matches; ++match) played += duel.Match(*opponents, match, environment);
        return played;
    };
    std::vector<std::string> alone, together(2);
    for (std::size_t environment = 0; environment < 2; ++environment)
    {
        tools::SparePolicies own;
        alone.push_back(play(environment, own));
    }
    tools::SparePolicies shared;
    std::vector<std::string> failed(2);
    std::vector<std::thread> threads;
    for (std::size_t environment = 0; environment < 2; ++environment)
        threads.emplace_back([&, environment] {
            try { together[environment] = play(environment, shared); }
            catch (std::exception const& failure) { failed[environment] = failure.what(); }
        });
    for (std::thread& thread : threads) thread.join();
    Check(failed == std::vector<std::string>(2), "two threads play: " + failed[0] + failed[1]);
    Check(alone[0] != alone[1] && together == alone, "a policy that another thread gave back plays the same matches");
}

/** @brief However many give theirs back, no more stay open than the limit: the last ones. */
void NoMoreThanTheLimit()
{
    auto const policy = [](std::string const& digest) { return tools::OpenedPolicy{digest, nullptr, nullptr}; };
    tools::SparePolicies spare;
    spare.Give(policy("a"));
    Check(!spare.Take("a"), "nothing stays open without a limit");
    spare.Limit(2);
    for (char const* const digest : {"a", "b", "b", "c"}) spare.Give(policy(digest));
    spare.Give({});
    Check(!spare.Take("a") && spare.Take("b") && !spare.Take("b"), "the policies given back first are closed first");
    spare.Give(policy("d"));
    spare.Limit(1);
    Check(!spare.Take("c") && spare.Take("d"), "a smaller limit closes the policies at once");
}

void PoliciesStayOpen(Duel& duel)
{
    tools::SparePolicies spare;
    auto const opponents = duel.Opponents({0}, spare);
    auto const refusal = [&](std::size_t matches) -> std::string {
        try { for (std::size_t match = 0; match < matches; ++match) duel.Match(*opponents, match); }
        catch (std::exception const& failure) { return failure.what(); }
        return {};
    };
    // Enough to meet the three of them.
    Check(refusal(40).empty(), "matches are played");
    for (std::string const& digest : duel.pool) std::ofstream(duel.File(digest)) << "damaged";
    Check(refusal(40).empty(), "a policy that was met is not opened again");
    // No more stay open than the pool holds, and a file that is opened is still verified.
    opponents->SetPool({duel.pool.front()});
    Check(refusal(2).empty(), "the pool shrinks");
    opponents->SetPool(duel.pool);
    Check(refusal(40).find("opponent policy changed") != std::string::npos, "a damaged policy is refused once it has to be opened");
}

} // namespace

int main()
{
    fs::path const root = fs::temp_directory_path() / "ppokit_opponents_tests";
    std::error_code ignored;
    fs::remove_all(root, ignored);
    try
    {
        NoMoreThanTheLimit();
        Duel duel(root);
        SameMatches(duel);
        SameMatchesOnTwoThreads(duel);
        PoliciesStayOpen(duel);
    }
    catch (std::exception const& error)
    {
        std::cerr << "FAILED: " << error.what() << '\n';
        ++failures;
    }
    fs::remove_all(root, ignored);
    if (failures != 0)
    {
        std::cerr << failures << " opponents check(s) failed\n";
        return 1;
    }
    std::cout << "opponents checks passed\n";
    return 0;
}
