// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#pragma once
#include "ppokit/environment/environment_library.hpp"
#include "ppokit/network/network_library.hpp"
#include "ppokit/runtime/competition.hpp"
#include "ppokit/schema/block_graph_schema.hpp"
#include "ppokit/schema/project.hpp"
#include <nlohmann/json.hpp>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace ppokit::tools {

/** @brief A frozen policy, opened for one agent or for a team; no digest when there is none. */
struct OpenedPolicy final
{
    std::string digest;
    std::unique_ptr<network::Policy> single;
    std::unique_ptr<network::TeamPolicy> team;
};

/** @brief Memory for the policies that stay open between two matches, on each computer that plays. */
constexpr std::size_t SpareMemory = std::size_t{256} << 20;

/**
 * @brief About how many policies of these networks `bytes` hold: each is opened with its critic and all that a training needs.
 * @details Networks that live in a library of the project do not say their size: as many as a pool keeps by default.
 */
std::size_t SparePoliciesWithin(std::size_t bytes, schema::BlockGraphSchema const& graphs);

/**
 * @brief The policies of a pool that nobody plays now: they stay open for the next match against them.
 * @details An environment takes one and gives it back when it meets another: two environments that meet the same opponent
 * have one each. Opening a policy reads its file, verifies it twice and builds its network, more work than a short match.
 * The threads that play matches share it, so that their number does not change how much memory is kept.
 */
class SparePolicies final
{
public:
    /** @brief Keeps `most` policies at most, those of the pool: beyond, those given back first are closed. */
    void Limit(std::size_t most);
    /** @brief Keeps no more than `most`, however large the pool: what the memory holds (SparePoliciesWithin). */
    void Bound(std::size_t most);
    std::optional<OpenedPolicy> Take(std::string const& digest);
    void Give(OpenedPolicy policy);

private:
    void CloseTheRest();

    std::mutex mutex_;
    std::size_t most_ = 0, bound_ = std::numeric_limits<std::size_t>::max();
    /** @brief In the order they were given back. */
    std::vector<OpenedPolicy> policies_;
};

/** One inference instance per environment. No opponent can enter a learner or an optimiser. */
class Opponent final
{
public:
    Opponent(environment::EnvironmentLibrary const& game, std::shared_ptr<network::NetworkLibrary const> network,
        std::filesystem::path project);
    /**
     * @brief Plays with the policy of `digest` from the next match on.
     * @param spare Where to look for it first and to leave the former one; null to open the file and close the former one.
     */
    void Load(std::filesystem::path const& path, std::string const& digest, SparePolicies* spare = nullptr);
    void Begin(environment::Environment& game, std::uint64_t seed, std::string const& script);
    void Decide(environment::Environment& game);
    int Result(environment::Environment& game) const;
    std::string const& Digest() const noexcept { return policy_.digest; }

private:
    PpokitMatchFunctionV1* match_;
    std::shared_ptr<network::NetworkLibrary const> network_;
    std::filesystem::path project_;
    OpenedPolicy policy_;
    std::vector<float> observations_, actions_;
    std::vector<std::uint8_t> available_;
    bool scripted_ = false;
};

/** @brief What decides who an environment meets, for a whole training (training.json "random": "per_environment"). */
struct MatchTerms final
{
    /** @brief Share of the matches played against the script. */
    double scripted = 0.0;
    std::string script;
    std::uint64_t seed = 0;
};

/** @brief A match that ended: the result for the learner (-1, 0, 1) and the digest of the opponent, empty for the script. */
struct EndedMatch final
{
    int result = 0;
    std::string opponent;
};

/**
 * @brief The opponents of some environments of a training, each environment drawing its own.
 * @details A draw depends on the seed, the environment, how many it made and the pool: whoever plays the environment meets
 * the same opponents. An episode keeps its opponent when the pool changes.
 */
class RangeOpponents final
{
public:
    /**
     * @param first Number of the first environment in the training.
     * @param draws Matches each environment of the range already drew.
     * @param folder Where the policies are, each named by its digest.
     * @param spare Shared with the other ranges that play on this computer; it must outlive this object.
     */
    RangeOpponents(environment::EnvironmentLibrary const& game, std::shared_ptr<network::NetworkLibrary const> const& network,
        std::filesystem::path const& project, MatchTerms terms, std::size_t first, std::vector<std::uint64_t> draws,
        std::filesystem::path folder, SparePolicies& spare);

    /** @brief The policies the next matches are drawn from, oldest first. */
    void SetPool(std::vector<std::string> digests)
    {
        pool_ = std::move(digests);
        spare_.Limit(pool_.size());
    }
    /** @brief A match starts in environment `index` of the range. */
    void Begin(std::size_t index, environment::Environment& game);
    void Decide(std::size_t index, environment::Environment& game) { seats_.at(index).actor.Decide(game); }
    EndedMatch Finish(std::size_t index, environment::Environment& game) const;
    std::vector<std::uint64_t> const& Draws() const noexcept { return draws_; }

private:
    struct Seat final
    {
        Opponent actor;
        /** @brief Digest of the policy it plays, empty for the script. */
        std::string playing;
    };
    MatchTerms terms_;
    std::size_t first_;
    std::vector<std::uint64_t> draws_;
    std::filesystem::path folder_;
    std::vector<std::string> pool_;
    SparePolicies& spare_;
    std::vector<Seat> seats_;
};

/** All changes of opponent and score are serial, in environment order. */
class Competition final
{
public:
    /** @param spare Policies that may stay open between two matches, at most (SparePoliciesWithin). */
    Competition(schema::Project const& project, environment::EnvironmentLibrary const& game,
        std::shared_ptr<network::NetworkLibrary const> network, std::size_t count,
        runtime::CompetitionPlan plan, std::uint64_t seed, nlohmann::json const& state,
        std::uint64_t generation, std::size_t spare);
    static bool Managed(std::filesystem::path const& folder);
    void Start(std::function<void(std::filesystem::path const&)> const& save);
    void Begin(std::size_t index, environment::Environment& game);
    void Decide(std::size_t index, environment::Environment& game);
    void Finish(std::size_t index, environment::Environment& game);
    void Snapshot(std::uint64_t update, std::function<void(std::filesystem::path const&)> const& save);
    void Prune() const;
    nlohmann::json State() const;
    bool Due(std::uint64_t update) const noexcept;

    /* With a generator per environment the matches are played by RangeOpponents, and told here. */
    MatchTerms Terms() const { return {plan_.scripted, plan_.script, seed_}; }
    std::filesystem::path const& Folder() const noexcept { return folder_; }
    /** @brief Digests of the frozen policies, oldest first. */
    std::vector<std::string> Pool() const;
    /** @brief Matches drawn by each environment. */
    std::vector<std::uint64_t> const& EnvironmentDraws() const noexcept { return environmentDraws_; }
    /** @brief The matches drawn during a rollout, before the results of this rollout. */
    void CountDraws(std::vector<std::uint64_t> const& draws);
    /** @brief A match that ended; one against a policy that left the pool counts in the total alone. */
    void Record(EndedMatch const& match);

private:
    struct Entry final
    {
        std::string digest;
        std::uint64_t update;
        runtime::MatchRecord record;
    };
    struct Slot final
    {
        Opponent actor;
        std::shared_ptr<Entry> playing;
    };
    void Restore(nlohmann::json const& state, std::uint64_t generation);
    std::filesystem::path File(std::string const& digest) const;
    std::filesystem::path folder_;
    runtime::CompetitionPlan plan_;
    std::string contract_;
    std::uint64_t seed_, draws_ = 0;
    /** @brief Empty until CountDraws: a training without a generator per environment counts them together. */
    std::vector<std::uint64_t> environmentDraws_;
    std::vector<Slot> slots_;
    SparePolicies spare_;
    std::vector<std::shared_ptr<Entry>> pool_;
    runtime::MatchRecord script_, total_;
};

} // namespace ppokit::tools
