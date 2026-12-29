// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#pragma once
#include "ppokit/environment/environment_library.hpp"
#include "ppokit/network/network_library.hpp"
#include "ppokit/runtime/competition.hpp"
#include "ppokit/schema/project.hpp"
#include <nlohmann/json.hpp>
#include <functional>
#include <vector>

namespace ppokit::tools {

/** One inference instance per environment. No opponent can enter a learner or an optimiser. */
class Opponent final
{
public:
    Opponent(environment::EnvironmentLibrary const& game, std::shared_ptr<network::NetworkLibrary const> network,
        std::filesystem::path project);
    void Load(std::filesystem::path const& path, std::string const& digest);
    void Begin(environment::Environment& game, std::uint64_t seed, std::string const& script);
    void Decide(environment::Environment& game);
    int Result(environment::Environment& game) const;
    std::string const& Digest() const noexcept { return digest_; }

private:
    PpokitMatchFunctionV1* match_;
    std::shared_ptr<network::NetworkLibrary const> network_;
    std::filesystem::path project_;
    std::unique_ptr<network::Policy> single_;
    std::unique_ptr<network::TeamPolicy> team_;
    std::vector<float> observations_, actions_;
    std::vector<std::uint8_t> available_;
    std::string digest_;
    bool scripted_ = false;
};

/** All changes of opponent and score are serial, in environment order. */
class Competition final
{
public:
    Competition(schema::Project const& project, environment::EnvironmentLibrary const& game,
        std::shared_ptr<network::NetworkLibrary const> network, std::size_t count,
        runtime::CompetitionPlan plan, std::uint64_t seed, nlohmann::json const& state,
        std::uint64_t generation);
    static bool Managed(std::filesystem::path const& folder);
    void Start(std::function<void(std::filesystem::path const&)> const& save);
    void Begin(std::size_t index, environment::Environment& game);
    void Decide(std::size_t index, environment::Environment& game);
    void Finish(std::size_t index, environment::Environment& game);
    void Snapshot(std::uint64_t update, std::function<void(std::filesystem::path const&)> const& save);
    void Prune() const;
    nlohmann::json State() const;
    bool Due(std::uint64_t update) const noexcept;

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
    std::vector<Slot> slots_;
    std::vector<std::shared_ptr<Entry>> pool_;
    runtime::MatchRecord script_, total_;
};

} // namespace ppokit::tools
