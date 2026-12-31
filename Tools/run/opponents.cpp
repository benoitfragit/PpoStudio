// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#include "opponents.hpp"
#include "ppokit/artifacts/sha256.hpp"
#include "ppokit/artifacts/artifact.hpp"
#include <algorithm>
#include <fstream>
#include <cmath>
#include <limits>
#include <optional>
#include <stdexcept>

namespace ppokit::tools {
namespace fs = std::filesystem;

std::size_t SparePoliciesWithin(std::size_t bytes, schema::BlockGraphSchema const& graphs)
{
    if (graphs.actor.blocks.empty()) return static_cast<std::size_t>(runtime::CompetitionPlan{}.keep);
    // A policy reserves its buffers for this many rows: values, gradients, and what a block computes on the way.
    constexpr std::size_t Rows = 64, NumbersPerValue = 8;
    // The weight, its gradient, the two moments of the optimizer, and the three that its next step prepares.
    constexpr std::size_t NumbersPerWeight = 7;
    std::size_t numbers = 0;
    for (schema::BlockNetworkSpec const* const blocks : {&graphs.actor, &graphs.critic})
    {
        graph::Graph network = schema::BuildGraph(*blocks);
        for (graph::Parameter const* const weights : network.Parameters()) numbers += NumbersPerWeight * weights->value.size();
        for (graph::NodeId node = 0; node < network.NodeCount(); ++node)
            numbers += NumbersPerValue * Rows * network.At(node).OutputShape().Size();
    }
    return bytes / (std::max<std::size_t>(numbers, 1) * sizeof(float));
}

void SparePolicies::CloseTheRest()
{
    std::size_t const most = std::min(most_, bound_);
    if (policies_.size() > most) policies_.erase(policies_.begin(), policies_.end() - static_cast<std::ptrdiff_t>(most));
}

void SparePolicies::Limit(std::size_t most)
{
    std::lock_guard<std::mutex> const lock(mutex_);
    most_ = most;
    CloseTheRest();
}

void SparePolicies::Bound(std::size_t most)
{
    std::lock_guard<std::mutex> const lock(mutex_);
    bound_ = most;
    CloseTheRest();
}

std::optional<OpenedPolicy> SparePolicies::Take(std::string const& digest)
{
    std::lock_guard<std::mutex> const lock(mutex_);
    auto const found = std::find_if(policies_.begin(), policies_.end(), [&](OpenedPolicy const& policy) { return policy.digest == digest; });
    if (found == policies_.end()) return std::nullopt;
    std::optional<OpenedPolicy> taken(std::move(*found));
    policies_.erase(found);
    return taken;
}

void SparePolicies::Give(OpenedPolicy policy)
{
    if (policy.digest.empty()) return;
    std::lock_guard<std::mutex> const lock(mutex_);
    policies_.push_back(std::move(policy));
    CloseTheRest();
}

Opponent::Opponent(environment::EnvironmentLibrary const& game,
    std::shared_ptr<network::NetworkLibrary const> network, fs::path project)
    : match_(game.MatchInterface()), network_(std::move(network)), project_(std::move(project)),
      observations_(static_cast<std::size_t>(game.Info().observationSize) * game.Info().agentCapacity),
      actions_(static_cast<std::size_t>(game.Info().actionSize) * game.Info().agentCapacity),
      available_(game.Info().agentCapacity)
{
    if (!match_) throw std::invalid_argument("this environment does not support self-play (PPOKIT_OPPONENT)");
}

void Opponent::Load(fs::path const& path, std::string const& digest, SparePolicies* spare)
{
    if (digest == policy_.digest && !digest.empty()) return;
    auto next = spare ? spare->Take(digest) : std::nullopt;
    if (!next)
    {
        auto verify = [&] {
            if (artifacts::Sha256OfFile(path) != digest)
                throw std::runtime_error("opponent policy changed: " + path.string());
        };
        verify();
        next.emplace().digest = digest;
        if (available_.size() == 1) next->single = std::make_unique<network::Policy>(network_, project_, path);
        else next->team = std::make_unique<network::TeamPolicy>(network_, project_, path);
        verify();
    }
    if (spare) spare->Give(std::move(policy_));
    policy_ = std::move(*next);
}

void Opponent::Begin(environment::Environment& game, std::uint64_t seed, std::string const& script)
{
    scripted_ = !script.empty();
    if (!scripted_)
    {
        if (policy_.single) policy_.single->StartEpisode();
        else if (policy_.team) policy_.team->StartEpisode();
        else throw std::logic_error("opponent has no policy");
    }
    PpokitMatchV1 call{};
    call.operation = PPOKIT_MATCH_BEGIN;
    call.script = script.c_str();
    call.seed = seed;
    game.Match(*match_, call);
}

void Opponent::Decide(environment::Environment& game)
{
    if (scripted_) return;
    PpokitMatchV1 observation{};
    observation.operation = PPOKIT_MATCH_OBSERVE;
    observation.observations = observations_.data();
    observation.available = available_.data();
    std::fill(observations_.begin(), observations_.end(), std::numeric_limits<float>::quiet_NaN());
    std::fill(available_.begin(), available_.end(), 2);
    game.Match(*match_, observation);
    for (auto flag : available_)
        if (flag > 1) throw std::runtime_error("opponent availability must be 0 or 1 for every slot");
    std::size_t const width = game.Info().observationSize;
    for (std::size_t i = 0; i < available_.size(); ++i)
        if (available_[i])
        {
            for (std::size_t column = 0; column < width; ++column)
                if (!std::isfinite(observations_[i * width + column]))
                    throw std::runtime_error("invalid active opponent observation");
        }
        else std::fill_n(observations_.data() + i * width, width, 0.F);
    std::fill(actions_.begin(), actions_.end(), 0.F);
    if (policy_.single)
    {
        if (available_.front()) policy_.single->Act(observations_.data(), actions_.data(), true);
        else policy_.single->StartEpisode();
    }
    else policy_.team->Act(observations_.data(), available_.data(), actions_.data());
    for (float action : actions_)
        if (!std::isfinite(action)) throw std::runtime_error("invalid opponent action");
    PpokitMatchV1 decision{};
    decision.operation = PPOKIT_MATCH_ACTIONS;
    decision.actions = actions_.data();
    game.Match(*match_, decision);
}

int Opponent::Result(environment::Environment& game) const
{
    PpokitMatchV1 call{};
    call.operation = PPOKIT_MATCH_RESULT;
    call.result = 2;
    game.Match(*match_, call);
    return call.result;
}

namespace {
using Json = nlohmann::json;
constexpr char StateSchema[] = "ppokit.matchmaking/1";
/** @brief The file that says that ppokit-run made a folder of opponents. */
constexpr char MarkerName[] = ".ppokit-pool";

/** @brief Whether a folder holds the marker at most, maybe cut: what a run killed while it made the folder leaves there. */
bool HoldsNoOpponent(fs::path const& folder)
{
    if (!fs::is_directory(fs::symlink_status(folder))) return false;
    return std::all_of(fs::directory_iterator(folder), fs::directory_iterator(), [](fs::directory_entry const& entry) {
        return entry.path().filename() == MarkerName && fs::is_regular_file(entry.symlink_status());
    });
}

bool DigestName(std::string const& name)
{
    return name.size() == 64 && name.find_first_not_of("0123456789abcdef") == std::string::npos;
}

std::uint64_t Count(Json const& doc, char const* name)
{
    if (!doc.at(name).is_number_unsigned()) throw std::runtime_error("invalid match count");
    return doc.at(name).get<std::uint64_t>();
}

Json RecordJson(runtime::MatchRecord const& record)
{
    return {{"wins", record.wins}, {"draws", record.draws}, {"losses", record.losses}};
}

runtime::MatchRecord ReadRecord(Json const& doc, std::uint64_t limit)
{
    runtime::MatchRecord r{Count(doc, "wins"), Count(doc, "draws"), Count(doc, "losses")};
    if (r.wins > limit || r.draws > limit - r.wins || r.losses > limit - r.wins - r.draws)
        throw std::runtime_error("more completed matches than starts");
    return r;
}

// Counter-based draws, local to matchmaking. Separate lanes for the script, opponent and environment.
std::uint64_t Mix(std::uint64_t x)
{
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

double Uniform(std::uint64_t key)
{
    return static_cast<double>(Mix(key) >> 11) * 0x1.0p-53;
}
constexpr std::uint64_t DrawStep = 0x9e3779b97f4a7c15ULL;

/** @brief The policy a match meets among `pool`; nothing for the script. */
std::optional<std::size_t> DrawOpponent(std::uint64_t key, double scripted, std::size_t pool)
{
    if (Uniform(key) < scripted) return std::nullopt;
    return static_cast<std::size_t>(Uniform(key + 1) * static_cast<double>(pool));
}

std::uint64_t MatchSeed(std::uint64_t key) { return Mix(key + 2); }
} // namespace

RangeOpponents::RangeOpponents(environment::EnvironmentLibrary const& game,
    std::shared_ptr<network::NetworkLibrary const> const& network, fs::path const& project, MatchTerms terms, std::size_t first,
    std::vector<std::uint64_t> draws, fs::path folder, SparePolicies& spare)
    : terms_(std::move(terms)), first_(first), draws_(std::move(draws)), folder_(std::move(folder)), spare_(spare)
{
    seats_.reserve(draws_.size());
    for (std::size_t index = 0; index < draws_.size(); ++index) seats_.push_back({Opponent(game, network, project), {}});
}

void RangeOpponents::Begin(std::size_t index, environment::Environment& game)
{
    Seat& seat = seats_.at(index);
    // One lane per environment: the number of an environment is mixed before the draws are added.
    std::uint64_t const lane = Mix(terms_.seed + DrawStep * (static_cast<std::uint64_t>(first_ + index) + 1));
    std::uint64_t const key = lane + DrawStep * (++draws_.at(index));
    auto const drawn = DrawOpponent(key, terms_.scripted, pool_.size());
    seat.playing = drawn ? pool_.at(*drawn) : std::string();
    if (drawn) seat.actor.Load(folder_ / (seat.playing + ".ppokit"), seat.playing, &spare_);
    seat.actor.Begin(game, MatchSeed(key), drawn ? std::string() : terms_.script);
}

EndedMatch RangeOpponents::Finish(std::size_t index, environment::Environment& game) const
{
    Seat const& seat = seats_.at(index);
    return {seat.actor.Result(game), seat.playing};
}

Competition::Competition(schema::Project const& project, environment::EnvironmentLibrary const& game,
    std::shared_ptr<network::NetworkLibrary const> network, std::size_t count,
    runtime::CompetitionPlan plan, std::uint64_t seed, Json const& state, std::uint64_t generation, std::size_t spare)
    : folder_(project.Checkpoints() / "opponents"), plan_(std::move(plan)), seed_(seed)
{
    // Only a new run may take a folder without opponents: a published one needs those it left there.
    if (fs::is_symlink(folder_)
        || (fs::exists(folder_) && !Managed(folder_) && !(state.is_null() && HoldsNoOpponent(folder_))))
        throw std::runtime_error("unmanaged opponents directory: move it before using self-play");
    contract_ = artifacts::Sha256Hex(runtime::CompetitionText(plan_) + artifacts::Sha256OfFile(project.Task())
        + artifacts::Sha256OfFile(project.Network()) + std::to_string(seed_) + "/" + std::to_string(count));
    spare_.Bound(spare);
    spare_.Limit(static_cast<std::size_t>(plan_.keep));
    slots_.reserve(count);
    for (std::size_t i = 0; i < count; ++i) slots_.push_back({Opponent(game, network, project.root), {}});
    if (!state.is_null()) Restore(state, generation);
}

fs::path Competition::File(std::string const& digest) const
{
    return folder_ / (digest + ".ppokit");
}

bool Competition::Due(std::uint64_t update) const noexcept
{
    return update % static_cast<std::uint64_t>(plan_.every) == 0;
}

bool Competition::Managed(fs::path const& folder)
{
    auto const path = folder / MarkerName;
    if (fs::is_symlink(folder) || !fs::is_regular_file(fs::symlink_status(path))) return false;
    std::ifstream input(path);
    std::string marker;
    return std::getline(input, marker) && marker == StateSchema;
}

void Competition::Start(std::function<void(fs::path const&)> const& save)
{
    if (!fs::create_directory(folder_) && !HoldsNoOpponent(folder_))
        throw std::runtime_error("opponent directory already exists");
    try
    {
        std::ofstream marker(folder_ / MarkerName);
        marker << StateSchema << '\n';
        marker.close();
        if (!marker) throw std::runtime_error("could not mark opponent directory");
        Snapshot(0, save);
    }
    catch (...)
    {
        std::error_code ignored;
        fs::remove_all(folder_, ignored);
        throw;
    }
}

void Competition::Snapshot(std::uint64_t update, std::function<void(fs::path const&)> const& save)
{
    if (!Managed(folder_)) throw std::runtime_error("lost opponent directory");
    auto const staging = folder_ / "incoming.ppokit";
    save(staging);
    auto const digest = artifacts::Sha256OfFile(staging);
    auto const file = File(digest);
    if (!fs::exists(file)) fs::rename(staging, file);
    else
    {
        if (artifacts::Sha256OfFile(file) != digest) throw std::runtime_error("damaged opponent: " + file.string());
        fs::remove(staging);
    }
    if (std::any_of(pool_.begin(), pool_.end(), [&](auto const& p) { return p->digest == digest; })) return;
    if (pool_.size() == static_cast<std::size_t>(plan_.keep))
    {
        // Retire the easiest opponent. Prefer the oldest on ties and always admit the newest.
        auto easiest = std::max_element(pool_.begin(), pool_.end(), [](auto const& a, auto const& b) {
            return a->record.Score() < b->record.Score();
        });
        pool_.erase(easiest);
    }
    pool_.push_back(std::make_shared<Entry>(Entry{digest, update, {}}));
}

// Only after the generation pointing at the new pool has been committed. In-flight actors own their weights.
void Competition::Prune() const
{
    if (!Managed(folder_)) throw std::runtime_error("lost opponent directory");
    for (auto const& item : fs::directory_iterator(folder_))
    {
        auto const& path = item.path();
        if (path.extension() != ".ppokit" || !DigestName(path.stem().string())) continue;
        if (std::none_of(pool_.begin(), pool_.end(), [&](auto const& p) { return path == File(p->digest); }))
            fs::remove(path);
    }
}

void Competition::Begin(std::size_t index, environment::Environment& game)
{
    if (draws_ == std::numeric_limits<std::uint64_t>::max()) throw std::overflow_error("too many match draws");
    auto& slot = slots_.at(index);
    auto const key = seed_ + DrawStep * (++draws_);
    auto const chosen = DrawOpponent(key, plan_.scripted, pool_.size());
    if (!chosen)
    {
        slot.playing.reset();
        slot.actor.Begin(game, MatchSeed(key), plan_.script);
        return;
    }
    slot.playing = pool_.at(*chosen);
    slot.actor.Load(File(slot.playing->digest), slot.playing->digest, &spare_);
    slot.actor.Begin(game, MatchSeed(key), {});
}

std::vector<std::string> Competition::Pool() const
{
    std::vector<std::string> digests;
    for (auto const& entry : pool_) digests.push_back(entry->digest);
    return digests;
}

void Competition::CountDraws(std::vector<std::uint64_t> const& draws)
{
    environmentDraws_.resize(slots_.size(), 0);
    if (draws.size() != slots_.size()) throw std::logic_error("the matches of every environment are counted together");
    std::uint64_t made = 0;
    for (std::size_t index = 0; index < draws.size(); ++index)
    {
        if (draws[index] < environmentDraws_[index]) throw std::runtime_error("fewer matches drawn than before");
        made += draws[index] - environmentDraws_[index];
    }
    if (made > std::numeric_limits<std::uint64_t>::max() - draws_) throw std::overflow_error("too many match draws");
    draws_ += made;
    environmentDraws_ = draws;
}

void Competition::Record(EndedMatch const& match)
{
    if (match.opponent.empty()) script_.Add(match.result);
    else
        for (auto const& entry : pool_)
            if (entry->digest == match.opponent) entry->record.Add(match.result);
    total_.Add(match.result);
}

void Competition::Decide(std::size_t index, environment::Environment& game)
{
    slots_.at(index).actor.Decide(game);
}

void Competition::Finish(std::size_t index, environment::Environment& game)
{
    auto& slot = slots_.at(index);
    int const result = slot.actor.Result(game);
    (slot.playing ? slot.playing->record : script_).Add(result);
    total_.Add(result);
    slot.playing.reset();
}

Json Competition::State() const
{
    Json history = Json::array();
    for (auto const& p : pool_)
        history.push_back({{"sha256", p->digest}, {"update", p->update}, {"record", RecordJson(p->record)}});
    Json state{{"schema", StateSchema}, {"contract", contract_}, {"starts", draws_},
        {"total", RecordJson(total_)}, {"script", RecordJson(script_)}, {"history", std::move(history)}};
    if (!environmentDraws_.empty()) state["environment_starts"] = environmentDraws_;
    return state;
}

void Competition::Restore(Json const& state, std::uint64_t generation)
{
    if (state.at("schema") != StateSchema || state.at("contract") != contract_)
        throw std::runtime_error("the self-play settings, the task, the network, the seed or the parallel environments changed: "
                                 "start from scratch (--fresh)");
    draws_ = Count(state, "starts");
    if (state.contains("environment_starts"))
    {
        std::uint64_t left = draws_;
        for (Json const& starts : state.at("environment_starts"))
        {
            if (!starts.is_number_unsigned() || starts.get<std::uint64_t>() > left) throw std::runtime_error("invalid match count");
            environmentDraws_.push_back(starts.get<std::uint64_t>());
            left -= environmentDraws_.back();
        }
        if (environmentDraws_.size() != slots_.size()) throw std::runtime_error("matches of another number of environments");
    }
    total_ = ReadRecord(state.at("total"), draws_);
    script_ = ReadRecord(state.at("script"), total_.Games());
    auto const& history = state.at("history");
    if (!history.is_array() || history.empty() || history.size() > static_cast<std::size_t>(plan_.keep))
        throw std::runtime_error("invalid opponent history");
    auto remaining = total_;
    auto deduct = [&](runtime::MatchRecord const& r) {
        if (r.wins > remaining.wins || r.draws > remaining.draws || r.losses > remaining.losses)
            throw std::runtime_error("inconsistent competition totals");
        remaining.wins -= r.wins;
        remaining.draws -= r.draws;
        remaining.losses -= r.losses;
    };
    deduct(script_);
    for (auto const& row : history)
    {
        auto const digest = row.at("sha256").get<std::string>();
        auto const update = Count(row, "update");
        if (!DigestName(digest) || update > generation || !Due(update) || (!pool_.empty() && update <= pool_.back()->update)
            || std::any_of(pool_.begin(), pool_.end(), [&](auto const& p) { return p->digest == digest; }))
            throw std::runtime_error("invalid snapshot identity or order");
        // Only to verify the file: the matches open the policies that they meet, and other objects may play them.
        slots_.front().actor.Load(File(digest), digest);
        if (artifacts::ReadArtifactHeader(File(digest)).updates != update)
            throw std::runtime_error("wrong opponent update");
        auto const record = ReadRecord(row.at("record"), remaining.Games());
        deduct(record);
        pool_.push_back(std::make_shared<Entry>(Entry{digest, update, record}));
    }
}
} // namespace ppokit::tools
