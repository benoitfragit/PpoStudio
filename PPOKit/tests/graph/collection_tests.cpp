// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief A rollout played by several collectors is, bit for bit, the one its learner plays alone.
 * @details Every comparison is of bytes: the training checkpoint holds the weights, both Adams, the
 * statistics, the generators and the learning rate; the statistics of the updates are compared
 * number by number. Also: what a pass computes for a row does not depend on the other rows
 * (for every block), messages that are refused and change nothing, updates that fail.
 */
#include "collection_support.hpp"

#include "ppokit/algorithms/collectors.hpp"
#include "ppokit/algorithms/registry.hpp"
#include "ppokit/collection/message.hpp"

#include <nlohmann/json.hpp>

#include <chrono>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <iterator>
#include <memory>
#include <optional>
#include <sstream>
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

/** @brief `body` throws, and its message holds `part`. */
void Refused(std::function<void()> const& body, std::string const& part, std::string const& description)
{
    try
    {
        body();
    }
    catch (std::exception const& error)
    {
        Check(std::string(error.what()).find(part) != std::string::npos, description + ": " + error.what());
        return;
    }
    Check(false, description + ": accepted");
}

fs::path Scratch()
{
    static fs::path const folder = [] {
        fs::path const made = fs::temp_directory_path() / ("ppokit-collection-" + std::to_string(std::random_device{}()));
        fs::create_directories(made);
        return made;
    }();
    return folder;
}

/** @brief A file without the date of its save. */
std::string ContentOf(fs::path const& file)
{
    std::ifstream in(file, std::ios::binary);
    std::string text{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
    std::size_t const date = text.find("\"created\":\"");
    return date == std::string::npos ? text : text.erase(date, text.find('"', date + 11) - date);
}

/** @brief Every bit of a number. */
template<typename Number>
void Add(std::ostream& out, char const* name, Number value)
{
    out << name << ' ' << std::hexfloat << static_cast<double>(value) << '\n';
}

/** @brief A learner of one agent or of a team with its games: plays alone, or merges what collectors played. */
class Trainee final
{
public:
    explicit Trainee(Project const& project) : project_(project)
    {
        if (project.team)
        {
            team_ = algorithms::MakeTeam(project.Setup());
        }
        else
        {
            agent_ = algorithms::MakeSingleAgent(project.Setup());
        }
    }

    /** @brief One update from the learner's own games. */
    void PlayAlone(std::vector<Game*> const& games)
    {
        Collect(games);
        if (agent_)
        {
            Report(agent_->Update());
        }
    }

    /** @brief The rollout of one update; a team updates with its last step. */
    void Collect(std::vector<Game*> const& games)
    {
        Buffers buffers(games);
        std::vector<double> logProbabilities(games.size());
        std::vector<double> values(games.size());
        for (std::size_t step = 0; step < Steps; ++step)
        {
            if (team_)
            {
                team_->Act(buffers.observations.data(), buffers.available.data(), buffers.actions.data(), false);
                StepAll(games, buffers);
                if (team_->Observe(buffers.observations.data(), buffers.available.data(), buffers.rewards.data(), buffers.ends.data()))
                {
                    Report();
                }
            }
            else
            {
                std::vector<std::vector<float>> seen;
                for (Game const* const game : games) seen.push_back(game->observations);
                agent_->DecideAll(buffers.observations.data(), buffers.actions.data(), logProbabilities.data(), values.data());
                StepAll(games, buffers);
                for (std::size_t environment = 0; environment < games.size(); ++environment)
                {
                    algorithms::AlgorithmStep of;
                    of.observation = seen[environment].data();
                    of.action = buffers.actions[environment];
                    of.logProbability = logProbabilities[environment];
                    of.value = values[environment];
                    of.reward = buffers.rewards[environment][0];
                    of.end = buffers.ends[environment];
                    if (of.end != runtime::StepEnd::Terminated) of.nextValue = agent_->Value(buffers.observations[environment], environment);
                    agent_->Append(of, environment);
                }
            }
            GoOn(games);
        }
    }

    void Update()
    {
        if (agent_)
        {
            Report(agent_->Update());
            return;
        }
        team_->Update();
        Report();
    }

    ppokit::collection::RolloutSharing& Sharing() { return agent_ ? *agent_->Sharing() : *team_->Sharing(); }
    void RestartEpisodes() { agent_ ? agent_->StartEpisodes() : team_->RestartEpisode(); }
    bool UpdateFailed() const { return agent_->UpdateFailed(); }

    fs::path Save(char const* name)
    {
        fs::path const file = Scratch() / name;
        agent_ ? agent_->SaveTraining(file, project_.identity) : team_->SaveTraining(file, project_.identity);
        return file;
    }
    void Load(fs::path const& file) { agent_ ? agent_->LoadTraining(file, project_.identity) : team_->LoadTraining(file, project_.identity); }

    /** @brief Checkpoint, statistics of the updates so far, and what the next rollout goes on from. */
    std::string State()
    {
        std::string state = ContentOf(Save("state.ppokit")) + report_.str();
        if (project_.plan.randomPerEnvironment) state += std::string(Sharing().Snapshot(0, Environments));
        return state;
    }

    std::string Diagnose(runtime::TeamDiagnostics& diagnostics) { return runtime::EncodeTeamReport(diagnostics.Report()); }
    void SetDiagnostics(runtime::TeamDiagnostics* diagnostics) { team_->SetDiagnostics(diagnostics); }

private:
    void Report(core::UpdateStatistics const& of)
    {
        Add(report_, "updates", of.updates);
        Add(report_, "policy", of.policyLoss);
        Add(report_, "value", of.valueLoss);
        Add(report_, "entropy", of.entropy);
        Add(report_, "kl", of.approximateKl);
        Add(report_, "clip", of.clipFraction);
        Add(report_, "explained", of.explainedVariance);
        Add(report_, "skips", of.actorKlSkips);
        Add(report_, "actor_norm", of.actorGradientNorm);
        Add(report_, "critic_norm", of.criticGradientNorm);
        Add(report_, "actor_rate", of.actorLearningRate);
        Add(report_, "critic_rate", of.criticLearningRate);
        Add(report_, "entropy_coefficient", of.entropyCoefficient);
        Add(report_, "value_clip", of.valueClipFraction);
        Add(report_, "value_mean", of.valueMean);
        Add(report_, "value_deviation", of.valueDeviation);
        Add(report_, "normalization_kl", of.normalizationKl);
    }

    void Report()
    {
        runtime::TeamUpdateStatistics const& of = team_->LastUpdate();
        Add(report_, "update", of.update);
        Add(report_, "policy", of.policyLoss);
        Add(report_, "value", of.valueLoss);
        Add(report_, "entropy", of.entropy);
        Add(report_, "kl", of.approximateKl);
        Add(report_, "clip", of.clipFraction);
        Add(report_, "explained", of.explainedVariance);
        Add(report_, "advantage", of.advantageAbsMean);
        Add(report_, "actor_l1", of.actorDerivativeL1);
        Add(report_, "critic_l1", of.criticDerivativeL1);
        Add(report_, "logstd_l1", of.logStdGradientL1);
        Add(report_, "std", of.actionStdMean);
        Add(report_, "learnable", of.learnableRows);
        Add(report_, "critic_rows", of.criticRows);
        Add(report_, "skips", of.actorKlSkips);
        Add(report_, "entropy_coefficient", of.entropyCoefficient);
        Add(report_, "value_clip", of.valueClipFraction);
        Add(report_, "value_mean", of.valueMean);
        Add(report_, "value_deviation", of.valueDeviation);
        Add(report_, "normalization_kl", of.normalizationKl);
        graph::TeamOptimizerReport const& optimizer = team_->LastOptimization();
        Add(report_, "actor_rate", optimizer.actorLearningRate);
        Add(report_, "critic_rate", optimizer.criticLearningRate);
        Add(report_, "actor_norm", optimizer.actorGradientNorm);
        Add(report_, "critic_norm", optimizer.criticGradientNorm);
    }

    Project const& project_;
    std::unique_ptr<algorithms::SingleAgentAlgorithm> agent_;
    std::unique_ptr<algorithms::TeamAlgorithm> team_;
    std::ostringstream report_;
};

/** @brief Games 0 to Environments - 1, and the pointers of some of them. */
struct Games final
{
    explicit Games(Project const& project)
    {
        for (std::size_t number = 0; number < Environments; ++number) all.push_back(std::make_unique<Game>(project, number));
    }

    /** @brief The same games, at the point they are at. */
    Games(Games const& games)
    {
        for (std::unique_ptr<Game> const& game : games.all) all.push_back(std::make_unique<Game>(*game));
    }
    Games& operator=(Games const&) = delete;

    void Reset() const
    {
        for (std::unique_ptr<Game> const& game : all) game->Reset();
    }

    std::vector<Game*> Some(std::size_t first = 0, std::size_t count = Environments) const
    {
        std::vector<Game*> some;
        for (std::size_t number = first; number < first + count; ++number) some.push_back(all[number].get());
        return some;
    }

    std::vector<std::unique_ptr<Game>> all;
};

/** @brief Plays the collection a snapshot starts. */
std::string Play(ppokit::collection::Collector& collector, std::string const& snapshot, std::vector<Game*> const& games, bool restart = false)
{
    collector.Load(snapshot);
    if (restart) collector.RestartEpisode();
    Buffers buffers(games);
    while (!collector.Full())
    {
        collector.Act(buffers.observations.data(), buffers.available.data(), buffers.actions.data());
        StepAll(games, buffers);
        collector.Observe(buffers.observations.data(), buffers.available.data(), buffers.rewards.data(), buffers.ends.data());
        GoOn(games);
    }
    return std::string(collector.Segment());
}

/** @brief The collectors of a learner, one per range of environments, each with a thread of its own. */
class Crew final
{
public:
    Crew(Project const& project, std::vector<std::size_t> const& shares) : shares_(shares)
    {
        for (std::size_t const share : shares) collectors_.push_back(algorithms::MakeCollector(project.Setup(share)));
    }

    /** @brief One rollout: the segments, the last collector's first. */
    std::vector<std::string> Collect(Trainee& learner, Games const& games, bool restart = false)
    {
        std::vector<std::string> snapshots;
        std::size_t first = 0;
        for (std::size_t const share : shares_)
        {
            snapshots.emplace_back(learner.Sharing().Snapshot(first, share));
            first += share;
        }
        std::vector<std::string> segments(shares_.size());
        std::vector<std::exception_ptr> errors(shares_.size());
        std::vector<std::thread> threads;
        first = 0;
        for (std::size_t index = 0; index < shares_.size(); ++index)
        {
            threads.emplace_back([&, index, mine = games.Some(first, shares_[index])] {
                try
                {
                    segments[shares_.size() - 1 - index] = Play(*collectors_[index], snapshots[index], mine, restart);
                }
                catch (...)
                {
                    errors[index] = std::current_exception();
                }
            });
            first += shares_[index];
        }
        for (std::thread& thread : threads) thread.join();
        for (std::exception_ptr const& error : errors)
            if (error) std::rethrow_exception(error);
        return segments;
    }

private:
    std::vector<std::size_t> shares_;
    std::vector<std::unique_ptr<ppokit::collection::Collector>> collectors_;
};

std::vector<std::string_view> Views(std::vector<std::string> const& texts) { return {texts.begin(), texts.end()}; }

std::vector<Variant> Variants(bool team)
{
    std::string const stabilized = R"(, "value_normalization": "running", "value_clip": 0.2, "learning_rate_schedule": "kl_adaptive",
        "target_kl": 0.02, "entropy_coefficient": 0.01, "entropy_schedule": "linear", "entropy_schedule_updates": 5, "max_gradient_norm": 0.5)";
    std::vector<Variant> variants;
    variants.push_back({"plain", "", true, false, "", false, false});
    variants.push_back({"normalized", "", true, true, stabilized, false, false});
    variants.push_back({"gru", "gru", true, false, "", false, false});
    variants.push_back({"lstm stabilized", "lstm", true, true, stabilized, false, false});
    if (team)
    {
        variants.push_back({"lstm without normalization", "lstm", true, false, stabilized, false, false});
        variants.push_back({"two memories", "gru", true, true, stabilized, false, false, "lstm"});
        variants.push_back({"critic memory alone", "", true, false, "", false, false, "gru"});
        variants.push_back({"critic of observations", "", true, false, "", false, true});
    }
    else
    {
        variants.push_back({"shared blocks", "", true, true, R"(, "actor_learning_rate": 0.001, "critic_learning_rate": 0.001)", true, false});
        variants.push_back({"gru, shared blocks", "gru", true, false, R"(, "actor_learning_rate": 0.001, "critic_learning_rate": 0.001)", true, false});
        variants.push_back({"memory of the actor alone", "lstm", false, true, "", false, false});
    }
    return variants;
}

std::string Named(bool team, Variant const& variant) { return (team ? "team, " : "one agent, ") + variant.name; }

void TestSameAsAlone(bool team)
{
    constexpr int Updates = 4;
    for (Variant const& variant : Variants(team))
    {
        Project const project(team, variant);
        std::vector<std::string> alone;
        {
            Trainee learner(project);
            Games const games(project);
            for (int update = 0; update < Updates; ++update)
            {
                if (update == 2)
                {
                    learner.RestartEpisodes();
                    games.Reset();
                }
                learner.PlayAlone(games.Some());
                alone.push_back(learner.State());
            }
        }
        Check(alone.front() != alone.back(), Named(team, variant) + ": the updates change the learner");
        for (std::vector<std::size_t> const& shares : {std::vector<std::size_t>{8}, {4, 4}, {2, 2, 2, 2}, {1, 5, 2}})
        {
            Trainee learner(project);
            Games const games(project);
            Crew crew(project, shares);
            bool same = true;
            for (int update = 0; update < Updates; ++update)
            {
                if (update == 2)
                {
                    // On the side of the learner with 2 collectors, on theirs with the others.
                    if (shares.size() == 2) learner.RestartEpisodes();
                    games.Reset();
                }
                std::vector<std::string> const segments = crew.Collect(learner, games, update == 2 && shares.size() != 2);
                learner.Sharing().Merge(Views(segments));
                learner.Update();
                same = same && learner.State() == alone[static_cast<std::size_t>(update)];
            }
            Check(same, Named(team, variant) + ": " + std::to_string(shares.size()) + " collectors give the learner that plays alone");
        }
    }
}

/** @brief A learner may play a rollout itself between two that others play. */
void TestMixed(bool team)
{
    Variant const variant = Variants(team)[3];
    Project const project(team, variant);
    Trainee alone(project);
    Trainee mixed(project);
    Games const ofAlone(project);
    Games const ofMixed(project);
    Crew crew(project, {3, 5});
    for (int update = 0; update < 4; ++update)
    {
        alone.PlayAlone(ofAlone.Some());
        if (update % 2 == 0)
        {
            mixed.PlayAlone(ofMixed.Some());
            continue;
        }
        mixed.Sharing().Merge(Views(crew.Collect(mixed, ofMixed)));
        mixed.Update();
    }
    Check(alone.State() == mixed.State(), Named(team, variant) + ": rollouts of the learner and of collectors, in turn");
}

/** @brief A checkpoint in the middle, read by a new learner: training goes on as if it had not stopped. */
void TestResume(bool team, Variant const& variant)
{
    Project const project(team, variant);
    Trainee whole(project);
    Games const games(project);
    for (int update = 0; update < 2; ++update) whole.PlayAlone(games.Some());
    std::string const saved = ContentOf(whole.Save("middle.ppokit"));
    Check(saved.find("environment_rng 8") != std::string::npos, Named(team, variant) + ": the checkpoint holds the generators");
    Trainee resumed(project);
    resumed.Load(Scratch() / "middle.ppokit");
    Check(ContentOf(resumed.Save("again.ppokit")) == saved, Named(team, variant) + ": read and saved again, the same bytes");
    // A resumed training starts new episodes: so does the other, to compare.
    whole.RestartEpisodes();
    games.Reset();
    Games const others(games);
    whole.PlayAlone(games.Some());
    resumed.PlayAlone(others.Some());
    Check(ContentOf(whole.Save("whole.ppokit")) == ContentOf(resumed.Save("resumed.ppokit")), Named(team, variant) + ": a resumed training is the same");

    // The key given to a trained project, and taken from one.
    Project const without(team, variant, false);
    Trainee before(without);
    Games const old(without);
    before.PlayAlone(old.Some());
    fs::path const keyless = before.Save("keyless.ppokit");
    Check(ContentOf(keyless).find("environment_rng") == std::string::npos, Named(team, variant) + ": without the key, nothing in the checkpoint");
    Trainee given(project);
    old.Reset();
    given.PlayAlone(old.Some());
    given.Load(keyless);
    Trainee twin(project);
    twin.Load(keyless);
    std::string const first = ContentOf(given.Save("given.ppokit"));
    Check(first == ContentOf(twin.Save("twin.ppokit")), Named(team, variant) + ": the generators given to a trained project depend on it alone");
    Check(first.compare(0, ContentOf(keyless).size(), ContentOf(keyless)) == 0, Named(team, variant) + ": all the rest is as saved");
    given.RestartEpisodes();
    old.Reset();
    given.PlayAlone(old.Some());
    Trainee kept(without);
    std::string const untouched = ContentOf(kept.Save("kept.ppokit"));
    Refused([&] { kept.Load(Scratch() / "middle.ppokit"); }, "put \"random\": \"per_environment\" back", Named(team, variant) + ": the key taken away");
    Check(ContentOf(kept.Save("kept.ppokit")) == untouched, Named(team, variant) + ": the refusal changes nothing");
}

/** @brief Neighbouring seeds, environments and updates give other generators, none of them that of the learner. */
void TestGenerators()
{
    std::vector<std::uint32_t> firsts;
    for (std::uint32_t seed = 0; seed < 20; ++seed)
    {
        firsts.push_back(std::mt19937(seed)());
        for (std::size_t environment = 0; environment < 20; ++environment)
            for (std::uint64_t update = 0; update < 3; ++update)
                firsts.push_back(graph::EnvironmentGenerator(seed, update, environment)());
    }
    std::sort(firsts.begin(), firsts.end());
    Check(std::unique(firsts.begin(), firsts.end()) == firsts.end(), "generators do not collide");
    // Of every platform: the standard defines both std::seed_seq and std::mt19937.
    Check(graph::EnvironmentGenerator(1, 0, 0)() == 1118596429U, "the first draw of environment 0 for seed 1 (computed apart, in Python)");
}

/** @brief Writes `value` at `at`, then seals the message again. */
template<typename Number>
std::string Forged(std::string bytes, std::size_t at, Number value)
{
    std::memcpy(&bytes[at], &value, sizeof value);
    std::uint64_t const digest = ppokit::collection::Digest(bytes.data(), bytes.size() - ppokit::collection::DigestSize);
    std::memcpy(&bytes[bytes.size() - ppokit::collection::DigestSize], &digest, sizeof digest);
    return bytes;
}

void TestRefusals(bool team)
{
    for (Variant const& variant : {Variants(team)[1], Variants(team)[2]})
    {
        std::string const name = Named(team, variant) + ": ";
        Project const project(team, variant);
        Trainee learner(project);
        Games const games(project);
        learner.PlayAlone(games.Some());
        Crew crew(project, {3, 5});
        Games const early(games);
        std::vector<std::string> const late = crew.Collect(learner, early);
        learner.PlayAlone(games.Some());
        std::string const before = learner.State();
        Games const twin(games);
        std::vector<std::string> const sound = crew.Collect(learner, games);

        auto const refused = [&](std::vector<std::string> const& segments, std::string const& part, std::string const& what) {
            Refused([&] { learner.Sharing().Merge(Views(segments)); }, part, name + what);
            Check(learner.State() == before, name + what + ": the learner is as before");
        };
        refused({}, "environment 0 is missing", "no segment");
        refused({sound[0]}, "environment 0 is missing", "the first environments missing");
        refused({sound[1]}, "environment 3 is missing", "the last environments missing");
        refused({sound[0], sound[1], sound[1]}, "given twice", "a segment given twice");
        refused(late, "the policy of update 1", "the segments of an earlier update");
        refused({sound[0], std::string(learner.Sharing().Snapshot(0, 3))}, "another kind of message", "a snapshot in place of a segment");
        refused({sound[0], ""}, "cut short", "an empty segment");
        refused({sound[0], std::string(sound[1].size(), '\0')}, "not the steps", "zeros");
        refused({sound[0], Forged(sound[1], 8, std::uint32_t{2})}, "version 2", "a later format");
        refused({sound[0], Forged(sound[1], 16, std::uint64_t{1})}, "another project", "other networks");
        refused({sound[0], Forged(sound[1], 32, std::uint64_t{1})}, "but another one", "another policy of the same update");
        refused({sound[0], Forged(sound[1], 40, std::uint32_t{9})}, "9 environments", "a rollout of another size");
        refused({sound[0], Forged(sound[1], 48, std::uint32_t{0xFFFFFFFFU})}, "environments 0 to", "a range that overflows");
        refused({sound[0], Forged(sound[1], 52, std::uint32_t{7})}, "another project", "other steps");
        refused({sound[0], Forged(sound[1], 48, std::uint32_t{4})}, "given twice", "ranges that overlap");

        // The first observation: after the header and the first bytes of the steps.
        std::size_t const firstFloat = ppokit::collection::HeaderSize + (team ? 3 + 2 + TeamCapacity : 1);
        for (float const value : {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity()})
        {
            refused({sound[0], Forged(sound[1], firstFloat, value)}, "not finite", "a number that is not one");
        }
        refused({sound[0], Forged(sound[1], ppokit::collection::HeaderSize + (team ? 3 : 0), std::uint8_t{3})}, "unknown end", "an unknown end of step");

        // Cut or damaged anywhere.
        std::mt19937 draw(5);
        for (int attempt = 0; attempt < 60; ++attempt)
        {
            std::string bytes = sound[1];
            bytes.resize(draw() % bytes.size());
            Refused([&] { learner.Sharing().Merge({sound[0], bytes}); }, "segment: ", name + "a segment cut short");
        }
        std::size_t const header = ppokit::collection::HeaderSize;
        for (std::size_t attempt = 0; attempt < header + 200; ++attempt)
        {
            std::string bytes = sound[1];
            std::size_t const at = attempt < header ? attempt : draw() % bytes.size();
            bytes[at] = static_cast<char>(static_cast<unsigned char>(bytes[at]) ^ static_cast<unsigned char>(1U << draw() % 8));
            Refused([&] { learner.Sharing().Merge({sound[0], bytes}); }, "segment: ", name + "a flipped bit at byte " + std::to_string(at));
        }
        Check(learner.State() == before, name + "after all of them, the learner is as before");

        // The snapshots, on the collector's side.
        std::string const snapshot(learner.Sharing().Snapshot(0, 3));
        auto const collector = algorithms::MakeCollector(project.Setup(3));
        Refused([&] { collector->Load(snapshot.substr(0, snapshot.size() / 2)); }, "damaged", name + "a snapshot cut short");
        Refused([&] { collector->Load(sound[1]); }, "another kind", name + "a segment in place of a snapshot");
        Refused([&] { collector->Load(learner.Sharing().Snapshot(0, 4)); }, "of 4 environments", name + "a snapshot of other environments");
        Refused([&] { collector->Load(Forged(snapshot, header, std::numeric_limits<float>::quiet_NaN())); }, "not finite", name + "a weight that is not a number");
        Refused([&] { collector->Act(nullptr, nullptr, nullptr); }, "after a snapshot", name + "acting before a snapshot");
        std::string const played = Play(*collector, snapshot, twin.Some(0, 3));
        Refused([&] { collector->Act(nullptr, nullptr, nullptr); }, "before the collection is full", name + "acting after the last step");
        Check(!played.empty() && std::string(collector->Segment()) == played, name + "a segment may be asked for again");

        // Other networks: the digest of the header is that of the project.
        Variant wider = variant;
        wider.memory = variant.memory.empty() ? "gru" : "";
        wider.normalizes = false;
        Project const other(team, wider);
        auto const stranger = algorithms::MakeCollector(other.Setup(3));
        Refused([&] { stranger->Load(snapshot); }, "another project", name + "the snapshot of other networks");

        learner.Sharing().Merge(Views(sound));
        Refused([&] { learner.Sharing().Merge(Views(sound)); }, "update boundary", name + "a second merge");
        learner.Update();
        Check(learner.State() != before, name + "the sound segments are then taken");
    }
}

/** @brief An update that fails after a merge: what is saved is the last completed one. */
void TestFailedUpdate(bool team, std::size_t index)
{
    Variant const variant = Variants(team)[index];
    std::string const name = Named(team, variant) + ": ";
    Project const project(team, variant);
    Trainee learner(project);
    Games const games(project);
    learner.PlayAlone(games.Some());
    std::string const saved = ContentOf(learner.Save("good.ppokit"));
    auto const collector = algorithms::MakeCollector(project.Setup(Environments));
    collector->Load(learner.Sharing().Snapshot(0, Environments));
    std::vector<Game*> const all = games.Some();
    Buffers buffers(all);
    while (!collector->Full())
    {
        collector->Act(buffers.observations.data(), buffers.available.data(), buffers.actions.data());
        StepAll(all, buffers);
        // Finite, and too large for the sum of an episode.
        for (Game* const game : all) std::fill(game->rewards.begin(), game->rewards.end(), team ? 3e38 : 1.7e308);
        collector->Observe(buffers.observations.data(), buffers.available.data(), buffers.rewards.data(), buffers.ends.data());
        GoOn(all);
    }
    learner.Sharing().Merge({collector->Segment()});
    Refused([&] { learner.Update(); }, "finite", name + "an update that cannot be");
    Check(ContentOf(learner.Save("failed.ppokit")) == saved, name + "a failed update after a merge saves the last completed one");
}

/** @brief The diagnostics of a team do not depend on who played. */
void TestDiagnostics()
{
    for (Variant const& variant : {Variants(true)[1], Variants(true)[3], Variants(true)[5]})
    {
        Project const project(true, variant);
        runtime::TeamDiagnostics ofAlone(project.task, 2, "a,a,b,b", "1,2,3,4", true);
        runtime::TeamDiagnostics ofShared(project.task, 2, "a,a,b,b", "1,2,3,4", true);
        Trainee alone(project);
        Trainee shared(project);
        alone.SetDiagnostics(&ofAlone);
        shared.SetDiagnostics(&ofShared);
        Games const first(project);
        Games const second(project);
        Crew crew(project, {3, 5});
        for (int update = 0; update < 4; ++update)
        {
            alone.PlayAlone(first.Some());
            shared.Sharing().Merge(Views(crew.Collect(shared, second)));
            shared.Update();
            Check(alone.Diagnose(ofAlone) == shared.Diagnose(ofShared), Named(true, variant) + ": the same diagnostics at update " + std::to_string(update + 1));
        }
        Check(alone.State() == shared.State(), Named(true, variant) + ": and the same training");
        alone.SetDiagnostics(nullptr);
        shared.SetDiagnostics(nullptr);
    }
}

void TestPlans()
{
    auto const plan = [](std::string const& keys) { return schema::ParseTrainingPlan(R"({ "schema": "ppokit.train/1")" + keys + " }", "training.json"); };
    Check(!plan("").randomPerEnvironment && plan(R"(, "random": "per_environment")").randomPerEnvironment
            && plan(R"(, "algorithm": "mappo", "random": "per_environment")").randomPerEnvironment,
        "the key asks for a generator per environment, with PPO and MAPPO");
    for (std::string const algorithm : {"dqn", "sac", "imitation"})
    {
        Refused([&] { (void)plan(R"(, "algorithm": ")" + algorithm + R"(", "random": "per_environment")"); }, "\"" + algorithm + "\" draws from one generator only",
            "the key with " + algorithm);
    }
    for (std::string const value : {R"("shared")", "true", "null", "1"})
    {
        Refused([&] { (void)plan(R"(, "random": )" + value); }, "training.json: random: expected \"per_environment\"", "the key with " + value);
    }

    Variant const plain = Variants(false).front();
    Project const without(false, plain, false);
    auto const learner = algorithms::MakeSingleAgent(without.Setup());
    Check(learner->Sharing() == nullptr, "without the key, a learner shares nothing");
    Refused([&] { (void)algorithms::MakeCollector(without.Setup(2)); }, "\"random\": \"per_environment\"", "a collector without the key");
    Project const with(false, plain);
    Refused([&] { (void)algorithms::MakeCollector(with.Setup(0)); }, "0 environments", "a collector of nothing");
    Refused([&] { (void)algorithms::MakeCollector(with.Setup(9)); }, "9 environments", "a collector of more than there are");
    Refused([&] { (void)algorithms::MakeSingleAgent(with.Setup())->Sharing()->Snapshot(7, 2); }, "of a learner of 8", "environments the learner does not have");
}

/** @brief The rows of a pass, alone or in any company, bit for bit. */
class Company final
{
public:
    Company(graph::Graph graph, std::vector<graph::InputSlice> slices, std::size_t size, std::string name)
        : graph_(std::move(graph)), inputs_(std::move(slices), size), size_(size), name_(std::move(name))
    {
        std::mt19937 draw(3);
        graph_.Initialize(draw);
        graph_.Reserve(Rows);
        inputs_.Reserve(Rows);
        observations_.resize(Rows * size);
        states_.resize(Rows * graph_.StateSize());
        std::uniform_real_distribution<float> value(-1.5F, 1.5F);
        for (float& each : observations_) each = value(draw);
        for (float& each : states_) each = value(draw);
        for (graph::NodeId node = 0; node < graph_.NodeCount(); ++node)
        {
            if (dynamic_cast<graph::DynamicRangeNode*>(&graph_.At(node)) == nullptr) continue;
            // The block refuses limits that are not in order: those of the fixture follow the value they bound.
            for (auto row = observations_.begin(); row != observations_.end(); row += static_cast<std::ptrdiff_t>(size))
                std::sort(row, row + static_cast<std::ptrdiff_t>(size));
        }
    }

    void Verify()
    {
        std::vector<std::string> alone;
        for (std::size_t row = 0; row < Rows; ++row) alone.push_back(Pass({row}).front());
        bool same = true;
        std::mt19937 draw(7);
        for (std::size_t rows = 1; rows <= Rows; ++rows)
        {
            std::vector<std::size_t> chosen(Rows);
            for (std::size_t row = 0; row < Rows; ++row) chosen[row] = row;
            std::shuffle(chosen.begin(), chosen.end(), draw);
            chosen.resize(rows);
            std::vector<std::string> const together = Pass(chosen);
            for (std::size_t row = 0; row < rows; ++row) same = same && together[row] == alone[chosen[row]];
        }
        Check(same, name_ + ": a row does not depend on the others of its pass");
    }

private:
    static constexpr std::size_t Rows = 19;

    /** @brief The bits of the outputs and of the next state of each row. */
    std::vector<std::string> Pass(std::vector<std::size_t> const& chosen)
    {
        std::vector<float const*> rows;
        std::vector<float const*> states;
        for (std::size_t const row : chosen)
        {
            rows.push_back(observations_.data() + row * size_);
            states.push_back(states_.data() + row * graph_.StateSize());
        }
        if (graph_.StateSize() != 0) graph_.BindStates(states.data());
        graph_.Forward(inputs_.BindRows(rows.data(), rows.size()), rows.size());
        std::vector<std::string> bits(chosen.size());
        std::vector<float> next(graph_.StateSize());
        for (std::size_t row = 0; row < chosen.size(); ++row)
        {
            for (std::size_t output = 0; output < graph_.OutputCount(); ++output)
            {
                std::size_t const width = graph_.OutputShape(output).width;
                bits[row].append(reinterpret_cast<char const*>(graph_.Output(output).values + row * width), width * sizeof(float));
            }
            if (!next.empty())
            {
                graph_.ReadStates(row, next.data());
                bits[row].append(reinterpret_cast<char const*>(next.data()), next.size() * sizeof(float));
            }
        }
        return bits;
    }

    graph::Graph graph_;
    graph::InputBinder inputs_;
    std::size_t size_;
    std::string name_;
    std::vector<float> observations_;
    std::vector<float> states_;
};

/** @brief Both networks of a project, whatever its blocks. */
void VerifyNetworks(schema::TaskSchema const& task, schema::BlockGraphSchema const& graphs, std::string const& name)
{
    Company(schema::BuildGraph(graphs.actor), schema::MakeInputSlices(graphs.actor, "actor", task), task.observation.size, name + ", actor").Verify();
    if (task.critic)
    {
        Company(schema::BuildGraph(graphs.critic), schema::MakeCriticInputSlices(graphs.critic, task), task.critic->size, name + ", critic").Verify();
    }
    else
    {
        Company(schema::BuildGraph(graphs.critic), schema::MakePolicyLayout(graphs, task).criticInputs, task.observation.size + task.actionSize,
            name + ", critic").Verify();
    }
}

/** @brief A file of a project; a template has a name to fill in. */
std::string ProjectFile(fs::path const& file)
{
    std::ifstream in(file, std::ios::binary);
    std::string text{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
    constexpr char const* Name = "@NAME@";
    for (std::size_t at = text.find(Name); at != std::string::npos; at = text.find(Name)) text.replace(at, std::strlen(Name), "sample");
    return text;
}

/** @brief A network without its pictures, whose libraries are not built here. */
std::string WithoutPictures(std::string const& text)
{
    nlohmann::json network = nlohmann::json::parse(text);
    network.erase("components");
    network.erase("observers");
    return network.dump();
}

void TestRowsAlone()
{
    // The networks people run: those of every example and of every project PPOStudio writes.
    std::size_t projects = 0;
    for (fs::path const& folder : {fs::path(PPOKIT_SOURCE_DIR) / "examples", fs::path(PPOKIT_SOURCE_DIR) / "Tools/new/templates",
             fs::path(PPOKIT_SOURCE_DIR) / "tests/fixtures"})
    {
        for (fs::directory_entry const& entry : fs::recursive_directory_iterator(folder))
        {
            fs::path const task = entry.path().parent_path() / "task.json";
            if (entry.path().filename() != "network.json" || !fs::exists(task)) continue;
            schema::TaskSchema const read = schema::ParseTaskSchema(ProjectFile(task), "task.json");
            std::string const network = WithoutPictures(ProjectFile(entry.path()));
            if (network.find("component:") != std::string::npos) continue;
            VerifyNetworks(read, schema::ParseBlockGraph(network, "network.json", read), entry.path().parent_path().string());
            ++projects;
        }
    }
    Check(projects > 10, "the networks of the examples were read");
    // The other blocks, at widths that leave a remainder to every size of vector.
    for (int const width : {2, 3, 7, 8, 15, 17, 33})
    {
        std::string const w = std::to_string(width);
        std::string const activation = width % 2 == 0 ? "gelu" : "leaky_relu";
        schema::TaskSchema const task = schema::ParseTaskSchema(TaskText(false, Variant{}), "task.json");
        std::string const inputs = R"("state": { "type": "input", "from": "observation.state" }, "others": { "type": "input", "from": "observation.others" },
            "allowed": { "type": "input", "from": "observation.allowed" }, "screen": { "type": "input", "from": "observation.screen" },)";
        std::string const body = R"("wide": { "type": "dense", "width": )" + w + R"(, "activation": ")" + activation + R"(" },
            "norm": { "type": "layer_norm" }, "again": { "type": "dense", "width": )" + w + R"(, "activation": "tanh" }, "sum": { "type": "add" },
            "line": { "type": "conv1d", "channels": 1, "filters": 3, "kernel": 3, "activation": "relu" },
            "grid": { "type": "conv2d", "channels": 1, "height": 3, "width": 3, "filters": 2, "kernel": 2, "stride": 1, "activation": "relu" },
            "pool": { "type": "pool2d", "channels": 2, "height": 2, "width": 2, "kernel": 2, "stride": 1, "mode": "max" },
            "each": { "type": "entity_encoder", "width": )" + w + R"(, "activation": "tanh" }, "talk": { "type": "set_attention" },
            "query": { "type": "dense", "width": )" + w + R"(, "activation": "tanh" }, "attend": { "type": "masked_attention" },
            "highest": { "type": "masked_pool", "mode": "max" }, "average": { "type": "masked_pool", "mode": "mean" },
            "all": { "type": "concat" }, "gru": { "type": "gru", "width": )" + w + R"( }, "lstm": { "type": "lstm", "width": )" + w + R"( },
            "deep": { "type": "mlp", "layers": 2, "width": )" + w + R"(, "activation": "elu" },)";
        std::string const edges = R"(["state", "wide"], ["wide", "norm"], ["norm", "again"], ["wide", "sum.in1"], ["again", "sum.in2"], ["screen", "line"],
            ["screen", "grid"], ["grid", "pool"], ["others", "each"], ["each", "talk"], ["state", "query"], ["query", "attend.query"], ["talk", "attend.set"],
            ["talk", "highest"], ["each", "average"], ["sum", "all.in1"], ["line", "all.in2"], ["pool", "all.in3"], ["attend", "all.in4"],
            ["highest", "all.in5"], ["average", "all.in6"], ["allowed", "all.in7"], ["all", "gru"], ["gru", "lstm"], ["lstm", "deep"])";
        std::string const network = R"({ "schema": "ppokit.graph/2", "actor": { "nodes": {)" + inputs + body
            + R"("move": { "type": "gaussian_head" }, "press": { "type": "bernoulli_head" }, "pick": { "type": "categorical_head" } }, "edges": [)" + edges
            + R"(, ["deep", "move"], ["deep", "press"], ["deep", "pick"] ] }, "critic": { "nodes": {)" + inputs + body
            + R"("value": { "type": "value" } }, "edges": [)" + edges + R"(, ["deep", "value"] ] } })";
        VerifyNetworks(task, schema::ParseBlockGraph(network, "network.json", task), "every block, width " + w);
    }
}

/** @brief Not a test: how large the messages are and what they cost (--measure). */
void Measure()
{
    constexpr std::size_t Observed = 480;
    using Clock = std::chrono::steady_clock;
    auto const since = [](Clock::time_point start) { return std::chrono::duration<double, std::milli>(Clock::now() - start).count(); };
    for (std::string const features : {"64", "480"})
    {
        std::string const block = features == "480" ? R"("seen")" : R"("summary")";
        schema::TaskSchema const task = schema::ParseTaskSchema(R"({ "schema": "ppokit.task/1", "name": "large", "namespace": "large", "agents": { "min": 1, "max": 6 },
            "observation": { "seen": { "size": 480 } }, "critic": { "own": { "size": )" + features + R"( }, "mean": { "size": )" + features + R"( },
            "max": { "size": )" + features + R"( }, "living": { "size": 1 }, "team": { "size": 1 } },
            "actions": { "move": { "head": "gaussian", "names": ["x", "y", "z", "t"], "bounds": [-1, 1], "map": "clip" } }, "rewards": { "R": { "label": "r" } } })", "task.json");
        schema::BlockGraphSchema const graphs = schema::ParseBlockGraph(R"({ "schema": "ppokit.graph/2", "actor": { "nodes": {
            "seen": { "type": "input", "from": "observation.seen" }, "summary": { "type": "dense", "width": 64, "activation": "tanh" },
            "trunk": { "type": "mlp", "layers": 2, "width": 256, "activation": "tanh" }, "move": { "type": "gaussian_head" } },
            "edges": [ ["seen", "summary"], ["summary", "trunk"], ["trunk", "move"] ] }, "critic": { "nodes": {
            "own": { "type": "input", "from": "critic.own" }, "mean": { "type": "input", "from": "critic.mean" }, "max": { "type": "input", "from": "critic.max" },
            "living": { "type": "input", "from": "critic.living" }, "team": { "type": "input", "from": "critic.team" }, "all": { "type": "concat" },
            "trunk": { "type": "mlp", "layers": 2, "width": 256, "activation": "tanh" }, "value": { "type": "value" } }, "edges": [ ["own", "all.in1"],
            ["mean", "all.in2"], ["max", "all.in3"], ["living", "all.in4"], ["team", "all.in5"], ["all", "trunk"], ["trunk", "value"] ] },
            "team_critic": { "features": )" + block + R"(, "own": "critic.own", "mean": "critic.mean", "max": "critic.max",
            "living_fraction": "critic.living", "team_fraction": "critic.team" } })", "network.json", task);
        schema::TrainingPlan const plan = schema::ParseTrainingPlan(R"({ "schema": "ppokit.train/1", "random": "per_environment", "ppo": { "environments": 16,
            "rollout_steps": 16384, "minibatch": 1024, "epochs": 1 } })", "training.json");
        algorithms::AlgorithmSetup setup{task, graphs, plan, {}, 0};
        auto const learner = algorithms::MakeTeam(setup);
        setup.collects = 16;
        auto const collector = algorithms::MakeCollector(setup);
        std::vector<std::vector<float>> observations(16, std::vector<float>(6 * Observed));
        std::vector<std::vector<float>> actions(16, std::vector<float>(6 * 4));
        std::vector<std::uint8_t> const available{1, 1, 1, 0, 0, 0};
        std::vector<double> const rewards(6, 0.1);
        std::vector<float const*> seen;
        std::vector<float*> acted;
        for (std::vector<float> const& each : observations) seen.push_back(each.data());
        for (std::vector<float>& each : actions) acted.push_back(each.data());
        std::vector<std::uint8_t const*> const present(16, available.data());
        std::vector<double const*> const paid(16, rewards.data());
        std::mt19937 draw(1);
        std::cout << "critic reads " << features << " values per agent" << std::endl;
        for (int round = 0; round < 2; ++round)
        {
            Clock::time_point start = Clock::now();
            std::string const snapshot(learner->Sharing()->Snapshot(0, 16));
            double const wrote = since(start);
            start = Clock::now();
            collector->Load(snapshot);
            std::cout << "  snapshot " << snapshot.size() << " bytes, written in " << wrote << " ms, loaded in " << since(start) << " ms\n";
            start = Clock::now();
            int step = 0;
            while (!collector->Full())
            {
                for (std::vector<float>& each : observations)
                    for (float& value : each) value = static_cast<float>(draw() % 2001) / 1000.F - 1.F;
                if (step == 0) start = Clock::now();
                collector->Act(seen.data(), present.data(), acted.data());
                for (std::vector<float>& each : observations)
                    for (float& value : each) value *= 0.5F;
                std::vector<runtime::StepEnd> const ends(16, ++step % 100 == 0 ? runtime::StepEnd::Terminated : runtime::StepEnd::Running);
                collector->Observe(seen.data(), present.data(), paid.data(), ends.data());
            }
            double const played = since(start);
            start = Clock::now();
            std::string const other(collector->Segment());
            std::cout << "  segment where every next state differs " << other.size() << " bytes, written in " << since(start) << " ms, played in " << played << " ms\n";
            // The usual host: the state after a step is the one the next step acts on.
            collector->Load(snapshot);
            step = 0;
            while (!collector->Full())
            {
                collector->Act(seen.data(), present.data(), acted.data());
                for (std::vector<float>& each : observations)
                    for (float& value : each) value = static_cast<float>(draw() % 2001) / 1000.F - 1.F;
                std::vector<runtime::StepEnd> const ends(16, ++step % 100 == 0 ? runtime::StepEnd::Terminated : runtime::StepEnd::Running);
                collector->Observe(seen.data(), present.data(), paid.data(), ends.data());
            }
            start = Clock::now();
            std::string const segment(collector->Segment());
            double const encoded = since(start);
            start = Clock::now();
            learner->Sharing()->Merge({segment});
            double const merged = since(start);
            start = Clock::now();
            learner->Update();
            std::cout << "  segment " << segment.size() << " bytes, written in " << encoded << " ms, merged in " << merged << " ms; the update takes "
                      << since(start) << " ms" << std::endl;
        }
    }
}

} // namespace

int main(int count, char const* const* arguments)
{
    if (count > 1 && std::string(arguments[1]) == "--measure")
    {
        Measure();
        return 0;
    }
    try
    {
        TestGenerators();
        TestPlans();
        TestRowsAlone();
        for (bool const team : {false, true})
        {
            TestSameAsAlone(team);
            TestMixed(team);
            TestResume(team, Variants(team)[1]);
            if (team) TestResume(true, Variants(true)[5]);
            TestRefusals(team);
            TestFailedUpdate(team, 1);
            if (team) TestFailedUpdate(team, 5);
        }
        TestDiagnostics();
    }
    catch (std::exception const& error)
    {
        std::cerr << "FAILED: " << error.what() << '\n';
        ++failures;
    }
    fs::remove_all(Scratch());
    std::cout << (failures == 0 ? "All shared collection tests passed\n" : "Some shared collection tests failed\n");
    return failures == 0 ? 0 : 1;
}
