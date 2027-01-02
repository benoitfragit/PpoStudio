// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The team learner of the shared graph backend: its critic input, its schema section,
 *        and the team ABI of ppokit_graph_network on a declarative project (tests/fixtures/team_graph).
 *
 * Episodes of the fixture have three rows: agents 0 and 1 are present, agent 1 is destroyed
 * half-way, row 2 never holds an agent. The checks: the critic input of each member
 * (TeamCriticBuilder), membership and absent rows, updates, resuming bit for bit from a
 * saved training state, the policy file, and errors in words.
 */
#include "ppokit/graph/team_graph_learner.hpp"
#include "ppokit/network/network_library.hpp"
#include "ppokit/schema/block_graph_schema.hpp"
#include "ppokit/schema/task_schema.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <locale>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace ppokit;

constexpr std::size_t Capacity = 3;
constexpr std::size_t ObservationSize = 2;
constexpr int EpisodeSteps = 6;
constexpr int DestroyedAt = 3;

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

std::string TextOf(std::filesystem::path const& path)
{
    std::ifstream in(path, std::ios::binary);
    return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

std::filesystem::path const Fixture{PPOKIT_TEAM_GRAPH_PROJECT};

/** @brief Own row, mean and max over the living, fractions over the capacity; absent rows zero. */
void CriticInputOfEachMember()
{
    auto const task = schema::LoadTaskSchema(Fixture / "task.json");
    auto const graphs = schema::LoadBlockGraph(Fixture / "network.json", task);
    Check(graphs.teamCritic.has_value() && graphs.teamCritic->features == "embed" && graphs.teamCritic->width == 4,
        "team_critic: the section is read with the width of its actor block");
    graph::TeamCriticBuilder builder(*graphs.teamCritic, *task.critic, Capacity);
    std::array<float, Capacity * 4> const features{1.F, -2.F, 3.F, 0.5F, 3.F, 4.F, -1.F, 0.5F, 9.F, 9.F, 9.F, 9.F};
    std::vector<float> critics(Capacity * task.critic->size, 7.F);
    builder.Build(features.data(), {true, true, false}, {true, true, false}, critics.data());
    std::vector<float> const expectedFirst{1.F, -2.F, 3.F, 0.5F, 2.F, 1.F, 1.F, 0.5F, 3.F, 4.F, 3.F, 0.5F,
        2.F / 3.F, 2.F / 3.F};
    std::vector<float> const first(critics.begin(), critics.begin() + 14);
    Check(first == expectedFirst, "team critic: own row, team mean and max, living and team fractions");
    Check(std::all_of(critics.begin() + 28, critics.end(), [](float value) { return value == 0.F; }),
        "team critic: the row of an absent agent is zero");

    builder.Build(features.data(), {true, true, false}, {true, false, false}, critics.data());
    std::vector<float> const second(critics.begin() + 14, critics.begin() + 28);
    std::vector<float> const expectedSecond{0.F, 0.F, 0.F, 0.F, 1.F, -2.F, 3.F, 0.5F, 1.F, -2.F, 3.F, 0.5F,
        1.F / 3.F, 2.F / 3.F};
    Check(second == expectedSecond, "team critic: a destroyed member keeps the team's context, not its own row");

    builder.Build(features.data(), {true, true, false}, {false, false, false}, critics.data());
    std::vector<float> const none(critics.begin(), critics.begin() + 14);
    std::vector<float> expectedNone(14, 0.F);
    expectedNone[13] = 2.F / 3.F;
    Check(none == expectedNone, "team critic: with nobody alive, mean and max are 0, not -infinity");
}

/** @brief Parses the fixture's network.json after text replacements, returning the error or "". */
std::string SchemaError(std::vector<std::pair<std::string, std::string>> const& replacements)
{
    std::string text = TextOf(Fixture / "network.json");
    for (auto const& [from, to] : replacements)
    {
        std::size_t const at = text.find(from);
        if (at == std::string::npos)
        {
            return "fixture text not found: " + from;
        }
        text.replace(at, from.size(), to);
    }
    try
    {
        auto const task = schema::LoadTaskSchema(Fixture / "task.json");
        (void)schema::ParseBlockGraph(text, "network.json", task);
    }
    catch (schema::SchemaError const& error)
    {
        return error.what();
    }
    return "";
}

void TeamCriticSchemaErrors()
{
    core::PpoSettings ppo;
    ppo.targetKl = 0.0125;
    Check(graph::TeamSettingsOf(ppo).targetKl == static_cast<float>(ppo.targetKl),
        "team learner: target KL from training settings reaches the hosted trainer");
    Check(Contains(SchemaError({{R"("features": "embed")", R"("features": "trunk")"}}), "vector of 8 values"),
        "team_critic: a features block of another width than the groups is refused");
    Check(Contains(SchemaError({{R"("features": "embed")", R"("features": "policy")"}}), "head"),
        "team_critic: a head cannot describe an agent");
    Check(Contains(SchemaError({{R"("max": "critic.team_max")", R"("max": "critic.team_mean")"}}), "already filled"),
        "team_critic: a group filled twice is refused");
    Check(Contains(SchemaError({{R"("own": "critic.own")", R"("own": "observation.line")"}}), "critic.<group>"),
        "team_critic: parts go to critic groups only");
    // A block read by the team critic alone is not an unused block.
    std::string const spare = SchemaError({{R"("embed": {)", R"("spare": { "type": "dense", "width": 4 }, "embed": {)"},
        {R"(["line", "embed"],)", R"(["line", "embed"], ["line", "spare"],)"},
        {R"("features": "embed")", R"("features": "spare")"}});
    Check(spare.empty(), "team_critic: its features block counts as read: " + spare);
    std::string const unread = SchemaError({{R"("embed": {)", R"("spare": { "type": "dense", "width": 4 }, "embed": {)"},
        {R"(["line", "embed"],)", R"(["line", "embed"], ["line", "spare"],)"}});
    Check(Contains(unread, "not used by any node"), "team_critic: another unread block is still refused");
}

/** @brief Larger critic groups are zero-padded only when the graph explicitly requests it. */
void PaddedTeamCritic()
{
    auto taskJson = nlohmann::ordered_json::parse(TextOf(Fixture / "task.json"));
    for (char const* group : {"own", "team_mean", "team_max"})
        taskJson["critic"][group]["size"] = 6;
    auto const task = schema::ParseTaskSchema(taskJson.dump(), "task.json");
    auto network = nlohmann::ordered_json::parse(TextOf(Fixture / "network.json"));
    bool refusedWithoutPadding = false;
    try { (void)schema::ParseBlockGraph(network.dump(), "network.json", task); }
    catch (schema::SchemaError const&) { refusedWithoutPadding = true; }
    Check(refusedWithoutPadding, "team critic: a wider group requires explicit padding");

    network["team_critic"]["pad_features"] = true;
    auto const graphs = schema::ParseBlockGraph(network.dump(), "network.json", task);
    Check(graphs.teamCritic && graphs.teamCritic->padFeatures, "team critic: explicit padding is parsed");
    graph::TeamCriticBuilder builder(*graphs.teamCritic, *task.critic, Capacity);
    std::array<float, Capacity * 4> const features{1.F, -2.F, 3.F, 0.5F, 3.F, 4.F, -1.F, 0.5F, 9.F, 9.F, 9.F, 9.F};
    std::vector<float> rows(Capacity * task.critic->size, 7.F);
    builder.Build(features.data(), {true, true, false}, {true, false, false}, rows.data());
    std::vector<float> const expected{0.F, 0.F, 0.F, 0.F, 0.F, 0.F,
        1.F, -2.F, 3.F, 0.5F, 0.F, 0.F, 1.F, -2.F, 3.F, 0.5F, 0.F, 0.F, 1.F / 3.F, 2.F / 3.F};
    Check(std::equal(expected.begin(), expected.end(), rows.begin() + task.critic->size),
        "team critic: destroyed member and padded pooled features retain the correct positions");
    Check(std::all_of(rows.begin() + 2 * task.critic->size, rows.end(), [](float value) { return value == 0.F; }),
        "team critic: absent rows remain zero with padding");

    taskJson["critic"]["own"]["size"] = 3;
    auto const narrow = schema::ParseTaskSchema(taskJson.dump(), "task.json");
    bool refusedNarrow = false;
    try { (void)schema::ParseBlockGraph(network.dump(), "network.json", narrow); }
    catch (schema::SchemaError const&) { refusedNarrow = true; }
    Check(refusedNarrow, "team critic: padding never truncates features");
}

/** @brief One synthetic team episode step: the present agents and their observations. */
struct TeamStep final
{
    std::array<float, Capacity * ObservationSize> observations{};
    std::array<std::uint8_t, Capacity> available{};
};

TeamStep StepOf(int episodeStep, int episode)
{
    TeamStep step;
    for (std::size_t agent = 0; agent < 2; ++agent)
    {
        step.observations[agent * ObservationSize] =
            std::sin(0.3F * static_cast<float>(episodeStep + 7 * episode) + static_cast<float>(agent));
        step.observations[agent * ObservationSize + 1] = 0.1F * static_cast<float>(episodeStep);
    }
    // Row 2 is never present: noise that must not matter.
    step.observations[2 * ObservationSize] = 1e6F;
    step.available = {1, static_cast<std::uint8_t>(episodeStep < DestroyedAt ? 1 : 0), 0};
    return step;
}

/** @brief Drives `learner` through team steps until `updates` more updates; returns every action. */
std::vector<float> Drive(network::TeamLearner& learner, int& clock, std::uint64_t updates,
    std::vector<PpokitUpdateStatistics>* statistics = nullptr)
{
    std::vector<float> actions;
    std::uint64_t const target = learner.Updates() + updates;
    while (learner.Updates() < target)
    {
        int const episode = clock / EpisodeSteps;
        int const episodeStep = clock % EpisodeSteps;
        TeamStep const now = StepOf(episodeStep, episode);
        std::array<float, Capacity> chosen{};
        chosen.fill(5.F);
        learner.Act(now.observations.data(), now.available.data(), chosen.data(), false);
        actions.insert(actions.end(), chosen.begin(), chosen.end());
        bool const last = episodeStep + 1 == EpisodeSteps;
        TeamStep const next = StepOf(episodeStep + 1, episode);
        std::array<double, Capacity> const rewards{0.5 + chosen[0], 0.5 - chosen[1], 1e9};
        bool const updated = learner.Observe(next.observations.data(), next.available.data(), rewards.data(),
            last ? PPOKIT_STEP_TRUNCATED : PPOKIT_STEP_RUNNING);
        if (updated && statistics != nullptr)
        {
            statistics->push_back(learner.Statistics());
        }
        ++clock;
    }
    return actions;
}

bool SameStatistics(PpokitUpdateStatistics const& a, PpokitUpdateStatistics const& b)
{
    return a.updates == b.updates && a.policyLoss == b.policyLoss && a.valueLoss == b.valueLoss
        && a.approximateKl == b.approximateKl && a.explainedVariance == b.explainedVariance
        && a.criticRows == b.criticRows && a.learnableRows == b.learnableRows;
}

/** @brief Scheduled probes work through the shared ABI and preserve training and resume. */
void ScheduledTeamProbes(std::filesystem::path const& folder,
    std::shared_ptr<network::NetworkLibrary const> const& library)
{
    std::filesystem::create_directories(folder);
    for (char const* name : {"task.json", "network.json"})
        std::filesystem::copy_file(Fixture / name, folder / name);
    auto training = nlohmann::ordered_json::parse(TextOf(Fixture / "training.json"));
    training["probes"] = {{"every", 4}};
    std::ofstream(folder / "training.json") << training.dump(2);
    network::TeamLearner probed(library, folder, 0);
    probed.SetDiagnostics(4, "lead,wing,wing", "A,B,C");
    Check(probed.Diagnostics().empty(), "MAPPO diagnostics absent before first update");
    network::TeamLearner plain(library, Fixture, 0);
    int clock = 0;
    int plainClock = 0;
    // Three 16-step rollouts end on a six-step episode boundary before saving.
    Check(Drive(probed, clock, 3) == Drive(plain, plainClock, 3) && probed.Probes().empty(),
        "team probes: unprobed updates match before the episode boundary");
    probed.Save(folder / "resume.ppokit", {});
    network::TeamLearner resumed(library, folder, 99);
    resumed.SetDiagnostics(4, "lead,wing,wing", "A,B,C");
    resumed.Load(folder / "resume.ppokit");
    int resumedClock = clock;
    auto const actions = Drive(probed, clock, 1);
    auto const plainActions = Drive(plain, plainClock, 1);
    auto const resumedActions = Drive(resumed, resumedClock, 1);
    Check(actions == plainActions && actions == resumedActions,
        "team probes: sampled actions match with probes and after resume");
    bool actor = false;
    bool critic = false;
    for (auto const& probe : probed.Probes())
    {
        actor = actor || (std::string(probe.network) == "actor" && probe.samples > 0);
        critic = critic || (std::string(probe.network) == "critic" && probe.samples > 0);
    }
    Check(actor && critic && !resumed.Probes().empty(),
        "team probes: actor and critic measurements appear on update four, including after resume");
    auto const measured = probed.Diagnostics();
    Check(!measured.empty() && resumed.Diagnostics() == measured, "MAPPO diagnostics survive absolute schedule after resume");
    auto const report = runtime::DecodeTeamReport(measured);
    Check(report.slots[0].identity == "A" && report.slots[2].members == 0
            && report.slots[1].active < report.slots[1].members, "identity and inactive team members");
    probed.Save(folder / "sampled.ppokit", folder / "sampled-policy.ppokit");
    plain.Save(folder / "plain.ppokit", folder / "plain-policy.ppokit");
    auto const withoutTimestamp = [&](char const* file) {
        auto header = artifacts::ReadArtifactHeader(folder / file);
        auto const text = TextOf(folder / file);
        header.created.clear();
        return artifacts::HeaderLine(header) + text.substr(text.find('\n') + 1);
    };
    Check(withoutTimestamp("plain.ppokit") == withoutTimestamp("sampled.ppokit")
            && withoutTimestamp("plain-policy.ppokit") == withoutTimestamp("sampled-policy.ppokit"),
        "MAPPO diagnostics leave checkpoint and policy bytes unchanged except for creation time");
    resumed.Load(folder / "resume.ppokit");
    Check(resumed.Diagnostics().empty(), "load withdraws a stale diagnostic sample");
    Drive(probed, clock, 1);
    Check(probed.Diagnostics().empty(), "MAPPO diagnostics cleared on unsampled update");
    Check(probed.Probes().empty(), "team probes: results are cleared on an unprobed update");
}

/**
 * @brief A host that resets its simulation between two rollouts (a curriculum stage) restarts
 *        the episode: the agents of the next step are a new team, larger or not.
 */
void RestartedEpisodeTakesANewTeam(std::shared_ptr<network::NetworkLibrary const> const& library)
{
    network::TeamLearner learner(library, Fixture, 0);
    int clock = 0;
    // One 16-step rollout ends four steps into a six-step episode: the episode is running.
    Drive(learner, clock, 1);
    TeamStep grown = StepOf(0, 0);
    grown.observations[2 * ObservationSize] = 0.25F;
    grown.available = {1, 1, 1};
    std::array<float, Capacity> chosen{};
    bool refused = false;
    try
    {
        learner.Act(grown.observations.data(), grown.available.data(), chosen.data(), false);
    }
    catch (std::exception const& error)
    {
        refused = Contains(error.what(), "appeared during an episode");
    }
    Check(refused, "team restart: without it, a new team is read as the running episode");

    learner.RestartEpisode();
    learner.Act(grown.observations.data(), grown.available.data(), chosen.data(), false);
    Check(chosen[2] != 0.F, "team restart: the third agent of the new team acts");
    bool midRolloutRefused = false;
    try
    {
        learner.RestartEpisode();
    }
    catch (std::exception const& error)
    {
        midRolloutRefused = Contains(error.what(), "update boundary");
    }
    Check(midRolloutRefused, "team restart: refused while a rollout is being collected");
    std::array<double, Capacity> const rewards{0.0, 0.0, 0.0};
    TeamStep shrunk = StepOf(1, 0);
    shrunk.available = {1, 0, 0};
    learner.Observe(shrunk.observations.data(), shrunk.available.data(), rewards.data(), PPOKIT_STEP_RUNNING);
    // Fifteen more steps of the three-member episode complete the rollout: three critic rows a
    // step, and one actor row for each living member (three at the first step, then one).
    for (int step = 1; step < 16; ++step)
    {
        learner.Act(shrunk.observations.data(), shrunk.available.data(), chosen.data(), false);
        learner.Observe(shrunk.observations.data(), shrunk.available.data(), rewards.data(), PPOKIT_STEP_RUNNING);
    }
    Check(learner.Updates() == 2 && learner.Statistics().criticRows == 48 && learner.Statistics().learnableRows == 18,
        "team restart: the new team's members train the critic, its living member the actor");
}

/**
 * @brief The second environment of the several-environments tests: another team (agents 1
 *        and 2, then all three from its second episode), other observations, shorter episodes.
 */
constexpr int OtherEpisodeSteps = 4;

TeamStep OtherStepOf(int episodeStep, int episode)
{
    TeamStep step;
    for (std::size_t agent = 0; agent < Capacity; ++agent)
    {
        step.observations[agent * ObservationSize] =
            std::cos(0.2F * static_cast<float>(episodeStep + 5 * episode) - static_cast<float>(agent));
        step.observations[agent * ObservationSize + 1] = 0.25F * static_cast<float>(episodeStep);
    }
    // Agent 2 is destroyed from the third step of each episode; agent 0 joins from the second episode.
    step.available = {static_cast<std::uint8_t>(episode >= 1 ? 1 : 0), 1,
        static_cast<std::uint8_t>(episodeStep < 2 ? 1 : 0)};
    return step;
}

/** @brief One scripted step of an environment: what it shows now, what it shows next, its rewards and end. */
struct ScriptedStep final
{
    TeamStep now;
    TeamStep next;
    std::array<double, Capacity> rewards{};
    runtime::StepEnd end = runtime::StepEnd::Running;
};

/** @brief Step `clock` of environment 0 (StepOf, six-step episodes) or 1 (OtherStepOf, four-step ones). */
ScriptedStep Scripted(std::size_t environment, int clock)
{
    int const length = environment == 0 ? EpisodeSteps : OtherEpisodeSteps;
    int const episode = clock / length;
    int const episodeStep = clock % length;
    bool const last = episodeStep + 1 == length;
    ScriptedStep step;
    step.now = environment == 0 ? StepOf(episodeStep, episode) : OtherStepOf(episodeStep, episode);
    // The step after an episode's last is observed before the reset: still the same episode.
    step.next = environment == 0 ? StepOf(episodeStep + 1, episode) : OtherStepOf(episodeStep + 1, episode);
    if (last && environment == 1)
    {
        step.next.available = step.now.available;
    }
    for (std::size_t agent = 0; agent < Capacity; ++agent)
    {
        step.rewards[agent] = 0.1 * static_cast<double>(clock) - 0.3 * static_cast<double>(agent)
            + static_cast<double>(environment);
    }
    if (last)
    {
        step.end = environment == 0 ? runtime::StepEnd::Truncated : runtime::StepEnd::Terminated;
    }
    return step;
}

/** @brief Whether two rollout rows record the same step, apart from the sampled action and its likelihood. */
bool SameRecordedStep(runtime::TeamTransition<float> const& left, runtime::TeamTransition<float> const& right)
{
    if (left.member != right.member || left.learnable != right.learnable || left.end != right.end
        || left.reward != right.reward)
    {
        return false;
    }
    // A row that holds no agent of the episode keeps what an earlier step left in its buffers.
    return !left.member
        || (left.observation == right.observation && left.critic == right.critic
            && left.nextCritic == right.nextCritic);
}

/**
 * @brief A learner of two environments records, for each of them, exactly what a learner of
 *        that environment alone records: its own team, its own episodes, its own critic
 *        inputs. Only the sampled actions differ (one generator draws for both).
 */
void SeveralEnvironmentsKeepTheirOwnTeams(std::string const& actor, std::string const& critic,
    std::string const& normalization, std::size_t length)
{
    using Json = nlohmann::ordered_json;
    auto taskText = Json::parse(TextOf(Fixture / "task.json"));
    if (normalization == "fixed")
        taskText["observation"]["line"]["normalize"] = {{"mode", "fixed"}, {"center", 0.1}, {"scale", 2.0}};
    if (normalization == "running") taskText["observation"]["line"]["normalize"] = "running";
    auto network = Json::parse(TextOf(Fixture / "network.json"));
    if (!actor.empty()) network["actor"]["nodes"]["embed"] = {{"type", actor}, {"width", 4}};
    if (!critic.empty()) network["critic"]["nodes"]["trunk"] = {{"type", critic}, {"width", 7}};
    auto const task = schema::ParseTaskSchema(taskText.dump(), "task.json");
    auto const graphs = schema::ParseBlockGraph(network.dump(), "network.json", task);
    core::PpoSettings settings;
    settings.seed = 5;
    settings.minibatch = 8;
    settings.epochs = 1;
    constexpr std::size_t Environments = 2;
    constexpr std::size_t StepsEach = 10;
    graph::TeamGraphLearner together(task, graphs, settings, Environments * StepsEach, Environments, length);
    graph::TeamGraphLearner first(task, graphs, settings, StepsEach, 1, length);
    graph::TeamGraphLearner second(task, graphs, settings, StepsEach, 1, length);
    graph::TeamGraphLearner* const alone[Environments] = {&first, &second};
    Check(together.Environments() == Environments && first.Environments() == 1
            && together.Rollout().Agents() == Environments * Capacity && together.Rollout().TeamSteps() == StepsEach,
        "several environments: one trajectory per environment and agent, the team steps shared equally");

    // The means of each environment are those of a learner of that environment alone.
    ScriptedStep const opening[Environments] = {Scripted(0, 0), Scripted(1, 0)};
    std::array<float, Capacity> meansTogether[Environments]{};
    std::array<float, Capacity> meansAlone[Environments]{};
    float const* openingObservations[Environments] = {opening[0].now.observations.data(),
        opening[1].now.observations.data()};
    std::uint8_t const* openingAvailable[Environments] = {opening[0].now.available.data(),
        opening[1].now.available.data()};
    float* meanRows[Environments] = {meansTogether[0].data(), meansTogether[1].data()};
    together.Act(openingObservations, openingAvailable, meanRows, true);
    for (std::size_t environment = 0; environment < Environments; ++environment)
    {
        alone[environment]->Act(opening[environment].now.observations.data(),
            opening[environment].now.available.data(), meansAlone[environment].data(), true);
    }
    Check(meansTogether[0] == meansAlone[0] && meansTogether[1] == meansAlone[1] && meansTogether[1][0] == 0.F,
        "several environments: each one's deterministic actions are those of a learner of its own");

    // All the steps of the rollout but the last: nothing is updated, the rows can be compared.
    bool sameRows = true;
    for (std::size_t step = 0; step + 1 < StepsEach; ++step)
    {
        ScriptedStep scripted[Environments] = {Scripted(0, static_cast<int>(step)),
            Scripted(1, static_cast<int>(step))};
        std::array<float, Capacity> actions[Environments]{};
        float const* observations[Environments] = {scripted[0].now.observations.data(),
            scripted[1].now.observations.data()};
        std::uint8_t const* available[Environments] = {scripted[0].now.available.data(),
            scripted[1].now.available.data()};
        float* actionRows[Environments] = {actions[0].data(), actions[1].data()};
        together.Act(observations, available, actionRows, false);
        float const* nextObservations[Environments] = {scripted[0].next.observations.data(),
            scripted[1].next.observations.data()};
        std::uint8_t const* nextAvailable[Environments] = {scripted[0].next.available.data(),
            scripted[1].next.available.data()};
        double const* rewards[Environments] = {scripted[0].rewards.data(), scripted[1].rewards.data()};
        runtime::StepEnd const ends[Environments] = {scripted[0].end, scripted[1].end};
        sameRows = !together.Observe(nextObservations, nextAvailable, rewards, ends) && sameRows;
        for (std::size_t environment = 0; environment < Environments; ++environment)
        {
            std::array<float, Capacity> ownActions{};
            alone[environment]->Act(scripted[environment].now.observations.data(),
                scripted[environment].now.available.data(), ownActions.data(), false);
            alone[environment]->Observe(scripted[environment].next.observations.data(),
                scripted[environment].next.available.data(), scripted[environment].rewards.data(),
                scripted[environment].end);
            for (std::size_t agent = 0; agent < Capacity; ++agent)
            {
                auto const& shared =
                    together.Rollout()[step * Environments * Capacity + environment * Capacity + agent];
                auto const& own = alone[environment]->Rollout()[step * Capacity + agent];
                sameRows = sameRows && SameRecordedStep(shared, own);
                // A row without an agent of the episode receives a zero action, in its own environment's buffer.
                sameRows = sameRows && (shared.member || actions[environment][agent] == 0.F);
            }
        }
    }
    Check(sameRows, "several environments: each one's rows are those of a learner of that environment alone "
                    "(team, destroyed agents, critic inputs, rewards, episode ends)");

    // The last step completes the rollout: the update trains on the members of both environments.
    ScriptedStep last[Environments] = {Scripted(0, StepsEach - 1), Scripted(1, StepsEach - 1)};
    std::array<float, Capacity> actions[Environments]{};
    float const* observations[Environments] = {last[0].now.observations.data(), last[1].now.observations.data()};
    std::uint8_t const* available[Environments] = {last[0].now.available.data(), last[1].now.available.data()};
    float* actionRows[Environments] = {actions[0].data(), actions[1].data()};
    together.Act(observations, available, actionRows, false);
    float const* nextObservations[Environments] = {last[0].next.observations.data(), last[1].next.observations.data()};
    std::uint8_t const* nextAvailable[Environments] = {last[0].next.available.data(), last[1].next.available.data()};
    double const* rewards[Environments] = {last[0].rewards.data(), last[1].rewards.data()};
    runtime::StepEnd const ends[Environments] = {last[0].end, last[1].end};
    bool const updated = together.Observe(nextObservations, nextAvailable, rewards, ends);
    // Environment 0: 2 members for 10 steps. Environment 1: 2 members for its first 4-step
    // episode, 3 for the 6 steps after it.
    Check(updated && together.Updates() == 1 && together.LastUpdate().criticRows == 20 + 8 + 18,
        "several environments: one update trains on the rows of every environment");

    auto const& stats = together.LastUpdate();
    Check(std::isfinite(stats.valueLoss) && std::isfinite(stats.policyLoss) && std::isfinite(stats.normalizationKl)
            && stats.criticRows > stats.learnableRows && (normalization == "running"
                ? together.ObservationStatistics().Moments().at(0).count == static_cast<double>(stats.learnableRows)
                : stats.normalizationKl == 0.F),
        "two environments: only active observations enter running statistics, every member trains the critic");

    bool singleRefused = false;
    try
    {
        std::array<float, Capacity> chosen{};
        together.Act(opening[0].now.observations.data(), opening[0].now.available.data(), chosen.data(), false);
    }
    catch (std::logic_error const& error)
    {
        singleRefused = Contains(error.what(), "one buffer per environment");
    }
    Check(singleRefused, "several environments: a single buffer is refused");

    bool unevenRefused = false;
    try
    {
        graph::TeamGraphLearner uneven(task, graphs, settings, 16, 3);
    }
    catch (std::invalid_argument const& error)
    {
        unevenRefused = Contains(error.what(), "do not split equally between 3 environments");
    }
    Check(unevenRefused, "several environments: the team steps of a rollout are shared equally");
}

/** @brief A learner that only plays reserves the rows of its steps, however large the minibatches of its settings are. */
void APlayerReservesNoMinibatch()
{
    auto const task = schema::LoadTaskSchema(Fixture / "task.json");
    auto const graphs = schema::LoadBlockGraph(Fixture / "network.json", task);
    core::PpoSettings settings;
    settings.minibatch = 512;
    graph::TeamGraphLearner player(task, graphs, settings, 1);
    graph::TeamGraphLearner trained(task, graphs, settings, 512);
    for (auto network : {&graph::TeamGraphModels::Actor, &graph::TeamGraphModels::Critic})
    {
        Check((trained.Models().*network)().ReservedRows() == 512, "a training holds a whole minibatch");
        Check((player.Models().*network)().ReservedRows() == graph::TeamGraphModels::BatchRows,
            "a policy that only plays does not: a self-play keeps many open");
    }
}

/**
 * @brief Acting on the observations just observed runs the actor no second time, and changes nothing: the actions and
 *        the weights are those of a learner made to forget its passes before every call, over ends of episodes,
 *        updates, an episode started again, a look at other observations and a load.
 */
void OnePassServesObserveAndAct()
{
    auto const task = schema::LoadTaskSchema(Fixture / "task.json");
    auto const graphs = schema::LoadBlockGraph(Fixture / "network.json", task);
    core::PpoSettings settings;
    settings.seed = 5;
    settings.minibatch = 8;
    settings.epochs = 1;
    constexpr int Steps = 10;
    constexpr int Restart = 2 * Steps;
    constexpr int Look = 15;
    constexpr int Load = 27;
    graph::TeamGraphLearner held(task, graphs, settings, Steps);
    graph::TeamGraphLearner again(task, graphs, settings, Steps);
    graph::TeamGraphLearner* const learners[] = {&held, &again};
    settings.seed = 6;
    graph::TeamGraphLearner other(task, graphs, settings, Steps);
    std::filesystem::path const folder = std::filesystem::temp_directory_path() / "ppokit_team_held_passes";
    std::filesystem::create_directories(folder);
    auto const identity = schema::ArtifactIdentityOf(task, graphs);
    other.SavePolicy(folder / "policy.ppokit", identity);

    bool sameActions = true;
    bool onePass = true;
    for (int clock = 0; clock < 3 * Steps; ++clock)
    {
        ScriptedStep const step = Scripted(0, clock);
        std::array<float, Capacity> actions[2]{};
        std::uint64_t passes[2]{};
        for (std::size_t run = 0; run < 2; ++run)
        {
            graph::TeamGraphLearner& learner = *learners[run];
            if (clock == Restart) learner.RestartEpisode();
            if (clock == Load) learner.LoadPolicy(folder / "policy.ppokit", identity);
            if (clock == Look)
            {
                std::array<float, Capacity> values{};
                learner.PeekCritic(Scripted(0, clock + 1).now.observations.data(), step.now.available.data(), nullptr,
                    values.data(), nullptr);
            }
            if (run == 1) learner.Models().ForgetPasses();
            passes[run] = learner.Models().Passes();
            learner.Act(step.now.observations.data(), step.now.available.data(), actions[run].data(), false);
            passes[run] = learner.Models().Passes() - passes[run];
            if (run == 1) learner.Models().ForgetPasses();
            learner.Observe(step.next.observations.data(), step.next.available.data(), step.rewards.data(), step.end);
        }
        sameActions = sameActions && actions[0] == actions[1];
        bool const first = clock % EpisodeSteps == 0 || clock % Steps == 0 || clock == Look || clock == Load;
        onePass = onePass && passes[0] == (first ? 1 : 0) && passes[1] == 1;
    }
    std::filesystem::remove_all(folder);
    Check(sameActions, "one pass for Observe and Act: the actions are those of a learner that runs every pass");
    Check(onePass, "Act runs the actor again only for other observations or other weights");
    bool sameWeights = held.Updates() == 3 && again.Updates() == 3;
    for (auto graph : {&graph::TeamGraphModels::Actor, &graph::TeamGraphModels::Critic})
    {
        auto const left = (held.Models().*graph)().Parameters();
        auto const right = (again.Models().*graph)().Parameters();
        for (std::size_t tensor = 0; tensor < left.size(); ++tensor)
        {
            sameWeights = sameWeights && left[tensor]->value == right[tensor]->value;
        }
    }
    Check(sameWeights, "one pass for Observe and Act: the weights are those of a learner that runs every pass");
}

/** @brief The team ABI of the shared backend with training.json "environments": one buffer per environment. */
void SharedBackendCollectsFromSeveralEnvironments(std::filesystem::path const& folder,
    std::shared_ptr<network::NetworkLibrary const> const& library)
{
    std::filesystem::create_directories(folder);
    for (char const* name : {"task.json", "network.json"})
        std::filesystem::copy_file(Fixture / name, folder / name);
    auto training = nlohmann::ordered_json::parse(TextOf(Fixture / "training.json"));
    training["ppo"]["environments"] = 2;
    std::ofstream(folder / "training.json") << training.dump(2);
    network::TeamLearner learner(library, folder, 0);
    network::TeamLearner single(library, Fixture, 0);
    Check(learner.Environments() == 2 && single.Environments() == 1,
        "team ABI: the learner says how many environments it collects from");
    // 16 team steps per update, 8 from each environment.
    std::uint64_t updates = 0;
    for (int clock = 0; clock < 8; ++clock)
    {
        ScriptedStep scripted[2] = {Scripted(0, clock), Scripted(1, clock)};
        std::array<float, Capacity> actions[2]{};
        float const* observations[2] = {scripted[0].now.observations.data(), scripted[1].now.observations.data()};
        std::uint8_t const* available[2] = {scripted[0].now.available.data(), scripted[1].now.available.data()};
        float* actionRows[2] = {actions[0].data(), actions[1].data()};
        learner.Act(observations, available, actionRows, false);
        float const* nextObservations[2] = {scripted[0].next.observations.data(), scripted[1].next.observations.data()};
        std::uint8_t const* nextAvailable[2] = {scripted[0].next.available.data(), scripted[1].next.available.data()};
        double const* rewards[2] = {scripted[0].rewards.data(), scripted[1].rewards.data()};
        std::uint32_t const ends[2] = {static_cast<std::uint32_t>(scripted[0].end),
            static_cast<std::uint32_t>(scripted[1].end)};
        updates += learner.Observe(nextObservations, nextAvailable, rewards, ends) ? 1 : 0;
    }
    PpokitUpdateStatistics const statistics = learner.Statistics();
    // Environment 0: 2 members x 8 steps. Environment 1: 2 members x 4 steps, then 3 x 4.
    Check(updates == 1 && learner.Updates() == 1 && statistics.criticRows == 16 + 8 + 12
            && std::isfinite(statistics.policyLoss),
        "team ABI: 8 steps of 2 environments complete a rollout of 16 team steps");

    // An agent that joins a running episode is refused, and the message names its environment.
    ScriptedStep opening[2] = {Scripted(0, 8), Scripted(1, 8)};
    std::array<float, Capacity> actions[2]{};
    float const* observations[2] = {opening[0].now.observations.data(), opening[1].now.observations.data()};
    std::uint8_t const* available[2] = {opening[0].now.available.data(), opening[1].now.available.data()};
    float* actionRows[2] = {actions[0].data(), actions[1].data()};
    learner.Act(observations, available, actionRows, false);
    // Environment 0's team is agents 0 and 1: its agent 2 appears.
    TeamStep joined = opening[0].next;
    joined.available[2] = 1;
    float const* nextObservations[2] = {joined.observations.data(), opening[1].next.observations.data()};
    std::uint8_t const* nextAvailable[2] = {joined.available.data(), opening[1].next.available.data()};
    double const* rewards[2] = {opening[0].rewards.data(), opening[1].rewards.data()};
    std::uint32_t const ends[2] = {PPOKIT_STEP_RUNNING, PPOKIT_STEP_RUNNING};
    std::string message;
    try
    {
        learner.Observe(nextObservations, nextAvailable, rewards, ends);
    }
    catch (std::exception const& error)
    {
        message = error.what();
    }
    Check(Contains(message, "agent 2 of environment 0 appeared during an episode"),
        "team ABI: an agent that joins a running episode is refused, its environment named: " + message);

    bool singleBufferRefused = false;
    try
    {
        std::array<float, Capacity> chosen{};
        learner.Act(opening[0].now.observations.data(), opening[0].now.available.data(), chosen.data(), true);
    }
    catch (std::exception const& error)
    {
        singleBufferRefused = Contains(error.what(), "one buffer per environment");
    }
    Check(singleBufferRefused, "team ABI: a learner of several environments refuses a single buffer");

    // Team steps that the environments cannot share equally are refused when the learner is created.
    training["ppo"]["environments"] = 3;
    std::ofstream(folder / "training.json") << training.dump(2);
    std::string unevenMessage;
    try
    {
        network::TeamLearner uneven(library, folder, 0);
    }
    catch (std::exception const& error)
    {
        unevenMessage = error.what();
    }
    Check(Contains(unevenMessage, "3 environments cannot share 16 rollout steps equally")
            && Contains(unevenMessage, "rollout_steps 15 or 18"),
        "team ABI: a rollout the environments cannot share equally is refused with the nearest ones: " + unevenMessage);
}

/** @brief A reward so large that the value error of the update overflows: the update the learner cannot make. */
constexpr double OverflowingReward = 1.0e30;
/** @brief Team steps of a rollout of the fixture (training.json "rollout_steps"). */
constexpr int FixtureRolloutSteps = 16;

/**
 * @brief Drives `learner` through `steps` team steps with sampled actions.
 * @param reward Reward of both present agents at every step.
 * @return Every action chosen.
 * @throws What the learner throws (a failed update at the step that fills its rollout).
 */
std::vector<float> DriveSteps(network::TeamLearner& learner, int& clock, int steps, double reward)
{
    std::vector<float> actions;
    for (int step = 0; step < steps; ++step)
    {
        int const episode = clock / EpisodeSteps;
        int const episodeStep = clock % EpisodeSteps;
        TeamStep const now = StepOf(episodeStep, episode);
        std::array<float, Capacity> chosen{};
        learner.Act(now.observations.data(), now.available.data(), chosen.data(), false);
        actions.insert(actions.end(), chosen.begin(), chosen.end());
        ++clock;
        TeamStep const next = StepOf(episodeStep + 1, episode);
        std::array<double, Capacity> const rewards{reward, reward, 0.0};
        learner.Observe(next.observations.data(), next.available.data(), rewards.data(),
            episodeStep + 1 == EpisodeSteps ? PPOKIT_STEP_TRUNCATED : PPOKIT_STEP_RUNNING);
    }
    return actions;
}

/** @brief The lines of a checkpoint after its header (which holds the date), with the line after "rng" apart. */
struct CheckpointParts final
{
    std::string tensors;
    std::string generator;
};

CheckpointParts PartsOf(std::filesystem::path const& path)
{
    std::ifstream input(path, std::ios::binary);
    CheckpointParts parts;
    std::string line;
    std::getline(input, line);
    bool generatorNext = false;
    while (std::getline(input, line))
    {
        // A checkpoint written in text mode on Windows ends its lines with "\r\n".
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (generatorNext) parts.generator = line;
        else parts.tensors += line + '\n';
        generatorNext = line == "rng";
    }
    return parts;
}

/**
 * @brief An update a team learner cannot make is undone, and the state of the last completed
 *        update can then be saved and resumed: weights, optimizers and generator of that update.
 */
void FailedTeamUpdateIsUndoneAndSaved(std::filesystem::path const& folder,
    std::shared_ptr<network::NetworkLibrary const> const& library)
{
    std::filesystem::create_directories(folder);
    network::TeamLearner learner(library, Fixture, 0);
    int clock = 0;
    DriveSteps(learner, clock, 2 * FixtureRolloutSteps, 0.5);
    learner.Save(folder / "good-training.ppokit", folder / "good-policy.ppokit");
    Check(learner.Updates() == 2, "failed team update: two updates are made first");

    // During a rollout nothing is saved; the update that ends this one fails.
    int const rolloutStart = clock;
    DriveSteps(learner, clock, 1, OverflowingReward);
    bool refusedDuringRollout = false;
    try
    {
        learner.Save(folder / "early-training.ppokit", folder / "early-policy.ppokit");
    }
    catch (std::exception const& error)
    {
        refusedDuringRollout = Contains(error.what(), "requires an update boundary");
    }
    Check(refusedDuringRollout, "failed team update: a rollout in progress is still not saved");
    std::string failure;
    try
    {
        DriveSteps(learner, clock, FixtureRolloutSteps - 1, OverflowingReward);
    }
    catch (std::exception const& error)
    {
        failure = error.what();
    }
    Check(Contains(failure, "non-finite") && learner.Updates() == 2 && clock == rolloutStart + FixtureRolloutSteps,
        "failed team update: the update that overflows fails at the step that fills the rollout: " + failure);

    learner.Save(folder / "undone-training.ppokit", folder / "undone-policy.ppokit");
    CheckpointParts const good = PartsOf(folder / "good-training.ppokit");
    CheckpointParts const undone = PartsOf(folder / "undone-training.ppokit");
    Check(!good.tensors.empty() && undone.tensors == good.tensors
            && PartsOf(folder / "undone-policy.ppokit").tensors == PartsOf(folder / "good-policy.ppokit").tensors,
        "failed team update: the state saved after it holds the networks and optimizers of the last update");
    Check(!undone.generator.empty() && undone.generator == good.generator,
        "failed team update: the generator saved is the one the last update left, before the draws of the rollout");

    // The state saved after the failure resumes as the state of the last update does: same draws.
    network::TeamLearner reference(library, Fixture, 0);
    reference.Load(folder / "good-training.ppokit");
    network::TeamLearner resumed(library, Fixture, 99);
    resumed.Load(folder / "undone-training.ppokit");
    int referenceClock = rolloutStart;
    int resumedClock = rolloutStart;
    std::vector<float> const expected = DriveSteps(reference, referenceClock, 1, 0.5);
    std::vector<float> const drawn = DriveSteps(resumed, resumedClock, 1, 0.5);
    Check(resumed.Updates() == 2 && drawn == expected && drawn[0] != 0.F,
        "failed team update: the state saved after it draws what the state of the last update draws");
    DriveSteps(resumed, resumedClock, FixtureRolloutSteps - 1, 0.5);
    Check(resumed.Updates() == 3 && std::isfinite(resumed.Statistics().valueLoss),
        "failed team update: the saved state resumes and updates again");
}

void SharedBackendTrainsATeam()
{
    auto const task = schema::LoadTaskSchema(Fixture / "task.json");
    auto const library = network::NetworkLibrary::Open(PPOKIT_SHARED_GRAPH_NETWORK, {}, &task);
    Check(library->Info().agentCapacity == Capacity, "shared backend: a team task gives its agent capacity");

    network::TeamLearner learner(library, Fixture, 0);
    Check(learner.Settings().epochs == 2 && learner.Settings().minibatch == 8, "team learner: training.json settings");
    int clock = 0;
    std::vector<PpokitUpdateStatistics> statistics;
    std::vector<float> const actions = Drive(learner, clock, 2, &statistics);
    bool absentZero = true;
    for (std::size_t index = 2; index < actions.size(); index += Capacity)
    {
        absentZero = absentZero && actions[index] == 0.F;
    }
    Check(absentZero, "team learner: an absent row draws no action");
    // 16 team steps x 2 members; agent 1 lives the first 3 steps of each episode (9 of the 16).
    Check(statistics.size() == 2 && statistics[0].criticRows == 32 && statistics[0].learnableRows == 16 + 9
            && std::isfinite(statistics[0].policyLoss) && statistics[1].updates == 2,
        "team learner: members train the critic, living members the actor");

    std::filesystem::path const folder = std::filesystem::temp_directory_path() / "ppokit_team_graph_learner_tests";
    std::filesystem::remove_all(folder);
    std::filesystem::create_directories(folder);
    learner.Save(folder / "training.ppokit", folder / "policy.ppokit");

    // The policy file acts as the learner's means.
    network::TeamPolicy policy(library, Fixture, folder / "policy.ppokit");
    TeamStep const probe = StepOf(1, 0);
    std::array<float, Capacity> fromLearner{};
    std::array<float, Capacity> fromPolicy{};
    learner.Act(probe.observations.data(), probe.available.data(), fromLearner.data(), true);
    policy.Act(probe.observations.data(), probe.available.data(), fromPolicy.data());
    Check(fromLearner == fromPolicy && fromPolicy[2] == 0.F, "team policy: the saved actor acts as the learner");

    // A resumed learner continues exactly as the one that saved.
    network::TeamLearner resumed(library, Fixture, 99);
    resumed.Load(folder / "training.ppokit");
    Check(resumed.Updates() == 2, "team learner: the update count is restored");
    int resumedClock = clock;
    std::vector<PpokitUpdateStatistics> continued;
    std::vector<PpokitUpdateStatistics> resumedStatistics;
    std::vector<float> const after = Drive(learner, clock, 1, &continued);
    std::vector<float> const resumedAfter = Drive(resumed, resumedClock, 1, &resumedStatistics);
    Check(after == resumedAfter && continued.size() == 1 && resumedStatistics.size() == 1
            && SameStatistics(continued[0], resumedStatistics[0]),
        "team learner: resuming a training state continues bit for bit (weights, Adam, generator)");

    bool singleRefused = false;
    try
    {
        network::Learner single(library, Fixture);
    }
    catch (std::exception const& error)
    {
        singleRefused = Contains(error.what(), "single-agent");
    }
    Check(singleRefused, "shared backend: a team task has no single-agent learner");

    network::TeamLearner joining(library, Fixture, 0);
    TeamStep start = StepOf(0, 0);
    std::array<float, Capacity> chosen{};
    joining.Act(start.observations.data(), start.available.data(), chosen.data(), false);
    TeamStep next = StepOf(1, 0);
    next.available[2] = 1;
    std::array<double, Capacity> const rewards{0.0, 0.0, 0.0};
    bool joinRefused = false;
    try
    {
        joining.Observe(next.observations.data(), next.available.data(), rewards.data(), PPOKIT_STEP_RUNNING);
    }
    catch (std::exception const& error)
    {
        joinRefused = Contains(error.what(), "appeared during an episode");
    }
    Check(joinRefused, "team learner: an agent cannot join a running episode");

    RestartedEpisodeTakesANewTeam(library);
    FailedTeamUpdateIsUndoneAndSaved(folder / "failed-update", library);
    SharedBackendCollectsFromSeveralEnvironments(folder / "environments", library);

    // A team project whose network.json has no team_critic says what is missing.
    std::filesystem::path const bare = folder / "bare";
    std::filesystem::create_directories(bare);
    std::filesystem::copy_file(Fixture / "task.json", bare / "task.json");
    nlohmann::json network = nlohmann::json::parse(TextOf(Fixture / "network.json"));
    network.erase("team_critic");
    std::ofstream(bare / "network.json") << network.dump(2);
    std::string message;
    try
    {
        network::TeamLearner refused(library, bare, 0);
    }
    catch (std::exception const& error)
    {
        message = error.what();
    }
    Check(Contains(message, "team_critic"), "team learner: without team_critic, the error names it: " + message);
    ScheduledTeamProbes(folder / "probed", library);
    std::filesystem::remove_all(folder);
}

/** @brief The actions a team received and the weights it reached. */
struct TrainedTeam final
{
    std::vector<float> actions;
    std::vector<std::vector<float>> weights;
};

/**
 * @brief Trains two updates of a team whose second agent is destroyed half-way through every
 *        episode, its row then filled with `ignored`; a masked choice joins the Gaussian action.
 */
TrainedTeam TrainWithLeaver(float ignored)
{
    nlohmann::json taskText = nlohmann::json::parse(TextOf(Fixture / "task.json"));
    taskText["observation"]["allowed"] = nlohmann::json::parse(R"({"fields": ["left", "stay", "right"]})");
    taskText["actions"]["choice"] = nlohmann::json::parse(
        R"({"head": "categorical", "names": ["turn"], "categories": 3, "mask": "allowed"})");
    nlohmann::json graphText = nlohmann::json::parse(TextOf(Fixture / "network.json"));
    graphText["actor"]["nodes"]["choice"]["type"] = "categorical_head";
    graphText["actor"]["edges"].push_back(nlohmann::json::parse(R"(["trunk", "choice"])"));
    graphText["actor"]["nodes"]["embed"]["activation"] = "relu"; // lets a huge value overflow
    auto const task = schema::ParseTaskSchema(taskText.dump(), "task.json");
    auto const graphs = schema::ParseBlockGraph(graphText.dump(), "network.json", task);
    core::PpoSettings settings;
    settings.seed = 5;
    settings.minibatch = 8;
    settings.epochs = 2;
    settings.valueNormalization = core::ValueNormalization::Running;
    graph::TeamGraphLearner learner(task, graphs, settings, 2 * EpisodeSteps);
    std::size_t const observationSize = task.observation.size;
    std::size_t const actionSize = task.actionSize;
    std::vector<float> observations(Capacity * observationSize);
    std::vector<float> actions(Capacity * actionSize);
    std::array<std::uint8_t, Capacity> available{};
    auto const show = [&](int clock) {
        int const step = clock % EpisodeSteps;
        available = {1, static_cast<std::uint8_t>(step < DestroyedAt ? 1 : 0), 0};
        for (std::size_t agent = 0; agent < Capacity; ++agent)
        {
            float* const row = observations.data() + agent * observationSize;
            std::fill_n(row, observationSize, ignored);
            if (available[agent] != 0)
            {
                row[0] = std::sin(0.4F * static_cast<float>(clock) + static_cast<float>(agent));
                row[1] = 0.1F * static_cast<float>(step);
                std::array<float, 3> const allowed{1.F, step % 2 == 0 ? 1.F : 0.F, 1.F};
                std::copy(allowed.begin(), allowed.end(), row + 2);
            }
        }
    };
    TrainedTeam trained;
    for (int clock = 0; clock < 4 * EpisodeSteps; ++clock)
    {
        show(clock);
        learner.Act(observations.data(), available.data(), actions.data(), false);
        trained.actions.insert(trained.actions.end(), actions.begin(), actions.end());
        bool const last = clock % EpisodeSteps == EpisodeSteps - 1;
        std::array<double, Capacity> const rewards{actions[0], 0.5 - actions[0], 1e9};
        if (!last)
        {
            show(clock + 1);
        }
        learner.Observe(observations.data(), available.data(), rewards.data(),
            last ? runtime::StepEnd::Terminated : runtime::StepEnd::Running);
    }
    for (graph::Graph* const network : {&learner.Models().Actor(), &learner.Models().Critic()})
    {
        for (graph::Parameter const* const parameter : network->Parameters())
        {
            trained.weights.push_back(parameter->value);
        }
    }
    return trained;
}

/** @brief The row of a destroyed agent is ignored: a mask that allows nothing, noise or a NaN change nothing. */
void RowOfADestroyedAgentIsIgnored()
{
    TrainedTeam const zeros = TrainWithLeaver(0.F);
    bool idle = true;
    for (std::size_t clock = 0; clock < static_cast<std::size_t>(4 * EpisodeSteps); ++clock)
    {
        for (std::size_t value = 0; value < 2; ++value)
        {
            bool const present = clock % static_cast<std::size_t>(EpisodeSteps) < static_cast<std::size_t>(DestroyedAt);
            idle = idle && (present || zeros.actions[(clock * Capacity + 1) * 2 + value] == 0.F);
        }
    }
    Check(idle, "a destroyed agent receives a zero action while its team trains");
    for (float const ignored : {1.F, -1e6F, 3.4e38F, std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()})
    {
        TrainedTeam const other = TrainWithLeaver(ignored);
        Check(other.actions == zeros.actions && other.weights == zeros.weights,
            "a team trains the same, bit for bit, with " + std::to_string(ignored) + " in the row of a destroyed agent");
    }
}

/** @brief Numbers as a French or German program writes them: a decimal comma, digits grouped by three. */
class CommaNumbers final : public std::numpunct<char>
{
protected:
    char do_decimal_point() const override { return ','; }
    char do_thousands_sep() const override { return '.'; }
    std::string do_grouping() const override { return "\3"; }
};

/** @brief A team checkpoint saved and read by a program that writes its numbers with commas. */
void CheckpointsUnderAnotherLocale()
{
    auto const task = schema::LoadTaskSchema(Fixture / "task.json");
    auto const graphs = schema::LoadBlockGraph(Fixture / "network.json", task);
    auto const identity = schema::ArtifactIdentityOf(task, graphs, "graph");
    core::PpoSettings settings;
    settings.minibatch = 8;
    graph::TeamGraphLearner saved(task, graphs, settings, 8);
    settings.seed = 9;
    graph::TeamGraphLearner loaded(task, graphs, settings, 8);
    std::filesystem::path const file = std::filesystem::temp_directory_path() / "ppokit_team_locale.ppokit";
    std::locale const former = std::locale::global(std::locale(std::locale::classic(), new CommaNumbers));
    std::string refusal;
    try
    {
        saved.SaveTraining(file, identity);
        loaded.LoadTraining(file, identity);
    }
    catch (std::exception const& error)
    {
        refusal = error.what();
    }
    std::locale::global(former);
    std::filesystem::remove(file);
    bool same = refusal.empty();
    auto const expected = saved.Models().Actor().Parameters();
    auto const read = loaded.Models().Actor().Parameters();
    for (std::size_t index = 0; index < expected.size(); ++index) same = same && read[index]->value == expected[index]->value;
    Check(same, "a team checkpoint is the same under another locale: " + refusal);
}

} // namespace

int main()
{
    try
    {
        CriticInputOfEachMember();
        TeamCriticSchemaErrors();
        PaddedTeamCritic();
        for (std::string const actor : {"", "gru", "lstm"})
            for (std::string const critic : {"", "gru", "lstm"})
                for (std::string const mode : {"off", "fixed", "running"})
                    for (std::size_t length : {1U, 3U, 8U})
                    {
                        try
                        {
                            SeveralEnvironmentsKeepTheirOwnTeams(actor, critic, mode, length);
                        }
                        catch (std::exception const& error)
                        {
                            Check(false, actor + "/" + critic + "/" + mode + "/" + std::to_string(length) + ": " + error.what());
                        }
                    }
        APlayerReservesNoMinibatch();
        OnePassServesObserveAndAct();
        RowOfADestroyedAgentIsIgnored();
        CheckpointsUnderAnotherLocale();
        SharedBackendTrainsATeam();
    }
    catch (std::exception const& error)
    {
        std::cerr << "FAILED: unexpected exception: " << error.what() << '\n';
        ++failures;
    }
    if (failures != 0)
    {
        std::cerr << failures << " team graph learner check(s) failed\n";
        return EXIT_FAILURE;
    }
    std::cout << "PPOKit team graph learner tests passed\n";
    return EXIT_SUCCESS;
}
