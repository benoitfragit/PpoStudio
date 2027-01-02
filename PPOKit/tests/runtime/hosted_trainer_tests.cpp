// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Hosted MAPPO: the test's own loop drives a team of three agents and calls the
 *        trainer each step, as a client simulation would.
 *
 * Team reach: each agent moves on a line towards its own target; the team shares one
 * reward, minus the mean distance to the targets. The third agent is destroyed halfway
 * through every episode: it stops moving, still counts in the team reward, and must not
 * train the actor. The centralized critic sees the whole team.
 *
 * Plus the mechanics with instrumented models: call order, padding rows, masked rows, and
 * the batches of the graph models against their rows one by one.
 * Smoke tests of the trainer, not convergence claims.
 */
#include "ppokit/graph/team_graph_models.hpp"
#include "ppokit/runtime/hosted_trainer.hpp"
#include "ppokit/schema/block_graph_schema.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using ppokit::runtime::AgentPresence;
using ppokit::runtime::HostedTrainer;
using ppokit::runtime::StepEnd;
using ppokit::runtime::TeamPpoSettings;

constexpr std::size_t Agents = 3;
using Models = ppokit::graph::TeamGraphModels;
using Trainer = HostedTrainer<Models, ppokit::graph::StandardTeamRandom>;
/** @brief One agent's rows in the team reach task. */
using Observation = std::array<float, 2>;
using CriticInput = std::array<float, 2 * Agents>;
using Actions = std::array<float, Agents>;

int failures = 0;

/** @brief One pointer per agent row, as the trainer takes them. */
template<typename Row, std::size_t Count>
std::array<float const*, Count> RowsOf(std::array<Row, Count> const& rows) noexcept
{
    std::array<float const*, Count> pointers{};
    for (std::size_t agent = 0; agent < Count; ++agent)
    {
        pointers[agent] = rows[agent].data();
    }
    return pointers;
}

void Check(bool condition, std::string const& description)
{
    if (!condition)
    {
        std::cerr << "FAILED: " << description << '\n';
        ++failures;
    }
}

/** @brief The client's simulation: it owns its loop and its episode logic. */
class TeamReach final
{
public:
    static constexpr int EpisodeSteps = 12;
    static constexpr int DestroyedAt = 6;
    static constexpr float Speed = 0.25F;

    explicit TeamReach(std::uint32_t seed) : rng_(seed) { Reset(); }

    void Reset()
    {
        std::uniform_real_distribution<float> uniform(-1.F, 1.F);
        for (std::size_t agent = 0; agent < Agents; ++agent)
        {
            position_[agent] = uniform(rng_);
            target_[agent] = uniform(rng_);
        }
        step_ = 0;
    }

    bool Available(std::size_t agent) const noexcept { return agent != Agents - 1 || step_ < DestroyedAt; }

    std::array<Observation, Agents> Observations() const
    {
        std::array<Observation, Agents> observations{};
        for (std::size_t agent = 0; agent < Agents; ++agent)
        {
            observations[agent] = {position_[agent], target_[agent]};
        }
        return observations;
    }

    /** @brief Every agent's critic input is the whole team. */
    std::array<CriticInput, Agents> Critics() const
    {
        CriticInput team{};
        for (std::size_t agent = 0; agent < Agents; ++agent)
        {
            team[2 * agent] = position_[agent];
            team[2 * agent + 1] = target_[agent];
        }
        std::array<CriticInput, Agents> critics{};
        critics.fill(team);
        return critics;
    }

    /** @brief Applies the actions of the available agents; returns the shared reward. */
    float Step(Actions const& actions)
    {
        for (std::size_t agent = 0; agent < Agents; ++agent)
        {
            if (Available(agent))
            {
                float const velocity = std::clamp(actions[agent], -1.F, 1.F);
                position_[agent] = std::clamp(position_[agent] + Speed * velocity, -1.5F, 1.5F);
            }
        }
        ++step_;
        return -MeanDistance();
    }

    bool TimeUp() const noexcept { return step_ >= EpisodeSteps; }

    float MeanDistance() const noexcept
    {
        float distance = 0.F;
        for (std::size_t agent = 0; agent < Agents; ++agent)
        {
            distance += std::abs(position_[agent] - target_[agent]);
        }
        return distance / static_cast<float>(Agents);
    }

private:
    std::mt19937 rng_;
    std::array<float, Agents> position_{};
    std::array<float, Agents> target_{};
    int step_ = 0;
};

/** @brief Mean final distance of the deterministic policy on fresh episodes. */
float EvaluatePolicy(Models& models, std::uint32_t seed)
{
    constexpr int Episodes = 100;
    TeamReach simulation(seed);
    float total = 0.F;
    for (int episode = 0; episode < Episodes; ++episode)
    {
        simulation.Reset();
        while (!simulation.TimeUp())
        {
            auto const observations = simulation.Observations();
            auto const rows = RowsOf(observations);
            Actions means{};
            models.ActorMeans(rows.data(), Agents, means.data());
            simulation.Step(means);
        }
        total += simulation.MeanDistance();
    }
    return total / Episodes;
}

/** @brief Graph models of the team reach task, the same for the same seed. */
Models MakeModels(std::uint32_t seed, double maximumGradientNorm = 0.0,
    std::size_t minibatch = ppokit::core::PpoSettings{}.minibatch)
{
    auto const task = ppokit::schema::LoadTaskSchema(PPOKIT_TEAM_REACH_TASK);
    auto const graphs = ppokit::schema::LoadBlockGraph(PPOKIT_TEAM_REACH_GRAPH, task);
    ppokit::core::PpoSettings modelSettings;
    modelSettings.actorLearningRate = 3e-3;
    modelSettings.criticLearningRate = 3e-3;
    modelSettings.maxGradientNorm = maximumGradientNorm;
    modelSettings.minibatch = minibatch;
    modelSettings.seed = seed;
    return Models(ppokit::schema::BuildGraph(graphs.actor), ppokit::schema::BuildGraph(graphs.critic),
        ppokit::schema::MakeInputSlices(graphs.actor, "actor", task),
        ppokit::schema::MakeCriticInputSlices(graphs.critic, task), modelSettings, task.observation.size,
        task.critic->size, task.actionSize);
}

/** @brief The configured norm limit applies independently to actor and critic gradients. */
void TeamGradientClipping()
{
    constexpr double limit = 0.25;
    Models models = MakeModels(5, limit);
    std::array<float, 2> const observation{1.F, -1.F};
    std::array<float, 2 * Agents> const critic{1.F, -1.F, 2.F, -2.F, 3.F, -3.F};
    float const* observationRow[] = {observation.data()};
    float const* criticRow[] = {critic.data()};
    float output = 0.F;
    float const gradient = 100.F;
    models.ActorForward(observationRow, 1, &output);
    models.ActorBackwardAndStep(&gradient, &gradient);
    models.CriticForward(criticRow, 1, &output);
    models.CriticBackwardAndStep(&gradient);
    for (auto* graph : {&models.Actor(), &models.Critic()})
    {
        double squares = 0.0;
        for (auto const* parameter : graph->Parameters())
            for (float const value : parameter->gradient) squares += static_cast<double>(value) * value;
        double const norm = std::sqrt(squares);
        Check(norm > limit * 0.99 && norm <= limit * 1.00001,
            "team models: each optimizer clips its global gradient norm");
    }
}

/** @brief Whether two graphs hold the same parameter values, bit for bit. */
bool SameParameters(ppokit::graph::Graph& left, ppokit::graph::Graph& right)
{
    auto const leftParameters = left.Parameters();
    auto const rightParameters = right.Parameters();
    if (leftParameters.size() != rightParameters.size())
    {
        return false;
    }
    for (std::size_t tensor = 0; tensor < leftParameters.size(); ++tensor)
    {
        auto const& a = leftParameters[tensor]->value;
        auto const& b = rightParameters[tensor]->value;
        if (a.size() != b.size() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) != 0)
        {
            return false;
        }
    }
    return true;
}

/** @brief Whether two graphs hold the same accumulated parameter gradients, bit for bit. */
bool SameGradients(ppokit::graph::Graph& left, ppokit::graph::Graph& right)
{
    auto const leftParameters = left.Parameters();
    auto const rightParameters = right.Parameters();
    if (leftParameters.size() != rightParameters.size())
    {
        return false;
    }
    for (std::size_t tensor = 0; tensor < leftParameters.size(); ++tensor)
    {
        auto const& a = leftParameters[tensor]->gradient;
        auto const& b = rightParameters[tensor]->gradient;
        if (a.size() != b.size() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) != 0)
        {
            return false;
        }
    }
    return true;
}

/**
 * @brief Padding rows among the rows, whether the models run them at once (a minibatch of that size) or in several
 *        batches: the outputs and the accumulated gradients are those of the same rows passed one by one through the
 *        graphs, bit for bit.
 * @param passes Passes of the two networks: one each when the rows are held, two per batch when they are not.
 */
void TeamBatchesAreRowsOneByOne(std::size_t minibatch, std::uint64_t passes)
{
    constexpr std::size_t Rows = 2 * Models::BatchRows + 7;
    Models batched = MakeModels(11, 0.0, minibatch);
    Models reference = MakeModels(11);
    auto const task = ppokit::schema::LoadTaskSchema(PPOKIT_TEAM_REACH_TASK);
    auto const graphs = ppokit::schema::LoadBlockGraph(PPOKIT_TEAM_REACH_GRAPH, task);
    ppokit::graph::InputBinder actorInputs(ppokit::schema::MakeInputSlices(graphs.actor, "actor", task),
        task.observation.size);
    ppokit::graph::InputBinder criticInputs(ppokit::schema::MakeCriticInputSlices(graphs.critic, task),
        task.critic->size);

    std::mt19937 rng(13);
    std::uniform_real_distribution<float> uniform(-1.F, 1.F);
    std::vector<Observation> observations(Rows);
    std::vector<CriticInput> critics(Rows);
    std::vector<float const*> observationRows(Rows, nullptr);
    std::vector<float const*> criticRows(Rows, nullptr);
    std::vector<float> meanGradients(Rows);
    std::vector<float> valueGradients(Rows);
    for (std::size_t row = 0; row < Rows; ++row)
    {
        for (float& value : observations[row]) value = uniform(rng);
        for (float& value : critics[row]) value = uniform(rng);
        meanGradients[row] = uniform(rng);
        valueGradients[row] = uniform(rng);
        // One row in five is padding, as past the end of the last minibatch of an update.
        if (row % 5 != 3)
        {
            observationRows[row] = observations[row].data();
            criticRows[row] = critics[row].data();
        }
    }

    std::vector<float> means(Rows, 9.F);
    std::vector<float> values(Rows, 9.F);
    float const logStdGradient = 0.F;
    batched.ActorForward(observationRows.data(), Rows, means.data());
    batched.ActorBackwardAndStep(meanGradients.data(), &logStdGradient);
    batched.CriticForward(criticRows.data(), Rows, values.data());
    batched.CriticBackwardAndStep(valueGradients.data());
    Check(batched.Passes() == passes, "team models: a minibatch goes forward once in each network");

    // The twin still has the initial weights: its graphs run the same rows one by one.
    ppokit::graph::Graph& actor = reference.Actor();
    ppokit::graph::Graph& critic = reference.Critic();
    actor.ZeroGradients();
    critic.ZeroGradients();
    bool same = batched.OutputSize() == 1;
    for (std::size_t row = 0; row < Rows; ++row)
    {
        if (observationRows[row] == nullptr)
        {
            same = same && means[row] == 0.F && values[row] == 0.F;
            continue;
        }
        same = same && actor.Forward(actorInputs.Bind(observationRows[row])).values[0] == means[row];
        actor.Backward(&meanGradients[row]);
        same = same && critic.Forward(criticInputs.Bind(criticRows[row])).values[0] == values[row];
        critic.Backward(&valueGradients[row]);
    }
    Check(same, "team models: batches give the outputs of their rows one by one, zeros for padding rows");
    Check(SameGradients(batched.Actor(), actor) && SameGradients(batched.Critic(), critic),
        "team models: batches accumulate the gradients of their rows one by one, bit for bit");
}

/** @brief Rows for each network of the team reach task, drawn from `seed`, with what a loss would send back. */
struct TeamRows final
{
    TeamRows(std::size_t rows, std::uint32_t seed)
        : observations(rows), critics(rows), gradients(rows), actorOutputs(rows), values(rows)
    {
        std::mt19937 rng(seed);
        std::uniform_real_distribution<float> uniform(-1.F, 1.F);
        for (std::size_t row = 0; row < rows; ++row)
        {
            for (float& value : observations[row]) value = uniform(rng);
            for (float& value : critics[row]) value = uniform(rng);
            gradients[row] = uniform(rng);
            observationRows.push_back(observations[row].data());
            criticRows.push_back(critics[row].data());
        }
    }

    void Forward(Models& models, bool critic)
    {
        if (critic) models.CriticForward(criticRows.data(), criticRows.size(), values.data());
        else models.ActorForward(observationRows.data(), observationRows.size(), actorOutputs.data());
    }

    void Backward(Models& models, bool critic) const
    {
        float const logStdGradient = 0.1F;
        if (critic) models.CriticBackwardAndStep(gradients.data());
        else models.ActorBackwardAndStep(gradients.data(), &logStdGradient);
    }

    std::vector<Observation> observations;
    std::vector<CriticInput> critics;
    std::vector<float> gradients;
    std::vector<float> actorOutputs;
    std::vector<float> values;
    std::vector<float const*> observationRows;
    std::vector<float const*> criticRows;
};

/**
 * @brief The models keep the pass of a minibatch for its backward. Whatever comes between the two (the weights change,
 *        the rows change, other rows are evaluated), the gradients are those of models that run every pass again.
 */
void HeldPassesAreNeverStale()
{
    static constexpr std::size_t Rows = 9;
    struct Case final
    {
        char const* what;
        void (*between)(Models& models, TeamRows& rows, bool critic);
        /** @brief Rows of zeros: they look like storage that was just reserved. */
        bool zeros = false;
    };
    std::array<Case, 10> const cases{{
        {"nothing", [](Models&, TeamRows&, bool) {}},
        {"a step", [](Models& models, TeamRows& rows, bool critic) { rows.Backward(models, critic); }},
        {"a rollback", [](Models& models, TeamRows&, bool) { models.RollbackUpdate(); }},
        {"weights written by a load",
            [](Models& models, TeamRows&, bool critic)
            {
                for (auto* const parameter : (critic ? models.Critic() : models.Actor()).Parameters())
                    for (float& weight : parameter->value) weight += 0.25F;
            }},
        {"a step of the optimizer alone",
            [](Models& models, TeamRows&, bool critic)
            { (critic ? models.CriticOptimizer() : models.ActorOptimizer()).Step(); }},
        {"new statistics of the observations",
            [](Models& models, TeamRows& rows, bool)
            { models.PublishObservationStatistics(rows.observationRows.data(), rows.observationRows.size()); }},
        {"other values in one of the rows",
            [](Models&, TeamRows& rows, bool)
            {
                rows.observations[Rows - 1][1] += 0.5F;
                rows.critics[Rows - 1][5] += 0.5F;
            }},
        {"the evaluation of other rows",
            [](Models& models, TeamRows& rows, bool)
            {
                TeamRows other(Rows, 77);
                models.ActorMeans(other.observationRows.data(), Rows, rows.actorOutputs.data());
                models.CriticValues(other.criticRows.data(), Rows, rows.values.data());
            }},
        {"the evaluation of the first rows",
            [](Models& models, TeamRows& rows, bool)
            {
                models.ActorMeans(rows.observationRows.data(), Rows - 1, rows.actorOutputs.data());
                models.CriticValues(rows.criticRows.data(), Rows - 1, rows.values.data());
            }},
        {"new storage", [](Models& models, TeamRows&, bool) { models.ReserveSequences(Rows); }, true},
    }};
    for (bool const critic : {false, true})
    {
        for (Case const& item : cases)
        {
            std::array<Models, 2> models{MakeModels(11), MakeModels(11)};
            for (std::size_t run = 0; run < 2; ++run)
            {
                ppokit::core::ObservationNormalizationSpec spec;
                spec.featureOf = {0, 1};
                spec.presenceOf.assign(2, ppokit::core::ObservationNormalizationSpec::Raw);
                spec.features.resize(2);
                for (auto& feature : spec.features) feature.mode = ppokit::core::ObservationNormalization::Running;
                models[run].NormalizeObservations(std::move(spec));
                TeamRows rows(Rows, 3);
                if (item.zeros) rows.observations.assign(Rows, Observation{});
                models[run].BeginUpdate();
                rows.Forward(models[run], critic);
                rows.Backward(models[run], critic);
                rows.Forward(models[run], critic);
                item.between(models[run], rows, critic);
                // The second models run the pass of the backward again.
                if (run == 1) models[run].ForgetPasses();
                rows.Backward(models[run], critic);
            }
            std::string const where = std::string(critic ? "critic: " : "actor: ") + item.what;
            if (&item == &cases.front())
            {
                Check(models[0].Passes() == 2 && models[1].Passes() == 3, "a pass is held for its backward, " + where);
            }
            Check(SameGradients(models[0].Actor(), models[1].Actor())
                    && SameGradients(models[0].Critic(), models[1].Critic())
                    && SameParameters(models[0].Actor(), models[1].Actor())
                    && SameParameters(models[0].Critic(), models[1].Critic()),
                "no stale gradient when this comes between a forward and its backward, " + where);
        }
    }
}

/** @brief A pass that fails half way (a category that does not exist) is not held: asked again, it fails again. */
void AFailedPassIsNotHeld()
{
    auto const task = ppokit::schema::LoadTaskSchema(PPOKIT_TEAM_REACH_TASK);
    auto const graphs = ppokit::schema::ParseBlockGraph(R"({
        "schema": "ppokit.graph/2",
        "actor": {
            "nodes": {
                "agent": { "type": "input", "from": "observation.agent" },
                "kind": { "type": "embedding", "categories": 3, "width": 2 },
                "policy": { "type": "gaussian_head" }
            },
            "edges": [["agent", "kind"], ["kind", "policy"]]
        },
        "critic": {
            "nodes": { "team": { "type": "input", "from": "critic.team" }, "value": { "type": "value" } },
            "edges": [["team", "value"]]
        }
    })", "network.json", task);
    Models models(ppokit::schema::BuildGraph(graphs.actor), ppokit::schema::BuildGraph(graphs.critic),
        ppokit::schema::MakeInputSlices(graphs.actor, "actor", task),
        ppokit::schema::MakeCriticInputSlices(graphs.critic, task), ppokit::core::PpoSettings{}, task.observation.size,
        task.critic->size, task.actionSize);
    TeamRows rows(2, 3);
    rows.observations = {{0.F, 1.F}, {2.F, 1.F}};
    rows.Forward(models, false);
    rows.observations[1][1] = 3.F;
    auto const fails = [](auto const& call)
    {
        try
        {
            call();
        }
        catch (std::exception const&)
        {
            return true;
        }
        return false;
    };
    Check(fails([&]() { rows.Forward(models, false); }) && fails([&]() { rows.Backward(models, false); }),
        "a pass that failed is not held for a backward");
}

/**
 * @brief A team of 3 in rows 0, 2 and 4 of 5 (rows 1 and 3 absent) trains exactly as the
 *        same team in 3 rows: same actions, statistics and weights, bit for bit.
 */
void AbsentRowsTrainAsASmallerTeam()
{
    constexpr std::size_t Rows = 5;
    constexpr std::array<std::size_t, Agents> RowOf{0, 2, 4};
    Models compact = MakeModels(5);
    Models spread = MakeModels(5);
    ppokit::graph::StandardTeamRandom compactRandom(11);
    ppokit::graph::StandardTeamRandom spreadRandom(11);
    TeamPpoSettings settings;
    settings.minibatch = 16;
    settings.epochs = 3;
    Trainer compactTrainer(compact, compactRandom, Agents, 24, settings);
    Trainer spreadTrainer(spread, spreadRandom, Rows, 24, settings);
    TeamReach simulation(3);
    bool same = true;
    int updates = 0;
    while (updates < 3)
    {
        auto const observations = simulation.Observations();
        auto const critics = simulation.Critics();
        auto const observationRows = RowsOf(observations);
        auto const criticRows = RowsOf(critics);
        std::array<AgentPresence, Agents> compactPresence{};
        std::array<float const*, Rows> spreadObservations{};
        std::array<float const*, Rows> spreadCritics{};
        std::array<AgentPresence, Rows> spreadPresence{};
        for (std::size_t agent = 0; agent < Agents; ++agent)
        {
            AgentPresence const presence =
                simulation.Available(agent) ? AgentPresence::Active : AgentPresence::Destroyed;
            compactPresence[agent] = presence;
            spreadPresence[RowOf[agent]] = presence;
            spreadObservations[RowOf[agent]] = observationRows[agent];
            spreadCritics[RowOf[agent]] = criticRows[agent];
        }
        Actions compactActions{};
        std::array<float, Rows> spreadActions{};
        spreadActions.fill(7.F);
        compactTrainer.ChooseActions(observationRows.data(), criticRows.data(), compactPresence.data(),
            compactActions.data());
        spreadTrainer.ChooseActions(spreadObservations.data(), spreadCritics.data(), spreadPresence.data(),
            spreadActions.data());
        for (std::size_t agent = 0; agent < Agents; ++agent)
        {
            same = same && compactActions[agent] == spreadActions[RowOf[agent]];
        }
        same = same && spreadActions[1] == 0.F && spreadActions[3] == 0.F;
        float const reward = simulation.Step(compactActions);
        StepEnd const end = simulation.TimeUp() ? StepEnd::Truncated : StepEnd::Running;
        auto const nextCriticValues = simulation.Critics();
        auto const nextCritics = RowsOf(nextCriticValues);
        std::array<float const*, Rows> spreadNextCritics{};
        std::array<float, Agents> compactRewards{};
        compactRewards.fill(reward);
        // Rewards of absent rows are ignored: give them noise.
        std::array<float, Rows> spreadRewards{reward, 99.F, reward, -99.F, reward};
        std::array<StepEnd, Agents> compactEnds{};
        compactEnds.fill(end);
        std::array<StepEnd, Rows> spreadEnds{};
        spreadEnds.fill(end);
        for (std::size_t agent = 0; agent < Agents; ++agent)
        {
            spreadNextCritics[RowOf[agent]] = nextCritics[agent];
        }
        bool const compactUpdated =
            compactTrainer.Observe(nextCritics.data(), compactRewards.data(), compactEnds.data());
        bool const spreadUpdated =
            spreadTrainer.Observe(spreadNextCritics.data(), spreadRewards.data(), spreadEnds.data());
        same = same && compactUpdated == spreadUpdated;
        if (compactUpdated)
        {
            ++updates;
            auto const& a = compactTrainer.LastUpdate();
            auto const& b = spreadTrainer.LastUpdate();
            same = same && a.policyLoss == b.policyLoss && a.valueLoss == b.valueLoss
                && a.approximateKl == b.approximateKl && a.explainedVariance == b.explainedVariance
                && a.learnableRows == b.learnableRows && a.criticRows == b.criticRows
                && b.criticRows == Agents * 24;
        }
        if (simulation.TimeUp())
        {
            simulation.Reset();
        }
    }
    Check(same && SameParameters(compact.Actor(), spread.Actor()) && SameParameters(compact.Critic(), spread.Critic()),
        "absent rows: a team spread over larger rows trains bit for bit as the compact team");
}

void TeamLearnsToReach()
{
    Models models = MakeModels(5);
    ppokit::graph::StandardTeamRandom random(11);
    TeamPpoSettings settings;
    settings.minibatch = 64;
    settings.epochs = 4;
    Trainer trainer(models, random, Agents, 96, settings);
    // Probes stay attached the whole run: they only read, so the team must learn as without them.
    ppokit::graph::GraphProbes actorProbes(models.Actor());
    ppokit::graph::GraphProbes criticProbes(models.Critic());
    models.SetProbes(&actorProbes, &criticProbes);

    float const before = EvaluatePolicy(models, 777);
    TeamReach simulation(3);
    int updates = 0;
    bool availableRowsLearnable = true;
    while (updates < 60)
    {
        // The client's loop: observe, ask the trainer, advance, report.
        auto const observations = simulation.Observations();
        auto const critics = simulation.Critics();
        std::array<AgentPresence, Agents> presence{};
        for (std::size_t agent = 0; agent < Agents; ++agent)
        {
            presence[agent] = simulation.Available(agent) ? AgentPresence::Active : AgentPresence::Destroyed;
        }
        Actions actions{};
        auto const observationRows = RowsOf(observations);
        auto const criticRows = RowsOf(critics);
        trainer.ChooseActions(observationRows.data(), criticRows.data(), presence.data(), actions.data());
        float const reward = simulation.Step(actions);
        StepEnd const end = simulation.TimeUp() ? StepEnd::Truncated : StepEnd::Running;
        auto const nextCriticValues = simulation.Critics();
        auto const nextCritics = RowsOf(nextCriticValues);
        std::array<float, Agents> rewards{};
        rewards.fill(reward);
        std::array<StepEnd, Agents> ends{};
        ends.fill(end);
        if (trainer.CollectedTeamSteps() + 1 == trainer.TeamSteps())
        {
            // Last step before the update: the always available agent 0 is learnable on every row.
            auto const& rows = trainer.RolloutRows();
            for (std::size_t step = 0; step + 1 < trainer.TeamSteps(); ++step)
            {
                availableRowsLearnable = availableRowsLearnable && rows[step * Agents].learnable;
            }
        }
        bool const lastUpdate = updates + 1 == 60;
        if (lastUpdate && trainer.CollectedTeamSteps() + 1 == trainer.TeamSteps())
        {
            // The update starts inside the next Observe: probe only that one.
            actorProbes.Reset();
            criticProbes.Reset();
        }
        if (trainer.Observe(nextCritics.data(), rewards.data(), ends.data()))
        {
            ++updates;
            auto const& statistics = trainer.LastUpdate();
            Check(std::isfinite(statistics.policyLoss) && std::isfinite(statistics.valueLoss),
                "team reach: finite losses");
            Check(statistics.learnableRows < statistics.criticRows,
                "team reach: destroyed rows train the critic only");
        }
        if (simulation.TimeUp())
        {
            simulation.Reset();
        }
    }
    float const after = EvaluatePolicy(models, 777);
    std::cout << "hosted team reach: mean final distance " << before << " -> " << after << ", explained variance "
              << trainer.LastUpdate().explainedVariance << '\n';
    Check(availableRowsLearnable, "team reach: available agents are learnable");
    Check(after < 0.6F * before && after < 0.25F, "team reach: the team learns to reach its targets");
    Check(trainer.AtUpdateBoundary() && trainer.CompletedUpdates() == 60, "an update leaves the trainer at a boundary");
    auto const probed = actorProbes.Summary();
    bool measured = !probed.empty() && !criticProbes.Summary().empty();
    for (auto const& block : probed)
    {
        measured = measured && block.samples > 0 && (!block.hasGradient || block.gradientNorm > 0.0);
    }
    Check(measured, "team reach: the probes measure every block of the last update");
}

/** @brief Whether two optimizers are at the same step with the same moments, bit for bit. */
bool SameOptimizerState(ppokit::graph::Adam const& left, ppokit::graph::Adam const& right)
{
    auto const a = left.Save();
    auto const b = right.Save();
    return a.steps == b.steps && a.first == b.first && a.second == b.second;
}

/**
 * @brief Plays the team reach task until the trainer updates or its update throws.
 * @return True when the update threw.
 */
bool UpdateThrows(Trainer& trainer, TeamReach& simulation)
{
    for (;;)
    {
        auto const observations = simulation.Observations();
        auto const critics = simulation.Critics();
        std::array<AgentPresence, Agents> presence{};
        for (std::size_t agent = 0; agent < Agents; ++agent)
        {
            presence[agent] = simulation.Available(agent) ? AgentPresence::Active : AgentPresence::Destroyed;
        }
        Actions actions{};
        auto const observationRows = RowsOf(observations);
        auto const criticRows = RowsOf(critics);
        trainer.ChooseActions(observationRows.data(), criticRows.data(), presence.data(), actions.data());
        std::array<float, Agents> rewards{};
        rewards.fill(simulation.Step(actions));
        std::array<StepEnd, Agents> ends{};
        ends.fill(simulation.TimeUp() ? StepEnd::Truncated : StepEnd::Running);
        auto const nextCriticValues = simulation.Critics();
        auto const nextCritics = RowsOf(nextCriticValues);
        try
        {
            if (trainer.Observe(nextCritics.data(), rewards.data(), ends.data()))
            {
                return false;
            }
        }
        catch (std::runtime_error const&)
        {
            return true;
        }
        if (simulation.TimeUp())
        {
            simulation.Reset();
        }
    }
}

/**
 * @brief An update that throws after a whole epoch of minibatches leaves the graph models as
 *        before it: weights, log standard deviations and both optimizers, bit for bit.
 */
void InterruptedUpdateLeavesNoTrace()
{
    static_assert(ppokit::runtime::HasUpdateRollback<Models>::value, "the graph models can undo an update");
    Models models = MakeModels(5);
    Models untouched = MakeModels(5);
    ppokit::graph::StandardTeamRandom random(11);
    TeamPpoSettings settings;
    settings.minibatch = 16;
    settings.epochs = 2;
    Trainer trainer(models, random, Agents, 24, settings);
    bool changedBeforeTheFailure = false;
    ppokit::runtime::HostedUpdateHooks hooks;
    hooks.epochDone = [&](std::size_t epoch) {
        if (epoch == 1)
        {
            // Every minibatch of the first epoch has stepped both networks by now.
            changedBeforeTheFailure = !SameParameters(models.Actor(), untouched.Actor())
                && !SameParameters(models.Critic(), untouched.Critic())
                && !SameOptimizerState(models.ActorOptimizer(), untouched.ActorOptimizer());
            throw std::runtime_error("the host fails between two epochs");
        }
    };
    trainer.SetHooks(hooks);
    TeamReach simulation(3);
    bool const threw = UpdateThrows(trainer, simulation);
    Check(threw && changedBeforeTheFailure, "the update fails after minibatches have changed both networks");
    Check(SameParameters(models.Actor(), untouched.Actor()) && SameParameters(models.Critic(), untouched.Critic()),
        "an interrupted update leaves the weights and the log standard deviations as before it");
    Check(SameOptimizerState(models.ActorOptimizer(), untouched.ActorOptimizer())
            && SameOptimizerState(models.CriticOptimizer(), untouched.CriticOptimizer()),
        "an interrupted update leaves both optimizers as before it");
    Check(trainer.CompletedUpdates() == 0 && trainer.LastUpdate().update == 0 && trainer.LastUpdate().policyLoss == 0.F
            && trainer.LastUpdate().criticRows == 0,
        "an interrupted update is not counted and reports no statistics");

    // The same failure after a completed update goes back to that update, not to the start.
    Models trained = MakeModels(5);
    Models reference = MakeModels(5);
    ppokit::graph::StandardTeamRandom trainedRandom(11);
    ppokit::graph::StandardTeamRandom referenceRandom(11);
    Trainer failing(trained, trainedRandom, Agents, 24, settings);
    Trainer plain(reference, referenceRandom, Agents, 24, settings);
    TeamReach trainedSimulation(3);
    TeamReach referenceSimulation(3);
    Check(!UpdateThrows(failing, trainedSimulation) && !UpdateThrows(plain, referenceSimulation)
            && SameParameters(trained.Actor(), reference.Actor()),
        "a first update completes, the same on both teams");
    failing.SetHooks(hooks);
    Check(UpdateThrows(failing, trainedSimulation), "the second update fails");
    Check(SameParameters(trained.Actor(), reference.Actor()) && SameParameters(trained.Critic(), reference.Critic())
            && SameOptimizerState(trained.ActorOptimizer(), reference.ActorOptimizer())
            && SameOptimizerState(trained.CriticOptimizer(), reference.CriticOptimizer())
            && failing.CompletedUpdates() == 1,
        "a failure during the second update keeps the models of the first one");
}

/** @brief Phases of an update, in order, at which the host's hook may throw (HostedUpdateHooks). */
enum class UpdatePhase
{
    Began,
    BaselinesDone,
    AdvantagesDone,
    EpochDone,
    Finished,
};

/** @brief Hooks that throw at `phase` and nowhere else. */
ppokit::runtime::HostedUpdateHooks HooksFailingAt(UpdatePhase phase)
{
    auto const fail = [phase](UpdatePhase now) {
        if (now == phase)
        {
            throw std::runtime_error("the host fails during the update");
        }
    };
    ppokit::runtime::HostedUpdateHooks hooks;
    hooks.began = [fail](std::uint64_t, std::size_t) { fail(UpdatePhase::Began); };
    hooks.baselinesDone = [fail] { fail(UpdatePhase::BaselinesDone); };
    hooks.advantagesDone = [fail] { fail(UpdatePhase::AdvantagesDone); };
    hooks.epochDone = [fail](std::size_t) { fail(UpdatePhase::EpochDone); };
    hooks.finished = [fail](ppokit::runtime::TeamUpdateStatistics const&) { fail(UpdatePhase::Finished); };
    return hooks;
}

/**
 * @brief A second update that fails at any phase, with value statistics and an entropy
 *        schedule: before the baselines, after them, after the value statistics are
 *        published, between epochs, after the update was counted. Each time the trainer is
 *        left at the first update: count, value statistics, weights and optimizers.
 */
void FailureAtEveryPhaseIsUndone()
{
    TeamPpoSettings settings;
    settings.minibatch = 16;
    settings.epochs = 2;
    settings.entropyCoefficient = 0.01F;
    settings.entropySchedule = ppokit::core::EntropySchedule::Linear;
    settings.finalEntropyCoefficient = 0.001F;
    settings.entropyScheduleUpdates = 10;
    settings.valueNormalization = ppokit::core::ValueNormalization::Running;
    for (UpdatePhase const phase : {UpdatePhase::Began, UpdatePhase::BaselinesDone, UpdatePhase::AdvantagesDone,
             UpdatePhase::EpochDone, UpdatePhase::Finished})
    {
        std::string const where = "update failing at phase " + std::to_string(static_cast<int>(phase)) + ": ";
        Models trained = MakeModels(5);
        Models reference = MakeModels(5);
        ppokit::graph::StandardTeamRandom trainedRandom(11);
        ppokit::graph::StandardTeamRandom referenceRandom(11);
        Trainer failing(trained, trainedRandom, Agents, 24, settings);
        Trainer plain(reference, referenceRandom, Agents, 24, settings);
        TeamReach trainedSimulation(3);
        TeamReach referenceSimulation(3);
        Check(!UpdateThrows(failing, trainedSimulation) && !UpdateThrows(plain, referenceSimulation),
            where + "a first update completes on both teams");
        failing.SetHooks(HooksFailingAt(phase));
        Check(UpdateThrows(failing, trainedSimulation) && failing.UpdateFailed(), where + "the second update fails");
        ppokit::core::RunningMoments const& value = failing.ValueStatistics().Moments();
        ppokit::core::RunningMoments const& expected = plain.ValueStatistics().Moments();
        Check(failing.CompletedUpdates() == 1 && failing.LastUpdate().update == 0
                && value.count == expected.count && value.mean == expected.mean && value.m2 == expected.m2,
            where + "the count and the value statistics are those of the first update");
        Check(SameParameters(trained.Actor(), reference.Actor()) && SameParameters(trained.Critic(), reference.Critic())
                && SameOptimizerState(trained.ActorOptimizer(), reference.ActorOptimizer())
                && SameOptimizerState(trained.CriticOptimizer(), reference.CriticOptimizer()),
            where + "the models are those of the first update");
    }
}

/** @brief Models that record what the trainer sends, for the mechanics. */
struct RecordingModels
{
    std::size_t paddingRows = 0;
    std::vector<float> evaluated;
    std::size_t actorSteps = 0;
    std::size_t criticSteps = 0;
    float maskedGradient = 0.F;
    float trainingMeanShift = 0.F;
    std::vector<float const*> lastActorRows;

    std::size_t ObservationSize() const noexcept { return 1; }
    std::size_t CriticSize() const noexcept { return 1; }
    std::size_t ActionSize() const noexcept { return 1; }
    float LogStd(std::size_t) const { return -1.F; }
    void ActorMeans(float const* const* rows, std::size_t count, float* means)
    {
        for (std::size_t row = 0; row < count; ++row)
        {
            means[row] = rows[row] == nullptr ? 0.F : 0.1F * rows[row][0];
        }
    }
    void CriticValues(float const* const* rows, std::size_t count, float* values)
    {
        for (std::size_t row = 0; row < count; ++row)
        {
            paddingRows += rows[row] == nullptr ? 1 : 0;
            if (rows[row] != nullptr) evaluated.push_back(rows[row][0]);
            values[row] = rows[row] == nullptr ? 0.F : rows[row][0];
        }
    }
    void ActorForward(float const* const* rows, std::size_t count, float* means)
    {
        lastActorRows.assign(rows, rows + count);
        ActorMeans(rows, count, means);
        for (std::size_t row = 0; row < count; ++row)
        {
            if (rows[row] != nullptr) means[row] += trainingMeanShift;
        }
    }
    void ActorBackwardAndStep(float const* gradients, float const*)
    {
        // Observations of destroyed agents are negative in this test.
        for (std::size_t row = 0; row < lastActorRows.size(); ++row)
        {
            if (lastActorRows[row] != nullptr && lastActorRows[row][0] < 0.F)
            {
                maskedGradient += std::abs(gradients[row]);
            }
        }
        ++actorSteps;
    }
    /** @brief Training forward: same values, padding not counted (only the baselines are). */
    void CriticForward(float const* const* rows, std::size_t count, float* values)
    {
        for (std::size_t row = 0; row < count; ++row)
        {
            values[row] = rows[row] == nullptr ? 0.F : rows[row][0];
        }
    }
    void CriticBackwardAndStep(float const*) { ++criticSteps; }
};

/** @brief A finite double shift either side of the largest KL the float report can hold. */
void NormalizationShiftFitsTheReport()
{
    struct ShiftModels final : RecordingModels
    {
        float mean = 0.F;
        bool published = false;
        void BeginUpdate() {}
        void RollbackUpdate() noexcept { published = false; }
        ShiftModels const& ObservationStatistics() const { return *this; }
        bool Running() const { return true; }
        void PublishObservationStatistics(float const* const*, std::size_t) { published = true; }
        float LogStd(std::size_t) const { return 0.F; }
        void ActorMeans(float const* const*, std::size_t count, float* means)
        {
            std::fill_n(means, count, published ? 0.F : mean);
        }
    };
    for (float const change : {88.F, 89.F})
    {
        ShiftModels models;
        // For action 0 and unit variance, log p(0 | 0) - log p(0 | mean) = mean^2 / 2.
        models.mean = std::sqrt(2.F * change);
        ppokit::graph::StandardTeamRandom random(5);
        TeamPpoSettings settings;
        settings.epochs = settings.minibatch = 1;
        HostedTrainer<ShiftModels, ppokit::graph::StandardTeamRandom> trainer(models, random, 1, 1, settings);
        auto& rollout = trainer.RolloutToFill();
        rollout.Current(0).end = StepEnd::Terminated;
        rollout.EndTeamStep();
        bool refused = false;
        try
        {
            trainer.UpdateFull();
        }
        catch (std::runtime_error const& error)
        {
            refused = std::string(error.what()).find("non-finite policy shift") != std::string::npos;
        }
        if (change == 88.F)
        {
            Check(!refused && models.published && trainer.LastUpdate().normalizationKl > 1e38F
                    && std::isfinite(trainer.LastUpdate().normalizationKl),
                "a representable shift passes without clipping");
        }
        else
        {
            Check(refused && !models.published && trainer.UpdateFailed() && trainer.CompletedUpdates() == 0,
                "a finite shift that would overflow the report rolls back the update");
        }
    }
}

/** @brief A scalar critic h' = h + x, V = h'. No graph code is used for this temporal oracle. */
void RecurrentBootstrapsAndReturns()
{
    struct Sum final : RecordingModels
    {
        std::size_t passes = 0;
        void CriticValuesFromStates(float const* const* inputs, float const* const* states, std::size_t rows,
            float* values, float* next)
        {
            for (std::size_t i = 0; i < rows; ++i)
            {
                if (!inputs[i]) continue;
                ++passes;
                values[i] = *states[i] + *inputs[i];
                if (next) next[i] = values[i];
            }
        }
        void CriticForwardSequences(float const* const* inputs, float const* const* states, std::size_t rows,
            float* values)
        {
            for (std::size_t i = 0; i < rows; ++i)
                if (inputs[i]) values[i] = (states[i] ? *states[i] : values[i - 1]) + *inputs[i];
        }
    } models;
    ppokit::graph::StandardTeamRandom random(27);
    TeamPpoSettings settings;
    settings.gamma = settings.lambda = 0.5F;
    settings.epochs = 1;
    settings.minibatch = 8;
    HostedTrainer<Sum, ppokit::graph::StandardTeamRandom> trainer(models, random, 1, 5, settings);
    trainer.UseCriticSequences(3, 1);
    auto& rows = trainer.RolloutToFill();
    // At the time limit the following episode has the *same* input. Its history differs.
    // The value after step 3 is a distinct lookahead. Neither lookahead moves the state.
    float const x[] = {1, 2, 2, 4, 5};
    float const following[] = {2, 2, 0, 7, 6};
    StepEnd const ends[] = {StepEnd::Running, StepEnd::Truncated, StepEnd::Terminated, StepEnd::Running, StepEnd::Running};
    for (std::size_t step = 0; step < 5; ++step)
    {
        auto& row = rows.Current(0);
        row.critic[0] = x[step];
        row.nextCritic[0] = following[step];
        row.end = ends[step];
        row.reward = 1.F;
        row.learnable = step != 1 && step != 3;
        rows.EndTeamStep();
    }
    trainer.UpdateFull();
    float const values[] = {1, 3, 2, 4, 9};
    float const next[] = {3, 5, 0, 11, 15};
    // delta = 1 + .5 V' - V, A = delta + .25 A' inside an episode.
    float const advantages[] = {1.625F, 0.5F, -1.F, 2.375F, -0.5F};
    for (std::size_t i = 0; i < 5; ++i)
    {
        Check(rows[i].value == values[i] && rows[i].nextValue == next[i]
                && rows[i].valueTarget - values[i] == advantages[i],
            "recurrent value, bootstrap and unscaled advantage of step " + std::to_string(i));
    }
    Check(models.passes == 8 && trainer.LastUpdate().criticRows == 5 && trainer.LastUpdate().learnableRows == 3,
        "reuse only within a trajectory, keep destroyed members and skip terminal bootstrap");
    float const* input = x;
    float value = 0.F;
    trainer.PeekCriticValues(&input, &value);
    Check(value == 10.F, "the running stream keeps 9 across updates, not the bootstrap state 15");
    trainer.ClearCriticMemory();
    trainer.PeekCriticValues(&input, &value);
    Check(value == 1.F, "an explicit restart clears the critic");
}

/** @brief A KL violation skips the actor step while the critic still learns. */
void TargetKlGuard()
{
    // 15: the policy moved much further than the bound of the ratio, 20, which alone would be under the limit of 22.5.
    for (float const target : {0.F, 0.01F, 15.F})
    {
        RecordingModels models;
        ppokit::graph::StandardTeamRandom random(7);
        TeamPpoSettings settings;
        settings.minibatch = 2;
        settings.epochs = 2;
        settings.targetKl = target;
        HostedTrainer<RecordingModels, ppokit::graph::StandardTeamRandom> trainer(models, random, 2, 2, settings);
        using Row = std::array<float, 1>;
        std::array<Row, 2> const observations{{{1.F}, {-1.F}}};
        std::array<Row, 2> const critics{{{0.5F}, {0.5F}}};
        auto const observationRows = RowsOf(observations);
        auto const criticRows = RowsOf(critics);
        std::array<AgentPresence, 2> const presence{AgentPresence::Active, AgentPresence::Destroyed};
        std::array<float, 2> actions{};
        std::array<float, 2> const rewards{1.F, 1.F};
        std::array<StepEnd, 2> const ends{StepEnd::Running, StepEnd::Running};
        for (int step = 0; step < 2; ++step)
        {
            trainer.ChooseActions(observationRows.data(), criticRows.data(), presence.data(), actions.data());
            if (step == 1) models.trainingMeanShift = 100.F;
            trainer.Observe(criticRows.data(), rewards.data(), ends.data());
        }
        auto const& statistics = trainer.LastUpdate();
        Check(models.criticSteps == 4, "target KL: critic updates every minibatch");
        if (target == 0.F)
            Check(models.actorSteps > 0 && statistics.actorKlSkips == 0, "target KL: zero disables the guard");
        else
            Check(models.actorSteps == 0 && statistics.actorKlSkips > 0, "target KL: violation skips actor steps");
    }
}

/** @brief A finite value error whose derivative overflows a float never reaches the critic. */
void OverflowingValueGradientIsRefused()
{
    RecordingModels models;
    ppokit::graph::StandardTeamRandom random(7);
    TeamPpoSettings settings;
    settings.minibatch = 1;
    settings.epochs = 1;
    HostedTrainer<RecordingModels, ppokit::graph::StandardTeamRandom> trainer(models, random, 1, 1, settings);
    float const observation = 1.F;
    float const state = 0.F;
    float const* const observationRow = &observation;
    float const* const stateRow = &state;
    AgentPresence const presence = AgentPresence::Active;
    float action = 0.F;
    float const reward = 2e38F;
    StepEnd const end = StepEnd::Terminated;
    trainer.ChooseActions(&observationRow, &stateRow, &presence, &action);
    bool refused = false;
    try
    {
        trainer.Observe(&stateRow, &reward, &end);
    }
    catch (std::runtime_error const& error)
    {
        refused = std::string(error.what()).find("non-finite value error") != std::string::npos;
    }
    Check(refused && models.criticSteps == 0, "a value gradient that overflows is refused before the critic steps");
}

/** @brief A non-finite objective stops the update before any gradient reaches the models. */
void NonFiniteUpdateIsRefused()
{
    static_assert(!ppokit::runtime::HasUpdateRollback<RecordingModels>::value,
        "models without BeginUpdate and RollbackUpdate are driven as before");
    RecordingModels models;
    ppokit::graph::StandardTeamRandom random(7);
    TeamPpoSettings settings;
    settings.minibatch = 2;
    settings.epochs = 1;
    HostedTrainer<RecordingModels, ppokit::graph::StandardTeamRandom> trainer(models, random, 2, 2, settings);
    using Row = std::array<float, 1>;
    std::array<Row, 2> const observations{{{1.F}, {2.F}}};
    std::array<Row, 2> const critics{{{0.5F}, {0.5F}}};
    auto const observationRows = RowsOf(observations);
    auto const criticRows = RowsOf(critics);
    std::array<AgentPresence, 2> const presence{AgentPresence::Active, AgentPresence::Active};
    std::array<float, 2> actions{};
    std::array<float, 2> const rewards{1.F, 0.F};
    std::array<StepEnd, 2> const ends{StepEnd::Running, StepEnd::Running};
    bool refused = false;
    for (int step = 0; step < 2 && !refused; ++step)
    {
        trainer.ChooseActions(observationRows.data(), criticRows.data(), presence.data(), actions.data());
        if (step == 1) models.trainingMeanShift = std::numeric_limits<float>::quiet_NaN();
        try
        {
            trainer.Observe(criticRows.data(), rewards.data(), ends.data());
        }
        catch (std::runtime_error const& error)
        {
            refused = std::string(error.what()).find("non-finite PPO objective") != std::string::npos;
        }
    }
    Check(refused && models.actorSteps == 0, "a non-finite objective is refused before the actor steps");
    Check(trainer.CompletedUpdates() == 0, "a refused update is not counted");
}

/**
 * @brief A head output the objective does not catch still sends nothing to the models.
 * @details An infinite mean gives a log-probability of -infinity: the bounded ratio is
 * finite, so is the objective, but 0 x infinity in the mean gradient is NaN.
 */
void NonFiniteGradientIsRefused()
{
    RecordingModels models;
    ppokit::graph::StandardTeamRandom random(7);
    TeamPpoSettings settings;
    settings.minibatch = 2;
    settings.epochs = 1;
    HostedTrainer<RecordingModels, ppokit::graph::StandardTeamRandom> trainer(models, random, 2, 2, settings);
    using Row = std::array<float, 1>;
    std::array<Row, 2> const observations{{{1.F}, {2.F}}};
    std::array<Row, 2> const critics{{{0.5F}, {0.5F}}};
    auto const observationRows = RowsOf(observations);
    auto const criticRows = RowsOf(critics);
    std::array<AgentPresence, 2> const presence{AgentPresence::Active, AgentPresence::Active};
    std::array<float, 2> actions{};
    std::array<float, 2> const rewards{1.F, 0.F};
    std::array<StepEnd, 2> const ends{StepEnd::Running, StepEnd::Running};
    bool refused = false;
    for (int step = 0; step < 2 && !refused; ++step)
    {
        trainer.ChooseActions(observationRows.data(), criticRows.data(), presence.data(), actions.data());
        if (step == 1) models.trainingMeanShift = -std::numeric_limits<float>::infinity();
        try
        {
            trainer.Observe(criticRows.data(), rewards.data(), ends.data());
        }
        catch (std::runtime_error const& error)
        {
            refused = std::string(error.what()).find("non-finite actor gradient") != std::string::npos;
        }
    }
    Check(refused && models.actorSteps == 0, "a non-finite actor gradient is refused before the actor steps");
    Check(trainer.CompletedUpdates() == 0 && trainer.LastUpdate().actorDerivativeL1 == 0.F,
        "an update refused for its gradient is not counted and leaves no statistics");
}

/** @brief r - 1 - log r at high precision by its series, for the small log-ratios of this test. */
long double SeriesApproximateKl(long double logRatio)
{
    long double sum = 0.0L;
    long double term = logRatio;
    for (int order = 2; order <= 21; ++order)
    {
        term *= logRatio / static_cast<long double>(order);
        sum += term;
    }
    return sum;
}

/**
 * @brief The reported approximate KL is the mean, over the rows that train the actor, of
 *        r - 1 - log r at the precision of the reference.
 * @details The policy moves by a thousandth of a mean between collection and update: the
 * log-ratios are around 1e-3, where the former float expression kept one digit at best.
 */
void ApproximateKlIsAccurateOnLearnableRows()
{
    constexpr int TeamSteps = 8;
    constexpr float Shift = 1e-3F;
    RecordingModels models;
    ppokit::graph::StandardTeamRandom random(11);
    TeamPpoSettings settings;
    // One minibatch, one epoch: every row is scored once, with the same shifted policy.
    settings.minibatch = 2 * TeamSteps;
    settings.epochs = 1;
    HostedTrainer<RecordingModels, ppokit::graph::StandardTeamRandom> trainer(models, random, 2, TeamSteps, settings);
    using Row = std::array<float, 1>;
    std::array<Row, 2> const critics{{{0.5F}, {0.5F}}};
    auto const criticRows = RowsOf(critics);
    // The second agent is destroyed: its rows train the critic only and must not enter the mean.
    std::array<AgentPresence, 2> const presence{AgentPresence::Active, AgentPresence::Destroyed};
    std::array<float, 2> const rewards{1.F, 1.F};
    std::array<StepEnd, 2> const ends{StepEnd::Running, StepEnd::Running};
    long double reference = 0.0L;
    long double former = 0.0L;
    for (int step = 0; step < TeamSteps; ++step)
    {
        std::array<Row, 2> const observations{{{0.25F * static_cast<float>(step + 1)}, {-1.F}}};
        auto const observationRows = RowsOf(observations);
        std::array<float, 2> actions{};
        trainer.ChooseActions(observationRows.data(), criticRows.data(), presence.data(), actions.data());
        // The log-ratio of the learnable row, in the float arithmetic of the trainer.
        float const mean = 0.1F * observations[0][0];
        float const collected = ppokit::heads::GaussianAxisLogDensity(actions[0], mean, -1.F);
        float const updated = ppokit::heads::GaussianAxisLogDensity(actions[0], mean + Shift, -1.F);
        float const logRatio = updated - collected;
        reference += SeriesApproximateKl(static_cast<long double>(logRatio));
        former += static_cast<long double>(std::max(0.F, std::exp(logRatio) - 1.F - logRatio));
        if (step + 1 == TeamSteps) models.trainingMeanShift = Shift;
        trainer.Observe(criticRows.data(), rewards.data(), ends.data());
    }
    reference /= TeamSteps;
    former /= TeamSteps;
    auto const& statistics = trainer.LastUpdate();
    Check(statistics.learnableRows == TeamSteps && statistics.criticRows == 2 * TeamSteps,
        "approximate KL: the rollout holds as many learnable rows as team steps");
    Check(reference > 0.0L && std::isfinite(statistics.approximateKl) && statistics.approximateKl > 0.F,
        "approximate KL: finite and positive for a policy that moved");
    Check(std::abs(static_cast<long double>(statistics.approximateKl) - reference) <= 1e-6L * reference,
        "approximate KL: the mean over the learnable rows matches the reference to six digits");
    Check(std::abs(former - reference) > 1e-3L * reference,
        "approximate KL: the former float expression was off by more than a thousandth on the same rows");
}

/** @brief Settings that would give NaN gradients are refused at construction. */
void InvalidSettingsAreRefused()
{
    auto const refused = [](TeamPpoSettings const& settings) {
        RecordingModels models;
        ppokit::graph::StandardTeamRandom random(1);
        try
        {
            HostedTrainer<RecordingModels, ppokit::graph::StandardTeamRandom> trainer(models, random, 2, 2, settings);
        }
        catch (std::invalid_argument const&)
        {
            return true;
        }
        return false;
    };
    TeamPpoSettings settings;
    Check(!refused(settings), "default team settings are accepted");
    settings.entropyCoefficient = std::numeric_limits<float>::quiet_NaN();
    Check(refused(settings), "a NaN entropy coefficient is refused");
    settings.entropyCoefficient = -0.1F;
    Check(refused(settings), "a negative entropy coefficient is refused");
    settings = {};
    settings.clip = std::numeric_limits<float>::infinity();
    Check(refused(settings), "an infinite clipping range is refused");
    settings = {};
    settings.gamma = std::numeric_limits<float>::quiet_NaN();
    Check(refused(settings), "a NaN discount is refused");
}

void Mechanics()
{
    RecordingModels models;
    ppokit::graph::StandardTeamRandom random(1);
    TeamPpoSettings settings;
    settings.minibatch = 4;
    settings.epochs = 2;
    HostedTrainer<RecordingModels, ppokit::graph::StandardTeamRandom> trainer(models, random, 2, 5, settings);
    using Row = std::array<float, 1>;

    bool refused = false;
    try
    {
        std::array<Row, 2> const critics{};
        std::array<float, 2> rewards{};
        std::array<StepEnd, 2> ends{};
        trainer.Observe(RowsOf(critics).data(), rewards.data(), ends.data());
    }
    catch (std::logic_error const&)
    {
        refused = true;
    }
    Check(refused, "Observe before ChooseActions is refused");

    bool updated = false;
    for (int step = 0; step < 5; ++step)
    {
        // Agent 1 is destroyed: its observation is negative so the models can spot its rows.
        std::array<Row, 2> const observations{{{1.F + static_cast<float>(step)}, {-1.F}}};
        auto const observationRows = RowsOf(observations);
        std::array<Row, 2> const criticValues{{{0.5F}, {0.5F}}};
        auto const critics = RowsOf(criticValues);
        std::array<AgentPresence, 2> presence{AgentPresence::Active, AgentPresence::Destroyed};
        std::array<float, 2> actions{};
        trainer.ChooseActions(observationRows.data(), critics.data(), presence.data(), actions.data());
        if (step == 0)
        {
            refused = false;
            try
            {
                trainer.ChooseActions(observationRows.data(), critics.data(), presence.data(), actions.data());
            }
            catch (std::logic_error const&)
            {
                refused = true;
            }
            Check(refused, "a second ChooseActions without feedback is refused");
        }
        std::array<float, 2> rewards{1.F, 1.F};
        std::array<StepEnd, 2> ends{StepEnd::Running, StepEnd::Running};
        updated = trainer.Observe(critics.data(), rewards.data(), ends.data());
    }
    Check(updated, "the fifth team step fills the rollout and updates");
    // 10 rows, minibatches of 4: 3 batches per epoch, the last one with 2 padding rows.
    Check(models.criticSteps == 3 * 2 && models.actorSteps <= 3 * 2, "one optimizer step per minibatch and network");
    Check(models.paddingRows == 2 * 2, "baselines pad the last minibatch (value and next value)");
    Check(models.maskedGradient == 0.F, "destroyed agents send no gradient to the actor");
    Check(trainer.LastUpdate().learnableRows == 5 && trainer.LastUpdate().criticRows == 10,
        "statistics count available and critic rows");
}

/**
 * @brief The value after a step is that of the next step when both read the same critic input; the end of an episode,
 *        the end of the rollout and an agent that leaves the team keep a value of their own.
 */
void NextValuesAreComputedOnce()
{
    using Row = std::array<float, 1>;
    constexpr int Steps = 6;
    RecordingModels models;
    ppokit::graph::StandardTeamRandom random(1);
    TeamPpoSettings settings;
    settings.minibatch = 5;
    settings.epochs = 1;
    // Without lambda, an advantage is reward + gamma * V(next) - V(now): their mean tells the values that were used.
    settings.gamma = 0.5F;
    settings.lambda = 0.F;
    HostedTrainer<RecordingModels, ppokit::graph::StandardTeamRandom> trainer(models, random, 2, Steps, settings);
    std::vector<float> expected;
    double advantages = 0.0;
    std::size_t members = 0;
    for (int step = 0; step < Steps; ++step)
    {
        // Two episodes of three steps, the first cut by a time limit; agent 1 belongs to the first one only.
        bool const ends = step % 3 == 2;
        bool const alone = step >= 3;
        auto const value = [](int of, int agent) { return static_cast<float>(10 * of + agent); };
        std::array<Row, 2> const observations{{{1.F}, {1.F}}};
        std::array<Row, 2> const critics{{{value(step, 0)}, {value(step, 1)}}};
        // What the last step of an episode leads to is not the first step of the next one. The zero of agent 1 is what
        // its row holds in the next episode, where it is no member.
        std::array<Row, 2> const next{{{ends ? 1000.F + critics[0][0] : value(step + 1, 0)},
            {ends ? 0.F : value(step + 1, 1)}}};
        std::array<AgentPresence, 2> const presence{
            AgentPresence::Active, alone ? AgentPresence::Absent : AgentPresence::Active};
        std::array<float, 2> actions{};
        trainer.ChooseActions(RowsOf(observations).data(), RowsOf(critics).data(), presence.data(), actions.data());
        std::array<float, 2> const rewards{1.F, 1.F};
        std::array<StepEnd, 2> stepEnds{};
        stepEnds.fill(ends ? StepEnd::Truncated : StepEnd::Running);
        trainer.Observe(RowsOf(next).data(), rewards.data(), stepEnds.data());
        for (std::size_t agent = 0; agent < (alone ? 1U : 2U); ++agent)
        {
            expected.push_back(critics[agent][0]);
            if (ends) expected.push_back(next[agent][0]);
            advantages += std::abs(1.0 + 0.5 * next[agent][0] - critics[agent][0]);
            ++members;
        }
    }
    std::sort(expected.begin(), expected.end());
    std::sort(models.evaluated.begin(), models.evaluated.end());
    Check(models.evaluated == expected, "every critic input of the rollout is evaluated once");
    Check(std::abs(trainer.LastUpdate().advantageAbsMean - advantages / static_cast<double>(members)) < 1e-3,
        "every advantage reads the value of the state its step leads to");
    std::array<Row, 2> const inputs{{{3.F}, {4.F}}};
    std::array<float, 2> values{};
    trainer.PeekCriticValues(RowsOf(inputs).data(), values.data());
    Check(values[0] == 3.F && values[1] == 4.F, "a stateless critic peek needs no sequence interface");
}

/**
 * @brief A destroyed agent does not act: its action is zero whatever its row holds, its team
 *        mate draws what it would draw beside an agent that acts, and the update runs.
 */
void DestroyedAgentsDoNotAct()
{
    using Row = std::array<float, 1>;
    std::array<Row, 2> const criticValues{{{0.5F}, {0.5F}}};
    auto const critics = RowsOf(criticValues);
    std::array<float, 2> const rewards{1.F, 1.F};
    std::array<StepEnd, 2> const ends{StepEnd::Running, StepEnd::Running};
    TeamPpoSettings settings;
    settings.minibatch = 4;
    settings.epochs = 1;
    for (float const ignored : {-1.F, 0.F, std::numeric_limits<float>::quiet_NaN()})
    {
        RecordingModels models;
        RecordingModels bothModels;
        ppokit::graph::StandardTeamRandom random(3);
        ppokit::graph::StandardTeamRandom bothRandom(3);
        HostedTrainer<RecordingModels, ppokit::graph::StandardTeamRandom> trainer(models, random, 2, 3, settings);
        HostedTrainer<RecordingModels, ppokit::graph::StandardTeamRandom> both(bothModels, bothRandom, 2, 3, settings);
        bool zero = true;
        bool sameMate = true;
        bool finite = true;
        for (int step = 0; step < 3; ++step)
        {
            std::array<Row, 2> const alive{{{1.F + static_cast<float>(step)}, {-1.F}}};
            std::array<Row, 2> const observations{{alive[0], {ignored}}};
            std::array<AgentPresence, 2> const alivePresence{AgentPresence::Active, AgentPresence::Active};
            std::array<AgentPresence, 2> const presence{AgentPresence::Active, AgentPresence::Destroyed};
            std::array<float, 2> actions{7.F, 7.F};
            std::array<float, 2> bothActions{};
            trainer.ChooseActions(RowsOf(observations).data(), critics.data(), presence.data(), actions.data());
            both.ChooseActions(RowsOf(alive).data(), critics.data(), alivePresence.data(), bothActions.data());
            zero = zero && actions[1] == 0.F;
            sameMate = sameMate && actions[0] == bothActions[0] && random.Engine() == bothRandom.Engine();
            trainer.Observe(critics.data(), rewards.data(), ends.data());
            finite = finite && std::isfinite(trainer.RolloutRows()[static_cast<std::size_t>(step) * 2 + 1].observation[0]);
            both.Observe(critics.data(), rewards.data(), ends.data());
        }
        Check(zero, "a destroyed agent gives the simulation a zero action");
        Check(sameMate, "the loss of an agent does not shift the draws of the others");
        Check(finite && trainer.CompletedUpdates() == 1 && trainer.LastUpdate().criticRows == 6,
            "a destroyed agent trains the critic whatever its observation holds");
    }
}

} // namespace

int main()
{
    try
    {
        Mechanics();
        NextValuesAreComputedOnce();
        DestroyedAgentsDoNotAct();
        RecurrentBootstrapsAndReturns();
        TargetKlGuard();
        NormalizationShiftFitsTheReport();
        NonFiniteUpdateIsRefused();
        OverflowingValueGradientIsRefused();
        NonFiniteGradientIsRefused();
        ApproximateKlIsAccurateOnLearnableRows();
        InterruptedUpdateLeavesNoTrace();
        FailureAtEveryPhaseIsUndone();
        InvalidSettingsAreRefused();
        TeamGradientClipping();
        TeamBatchesAreRowsOneByOne(2 * Models::BatchRows + 7, 2);
        // 108 rows besides the padding: two batches, forward for the outputs and again for the gradients.
        TeamBatchesAreRowsOneByOne(1, 8);
        HeldPassesAreNeverStale();
        AFailedPassIsNotHeld();
        AbsentRowsTrainAsASmallerTeam();
        TeamLearnsToReach();
    }
    catch (std::exception const& error)
    {
        std::cerr << "FAILED: unexpected exception: " << error.what() << '\n';
        ++failures;
    }
    if (failures != 0)
    {
        std::cerr << failures << " hosted trainer check(s) failed\n";
        return 1;
    }
    std::cout << "PPOKit hosted trainer tests passed\n";
    return 0;
}
