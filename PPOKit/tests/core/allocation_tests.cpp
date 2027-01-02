// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The hot paths of the common engine do not allocate: collection and update of a
 *        PPO policy with every head family, of a policy with convolutions, of a hosted
 *        MAPPO team, and of the collectors that play for a learner.
 * @details The rule of the engine: no allocation in per-step actor, critic, observation and reward
 * loops. The global operator new of this program counts its calls; each path runs once to
 * let buffers reach their size, then must not allocate at all.
 *
 * The first update does allocate, and an allocation may fail anywhere in it: operator new
 * can be told to fail one call (failingAllocation). Failing each allocation of a first PPO
 * and MAPPO update in turn checks that the update is undone wherever it stops: before the
 * epochs, after the value statistics are published, inside the epochs and the publication of
 * the observation statistics.
 */
#include "../graph/collection_support.hpp"

#include "ppokit/algorithms/collectors.hpp"
#include "ppokit/algorithms/registry.hpp"
#include "ppokit/graph/graph_learner.hpp"
#include "ppokit/graph/team_graph_models.hpp"
#include "ppokit/runtime/hosted_trainer.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

std::atomic<long> allocations{0};
/** @brief Number (in `allocations`) of the one call of operator new that fails; 0 for none. */
std::atomic<long> failingAllocation{0};

#if defined(_MSC_VER) && defined(_ITERATOR_DEBUG_LEVEL) && _ITERATOR_DEBUG_LEVEL != 0
/** @brief MSVC's checked containers allocate in noexcept constructors: a failure there terminates. */
constexpr bool AllocationsMayFail = false;
#else
constexpr bool AllocationsMayFail = true;
#endif

} // namespace

void* operator new(std::size_t size)
{
    if (++allocations == failingAllocation)
    {
        throw std::bad_alloc();
    }
    if (void* const memory = std::malloc(size == 0 ? 1 : size))
    {
        return memory;
    }
    throw std::bad_alloc();
}

void operator delete(void* memory) noexcept
{
    std::free(memory);
}

void operator delete(void* memory, std::size_t) noexcept
{
    std::free(memory);
}

namespace {

using ppokit::graph::Activation;
using ppokit::graph::Conv1dNode;
using ppokit::graph::Conv2dNode;
using ppokit::graph::ConvPadding;
using ppokit::graph::Graph;
using ppokit::graph::GridPadding;
using ppokit::graph::GruNode;
using ppokit::graph::HeadKind;
using ppokit::graph::HeadNode;
using ppokit::graph::MlpNode;
using ppokit::graph::Shape;

int failures = 0;

/** @brief Literal descriptions: a check in a measured path must not allocate. */
void Check(bool condition, char const* description)
{
    if (!condition)
    {
        std::cerr << "FAILED: " << description << '\n';
        ++failures;
    }
}

void Check(bool condition, std::string const& description)
{
    Check(condition, description.c_str());
}

constexpr std::size_t ObservationSize = 6;
constexpr std::size_t ActionSize = 4;
using Learner = ppokit::graph::GraphLearner<ObservationSize, ActionSize>;

/** @brief An actor trunk of two layers followed by the given heads, each an output. */
Graph Actor(std::vector<std::pair<HeadKind, std::size_t>> const& heads)
{
    Graph actor;
    auto const input = actor.AddInput("state", Shape::Vector(ObservationSize));
    auto const trunk =
        actor.AddNode("trunk", std::make_unique<MlpNode>(ObservationSize, 2, 16, Activation::Tanh), {input});
    for (std::size_t head = 0; head < heads.size(); ++head)
    {
        actor.AddOutput(actor.AddNode("head" + std::to_string(head),
            std::make_unique<HeadNode>(heads[head].first, 16, heads[head].second), {trunk}));
    }
    return actor;
}

Graph Critic(std::size_t inputs)
{
    Graph critic;
    auto const input = critic.AddInput("state", Shape::Vector(inputs));
    auto const trunk = critic.AddNode("trunk", std::make_unique<MlpNode>(inputs, 2, 16, Activation::Tanh), {input});
    critic.AddOutput(critic.AddNode("value", std::make_unique<HeadNode>(HeadKind::Value, 16, 1), {trunk}));
    return critic;
}

/** @brief Heads of the mixed learner: one Gaussian, one Bernoulli, a 3-way choice and a masked 2-way choice. */
ppokit::graph::PolicyLayout MixedLayout()
{
    ppokit::graph::PolicyLayout layout;
    layout.actorInputs = {{0, Shape::Vector(ObservationSize), std::nullopt}};
    layout.criticInputs = {{0, Shape::Vector(ObservationSize), std::nullopt}};
    layout.heads.gaussianAxes = {0};
    layout.heads.bernoulliAxes = {1};
    ppokit::heads::CategoricalComponent choice;
    choice.axis = 2;
    choice.categories = 3;
    layout.heads.categorical.push_back(choice);
    choice.axis = 3;
    choice.categories = 2;
    choice.maskOffset = 4;
    layout.heads.categorical.push_back(choice);
    return layout;
}

ppokit::core::PpoSettings MixedSettings()
{
    ppokit::core::PpoSettings settings;
    settings.minibatch = 32;
    settings.epochs = 2;
    settings.entropyCoefficient = 0.01;
    settings.maxGradientNorm = 0.5;
    settings.targetKl = 0.05;
    return settings;
}

Learner MakeMixedLearner(ppokit::graph::PolicyLayout layout = MixedLayout(),
    ppokit::core::PpoSettings const& settings = MixedSettings())
{
    return Learner(Actor({{HeadKind::Gaussian, 1}, {HeadKind::Bernoulli, 1}, {HeadKind::Categorical, 5}}),
        Critic(ObservationSize), std::move(layout), settings);
}

/** @brief Running statistics for the first `values` values of an observation, the others raw. */
ppokit::core::ObservationNormalizationSpec RunningNormalization(std::size_t values, std::size_t size)
{
    ppokit::core::ObservationNormalizationSpec spec;
    for (std::size_t value = 0; value < size; ++value)
    {
        spec.featureOf.push_back(value < values ? value : ppokit::core::ObservationNormalizationSpec::Raw);
        spec.presenceOf.push_back(ppokit::core::ObservationNormalizationSpec::Raw);
    }
    spec.features.assign(values, ppokit::core::NormalizedFeature{});
    return spec;
}

/**
 * @brief The mixed learner with every option that keeps a state from one update to the next:
 *        running value and observation statistics, entropy schedule, KL-adaptive actor rate.
 */
Learner MakeStabilizedLearner()
{
    ppokit::graph::PolicyLayout layout = MixedLayout();
    // The two category masks stay raw.
    layout.observationNormalization = RunningNormalization(4, ObservationSize);
    ppokit::core::PpoSettings settings = MixedSettings();
    settings.valueNormalization = ppokit::core::ValueNormalization::Running;
    settings.entropySchedule = ppokit::core::EntropySchedule::Linear;
    settings.finalEntropyCoefficient = 0.001;
    settings.entropyScheduleUpdates = 10;
    settings.learningRateSchedule = ppokit::core::LearningRateSchedule::KlAdaptive;
    return MakeMixedLearner(std::move(layout), settings);
}

void Collect(Learner& learner, Learner::Buffer& buffer, Learner::Observation& observation)
{
    while (!buffer.Full())
    {
        auto const decision = learner.Decide(observation);
        ppokit::runtime::Transition<double, ObservationSize, ActionSize> row;
        row.observation = observation;
        row.action = decision.action;
        row.logProbability = decision.logProbability;
        row.value = decision.value;
        row.reward = static_cast<double>(decision.action[0]);
        observation[0] = 0.5F * decision.action[0];
        row.nextValue = learner.Value(observation);
        buffer.Append(row);
    }
}

void SingleAgentPathsDoNotAllocate()
{
    Learner learner = MakeMixedLearner();
    Learner::Buffer buffer(128);
    Learner::Observation observation{0.1F, 0.2F, -0.3F, 0.4F, 1.F, 1.F};
    Collect(learner, buffer, observation);
    learner.Update(buffer);
    long before = allocations;
    Collect(learner, buffer, observation);
    Check(allocations == before, "PPO collection (Decide, Value, Append) does not allocate");
    before = allocations;
    learner.Update(buffer);
    Check(allocations == before, "a PPO update (every head family, KL guard, gradient clipping) does not allocate");
    before = allocations;
    Learner::Action const action = learner.Mean(observation);
    Check(allocations == before && action[2] >= 0.F, "deterministic inference does not allocate");
}

/**
 * @brief The observation read as a grid of 2 rows x 3 columns by a grid convolution, then
 *        as a ring by two stacked line convolutions (the second with a stride), then the
 *        given head.
 */
Graph ConvolutionNetwork(HeadKind head, std::size_t outputs)
{
    constexpr std::size_t Filters = 4;
    Graph network;
    auto const input = network.AddInput("state", Shape::Vector(ObservationSize));
    auto const grid = network.AddNode("grid",
        std::make_unique<Conv2dNode>(ObservationSize, 1, 2, 3, Filters, 2, 1, GridPadding::CircularWidth,
            Activation::Tanh),
        {input});
    std::size_t const gridded = network.At(grid).OutputShape().width;
    auto const scan = network.AddNode("scan",
        std::make_unique<Conv1dNode>(gridded, Filters, Filters, 3, 1, ConvPadding::Circular, Activation::Tanh),
        {grid});
    std::size_t const scanned = network.At(scan).OutputShape().width;
    auto const deeper = network.AddNode("deeper",
        std::make_unique<Conv1dNode>(scanned, Filters, Filters, 2, 2, ConvPadding::Zero, Activation::Relu), {scan});
    std::size_t const features = network.At(deeper).OutputShape().width;
    network.AddOutput(network.AddNode("head", std::make_unique<HeadNode>(head, features, outputs), {deeper}));
    return network;
}

void ConvolutionPathsDoNotAllocate()
{
    ppokit::graph::PolicyLayout layout;
    layout.actorInputs = {{0, Shape::Vector(ObservationSize), std::nullopt}};
    layout.criticInputs = {{0, Shape::Vector(ObservationSize), std::nullopt}};
    layout.heads.gaussianAxes = {0, 1, 2, 3};
    ppokit::core::PpoSettings settings;
    settings.minibatch = 32;
    settings.epochs = 2;
    Learner learner(ConvolutionNetwork(HeadKind::Gaussian, ActionSize), ConvolutionNetwork(HeadKind::Value, 1),
        std::move(layout), settings);
    Learner::Buffer buffer(128);
    Learner::Observation observation{0.1F, 0.2F, -0.3F, 0.4F, 1.F, 1.F};
    Collect(learner, buffer, observation);
    learner.Update(buffer);
    long before = allocations;
    Collect(learner, buffer, observation);
    Check(allocations == before, "PPO collection through convolutions does not allocate");
    before = allocations;
    learner.Update(buffer);
    Check(allocations == before, "a PPO update through convolutions (batches of rows) does not allocate");
}

/** @brief The observation through a layer, then a memory of 12 values, then the given head. */
Graph MemoryNetwork(HeadKind head, std::size_t outputs, std::size_t inputs = ObservationSize)
{
    constexpr std::size_t Memory = 12;
    Graph network;
    auto const input = network.AddInput("state", Shape::Vector(inputs));
    auto const seen =
        network.AddNode("seen", std::make_unique<MlpNode>(inputs, 1, 8, Activation::Tanh), {input});
    auto const memory = network.AddNode("memory", std::make_unique<GruNode>(8, Memory), {seen});
    network.AddOutput(network.AddNode("head", std::make_unique<HeadNode>(head, Memory, outputs), {memory}));
    return network;
}

/**
 * @brief Networks with memory, driven as ppokit-run drives them: decide, value the next
 *        observation, append, report the step; episodes of 7 steps cut the sequences of 5.
 */
void MemoryPathsDoNotAllocate()
{
    constexpr std::size_t Rows = 128;
    ppokit::graph::PolicyLayout layout;
    layout.actorInputs = {{0, Shape::Vector(ObservationSize), std::nullopt}};
    layout.criticInputs = {{0, Shape::Vector(ObservationSize), std::nullopt}};
    layout.heads.gaussianAxes = {0, 1, 2, 3};
    ppokit::core::PpoSettings settings;
    settings.minibatch = 32;
    settings.epochs = 2;
    ppokit::graph::GraphLearnerCore learner(MemoryNetwork(HeadKind::Gaussian, ActionSize),
        MemoryNetwork(HeadKind::Value, 1), std::move(layout), settings, ObservationSize, ActionSize);
    learner.SetSequenceLength(5);
    learner.ReserveRollout(Rows);
    ppokit::runtime::DynamicRolloutBuffer buffer(Rows, ObservationSize, ActionSize);
    ppokit::runtime::DynamicTransition row;
    row.observation = {0.1F, 0.2F, -0.3F, 0.4F, 1.F, 1.F};
    row.action.resize(ActionSize);
    std::vector<float> next = row.observation;
    auto const collect = [&]() {
        while (!buffer.Full())
        {
            learner.Decide(row.observation.data(), row.action.data(), row.logProbability, row.value);
            row.reward = static_cast<double>(row.action[0]);
            next[0] = 0.5F * row.action[0];
            row.end = buffer.Size() % 7 == 6 ? ppokit::runtime::StepEnd::Truncated : ppokit::runtime::StepEnd::Running;
            row.nextValue = learner.Value(next.data());
            buffer.Append(row);
            learner.RecordStep(buffer.Size() - 1, 0, row.end);
            std::copy(next.begin(), next.end(), row.observation.begin());
        }
    };
    collect();
    learner.Update(buffer);
    long before = allocations;
    collect();
    Check(allocations == before, "PPO collection with memories (states kept and recorded) does not allocate");
    before = allocations;
    learner.Update(buffer);
    Check(allocations == before, "a PPO update through sequences (memories, back through time) does not allocate");
    before = allocations;
    learner.StartEpisodes();
    learner.Mean(row.observation.data(), row.action.data());
    Check(allocations == before, "deterministic inference with a memory does not allocate");
}

using TeamTrainer = ppokit::runtime::HostedTrainer<ppokit::graph::TeamGraphModels, ppokit::graph::StandardTeamRandom>;

ppokit::core::PpoSettings TeamModelSettings()
{
    ppokit::core::PpoSettings settings;
    settings.minibatch = 16;
    settings.epochs = 2;
    return settings;
}

/** @brief Team models: a Gaussian actor of two actions on 6 values, a critic on 5. */
ppokit::graph::TeamGraphModels MakeTeamModels()
{
    return ppokit::graph::TeamGraphModels(Actor({{HeadKind::Gaussian, 2}}), Critic(5),
        {{0, Shape::Vector(ObservationSize), std::nullopt}}, {{0, Shape::Vector(5), std::nullopt}}, TeamModelSettings(),
        ObservationSize, 5, 2);
}

ppokit::runtime::TeamPpoSettings TeamSettings()
{
    ppokit::runtime::TeamPpoSettings settings;
    settings.minibatch = 16;
    settings.epochs = 2;
    settings.entropyCoefficient = 0.01F;
    return settings;
}

/**
 * @brief Steps a team of three (active, destroyed, absent) until the trainer updates.
 * @param failingInUpdate When not 0, the allocation of that number, counted from the Observe
 *        that fills the rollout (that runs the update), fails (failingAllocation).
 * @throws What the update throws.
 */
void RunTeamUntilUpdate(TeamTrainer& trainer, long failingInUpdate = 0)
{
    std::array<float, 18> observations{};
    std::array<float, 15> critics{};
    std::array<float const*, 3> const observationRows{observations.data(), observations.data() + 6, nullptr};
    std::array<float const*, 3> const criticRows{critics.data(), critics.data() + 5, nullptr};
    std::array<ppokit::runtime::AgentPresence, 3> const presence{ppokit::runtime::AgentPresence::Active,
        ppokit::runtime::AgentPresence::Destroyed, ppokit::runtime::AgentPresence::Absent};
    std::array<ppokit::runtime::StepEnd, 3> ends{};
    std::array<float, 6> actions{};
    std::array<float, 3> rewards{};
    bool updated = false;
    for (std::size_t step = 0; !updated; ++step)
    {
        observations[0] = 0.01F * static_cast<float>(step);
        critics[0] = observations[0];
        trainer.ChooseActions(observationRows.data(), criticRows.data(), presence.data(), actions.data());
        rewards[0] = actions[0];
        ends.fill(step % 8 == 7 ? ppokit::runtime::StepEnd::Truncated : ppokit::runtime::StepEnd::Running);
        if (failingInUpdate != 0 && trainer.CollectedTeamSteps() + 1 == trainer.TeamSteps())
        {
            failingAllocation = allocations + failingInUpdate;
        }
        updated = trainer.Observe(criticRows.data(), rewards.data(), ends.data());
    }
}

void TeamPathsDoNotAllocate()
{
    ppokit::graph::TeamGraphModels models = MakeTeamModels();
    ppokit::graph::StandardTeamRandom random(11);
    TeamTrainer trainer(models, random, 3, 16, TeamSettings());
    RunTeamUntilUpdate(trainer);
    long const before = allocations;
    RunTeamUntilUpdate(trainer);
    Check(allocations == before && trainer.CompletedUpdates() == 2,
        "a MAPPO rollout and its update (absent and destroyed agents) do not allocate");
}

std::vector<float> TeamState(ppokit::graph::TeamGraphModels& models);
bool SameMoments(ppokit::core::RunningMoments const& left, ppokit::core::RunningMoments const& right) noexcept;

/**
 * @brief A team whose actor remembers, driven as the team learner drives it: the actor runs
 *        from the state of each agent, the states a step started from are recorded, and the
 *        update trains on sequences of 4 steps cut by episodes of 6.
 */
void TeamMemoryPathsDoNotAllocate(bool normalize, bool criticMemory = false)
{
    constexpr std::size_t Agents = 3;
    constexpr std::size_t TeamSteps = 16;
    constexpr std::size_t SequenceLength = 4;
    ppokit::core::PpoSettings settings;
    settings.minibatch = 16;
    settings.epochs = 2;
    ppokit::graph::TeamGraphModels models(MemoryNetwork(HeadKind::Gaussian, 2),
        criticMemory ? MemoryNetwork(HeadKind::Value, 1, 5) : Critic(5),
        {{0, Shape::Vector(ObservationSize), std::nullopt}}, {{0, Shape::Vector(5), std::nullopt}}, settings,
        ObservationSize, 5, 2);
    if (normalize) models.NormalizeObservations(RunningNormalization(4, ObservationSize));
    models.ReserveSequences(SequenceLength);
    ppokit::graph::StandardTeamRandom random(11);
    ppokit::runtime::TeamPpoSettings teamSettings;
    teamSettings.minibatch = 16;
    teamSettings.epochs = 2;
    ppokit::runtime::HostedTrainer<ppokit::graph::TeamGraphModels, ppokit::graph::StandardTeamRandom> trainer(
        models, random, Agents, TeamSteps, teamSettings);
    std::size_t const stateSize = models.ActorStateSize();
    std::vector<float> states(Agents * stateSize, 0.F);
    std::vector<float> nextStates(Agents * stateSize, 0.F);
    std::vector<float> recorded(TeamSteps * Agents * stateSize, 0.F);
    trainer.UseActorSequences(SequenceLength, recorded.data(), stateSize);
    if (criticMemory) trainer.UseCriticSequences(SequenceLength, models.CriticStateSize());
    std::array<float const*, Agents> const stateRows{states.data(), states.data() + stateSize,
        states.data() + 2 * stateSize};
    std::array<float, 18> observations{};
    std::array<float, 15> critics{};
    std::array<float, 6> means{};
    std::array<float const*, Agents> const observationRows{observations.data(), observations.data() + 6, nullptr};
    std::array<float const*, Agents> const criticRows{critics.data(), critics.data() + 5, nullptr};
    std::array<ppokit::runtime::AgentPresence, Agents> const presence{ppokit::runtime::AgentPresence::Active,
        ppokit::runtime::AgentPresence::Destroyed, ppokit::runtime::AgentPresence::Absent};
    std::array<ppokit::runtime::StepEnd, Agents> ends{};
    std::array<float, 6> actions{};
    std::array<float, Agents> rewards{};
    std::array<float, Agents> peek{};
    auto const runUntilUpdate = [&] {
        bool updated = false;
        for (std::size_t step = 0; !updated; ++step)
        {
            observations[0] = 0.01F * static_cast<float>(step);
            critics[0] = observations[0];
            if (criticMemory && step == 1)
            {
                peek.back() = 1.F;
                trainer.PeekCriticValues(criticRows.data(), peek.data());
                Check(peek.back() == 0.F, "the diagnostic clears the absent agent's value on every call");
            }
            models.ActorMeansFromStates(observationRows.data(), stateRows.data(), Agents, means.data(),
                nextStates.data());
            std::copy(states.begin(), states.end(),
                recorded.begin() + static_cast<std::ptrdiff_t>(trainer.CollectedTeamSteps() * Agents * stateSize));
            std::copy_n(nextStates.begin(), 2 * stateSize, states.begin());
            trainer.ChooseActionsFromMeans(observationRows.data(), means.data(), criticRows.data(), presence.data(),
                actions.data());
            rewards[0] = actions[0];
            bool const ended = step % 6 == 5;
            ends.fill(ended ? ppokit::runtime::StepEnd::Truncated : ppokit::runtime::StepEnd::Running);
            updated = trainer.Observe(criticRows.data(), rewards.data(), ends.data());
            if (ended)
            {
                std::fill(states.begin(), states.end(), 0.F);
            }
        }
    };
    runUntilUpdate();
    long const before = allocations;
    runUntilUpdate();
    Check(allocations == before && trainer.CompletedUpdates() == 2,
        "a MAPPO rollout and its update through the sequences of an actor with memory do not allocate");
    if (normalize)
    {
        auto const parameters = TeamState(models);
        auto const moments = models.ObservationStatistics().Moments();
        ppokit::runtime::HostedUpdateHooks hooks;
        hooks.epochDone = [&](std::size_t) {
            Check(SameMoments(moments[0], models.ObservationStatistics().Moments()[0]),
                "statistics are frozen in every epoch");
        };
        bool published = false;
        hooks.finished = [&](auto const&) {
            published = models.ObservationStatistics().Moments()[0].count == 3.0 * TeamSteps;
            throw std::runtime_error("stop after publication");
        };
        trainer.SetHooks(hooks);
        try
        {
            runUntilUpdate();
        }
        catch (std::runtime_error const&)
        {
        }
        Check(published && trainer.UpdateFailed() && trainer.CompletedUpdates() == 2 && parameters == TeamState(models)
                && std::equal(moments.begin(), moments.end(), models.ObservationStatistics().Moments().begin(), SameMoments),
            "an interruption after publication restores actor, critic, both optimizers and running moments");
    }
}

/** @brief A training checkpoint of `learner` without its header line, which holds the date. */
std::string TrainingPayload(Learner& learner)
{
    ppokit::artifacts::ArtifactIdentity identity;
    identity.task = "allocation";
    identity.backend = "graph";
    identity.observationSize = ObservationSize;
    identity.actionSize = ActionSize;
    std::filesystem::path const file = std::filesystem::temp_directory_path() / "ppokit_allocation_rollback.ppokit";
    learner.SaveTraining(file, identity);
    std::ifstream input(file, std::ios::binary);
    std::string const text((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
    input.close();
    std::filesystem::remove(file);
    return text.substr(text.find('\n') + 1);
}

bool SameStatistics(ppokit::core::UpdateStatistics const& left, ppokit::core::UpdateStatistics const& right)
{
    return left.updates == right.updates && left.policyLoss == right.policyLoss && left.valueLoss == right.valueLoss
        && left.entropy == right.entropy && left.approximateKl == right.approximateKl
        && left.explainedVariance == right.explainedVariance && left.actorLearningRate == right.actorLearningRate
        && left.entropyCoefficient == right.entropyCoefficient && left.valueMean == right.valueMean
        && left.normalizationKl == right.normalizationKl;
}

/**
 * @brief Each allocation of a first PPO update with every stabilization fails in turn. The
 *        update is undone wherever it stops: the learner is as before it (weights, Adam
 *        states, value and observation statistics, kept values, count), a save writes update
 *        N, and the update retried trains as on a learner that never failed, bit for bit.
 */
void FailedAllocationsUndoAPpoUpdate()
{
    Learner::Observation const start{0.1F, 0.2F, -0.3F, 0.4F, 1.F, 1.F};
    Learner reference = MakeStabilizedLearner();
    std::string const beforeUpdate = TrainingPayload(reference);
    Learner::Buffer referenceRollout(128);
    Learner::Observation observation = start;
    Collect(reference, referenceRollout, observation);
    ppokit::core::UpdateStatistics const expected = reference.Update(referenceRollout);
    std::string const afterUpdate = TrainingPayload(reference);
    long undone = 0;
    for (long failing = 1;; ++failing)
    {
        Learner learner = MakeStabilizedLearner();
        Learner::Buffer rollout(128);
        observation = start;
        Collect(learner, rollout, observation);
        std::uint64_t const evaluations = learner.CriticEvaluations();
        bool failed = false;
        failingAllocation = allocations + failing;
        try
        {
            learner.Update(rollout);
        }
        catch (std::bad_alloc const&)
        {
            failed = true;
        }
        failingAllocation = 0;
        if (!failed)
        {
            Check(TrainingPayload(learner) == afterUpdate, "PPO rollback: once no allocation fails, the update completes");
            break;
        }
        ++undone;
        std::string const where = "PPO rollback: allocation " + std::to_string(failing) + " of the first update fails: ";
        Check(learner.UpdateFailed() && learner.Updates() == 0 && rollout.Full(), where + "the update is not made");
        Check(TrainingPayload(learner) == beforeUpdate,
            where + "weights, Adam states, value and observation statistics are those of before, a save is update N");
        // The value of the last observation of the rollout is still kept: no critic pass.
        (void)learner.Value(observation);
        Check(learner.CriticEvaluations() == evaluations, where + "the values kept are kept");
        Check(SameStatistics(learner.Update(rollout), expected) && TrainingPayload(learner) == afterUpdate,
            where + "the update retried is the one of a learner that never failed, bit for bit");
    }
    Check(undone > 0, "PPO rollback: the first update allocates");
}

/** @brief Weights and Adam states of both networks of team models, one after the other. */
std::vector<float> TeamState(ppokit::graph::TeamGraphModels& models)
{
    std::vector<float> state;
    for (Graph* network : {&models.Actor(), &models.Critic()})
    {
        for (ppokit::graph::Parameter const* parameter : network->Parameters())
        {
            state.insert(state.end(), parameter->value.begin(), parameter->value.end());
        }
    }
    for (ppokit::graph::Adam* optimizer : {&models.ActorOptimizer(), &models.CriticOptimizer()})
    {
        ppokit::graph::Adam::State const saved = optimizer->Save();
        state.push_back(static_cast<float>(saved.steps));
        for (auto const* moments : {&saved.first, &saved.second})
        {
            for (std::vector<float> const& tensor : *moments)
            {
                state.insert(state.end(), tensor.begin(), tensor.end());
            }
        }
    }
    return state;
}

bool SameMoments(ppokit::core::RunningMoments const& left, ppokit::core::RunningMoments const& right) noexcept
{
    return left.count == right.count && left.mean == right.mean && left.m2 == right.m2;
}

/**
 * @brief Each allocation of a first MAPPO update (running value and observation statistics)
 *        fails in turn: the update is undone wherever it stops, and remembered as failed.
 */
void FailedAllocationsUndoATeamUpdate()
{
    ppokit::graph::TeamGraphModels untouched = MakeTeamModels();
    untouched.NormalizeObservations(RunningNormalization(4, ObservationSize));
    std::vector<float> const before = TeamState(untouched);
    ppokit::runtime::TeamPpoSettings settings = TeamSettings();
    settings.valueNormalization = ppokit::core::ValueNormalization::Running;
    long undone = 0;
    for (long failing = 1;; ++failing)
    {
        ppokit::graph::TeamGraphModels models = MakeTeamModels();
        models.NormalizeObservations(RunningNormalization(4, ObservationSize));
        ppokit::graph::StandardTeamRandom random(11);
        TeamTrainer trainer(models, random, 3, 16, settings);
        bool failed = false;
        try
        {
            RunTeamUntilUpdate(trainer, failing);
        }
        catch (std::bad_alloc const&)
        {
            failed = true;
        }
        failingAllocation = 0;
        if (!failed)
        {
            Check(trainer.CompletedUpdates() == 1, "MAPPO rollback: once no allocation fails, the update completes");
            break;
        }
        ++undone;
        std::string const where = "MAPPO rollback: allocation " + std::to_string(failing) + " fails: ";
        Check(trainer.UpdateFailed() && trainer.CompletedUpdates() == 0 && trainer.LastUpdate().update == 0
                && trainer.CollectedTeamSteps() == trainer.TeamSteps(),
            where + "the update is not made, and is remembered as failed");
        Check(TeamState(models) == before && SameMoments(trainer.ValueStatistics().Moments(), {})
                && models.ObservationStatistics().Moments().size() == 4
                && SameMoments(models.ObservationStatistics().Moments()[0], {}),
            where + "weights, optimizers, value and observation statistics are those of before");
    }
    Check(undone > 0, "MAPPO rollback: the first update allocates");
}

/** @brief A collector plays whole rollouts without allocating, for one agent and for a team, with a memory. */
void CollectorsDoNotAllocate()
{
    using namespace ppokit::tests::collection;
    for (bool const team : {false, true})
    {
        Variant variant;
        variant.memory = "gru";
        Project const project(team, variant);
        std::string snapshot;
        if (team)
        {
            snapshot = std::string(ppokit::algorithms::MakeTeam(project.Setup())->Sharing()->Snapshot(0, 2));
        }
        else
        {
            snapshot = std::string(ppokit::algorithms::MakeSingleAgent(project.Setup())->Sharing()->Snapshot(0, 2));
        }
        auto const collector = ppokit::algorithms::MakeCollector(project.Setup(2));
        Game first(project, 0);
        Game second(project, 1);
        std::vector<Game*> const games{&first, &second};
        Buffers buffers(games);
        long before = 0;
        for (int rollout = 0; rollout < 2; ++rollout)
        {
            for (Game* const game : games) game->Reset();
            collector->Load(snapshot);
            if (rollout == 1) collector->RestartEpisode();
            before = allocations;
            while (!collector->Full())
            {
                collector->Act(buffers.observations.data(), buffers.available.data(), buffers.actions.data());
                for (std::size_t game = 0; game < games.size(); ++game)
                {
                    games[game]->Step();
                    buffers.ends[game] = games[game]->end;
                }
                collector->Observe(buffers.observations.data(), buffers.available.data(), buffers.rewards.data(), buffers.ends.data());
                GoOn(games);
            }
            before = allocations - before;
        }
        Check(before == 0, team ? "a collector of a team does not allocate while it plays" : "a collector of one agent does not allocate while it plays");
    }
}

} // namespace

int main()
{
    SingleAgentPathsDoNotAllocate();
    ConvolutionPathsDoNotAllocate();
    MemoryPathsDoNotAllocate();
    TeamPathsDoNotAllocate();
    TeamMemoryPathsDoNotAllocate(false);
    TeamMemoryPathsDoNotAllocate(true);
    TeamMemoryPathsDoNotAllocate(true, true);
    CollectorsDoNotAllocate();
    if (AllocationsMayFail)
    {
        FailedAllocationsUndoAPpoUpdate();
        FailedAllocationsUndoATeamUpdate();
    }
    if (failures != 0)
    {
        std::cerr << failures << " allocation check(s) failed\n";
        return EXIT_FAILURE;
    }
    std::cout << "PPOKit allocation tests passed\n";
    return EXIT_SUCCESS;
}
