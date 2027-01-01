// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The collection, the updates and the files of DQN.
 */
#include "ppokit/algorithms/dqn_algorithm.hpp"

#include "ppokit/artifacts/atomic_file.hpp"
#include "ppokit/graph/checkpoint_io.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <locale>
#include <stdexcept>
#include <string>
#include <utility>

namespace ppokit::algorithms {

namespace {

void CopyValues(std::vector<graph::Parameter*> const& parameters, std::vector<std::vector<float>>& values)
{
    values.resize(parameters.size());
    for (std::size_t tensor = 0; tensor < parameters.size(); ++tensor) values[tensor] = parameters[tensor]->value;
}

} // namespace

struct DqnAlgorithm::Totals final
{
    double loss = 0.0;
    double value = 0.0;
    double target = 0.0;
    double targetSquares = 0.0;
    double errorSquares = 0.0;
    double norm = 0.0;
};

DqnAlgorithm::DqnAlgorithm(AlgorithmSetup const& setup)
    : DqnAlgorithm(setup, schema::MakePolicyLayout(setup.graphs, setup.task))
{
}

void DqnAlgorithm::Decide(float const* observation, float* action, double& logProbability, double& value,
    std::size_t environment)
{
    collection_.RequireEnvironment(environment);
    float const* const row = collection_.Checked(observation);
    DecideRows(&row, &action, &logProbability, &value, 1);
}

void DqnAlgorithm::DecideAll(float const* const* observations, float* const* actions, double* logProbabilities,
    double* values)
{
    for (std::size_t first = 0; first < Environments(); first += online_.ReservedRows())
    {
        std::size_t const rows = std::min(online_.ReservedRows(), Environments() - first);
        for (std::size_t row = 0; row < rows; ++row) collection_.Checked(observations[first + row]);
        DecideRows(observations + first, actions + first, logProbabilities + first, values + first, rows);
    }
}

void DqnAlgorithm::Best(float const* observation, float* action)
{
    float const* const row = collection_.Checked(observation);
    Bind(online_, onlineInputs_, &row, 1);
    BindActions(QValues(online_, 0), observation);
    distribution_.Mode(action);
}

double DqnAlgorithm::Value(float const* observation, std::size_t environment)
{
    collection_.Follow(observation, environment);
    return 0.0;
}

void DqnAlgorithm::ValueAll(std::uint32_t const* environments, float const* const* observations, double* values,
    std::size_t count)
{
    for (std::size_t index = 0; index < count; ++index) values[index] = Value(observations[index], environments[index]);
}

void DqnAlgorithm::Append(AlgorithmStep const& step, std::size_t environment)
{
    float const chosen = step.action[0];
    if (!(chosen >= 0.F) || chosen >= static_cast<float>(actions_))
        throw std::invalid_argument("PPOKit DQN: the action is not one of the task");
    collection_.Append(step, step.action, environment);
}

core::UpdateStatistics DqnAlgorithm::Update()
{
    if (!Full()) throw std::invalid_argument("PPOKit DQN: an update requires every step of its collection");
    graph::ParallelScope const threads(parallel_);
    core::UpdateStatistics statistics;
    backup_.Capture(optimizer_);
    CopyValues(targetParameters_, targetBackup_);
    std::uint64_t const stepsBefore = gradientSteps_;
    try
    {
        Learn(statistics);
    }
    catch (...)
    {
        backup_.Restore();
        for (std::size_t tensor = 0; tensor < targetParameters_.size(); ++tensor)
            targetParameters_[tensor]->value.swap(targetBackup_[tensor]);
        gradientSteps_ = stepsBefore;
        updateFailed_ = true;
        throw;
    }
    statistics.entropyCoefficient = settings_.Exploration(updates_);
    statistics.actorLearningRate = settings_[core::DqnParameter::LearningRate];
    statistics.updates = ++updates_;
    collection_.Restart();
    randomAtLastUpdate_ = random_;
    updateFailed_ = false;
    return statistics;
}

void DqnAlgorithm::SaveTraining(std::filesystem::path const& file, artifacts::ArtifactIdentity const& identity)
{
    Write(file, identity, artifacts::ArtifactKind::Training);
}

void DqnAlgorithm::SavePolicy(std::filesystem::path const& file, artifacts::ArtifactIdentity const& identity)
{
    Write(file, identity, artifacts::ArtifactKind::Policy);
}

void DqnAlgorithm::LoadTraining(std::filesystem::path const& file, artifacts::ArtifactIdentity const& expected)
{
    std::string const source = file.filename().string();
    std::ifstream in(file, std::ios::binary);
    if (!in) throw std::runtime_error(source + ": cannot open the checkpoint");
    in.imbue(std::locale::classic());
    artifacts::ArtifactHeader const header = artifacts::ReadCompatibleHeader(in, expected, source, true);
    // Everything is read before anything is applied: a damaged file leaves the learner as it was.
    auto const sizes = graph::checkpoint::SizesOf(onlineParameters_);
    auto const online = graph::checkpoint::ReadTensors(in, "actor", sizes, source);
    auto const target = graph::checkpoint::ReadTensors(in, graph::checkpoint::DqnTargetLabel, sizes, source);
    graph::Adam::State state = graph::checkpoint::ReadAdam(in, "dqn_adam", onlineParameters_, source);
    std::mt19937 const random = graph::checkpoint::ReadRandomState(in, source);
    graph::checkpoint::RequireLabel(in, "dqn_steps", source);
    std::uint64_t steps = 0;
    if (!(in >> steps)) throw std::runtime_error(source + ": damaged checkpoint: invalid number of steps");
    artifacts::RequirePayloadEnd(in, source);
    optimizer_.ValidateState(state);
    graph::checkpoint::Apply(online, onlineParameters_);
    graph::checkpoint::Apply(target, targetParameters_);
    optimizer_.Restore(std::move(state));
    random_ = random;
    randomAtLastUpdate_ = random;
    settings_.Set(core::DqnParameter::Seed, static_cast<double>(header.seed));
    gradientSteps_ = steps;
    updates_ = header.updates;
    updateFailed_ = false;
    collection_.Clear();
}

float const* DqnAlgorithm::Q(float const* observation)
{
    float const* const row = collection_.Checked(observation);
    Bind(online_, onlineInputs_, &row, 1);
    return QValues(online_, 0);
}

DqnAlgorithm::DqnAlgorithm(AlgorithmSetup const& setup, graph::PolicyLayout layout)
    : settings_(setup.plan.dqn), observationSize_(setup.task.observation.size),
      online_(schema::BuildGraph(setup.graphs.actor)), target_(schema::BuildGraph(setup.graphs.actor)),
      onlineInputs_(layout.actorInputs, observationSize_), targetInputs_(layout.actorInputs, observationSize_),
      distribution_(std::move(layout.heads), setup.task.actionSize, observationSize_),
      actions_(distribution_.CategoricalLogits()), noPreference_(actions_, 0.F),
      normalizer_(std::move(layout.observationNormalization)),
      random_(static_cast<std::uint32_t>(settings_.Whole(core::DqnParameter::Seed))),
      onlineParameters_(online_.Parameters()), targetParameters_(target_.Parameters()),
      optimizer_(onlineParameters_, graph::AdamFor(setup.plan.Settings(), settings_[core::DqnParameter::LearningRate])),
      collection_("DQN", settings_.Whole(core::DqnParameter::RolloutSteps), settings_.Whole(core::DqnParameter::ReplaySteps),
          observationSize_, settings_.Whole(core::DqnParameter::Environments)),
      replay_(collection_.Memory())
{
    RequireChoices();
    online_.Initialize(random_);
    CopyOnlineToTarget();
    randomAtLastUpdate_ = random_;
    online_.SkipInputGradients();
    std::size_t const passRows = online_.ConvolutionPassRows(BatchRows);
    online_.Reserve(passRows);
    target_.PrepareForInference();
    target_.Reserve(passRows);
    onlineInputs_.Reserve(passRows);
    targetInputs_.Reserve(passRows);
    normalized_.assign(normalizer_.Enabled() ? passRows * observationSize_ : 0, 0.F);
    rows_.assign(passRows, nullptr);
    chosen_.assign(setup.task.actionSize, 0.F);
    gradient_.assign(passRows * actions_, 0.F);
}

void DqnAlgorithm::RequireChoices() const
{
    if (distribution_.CategoricalComponents() != 1 || distribution_.GaussianSize() != 0
        || distribution_.BernoulliSize() != 0)
    {
        throw std::invalid_argument("DQN learns one choice among a few actions: task.json must have one "
                                    "\"categorical\" action and nothing else (PPO learns the others)");
    }
    if (online_.StateSize() != 0)
        throw std::invalid_argument("DQN does not train a network with a memory (gru, lstm): use PPO");
    if (normalizer_.Running())
    {
        throw std::invalid_argument("DQN does not learn with \"normalize\": \"running\": its replay memory would mix "
                                    "observations of different scales. Give fixed scales in task.json, or use PPO");
    }
}

void DqnAlgorithm::Bind(graph::Graph& network, graph::InputBinder& inputs, float const* const* observations, std::size_t count)
{
    for (std::size_t row = 0; row < count; ++row)
    {
        rows_[row] = observations[row];
        if (!normalizer_.Enabled()) continue;
        float* const normalized = normalized_.data() + row * observationSize_;
        normalizer_.Normalize(observations[row], normalized);
        rows_[row] = normalized;
    }
    network.Forward(inputs.BindRows(rows_.data(), count), count);
    float const* const values = QValues(network, 0);
    if (!std::all_of(values, values + count * actions_, [](float value) { return std::isfinite(value); }))
        throw std::runtime_error("PPOKit DQN: non-finite network output");
}

float const* DqnAlgorithm::QValues(graph::Graph const& network, std::size_t row) const noexcept
{
    return network.Output(0).values + row * actions_;
}

void DqnAlgorithm::BindActions(float const* values, float const* observation) noexcept
{
    heads::HeadOutputs outputs;
    outputs.categoricalLogits = values;
    distribution_.Bind(outputs, observation);
}

std::size_t DqnAlgorithm::Preferred(float const* values, float const* observation)
{
    BindActions(values, observation);
    distribution_.Mode(chosen_.data());
    return static_cast<std::size_t>(chosen_[0]);
}

void DqnAlgorithm::DecideRows(float const* const* observations, float* const* actions, double* logProbabilities, double* values,
    std::size_t count)
{
    double const exploration = settings_.Exploration(updates_);
    Bind(online_, onlineInputs_, observations, count);
    for (std::size_t row = 0; row < count; ++row)
    {
        graph::LearnerRandom random(random_);
        bool const explores = random.Uniform() < exploration;
        // Equal values: every allowed action has the same chance.
        BindActions(explores ? noPreference_.data() : QValues(online_, row), observations[row]);
        if (explores) (void)distribution_.Sample(random, actions[row]);
        else distribution_.Mode(actions[row]);
        logProbabilities[row] = 0.0;
        values[row] = QValues(online_, row)[static_cast<std::size_t>(actions[row][0])];
    }
}

void DqnAlgorithm::Learn(core::UpdateStatistics& statistics)
{
    std::size_t const steps = settings_.Whole(core::DqnParameter::GradientSteps);
    std::size_t const targetEvery = settings_.Whole(core::DqnParameter::TargetEvery);
    std::size_t const minibatch = settings_.Whole(core::DqnParameter::Minibatch);
    if (probes_ != nullptr) probes_->Reset();
    Totals totals;
    batch_.resize(minibatch);
    targets_.resize(minibatch);
    for (std::size_t step = 0; step < steps; ++step)
    {
        graph::LearnerRandom random(random_);
        for (std::size_t& drawn : batch_)
            drawn = std::min(replay_.Size() - 1,
                static_cast<std::size_t>(random.Uniform() * static_cast<double>(replay_.Size())));
        online_.ZeroGradients();
        for (std::size_t first = 0; first < minibatch; first += online_.ReservedRows())
        {
            std::size_t const rows = std::min(online_.ReservedRows(), minibatch - first);
            ReadTargets(first, rows);
            AccumulateGradients(first, rows, step + 1 == steps, totals);
        }
        if (step + 1 == steps && probes_ != nullptr) probes_->ObserveGradients();
        double const maximum = settings_[core::DqnParameter::MaxGradientNorm];
        totals.norm += maximum > 0.0 ? optimizer_.ClipGradientNorm(maximum) : optimizer_.GradientNorm();
        optimizer_.Step();
        if (++gradientSteps_ % targetEvery == 0) CopyOnlineToTarget();
    }
    double const samples = static_cast<double>(steps) * static_cast<double>(minibatch);
    statistics.valueLoss = totals.loss / samples;
    statistics.valueMean = totals.value / samples;
    statistics.actorGradientNorm = totals.norm / static_cast<double>(steps);
    double const mean = totals.target / samples;
    double const variance = totals.targetSquares / samples - mean * mean;
    statistics.explainedVariance = variance > 0.0 ? 1.0 - totals.errorSquares / samples / variance : 0.0;
    if (!std::isfinite(statistics.valueLoss) || !std::isfinite(statistics.actorGradientNorm))
        throw std::runtime_error("PPOKit DQN: the update diverged (a loss is not finite)");
}

void DqnAlgorithm::ReadTargets(std::size_t first, std::size_t count)
{
    std::size_t following = 0;
    for (std::size_t row = 0; row < count; ++row)
    {
        targets_[first + row] = replay_.Reward(batch_[first + row]);
        float const* const next = replay_.Following(batch_[first + row]);
        if (next == nullptr) continue;
        // A game cut in a state that allows no action: nothing can follow, the step is worth its reward.
        BindActions(noPreference_.data(), next);
        if (!distribution_.HasChoice()) continue;
        nextRows_[following] = next;
        nextOf_[following++] = first + row;
    }
    if (following == 0) return;
    bool const twice = settings_[core::DqnParameter::DoubleTargets] != 0.0;
    Bind(target_, targetInputs_, nextRows_.data(), following);
    if (twice) Bind(online_, onlineInputs_, nextRows_.data(), following);
    float const gamma = static_cast<float>(settings_[core::DqnParameter::Gamma]);
    for (std::size_t row = 0; row < following; ++row)
    {
        float const* const values = QValues(target_, row);
        std::size_t const action = Preferred(twice ? QValues(online_, row) : values, nextRows_[row]);
        targets_[nextOf_[row]] += gamma * values[action];
    }
}

void DqnAlgorithm::AccumulateGradients(std::size_t first, std::size_t count, bool probed, Totals& totals)
{
    for (std::size_t row = 0; row < count; ++row) nextRows_[row] = replay_.Observation(batch_[first + row]);
    Bind(online_, onlineInputs_, nextRows_.data(), count);
    if (probed && probes_ != nullptr) probes_->ObserveForward();
    std::fill(gradient_.begin(), gradient_.end(), 0.F);
    bool const squared = settings_.Loss() == core::DqnLoss::Squared;
    for (std::size_t row = 0; row < count; ++row)
    {
        std::size_t const action = replay_.Action(batch_[first + row]);
        double const value = QValues(online_, row)[action];
        double const target = targets_[first + row];
        double const error = value - target;
        double const size = std::abs(error);
        totals.loss += squared || size <= 1.0 ? 0.5 * error * error : size - 0.5;
        totals.value += value;
        totals.target += target;
        totals.targetSquares += target * target;
        totals.errorSquares += error * error;
        double const slope = squared ? error : std::clamp(error, -1.0, 1.0);
        gradient_[row * actions_ + action] = static_cast<float>(slope / static_cast<double>(batch_.size()));
    }
    online_.Backward(gradient_.data());
}

void DqnAlgorithm::CopyOnlineToTarget()
{
    for (std::size_t tensor = 0; tensor < targetParameters_.size(); ++tensor)
        targetParameters_[tensor]->value = onlineParameters_[tensor]->value;
}

void DqnAlgorithm::Write(std::filesystem::path const& file, artifacts::ArtifactIdentity const& identity,
    artifacts::ArtifactKind kind)
{
    artifacts::ArtifactHeader header;
    header.kind = kind;
    header.identity = identity;
    header.updates = updates_;
    header.seed = static_cast<std::uint32_t>(settings_.Whole(core::DqnParameter::Seed));
    header.created = artifacts::UtcNow();
    artifacts::WriteFileAtomically(
        file,
        [&](std::ostream& out) {
            out << artifacts::HeaderLine(header);
            // As every algorithm does: the tools read the policy in this section, in both files.
            graph::checkpoint::WriteTensors(out, "actor", onlineParameters_);
            if (kind != artifacts::ArtifactKind::Training) return;
            graph::checkpoint::WriteTensors(out, graph::checkpoint::DqnTargetLabel, targetParameters_);
            graph::checkpoint::WriteAdam(out, "dqn_adam", optimizer_.Save());
            // After a failed update: the generator of the last completed one, whose networks are saved.
            graph::checkpoint::WriteRandomState(out, updateFailed_ ? randomAtLastUpdate_ : random_);
            out << "dqn_steps\n" << gradientSteps_ << '\n';
        },
        artifacts::AtomicWriteOptions{}, "PPOKit DQN checkpoint");
}

} // namespace ppokit::algorithms
