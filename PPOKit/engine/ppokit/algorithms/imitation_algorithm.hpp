// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file PPOKit/engine/ppokit/algorithms/imitation_algorithm.hpp
 * @brief Supervised learning of what a teacher does (behavioural cloning), for one agent.
 * @details D. Pomerleau, "Efficient Training of Artificial Neural Networks for Autonomous Navigation", Neural
 * Computation 3 (1991). The policy learns from the demonstrations of the project
 * (ppokit/demonstrations/demonstrations.hpp) and never plays: an update needs no step of the environment, so Full()
 * always holds. A gradient step draws B lines, each with the same chance, and descends the mean over them of
 *
 *     squared:     sum over the continuous components of (p - c)^2  -  sum over the others of log p(choice)
 *     likelihood:  - sum over every component of log p(action)
 *
 * where c is the command of the teacher and p the one of the policy, both brought to [-1, 1] by the bounds of
 * task.json, so that every component weighs the same whatever its unit. With "map": "tanh" p = tanh(u), u the output of
 * the actor; the likelihood is then the density of u at atanh(c), c held within +-(1 - 1e-6): a teacher at its bounds
 * would ask for an infinite u. The squared loss leaves the deviation of the policy as it was initialised. A component
 * that does not count in the state (task.json "active") takes no part.
 *
 * Whole episodes are kept aside (demonstrations::KeptAside) and measured after each update: how well the copy
 * follows the teacher on what it did not learn from. The critic of network.json is not used. "normalize": "running"
 * takes its statistics from the lines learned from, once, when a training starts.
 */
#pragma once

#include "ppokit/algorithms/algorithm.hpp"
#include "ppokit/artifacts/atomic_file.hpp"
#include "ppokit/core/imitation_settings.hpp"
#include "ppokit/core/observation_normalizer.hpp"
#include "ppokit/demonstrations/demonstrations.hpp"
#include "ppokit/graph/adam.hpp"
#include "ppokit/graph/checkpoint_io.hpp"
#include "ppokit/graph/graph.hpp"
#include "ppokit/graph/graph_learner.hpp"
#include "ppokit/graph/policy_layout.hpp"
#include "ppokit/heads/action_distribution.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <limits>
#include <locale>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ppokit::algorithms {

class ImitationAlgorithm final : public SingleAgentAlgorithm
{
public:
    /** @brief Largest |tanh(u)| whose u is learned with the likelihood loss. */
    static constexpr double LargestSquashed = 1.0 - 1e-6;
    /** @brief Lines kept aside that are measured after an update, at most: evenly spread over them. */
    static constexpr std::size_t MeasuredLines = 8192;

    /** @throws std::exception for a task, a network or demonstrations it cannot learn from, with what to change. */
    explicit ImitationAlgorithm(AlgorithmSetup const& setup)
        : ImitationAlgorithm(setup, demonstrations::LoadDemonstrations(setup.project, setup.task))
    {
    }

    /** @param lines Without any, the learner opens files and plays, and refuses to update. */
    ImitationAlgorithm(AlgorithmSetup const& setup, demonstrations::Demonstrations lines)
        : ImitationAlgorithm(setup, std::move(lines), schema::MakePolicyLayout(setup.graphs, setup.task))
    {
    }

    std::size_t Environments() const noexcept override { return 1; }

    void Decide(float const* observation, float* action, double& logProbability, double& value, std::size_t) override
    {
        Best(observation, action);
        logProbability = 0.0;
        value = 0.0;
    }
    void DecideAll(float const* const* observations, float* const* actions, double* logProbabilities,
        double* values) override
    {
        Decide(observations[0], actions[0], logProbabilities[0], values[0], 0);
    }
    void Best(float const* observation, float* action) override
    {
        Forward(&observation, 1);
        BindRow(0, observation);
        distribution_.Mode(action);
    }
    double Value(float const*, std::size_t) override { return 0.0; }
    void ValueAll(std::uint32_t const*, float const* const*, double* values, std::size_t count) override
    {
        std::fill_n(values, count, 0.0);
    }
    void Append(AlgorithmStep const&, std::size_t) override
    {
        throw std::logic_error("PPOKit imitation: it learns from the demonstrations of the project, not from steps");
    }

    /** @brief Nothing is collected: an update is always possible. */
    std::size_t Collected() const noexcept override { return 0; }
    std::size_t StepsPerUpdate() const noexcept override { return 0; }

    core::UpdateStatistics Update() override
    {
        if (learned_.empty()) throw std::logic_error("PPOKit imitation: it was given no demonstration to learn from");
        graph::ParallelScope const threads(parallel_);
        core::UpdateStatistics statistics;
        backup_.Capture(optimizer_);
        try
        {
            Learn(statistics);
            Measure(statistics);
        }
        catch (...)
        {
            backup_.Restore();
            updateFailed_ = true;
            throw;
        }
        statistics.actorLearningRate = settings_[core::ImitationParameter::LearningRate];
        statistics.updates = ++updates_;
        randomAtLastUpdate_ = random_;
        updateFailed_ = false;
        return statistics;
    }

    std::uint64_t Updates() const noexcept override { return updates_; }
    bool UpdateFailed() const noexcept override { return updateFailed_; }
    bool Recurrent() const noexcept override { return false; }
    void StartEpisodes() override {}

    void SaveTraining(std::filesystem::path const& file, artifacts::ArtifactIdentity const& identity) override
    {
        Write(file, identity, artifacts::ArtifactKind::Training);
    }
    void SavePolicy(std::filesystem::path const& file, artifacts::ArtifactIdentity const& identity) override
    {
        Write(file, identity, artifacts::ArtifactKind::Policy);
    }

    void LoadTraining(std::filesystem::path const& file, artifacts::ArtifactIdentity const& expected) override
    {
        std::string const source = file.filename().string();
        std::ifstream in(file, std::ios::binary);
        if (!in) throw std::runtime_error(source + ": cannot open the checkpoint");
        in.imbue(std::locale::classic());
        artifacts::ArtifactHeader const header = artifacts::ReadCompatibleHeader(in, expected, source, true);
        // Everything is read before anything is applied: a damaged file leaves the learner as it was.
        auto const values = graph::checkpoint::ReadTensors(in, "actor", graph::checkpoint::SizesOf(parameters_), source);
        core::ObservationNormalizer normalizer = normalizer_;
        if (normalizer.Running())
        {
            auto const moments = graph::checkpoint::ReadStatistics(in, "observation_statistics", normalizer.Moments().size(), source);
            try
            {
                normalizer.Restore(moments);
            }
            catch (std::invalid_argument const& failure)
            {
                throw std::runtime_error(source + ": damaged checkpoint: " + failure.what());
            }
        }
        graph::Adam::State state = graph::checkpoint::ReadAdam(in, graph::checkpoint::ImitationAdamLabel, parameters_, source);
        std::mt19937 const random = graph::checkpoint::ReadRandomState(in, source);
        artifacts::RequirePayloadEnd(in, source);
        optimizer_.ValidateState(state);
        graph::checkpoint::Apply(values, parameters_);
        optimizer_.Restore(std::move(state));
        normalizer_ = std::move(normalizer);
        random_ = random;
        randomAtLastUpdate_ = random;
        settings_.Set(core::ImitationParameter::Seed, static_cast<double>(header.seed));
        updates_ = header.updates;
        updateFailed_ = false;
    }

    void SetParallel(graph::Parallel* threads) noexcept override { parallel_ = threads; }
    graph::GraphProbes ActorProbes() override { return graph::GraphProbes(actor_); }
    std::optional<graph::GraphProbes> CriticProbes() override { return std::nullopt; }
    void SetProbes(graph::GraphProbes* actor, graph::GraphProbes* /*critic*/) noexcept override { probes_ = actor; }

    /** @brief For tests: the network, and the lines learned from and kept aside. */
    graph::Graph& Actor() noexcept { return actor_; }
    std::vector<std::size_t> const& LearnedLines() const noexcept { return learned_; }
    std::vector<std::size_t> const& KeptLines() const noexcept { return kept_; }

private:
    /** @brief Rows sent through the graph at once: the result does not depend on it. */
    static constexpr std::size_t PassRows = 256;

    /** @brief A continuous component of the action: its place, and how its command reads on [-1, 1]. */
    struct Continuous final
    {
        std::size_t axis = 0;
        double lower = -1.0;
        double upper = 1.0;
        schema::ActionMapping mapping = schema::ActionMapping::Clip;

        double Scaled(double command) const noexcept { return 2.0 * (command - lower) / (upper - lower) - 1.0; }
    };

    ImitationAlgorithm(AlgorithmSetup const& setup, demonstrations::Demonstrations lines, graph::PolicyLayout layout)
        : settings_(setup.plan.imitation), observationSize_(setup.task.observation.size), lines_(std::move(lines)),
          actor_(schema::BuildGraph(setup.graphs.actor)), inputs_(layout.actorInputs, observationSize_),
          distribution_(std::move(layout.heads), setup.task.actionSize, observationSize_),
          normalizer_(std::move(layout.observationNormalization)),
          random_(static_cast<std::uint32_t>(settings_.Whole(core::ImitationParameter::Seed))),
          parameters_(actor_.Parameters()),
          optimizer_(parameters_, graph::AdamFor(setup.plan.Settings(), settings_[core::ImitationParameter::LearningRate])),
          minimumLogStd_(static_cast<float>(setup.plan.Settings().minimumLogStd)),
          maximumLogStd_(static_cast<float>(setup.plan.Settings().maximumLogStd))
    {
        if (actor_.StateSize() != 0)
            throw std::invalid_argument("Imitation does not train a network with a memory (gru, lstm): use blocks without memory");
        LocateHeads();
        ReadContinuous(setup.task);
        ShareLines();
        if (normalizer_.Running() && !learned_.empty())
        {
            for (std::size_t const line : learned_) normalizer_.Observe(lines_.Observation(line));
            normalizer_.Publish();
        }
        actor_.Initialize(random_);
        if (gaussianHead_ != nullptr && !gaussianHead_->StateDependentLogStd())
        {
            std::vector<float>& logStd = gaussianHead_->LogStd().value;
            std::fill(logStd.begin(), logStd.end(), static_cast<float>(setup.plan.Settings().initialLogStd));
        }
        randomAtLastUpdate_ = random_;
        actor_.SkipInputGradients();
        actor_.Reserve(PassRows);
        inputs_.Reserve(PassRows);
        normalized_.assign(normalizer_.Enabled() ? PassRows * observationSize_ : 0, 0.F);
        batch_.assign(settings_.Whole(core::ImitationParameter::Minibatch), 0);
        action_.assign(setup.task.actionSize, 0.F);
        played_.assign(setup.task.actionSize, 0.F);
        gaussianGradient_.assign(PassRows * distribution_.GaussianSize(), 0.F);
        bernoulliGradient_.assign(PassRows * distribution_.BernoulliSize(), 0.F);
        categoricalGradient_.assign(PassRows * distribution_.CategoricalLogits(), 0.F);
        for (std::vector<float>* const gradient : {&gaussianGradient_, &bernoulliGradient_, &categoricalGradient_})
            if (!gradient->empty()) outputGradients_.push_back(gradient->data());
        agreement_.resize(setup.task.actionSize);
        CheckLines();
    }

    /** @brief The outputs of the actor, in the order of MakePolicyLayout: Gaussian, yes/no, choices. */
    void LocateHeads()
    {
        std::size_t output = 0;
        if (distribution_.GaussianSize() != 0)
            gaussianHead_ = dynamic_cast<graph::HeadNode*>(&actor_.At(actor_.OutputId(output++)));
        if (distribution_.BernoulliSize() != 0) bernoulliOutput_ = output++;
        if (distribution_.CategoricalLogits() != 0) categoricalOutput_ = output++;
        if (actor_.OutputCount() != output || (distribution_.GaussianSize() != 0 && gaussianHead_ == nullptr))
            throw std::invalid_argument("network.json: the actor needs one head for each kind of action of task.json");
    }

    void ReadContinuous(schema::TaskSchema const& task)
    {
        for (std::size_t const axis : distribution_.Heads().gaussianAxes)
        {
            for (schema::ActionGroup const& group : task.actions)
            {
                if (axis >= group.offset && axis < group.offset + group.Size())
                    continuous_.push_back({axis, group.lowerBound, group.upperBound, group.mapping});
            }
        }
    }

    void ShareLines()
    {
        if (lines_.Lines() == 0) return;
        std::vector<std::uint8_t> const aside =
            demonstrations::KeptAside(lines_, settings_.Whole(core::ImitationParameter::ValidationEvery));
        std::vector<std::size_t> spared;
        for (std::size_t episode = 0; episode < lines_.Episodes().size(); ++episode)
        {
            demonstrations::Episode const& lines = lines_.Episodes()[episode];
            std::vector<std::size_t>& share = aside[episode] != 0 ? spared : learned_;
            for (std::size_t line = 0; line < lines.lines; ++line) share.push_back(lines.first + line);
        }
        auto const spread = [](std::vector<std::size_t> const& from, std::vector<std::size_t>& into) {
            std::size_t const stride = (from.size() + MeasuredLines - 1) / MeasuredLines;
            for (std::size_t line = 0; line < from.size(); line += stride) into.push_back(from[line]);
        };
        if (spared.empty()) spread(learned_, measured_);
        else spread(spared, kept_);
        if (learned_.empty())
            throw std::invalid_argument("training.json: imitation.validation_every keeps every demonstration aside: none is left to learn from");
    }

    /** @brief Refuses a line no policy can give, before anything is learned. */
    void CheckLines()
    {
        std::vector<float> const zeros(distribution_.OutputSize() + distribution_.GaussianSize(), 0.F);
        for (std::size_t line = 0; line < lines_.Lines(); ++line)
        {
            distribution_.Bind(distribution_.RowOutputs(zeros.data(), zeros.data()), lines_.Observation(line));
            ReadAction(lines_.Command(line));
            (void)distribution_.LogProbability(action_.data());
        }
    }

    /** @brief action_: what the policy would have written to give `command`. */
    void ReadAction(float const* command) noexcept
    {
        std::copy_n(command, action_.size(), action_.begin());
        for (Continuous const& component : continuous_)
        {
            if (component.mapping != schema::ActionMapping::Tanh) continue;
            double const scaled = std::clamp(component.Scaled(command[component.axis]), -LargestSquashed, LargestSquashed);
            action_[component.axis] = static_cast<float>(std::atanh(scaled));
        }
    }

    void Forward(float const* const* observations, std::size_t count)
    {
        for (std::size_t row = 0; row < count; ++row)
        {
            rows_[row] = observations[row];
            if (!normalizer_.Enabled()) continue;
            float* const normalized = normalized_.data() + row * observationSize_;
            normalizer_.Normalize(observations[row], normalized);
            rows_[row] = normalized;
        }
        actor_.Forward(inputs_.BindRows(rows_.data(), count), count);
    }

    /** @brief Selects row `row` of the last pass, made for `observation` (as recorded: it holds the masks). */
    void BindRow(std::size_t row, float const* observation) noexcept
    {
        heads::HeadOutputs outputs;
        if (gaussianHead_ != nullptr)
        {
            std::size_t const size = distribution_.GaussianSize();
            outputs.gaussianMeans = actor_.Output(0).values + row * size;
            outputs.gaussianLogStd = gaussianHead_->CurrentLogStdValues() + (gaussianHead_->StateDependentLogStd() ? row * size : 0);
        }
        if (distribution_.BernoulliSize() != 0)
            outputs.bernoulliLogits = actor_.Output(bernoulliOutput_).values + row * distribution_.BernoulliSize();
        if (distribution_.CategoricalLogits() != 0)
            outputs.categoricalLogits = actor_.Output(categoricalOutput_).values + row * distribution_.CategoricalLogits();
        distribution_.Bind(outputs, observation);
    }

    /** @brief The command of the policy on [-1, 1] for its output `mean`, and its derivative. */
    static std::pair<double, double> Command(Continuous const& component, double mean) noexcept
    {
        if (component.mapping != schema::ActionMapping::Tanh)
            return {component.Scaled(mean), 2.0 / (component.upper - component.lower)};
        double const squashed = std::tanh(mean);
        return {squashed, 1.0 - squashed * squashed};
    }

    /**
     * @brief The loss of the line bound to the distribution; its gradients go to row `row` of those of the pass.
     * @param command What the teacher did.
     * @param divisor Lines the loss is averaged over.
     */
    double Differentiate(float const* command, std::size_t row, double divisor)
    {
        ReadAction(command);
        bool const squared = settings_.Loss() == core::ImitationLoss::Squared;
        std::size_t const size = distribution_.GaussianSize();
        double loss = 0.0;
        double entropy = 0.0;
        distribution_.Differentiate(action_.data(), -1.0, 0.0, divisor, entropy);
        for (std::size_t component = 0; component < size; ++component)
        {
            Continuous const& continuous = continuous_[component];
            double const mean = distribution_.Outputs().gaussianMeans[component];
            double const logStd = distribution_.Outputs().gaussianLogStd[component];
            bool const active = distribution_.Active(continuous.axis);
            float& gradient = gaussianGradient_[row * size + component];
            if (!squared)
            {
                if (active) loss -= heads::GaussianAxisLogDensity(static_cast<double>(action_[continuous.axis]), mean, logStd);
                gradient = static_cast<float>(distribution_.MeanGradients()[component]);
                AddLogStdGradient(row, component, distribution_.LogStdGradients()[component]);
                continue;
            }
            auto const [played, slope] = Command(continuous, mean);
            double const error = active ? played - continuous.Scaled(command[continuous.axis]) : 0.0;
            loss += error * error;
            gradient = static_cast<float>(2.0 * error * slope / divisor);
        }
        std::size_t const yesNo = distribution_.BernoulliSize();
        for (std::size_t output = 0; output < yesNo; ++output)
            bernoulliGradient_[row * yesNo + output] = static_cast<float>(distribution_.BernoulliGradients()[output]);
        std::size_t const logits = distribution_.CategoricalLogits();
        for (std::size_t output = 0; output < logits; ++output)
            categoricalGradient_[row * logits + output] = static_cast<float>(distribution_.CategoricalGradients()[output]);
        return loss - distribution_.DiscreteLogProbability(action_.data());
    }

    void AddLogStdGradient(std::size_t row, std::size_t component, double gradient)
    {
        if (gaussianHead_->StateDependentLogStd())
            gaussianHead_->LogStdGradient()[row * distribution_.GaussianSize() + component] = static_cast<float>(gradient);
        else gaussianHead_->LogStd().gradient[component] += static_cast<float>(gradient);
    }

    void Learn(core::UpdateStatistics& statistics)
    {
        std::size_t const steps = settings_.Whole(core::ImitationParameter::GradientSteps);
        double const maximum = settings_[core::ImitationParameter::MaxGradientNorm];
        if (probes_ != nullptr) probes_->Reset();
        double loss = 0.0;
        double norm = 0.0;
        for (std::size_t step = 0; step < steps; ++step)
        {
            graph::LearnerRandom random(random_);
            for (std::size_t& drawn : batch_)
            {
                drawn = learned_[std::min(learned_.size() - 1,
                    static_cast<std::size_t>(random.Uniform() * static_cast<double>(learned_.size())))];
            }
            actor_.ZeroGradients();
            for (std::size_t first = 0; first < batch_.size(); first += PassRows)
            {
                std::size_t const rows = std::min(PassRows, batch_.size() - first);
                ForwardLines(batch_.data() + first, rows);
                if (step + 1 == steps && probes_ != nullptr) probes_->ObserveForward();
                for (std::size_t row = 0; row < rows; ++row)
                {
                    std::size_t const line = batch_[first + row];
                    BindRow(row, lines_.Observation(line));
                    loss += Differentiate(lines_.Command(line), row, static_cast<double>(batch_.size()));
                }
                actor_.Backward(outputGradients_.data(), outputGradients_.size());
            }
            if (step + 1 == steps && probes_ != nullptr) probes_->ObserveGradients();
            norm += maximum > 0.0 ? optimizer_.ClipGradientNorm(maximum) : optimizer_.GradientNorm();
            optimizer_.Step();
            ClampLogStd();
        }
        statistics.policyLoss = loss / (static_cast<double>(steps) * static_cast<double>(batch_.size()));
        statistics.actorGradientNorm = norm / static_cast<double>(steps);
        if (!std::isfinite(statistics.policyLoss) || !std::isfinite(statistics.actorGradientNorm))
            throw std::runtime_error("PPOKit imitation: the update diverged (the loss is not finite)");
    }

    /** @brief Keeps a learned deviation in its bounds, as PPO does: a teacher without hesitation would send it to 0. */
    void ClampLogStd() noexcept
    {
        if (gaussianHead_ == nullptr || gaussianHead_->StateDependentLogStd()) return;
        for (float& logStd : gaussianHead_->LogStd().value) logStd = std::clamp(logStd, minimumLogStd_, maximumLogStd_);
    }

    void ForwardLines(std::size_t const* lines, std::size_t rows)
    {
        for (std::size_t row = 0; row < rows; ++row) observations_[row] = lines_.Observation(lines[row]);
        Forward(observations_.data(), rows);
    }

    /** @brief What one component of the action does over the lines kept aside. */
    struct Agreement final
    {
        double lines = 0.0;
        double equal = 0.0;
        double sum = 0.0;
        double squares = 0.0;
        double errors = 0.0;

        /** @brief From 1 (always the decision of the teacher) down to 0 (no better than its average). */
        double Share(bool continuous) const noexcept
        {
            if (!continuous) return equal / lines;
            double const variance = squares / lines - (sum / lines) * (sum / lines);
            // A command that never moves: close to it is agreement.
            constexpr double Still = 1e-6;
            if (variance < Still) return errors / lines < Still ? 1.0 : 0.0;
            return std::max(0.0, 1.0 - errors / lines / variance);
        }
    };

    /**
     * @brief The policy, playing its best action, on the lines kept aside.
     * @details Without any, on some of the lines learned from: the agreement then checks nothing new, and there is no
     * validation loss (not a number).
     */
    void Measure(core::UpdateStatistics& statistics)
    {
        bool const checked = !kept_.empty();
        std::vector<std::size_t> const& lines = checked ? kept_ : measured_;
        std::size_t const count = lines.size();
        std::fill(agreement_.begin(), agreement_.end(), Agreement{});
        double loss = 0.0;
        for (std::size_t first = 0; first < count; first += PassRows)
        {
            std::size_t const rows = std::min(PassRows, count - first);
            ForwardLines(lines.data() + first, rows);
            for (std::size_t row = 0; row < rows; ++row)
            {
                std::size_t const line = lines[first + row];
                BindRow(row, lines_.Observation(line));
                loss += LossOf(lines_.Command(line));
                Compare(lines_.Command(line));
            }
        }
        double total = 0.0;
        double components = 0.0;
        for (std::size_t axis = 0; axis < agreement_.size(); ++axis)
        {
            if (agreement_[axis].lines == 0.0) continue;
            bool const continuous = std::any_of(continuous_.begin(), continuous_.end(),
                [axis](Continuous const& component) { return component.axis == axis; });
            total += agreement_[axis].Share(continuous);
            components += 1.0;
        }
        statistics.valueLoss = loss / static_cast<double>(count);
        statistics.explainedVariance = components > 0.0 ? total / components : 0.0;
        if (!std::isfinite(statistics.valueLoss))
            throw std::runtime_error("PPOKit imitation: the update diverged (the validation loss is not finite)");
        if (!checked) statistics.valueLoss = std::numeric_limits<double>::quiet_NaN();
    }

    /** @brief The loss of the line bound to the distribution. */
    double LossOf(float const* command)
    {
        ReadAction(command);
        if (settings_.Loss() == core::ImitationLoss::Likelihood) return -distribution_.LogProbability(action_.data());
        double loss = -distribution_.DiscreteLogProbability(action_.data());
        for (std::size_t component = 0; component < continuous_.size(); ++component)
        {
            Continuous const& continuous = continuous_[component];
            if (!distribution_.Active(continuous.axis)) continue;
            double const error = Command(continuous, distribution_.Outputs().gaussianMeans[component]).first
                - continuous.Scaled(command[continuous.axis]);
            loss += error * error;
        }
        return loss;
    }

    /** @brief Adds the bound line to agreement_: the best action of the policy, as the environment receives it. */
    void Compare(float const* command)
    {
        distribution_.Mode(played_.data());
        for (std::size_t axis = 0; axis < played_.size(); ++axis)
        {
            if (!distribution_.Active(axis)) continue;
            agreement_[axis].lines += 1.0;
            agreement_[axis].equal += played_[axis] == command[axis] ? 1.0 : 0.0;
        }
        for (Continuous const& component : continuous_)
        {
            if (!distribution_.Active(component.axis)) continue;
            double const wanted = component.Scaled(command[component.axis]);
            double played = Command(component, played_[component.axis]).first;
            if (component.mapping == schema::ActionMapping::Clip) played = std::clamp(played, -1.0, 1.0);
            Agreement& agreement = agreement_[component.axis];
            agreement.sum += wanted;
            agreement.squares += wanted * wanted;
            agreement.errors += (played - wanted) * (played - wanted);
        }
    }

    void Write(std::filesystem::path const& file, artifacts::ArtifactIdentity const& identity, artifacts::ArtifactKind kind)
    {
        artifacts::ArtifactHeader header;
        header.kind = kind;
        header.identity = identity;
        header.updates = updates_;
        header.seed = static_cast<std::uint32_t>(settings_.Whole(core::ImitationParameter::Seed));
        header.created = artifacts::UtcNow();
        artifacts::WriteFileAtomically(
            file,
            [&](std::ostream& out) {
                out << artifacts::HeaderLine(header);
                // As every algorithm does: the tools read the policy in these sections, in both files.
                graph::checkpoint::WriteTensors(out, "actor", parameters_);
                if (normalizer_.Running())
                    graph::checkpoint::WriteStatistics(out, "observation_statistics", normalizer_.Moments());
                if (kind != artifacts::ArtifactKind::Training) return;
                graph::checkpoint::WriteAdam(out, graph::checkpoint::ImitationAdamLabel, optimizer_.Save());
                // After a failed update: the generator of the last completed one, whose network is saved.
                graph::checkpoint::WriteRandomState(out, updateFailed_ ? randomAtLastUpdate_ : random_);
            },
            artifacts::AtomicWriteOptions{}, "PPOKit imitation checkpoint");
    }

    core::ImitationSettings settings_;
    std::size_t observationSize_;
    demonstrations::Demonstrations lines_;
    graph::Graph actor_;
    graph::InputBinder inputs_;
    heads::ActionDistribution<double> distribution_;
    core::ObservationNormalizer normalizer_;
    std::mt19937 random_;
    std::mt19937 randomAtLastUpdate_;
    std::vector<graph::Parameter*> parameters_;
    graph::Adam optimizer_;
    graph::Adam::UpdateBackup backup_;
    graph::HeadNode* gaussianHead_ = nullptr;
    float minimumLogStd_;
    float maximumLogStd_;
    std::size_t bernoulliOutput_ = 0;
    std::size_t categoricalOutput_ = 0;
    /** @brief In the order of the Gaussian head. */
    std::vector<Continuous> continuous_;
    /** @brief Lines of the episodes learned from, and those measured of the episodes kept aside. */
    std::vector<std::size_t> learned_;
    std::vector<std::size_t> kept_;
    /** @brief Without episodes kept aside: the lines learned from that are measured. */
    std::vector<std::size_t> measured_;
    std::uint64_t updates_ = 0;
    bool updateFailed_ = false;
    graph::Parallel* parallel_ = nullptr;
    graph::GraphProbes* probes_ = nullptr;
    /** @brief The minibatch, and the pass being prepared. */
    std::vector<std::size_t> batch_;
    std::array<float const*, PassRows> observations_{};
    std::array<float const*, PassRows> rows_{};
    std::vector<float> normalized_;
    std::vector<float> action_;
    std::vector<float> played_;
    std::vector<float> gaussianGradient_;
    std::vector<float> bernoulliGradient_;
    std::vector<float> categoricalGradient_;
    std::vector<float const*> outputGradients_;
    std::vector<Agreement> agreement_;
};

} // namespace ppokit::algorithms
