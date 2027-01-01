// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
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
#include "ppokit/core/imitation_settings.hpp"
#include "ppokit/core/observation_normalizer.hpp"
#include "ppokit/demonstrations/demonstrations.hpp"
#include "ppokit/graph/adam.hpp"
#include "ppokit/graph/graph.hpp"
#include "ppokit/graph/policy_layout.hpp"
#include "ppokit/heads/action_distribution.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <random>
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
    explicit ImitationAlgorithm(AlgorithmSetup const& setup);

    /** @param lines Without any, the learner opens files and plays, and refuses to update. */
    ImitationAlgorithm(AlgorithmSetup const& setup, demonstrations::Demonstrations lines);

    std::size_t Environments() const noexcept override { return 1; }

    void Decide(float const* observation, float* action, double& logProbability, double& value, std::size_t) override;
    void DecideAll(float const* const* observations, float* const* actions, double* logProbabilities,
        double* values) override;
    void Best(float const* observation, float* action) override;
    double Value(float const*, std::size_t) override { return 0.0; }
    void ValueAll(std::uint32_t const*, float const* const*, double* values, std::size_t count) override;
    void Append(AlgorithmStep const&, std::size_t) override;

    /** @brief Nothing is collected: an update is always possible. */
    std::size_t Collected() const noexcept override { return 0; }
    std::size_t StepsPerUpdate() const noexcept override { return 0; }

    core::UpdateStatistics Update() override;

    std::uint64_t Updates() const noexcept override { return updates_; }
    bool UpdateFailed() const noexcept override { return updateFailed_; }
    bool Recurrent() const noexcept override { return false; }
    void StartEpisodes() override {}

    void SaveTraining(std::filesystem::path const& file, artifacts::ArtifactIdentity const& identity) override;
    void SavePolicy(std::filesystem::path const& file, artifacts::ArtifactIdentity const& identity) override;
    void LoadTraining(std::filesystem::path const& file, artifacts::ArtifactIdentity const& expected) override;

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

    ImitationAlgorithm(AlgorithmSetup const& setup, demonstrations::Demonstrations lines, graph::PolicyLayout layout);

    /** @brief The outputs of the actor, in the order of MakePolicyLayout: Gaussian, yes/no, choices. */
    void LocateHeads();

    void ReadContinuous(schema::TaskSchema const& task);
    void ShareLines();

    /** @brief Refuses a line no policy can give, before anything is learned. */
    void CheckLines();

    /** @brief action_: what the policy would have written to give `command`. */
    void ReadAction(float const* command) noexcept;

    void Forward(float const* const* observations, std::size_t count);

    /** @brief Selects row `row` of the last pass, made for `observation` (as recorded: it holds the masks). */
    void BindRow(std::size_t row, float const* observation) noexcept;

    /** @brief The command of the policy on [-1, 1] for its output `mean`, and its derivative. */
    static std::pair<double, double> Command(Continuous const& component, double mean) noexcept;

    /**
     * @brief The loss of the line bound to the distribution; its gradients go to row `row` of those of the pass.
     * @param command What the teacher did.
     * @param divisor Lines the loss is averaged over.
     */
    double Differentiate(float const* command, std::size_t row, double divisor);

    void AddLogStdGradient(std::size_t row, std::size_t component, double gradient);
    void Learn(core::UpdateStatistics& statistics);

    /** @brief Keeps a learned deviation in its bounds, as PPO does: a teacher without hesitation would send it to 0. */
    void ClampLogStd() noexcept;

    void ForwardLines(std::size_t const* lines, std::size_t rows);

    /** @brief What one component of the action does over the lines kept aside. */
    struct Agreement final
    {
        double lines = 0.0;
        double equal = 0.0;
        double sum = 0.0;
        double squares = 0.0;
        double errors = 0.0;

        /** @brief From 1 (always the decision of the teacher) down to 0 (no better than its average). */
        double Share(bool continuous) const noexcept;
    };

    /**
     * @brief The policy, playing its best action, on the lines kept aside.
     * @details Without any, on some of the lines learned from: the agreement then checks nothing new, and there is no
     * validation loss (not a number).
     */
    void Measure(core::UpdateStatistics& statistics);

    /** @brief The loss of the line bound to the distribution. */
    double LossOf(float const* command);

    /** @brief Adds the bound line to agreement_: the best action of the policy, as the environment receives it. */
    void Compare(float const* command);

    void Write(std::filesystem::path const& file, artifacts::ArtifactIdentity const& identity, artifacts::ArtifactKind kind);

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
