// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Tools/run/collection.hpp
 * @brief The rollouts of a training played apart from its learner: by the threads of this program, or by another one.
 * @details With "random": "per_environment" (training.json) the steps of an environment depend on this environment alone.
 * A RangeCollector plays some environments for a whole rollout from a snapshot of the learner, and gives back the segment the
 * learner merges and a log of what the training loop reads of each step. Nothing here knows the command line, the learner
 * or a network of computers.
 */
#pragma once

#include "opponents.hpp"
#include "run_setup.hpp"
#include "training_environments.hpp"
#include "ppokit/network/network_library.hpp"
#include "ppokit/runtime/observers.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace ppokit::tools {

/** @brief Environments `first` to `first + count - 1` of a training. */
struct EnvironmentSpan final
{
    std::size_t first = 0;
    std::size_t count = 0;
};

/** @brief `span` in at most `parts` spans that follow each other, whose sizes differ by one at most. */
std::vector<EnvironmentSpan> SplitSpan(EnvironmentSpan span, std::size_t parts);

/**
 * @brief The spans that `threads` threads play apart: two for each, so that none waits long for the slowest environments.
 * @details More would help no better, and cost the networks their larger batches. One thread keeps them all together.
 */
std::vector<EnvironmentSpan> SpansOf(EnvironmentSpan span, std::size_t threads);

struct StageToPlay final
{
    std::string name;
    std::string payload;
};

/** @brief Where the environments of a span start from: a new training, a resumed one, or a sharing made again. */
struct CollectionStart final
{
    EnvironmentSpan span;
    /** @brief Seed of environment 0 of the training. */
    std::uint64_t seed = 0;
    /** @brief The training state of each environment; nothing for one that keeps the state it read itself. */
    std::vector<std::optional<std::string>> states;
    /** @brief The stage of the curriculum, if one runs. */
    std::optional<StageToPlay> stage;
    /** @brief Weights of the reward channels; those of the environment library when empty. */
    std::vector<double> weights;
    /** @brief Self-play, and the matches each environment already drew. */
    std::optional<MatchTerms> matches;
    std::vector<std::uint64_t> matchDraws;

    /** @brief The part of this start that `part` needs. */
    CollectionStart Of(EnvironmentSpan part) const;
};

/** @brief What the environments of a span answer when they are ready, or changed. */
struct CollectionState final
{
    std::vector<double> weights;
    /** @brief The training state of each environment. */
    std::vector<std::string> states;
};

/** @brief The end of an episode, as the training loop reads it. */
struct EndedEpisode final
{
    /** @brief EpisodeMetrics of the environment: not a number for one that this episode did not measure. */
    std::vector<double> metrics;
    std::optional<EndedMatch> match;
};

/** @brief How many values a log holds: known by whoever reads it, never taken from the log. */
struct LogShape final
{
    std::size_t steps = 0;
    std::size_t agents = 0;
    std::size_t channels = 0;
    std::size_t metrics = 0;
};

/** @brief What the training loop reads of a rollout of some environments: step after step, each environment in turn. */
struct CollectionLog final
{
    EnvironmentSpan span;
    LogShape shape;
    /** @brief One per step and environment. */
    std::vector<runtime::StepEnd> ends;
    /** @brief One per step, environment and agent: whether the agent acted. */
    std::vector<std::uint8_t> acted;
    /** @brief As `acted`: the reward the agent learns from; 0 for an absent one. */
    std::vector<double> rewards;
    /** @brief As `rewards`, `shape.channels` values each. */
    std::vector<double> channels;
    /** @brief One per end, in the same order. */
    std::vector<EndedEpisode> episodes;
    /** @brief The training state of each environment after the rollout, and the matches it drew so far. */
    std::vector<std::string> states;
    std::vector<std::uint64_t> matchDraws;
    /** @brief Where the time went. */
    double decideSeconds = 0.0;
    double environmentSeconds = 0.0;
    double recordSeconds = 0.0;
    double Seconds() const noexcept { return decideSeconds + environmentSeconds + recordSeconds; }

    /** @brief Room for `shape.steps` steps of `span`, all empty. */
    CollectionLog(EnvironmentSpan span, LogShape shape);
};

/** @brief What a rollout of this training holds, for each environment. */
LogShape ShapeOf(RunSetup const& setup);

/**
 * @brief Checks a log that comes from elsewhere before anything reads it.
 * @param drawsBefore The matches each environment of `span` had drawn; empty without self-play.
 * @throws std::runtime_error saying what is wrong.
 */
void RequireSound(CollectionLog const& log, EnvironmentSpan span, LogShape const& shape, std::vector<std::uint64_t> const& drawsBefore);

/** @brief A rollout of some environments: for the learner, and for the training loop. */
struct CollectedSpan final
{
    std::string segment;
    CollectionLog log;
};

/** @brief What to play one rollout with. */
struct CollectionOrder final
{
    /** @brief One snapshot of the learner for each span RolloutPlayer::Spans names. */
    std::vector<std::string> snapshots;
    /** @brief Self-play: digests of the frozen policies, oldest first. */
    std::vector<std::string> pool;
};

/** @brief Who looks at the steps of a rollout that are played on the caller's thread. */
struct CollectionWatch final
{
    /** @brief Called between two steps. */
    std::function<void()> betweenSteps;
    /** @brief They watch the environment of this number in the training; nobody watches when null. */
    runtime::ObserverSet* observers = nullptr;
    std::size_t environment = 0;
};

/** @brief How fast a player played for a moment. */
struct PlayingSpeed final
{
    /** @brief Steps its environments made, all together. */
    std::size_t steps = 0;
    double seconds = 0.0;
};

/** @brief Plays some environments of a training on the thread that calls it, which may be another one from a call to the next. */
class RangeCollector final
{
public:
    /**
     * @param opponents Folder of the frozen policies, each named by its digest.
     * @param spare Those that stay open between two matches (RangeOpponents); it must outlive this object.
     */
    RangeCollector(
        RunSetup const& setup, CollectionStart const& start, std::filesystem::path const& opponents, SparePolicies& spare);

    EnvironmentSpan Span() const noexcept { return span_; }
    CollectionState State() const { return {weights_, environments_.TrainingStates()}; }
    /** @brief New episodes everywhere, at this stage. */
    void ApplyStage(StageToPlay const& stage);
    /** @throws std::exception, the weights unchanged, when an environment refuses them. */
    void SetWeights(std::vector<double> const& weights);
    /** @brief Starts a rollout. One that was not played to its end is given up: only a new collector starts from a known state. */
    void Begin(std::string const& snapshot, std::vector<std::string> const& pool);
    /** @brief Steps of the rollout made so far. */
    std::size_t Steps() const noexcept { return step_; }
    /**
     * @brief Goes on with the rollout for `steps` steps, or fewer when it ends.
     * @param abandoned Read before each step: once true, nothing more is played.
     * @param watch May be null.
     * @return Whether the rollout is whole.
     */
    bool Play(std::size_t steps, std::atomic<bool> const& abandoned, CollectionWatch const* watch);
    /** @brief The rollout, once whole. */
    CollectedSpan Finish();
    /** @brief Plays at most `limit` of a rollout, to know its speed, from where the last measure ended: its environments are then to be made again. */
    PlayingSpeed Measure(std::string const& snapshot, std::vector<std::string> const& pool, std::chrono::milliseconds limit);

private:
    void Step(CollectionLog& log, CollectionWatch const* watch);
    void Write(CollectionLog& log, std::size_t step);

    EnvironmentSpan span_;
    LogShape shape_;
    TrainingEnvironments environments_;
    std::vector<double> weights_;
    std::optional<RangeOpponents> opponents_;
    network::Collector collector_;
    /** @brief Of the rollout in progress. */
    std::optional<CollectionLog> log_;
    std::size_t step_ = 0;
    /** @brief The learner does not know yet that every environment starts an episode. */
    bool restarted_ = true;
    runtime::ObserverSet nobody_;
    /** @brief One buffer per environment, as the collector takes them (network_abi.h). */
    std::vector<float const*> observations_;
    std::vector<std::uint8_t const*> available_;
    std::vector<float*> actions_;
    std::vector<double const*> rewards_;
    std::vector<std::uint32_t> ends_;
};

/** @brief A player went away, or gave something that cannot be used: another is to play its environments. */
class PlayerLost final : public std::runtime_error
{
public:
    using std::runtime_error::runtime_error;
};

/**
 * @brief Plays a span of environments of each rollout: the threads of this program (LocalPlayer) or another computer.
 * @details Prepare, then one Collect per rollout. Every function may throw PlayerLost. Calls come from one thread at a time.
 */
class RolloutPlayer
{
public:
    RolloutPlayer() = default;
    RolloutPlayer(RolloutPlayer const&) = delete;
    RolloutPlayer& operator=(RolloutPlayer const&) = delete;
    virtual ~RolloutPlayer() = default;

    /** @brief Makes the environments of `start`; those it had are forgotten. */
    virtual CollectionState Prepare(CollectionStart const& start) = 0;
    /** @brief What it answered last, and the training states after a change. */
    virtual CollectionState State() const = 0;
    /** @brief Threads that play what it has. */
    virtual std::size_t Threads() const = 0;
    /** @brief The spans it plays apart: Collect needs a snapshot for each. */
    virtual std::vector<EnvironmentSpan> Spans() const = 0;
    virtual CollectionState ApplyStage(StageToPlay const& stage) = 0;
    /** @throws std::runtime_error, the weights unchanged, when an environment refuses them. */
    virtual CollectionState SetWeights(std::vector<double> const& weights) = 0;
    /** @return One part for each of Spans; none when it was given up: Prepare is then to be called. */
    virtual std::vector<CollectedSpan> Collect(CollectionOrder const& order, std::atomic<bool> const& abandoned) = 0;
    /** @brief RangeCollector::Measure of all its spans together, each on its thread. Prepare is then to be called again. */
    virtual PlayingSpeed Measure(CollectionOrder const& order, std::chrono::milliseconds limit) = 0;
};

/**
 * @brief Threads that play the environments of this project on a computer that lends `threads`.
 * @details Environments that may share state take turns, and so do networks with a component that is not thread safe. The
 * processes of a Python game already play at the same time, asked together by one thread (python_requests.hpp).
 */
std::size_t PlayingThreads(RunSetup const& setup, std::size_t threads);

/**
 * @brief The span shared between threads, the caller's included.
 * @details Each of Spans has its environments and its networks. A thread plays the one that is furthest behind for a while, then
 * looks again: they all end together, though some environments take longer and a thread may be slowed by another program.
 */
class LocalPlayer final : public RolloutPlayer
{
public:
    /**
     * @param threads At most (PlayingThreads).
     * @param opponents As RangeCollector's.
     */
    LocalPlayer(RunSetup const& setup, std::size_t threads, std::filesystem::path opponents);

    /** @brief Who looks at the next rollouts. */
    void Watch(CollectionWatch watch) { watch_ = std::move(watch); }

    CollectionState Prepare(CollectionStart const& start) override;
    CollectionState State() const override;
    std::size_t Threads() const override { return std::min(threads_, collectors_.size()); }
    std::vector<EnvironmentSpan> Spans() const override;
    CollectionState ApplyStage(StageToPlay const& stage) override;
    CollectionState SetWeights(std::vector<double> const& weights) override;
    /** @throws Whatever a game or its networks threw. */
    std::vector<CollectedSpan> Collect(CollectionOrder const& order, std::atomic<bool> const& abandoned) override;
    PlayingSpeed Measure(CollectionOrder const& order, std::chrono::milliseconds limit) override;

private:
    RunSetup const& setup_;
    std::size_t threads_;
    std::filesystem::path opponents_;
    CollectionWatch watch_;
    SparePolicies spare_;
    std::vector<std::unique_ptr<RangeCollector>> collectors_;
};

/** @brief Runs `job(index)` for each index below `count` at the same time, `here` on this thread; then throws the first failure. */
void RunTogether(std::size_t count, std::size_t here, std::function<void(std::size_t)> const& job);

} // namespace ppokit::tools
