// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Tools/run/collection.cpp
 * @brief One rollout, step after step, without its learner; and the threads that share the environments of this program.
 */
#include "collection.hpp"

#include "campaign.hpp"
#include "ppokit/environment/python_game.hpp"
#include <algorithm>
#include <cmath>
#include <exception>
#include <iterator>
#include <mutex>
#include <thread>
#include <utility>

namespace ppokit::tools {
namespace {

using Clock = std::chrono::steady_clock;

double Seconds(Clock::duration duration) { return std::chrono::duration<double>(duration).count(); }

/** @brief A rollout is played in so many turns: the threads end within one of them of each other. */
constexpr std::size_t TurnsOfRollout = 32;

/** @brief Which collector a free thread plays next. */
class Turns final
{
public:
    /** @param kept The one that only the caller's thread may play, if any. */
    Turns(std::vector<std::unique_ptr<RangeCollector>> const& collectors, std::optional<std::size_t> kept)
        : collectors_(collectors), kept_(kept), free_(collectors.size(), true)
    {
    }

    /**
     * @brief The one that made the fewest steps, taken until GiveBack.
     * @return Nothing when no work is left for this thread: the others then have one each, and end them.
     */
    std::optional<std::size_t> Take(bool caller)
    {
        std::lock_guard<std::mutex> const lock(mutex_);
        std::optional<std::size_t> next;
        if (over_) return next;
        // The caller's own comes first: nobody can help with it at the end.
        if (caller && kept_ && free_[*kept_]) next = kept_;
        else
            for (std::size_t index = 0; index < free_.size(); ++index)
                if (free_[index] && index != kept_ && (!next || collectors_[index]->Steps() < collectors_[*next]->Steps())) next = index;
        if (next) free_[*next] = false;
        return next;
    }

    /** @brief It is not whole yet. */
    void GiveBack(std::size_t index)
    {
        std::lock_guard<std::mutex> const lock(mutex_);
        free_[index] = true;
    }

    /** @brief One failed: the rollout is of no use any more. */
    void End()
    {
        std::lock_guard<std::mutex> const lock(mutex_);
        over_ = true;
    }

private:
    std::vector<std::unique_ptr<RangeCollector>> const& collectors_;
    std::optional<std::size_t> kept_;
    std::mutex mutex_;
    std::vector<bool> free_;
    bool over_ = false;
};

} // namespace

LogShape ShapeOf(RunSetup const& setup)
{
    PpokitEnvironmentInfo const& info = setup.environment->Info();
    return {setup.rolloutSteps / std::max<std::size_t>(setup.environments, 1), info.agentCapacity, info.rewardChannels, info.metricCount};
}

std::vector<EnvironmentSpan> SplitSpan(EnvironmentSpan span, std::size_t parts)
{
    std::vector<EnvironmentSpan> spans;
    parts = std::min(std::max<std::size_t>(parts, 1), span.count);
    std::size_t first = span.first;
    for (std::size_t part = 0; part < parts; ++part)
    {
        std::size_t const count = span.count / parts + (part < span.count % parts ? 1 : 0);
        spans.push_back({first, count});
        first += count;
    }
    return spans;
}

std::vector<EnvironmentSpan> SpansOf(EnvironmentSpan span, std::size_t threads) { return SplitSpan(span, threads > 1 ? 2 * threads : 1); }

CollectionStart CollectionStart::Of(EnvironmentSpan part) const
{
    auto const cut = [&](auto const& values) {
        auto const from = values.begin() + static_cast<std::ptrdiff_t>(part.first - span.first);
        return std::decay_t<decltype(values)>(from, from + static_cast<std::ptrdiff_t>(part.count));
    };
    CollectionStart start = *this;
    start.span = part;
    start.states = cut(states);
    if (matches) start.matchDraws = cut(matchDraws);
    return start;
}

CollectionLog::CollectionLog(EnvironmentSpan of, LogShape size)
    : span(of), shape(size), ends(size.steps * of.count, runtime::StepEnd::Running), acted(ends.size() * size.agents, 0),
      rewards(acted.size(), 0.0), channels(acted.size() * size.channels, 0.0)
{
}

void RequireSound(CollectionLog const& log, EnvironmentSpan span, LogShape const& shape, std::vector<std::uint64_t> const& drawsBefore)
{
    auto const require = [](bool holds, char const* what) {
        if (!holds) throw std::runtime_error(std::string("what was collected is not sound: ") + what);
    };
    std::size_t const rows = shape.steps * span.count;
    require(log.span.first == span.first && log.span.count == span.count, "other environments");
    require(log.shape.steps == shape.steps && log.shape.agents == shape.agents && log.shape.channels == shape.channels
            && log.shape.metrics == shape.metrics, "another shape");
    require(log.ends.size() == rows && log.acted.size() == rows * shape.agents && log.rewards.size() == log.acted.size()
            && log.channels.size() == log.acted.size() * shape.channels && log.states.size() == span.count, "steps are missing");
    require(std::all_of(log.rewards.begin(), log.rewards.end(), [](double reward) { return std::isfinite(reward); }),
        "a reward is not a finite number");
    auto const ended = std::count_if(log.ends.begin(), log.ends.end(), [](runtime::StepEnd end) { return runtime::EndsEpisode(end); });
    require(static_cast<std::size_t>(ended) == log.episodes.size(), "episodes are missing");
    bool const matches = !drawsBefore.empty();
    for (EndedEpisode const& episode : log.episodes)
    {
        require(episode.metrics.size() == shape.metrics, "episode metrics are missing");
        require(episode.match.has_value() == matches, "a match without opponents, or the other way round");
        require(!matches || (episode.match->result >= -1 && episode.match->result <= 1), "a match neither won, drawn nor lost");
    }
    require(log.matchDraws.size() == (matches ? span.count : 0), "the draws of the matches are missing");
    for (std::size_t index = 0; index < log.matchDraws.size(); ++index)
        require(log.matchDraws[index] >= drawsBefore.at(index) && log.matchDraws[index] - drawsBefore[index] <= shape.steps,
            "an impossible number of matches");
}

RangeCollector::RangeCollector(
    RunSetup const& setup, CollectionStart const& start, std::filesystem::path const& opponents, SparePolicies& spare)
    : span_(start.span), shape_(ShapeOf(setup)), environments_(setup, start.seed, start.span.count, 1, false, start.span.first),
      collector_(setup.network, setup.project.root, start.span.count),
      nobody_(setup.task, {}, setup.environment->Info().agentCapacity, setup.settings.seed), observations_(start.span.count),
      available_(start.span.count), actions_(start.span.count), rewards_(start.span.count), ends_(start.span.count)
{
    environments_.SetLearning(true);
    for (std::size_t index = 0; index < span_.count; ++index)
        if (auto const& state = start.states.at(index)) environments_.At(index).environment.RestoreTrainingState(*state);
    if (start.stage) environments_.ApplyStage(start.stage->name, start.stage->payload);
    for (std::size_t index = 0; index < span_.count; ++index)
    {
        auto weights = EffectiveWeights(environments_.At(index).environment, shape_.channels, start.weights);
        if (index != 0 && weights != weights_) throw std::runtime_error("the environments of the run do not report the same reward weights");
        weights_ = std::move(weights);
    }
    if (start.matches)
        opponents_.emplace(
            *setup.environment, setup.network, setup.project.root, *start.matches, span_.first, start.matchDraws, opponents, spare);
}

void RangeCollector::ApplyStage(StageToPlay const& stage)
{
    environments_.ApplyStage(stage.name, stage.payload);
    environments_.RestartEpisodes();
    restarted_ = true;
}

void RangeCollector::SetWeights(std::vector<double> const& weights)
{
    environments_.SetWeights(weights, weights_);
    weights_ = weights;
}

void RangeCollector::Begin(std::string const& snapshot, std::vector<std::string> const& pool)
{
    collector_.Load(snapshot);
    if (std::exchange(restarted_, false)) collector_.RestartEpisode();
    if (opponents_) opponents_->SetPool(pool);
    log_.emplace(span_, shape_);
    step_ = 0;
}

bool RangeCollector::Play(std::size_t steps, std::atomic<bool> const& abandoned, CollectionWatch const* watch)
{
    for (std::size_t played = 0; played < steps && !collector_.Full() && !abandoned; ++played)
    {
        if (step_ == shape_.steps) throw std::logic_error("the network library collects more steps than training.json says");
        if (watch != nullptr && watch->betweenSteps) watch->betweenSteps();
        Step(*log_, watch);
        Write(*log_, step_++);
    }
    return collector_.Full();
}

CollectedSpan RangeCollector::Finish()
{
    CollectedSpan collected{std::string(collector_.Segment()), std::move(log_.value())};
    log_.reset();
    step_ = 0;
    collected.log.states = environments_.TrainingStates();
    if (opponents_) collected.log.matchDraws = opponents_->Draws();
    return collected;
}

PlayingSpeed RangeCollector::Measure(std::string const& snapshot, std::vector<std::string> const& pool, std::chrono::milliseconds limit)
{
    // The networks know nothing of an episode that a former measure left in progress: it goes on as a new one.
    restarted_ = true;
    Begin(snapshot, pool);
    std::atomic<bool> const wanted{false};
    auto const started = Clock::now();
    while (Clock::now() - started < limit && !Play(1, wanted, nullptr)) {}
    return {step_ * span_.count, Seconds(Clock::now() - started)};
}

void RangeCollector::Step(CollectionLog& log, CollectionWatch const* watch)
{
    if (opponents_)
        for (std::size_t index = 0; index < span_.count; ++index)
            if (environments_.At(index).needsReset) opponents_->Begin(index, environments_.At(index).environment);
    auto const resetStarted = Clock::now();
    environments_.ResetEnded();
    auto const decideStarted = Clock::now();
    for (std::size_t index = 0; index < span_.count; ++index)
    {
        // The buffers of an environment swap at each step: their addresses are read again.
        StepSignals& signals = environments_.At(index).signals;
        observations_[index] = signals.current.data();
        available_[index] = signals.currentAvailable.data();
        actions_[index] = signals.action.data();
    }
    collector_.Act(observations_.data(), available_.data(), actions_.data());
    auto const stepStarted = Clock::now();
    if (opponents_)
        for (std::size_t index = 0; index < span_.count; ++index) opponents_->Decide(index, environments_.At(index).environment);
    bool const watched = watch != nullptr && watch->observers != nullptr && watch->observers->Size() != 0
        && watch->environment >= span_.first && watch->environment - span_.first < span_.count;
    environments_.Step(watched ? *watch->observers : nobody_, watched ? watch->environment - span_.first : span_.count);
    environments_.ShapeRewards();
    auto const recordStarted = Clock::now();
    for (std::size_t index = 0; index < span_.count; ++index)
    {
        TrainedEnvironment const& entry = environments_.At(index);
        observations_[index] = entry.signals.observation.data();
        available_[index] = entry.signals.available.data();
        rewards_[index] = entry.signals.rewards.data();
        ends_[index] = static_cast<std::uint32_t>(entry.end);
    }
    collector_.Observe(observations_.data(), available_.data(), rewards_.data(), ends_.data());
    log.decideSeconds += Seconds(stepStarted - decideStarted);
    log.environmentSeconds += Seconds(decideStarted - resetStarted) + Seconds(recordStarted - stepStarted);
    log.recordSeconds += Seconds(Clock::now() - recordStarted);
}

void RangeCollector::Write(CollectionLog& log, std::size_t step)
{
    for (std::size_t index = 0; index < span_.count; ++index)
    {
        TrainedEnvironment& entry = environments_.At(index);
        StepSignals& signals = entry.signals;
        std::size_t const row = step * span_.count + index;
        log.ends[row] = entry.end;
        for (std::size_t agent = 0; agent < shape_.agents; ++agent)
        {
            if (signals.currentAvailable[agent] == 0) continue;
            std::size_t const acting = row * shape_.agents + agent;
            log.acted[acting] = 1;
            log.rewards[acting] = signals.rewards[agent];
            std::copy_n(signals.channels.data() + agent * shape_.channels, shape_.channels, log.channels.data() + acting * shape_.channels);
        }
        if (!entry.needsReset)
        {
            signals.Advance();
            continue;
        }
        EndedEpisode episode;
        if (opponents_) episode.match = opponents_->Finish(index, entry.environment);
        episode.metrics.resize(shape_.metrics);
        if (shape_.metrics != 0) entry.environment.EpisodeMetrics(episode.metrics.data());
        log.episodes.push_back(std::move(episode));
    }
}

void RunTogether(std::size_t count, std::size_t here, std::function<void(std::size_t)> const& job)
{
    std::vector<std::exception_ptr> failures(count);
    auto const run = [&](std::size_t index) noexcept {
        try
        {
            job(index);
        }
        catch (...)
        {
            failures[index] = std::current_exception();
        }
    };
    std::vector<std::thread> threads;
    threads.reserve(count);
    for (std::size_t index = 0; index < count; ++index)
    {
        if (index == here) continue;
        try
        {
            threads.emplace_back(run, index);
        }
        catch (...)
        {
            // No thread left on this computer: what was started ends before the failure is told.
            failures[index] = std::current_exception();
        }
    }
    if (here < count) run(here);
    for (std::thread& thread : threads) thread.join();
    for (std::exception_ptr const& failure : failures)
        if (failure) std::rethrow_exception(failure);
}

std::size_t PlayingThreads(RunSetup const& setup, std::size_t threads)
{
    // The critic of one agent values the steps as they are played; that of a team stays with the learner.
    bool const one = setup.environment->Info().parallelInstances == 0 || environment::IsPythonGame(setup.environment->Path())
        || !BlockForOneThread(setup.graphs.actor).empty()
        || (setup.environment->Info().agentCapacity == 1 && !BlockForOneThread(setup.graphs.critic).empty());
    return one ? 1 : std::max<std::size_t>(threads, 1);
}

LocalPlayer::LocalPlayer(RunSetup const& setup, std::size_t threads, std::filesystem::path opponents)
    : setup_(setup), threads_(PlayingThreads(setup, threads)), opponents_(std::move(opponents))
{
}

CollectionState LocalPlayer::Prepare(CollectionStart const& start)
{
    collectors_.clear();
    if (start.matches) spare_.Bound(SparePoliciesWithin(SpareMemory, setup_.graphs));
    for (EnvironmentSpan const span : SpansOf(start.span, threads_))
        collectors_.push_back(std::make_unique<RangeCollector>(setup_, start.Of(span), opponents_, spare_));
    return State();
}

CollectionState LocalPlayer::State() const
{
    CollectionState all;
    for (auto const& collector : collectors_)
    {
        CollectionState part = collector->State();
        if (!all.states.empty() && part.weights != all.weights)
            throw std::runtime_error("the environments of the run do not report the same reward weights");
        all.weights = std::move(part.weights);
        std::move(part.states.begin(), part.states.end(), std::back_inserter(all.states));
    }
    return all;
}

std::vector<EnvironmentSpan> LocalPlayer::Spans() const
{
    std::vector<EnvironmentSpan> spans;
    for (auto const& collector : collectors_) spans.push_back(collector->Span());
    return spans;
}

CollectionState LocalPlayer::ApplyStage(StageToPlay const& stage)
{
    for (auto const& collector : collectors_) collector->ApplyStage(stage);
    return State();
}

CollectionState LocalPlayer::SetWeights(std::vector<double> const& weights)
{
    if (collectors_.empty()) return {};
    std::vector<double> const previous = collectors_.front()->State().weights;
    for (std::size_t index = 0; index < collectors_.size(); ++index)
    {
        try
        {
            collectors_[index]->SetWeights(weights);
        }
        catch (...)
        {
            for (std::size_t changed = 0; changed < index; ++changed) collectors_[changed]->SetWeights(previous);
            throw;
        }
    }
    return State();
}

std::vector<CollectedSpan> LocalPlayer::Collect(CollectionOrder const& order, std::atomic<bool> const& abandoned)
{
    if (collectors_.empty()) return {};
    // The observers stay on the caller's thread: so does the environment they watch.
    std::optional<std::size_t> watched;
    if (watch_.observers != nullptr && watch_.observers->Size() != 0)
        for (std::size_t index = 0; index < collectors_.size(); ++index)
            if (watch_.environment >= collectors_[index]->Span().first) watched = index;
    std::size_t const turn = std::max<std::size_t>(ShapeOf(setup_).steps / TurnsOfRollout, 1);
    std::vector<std::optional<CollectedSpan>> parts(collectors_.size());
    // One byte each: a thread writes that of the collector it took.
    std::vector<std::uint8_t> begun(collectors_.size(), 0);
    Turns turns(collectors_, watched);
    RunTogether(Threads(), 0, [&](std::size_t thread) {
        bool const caller = thread == 0;
        while (std::optional<std::size_t> const index = turns.Take(caller))
        {
            RangeCollector& collector = *collectors_[*index];
            try
            {
                if (std::exchange(begun[*index], std::uint8_t{1}) == 0) collector.Begin(order.snapshots.at(*index), order.pool);
                if (collector.Play(turn, abandoned, caller ? &watch_ : nullptr)) parts[*index] = collector.Finish();
                else if (abandoned) return;
                else turns.GiveBack(*index);
            }
            catch (...)
            {
                turns.End();
                throw;
            }
        }
    });
    std::vector<CollectedSpan> collected;
    for (auto& part : parts)
    {
        if (!part) return {};
        collected.push_back(std::move(*part));
    }
    return collected;
}

PlayingSpeed LocalPlayer::Measure(CollectionOrder const& order, std::chrono::milliseconds limit)
{
    std::vector<PlayingSpeed> speeds(collectors_.size());
    RunTogether(collectors_.size(), 0, [&](std::size_t index) {
        speeds[index] = collectors_[index]->Measure(order.snapshots.at(index), order.pool, limit);
    });
    PlayingSpeed all;
    for (PlayingSpeed const& speed : speeds)
    {
        all.steps += speed.steps;
        all.seconds += speed.seconds / static_cast<double>(speeds.size());
    }
    return all;
}

} // namespace ppokit::tools
