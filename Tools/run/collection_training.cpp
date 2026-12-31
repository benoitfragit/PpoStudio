// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Tools/run/collection_training.cpp
 * @brief How a training plays its rollouts, and reads them.
 */
#include "collection_training.hpp"

#include "ppokit_run_tools.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <iterator>
#include <limits>
#include <map>
#include <optional>
#include <stdexcept>
#include <utility>

namespace ppokit::tools {
namespace {

using Clock = std::chrono::steady_clock;

Clock::duration Duration(double seconds) { return std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(seconds)); }

/** @brief What the reward ledger reads of a step of one environment: a row per agent. */
struct StepRows final
{
    std::size_t agents = 0;
    std::size_t channels = 0;
    std::uint8_t const* acted = nullptr;
    double const* rewards = nullptr;
    double const* channelValues = nullptr;
    bool ended = false;
};

/**
 * @brief Records the step's weighted channels of every agent of an environment that acted;
 *        closes their episodes at its end.
 * @param firstStream Ledger stream of the environment's first agent (its agents follow).
 * @param acted Per agent, whether it acted in the episode in progress: kept from a step to the next.
 */
void RecordStep(runtime::RewardLedger& ledger, StepRows const& step, std::size_t firstStream, std::uint8_t* acted)
{
    for (std::size_t agent = 0; agent < step.agents; ++agent)
    {
        if (step.acted[agent] != 0)
        {
            ledger.RecordWeighted(firstStream + agent, step.channelValues + agent * step.channels, step.rewards[agent]);
            acted[agent] = 1;
        }
    }
    if (!step.ended)
    {
        return;
    }
    for (std::size_t agent = 0; agent < step.agents; ++agent)
    {
        if (acted[agent] != 0)
        {
            ledger.EndEpisode(firstStream + agent);
            acted[agent] = 0;
        }
    }
}

/**
 * @brief Gives the curriculum the episode an environment just ended, for a promotion on
 *        training episodes: the stage it was played at, whether the stage's flag metric
 *        measured it, and with what result. Only an episode played at the stage being learned
 *        counts for its promotion: one of a rehearsal block, or begun before any stage was
 *        applied, counts for none.
 * @param metrics EpisodeMetrics of the environment.
 * @throws std::runtime_error when the criterion's metric is not a flag of task.json (PromotionFlag).
 */
runtime::CurriculumDecision RecordCurriculumEpisode(RunSetup const& setup, runtime::CurriculumEngine& curriculum,
    std::string const& playedStage, std::vector<double> const& metrics)
{
    std::optional<std::size_t> const played = curriculum.StageIndex(playedStage);
    if (!played)
        return {false, false, "Episode played at no stage of the curriculum ignored."};
    std::size_t const index = PromotionFlag(setup.task, curriculum.StageName(), curriculum.Criterion().metric);
    bool const eligible = std::isfinite(metrics[index]);
    return curriculum.RecordEpisode(*played, eligible, eligible && metrics[index] >= 0.5);
}

} // namespace

std::size_t PromotionFlag(schema::TaskSchema const& task, std::string const& stage, std::string metric)
{
    if (metric.size() > 5 && metric.compare(metric.size() - 5, 5, ".rate") == 0)
        metric.resize(metric.size() - 5);
    auto const found = std::find_if(task.metrics.begin(), task.metrics.end(),
        [&](schema::EpisodeMetric const& candidate) { return candidate.name == metric; });
    std::string const what = "PPOKit curriculum: stage '" + stage + "': episode metric '" + metric + "' ";
    if (found == task.metrics.end()) throw std::runtime_error(what + "is absent from task.json");
    if (found->kind != schema::MetricKind::Flag) throw std::runtime_error(what + "must be a task flag");
    return static_cast<std::size_t>(found - task.metrics.begin());
}

void PlayWithLearner(TrainingEnvironments& environments, RolloutReaders const& readers, CollectionTimes& times)
{
    Trainee& trainee = readers.trainee;
    runtime::CurriculumEngine* const curriculum = readers.curriculum;
    Competition* const competition = environments.competition.get();
    std::size_t const agents = readers.setup.environment->Info().agentCapacity;
    std::vector<double> metrics(readers.setup.task.metrics.size());
    while (!trainee.Ready())
    {
        // One step of every environment: the learner decides for all of them, they step
        // (on the collection threads), then everything shared reads them in their order.
        readers.follow();
        if (competition)
            for (std::size_t i = 0; i < environments.Count(); ++i)
                if (environments.At(i).needsReset) competition->Begin(i, environments.At(i).environment);
        environments.ResetEnded();
        auto const decideStarted = Clock::now();
        trainee.Decide(environments);
        if (competition)
            for (std::size_t i = 0; i < environments.Count(); ++i)
                competition->Decide(i, environments.At(i).environment);
        auto const stepStarted = Clock::now();
        // Without observers nobody watches: every environment then prepares its next step itself.
        environments.Step(*readers.observers, readers.observers->Size() != 0 ? readers.observed : environments.Count());
        environments.ShapeRewards();
        auto const recordStarted = Clock::now();
        trainee.Record(environments);
        auto const recorded = Clock::now();
        times.decide += stepStarted - decideStarted;
        times.environment += recordStarted - stepStarted;
        times.record += recorded - recordStarted;
        times.environmentSteps += environments.Count();
        for (std::size_t index = 0; index < environments.Count(); ++index)
        {
            TrainedEnvironment& entry = environments.At(index);
            StepSignals const& signals = entry.signals;
            RecordStep(readers.ledger, {agents, signals.channelCount, signals.currentAvailable.data(), signals.rewards.data(),
                signals.channels.data(), entry.needsReset}, index * agents, entry.acted.data());
            if (competition && entry.needsReset) competition->Finish(index, entry.environment);
            if (entry.needsReset && curriculum
                && curriculum->Criterion().source == runtime::PromotionSource::Episode
                && environments.CountsForStage(entry))
            {
                std::size_t const active = curriculum->ActiveStage();
                if (!metrics.empty()) entry.environment.EpisodeMetrics(metrics.data());
                runtime::CurriculumDecision const decision =
                    RecordCurriculumEpisode(readers.setup, *curriculum, entry.playedStage, metrics);
                // The active stage: after a promotion, the new stage's schedule at this
                // update; after the completion, the final stage.
                if (decision.changed || curriculum->ActiveStage() != active)
                    environments.ChangeStage(curriculum->ActiveStageName(), curriculum->StagePayload());
                if (decision.changed) readers.promoted(decision);
            }
            // A stage decided while this episode was running applies now that it has ended.
            if (curriculum)
                environments.ApplyPendingStage(entry, curriculum->ActiveStageName(), curriculum->StagePayload());
            if (!entry.needsReset) entry.signals.Advance();
        }
        readers.stepped();
    }
}

MergedRollouts::MergedRollouts(RunSetup const& setup, Trainee& trainee, CollectionStart start,
    std::function<std::uint64_t(std::uint64_t)> seedAt, std::size_t threads, std::filesystem::path opponents, RolloutHelpers* helpers)
    : setup_(setup), trainee_(trainee), start_(std::move(start)), seedAt_(std::move(seedAt)), local_(setup, threads, std::move(opponents)),
      helpers_(helpers), acted_(start_.span.count * setup.environment->Info().agentCapacity, 0)
{
}

std::vector<double> MergedRollouts::Prepare(std::vector<double> const& weights)
{
    start_.weights = weights;
    if (competition)
    {
        start_.matches = competition->Terms();
        start_.matchDraws = competition->EnvironmentDraws();
        start_.matchDraws.resize(Count(), 0);
    }
    Distribute();
    return start_.weights;
}

CollectionOrder MergedRollouts::OrderFor(RolloutPlayer const& player)
{
    CollectionOrder order;
    for (EnvironmentSpan const span : player.Spans()) order.snapshots.emplace_back(trainee_.Snapshot(span.first, span.count));
    if (competition) order.pool = competition->Pool();
    return order;
}

std::vector<RolloutHelpers::Measured> MergedRollouts::Measure(std::vector<RolloutHelpers::Share> const& shares)
{
    // Long enough for some hundred steps of most games, short enough for nobody to wait. Another program may
    // slow one of the rounds: the middle one counts.
    constexpr std::size_t Rounds = 3;
    static constexpr std::chrono::milliseconds Enough{300};
    std::vector<RolloutHelpers::Measured> measured(shares.size());
    std::vector<std::vector<double>> seconds(shares.size());
    std::vector<CollectionOrder> orders(shares.size());
    // Together, as they will play: what they share, a network or a processor, slows them down as it will.
    auto const each = [&](std::function<void(std::size_t)> const& job) {
        RunTogether(shares.size(), 0, [&](std::size_t index) {
            if (measured[index].lost) return;
            try
            {
                job(index);
            }
            catch (PlayerLost const& gone)
            {
                measured[index].lost = gone.what();
            }
        });
    };
    each([&](std::size_t index) {
        CollectionStart start = start_.Of(shares[index].span);
        // The untrained pool of a new self-play training is not frozen yet: its matches are played against the script.
        if (competition && competition->Pool().empty()) start.matches->scripted = 1.0;
        shares[index].player->Prepare(start);
    });
    for (std::size_t index = 0; index < shares.size(); ++index)
        if (!measured[index].lost) orders[index] = OrderFor(*shares[index].player);
    for (std::size_t round = 0; round < Rounds; ++round)
        each([&](std::size_t index) {
            PlayingSpeed const speed = shares[index].player->Measure(orders[index], Enough);
            seconds[index].push_back(speed.seconds * static_cast<double>(shares[index].player->Threads()) / static_cast<double>(speed.steps));
        });
    for (std::size_t index = 0; index < shares.size(); ++index)
        if (!measured[index].lost) measured[index].secondsPerStep = Median(std::move(seconds[index]));
    return measured;
}

void MergedRollouts::Distribute()
{
    for (;;)
    {
        shares_ = {{&local_, start_.span}};
        if (helpers_ != nullptr)
            shares_ = helpers_->ShareEnvironments(local_, Count(),
                [this](std::vector<RolloutHelpers::Share> const& shares) { return Measure(shares); });
        shares_.erase(std::remove_if(shares_.begin(), shares_.end(), [](auto const& share) { return share.span.count == 0; }), shares_.end());
        if (std::none_of(shares_.begin(), shares_.end(), [this](auto const& share) { return share.player == &local_; }))
            local_.Prepare({{0, 0}, 0, {}, {}, {}, {}, {}});
        try
        {
            Change([this](RolloutPlayer& player) {
                auto const share = std::find_if(shares_.begin(), shares_.end(), [&](auto const& one) { return one.player == &player; });
                return player.Prepare(start_.Of(share->span));
            });
            return;
        }
        catch (PlayerLost const&)
        {
            // Told by Change: shared again without it.
        }
    }
}

void MergedRollouts::Change(std::function<CollectionState(RolloutPlayer&)> const& change)
{
    std::vector<CollectionState> answers(shares_.size());
    std::vector<std::optional<PlayerLost>> lost(shares_.size());
    RunTogether(shares_.size(), 0, [&](std::size_t index) {
        try
        {
            answers[index] = change(*shares_[index].player);
        }
        catch (PlayerLost const& gone)
        {
            lost[index].emplace(gone);
        }
    });
    for (std::size_t index = 0; index < lost.size(); ++index)
        if (lost[index]) Lose(*shares_[index].player, lost[index]->what());
    for (auto const& gone : lost)
        if (gone) throw *gone;
    std::vector<std::string> states;
    for (std::size_t index = 0; index < answers.size(); ++index)
    {
        if (answers[index].states.size() != shares_[index].span.count) throw std::logic_error("a player answered for other environments");
        if (answers[index].weights != answers.front().weights)
            throw std::runtime_error("the environments of the run do not report the same reward weights");
        std::move(answers[index].states.begin(), answers[index].states.end(), std::back_inserter(states));
    }
    start_.weights = answers.front().weights;
    states_ = std::move(states);
}

void MergedRollouts::Lose(RolloutPlayer& player, std::string const& reason)
{
    if (&player == &local_) throw std::logic_error("this program cannot be lost");
    news_.push_back(helpers_->Lose(player, reason));
    std::cout << news_.back() << std::endl;
}

void MergedRollouts::StartAgain()
{
    start_.seed = seedAt_(trainee_.Updates());
    start_.states.assign(states_.begin(), states_.end());
    if (competition) start_.matchDraws = competition->EnvironmentDraws();
    start_.matchDraws.resize(competition ? Count() : 0, 0);
    Distribute();
    abandoned_ = true;
}

void MergedRollouts::SetWeights(std::vector<double> const& weights, std::vector<double> const& previous)
{
    // One after the other: a refusal finds the others as they were.
    std::size_t changed = 0;
    try
    {
        for (; changed < shares_.size(); ++changed) shares_[changed].player->SetWeights(weights);
        Change([](RolloutPlayer& player) { return player.State(); });
        start_.weights = weights;
    }
    catch (PlayerLost const& lost)
    {
        if (changed < shares_.size()) Lose(*shares_[changed].player, lost.what());
        start_.weights = weights;
        StartAgain();
    }
    catch (...)
    {
        start_.weights = previous;
        try
        {
            for (std::size_t index = 0; index < changed; ++index) shares_[index].player->SetWeights(previous);
        }
        catch (PlayerLost const& lost)
        {
            StartAgain();
        }
        throw;
    }
}

void MergedRollouts::ApplyStage(std::string const& name, std::string const& payload)
{
    start_.stage = StageToPlay{name, payload};
    try
    {
        Change([this](RolloutPlayer& player) { return player.ApplyStage(*start_.stage); });
    }
    catch (PlayerLost const&)
    {
        StartAgain();
    }
}

void MergedRollouts::AbandonEpisodes(runtime::RewardLedger& ledger)
{
    for (std::size_t stream = 0; stream < acted_.size(); ++stream) ledger.AbandonEpisode(stream);
    std::fill(acted_.begin(), acted_.end(), std::uint8_t{0});
}

bool MergedRollouts::Play(RolloutReaders const& readers, CollectionTimes& times)
{
    for (;;)
    {
        if (std::exchange(abandoned_, false))
        {
            trainee_.RestartEpisode();
            AbandonEpisodes(readers.ledger);
        }
        std::vector<CollectedSpan> const parts = Collect(readers);
        if (parts.empty() || !Merge(parts))
        {
            StartAgain();
            continue;
        }
        states_.clear();
        for (CollectedSpan const& part : parts)
        {
            std::copy(part.log.states.begin(), part.log.states.end(), std::back_inserter(states_));
            times.environmentSteps += part.log.ends.size();
        }
        for (PlayerWork const& work : work_.players)
        {
            times.decide = std::max(times.decide, Duration(work.decideSeconds));
            times.environment = std::max(times.environment, Duration(work.environmentSeconds));
            times.record = std::max(times.record, Duration(work.recordSeconds));
        }
        return Read(parts, readers);
    }
}

std::vector<CollectedSpan> MergedRollouts::Collect(RolloutReaders const& readers)
{
    readers.follow();
    local_.Watch({readers.stepped, readers.observers.get(), readers.observed});
    // The learner writes its snapshots one at a time, before anyone plays.
    std::vector<CollectionOrder> orders;
    for (RolloutHelpers::Share const& share : shares_) orders.push_back(OrderFor(*share.player));
    std::vector<std::vector<CollectedSpan>> parts(shares_.size());
    std::vector<std::optional<std::string>> lost(shares_.size());
    work_.players.assign(shares_.size(), {});
    std::atomic<bool> abandoned{false};
    auto const started = Clock::now();
    RunTogether(shares_.size(), 0, [&](std::size_t index) {
        RolloutHelpers::Share const& share = shares_[index];
        try
        {
            parts[index] = share.player->Collect(orders[index], abandoned);
            PlayerWork& work = work_.players[index];
            work.player = share.player;
            work.environments = share.span.count;
            work.threads = share.player->Threads();
            work.answerSeconds = std::chrono::duration<double>(Clock::now() - started).count();
            auto const spans = share.player->Spans();
            if (parts[index].empty()) return;
            if (parts[index].size() != spans.size()) throw PlayerLost("it gave back part of its environments");
            for (std::size_t part = 0; part < spans.size(); ++part)
            {
                CollectionStart const start = start_.Of(spans[part]);
                try
                {
                    RequireSound(parts[index][part].log, spans[part], ShapeOf(setup_), start.matchDraws);
                }
                catch (std::runtime_error const& flaw)
                {
                    if (share.player == &local_) throw;
                    throw PlayerLost(flaw.what());
                }
                CollectionLog const& log = parts[index][part].log;
                auto const threads = static_cast<double>(work.threads);
                work.decideSeconds += log.decideSeconds / threads;
                work.environmentSeconds += log.environmentSeconds / threads;
                work.recordSeconds += log.recordSeconds / threads;
            }
        }
        catch (PlayerLost const& gone)
        {
            lost[index] = gone.what();
            abandoned = true;
        }
        catch (...)
        {
            abandoned = true;
            throw;
        }
    });
    work_.collectionSeconds = std::chrono::duration<double>(Clock::now() - started).count();
    bool whole = true;
    for (std::size_t index = 0; index < lost.size(); ++index)
    {
        if (!lost[index]) continue;
        Lose(*shares_[index].player, *lost[index]);
        whole = false;
    }
    std::vector<CollectedSpan> all;
    if (!whole) return all;
    for (auto& player : parts) std::move(player.begin(), player.end(), std::back_inserter(all));
    return all;
}

bool MergedRollouts::Merge(std::vector<CollectedSpan> const& parts)
{
    std::vector<std::string_view> segments;
    for (CollectedSpan const& part : parts) segments.emplace_back(part.segment);
    try
    {
        trainee_.Merge(segments);
        return true;
    }
    catch (std::runtime_error const& refused)
    {
        // The learner does not say whose steps it refuses, and is unchanged: this program goes on with its own.
        bool helped = false;
        for (RolloutHelpers::Share const& share : shares_)
        {
            if (share.player == &local_) continue;
            Lose(*share.player, std::string("the learner refused what was collected (") + refused.what() + ")");
            helped = true;
        }
        if (!helped) throw;
        return false;
    }
}

bool MergedRollouts::Read(std::vector<CollectedSpan> const& parts, RolloutReaders const& readers)
{
    if (competition)
    {
        std::vector<std::uint64_t> draws;
        for (CollectedSpan const& part : parts) std::copy(part.log.matchDraws.begin(), part.log.matchDraws.end(), std::back_inserter(draws));
        competition->CountDraws(draws);
        start_.matchDraws = std::move(draws);
    }
    LogShape const shape = ShapeOf(setup_);
    // Decided by an episode, a stage applies after the update: the episodes that ended after it count for none.
    bool decided = false;
    std::vector<std::size_t> nextEpisode(parts.size(), 0);
    for (std::size_t step = 0; step < shape.steps; ++step)
        for (std::size_t index = 0; index < parts.size(); ++index)
        {
            CollectionLog const& log = parts[index].log;
            for (std::size_t environment = 0; environment < log.span.count; ++environment)
            {
                std::size_t const row = step * log.span.count + environment;
                std::size_t const acting = row * shape.agents;
                std::size_t const stream = (log.span.first + environment) * shape.agents;
                bool const ended = runtime::EndsEpisode(log.ends[row]);
                RecordStep(readers.ledger, {shape.agents, shape.channels, log.acted.data() + acting, log.rewards.data() + acting,
                    log.channels.data() + acting * shape.channels, ended}, stream, acted_.data() + stream);
                if (!ended) continue;
                EndedEpisode const& episode = log.episodes[nextEpisode[index]++];
                if (episode.match) competition->Record(*episode.match);
                runtime::CurriculumEngine* const curriculum = readers.curriculum;
                if (decided || !curriculum || !start_.stage || curriculum->Criterion().source != runtime::PromotionSource::Episode) continue;
                std::size_t const active = curriculum->ActiveStage();
                runtime::CurriculumDecision const decision =
                    RecordCurriculumEpisode(setup_, *curriculum, start_.stage->name, episode.metrics);
                decided = decision.changed || curriculum->ActiveStage() != active;
                if (decision.changed) readers.promoted(decision);
            }
        }
    return decided;
}

void MergedRollouts::Learned(std::uint64_t update, Clock::duration time)
{
    work_.update = update;
    work_.updateSeconds = std::chrono::duration<double>(time).count();
    if (helpers_ != nullptr) helpers_->Report(work_);
}

void MergedRollouts::Saved()
{
    if (helpers_ == nullptr) return;
    std::string const back = helpers_->LookForLost();
    if (back.empty()) return;
    news_.push_back(back);
    std::cout << back << std::endl;
    StartAgain();
}

} // namespace ppokit::tools
