// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#include "campaign_player.hpp"
#include "instance_gate.hpp"
#include "training_state.hpp"
#include "ppokit/environment/python_game.hpp"
#include "ppokit/network/network_library.hpp"
#include "ppokit/runtime/step_pool.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <exception>
#include <functional>
#include <iterator>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <system_error>
#include <utility>

namespace ppokit::tools {

CampaignPlayer::CampaignPlayer(Campaign const& campaign, Actor& actor, Opponent* opponent,
    runtime::ObserverSet& observers, CampaignRecording const& recording)
    : campaign_(campaign), actor_(actor), opponent_(opponent), observers_(observers), recording_(recording),
      signals_(campaign.setup.environment->Info(), campaign.setup.task), metrics_(campaign.setup.task.metrics.size())
{
}

void CampaignPlayer::Prepare(std::size_t group)
{
    bool const shared = campaign_.suite.campaignEnvironment;
    if (shared && group != (instance_ ? group_ + 1 : 0))
        throw std::logic_error("the seeds of a suite of scope \"campaign\" are played together, in their order");
    group_ = group;
    context_.reset();
    if (shared && instance_) return;
    RunSetup const& setup = campaign_.setup;
    instance_ = std::make_unique<environment::Environment>(
        setup.environment, setup.project.root, campaign_.suite.seeds.at(group));
    instance_->SetLearning(false);
    if (campaign_.trainingState) instance_->RestoreTrainingState(DecodeTrainingState(*campaign_.trainingState).environment);
    if (campaign_.curriculum) instance_->ApplyCurriculumStage(campaign_.curriculum->name, campaign_.curriculum->payload);
    auto weights = EffectiveWeights(*instance_, setup.task.rewards.size(), campaign_.weights);
    if (group == 0) context_ = CampaignContext{instance_->TrainingState(), std::move(weights)};
}

SeedGroupResult CampaignPlayer::Play(PlayControl& control)
{
    if (!instance_) throw std::logic_error("a seed group is prepared before it is played");
    environment::Environment& environment = *instance_;
    eval::EvaluationSuite const& suite = campaign_.suite;
    std::uint32_t const seed = suite.seeds.at(group_);
    auto const total = static_cast<std::uint32_t>(suite.Episodes());
    SeedGroupResult played;
    played.group = group_;
    played.context = std::move(context_);
    for (std::size_t repeat = 0; repeat < suite.episodesPerSeed; ++repeat)
    {
        auto const index = static_cast<std::uint32_t>(group_ * suite.episodesPerSeed + repeat);
        if (opponent_) opponent_->Begin(environment, seed, {});
        environment.ResetEvaluation(
            seed, index, total, signals_.current.data(), signals_.currentAvailable.data(), signals_.World());
        bool const recorded = index < recording_.episodes;
        PlayedEpisode const episode = PlayEpisode(environment, actor_, signals_, observers_, Pace{}, control,
            EpisodeRecording{recorded ? recording_.replay : nullptr, index, recorded ? recording_.xray : nullptr},
            opponent_);
        if (opponent_) played.matches.push_back(opponent_->Result(environment));
        eval::EpisodeResult result;
        result.seed = seed;
        result.episodeReturn = episode.episodeReturn;
        result.length = episode.steps;
        result.terminated = episode.end == runtime::StepEnd::Terminated;
        if (!metrics_.empty())
        {
            environment.EpisodeMetrics(metrics_.data());
            result.metrics = metrics_;
        }
        played.episodes.push_back(std::move(result));
    }
    return played;
}

std::vector<std::size_t> AllSeedGroups(eval::EvaluationSuite const& suite)
{
    std::vector<std::size_t> groups(suite.seeds.size());
    for (std::size_t group = 0; group < groups.size(); ++group) groups[group] = group;
    return groups;
}

std::string WhyOneThread(Campaign const& campaign, CampaignPlayers const& players)
{
    RunSetup const& setup = campaign.setup;
    if (campaign.suite.campaignEnvironment) return "its seeds share one environment (\"environment_scope\": \"campaign\")";
    if (players.recording.replay != nullptr || players.recording.xray != nullptr)
        return "a recording follows the episodes in their order";
    if (!players.another) return "its actions come from the environment";
    std::string const library = setup.environment->Path().filename().u8string();
    // A Python process plays several seeds: what the module of the game remembers would follow the threads.
    if (environment::IsPythonGame(setup.environment->Path())) return library + " is a Python game";
    if (setup.environment->Info().parallelInstances == 0) return library + " does not declare parallel instances";
    // The network ABI promises nothing of two policies called together: the graph networks share nothing.
    if (!XrayBackendSupported(setup.network->Info().backend))
        return setup.network->Path().filename().u8string() + " is not a PPOKit graph network";
    for (schema::BlockSpec const& block : setup.graphs.actor.blocks)
    {
        if (block.type == schema::BlockType::Component && !block.component.manifest->capabilities.threadSafe)
            return "the block '" + block.name + "' of its actor does not declare itself thread safe";
    }
    return {};
}

namespace {

/**
 * @brief With "auto", how long a campaign lasts before the other threads open their policies: more
 *        than opening them costs, so that a campaign too short for threads to pay stays on one.
 */
constexpr std::chrono::milliseconds JoinAfter{5};
/** @brief How often a thread without a group looks whether one came; the caller's then asks the PlayControl. */
constexpr std::chrono::milliseconds AskEvery{5};

/** @brief A pool of `threads` threads, or of as many as the system gives; null when it gives none. */
std::unique_ptr<runtime::StepPool> OpenPool(std::size_t threads)
{
    for (; threads > 1; threads /= 2)
    {
        try
        {
            return std::make_unique<runtime::StepPool>(threads, threads);
        }
        catch (std::system_error const&)
        {
            // Fewer threads only take longer: the groups are the same.
        }
    }
    return nullptr;
}

/** @brief A campaign being played by one thread or several: what they share. */
class SharedCampaign final
{
public:
    SharedCampaign(Campaign const& campaign, SeedGroupFeed& feed, CampaignPlayers const& players, std::size_t threads,
        bool measured, PlayControl& control)
        : campaign_(campaign), feed_(feed), players_(players), measured_(measured), control_(control), helpers_(threads - 1)
    {
    }

    /** @brief StepPool job: what thread `thread` plays; it keeps its failures here. */
    static void PlayOn(void* context, std::size_t thread)
    {
        SharedCampaign& self = *static_cast<SharedCampaign*>(context);
        if (thread == 0) self.PlayOnCaller();
        else self.PlayOnHelper();
    }

    /** @brief Once every thread has finished. @throws RunStopped, or the failure of the first group that failed. */
    void RequireDone() const
    {
        if (stopped_.load()) throw RunStopped{};
        if (failure_) std::rethrow_exception(failure_);
    }

private:
    /** @brief Leaves a group whose result no longer matters: the campaign stopped, a former group failed, or the feed has it. */
    struct Abandoned {};

    /** @brief What a thread asks before each step: whether its group still matters, and whether to step aside. */
    class ThreadControl final : public PlayControl
    {
    public:
        /** @param caller The caller's thread, the only one that asks the control of the campaign. */
        ThreadControl(SharedCampaign& shared, InstanceGate::Playing& playing, std::size_t group, bool caller)
            : shared_(shared), playing_(playing), group_(group), caller_(caller)
        {
        }
        bool Paused() override
        {
            bool const paused = caller_ && shared_.control_.Paused();
            if (!shared_.Matters(group_) || !shared_.feed_.Wanted(group_)) throw Abandoned{};
            if (!paused) playing_.Pass();
            return paused;
        }
        void WaitForResume() override
        {
            playing_.StepAside([this] { shared_.WaitForResume(); });
        }

    private:
        SharedCampaign& shared_;
        InstanceGate::Playing& playing_;
        std::size_t group_;
        bool caller_;
    };

    bool Matters(std::size_t group) const noexcept
    {
        return !stopped_.load(std::memory_order_relaxed) && group <= firstFailure_.load(std::memory_order_relaxed);
    }

    /** @brief Whether the campaign stopped or a group failed: no thread waits for another group. */
    bool Broken() const noexcept { return !Matters(NoGroup); }

    /** @brief A pause of the campaign: every thread waits between two steps while the caller's waits for its end. */
    void WaitForResume()
    {
        InstanceGate::Change const everyoneWaits(gate_);
        control_.WaitForResume();
    }

    /** @brief From the caller's thread while it plays nothing: a pause or a stop must still reach the others. */
    void AskControl() noexcept
    {
        try
        {
            if (control_.Paused()) WaitForResume();
        }
        catch (RunStopped const&)
        {
            stopped_.store(true);
        }
        catch (...)
        {
            Fail(0, std::current_exception());
        }
    }

    void PlayOnCaller() noexcept
    {
        try
        {
            CampaignPlayer player(campaign_, players_.actor, players_.opponent, players_.observers, players_.recording);
            TakeGroups(player, true);
        }
        catch (...)
        {
            Fail(0, std::current_exception());
        }
        std::unique_lock<std::mutex> lock(mutex_);
        over_ = true;
        changed_.notify_all();
        while (!changed_.wait_for(lock, AskEvery, [this] { return helpers_ == 0; }))
        {
            lock.unlock();
            AskControl();
            lock.lock();
        }
    }

    void PlayOnHelper() noexcept
    {
        if (WorthJoining())
        {
            try
            {
                CampaignSeat seat;
                OpenAlone([&] { seat = players_.another(); });
                runtime::ObserverSet nobody(campaign_.setup.task, {}, campaign_.setup.environment->Info().agentCapacity, 0);
                CampaignPlayer player(campaign_, *seat.actor, seat.opponent.get(), nobody, {});
                TakeGroups(player, false);
                OpenAlone([&] { seat = {}; });
            }
            catch (...)
            {
                // It could not open what the caller's thread has open: the threads that play take its part.
            }
        }
        std::lock_guard<std::mutex> const lock(mutex_);
        --helpers_;
        changed_.notify_all();
    }

    /** @brief With "auto", waits for the campaign to last; whether it still does. */
    bool WorthJoining()
    {
        if (!measured_) return true;
        std::unique_lock<std::mutex> lock(mutex_);
        return !changed_.wait_for(lock, JoinAfter, [this] { return over_; });
    }

    template<typename Work>
    void OpenAlone(Work const& work)
    {
        InstanceGate::Change const alone(gate_);
        work();
    }

    /** @brief Plays the next group of the feed until it has ended, a group failed or the campaign stopped. */
    void TakeGroups(CampaignPlayer& player, bool caller) noexcept
    {
        bool goOn = true;
        while (goOn)
        {
            std::size_t playing = 0;
            try
            {
                std::optional<std::size_t> const group = feed_.Take(AskEvery);
                if (!group)
                {
                    if (caller) AskControl();
                    goOn = !feed_.Ended() && !Broken();
                    continue;
                }
                playing = *group;
                goOn = Matters(playing);
                if (goOn) PlayGroup(player, playing, caller);
            }
            catch (Abandoned const&)
            {
                goOn = Matters(playing);
            }
            catch (RunStopped const&)
            {
                stopped_.store(true);
                goOn = false;
            }
            catch (...)
            {
                Fail(playing, std::current_exception());
                goOn = false;
            }
        }
        // Destroyed as it was created, alone.
        InstanceGate::Change const alone(gate_);
        player.Leave();
    }

    void PlayGroup(CampaignPlayer& player, std::size_t group, bool caller)
    {
        OpenAlone([&] { player.Prepare(group); });
        SeedGroupResult result;
        {
            InstanceGate::Playing playing(gate_);
            ThreadControl control(*this, playing, group, caller);
            result = player.Play(control);
        }
        feed_.Give(std::move(result));
    }

    /** @brief Keeps the failure of the first group that failed, whatever the order they failed in. */
    void Fail(std::size_t group, std::exception_ptr failure) noexcept
    {
        std::lock_guard<std::mutex> const lock(mutex_);
        if (failure_ && firstFailure_.load() <= group) return;
        failure_ = std::move(failure);
        firstFailure_.store(group);
    }

    Campaign const& campaign_;
    SeedGroupFeed& feed_;
    CampaignPlayers const& players_;
    bool const measured_;
    PlayControl& control_;
    InstanceGate gate_;
    std::atomic<bool> stopped_{false};
    /** @brief Beyond every group. */
    static constexpr std::size_t NoGroup = std::numeric_limits<std::size_t>::max();
    /** @brief The first group that failed; NoGroup when none did. */
    std::atomic<std::size_t> firstFailure_{NoGroup};
    /** @brief Guards what follows. */
    std::mutex mutex_;
    std::condition_variable changed_;
    std::exception_ptr failure_;
    /** @brief The caller's thread found no group left. */
    bool over_ = false;
    /** @brief The other threads that have not finished. */
    std::size_t helpers_;
};

/** @brief Groups known in advance, and their results in the same order. */
class ListedGroups final : public SeedGroupFeed
{
public:
    /** @param groups In increasing order; they outlive this. */
    explicit ListedGroups(std::vector<std::size_t> const& groups) : groups_(groups), results_(groups.size()) {}

    std::size_t Most() const noexcept override { return groups_.size(); }
    std::optional<std::size_t> Take(std::chrono::milliseconds) override
    {
        std::size_t const place = next_.fetch_add(1);
        return place < groups_.size() ? std::optional<std::size_t>(groups_[place]) : std::nullopt;
    }
    bool Ended() const noexcept override { return next_.load() >= groups_.size(); }
    void Give(SeedGroupResult result) override
    {
        // Each group has its place: no thread writes that of another.
        auto const place = std::lower_bound(groups_.begin(), groups_.end(), result.group) - groups_.begin();
        results_[static_cast<std::size_t>(place)] = std::move(result);
    }
    std::vector<SeedGroupResult> Results() && { return std::move(results_); }

private:
    std::vector<std::size_t> const& groups_;
    std::vector<SeedGroupResult> results_;
    std::atomic<std::size_t> next_{0};
};

} // namespace

void PlaySeedGroups(Campaign const& campaign, SeedGroupFeed& feed, CampaignPlayers const& players, std::size_t threads,
    PlayControl& control)
{
    std::size_t const wanted = runtime::CollectionThreads(threads, feed.Most());
    std::unique_ptr<runtime::StepPool> const pool = wanted > 1 && WhyOneThread(campaign, players).empty() ? OpenPool(wanted) : nullptr;
    SharedCampaign shared(campaign, feed, players, pool ? pool->Threads() : 1, threads == 0, control);
    if (pool) pool->Run(&SharedCampaign::PlayOn, &shared);
    else SharedCampaign::PlayOn(&shared, 0);
    shared.RequireDone();
}

std::vector<SeedGroupResult> PlaySeedGroups(Campaign const& campaign, std::vector<std::size_t> const& groups,
    CampaignPlayers const& players, std::size_t threads, PlayControl& control)
{
    if (std::adjacent_find(groups.begin(), groups.end(), std::greater_equal<>()) != groups.end()
        || (!groups.empty() && groups.back() >= campaign.suite.seeds.size()))
        throw std::invalid_argument("the seed groups of a campaign are distinct seeds of the suite, in increasing order");
    ListedGroups feed(groups);
    PlaySeedGroups(campaign, feed, players, threads, control);
    return std::move(feed).Results();
}

bool HoldsItsEpisodes(eval::EvaluationSuite const& suite, SeedGroupResult const& group)
{
    return group.group < suite.seeds.size() && group.episodes.size() == suite.episodesPerSeed
        && std::all_of(group.episodes.begin(), group.episodes.end(), [&](eval::EpisodeResult const& episode) {
               return episode.seed == suite.seeds[group.group] && episode.metrics.size() == suite.metrics.size();
           });
}

CampaignResult AssembleCampaign(eval::EvaluationSuite const& suite, std::vector<SeedGroupResult> groups)
{
    std::sort(groups.begin(), groups.end(),
        [](SeedGroupResult const& left, SeedGroupResult const& right) { return left.group < right.group; });
    auto const fail = [&suite](std::size_t group, std::string const& what) {
        throw std::runtime_error("campaign '" + suite.name + "': the group of seed "
            + (group < suite.seeds.size() ? std::to_string(suite.seeds[group]) : "number " + std::to_string(group + 1))
            + " " + what);
    };
    CampaignResult campaign;
    campaign.report.suite = suite.name;
    campaign.report.episodes.reserve(suite.Episodes());
    for (std::size_t expected = 0; expected < groups.size() || expected < suite.seeds.size(); ++expected)
    {
        if (expected >= groups.size() || groups[expected].group > expected)
            fail(expected, expected < suite.seeds.size() ? "is missing" : "is not of this suite");
        SeedGroupResult& group = groups[expected];
        if (group.group < expected) fail(group.group, "was given twice");
        if (expected >= suite.seeds.size()) fail(expected, "is not of this suite");
        if (!HoldsItsEpisodes(suite, group) || (group.matches.empty() ? !groups.front().matches.empty() : group.matches.size() != group.episodes.size()))
            fail(expected, "does not hold its episodes");
        if (expected == 0)
        {
            if (!group.context) fail(expected, "does not say what the campaign was played with");
            campaign.context = std::move(*group.context);
        }
        for (int const result : group.matches) campaign.matches.Add(result);
        std::move(group.episodes.begin(), group.episodes.end(), std::back_inserter(campaign.report.episodes));
    }
    eval::Summarize(suite, campaign.report);
    return campaign;
}

CampaignResult AssembleCampaign(Campaign const& campaign, std::vector<SeedGroupResult> groups)
{
    CampaignResult result = AssembleCampaign(campaign.suite, std::move(groups));
    if (campaign.curriculum)
        result.report.curriculum = eval::CurriculumStage{campaign.curriculum->index, campaign.curriculum->name};
    return result;
}

CampaignResult PlayCampaign(Campaign const& campaign, CampaignPlayers const& players, std::size_t threads,
    PlayControl& control)
{
    return AssembleCampaign(campaign, PlaySeedGroups(campaign, AllSeedGroups(campaign.suite), players, threads, control));
}

} // namespace ppokit::tools
