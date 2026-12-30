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
/** @brief How often the caller's thread asks the PlayControl once its own part is done. */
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

/** @brief A campaign being played by several threads: what they share. */
class SharedCampaign final
{
public:
    SharedCampaign(Campaign const& campaign, std::vector<std::size_t> const& groups, CampaignPlayers const& players,
        std::size_t threads, bool measured, PlayControl& control)
        : campaign_(campaign), groups_(groups), players_(players), measured_(measured), control_(control),
          results_(groups.size()), firstFailure_(groups.size()), helpers_(threads - 1)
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
    std::vector<SeedGroupResult> Take()
    {
        if (stopped_.load()) throw RunStopped{};
        if (failure_) std::rethrow_exception(failure_);
        return std::move(results_);
    }

private:
    /** @brief Leaves a group whose result no longer matters: the campaign stopped, or a former group failed. */
    struct Abandoned {};

    /** @brief What a thread asks before each step: whether its group still matters, and whether to step aside. */
    class ThreadControl final : public PlayControl
    {
    public:
        /** @param caller The caller's thread, the only one that asks the control of the campaign. */
        ThreadControl(SharedCampaign& shared, InstanceGate::Playing& playing, std::size_t position, bool caller)
            : shared_(shared), playing_(playing), position_(position), caller_(caller)
        {
        }
        bool Paused() override
        {
            bool const paused = caller_ && shared_.control_.Paused();
            if (!shared_.Matters(position_)) throw Abandoned{};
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
        std::size_t position_;
        bool caller_;
    };

    bool Matters(std::size_t position) const noexcept
    {
        return !stopped_.load(std::memory_order_relaxed) && position <= firstFailure_.load(std::memory_order_relaxed);
    }

    /** @brief A pause of the campaign: every thread waits between two steps while the caller's waits for its end. */
    void WaitForResume()
    {
        InstanceGate::Change const everyoneWaits(gate_);
        control_.WaitForResume();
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
        // The others may play for long: a pause or a stop must still reach them.
        std::unique_lock<std::mutex> lock(mutex_);
        over_ = true;
        changed_.notify_all();
        while (!changed_.wait_for(lock, AskEvery, [this] { return helpers_ == 0; }))
        {
            lock.unlock();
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

    /** @brief Plays the next group nobody has taken until none is left, one failed or the campaign stopped. */
    void TakeGroups(CampaignPlayer& player, bool caller) noexcept
    {
        bool goOn = true;
        while (goOn)
        {
            std::size_t const position = next_.fetch_add(1);
            // A group after a failure is never reported; one before it was taken before it.
            if (position >= groups_.size() || !Matters(position)) break;
            try
            {
                OpenAlone([&] { player.Prepare(groups_[position]); });
                InstanceGate::Playing playing(gate_);
                ThreadControl control(*this, playing, position, caller);
                results_[position] = player.Play(control);
            }
            catch (Abandoned const&)
            {
                goOn = false;
            }
            catch (RunStopped const&)
            {
                stopped_.store(true);
                goOn = false;
            }
            catch (...)
            {
                Fail(position, std::current_exception());
                goOn = false;
            }
        }
        // Destroyed as it was created, alone.
        InstanceGate::Change const alone(gate_);
        player.Leave();
    }

    /** @brief Keeps the failure of the first group that failed, whatever the order they failed in. */
    void Fail(std::size_t position, std::exception_ptr failure) noexcept
    {
        std::lock_guard<std::mutex> const lock(mutex_);
        if (failure_ && firstFailure_.load() <= position) return;
        failure_ = std::move(failure);
        firstFailure_.store(position);
    }

    Campaign const& campaign_;
    std::vector<std::size_t> const& groups_;
    CampaignPlayers const& players_;
    bool const measured_;
    PlayControl& control_;
    InstanceGate gate_;
    /** @brief The result of each group, written by the thread that played it. */
    std::vector<SeedGroupResult> results_;
    std::atomic<std::size_t> next_{0};
    std::atomic<bool> stopped_{false};
    /** @brief Place of the first group that failed; the number of groups when none did. */
    std::atomic<std::size_t> firstFailure_;
    /** @brief Guards what follows. */
    std::mutex mutex_;
    std::condition_variable changed_;
    std::exception_ptr failure_;
    /** @brief The caller's thread found no group left. */
    bool over_ = false;
    /** @brief The other threads that have not finished. */
    std::size_t helpers_;
};

} // namespace

std::vector<SeedGroupResult> PlaySeedGroups(Campaign const& campaign, std::vector<std::size_t> const& groups,
    CampaignPlayers const& players, std::size_t threads, PlayControl& control)
{
    if (std::adjacent_find(groups.begin(), groups.end(), std::greater_equal<>()) != groups.end()
        || (!groups.empty() && groups.back() >= campaign.suite.seeds.size()))
        throw std::invalid_argument("the seed groups of a campaign are distinct seeds of the suite, in increasing order");
    std::size_t const wanted = runtime::CollectionThreads(threads, groups.size());
    if (wanted > 1 && WhyOneThread(campaign, players).empty())
    {
        if (std::unique_ptr<runtime::StepPool> const pool = OpenPool(wanted))
        {
            SharedCampaign shared(campaign, groups, players, pool->Threads(), threads == 0, control);
            pool->Run(&SharedCampaign::PlayOn, &shared);
            return shared.Take();
        }
    }
    std::vector<SeedGroupResult> results;
    results.reserve(groups.size());
    CampaignPlayer player(campaign, players.actor, players.opponent, players.observers, players.recording);
    for (std::size_t const group : groups)
    {
        control.Check();
        player.Prepare(group);
        results.push_back(player.Play(control));
    }
    return results;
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
