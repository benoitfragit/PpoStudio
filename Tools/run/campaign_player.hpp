// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Tools/run/campaign_player.hpp
 * @brief Plays the campaign of an evaluation suite, on one thread or on several.
 * @details The unit of work is a seed group: one seed of the suite with all its episodes, played
 * on one instance of the environment, and named by its index in the suite. A group gives the same
 * results wherever it is played, so a campaign may be cut:
 *
 * @code
 * std::vector<SeedGroupResult> played = PlaySeedGroups(campaign, AllSeedGroups(suite), players, threads, control);
 * CampaignResult result = AssembleCampaign(suite, std::move(played));   // from here or from elsewhere, in any order
 * @endcode
 *
 * Threads: each one owns its environment, its buffers, its policy and its opponent, and takes the
 * next group nobody has taken. The caller's thread is one of them: it alone calls the observers and
 * the PlayControl, and passes a pause or a stop on to the others between two steps. The results do
 * not depend on the threads, nor does a failure: the groups before the first one that failed are
 * played to their end, and the failure of the first is the one reported, as on one thread.
 *
 * Knows neither the command line, nor Studio, nor the network.
 */
#pragma once

#include "actors.hpp"
#include "campaign.hpp"
#include "opponents.hpp"
#include "play_control.hpp"
#include "run_setup.hpp"
#include "xray_probe.hpp"
#include "ppokit/eval/evaluation.hpp"
#include "ppokit/runtime/competition.hpp"
#include "ppokit/runtime/observers.hpp"
#include "ppokit/view/replay.hpp"
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace ppokit::tools {

/** @brief What a campaign plays: the same for each of its groups, wherever they are played. */
struct Campaign final
{
    /** @brief The project and its libraries; outlives the campaign. */
    RunSetup const& setup;
    /** @brief The suite played; outlives the campaign. */
    eval::EvaluationSuite const& suite;
    /**
     * @brief The training state it is played at (the training run's, e.g. its curriculum level);
     *        nothing: as the environment starts.
     */
    std::optional<std::string> trainingState;
    /** @brief The weight of each reward channel; empty: those of the environment. */
    std::vector<double> weights;
    std::optional<CurriculumEvaluationContext> curriculum;
};

/** @brief What the first environment of a campaign says it is played with, as reports record it. */
struct CampaignContext final
{
    std::string environmentState;
    std::vector<double> rewardWeights;
};

/** @brief The episodes of one seed group. */
struct SeedGroupResult final
{
    /** @brief Index of its seed in the suite. */
    std::size_t group = 0;
    /** @brief EvaluationSuite::episodesPerSeed of them, in the order they were played. */
    std::vector<eval::EpisodeResult> episodes;
    /** @brief Against an opponent, the result of each episode: 1 won, 0 draw, -1 lost. Empty without one. */
    std::vector<int> matches;
    /** @brief Of the first group of the suite only. */
    std::optional<CampaignContext> context;
};

/** @brief A whole campaign. */
struct CampaignResult final
{
    eval::EvaluationReport report;
    CampaignContext context;
    /** @brief Against an opponent, the matches of the campaign. */
    runtime::MatchRecord matches;
};

/** @brief The frames a campaign records; the score covers the whole suite whatever is recorded. */
struct CampaignRecording final
{
    /** @brief The world frames; null: none. */
    view::ReplayWriter* replay = nullptr;
    /** @brief Episodes of the campaign that are recorded, from the first. */
    std::uint64_t episodes = std::numeric_limits<std::uint64_t>::max();
    /** @brief Decision X-ray of the recorded episodes; null: none. It follows the replay: record i is replay frame i. */
    XrayProbe* xray = nullptr;
};

/** @brief The policy of one thread, and the one of the other side when the campaign has an opponent. */
struct CampaignSeat final
{
    std::unique_ptr<Actor> actor;
    std::unique_ptr<Opponent> opponent;
};

/** @brief Who plays a campaign, and who watches it. */
struct CampaignPlayers final
{
    /** @brief The policy of the caller's thread, and its opponent when there is one. */
    Actor& actor;
    /** @brief They watch the episodes of the caller's thread. */
    runtime::ObserverSet& observers;
    Opponent* opponent = nullptr;
    CampaignRecording recording;
    /**
     * @brief Opens the same policies again, for another thread; empty: the caller's thread plays alone.
     * @details Called by the other threads, one at a time. A thread whose policies cannot be opened
     * (no memory left, a file replaced since) leaves its part to those that play.
     */
    std::function<CampaignSeat()> another;
};

/**
 * @brief Plays seed groups one after the other: an environment, its buffers and a policy.
 * @details Prepare creates the environment of a group and Play plays it. They are apart because an
 * environment is created and destroyed while no other one is called (environment_abi.h). In a suite of
 * scope "campaign" the environment of the first group serves the following ones.
 */
class CampaignPlayer final
{
public:
    /** @param campaign What is played; it outlives the player, as do the others. */
    CampaignPlayer(Campaign const& campaign, Actor& actor, Opponent* opponent, runtime::ObserverSet& observers,
        CampaignRecording const& recording);

    /**
     * @brief Creates the environment of `group`, at the training state, the stage and the weights of the campaign.
     * @throws std::logic_error in a suite of scope "campaign", for a group that does not follow the former one.
     */
    void Prepare(std::size_t group);
    /** @brief Plays the group prepared. @throws RunStopped, or the failure of the environment or of a policy. */
    SeedGroupResult Play(PlayControl& control);
    /** @brief Destroys the environment: at a chosen moment, as Prepare creates it. */
    void Leave() noexcept { instance_.reset(); }

private:
    Campaign const& campaign_;
    Actor& actor_;
    Opponent* opponent_;
    runtime::ObserverSet& observers_;
    CampaignRecording recording_;
    StepSignals signals_;
    std::vector<double> metrics_;
    std::unique_ptr<environment::Environment> instance_;
    std::size_t group_ = 0;
    std::optional<CampaignContext> context_;
};

/** @brief The groups of a suite, from the first to the last. */
std::vector<std::size_t> AllSeedGroups(eval::EvaluationSuite const& suite);

/** @brief Why a campaign is played by the caller's thread alone, whatever the threads asked; empty when it need not be. */
std::string WhyOneThread(Campaign const& campaign, CampaignPlayers const& players);

/**
 * @brief The seed groups that threads play, given one at a time to the one that is free, and what becomes of their results.
 * @details Every thread that plays calls it, several at once.
 */
class SeedGroupFeed
{
public:
    virtual ~SeedGroupFeed() = default;
    /** @brief The groups there may be, at most: no more threads are used. */
    virtual std::size_t Most() const noexcept = 0;
    /** @brief The next group; nothing when none came within `patience`: Ended tells whether one may still come. */
    virtual std::optional<std::size_t> Take(std::chrono::milliseconds patience) = 0;
    /** @brief No group will be given any more. */
    virtual bool Ended() const noexcept = 0;
    /** @brief Whether the result of a group being played still counts: asked before each step, and left when it does not. */
    virtual bool Wanted(std::size_t) const noexcept { return true; }
    virtual void Give(SeedGroupResult result) = 0;
};

/**
 * @brief Plays the groups of `feed` until it has ended: a thread that is free takes the next one, whatever the others do.
 * @details The threads and the control are those of the other PlaySeedGroups. Each result is given at once: those given before a
 *        failure stay. After a failure, only groups of lower numbers are still played.
 * @throws RunStopped when `control` stops the campaign; else the failure of the lowest group that failed.
 */
void PlaySeedGroups(Campaign const& campaign, SeedGroupFeed& feed, CampaignPlayers const& players, std::size_t threads,
    PlayControl& control);

/**
 * @brief Plays `groups` of a campaign.
 * @param groups Indices of seeds of the suite, in increasing order.
 * @param threads Threads that play, the caller's included. 0 ("auto"): one per processor, the others joining
 *        once the campaign has lasted long enough for them to pay. Never more than groups, and the caller's alone
 *        when WhyOneThread says so. A thread the system refuses leaves its part to the others.
 * @param control Asked by the caller's thread before each step of its episodes, and until the others have finished.
 * @return One result per group, in the order of `groups`.
 * @throws RunStopped when `control` stops the campaign; else the failure of the first group that failed.
 */
std::vector<SeedGroupResult> PlaySeedGroups(Campaign const& campaign, std::vector<std::size_t> const& groups,
    CampaignPlayers const& players, std::size_t threads, PlayControl& control);

/** @brief Whether `group` holds every episode of its seed, with the metrics of the suite. */
bool HoldsItsEpisodes(eval::EvaluationSuite const& suite, SeedGroupResult const& group);

/**
 * @brief The report of a campaign from the results of its groups, whatever their order.
 * @throws std::runtime_error naming a group that is missing, given twice, unknown to the suite or not whole.
 */
CampaignResult AssembleCampaign(eval::EvaluationSuite const& suite, std::vector<SeedGroupResult> groups);

/** @brief The same for a campaign played at a stage of a curriculum, which its report names. */
CampaignResult AssembleCampaign(Campaign const& campaign, std::vector<SeedGroupResult> groups);

/** @brief Plays a whole campaign: PlaySeedGroups on every group, then AssembleCampaign. */
CampaignResult PlayCampaign(Campaign const& campaign, CampaignPlayers const& players, std::size_t threads,
    PlayControl& control);

} // namespace ppokit::tools
