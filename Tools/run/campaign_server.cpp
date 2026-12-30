// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#include "campaign_server.hpp"

#include "actors.hpp"
#include "opponents.hpp"
#include "ppokit/artifacts/sha256.hpp"
#include "ppokit/runtime/observers.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace ppokit::tools {
namespace {

/**
 * @brief How long a packet waits for its answer while something is being played.
 * @details Many short episodes travel in few messages, and the main program always hears soon of this one.
 */
constexpr std::chrono::milliseconds AnswerWithin{50};

/** @brief The groups received, given to the threads that play while others arrive, and their results. */
class ReceivedGroups final : public SeedGroupFeed
{
public:
    explicit ReceivedGroups(std::size_t most) : most_(most) {}

    std::size_t Most() const noexcept override { return most_; }
    std::optional<std::size_t> Take(std::chrono::milliseconds patience) override
    {
        std::unique_lock<std::mutex> lock(mutex_);
        arrived_.wait_for(lock, patience, [this] { return Ended() || !waiting_.empty(); });
        if (Ended() || waiting_.empty()) return std::nullopt;
        std::size_t const group = waiting_.front();
        waiting_.pop_front();
        return group;
    }
    bool Ended() const noexcept override { return closed_.load(std::memory_order_relaxed); }
    bool Wanted(std::size_t) const noexcept override { return !Ended(); }
    void Give(SeedGroupResult result) override
    {
        std::lock_guard<std::mutex> const lock(mutex_);
        finished_.push_back(std::move(result));
        if (--open_ == 0) answer_.notify_all();
    }

    void Add(std::vector<std::size_t> const& groups)
    {
        std::lock_guard<std::mutex> const lock(mutex_);
        waiting_.insert(waiting_.end(), groups.begin(), groups.end());
        open_ += groups.size();
        arrived_.notify_all();
    }
    /** @brief No thread plays any more, for this reason. */
    void Fail(std::string reason)
    {
        std::lock_guard<std::mutex> const lock(mutex_);
        failure_ = std::move(reason);
        answer_.notify_all();
    }
    void Close() noexcept
    {
        std::lock_guard<std::mutex> const lock(mutex_);
        closed_.store(true);
        arrived_.notify_all();
    }
    /** @brief What is finished once nothing is left to play, or after AnswerWithin. @throws std::runtime_error with the reason of Fail. */
    std::vector<SeedGroupResult> Finished()
    {
        std::unique_lock<std::mutex> lock(mutex_);
        answer_.wait_for(lock, AnswerWithin, [this] { return failure_ || open_ == 0; });
        if (failure_) throw std::runtime_error(*failure_);
        return std::exchange(finished_, {});
    }

private:
    std::size_t const most_;
    std::atomic<bool> closed_{false};
    /** @brief Guards what follows. */
    std::mutex mutex_;
    std::condition_variable arrived_;
    std::condition_variable answer_;
    std::deque<std::size_t> waiting_;
    std::vector<SeedGroupResult> finished_;
    /** @brief Groups received and not finished. */
    std::size_t open_ = 0;
    std::optional<std::string> failure_;
};

/** @brief The main program ends the campaign with CampaignOver, or this program: nothing is asked here. */
class NeverStopped final : public PlayControl
{
public:
    bool Paused() override { return false; }
    void WaitForResume() override {}
};

void WritePolicy(std::filesystem::path const& file, std::string const& contents)
{
    std::filesystem::create_directories(file.parent_path());
    std::ofstream stream(file, std::ios::binary);
    stream.write(contents.data(), static_cast<std::streamsize>(contents.size()));
    stream.close();
    if (!stream) throw std::runtime_error("a policy cannot be written to " + file.u8string());
}

} // namespace

/** @brief A campaign received, its policies open, and the threads that play it until this is destroyed. */
struct CampaignServer::Opened final
{
    Opened(RunSetup const& setup, CampaignOrder received, std::size_t threads, std::filesystem::path const& folder)
        : order(std::move(received)), suite(eval::ParseEvaluationSuite(order.suite, "the suite received", setup.task.metrics)),
          policy(folder / "policy.ppokit"), policyDigest(artifacts::Sha256Hex(order.policy)), other(folder / "opponent.ppokit"),
          otherDigest(artifacts::Sha256Hex(order.opponent)),
          observers(setup.task, {}, setup.environment->Info().agentCapacity, 0),
          campaign{setup, suite, order.trainingState, order.weights, order.curriculum},
          groups(suite.seeds.size())
    {
        WritePolicy(policy, order.policy);
        if (!order.opponent.empty()) WritePolicy(other, order.opponent);
        seat = Seat();
        player = std::thread([this, threads] { Play(threads); });
    }
    ~Opened()
    {
        groups.Close();
        player.join();
    }

    CampaignSeat Seat() const
    {
        CampaignSeat opened;
        opened.actor = OpenActor(campaign.setup, policy, policyDigest);
        if (!order.opponent.empty())
        {
            opened.opponent = std::make_unique<Opponent>(*campaign.setup.environment, campaign.setup.network, campaign.setup.project.root);
            opened.opponent->Load(other, otherDigest);
        }
        return opened;
    }

    void Play(std::size_t threads) noexcept
    {
        try
        {
            CampaignPlayers players{*seat.actor, observers, seat.opponent.get()};
            players.another = [this] { return Seat(); };
            NeverStopped control;
            PlaySeedGroups(campaign, groups, players, threads, control);
        }
        catch (std::exception const& error)
        {
            groups.Fail(error.what());
        }
    }

    CampaignOrder order;
    eval::EvaluationSuite suite;
    std::filesystem::path policy;
    std::string policyDigest;
    std::filesystem::path other;
    std::string otherDigest;
    /** @brief Nobody watches the episodes here. */
    runtime::ObserverSet observers;
    Campaign campaign;
    CampaignSeat seat;
    ReceivedGroups groups;
    /** @brief The first of the threads that play. */
    std::thread player;
};

CampaignServer::CampaignServer(RunSetup const& setup, std::size_t threads, std::filesystem::path folder)
    : setup_(setup), threads_(threads), folder_(std::move(folder))
{
}

CampaignServer::~CampaignServer() = default;

std::optional<distributed::Bytes> CampaignServer::Answer(distributed::Bytes const& message)
{
    CampaignMessageKind const kind = KindOfCampaignMessage(message);
    if (kind == CampaignMessageKind::Over)
    {
        if (number_ == ReadCampaignOver(message).campaign) campaign_.reset();
        return std::nullopt;
    }
    if (kind == CampaignMessageKind::Campaign)
    {
        // The former one closes its files before they are replaced.
        campaign_.reset();
        CampaignOrder order = ReadCampaignOrder(message);
        number_ = order.number;
        problem_.clear();
        try
        {
            campaign_ = std::make_unique<Opened>(setup_, std::move(order), threads_, folder_);
        }
        catch (std::exception const& error)
        {
            problem_ = error.what();
        }
        return std::nullopt;
    }
    CampaignPacket const packet = ReadCampaignPacket(message);
    if (number_ != packet.campaign) throw std::runtime_error("seeds of an evaluation that was not sent");
    if (!campaign_) return Encode(FailedPacket{packet.campaign, packet.number, problem_});
    try
    {
        campaign_->groups.Add(packet.groups);
        return Encode(PlayedPacket{packet.campaign, packet.number, campaign_->groups.Finished()});
    }
    catch (std::exception const& error)
    {
        return Encode(FailedPacket{packet.campaign, packet.number, error.what()});
    }
}

int ServeEpisodes(RunSetup const& setup, std::size_t threads, distributed::ProgramMessages& messages)
{
    CampaignServer server(setup, threads, std::filesystem::current_path() / "episodes");
    while (std::optional<distributed::Bytes> const message = messages.Receive())
    {
        if (std::optional<distributed::Bytes> const answer = server.Answer(*message)) messages.Send(*answer);
    }
    return 0;
}

} // namespace ppokit::tools
