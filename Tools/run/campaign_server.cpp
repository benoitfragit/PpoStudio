// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#include "campaign_server.hpp"

#include "actors.hpp"
#include "opponents.hpp"
#include "ppokit/artifacts/sha256.hpp"
#include "ppokit/runtime/observers.hpp"

#include <fstream>
#include <stdexcept>
#include <utility>

namespace ppokit::tools {
namespace {

/** @brief The main program stops this one by ending it: nothing is asked here. */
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

/** @brief A campaign received, with its policies open on this thread. */
struct CampaignServer::Opened final
{
    Opened(RunSetup const& setup, CampaignOrder received, std::filesystem::path const& folder)
        : order(std::move(received)), suite(eval::ParseEvaluationSuite(order.suite, "the suite received", setup.task.metrics)),
          policy(folder / "policy.ppokit"), policyDigest(artifacts::Sha256Hex(order.policy)), other(folder / "opponent.ppokit"),
          otherDigest(artifacts::Sha256Hex(order.opponent)),
          observers(setup.task, {}, setup.environment->Info().agentCapacity, 0),
          campaign{setup, suite, order.trainingState, order.weights, order.curriculum}
    {
        WritePolicy(policy, order.policy);
        if (!order.opponent.empty()) WritePolicy(other, order.opponent);
        seat = Seat();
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

    std::vector<SeedGroupResult> Play(std::vector<std::size_t> const& groups, std::size_t threads)
    {
        CampaignPlayers players{*seat.actor, observers, seat.opponent.get()};
        players.another = [this] { return Seat(); };
        NeverStopped control;
        return PlaySeedGroups(campaign, groups, players, threads, control);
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
};

CampaignServer::CampaignServer(RunSetup const& setup, std::size_t threads, std::filesystem::path folder)
    : setup_(setup), threads_(threads), folder_(std::move(folder))
{
}

CampaignServer::~CampaignServer() = default;

std::optional<distributed::Bytes> CampaignServer::Answer(distributed::Bytes const& message)
{
    if (KindOfCampaignMessage(message) == CampaignMessageKind::Campaign)
    {
        // The former one closes its files before they are replaced.
        campaign_.reset();
        CampaignOrder order = ReadCampaignOrder(message);
        number_ = order.number;
        problem_.clear();
        try
        {
            campaign_ = std::make_unique<Opened>(setup_, std::move(order), folder_);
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
        return Encode(PlayedPacket{packet.campaign, packet.number, campaign_->Play(packet.groups, threads_)});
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
