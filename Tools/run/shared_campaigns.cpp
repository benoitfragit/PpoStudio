// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#include "shared_campaigns.hpp"

#include "campaign_messages.hpp"
#include "ppokit/artifacts/sha256.hpp"
#include "ppokit/distributed/work_queue.hpp"
#include "ppokit/runtime/step_pool.hpp"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <fstream>
#include <iterator>
#include <mutex>
#include <stdexcept>
#include <system_error>
#include <thread>
#include <utility>

namespace ppokit::tools {
namespace {

using namespace std::chrono_literals;
using distributed::Bytes;
using distributed::scheduling::Packet;
using distributed::scheduling::PacketSize;
using distributed::scheduling::Verdict;
using distributed::scheduling::WorkResults;

/** @brief How often a thread that waits looks whether the campaign still goes on. */
constexpr auto AskEvery = 50ms;
/** @brief The number of this computer among those of a campaign; the programs follow. */
constexpr std::size_t Here = 0;

std::string ReadPolicy(std::filesystem::path const& file, std::string const& digest)
{
    std::ifstream stream(file, std::ios::binary);
    std::string contents{std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>()};
    if (artifacts::Sha256Hex(contents) != digest) throw std::runtime_error("policy changed while opening: " + file.u8string());
    return contents;
}

/** @brief A campaign while it is shared: what its threads have in common. */
class Sharing final
{
public:
    Sharing(Campaign const& campaign, std::vector<CampaignProgram> const& programs, CampaignPlayers const& players,
        std::size_t threads, PlayControl& control, SharedCampaigns::Say const& say)
        : campaign_(campaign), programs_(programs), players_(players), threads_(threads), control_(control), say_(say),
          work_(campaign.suite.seeds.size()), left_(programs.size())
    {
        hereThreads_ = runtime::CollectionThreads(threads, campaign.suite.seeds.size());
        allThreads_ = hereThreads_;
        for (CampaignProgram const& program : programs) allThreads_ += program.threads;
    }

    /** @brief @param order The campaign, encoded. @throws as CampaignHelpers::Play. */
    std::vector<SeedGroupResult> Play(Bytes const& order, std::uint64_t number)
    {
        {
            // Joined however this ends; End lets them go.
            struct Threads final
            {
                explicit Threads(Sharing& owner) : sharing(owner) {}
                ~Threads()
                {
                    sharing.End();
                    for (std::thread& thread : all) thread.join();
                }
                Sharing& sharing;
                std::vector<std::thread> all;
            } threads(*this);
            threads.all.reserve(programs_.size());
            for (std::size_t index = 0; index < programs_.size(); ++index)
            {
                try
                {
                    threads.all.emplace_back([this, &order, number, index] { PlayThere(order, number, index); });
                }
                catch (std::system_error const&)
                {
                    // Without its thread, a computer plays nothing: the others take its part.
                }
            }
            PlayHere();
        }
        PassOn();
        if (!work_.Done()) PlayWhatIsLeft();
        return std::move(work_).InOrder();
    }

    /** @brief Whether the program `index` can no longer be used. */
    bool Left(std::size_t index) const { return left_[index]; }
    std::size_t PlayedElsewhere() const noexcept { return elsewhere_; }

private:
    void End()
    {
        std::lock_guard<std::mutex> const lock(mutex_);
        ending_ = true;
        changed_.notify_all();
    }

    /** @brief Says what the other threads have to say, from the caller's. */
    void PassOn()
    {
        std::deque<std::string> lines;
        {
            std::lock_guard<std::mutex> const lock(mutex_);
            lines.swap(lines_);
        }
        for (std::string const& line : lines)
            if (say_) say_(line);
    }

    /** @brief The part of the caller's thread, and of those it starts. A failure of the game leaves the rest to PlayWhatIsLeft. */
    void PlayHere()
    {
        for (;;)
        {
            PassOn();
            control_.Check();
            std::optional<Packet> packet;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                if (work_.Done()) return;
                packet = work_.Take(Here, PacketSize(work_.Waiting(), hereThreads_, allThreads_));
                // The others play the last ones: they may come back if one of them goes away.
                if (!packet) changed_.wait_for(lock, AskEvery);
            }
            if (!packet) continue;
            std::vector<SeedGroupResult> played;
            try
            {
                played = PlaySeedGroups(campaign_, packet->items, players_, threads_, control_);
            }
            catch (RunStopped const&)
            {
                throw;
            }
            catch (...)
            {
                return;
            }
            Keep(packet->number, std::move(played), false);
        }
    }

    /** @brief Once nobody else plays: the groups nobody finished, in their order, so that the first failure is that of one computer. */
    void PlayWhatIsLeft()
    {
        for (std::size_t computer = 0; computer <= programs_.size(); ++computer) work_.Lose(computer);
        if (std::optional<Packet> const packet = work_.Take(Here, work_.Waiting()))
            Keep(packet->number, PlaySeedGroups(campaign_, packet->items, players_, threads_, control_), false);
    }

    /** @brief Counts each result once. @throws std::runtime_error for one that this packet did not ask. */
    void Keep(std::uint64_t packet, std::vector<SeedGroupResult> played, bool elsewhere)
    {
        std::lock_guard<std::mutex> const lock(mutex_);
        for (SeedGroupResult& result : played)
        {
            std::size_t const group = result.group;
            if (work_.Accept(packet, group, std::move(result)) != Verdict::Accepted)
                throw std::runtime_error("it answered seeds that it was not asked, or twice.");
            if (elsewhere) ++elsewhere_;
        }
        changed_.notify_all();
    }

    /** @brief The part of the program `index`, on a thread of its own. */
    void PlayThere(Bytes const& order, std::uint64_t number, std::size_t index) noexcept
    {
        CampaignProgram const& helper = programs_[index];
        std::string problem;
        /** @brief It has seeds whose results did not come: when the campaign ends without them, it is not asked again. */
        bool busy = false;
        try
        {
            helper.program->Send(order);
            while (std::optional<Packet> const packet = Next(helper, index))
            {
                busy = true;
                helper.program->Send(Encode(CampaignPacket{number, packet->number, packet->items}));
                std::optional<std::vector<SeedGroupResult>> played = Await(*helper.program, number, *packet);
                if (!played) break;
                Keep(packet->number, std::move(*played), true);
                busy = false;
            }
        }
        catch (std::exception const& error)
        {
            problem = error.what();
        }
        std::lock_guard<std::mutex> const lock(mutex_);
        left_[index] = busy || !problem.empty();
        std::size_t const given = work_.Lose(index + 1);
        if (!problem.empty())
        {
            lines_.push_back(helper.computer + " plays no more of this evaluation: " + problem
                + (given == 0 ? "" : " Its " + std::to_string(given) + (given == 1 ? " seed is" : " seeds are") + " played by the others."));
        }
        changed_.notify_all();
    }

    /** @brief The next groups for a program; nothing once all are done, or the campaign ends. */
    std::optional<Packet> Next(CampaignProgram const& helper, std::size_t index)
    {
        std::unique_lock<std::mutex> lock(mutex_);
        for (;;)
        {
            if (ending_ || work_.Done()) return std::nullopt;
            if (auto packet = work_.Take(index + 1, PacketSize(work_.Waiting(), helper.threads, allThreads_))) return packet;
            changed_.wait(lock);
        }
    }

    /** @brief The results of `packet`; nothing when the campaign ends before. @throws std::exception when it cannot play it. */
    std::optional<std::vector<SeedGroupResult>> Await(distributed::RemoteProgram& program, std::uint64_t number, Packet const& packet)
    {
        for (;;)
        {
            std::optional<Bytes> const message = program.Receive(AskEvery);
            if (!message)
            {
                std::lock_guard<std::mutex> const lock(mutex_);
                if (ending_) return std::nullopt;
                continue;
            }
            if (KindOfCampaignMessage(*message) == CampaignMessageKind::Failed)
            {
                FailedPacket const failed = ReadFailedPacket(*message);
                if (failed.campaign == number && failed.number == packet.number) throw std::runtime_error(failed.reason);
                continue; // Of an evaluation that is over.
            }
            PlayedPacket played = ReadPlayedPacket(*message);
            if (played.campaign != number || played.number != packet.number) continue;
            Require(played.groups, packet);
            return std::move(played.groups);
        }
    }

    /** @brief Refuses results that the campaign cannot hold, before any of them counts. */
    void Require(std::vector<SeedGroupResult> const& groups, Packet const& packet) const
    {
        bool const whole = groups.size() == packet.items.size()
            && std::all_of(groups.begin(), groups.end(), [&](SeedGroupResult const& group) {
                   return HoldsItsEpisodes(campaign_.suite, group) && group.matches.size() == (players_.opponent == nullptr ? 0 : group.episodes.size())
                       && group.context.has_value() == (group.group == 0);
               });
        if (!whole) throw std::runtime_error("its results are not those of the seeds it was asked.");
    }

    Campaign const& campaign_;
    std::vector<CampaignProgram> const& programs_;
    CampaignPlayers const& players_;
    std::size_t const threads_;
    std::size_t hereThreads_ = 1;
    std::size_t allThreads_ = 1;
    PlayControl& control_;
    SharedCampaigns::Say const& say_;
    /** @brief Guards what follows. */
    std::mutex mutex_;
    std::condition_variable changed_;
    WorkResults<SeedGroupResult> work_;
    std::vector<bool> left_;
    std::deque<std::string> lines_;
    std::size_t elsewhere_ = 0;
    bool ending_ = false;
};

/** @brief serve-episodes on the computers of `session`. */
std::vector<CampaignProgram> StartPrograms(ComputersSession& session, distributed::ProgressListener const& listener)
{
    std::vector<CampaignProgram> programs;
    for (Helper const& helper : session.Gather(ComputersSession::Patience))
    {
        try
        {
            programs.push_back({helper.Name(), helper.computer->Threads(), helper.computer->Start(helper.project, "serve-episodes", {})});
        }
        catch (distributed::ComputerRefused const& refused)
        {
            listener.Say(helper.Name() + " does not help. " + refused.what());
        }
        catch (distributed::ComputerLost const& lost)
        {
            listener.Say(helper.Name() + " does not help. " + lost.what());
        }
    }
    return programs;
}

} // namespace

SharedCampaigns::SharedCampaigns(std::vector<CampaignProgram> programs, Say say) : programs_(std::move(programs)), say_(std::move(say)) {}

CampaignResult SharedCampaigns::Play(Campaign const& campaign, CampaignFiles const& files, CampaignPlayers const& players,
    std::size_t threads, PlayControl& control)
{
    elsewhere_ = 0;
    if (programs_.empty()) return PlayCampaign(campaign, players, threads, control);
    if (std::string const alone = WhyOneThread(campaign, players); !alone.empty())
    {
        if (say_) say_("This computer alone plays the suite '" + campaign.suite.name + "': " + alone + ".");
        return PlayCampaign(campaign, players, threads, control);
    }
    CampaignOrder order;
    order.number = ++campaigns_;
    order.suite = eval::SuiteToJson(campaign.suite);
    order.policy = ReadPolicy(files.policy, files.policyDigest);
    if (players.opponent != nullptr) order.opponent = ReadPolicy(files.opponent, files.opponentDigest);
    order.trainingState = campaign.trainingState;
    order.weights = campaign.weights;
    order.curriculum = campaign.curriculum;
    Sharing sharing(campaign, programs_, players, threads, control, say_);
    std::vector<SeedGroupResult> played = sharing.Play(Encode(order), order.number);
    elsewhere_ = sharing.PlayedElsewhere();
    std::vector<CampaignProgram> kept;
    for (std::size_t index = 0; index < programs_.size(); ++index)
        if (!sharing.Left(index)) kept.push_back(std::move(programs_[index]));
    programs_ = std::move(kept);
    return AssembleCampaign(campaign, std::move(played));
}

EvaluationComputers::EvaluationComputers(std::filesystem::path const& project, distributed::ProgressListener const& listener)
    : session_(project, listener), campaigns_(StartPrograms(session_, listener), listener.say)
{
}

} // namespace ppokit::tools
