// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#include "shared_campaigns.hpp"

#include "campaign_messages.hpp"
#include "ppokit/artifacts/sha256.hpp"
#include "ppokit/distributed/work_queue.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <fstream>
#include <iterator>
#include <map>
#include <mutex>
#include <set>
#include <stdexcept>
#include <system_error>
#include <thread>
#include <utility>

namespace ppokit::tools {
namespace {

using namespace std::chrono_literals;
using distributed::Bytes;
using distributed::scheduling::Packet;
using distributed::scheduling::Verdict;
using distributed::scheduling::WorkAhead;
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

/**
 * @brief A campaign while it is shared: what its threads have in common.
 * @details It gives the groups to the threads of this computer one at a time, as they are free, and keeps each other computer a
 * little ahead of its own (WorkAhead). Once none waits, a computer with a free thread also plays what another one has not finished:
 * the results are the same, and the first one counts.
 */
class Sharing final : private SeedGroupFeed
{
public:
    Sharing(Campaign const& campaign, std::vector<CampaignProgram> const& programs, CampaignPlayers const& players,
        std::size_t threads, PlayControl& control, SharedCampaigns::Say const& say)
        : campaign_(campaign), programs_(programs), players_(players), threads_(threads), control_(control), say_(say),
          has_(campaign.suite.seeds.size()), work_(campaign.suite.seeds.size()), given_(programs.size() + 1), left_(programs.size())
    {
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
            toSay_.store(false);
        }
        for (std::string const& line : lines)
            if (say_) say_(line);
    }

    /** @brief The control of the caller, whose thread also says what the others have to say. */
    class SayingControl final : public PlayControl
    {
    public:
        explicit SayingControl(Sharing& sharing) : sharing_(sharing) {}
        bool Paused() override
        {
            if (sharing_.toSay_.load(std::memory_order_relaxed)) sharing_.PassOn();
            return sharing_.control_.Paused();
        }
        void WaitForResume() override { sharing_.control_.WaitForResume(); }

    private:
        Sharing& sharing_;
    };

    /** @brief The part of the caller's thread, and of those it starts. A failure of the game leaves the rest to PlayWhatIsLeft. */
    void PlayHere()
    {
        SayingControl control(*this);
        try
        {
            PlaySeedGroups(campaign_, *this, players_, threads_, control);
        }
        catch (RunStopped const&)
        {
            throw;
        }
        catch (...)
        {
            // Not always the failure that one computer alone would have met.
        }
    }

    // The feed of the threads of this computer.
    std::size_t Most() const noexcept override { return has_.size(); }
    std::optional<std::size_t> Take(std::chrono::milliseconds patience) override
    {
        std::unique_lock<std::mutex> lock(mutex_);
        std::vector<std::size_t> group = GiveTo(Here, 1, 1);
        if (group.empty() && !work_.Done())
        {
            changed_.wait_for(lock, patience);
            group = GiveTo(Here, 1, 1);
        }
        return group.empty() ? std::nullopt : std::optional<std::size_t>(group.front());
    }
    bool Ended() const noexcept override { return done_.load(std::memory_order_relaxed); }
    bool Wanted(std::size_t group) const noexcept override { return !has_[group].load(std::memory_order_relaxed); }
    void Give(SeedGroupResult result) override
    {
        std::vector<SeedGroupResult> played;
        played.push_back(std::move(result));
        Keep(Here, std::move(played));
    }

    /** @brief Once nobody else plays: the groups nobody finished, in their order, so that the first failure is that of one computer. */
    void PlayWhatIsLeft()
    {
        std::vector<std::size_t> groups;
        {
            std::lock_guard<std::mutex> const lock(mutex_);
            for (std::size_t computer = 0; computer <= programs_.size(); ++computer) Lose(computer);
            groups = GiveTo(Here, work_.Waiting(), 0);
        }
        Keep(Here, PlaySeedGroups(campaign_, groups, players_, threads_, control_));
    }

    /**
     * @brief Under the lock: groups for a computer, in increasing order.
     * @param most Those that wait, at most.
     * @param free When none waits, its threads that have nothing to play: as many groups that others have not finished.
     */
    std::vector<std::size_t> GiveTo(std::size_t computer, std::size_t most, std::size_t free)
    {
        std::vector<std::size_t> groups;
        auto const add = [&](std::optional<Packet> const& packet) {
            if (!packet) return false;
            for (std::size_t const group : packet->items) given_[computer][group] = packet->number;
            groups.insert(groups.end(), packet->items.begin(), packet->items.end());
            return true;
        };
        if (work_.Waiting() != 0)
        {
            if (most != 0) add(work_.Take(computer, most));
            return groups;
        }
        while (groups.size() < free && add(work_.TakeAgain(computer))) {}
        std::sort(groups.begin(), groups.end());
        return groups;
    }

    /** @brief Under the lock: what `computer` had not finished is for the others. @return How many groups. */
    std::size_t Lose(std::size_t computer)
    {
        given_[computer].clear();
        return work_.Lose(computer);
    }

    /** @brief Keeps the results that nobody gave before. @throws std::runtime_error, and keeps none, when one was not asked of `computer`. */
    void Keep(std::size_t computer, std::vector<SeedGroupResult> played)
    {
        std::lock_guard<std::mutex> const lock(mutex_);
        std::map<std::size_t, std::uint64_t>& given = given_[computer];
        std::set<std::size_t> groups;
        for (SeedGroupResult const& result : played)
            if (given.count(result.group) == 0 || !groups.insert(result.group).second)
                throw std::runtime_error("it answered seeds that it was not asked, or twice.");
        for (SeedGroupResult& result : played)
        {
            std::size_t const group = result.group;
            auto const packet = given.find(group);
            if (work_.Accept(packet->second, group, std::move(result)) == Verdict::Accepted && computer != Here) ++elsewhere_;
            given.erase(packet);
            has_[group].store(true, std::memory_order_relaxed);
        }
        // Whoever waits does so for the end, or for a group: finished results bring none.
        if (!work_.Done()) return;
        done_.store(true);
        changed_.notify_all();
    }

    /** @brief The part of the program `index`, on a thread of its own. */
    void PlayThere(Bytes const& order, std::uint64_t number, std::size_t index) noexcept
    {
        CampaignProgram const& helper = programs_[index];
        std::string problem;
        try
        {
            helper.program->Send(order);
            WorkAhead ahead(helper.threads);
            CampaignPacket packet{number, 0, {}};
            while (Next(index, ahead, packet.groups))
            {
                ++packet.number;
                helper.program->Send(Encode(packet));
                std::optional<std::vector<SeedGroupResult>> played = Await(*helper.program, packet);
                if (!played) break;
                std::size_t const finished = played->size();
                Keep(index + 1, std::move(*played));
                ahead.Answered(finished, Held(index));
            }
        }
        catch (std::exception const& error)
        {
            problem = error.what();
        }
        try
        {
            // Whatever happened: this program may have other work. Its last answer may still come, with the number of this campaign.
            helper.program->Send(Encode(CampaignOver{number}));
        }
        catch (std::exception const& error)
        {
            if (problem.empty()) problem = error.what();
        }
        std::lock_guard<std::mutex> const lock(mutex_);
        left_[index] = !problem.empty();
        std::size_t const given = Lose(index + 1);
        if (!problem.empty())
        {
            lines_.push_back(helper.computer + " plays no more of this evaluation: " + ReasonOf(helper.computer, problem)
                + (given == 0 ? "" : " Its " + std::to_string(given) + (given == 1 ? " seed is" : " seeds are") + " played by the others."));
            toSay_.store(true);
        }
        changed_.notify_all();
    }

    /** @brief The groups that the program `index` has not finished. */
    std::size_t Held(std::size_t index)
    {
        std::lock_guard<std::mutex> const lock(mutex_);
        return given_[index + 1].size();
    }

    /**
     * @brief The next groups for the program `index`; none when it only has to say what it has finished.
     * @return False once all are done, or the campaign ends.
     */
    bool Next(std::size_t index, WorkAhead const& ahead, std::vector<std::size_t>& groups)
    {
        std::unique_lock<std::mutex> lock(mutex_);
        for (;;)
        {
            if (ending_ || work_.Done()) return false;
            std::size_t const held = given_[index + 1].size();
            std::size_t const threads = programs_[index].threads;
            groups = GiveTo(index + 1, ahead.Wanted(held), threads > held ? threads - held : 0);
            if (held != 0 || !groups.empty()) return true;
            changed_.wait(lock);
        }
    }

    /** @brief The results that answer `packet`; nothing once the campaign has no use for them. @throws std::exception when it cannot play. */
    std::optional<std::vector<SeedGroupResult>> Await(distributed::RemoteProgram& program, CampaignPacket const& packet)
    {
        for (;;)
        {
            std::optional<Bytes> const message = program.Receive(AskEvery);
            if (!message)
            {
                std::lock_guard<std::mutex> const lock(mutex_);
                if (ending_ || work_.Done()) return std::nullopt;
                continue;
            }
            if (!IsCampaignMessage(*message)) continue; // Of a rollout that was given up.
            if (KindOfCampaignMessage(*message) == CampaignMessageKind::Failed)
            {
                FailedPacket const failed = ReadFailedPacket(*message);
                if (failed.campaign == packet.campaign && failed.number == packet.number) throw std::runtime_error(distributed::ShownText(failed.reason));
                continue; // Of an evaluation that is over.
            }
            PlayedPacket played = ReadPlayedPacket(*message);
            if (played.campaign != packet.campaign || played.number != packet.number) continue;
            Require(played.groups);
            return std::move(played.groups);
        }
    }

    /** @brief Refuses results that the campaign cannot hold, before any of them counts. */
    void Require(std::vector<SeedGroupResult> const& groups) const
    {
        bool const whole = std::all_of(groups.begin(), groups.end(), [&](SeedGroupResult const& group) {
            return HoldsItsEpisodes(campaign_.suite, group) && group.matches.size() == (players_.opponent == nullptr ? 0 : group.episodes.size())
                && group.context.has_value() == (group.group == 0);
        });
        if (!whole) throw std::runtime_error("its results are not those of the seeds it was asked.");
    }

    Campaign const& campaign_;
    std::vector<CampaignProgram> const& programs_;
    CampaignPlayers const& players_;
    std::size_t const threads_;
    PlayControl& control_;
    SharedCampaigns::Say const& say_;
    /** @brief For each group, whether its result is there; read without the lock at each step of an episode. */
    std::vector<std::atomic<bool>> has_;
    std::atomic<bool> done_{false};
    /** @brief `lines_` is not empty. */
    std::atomic<bool> toSay_{false};
    /** @brief Guards what follows. */
    std::mutex mutex_;
    std::condition_variable changed_;
    WorkResults<SeedGroupResult> work_;
    /** @brief For each computer, the groups it has not finished and the number they were given under. */
    std::vector<std::map<std::size_t, std::uint64_t>> given_;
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
            listener.Say(helper.Name() + " does not help: " + ReasonOf(helper.Name(), refused.what()));
        }
        catch (distributed::ComputerLost const& lost)
        {
            listener.Say(helper.Name() + " does not help: " + ReasonOf(helper.Name(), lost.what()));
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
    if (std::string const alone = WhyOneThread(campaign, players); !alone.empty())
    {
        if (say_) say_("This computer alone plays the suite '" + campaign.suite.name + "': " + alone + ".");
        return PlayCampaign(campaign, players, threads, control);
    }
    if (programs_.empty()) return PlayCampaign(campaign, players, threads, control);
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

EvaluationComputers::EvaluationComputers(std::filesystem::path project, distributed::ProgressListener listener)
    : project_(std::move(project)), listener_(std::move(listener)), campaigns_({}, listener_.say)
{
}

CampaignResult EvaluationComputers::Play(Campaign const& campaign, CampaignFiles const& files, CampaignPlayers const& players,
    std::size_t threads, PlayControl& control)
{
    if (!session_ && WhyOneThread(campaign, players).empty())
    {
        session_ = std::make_unique<ComputersSession>(project_, listener_);
        campaigns_ = SharedCampaigns(StartPrograms(*session_, listener_), listener_.say);
    }
    return campaigns_.Play(campaign, files, players, threads, control);
}

} // namespace ppokit::tools
