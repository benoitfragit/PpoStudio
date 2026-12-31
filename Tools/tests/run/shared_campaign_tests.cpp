// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Tools/tests/run/shared_campaign_tests.cpp
 * @brief A campaign shared with programs of other computers: the report of one computer, whatever they answer, late, twice,
 *        damaged or not at all; the failure one computer gives; a stop; and messages that are read whole or refused.
 */
#include "campaign_messages.hpp"
#include "computers_session.hpp"
#include "reach_campaign.hpp"
#include "shared_campaigns.hpp"
#include "ppokit/artifacts/sha256.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <deque>
#include <limits>
#include <mutex>
#include <optional>
#include <thread>
#include <vector>

namespace {

using namespace ppokit;
using namespace ppokit::test;
using distributed::Bytes;

/** @brief Answers packets from results played before, as `answer` says. */
class ScriptedProgram final : public distributed::RemoteProgram
{
public:
    /** @brief The messages sent back for a packet; it throws distributed::ComputerLost as a computer that goes away. */
    using Answer = std::function<std::vector<Bytes>(tools::PlayedPacket)>;

    /** @param all The programs of the campaign, this one included; it outlives them. */
    ScriptedProgram(std::vector<tools::SeedGroupResult> const& results, Answer answer, std::vector<std::shared_ptr<ScriptedProgram>> const& all)
        : results_(results), answer_(std::move(answer)), all_(all)
    {
    }

    /** @brief Whether each program has been asked something: a fast one would else play the part of the others. */
    static bool AllAsked(std::vector<std::shared_ptr<ScriptedProgram>> const& all)
    {
        return std::all_of(all.begin(), all.end(), [](auto const& program) { return program->packets > 0; });
    }

    void Send(Bytes const& message) override
    {
        if (tools::KindOfCampaignMessage(message) == tools::CampaignMessageKind::Campaign)
        {
            order = tools::ReadCampaignOrder(message);
            return;
        }
        if (tools::KindOfCampaignMessage(message) == tools::CampaignMessageKind::Over)
        {
            over = tools::ReadCampaignOver(message).campaign;
            return;
        }
        tools::CampaignPacket const packet = tools::ReadCampaignPacket(message);
        tools::PlayedPacket played{packet.campaign, packet.number, {}};
        for (std::size_t const group : packet.groups) played.groups.push_back(results_.at(group));
        ++packets;
        for (Bytes& bytes : answer_(std::move(played))) answers_.push_back(std::move(bytes));
    }
    std::uint64_t ArrivedBytes() const noexcept override { return 0; }

    std::optional<Bytes> Receive(std::chrono::milliseconds patience) override
    {
        if (answers_.empty() || !AllAsked(all_))
        {
            std::this_thread::sleep_for(std::min(patience, std::chrono::milliseconds(2)));
            return std::nullopt;
        }
        Bytes next = std::move(answers_.front());
        answers_.pop_front();
        return next;
    }

    std::optional<tools::CampaignOrder> order;
    std::atomic<int> packets{0};
    /** @brief The last campaign it was told is over. */
    std::uint64_t over = 0;

private:
    std::vector<tools::SeedGroupResult> const& results_;
    Answer answer_;
    std::vector<std::shared_ptr<ScriptedProgram>> const& all_;
    std::deque<Bytes> answers_;
};

std::vector<Bytes> AnswerWell(tools::PlayedPacket played) { return {Encode(played)}; }

/** @brief A campaign of 40 seeds, its results on one computer, and its policy file. */
struct SharedFixture final
{
    explicit SharedFixture(Fixture& played)
        : fixture(played), suite(MakeSuite(played.setup, 40, 2)), campaign{played.setup, suite, {}, {2.0, 1.0, 0.5}, tools::CurriculumEvaluationContext{"far", "{}", 1}},
          results(tools::PlaySeedGroups(campaign, tools::AllSeedGroups(suite), played.Players(), 1, control)),
          alone(TextOf(tools::AssembleCampaign(campaign, results)))
    {
        files.policy = played.setup.project.root / "policy.ppokit";
        std::ofstream(files.policy, std::ios::binary) << "the bytes of a policy";
        files.policyDigest = artifacts::Sha256OfFile(files.policy);
    }

    /** @brief Programs of two threads that answer so. */
    std::shared_ptr<ScriptedProgram> Add(std::string const& computer, ScriptedProgram::Answer answer)
    {
        auto program = std::make_shared<ScriptedProgram>(results, std::move(answer), asked);
        programs.push_back({computer, 2, program});
        asked.push_back(program);
        return program;
    }

    /** @brief This computer, which starts to play once each program was asked something: it would else be done before them. */
    tools::CampaignPlayers Players()
    {
        tools::CampaignPlayers players = fixture.Players();
        return {here, players.observers, nullptr, {}, players.another};
    }
    void AwaitPrograms()
    {
        auto const end = std::chrono::steady_clock::now() + std::chrono::seconds(20);
        while (!ScriptedProgram::AllAsked(asked) && std::chrono::steady_clock::now() < end)
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }

    /** @brief The report of a campaign shared with the programs added since the last one. */
    std::string Share()
    {
        said.clear();
        tools::SharedCampaigns shared(std::move(programs), [this](std::string const& line) { said += line + "\n"; });
        programs.clear();
        std::string text;
        try
        {
            text = TextOf(shared.Play(campaign, files, Players(), 1, control));
        }
        catch (...)
        {
            asked.clear();
            throw;
        }
        asked.clear();
        left = shared.Programs().size();
        elsewhere = shared.PlayedElsewhere();
        return text;
    }

    Fixture& fixture;
    TestControl control;
    Walker here{[this] { AwaitPrograms(); }};
    std::vector<std::shared_ptr<ScriptedProgram>> asked;
    eval::EvaluationSuite suite;
    tools::Campaign campaign;
    tools::CampaignFiles files;
    std::vector<tools::SeedGroupResult> results;
    std::string alone;
    std::vector<tools::CampaignProgram> programs;
    std::string said;
    std::size_t left = 0;
    std::size_t elsewhere = 0;
};

void OthersChangeNothing(SharedFixture& shared)
{
    auto const first = shared.Add("PC-Salon", AnswerWell);
    auto const second = shared.Add("PC-Bureau", AnswerWell);
    Check(shared.Share() == shared.alone, "two computers give the report of one");
    Check(shared.elsewhere > 0 && first->packets + second->packets > 0 && shared.left == 2 && shared.said.empty(), "they played a part of it: " + shared.said);
    Check(first->order && first->order->policy == "the bytes of a policy" && first->order->opponent.empty() && first->order->weights == shared.campaign.weights
            && first->order->curriculum && first->order->curriculum->name == "far", "the campaign travels whole");
    Check(shared.Share() == shared.alone, "without a program, this computer plays it");
}

void BadAnswersAreRefused(SharedFixture& shared)
{
    auto const damaged = [&](std::string const& what, std::string const& reason, std::function<void(tools::PlayedPacket&)> const& damage) {
        shared.Add("PC-Salon", [damage](tools::PlayedPacket played) {
            damage(played);
            return std::vector<Bytes>{Encode(played)};
        });
        Check(shared.Share() == shared.alone, what + ": the report is right all the same");
        Check(shared.left == 0 && Contains(shared.said, "PC-Salon plays no more of this evaluation: " + reason), what + ": " + shared.said);
    };
    std::string const notThose = "its results are not those";
    damaged("an episode is missing", notThose, [](auto& played) { played.groups.back().episodes.pop_back(); });
    damaged("a metric is missing", notThose, [](auto& played) { played.groups.back().episodes.back().metrics.pop_back(); });
    damaged("matches of nobody", notThose, [](auto& played) { played.groups.back().matches = {1, 1}; });
    damaged("the context of another group", notThose, [](auto& played) { played.groups.back().context.emplace(); });
    damaged("a group that does not exist", notThose, [](auto& played) { played.groups.back().group = 4000; });
    damaged("a group that it was not asked", "it answered seeds", [&](auto& played) { played.groups.push_back(shared.results.back()); });
    damaged("a group given twice", "it answered seeds", [](auto& played) { played.groups.back() = played.groups.front(); });

    shared.Add("PC-Salon", [](tools::PlayedPacket played) {
        Bytes cut = Encode(played);
        cut.pop_back();
        return std::vector<Bytes>{cut};
    });
    Check(shared.Share() == shared.alone && shared.left == 0, "a message cut short: " + shared.said);

    // Results of another campaign, or of another packet, are not taken for those that are awaited.
    shared.Add("PC-Salon", [](tools::PlayedPacket played) {
        tools::PlayedPacket late = played;
        late.campaign += 1;
        tools::PlayedPacket other = played;
        other.number += 1000;
        for (auto* const wrong : {&late, &other}) wrong->groups.front().episodes.front().episodeReturn = 1e9;
        return std::vector<Bytes>{Encode(late), Encode(other), Encode(tools::FailedPacket{late.campaign, late.number, "old"}), Encode(played)};
    });
    Check(shared.Share() == shared.alone && shared.left == 1 && shared.elsewhere > 0, "late results count for nothing: " + shared.said);
    shared.Add("PC-Salon", [](tools::PlayedPacket played) { return std::vector<Bytes>{Encode(played), Encode(played)}; });
    Check(shared.Share() == shared.alone && shared.left == 1, "a result given twice counts once: " + shared.said);
    // The same program plays the rollouts of a training: the end of one that was given up may still come.
    shared.Add("PC-Salon", [](tools::PlayedPacket played) { return std::vector<Bytes>{Bytes(64, 'x'), Encode(played)}; });
    Check(shared.Share() == shared.alone && shared.left == 1 && shared.elsewhere > 0 && shared.said.empty(), "what is not of an evaluation is left aside: " + shared.said);
    // Some groups never come: they are played here as well, in the end.
    auto const slow = shared.Add("PC-Salon", [](tools::PlayedPacket played) {
        if (!played.groups.empty()) played.groups.pop_back();
        return std::vector<Bytes>{Encode(played)};
    });
    Check(shared.Share() == shared.alone && shared.left == 1 && shared.elsewhere > 0 && shared.said.empty(), "nobody waits for a slow computer: " + shared.said);
    Check(slow->over == slow->order->number, "it is told that the rest is of no use");
}

void AReasonEndsItsSentence()
{
    Check(tools::ReasonOf("PC-1", "PC-1: it is gone") == "it is gone." && tools::ReasonOf("PC-1", "PC-10: it is gone.") == "PC-10: it is gone.",
        "the name is not said again, nor the full stop");
    Check(tools::ReasonOf("PC-1", "PC-1: it ended. Its last lines:\nno disk\n") == "it ended. Its last lines:\nno disk." && tools::ReasonOf("PC-1", "").empty(),
        "with the last lines of its program");
}

void LostComputersChangeNothing(SharedFixture& shared)
{
    auto const lose = [](tools::PlayedPacket const&) -> std::vector<Bytes> { throw distributed::ComputerLost("PC-Salon was unplugged."); };
    shared.Add("PC-Salon", lose);
    shared.Add("PC-Bureau", AnswerWell);
    Check(shared.Share() == shared.alone, "a computer lost at once changes nothing");
    Check(shared.left == 1 && Contains(shared.said, "was unplugged.") && Contains(shared.said, "played by the others"), "it is said: " + shared.said);
    shared.Add("PC-Salon", [](tools::PlayedPacket const&) -> std::vector<Bytes> { throw distributed::ComputerLost("PC-Salon: the connection is closed"); });
    Check(shared.Share() == shared.alone && Contains(shared.said, "PC-Salon plays no more of this evaluation: the connection is closed. Its "), "in a sentence that names it once: " + shared.said);
    auto turns = std::make_shared<int>(0);
    shared.Add("PC-Salon", [turns, lose](tools::PlayedPacket played) { return ++*turns < 3 ? AnswerWell(std::move(played)) : lose(played); });
    Check(shared.Share() == shared.alone && shared.elsewhere > 0, "a computer lost later changes nothing");
    shared.Add("PC-Salon", lose);
    shared.Add("PC-Bureau", lose);
    Check(shared.Share() == shared.alone && shared.left == 0 && shared.elsewhere == 0, "this computer ends alone");
    shared.Add("PC-Salon", [](tools::PlayedPacket const& played) { return std::vector<Bytes>{Encode(tools::FailedPacket{played.campaign, played.number, "no Python there"})}; });
    Check(shared.Share() == shared.alone && Contains(shared.said, "no Python there"), "what a computer cannot play is played here: " + shared.said);
    shared.Add("PC-Salon", [](tools::PlayedPacket const& played) { return std::vector<Bytes>{Encode(tools::FailedPacket{played.campaign, played.number, "\x1b[2Jno room"})}; });
    Check(shared.Share() == shared.alone && Contains(shared.said, "?[2Jno room"), "what it says commands no terminal: " + shared.said);
}

/** @brief The game fails at a seed: the message is the one of a computer alone, whoever met it first. */
void AFailureIsThatOfOneComputer(SharedFixture& shared)
{
    fs::path const failing = shared.fixture.setup.project.root / "fail-seeds.fixture";
    std::ofstream(failing) << "103 7\n120 1\n135 1\n";
    std::string const alone = FailureOf([&] { (void)tools::PlayCampaign(shared.campaign, shared.fixture.Players(), 1, shared.control); });
    for (int run = 0; run < 10; ++run)
    {
        for (char const* const name : {"PC-Salon", "PC-Bureau"})
            shared.Add(name, [](tools::PlayedPacket played) {
                std::string reason;
                for (tools::SeedGroupResult const& group : played.groups)
                    if (group.group == 2 || group.group == 19 || group.group == 34) reason = "seed " + std::to_string(101 + group.group) + " fails";
                return std::vector<Bytes>{reason.empty() ? Encode(played) : Encode(tools::FailedPacket{played.campaign, played.number, reason})};
            });
        std::string const failure = FailureOf([&] { (void)shared.Share(); });
        Check(failure == alone && Contains(failure, "seed 103"), "the first failure is reported: " + failure);
    }
    fs::remove(failing);
}

void AStopEndsIt(SharedFixture& shared)
{
    // Its answer never comes, and this computer takes its time.
    shared.Add("PC-Salon", [](tools::PlayedPacket const&) { return std::vector<Bytes>{}; });
    auto const start = std::chrono::steady_clock::now();
    TestControl control([start] { return std::chrono::steady_clock::now() - start > std::chrono::milliseconds(300); });
    tools::SharedCampaigns campaigns(std::move(shared.programs), {});
    shared.programs.clear();
    Walker slow([] { std::this_thread::sleep_for(std::chrono::milliseconds(5)); });
    tools::CampaignPlayers const players = shared.Players();
    bool stopped = false;
    try
    {
        (void)campaigns.Play(shared.campaign, shared.files, {slow, players.observers, nullptr, {}, players.another}, 1, control);
    }
    catch (tools::RunStopped const&)
    {
        stopped = true;
    }
    Check(stopped && std::chrono::steady_clock::now() - start < std::chrono::seconds(5), "a stop is heard while another computer plays");
    shared.asked.clear();
}

/** @brief Every prefix of `message` is refused, and so is one byte more. */
template<typename Read>
void CheckBounds(std::string const& what, Bytes const& message, Read const& read)
{
    for (std::size_t size = 0; size < message.size(); ++size)
        if (FailureOf([&] { (void)read(Bytes(message.begin(), message.begin() + static_cast<std::ptrdiff_t>(size))); }).empty())
            Check(false, what + " cut at " + std::to_string(size) + " bytes is read");
    Bytes longer = message;
    longer.push_back(0);
    Check(!FailureOf([&] { (void)read(longer); }).empty(), what + " with a byte more is refused");
    Bytes other = message;
    other[4] = 9;
    Check(Contains(FailureOf([&] { (void)read(other); }), "same PPOStudio"), what + " of another version is refused");
}

void MessagesTravelExactly()
{
    tools::SeedGroupResult group;
    group.group = 0;
    std::uint64_t const bits = 0x7FF8000000001234ULL;
    double odd = 0.0;
    std::memcpy(&odd, &bits, sizeof odd);
    group.episodes.push_back({4294967295U, 0.1 + 0.2, 17, true, {odd, -0.0, std::numeric_limits<double>::infinity(), 5e-324}});
    group.matches = {-1, 0, 1};
    group.context = tools::CampaignContext{std::string("a\0b", 3), {1.0 / 3.0}};
    Bytes const message = Encode(tools::PlayedPacket{7, 8, {group}});
    tools::PlayedPacket const read = tools::ReadPlayedPacket(message);
    Check(Encode(read) == message && read.groups.at(0).matches == group.matches
            && std::memcmp(read.groups[0].episodes.at(0).metrics.data(), group.episodes[0].metrics.data(), 4 * sizeof(double)) == 0
            && read.groups[0].context->environmentState.size() == 3, "every bit of a result travels");
    group.context->environmentState = "\xff";
    Check(!FailureOf([&] { (void)tools::ReadPlayedPacket(Encode(tools::PlayedPacket{7, 8, {group}})); }).empty(), "a state that no report can hold is refused");
    CheckBounds("a result", message, tools::ReadPlayedPacket);
    CheckBounds("a packet", Encode(tools::CampaignPacket{1, 2, {3, 5}}), tools::ReadCampaignPacket);
    CheckBounds("an end", Encode(tools::CampaignOver{1}), tools::ReadCampaignOver);
    CheckBounds("a failure", Encode(tools::FailedPacket{1, 2, "why"}), tools::ReadFailedPacket);

    tools::CampaignOrder order;
    order.suite = "{}";
    order.policy = "policy";
    order.opponent = "opponent";
    order.trainingState = "";
    order.weights = {0.1};
    order.curriculum = tools::CurriculumEvaluationContext{"far", "payload", 3};
    Bytes sent = Encode(order);
    Check(Encode(tools::ReadCampaignOrder(sent)) == sent && tools::ReadCampaignOrder(sent).trainingState, "an empty training state is not none");
    CheckBounds("a campaign", sent, tools::ReadCampaignOrder);
    auto const at = std::search(sent.begin(), sent.end(), order.policy.begin(), order.policy.end());
    *at ^= 1U;
    Check(Contains(FailureOf([&] { (void)tools::ReadCampaignOrder(sent); }), "damaged"), "a policy that changed on the way is refused");
    Check(!tools::IsCampaignMessage({}) && !tools::IsCampaignMessage({'P', 'P', 'E'}) && tools::IsCampaignMessage(sent), "these messages are told from others");
}

} // namespace

int main()
{
    fs::path const root = fs::temp_directory_path() / "ppokit_shared_campaign_tests";
    std::error_code ignored;
    fs::remove_all(root, ignored);
    try
    {
        MessagesTravelExactly();
        AReasonEndsItsSentence();
        Fixture fixture(MakeSetup(root / "reach", PPOKIT_REACH_ENVIRONMENT, PPOKIT_SHARED_GRAPH_NETWORK));
        SharedFixture shared(fixture);
        OthersChangeNothing(shared);
        BadAnswersAreRefused(shared);
        LostComputersChangeNothing(shared);
        AFailureIsThatOfOneComputer(shared);
        AStopEndsIt(shared);
    }
    catch (std::exception const& failure)
    {
        std::cerr << "FAILED: " << failure.what() << '\n';
        ++failures;
    }
    fs::remove_all(root, ignored);
    if (failures == 0) std::cout << "shared campaign tests passed\n";
    return failures == 0 ? 0 : 1;
}
