// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Tools/tests/run/collection_player_tests.cpp
 * @brief A span of environments played by the program of another computer: what it answers late is dropped, and an answer that is
 *        damaged, of others, or that never comes means that the computer is lost. The training itself: tests/collection.py.
 */
#include "collection_computers.hpp"
#include "collection_messages.hpp"
#include "reach_campaign.hpp"
#include "ppokit/component/library.hpp"

#include <chrono>
#include <deque>
#include <limits>
#include <thread>

namespace {

using namespace ppokit;
using namespace ppokit::test;
using distributed::Bytes;
using tools::CollectionMessageKind;

constexpr std::chrono::milliseconds Silence{300};

/** @brief Gives, for each order, the messages that `answer` makes. */
class ScriptedPlayer final : public distributed::RemoteProgram
{
public:
    using Answer = std::function<std::vector<Bytes>(tools::CollectionMessageHead, Bytes const&)>;

    explicit ScriptedPlayer(Answer answer) : answer_(std::move(answer)) {}

    void Send(Bytes const& message) override
    {
        for (Bytes& bytes : answer_(tools::HeadOf(message), message)) answers_.push_back(std::move(bytes));
    }

    std::optional<Bytes> Receive(std::chrono::milliseconds) override
    {
        if (answers_.empty() || std::chrono::steady_clock::now() < whole_)
        {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            if (!answers_.empty()) ++arrived_;
            return std::nullopt;
        }
        Bytes message = std::move(answers_.front());
        answers_.pop_front();
        // Nothing at all: the program ended.
        if (message.empty()) throw distributed::ComputerLost("PC-2: the program ended");
        return message;
    }

    /** @brief What comes takes `time` from now: its bytes arrive one after the other. */
    void ArriveIn(std::chrono::milliseconds time) { whole_ = std::chrono::steady_clock::now() + time; }
    std::uint64_t ArrivedBytes() const noexcept override { return arrived_; }

private:
    Answer answer_;
    std::deque<Bytes> answers_;
    std::chrono::steady_clock::time_point whole_{};
    std::uint64_t arrived_ = 0;
};

/** @brief A rollout in which nobody ends an episode and every reward is 0.5. */
tools::CollectedSpan Played(tools::EnvironmentSpan span, tools::LogShape const& shape)
{
    tools::CollectedSpan collected{"segment " + std::to_string(span.first), tools::CollectionLog(span, shape)};
    std::fill(collected.log.acted.begin(), collected.log.acted.end(), std::uint8_t{1});
    std::fill(collected.log.rewards.begin(), collected.log.rewards.end(), 0.5);
    collected.log.states.assign(span.count, "state");
    return collected;
}

struct Game final
{
    explicit Game(tools::RunSetup made) : setup(std::move(made))
    {
        setup.environments = 4;
        setup.rolloutSteps = 16;
        shape = tools::ShapeOf(setup);
        start.span = {4, 4};
        start.states.assign(4, std::nullopt);
        order.snapshots = {"one", "two", "three", "four"};
    }

    tools::CollectionState State(std::size_t environments = 4) const
    {
        return {std::vector<double>(shape.channels, 1.0), std::vector<std::string>(environments, "start")};
    }

    /** @brief A program that answers everything well, except that `rollouts` answers Collect. */
    ScriptedPlayer::Answer Well(ScriptedPlayer::Answer rollouts) const
    {
        return [this, rollouts](tools::CollectionMessageHead head, Bytes const& message) -> std::vector<Bytes> {
            if (head.kind == CollectionMessageKind::Collect) return rollouts(head, message);
            return {tools::Encode(head.number, State())};
        };
    }

    std::vector<Bytes> Rollouts(std::uint64_t number) const
    {
        std::vector<Bytes> answers{tools::EncodeWorking(number)};
        for (tools::EnvironmentSpan const span : tools::SpansOf(start.span, 2)) answers.push_back(tools::Encode(number, Played(span, shape)));
        return answers;
    }

    /** @brief How a player on two threads loses the computer that answers so. */
    std::string LossWith(ScriptedPlayer::Answer answer) const
    {
        tools::RemotePlayer player(setup, std::make_shared<ScriptedPlayer>(std::move(answer)), 2, {}, Silence);
        try
        {
            player.Prepare(start);
            player.Collect(order, nobodyStops);
        }
        catch (tools::PlayerLost const& lost)
        {
            return lost.what();
        }
        return {};
    }

    tools::RunSetup setup;
    tools::LogShape shape;
    tools::CollectionStart start;
    tools::CollectionOrder order;
    std::atomic<bool> nobodyStops{false};
};

void PlaysASpan(Game const& game)
{
    tools::RemotePlayer player(game.setup, std::make_shared<ScriptedPlayer>(game.Well(
        [&](tools::CollectionMessageHead head, Bytes const&) { return game.Rollouts(head.number); })), 2, {}, Silence);
    Check(player.Prepare(game.start).states == game.State().states, "the environments are ready there");
    Check(player.Threads() == 2 && player.Spans().size() == 4 && player.Spans()[1].first == 5, "two spans for each of its threads");
    auto const parts = player.Collect(game.order, game.nobodyStops);
    Check(parts.size() == 4 && parts[0].segment == "segment 4" && parts[3].segment == "segment 7", "every span comes back, in order");
    Check(parts[1].log.rewards == Played({5, 1}, game.shape).log.rewards, "and what they hold");
}

void CutsASpan()
{
    auto const sizes = [](std::size_t environments, std::size_t threads) {
        std::vector<std::size_t> counts;
        std::size_t next = 3;
        for (tools::EnvironmentSpan const span : tools::SpansOf({3, environments}, threads))
        {
            Check(span.first == next, "the spans follow each other");
            next += span.count;
            counts.push_back(span.count);
        }
        Check(next == 3 + environments, "and hold every environment");
        return counts;
    };
    Check(sizes(7, 1) == std::vector<std::size_t>{7}, "one thread plays them all together");
    Check(sizes(7, 2) == std::vector<std::size_t>{2, 2, 2, 1}, "two threads have something to share");
    Check(sizes(2, 4) == std::vector<std::size_t>{1, 1} && sizes(0, 4).empty(), "never more spans than environments");
}

/** @brief A block of a component runs in the networks of every span: it says itself whether two threads may do so. */
void KeepsUnsafeBlocksToOneThread(tools::RunSetup setup)
{
    Check(tools::PlayingThreads(setup, 4) == 4, "the blocks of PPOKit run on several threads");
    schema::BlockSpec block;
    block.name = "radar";
    block.type = schema::BlockType::Component;
    component::Manifest manifest;
    manifest.capabilities.threadSafe = true;
    block.component.manifest = &manifest;
    for (schema::BlockNetworkSpec* const network : {&setup.graphs.actor, &setup.graphs.critic})
    {
        network->blocks.push_back(block);
        Check(tools::PlayingThreads(setup, 4) == 4, "a component that is thread safe too");
        manifest.capabilities.threadSafe = false;
        Check(tools::PlayingThreads(setup, 4) == 1, "one that does not say so keeps the environments on one thread");
        manifest.capabilities.threadSafe = true;
        network->blocks.pop_back();
    }
}

void DropsWhatIsLate(Game const& game)
{
    std::vector<Bytes> late;
    std::atomic<bool> abandoned{false};
    tools::RemotePlayer player(game.setup, std::make_shared<ScriptedPlayer>(
        [&](tools::CollectionMessageHead head, Bytes const&) -> std::vector<Bytes> {
            if (head.kind == CollectionMessageKind::Collect && late.empty())
            {
                late = game.Rollouts(head.number);
                abandoned = true;
                return {};
            }
            if (head.kind == CollectionMessageKind::Collect) return game.Rollouts(head.number);
            // The rollout given up, and the failure of another one, arrive before the answer.
            std::vector<Bytes> answers = late;
            answers.push_back(tools::EncodeFailed(head.number - 1, "it was interrupted"));
            answers.push_back(tools::Encode(head.number, game.State()));
            return answers;
        }), 2, {}, Silence);
    player.Prepare(game.start);
    Check(player.Collect(game.order, abandoned).empty() && !late.empty(), "a collection that is given up gives nothing");
    Check(player.Prepare(game.start).states.size() == 4, "what comes late for it is dropped");
    Check(player.Collect(game.order, game.nobodyStops).size() == 4, "and the next one is played");
}

/** @brief A message that takes longer than the silence allowed: its bytes keep coming. */
void WaitsForASlowNetwork(Game const& game)
{
    auto const program = std::make_shared<ScriptedPlayer>(game.Well([&](tools::CollectionMessageHead head, Bytes const&) { return game.Rollouts(head.number); }));
    tools::RemotePlayer player(game.setup, program, 2, {}, Silence);
    player.Prepare(game.start);
    program->ArriveIn(3 * Silence);
    std::size_t played = 0;
    std::string const lost = FailureOf([&] { played = player.Collect(game.order, game.nobodyStops).size(); });
    Check(played == 4, "a slow network is not a program that hangs: " + lost);
}

/** @brief A game may take minutes to load there: a stop does not wait for it, but it leaves out nobody who answers. */
void HearsAStop(Game const& game)
{
    auto const stops = [] { return true; };
    auto const program = std::make_shared<ScriptedPlayer>(game.Well([&](tools::CollectionMessageHead head, Bytes const&) { return game.Rollouts(head.number); }));
    tools::RemotePlayer quick(game.setup, program, 2, {}, std::chrono::seconds(60), stops);
    program->ArriveIn(Silence);
    Check(FailureOf([&] { quick.Prepare(game.start); }).empty(), "a computer that answers is not left out by a stop");
    program->ArriveIn(3 * Silence);
    std::size_t played = 0;
    Check(FailureOf([&] { played = quick.Collect(game.order, game.nobodyStops).size(); }).empty() && played == 4, "the update in progress is finished");

    auto const nothing = std::make_shared<ScriptedPlayer>([](tools::CollectionMessageHead, Bytes const&) { return std::vector<Bytes>(); });
    tools::RemotePlayer loading(game.setup, nothing, 2, {}, std::chrono::seconds(2), stops);
    auto const begun = std::chrono::steady_clock::now();
    std::string const lost = FailureOf([&] { loading.Prepare(game.start); });
    Check(Contains(lost, "stop") && std::chrono::steady_clock::now() - begun < std::chrono::seconds(8), "a stop does not wait for a game that loads there: " + lost);
}

void LosesWhoAnswersBadly(Game const& game)
{
    Check(Contains(game.LossWith([](tools::CollectionMessageHead, Bytes const&) -> std::vector<Bytes> { throw std::length_error("too long"); }), "too long"),
        "a project too large for a message is played without the other computer");
    using Head = tools::CollectionMessageHead;
    auto const collected = [&](auto const& change) {
        return game.LossWith(game.Well([&game, change](Head head, Bytes const&) {
            std::vector<Bytes> answers = game.Rollouts(head.number);
            change(answers, head.number);
            return answers;
        }));
    };
    Check(collected([](auto&, std::uint64_t) {}).empty(), "nothing is wrong without a change");
    Check(!collected([](auto& answers, std::uint64_t) { answers[1].resize(answers[1].size() / 2); }).empty(), "a rollout cut short");
    Check(!collected([](auto& answers, std::uint64_t) { answers[1].push_back(0); }).empty(), "a rollout with more behind it");
    Check(!collected([](auto& answers, std::uint64_t) { std::swap(answers[1], answers[2]); }).empty(), "the steps of other environments");
    Check(!collected([](auto& answers, std::uint64_t) { answers[1][4] = 99; }).empty(), "another version of the messages");
    Check(!collected([&](auto& answers, std::uint64_t number) { answers[1] = tools::Encode(number, game.State()); }).empty(), "another answer");
    Check(!collected([&](auto& answers, std::uint64_t number) { answers = game.Rollouts(number + 1); }).empty(), "an answer to no order");
    Check(Contains(collected([](auto& answers, std::uint64_t number) { answers = {tools::EncodeFailed(number, "no more memory")}; }), "no more memory"),
        "a failure there is told");
    std::string const said = collected([](auto& answers, std::uint64_t number) { answers = {tools::EncodeFailed(number, "\x1b[2Jno\xff\nroom")}; });
    Check(said == "?[2Jno?\nroom", "what it says can be printed, and written in the journal: " + said);
    Check(!collected([&](auto& answers, std::uint64_t number) {
        tools::CollectedSpan span = Played({4, 1}, game.shape);
        span.log.states = {"\xff"};
        answers[1] = tools::Encode(number, span);
    }).empty(), "a state that no checkpoint can hold");
    Check(!game.LossWith([&](Head head, Bytes const&) -> std::vector<Bytes> {
        if (head.kind == CollectionMessageKind::Collect) return game.Rollouts(head.number);
        tools::CollectionState state = game.State();
        state.states.back() = "\xff";
        return {tools::Encode(head.number, state)};
    }).empty(), "nor at the start");
    Check(Contains(collected([&](auto& answers, std::uint64_t number) {
        // More episodes than steps, which would ask for many times the memory of the message.
        tools::CollectedSpan span = Played({4, 1}, game.shape);
        span.log.episodes.assign(1000, {std::vector<double>(game.shape.metrics, 0.0), {}});
        answers[1] = tools::Encode(number, span);
    }), "more values"), "more episodes than ended");
    Check(Contains(collected([](auto& answers, std::uint64_t) { answers = {Bytes()}; }), "the program ended"), "a program that ends");
    Check(Contains(collected([](auto& answers, std::uint64_t) { answers.resize(2); }), "it has said nothing"), "half a collection, then nothing");
    Check(!game.LossWith([&](Head head, Bytes const&) -> std::vector<Bytes> { return {tools::Encode(head.number, game.State(3))}; }).empty(),
        "it made fewer environments");
}

void KnowsWhatIsNotSound(Game const& game)
{
    tools::EnvironmentSpan const span{4, 2};
    auto const flaw = [&](auto const& change, std::vector<std::uint64_t> const& draws = {}) {
        tools::CollectedSpan collected = Played(span, game.shape);
        change(collected.log);
        return FailureOf([&] { tools::RequireSound(collected.log, span, game.shape, draws); });
    };
    Check(flaw([](tools::CollectionLog&) {}).empty(), "a sound log");
    Check(!flaw([](tools::CollectionLog& log) { log.rewards[1] = std::numeric_limits<double>::infinity(); }).empty(), "an infinite reward");
    Check(!flaw([](tools::CollectionLog& log) { log.ends[0] = runtime::StepEnd::Terminated; }).empty(), "an end without its episode");
    Check(!flaw([](tools::CollectionLog& log) { log.states.pop_back(); }).empty(), "a state is missing");
    Check(!flaw([](tools::CollectionLog& log) { log.matchDraws = {1, 1}; }).empty(), "matches without self-play");
    Check(flaw([](tools::CollectionLog& log) { log.matchDraws = {3, 5}; }, {3, 4}).empty(), "a match drawn");
    Check(!flaw([](tools::CollectionLog& log) { log.matchDraws = {3, 3}; }, {3, 4}).empty(), "fewer matches than before");
}

} // namespace

int main()
{
    fs::path const folder = fs::temp_directory_path() / "ppokit-collection-player-tests";
    std::error_code ignored;
    fs::remove_all(folder, ignored);
    {
        Game const game(MakeSetup(folder, PPOKIT_REACH_ENVIRONMENT, PPOKIT_SHARED_GRAPH_NETWORK));
        CutsASpan();
        PlaysASpan(game);
        KeepsUnsafeBlocksToOneThread(game.setup);
        DropsWhatIsLate(game);
        WaitsForASlowNetwork(game);
        HearsAStop(game);
        LosesWhoAnswersBadly(game);
        KnowsWhatIsNotSound(game);
    }
    fs::remove_all(folder, ignored);
    if (failures == 0) std::cout << "Every test passed.\n";
    return failures == 0 ? 0 : 1;
}
