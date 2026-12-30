// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#include "collection_computers.hpp"

#include "campaign_messages.hpp"
#include "collection_messages.hpp"
#include "ppokit/artifacts/atomic_file.hpp"
#include "ppokit/distributed/environment_shares.hpp"
#include "ppokit/distributed/paired_computers.hpp"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <charconv>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <limits>
#include <ostream>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace ppokit::tools {
namespace {

using namespace std::chrono_literals;
using distributed::Bytes;
using distributed::ComputerLost;
using distributed::ComputerRefused;
using distributed::scheduling::ComputerSpeed;
using Clock = std::chrono::steady_clock;

/** @brief A program that plays says so twice a second; loading a game may take longer. */
constexpr std::chrono::milliseconds DefaultSilence = 60s;
constexpr int LoadingPatience = 5;
/** @brief A worker that is there announces itself each second, then connects. */
constexpr std::chrono::milliseconds LookingPatience = 3s;
/** @brief Bytes a measure asks for in return: enough for a second of a slow network at most. */
constexpr std::uint32_t MeasuredBytes = 1U << 20U;

double Seconds(Clock::duration duration) { return std::chrono::duration<double>(duration).count(); }

/** @brief PPOKIT_COMPUTERS_SILENCE, in seconds: for the tests. */
std::chrono::milliseconds Silence()
{
    char const* const text = std::getenv("PPOKIT_COMPUTERS_SILENCE");
    if (text == nullptr) return DefaultSilence;
    std::string_view const value(text);
    unsigned seconds = 0;
    auto const read = std::from_chars(value.data(), value.data() + value.size(), seconds);
    if (read.ec != std::errc() || read.ptr != value.data() + value.size() || seconds == 0)
        throw std::runtime_error("PPOKIT_COMPUTERS_SILENCE must be a number of seconds");
    return std::chrono::seconds(seconds);
}

std::string ReadFile(std::filesystem::path const& file)
{
    std::ifstream stream(file, std::ios::binary);
    std::string bytes{std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>()};
    if (!stream) throw std::runtime_error("cannot read the opponent " + file.u8string());
    return bytes;
}

std::string Plural(std::size_t count, char const* word) { return std::to_string(count) + " " + word + (count == 1 ? "" : "s"); }

/** @brief The other computer could not do what it was asked, and said why. */
class OrderFailed final : public std::runtime_error
{
public:
    using std::runtime_error::runtime_error;
};

/** @brief `work`, whose failures all mean that the player is lost. */
template<typename Work>
auto OrLost(Work&& work) -> decltype(work())
{
    try
    {
        return work();
    }
    catch (PlayerLost const&)
    {
        throw;
    }
    catch (std::bad_alloc const&)
    {
        throw; // Of this computer.
    }
    catch (std::length_error const& failure)
    {
        throw PlayerLost(failure.what()); // More than a message holds: this computer can still play it all.
    }
    catch (std::runtime_error const& failure)
    {
        throw PlayerLost(failure.what());
    }
}

/** @brief About what a rollout of one environment weighs on the network: every agent present. */
double RolloutBytes(RunSetup const& setup)
{
    LogShape const shape = ShapeOf(setup);
    PpokitEnvironmentInfo const& info = setup.environment->Info();
    double const row = 4.0 * (info.observationSize + info.actionSize) + 8.0 * static_cast<double>(shape.channels + 3);
    return static_cast<double>(shape.steps * shape.agents) * row;
}

} // namespace

RemotePlayer::RemotePlayer(RunSetup const& setup, std::shared_ptr<distributed::RemoteProgram> program, std::size_t threads,
    std::filesystem::path opponents, std::chrono::milliseconds silence)
    : shape_(ShapeOf(setup)), program_(std::move(program)), threads_(PlayingThreads(setup, threads)),
      opponents_(std::move(opponents)), silence_(silence)
{
}

template<typename EncodeOrder>
std::uint64_t RemotePlayer::Order(EncodeOrder&& encode)
{
    ++number_;
    program_->Send(encode(number_));
    return number_;
}

std::optional<Bytes> RemotePlayer::Answer(std::uint64_t number, std::chrono::milliseconds silence, std::atomic<bool> const* abandoned)
{
    constexpr auto Look = 100ms;
    auto heard = Clock::now();
    for (;;)
    {
        if (abandoned != nullptr && *abandoned) return std::nullopt;
        std::optional<Bytes> message = program_->Receive(Look);
        if (!message)
        {
            if (Clock::now() - heard < silence) continue;
            throw PlayerLost("it has said nothing for " + std::to_string(std::chrono::duration_cast<std::chrono::seconds>(silence).count()) + " s");
        }
        heard = Clock::now();
        if (IsCampaignMessage(*message)) continue; // Seeds of an evaluation that is over.
        CollectionMessageHead const head = HeadOf(*message);
        if (head.number > number) throw PlayerLost("it answered an order that it was not given");
        // Of a collection that was given up.
        if (head.number < number || head.kind == CollectionMessageKind::Working) continue;
        if (head.kind == CollectionMessageKind::Failed) throw OrderFailed(distributed::ShownText(ReadFailed(*message)));
        return message;
    }
}

template<typename EncodeOrder>
CollectionState RemotePlayer::Change(EncodeOrder&& encode, std::size_t environments)
{
    std::uint64_t const number = Order(encode);
    CollectionState state = ReadState(*Answer(number, LoadingPatience * silence_, nullptr));
    if (state.states.size() != environments || state.weights.size() != shape_.channels) throw PlayerLost("it answered for other environments");
    state_ = std::move(state);
    return state_;
}

CollectionState RemotePlayer::Prepare(CollectionStart const& start)
{
    return OrLost([&] {
        spans_ = SpansOf(start.span, threads_);
        return Change([&](std::uint64_t number) { return Encode(number, start); }, start.span.count);
    });
}

CollectionState RemotePlayer::ApplyStage(StageToPlay const& stage)
{
    return OrLost([&] { return Change([&](std::uint64_t number) { return Encode(number, stage); }, state_.states.size()); });
}

CollectionState RemotePlayer::SetWeights(std::vector<double> const& weights)
{
    std::optional<OrderFailed> refused;
    CollectionState state = OrLost([&] {
        try
        {
            return Change([&](std::uint64_t number) { return EncodeWeights(number, weights); }, state_.states.size());
        }
        catch (OrderFailed const& failure)
        {
            refused = failure;
            return state_;
        }
    });
    if (refused) throw std::runtime_error(refused->what());
    return state;
}

void RemotePlayer::SendPolicies(std::vector<std::string> const& pool)
{
    for (std::string const& digest : pool)
    {
        if (std::find(sent_.begin(), sent_.end(), digest) != sent_.end()) continue;
        Order([&](std::uint64_t number) { return Encode(number, PolicyMessage{digest, ReadFile(opponents_ / (digest + ".ppokit"))}); });
        sent_.push_back(digest);
    }
}

std::vector<CollectedSpan> RemotePlayer::Collect(CollectionOrder const& order, std::atomic<bool> const& abandoned)
{
    return OrLost([&] {
        SendPolicies(order.pool);
        std::uint64_t const number = Order([&](std::uint64_t given) { return Encode(given, order); });
        std::vector<CollectedSpan> collected;
        for (EnvironmentSpan const span : spans_)
        {
            std::optional<Bytes> const message = Answer(number, silence_, &abandoned);
            if (!message) return std::vector<CollectedSpan>();
            collected.push_back(ReadRollout(*message, span, shape_));
        }
        return collected;
    });
}

PlayingSpeed RemotePlayer::Measure(CollectionOrder const& order, std::chrono::milliseconds limit)
{
    return OrLost([&] {
        SendPolicies(order.pool);
        MeasureMessage const measure{order, static_cast<std::uint32_t>(limit.count()), MeasuredBytes};
        double sent = MeasuredBytes;
        for (std::string const& snapshot : order.snapshots) sent += static_cast<double>(snapshot.size());
        auto const started = Clock::now();
        std::uint64_t const number = Order([&](std::uint64_t given) { return Encode(given, measure); });
        std::optional<Bytes> message = Answer(number, LoadingPatience * silence_, nullptr);
        double const elapsed = Seconds(Clock::now() - started);
        if (message->size() < MeasuredBytes) throw PlayerLost("its answer is too short");
        message->resize(message->size() - MeasuredBytes);
        PlayingSpeed const speed = ReadSpeed(*message);
        secondsPerByte_ = std::min(secondsPerByte_, std::max(elapsed - speed.seconds, 0.0) / sent);
        return speed;
    });
}

struct TrainingComputers::Known final
{
    Helper helper;
    std::unique_ptr<RemotePlayer> player;
    /** @brief Of one environment and one rollout; 0 before the measure. */
    double playSeconds = 0.0;
    std::size_t environments = 0;

    std::size_t Threads(RunSetup const& setup) const { return PlayingThreads(setup, helper.computer->Threads()); }
};

TrainingComputers::TrainingComputers(RunSetup const& setup, std::size_t threads, std::filesystem::path status, distributed::ProgressListener listener)
    : setup_(setup), threads_(PlayingThreads(setup, threads)), status_(std::move(status)), listener_(listener),
      session_(setup.project.root, {listener.say, [this, stopping = listener.stopping] { return closing_ || (stopping && stopping()); }}), limit_(std::numeric_limits<std::size_t>::max()),
      even_(std::getenv("PPOKIT_COMPUTERS_EVEN_SHARES") != nullptr)
{
}

TrainingComputers::~TrainingComputers() { closing_ = true; }

bool TrainingComputers::SomeoneMissing() const
{
    auto const added = distributed::PairedComputers().List();
    auto const enabled = std::count_if(added.begin(), added.end(), [](distributed::PairedComputer const& computer) { return computer.enabled; });
    return static_cast<std::size_t>(enabled) > helpers_.size();
}

std::vector<std::string> TrainingComputers::Welcome(std::vector<Helper> const& present)
{
    std::vector<std::string> names;
    for (Helper const& helper : present)
    {
        bool const known = std::any_of(helpers_.begin(), helpers_.end(), [&](auto const& one) { return one->helper.computer == helper.computer; })
            || std::find(excluded_.begin(), excluded_.end(), helper.computer) != excluded_.end();
        if (known) continue;
        try
        {
            auto one = std::make_unique<Known>();
            one->helper = helper;
            one->player = std::make_unique<RemotePlayer>(setup_, helper.computer->Start(helper.project, "serve-collection", {}),
                helper.computer->Threads(), setup_.project.Checkpoints() / "opponents", Silence());
            helpers_.push_back(std::move(one));
            names.push_back(helper.Name());
            lost_.erase(std::remove_if(lost_.begin(), lost_.end(), [&](auto const& gone) { return gone.id == helper.computer->Description().id; }),
                lost_.end());
        }
        catch (ComputerRefused const& refused)
        {
            excluded_.push_back(helper.computer);
            listener_.Say(helper.Name() + " does not help. " + refused.what());
        }
        catch (ComputerLost const& gone)
        {
            listener_.Say(helper.Name() + " does not help. " + gone.what());
        }
    }
    return names;
}

void TrainingComputers::MeasureAll(RolloutPlayer& here, std::size_t environments, Measure const& measure)
{
    double const steps = static_cast<double>(ShapeOf(setup_).steps);
    auto const unknown = [this] {
        return hereSeconds_ == 0.0 || std::any_of(helpers_.begin(), helpers_.end(), [](auto const& one) { return one->playSeconds == 0.0; });
    };
    while (!helpers_.empty() && unknown())
    {
        std::vector<Share> shares{{&here, {0, std::min(threads_, environments)}}};
        for (auto const& one : helpers_) shares.push_back({one->player.get(), {0, std::min(one->Threads(setup_), environments)}});
        std::vector<Measured> const measured = measure(shares);
        hereSeconds_ = measured.front().secondsPerStep * steps;
        for (std::size_t index = 1; index < shares.size(); ++index)
        {
            if (measured[index].lost) listener_.Say(Lose(*shares[index].player, *measured[index].lost));
            else Of(shares[index].player)->playSeconds = measured[index].secondsPerStep * steps;
        }
    }
}

std::vector<std::size_t> TrainingComputers::Counts(std::size_t environments)
{
    std::size_t const used = std::min(limit_, helpers_.size());
    std::vector<std::size_t> counts;
    if (even_)
    {
        for (EnvironmentSpan const span : SplitSpan({0, environments}, used + 1)) counts.push_back(span.count);
        counts.resize(used + 1, 0);
        return counts;
    }
    std::vector<ComputerSpeed> speeds{{hereSeconds_, threads_, 0.0, 0.0}};
    for (std::size_t index = 0; index < used; ++index)
    {
        Known const& one = *helpers_[index];
        double const latency = std::chrono::duration<double>(one.helper.computer->Traffic().latency).count();
        speeds.push_back({one.playSeconds, one.Threads(setup_), latency, RolloutBytes(setup_) * one.player->SecondsPerByte()});
    }
    auto const shares = distributed::scheduling::ShareEnvironments(environments, speeds);
    for (auto const& range : shares.ranges) counts.push_back(range.count);
    forecast_.aloneSeconds = distributed::scheduling::CollectionSeconds(speeds.front(), environments);
    forecast_.sharedSeconds = shares.seconds;
    return counts;
}

std::vector<RolloutHelpers::Share> TrainingComputers::ShareEnvironments(RolloutPlayer& here, std::size_t environments, Measure const& measure)
{
    // Later, those that come back are those LookForLost found.
    if (!std::exchange(gathered_, true)) Welcome(session_.Gather(ComputersSession::Patience));
    if (!even_ && !helpers_.empty()) MeasureAll(here, environments, measure);
    std::vector<std::size_t> counts = helpers_.empty() ? std::vector<std::size_t>{environments} : Counts(environments);
    counts.resize(helpers_.size() + 1, 0);
    std::vector<Share> shares{{&here, {0, counts.front()}}};
    forecast_.computers = {{"", "This computer", true, counts.front()}};
    std::string sentence = "This computer plays " + Plural(counts.front(), "environment");
    std::size_t first = counts.front();
    std::size_t const used = std::min(limit_, helpers_.size());
    for (std::size_t index = 0; index < helpers_.size(); ++index)
    {
        Known& one = *helpers_[index];
        one.environments = counts[index + 1];
        shares.push_back({one.player.get(), {first, one.environments}});
        first += one.environments;
        forecast_.computers.push_back({one.helper.computer->Description().id, one.helper.Name(), false, one.environments});
        if (index < used) sentence += (index + 1 == used ? " and " : ", ") + one.helper.Name() + " " + std::to_string(one.environments);
    }
    if (used != 0) listener_.Say(sentence + ".");
    return shares;
}

std::string TrainingComputers::Lose(RolloutPlayer& player, std::string const& reason)
{
    auto const found = std::find_if(helpers_.begin(), helpers_.end(), [&](auto const& one) { return one->player.get() == &player; });
    if (found == helpers_.end()) throw std::logic_error("a computer that does not help is lost");
    distributed::ComputerDescription const description = (*found)->helper.computer->Description();
    excluded_.push_back((*found)->helper.computer);
    lost_.push_back(description);
    // Its evaluations use the same program.
    campaigns_.reset();
    helpers_.erase(found);
    // The network already names the computer it speaks of.
    std::string const named = description.name + ": ";
    std::string const why = reason.compare(0, named.size(), named) == 0 ? reason.substr(named.size()) : reason;
    message_ = description.name + " no longer helps: " + why + ". The training goes on from the last completed update without it, with new episodes. "
        "It is used again once ppokit-worker connects again.";
    return message_;
}

std::string TrainingComputers::LookForLost()
{
    if (!looking_.valid())
    {
        if (SomeoneMissing()) looking_ = std::async(std::launch::async, [this] { return session_.Gather(LookingPatience); });
        return {};
    }
    if (looking_.wait_for(std::chrono::seconds(0)) != std::future_status::ready) return {};
    std::vector<std::string> const back = Welcome(looking_.get());
    if (back.empty()) return {};
    campaigns_.reset();
    std::string names;
    for (std::string const& name : back) names += (names.empty() ? "" : ", ") + name;
    message_ = names + (back.size() == 1 ? " helps" : " help") + " from now on: the environments are shared again and start new episodes.";
    return message_;
}

distributed::TrafficReport TrainingComputers::Traffic() const
{
    distributed::TrafficReport all;
    for (auto const& one : helpers_)
    {
        distributed::TrafficReport const traffic = one->helper.computer->Traffic();
        all.sentBytes += traffic.sentBytes;
        all.receivedBytes += traffic.receivedBytes;
        all.latency = std::max(all.latency, traffic.latency);
    }
    return all;
}

CampaignHelpers* TrainingComputers::Campaigns()
{
    if (helpers_.empty()) return nullptr;
    if (!campaigns_)
    {
        std::vector<CampaignProgram> programs;
        for (auto const& one : helpers_) programs.push_back({one->helper.Name(), one->helper.computer->Threads(), one->player->Program()});
        campaigns_ = std::make_unique<SharedCampaigns>(std::move(programs), listener_.say);
    }
    return campaigns_.get();
}

TrainingComputers::Known* TrainingComputers::Of(RolloutPlayer const* player) const
{
    auto const found = std::find_if(helpers_.begin(), helpers_.end(), [&](auto const& one) { return one->player.get() == player; });
    return found == helpers_.end() ? nullptr : found->get();
}

void TrainingComputers::Learn(UpdateWork const& work)
{
    for (PlayerWork const& done : work.players)
    {
        // The player of this computer is the one that nobody here knows.
        Known* const helper = Of(done.player);
        (helper != nullptr ? helper->playSeconds : hereSeconds_) =
            done.PlaySeconds() * static_cast<double>(done.threads) / static_cast<double>(done.environments);
    }
    if (hereSeconds_ > 0.0)
        forecast_.aloneSeconds = distributed::scheduling::CollectionSeconds({hereSeconds_, threads_, 0.0, 0.0}, setup_.environments);
    forecast_.sharedSeconds = work.collectionSeconds;
}

void TrainingComputers::Report(UpdateWork const& work)
{
    Learn(work);
    if (!status_.empty()) WriteStatus(work);
    if (lost_.empty()) message_.clear();
}

void TrainingComputers::WriteStatus(UpdateWork const& work)
{
    using Json = nlohmann::ordered_json;
    auto const workOf = [&](RolloutPlayer const* player) {
        auto const found = std::find_if(work.players.begin(), work.players.end(), [&](PlayerWork const& one) {
            return player != nullptr ? one.player == player : Of(one.player) == nullptr;
        });
        return found == work.players.end() ? PlayerWork{} : *found;
    };
    auto const entry = [&](std::string const& id, std::string const& name, bool here, std::size_t threads, PlayerWork const& done,
                           distributed::TrafficReport const& traffic) {
        bool const works = done.environments != 0;
        return Json{{"id", id}, {"name", name}, {"this", here}, {"state", works ? "working" : "idle"}, {"threads", threads},
            {"environments", done.environments}, {"collect_seconds", done.PlaySeconds()},
            {"network_seconds", here ? 0.0 : std::max(done.answerSeconds - done.PlaySeconds(), 0.0)},
            {"wait_seconds", works ? std::max(work.collectionSeconds - done.answerSeconds, 0.0) : 0.0}, {"sent_bytes", traffic.sentBytes},
            {"received_bytes", traffic.receivedBytes}, {"latency_ms", static_cast<double>(traffic.latency.count()) / 1000.0}};
    };
    PlayerWork const here = workOf(nullptr);
    double const alone = forecast_.aloneSeconds + work.updateSeconds;
    double const now = work.collectionSeconds + work.updateSeconds;
    Json status{{"schema", "ppokit.computers-status/1"}, {"update", work.update}, {"speedup", alone > 0.0 && now > 0.0 ? alone / now : 1.0},
        {"message", message_}, {"computers", Json::array({entry("", "This computer", true, threads_, here, {})})}};
    for (auto const& one : helpers_)
        status["computers"].push_back(entry(one->helper.computer->Description().id, one->helper.Name(), false, one->helper.computer->Threads(),
            workOf(one->player.get()), one->helper.computer->Traffic()));
    for (distributed::ComputerDescription const& gone : lost_)
    {
        Json entryOfLost = entry(gone.id, gone.name, false, gone.threads, {}, {});
        entryOfLost["state"] = "lost";
        status["computers"].push_back(std::move(entryOfLost));
    }
    artifacts::WriteFileAtomically(status_, [&](std::ostream& output) { output << status.dump(1) << '\n'; }, artifacts::AtomicWriteOptions{},
        "computers status");
}

} // namespace ppokit::tools
