// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Distributed/coordinator/network_computers.cpp
 * @brief Gathering the computers that were added.
 */
#include "ppokit/distributed/network_computers.hpp"

#include "coordinator/assessment.hpp"
#include "coordinator/meeting.hpp"
#include "coordinator/remote_computer.hpp"

#include <algorithm>
#include <atomic>
#include <map>
#include <mutex>
#include <optional>
#include <set>

namespace ppokit::distributed {

using namespace std::chrono_literals;
using Clock = std::chrono::steady_clock;

namespace {

/** @brief A computer that is there is heard in this time: two announcements, of which one may be lost, and a little more. */
constexpr std::chrono::milliseconds HeardWithin = 2500ms;
/** @brief Between two announcements, and more than between the copies of one that came by two networks. */
constexpr std::chrono::milliseconds NextWord = 500ms;

/** @brief What a computer or its connection says ("it is gone"), as a sentence of its own. */
std::string Sentence(std::string text)
{
    if (text.empty()) return text;
    if (text.front() >= 'a' && text.front() <= 'z') text.front() = static_cast<char>(text.front() - 'a' + 'A');
    if (text.back() != '.') text += '.';
    return text;
}

} // namespace

struct NetworkComputers::State final
{
    PairedComputers paired;
    ProgressListener listener;
    std::atomic<bool> gathering{false};
    std::mutex mutex;
    /** @brief The identities of those connected, for the threads of the hub. */
    std::set<std::string> held;
    std::map<std::string, std::shared_ptr<coordinator::ConnectedComputer>> connected;
    /** @brief Why a computer that connected cannot help, until the next Gather. */
    std::map<std::string, std::string> refused;
    /** @brief Why the connection of a computer ended before it helped: it may connect again. */
    std::map<std::string, std::string> failed;
    /** @brief When a computer was heard to be busy, since this Gather began. */
    std::map<std::string, Clock::time_point> busy;
    /** @brief Last: its threads use what is above. */
    std::unique_ptr<coordinator::Hub> hub;

    bool Wants(PairedComputer const& computer, protocol::Announcement const& self)
    {
        if (!gathering || !computer.enabled) return false;
        if (coordinator::Assess(&computer, &self).state != ComputerState::Ready) return false;
        std::lock_guard<std::mutex> const lock(mutex);
        return held.count(computer.id) == 0;
    }

    void Hold(std::string const& id, bool hold)
    {
        std::lock_guard<std::mutex> const lock(mutex);
        if (hold) held.insert(id);
        else held.erase(id);
    }

    void Take(coordinator::Hub::Arrival arrival, std::vector<PairedComputer> const& expected)
    {
        auto const computer = coordinator::FindWorker(expected, arrival.self.worker);
        if (!computer || connected.count(computer->id) != 0) return;
        try
        {
            auto const answer = coordinator::Introduce(arrival, protocol::Purpose::Work, computer->ticket);
            if (auto const* const refusal = std::get_if<protocol::Refusal>(&answer))
            {
                refused[computer->id] = refusal->text;
                return;
            }
            protocol::Welcome const& welcome = std::get<protocol::Welcome>(answer);
            // The announcement could be anybody's; this is the computer's own word.
            auto const program = coordinator::AssessProgram(welcome.self.variant, welcome.self.version);
            if (program.state != ComputerState::Ready)
            {
                refused[computer->id] = program.advice;
                return;
            }
            coordinator::KeepTicket(paired, *computer, welcome);
            std::size_t const offered = std::max<std::size_t>(welcome.self.threads, 1);
            connected[computer->id] = coordinator::MakeRemoteComputer(std::move(arrival.channel), welcome.self, computer->name,
                computer->threads == 0 ? offered : std::min(computer->threads, offered), listener);
            refused.erase(computer->id);
            failed.erase(computer->id);
            Hold(computer->id, true);
        }
        catch (ComputerLost const& lost)
        {
            failed[computer->id] = lost.what();
        }
    }

    std::optional<coordinator::Hub::Seen> Heard(PairedComputer const& computer) const
    {
        auto const seen = hub->Workers();
        auto const self = std::find_if(seen.begin(), seen.end(), [&](auto const& entry) { return protocol::Hex(entry.self.worker) == computer.id; });
        if (self == seen.end()) return std::nullopt;
        return *self;
    }

    /** @brief Whether waiting longer may bring `computer`. `late`: it would have been heard by now. */
    bool MayCome(PairedComputer const& computer, bool late)
    {
        if (connected.count(computer.id) != 0 || refused.count(computer.id) != 0) return false;
        auto const self = Heard(computer);
        if (!self) return !late;
        ComputerState const found = coordinator::Assess(&computer, &self->self).state;
        // It may not have seen yet that the command before this one ended.
        if (found == ComputerState::Busy) return self->last - busy.emplace(computer.id, self->last).first->second < NextWord;
        return found == ComputerState::Ready;
    }

    std::string Why(PairedComputer const& computer) const
    {
        auto const self = Heard(computer);
        auto const found = coordinator::Assess(&computer, self ? &self->self : nullptr);
        if (found.state != ComputerState::Ready && found.state != ComputerState::Busy) return found.advice;
        for (auto const* const reasons : {&refused, &failed})
            if (auto const reason = reasons->find(computer.id); reason != reasons->end()) return Sentence(reason->second);
        if (found.state == ComputerState::Busy) return "It already helps another main program.";
        return self->problem.empty() ? "It is there but did not connect: look at its window, and at its firewall." : Sentence(self->problem);
    }
};

NetworkComputers::NetworkComputers(ProgressListener listener, PairedComputers paired) : state_(std::make_unique<State>())
{
    State& state = *state_;
    state.paired = std::move(paired);
    state.listener = std::move(listener);
    state.hub = std::make_unique<coordinator::Hub>(coordinator::MeetPaired(state.paired,
        [&state](PairedComputer const& computer, protocol::Announcement const& self) { return state.Wants(computer, self); }));
}

NetworkComputers::~NetworkComputers() = default;

std::vector<std::shared_ptr<Computer>> NetworkComputers::Gather(std::chrono::milliseconds patience, std::vector<std::string>& notes)
{
    State& state = *state_;
    std::vector<PairedComputer> expected = state.paired.List();
    expected.erase(std::remove_if(expected.begin(), expected.end(), [](PairedComputer const& computer) { return !computer.enabled; }), expected.end());
    for (auto entry = state.connected.begin(); entry != state.connected.end();)
    {
        bool const kept = entry->second->Connected()
            && std::any_of(expected.begin(), expected.end(), [&](PairedComputer const& computer) { return computer.id == entry->first; });
        if (!kept) state.Hold(entry->first, false);
        entry = kept ? std::next(entry) : state.connected.erase(entry);
    }
    state.refused.clear();
    state.failed.clear();
    state.busy.clear();

    state.gathering = true;
    auto const begun = Clock::now();
    auto const end = begun + patience;
    auto const heardBy = begun + std::max(patience / 2, HeardWithin);
    auto const mayCome = [&](PairedComputer const& computer) { return state.MayCome(computer, Clock::now() >= heardBy); };
    while (!state.listener.Stopping() && std::any_of(expected.begin(), expected.end(), mayCome))
    {
        auto const left = std::chrono::ceil<std::chrono::milliseconds>(end - Clock::now());
        if (left <= 0ms) break;
        if (auto arrival = state.hub->Next(std::min<std::chrono::milliseconds>(left, 100ms))) state.Take(std::move(*arrival), expected);
    }
    state.gathering = false;

    std::vector<std::shared_ptr<Computer>> computers;
    for (PairedComputer const& computer : expected)
    {
        auto const found = state.connected.find(computer.id);
        if (found != state.connected.end()) computers.push_back(found->second);
        else notes.push_back(computer.name + " does not help. " + state.Why(computer));
    }
    return computers;
}

} // namespace ppokit::distributed
