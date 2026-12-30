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
#include <set>

namespace ppokit::distributed {

using namespace std::chrono_literals;
using Clock = std::chrono::steady_clock;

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
            Hold(computer->id, true);
        }
        catch (ComputerLost const& lost)
        {
            refused[computer->id] = lost.what();
        }
    }

    std::string Why(PairedComputer const& computer) const
    {
        auto const seen = hub->Workers();
        auto const self = std::find_if(seen.begin(), seen.end(), [&](auto const& entry) { return protocol::Hex(entry.self.worker) == computer.id; });
        auto const found = coordinator::Assess(&computer, self == seen.end() ? nullptr : &self->self);
        if (found.state != ComputerState::Ready && found.state != ComputerState::Busy) return found.advice;
        auto const reason = refused.find(computer.id);
        if (reason != refused.end()) return reason->second;
        if (found.state == ComputerState::Busy) return "It already helps another main program.";
        return self->problem.empty() ? "It is there but did not connect: look at its window, and at its firewall." : self->problem;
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

    state.gathering = true;
    auto const end = Clock::now() + patience;
    while (state.connected.size() < expected.size() && !state.listener.Stopping())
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
