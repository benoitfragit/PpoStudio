// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Distributed/coordinator/meeting.cpp
 * @brief Codes, introductions and tickets.
 */
#include "coordinator/meeting.hpp"

#include "coordinator/remote_computer.hpp"
#include "host/this_computer.hpp"

#include <algorithm>

namespace ppokit::distributed::coordinator {

protocol::Identity ParseIdentity(std::string const& id)
{
    protocol::Identity identity{};
    if (!protocol::FromHex(id, identity)) throw std::runtime_error("'" + id + "' is not the identity of a computer");
    return identity;
}

std::optional<PairedComputer> FindWorker(std::vector<PairedComputer> const& computers, protocol::Identity const& worker)
{
    std::string const id = protocol::Hex(worker);
    auto const found = std::find_if(computers.begin(), computers.end(), [&](PairedComputer const& computer) { return computer.id == id; });
    if (found == computers.end()) return std::nullopt;
    return *found;
}

HubSettings MeetPaired(PairedComputers& paired, std::function<bool(PairedComputer const&, protocol::Announcement const&)> wants)
{
    HubSettings settings;
    settings.main = ParseIdentity(paired.Self());
    settings.network = transport::NetworkFromEnvironment();
    // The list is read again each time: another program may have changed it. Damaged meanwhile, it knows nobody, and the
    // thread of the user, which reads it too, says so.
    auto const find = [&paired](protocol::Announcement const& self) -> std::optional<PairedComputer> {
        try
        {
            return FindWorker(paired.List(), self.worker);
        }
        catch (std::exception const&)
        {
            return std::nullopt;
        }
    };
    settings.codeFor = [find](protocol::Announcement const& self) -> std::optional<protection::PairingCode> {
        auto const computer = find(self);
        if (!computer) return std::nullopt;
        return protection::PairingCode::Parse(computer->code);
    };
    settings.offers = [find, wants = std::move(wants)](protocol::Announcement const& self) {
        auto const computer = find(self);
        return computer && wants(*computer, self);
    };
    settings.takes = settings.offers;
    return settings;
}

std::variant<protocol::Welcome, protocol::Refusal> Introduce(Hub::Arrival& arrival, protocol::Purpose purpose, std::string const& ticket)
{
    protocol::Introduction introduction;
    introduction.purpose = purpose;
    if (!ticket.empty()) protocol::FromHex(ticket, introduction.ticket);
    introduction.name = host::ComputerName();
    introduction.variant = host::Variant();
    introduction.version = host::Version();
    auto answer = Introduce(*arrival.channel, introduction);
    auto const* const welcome = std::get_if<protocol::Welcome>(&answer);
    if (welcome != nullptr && welcome->self.id != protocol::Hex(arrival.self.worker)) throw ComputerLost("a computer gives the identity of another");
    return answer;
}

void KeepTicket(PairedComputers& paired, PairedComputer const& computer, protocol::Welcome const& welcome)
{
    std::string const ticket = protocol::Hex(welcome.ticket);
    if (ticket == computer.ticket) return;
    paired.Change(computer.id, [&](PairedComputer& kept) { kept.ticket = ticket; });
}

} // namespace ppokit::distributed::coordinator
