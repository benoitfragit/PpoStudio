// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Distributed/coordinator/meeting.hpp
 * @brief The computers that were added, meeting this one: what every main program does before it differs.
 */
#pragma once

#include "coordinator/hub.hpp"
#include "ppokit/distributed/paired_computers.hpp"
#include "protocol/messages.hpp"

#include <functional>
#include <optional>
#include <string>
#include <variant>

namespace ppokit::distributed::coordinator {

protocol::Identity ParseIdentity(std::string const& id);

/** @brief What `computers` holds about `worker`; nothing when it was not added. */
std::optional<PairedComputer> FindWorker(std::vector<PairedComputer> const& computers, protocol::Identity const& worker);

/** @brief The settings of a hub that knows the codes of `paired`. `wants` is called from its threads. */
HubSettings MeetPaired(PairedComputers& paired, std::function<bool(PairedComputer const&, protocol::Announcement const&)> wants);

/**
 * @brief Says to a worker that just connected who this computer is, and reads who it is.
 * @param ticket The one it gave last; a new one is to be kept.
 * @throws ComputerLost, also when it is not the computer that its code proves.
 */
std::variant<protocol::Welcome, protocol::Refusal> Introduce(Hub::Arrival& arrival, protocol::Purpose purpose, std::string const& ticket);

/** @brief Keeps what a computer added before gave now, when it changed. */
void KeepTicket(PairedComputers& paired, PairedComputer const& computer, protocol::Welcome const& welcome);

} // namespace ppokit::distributed::coordinator
