// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Distributed/coordinator/remote_computer.hpp
 * @brief A worker at the other end of a channel, as a Computer: the same for the network and for the programs of this one.
 */
#pragma once

#include "ppokit/distributed/computers.hpp"
#include "ppokit/distributed/progress_listener.hpp"
#include "protocol/messages.hpp"
#include "transport/channel.hpp"

#include <memory>
#include <string>
#include <variant>

namespace ppokit::distributed::coordinator {

/** @brief A computer whose connection may end. */
class ConnectedComputer : public Computer
{
public:
    virtual bool Connected() const noexcept = 0;
    /** @brief Ends it: what waits on this computer is told that it is lost. Any thread. */
    virtual void Disconnect(std::string const& reason) noexcept = 0;
};

/** @brief How long a worker may take to answer what needs nobody. */
inline constexpr std::chrono::seconds AnswerPatience{30};

/**
 * @brief Says who this computer is, and reads who the other one is.
 * @return Its Welcome, or why it refuses.
 * @throws ComputerLost
 */
std::variant<protocol::Welcome, protocol::Refusal> Introduce(transport::Channel& channel, protocol::Introduction const& introduction);

/**
 * @brief The computer that answered `welcome` to an Introduction for work.
 * @param name Its name here.
 * @param threads Threads used there at most.
 */
std::shared_ptr<ConnectedComputer> MakeRemoteComputer(std::unique_ptr<transport::Channel> channel, ComputerDescription description, std::string name,
    std::size_t threads, ProgressListener listener);

} // namespace ppokit::distributed::coordinator
