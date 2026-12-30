// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Distributed/include/ppokit/distributed/network_computers.hpp
 * @brief The computers of the network that the user added, for a job of ppokit-run.
 */
#pragma once

#include "ppokit/distributed/computers.hpp"
#include "ppokit/distributed/paired_computers.hpp"
#include "ppokit/distributed/progress_listener.hpp"

namespace ppokit::distributed {

/**
 * @details The workers connect to this object while Gather waits. Each one works for this program alone until the object
 * is destroyed. Gather gives the same Computer again as long as its connection holds, and a new one once it came back.
 */
class NetworkComputers final : public Computers
{
public:
    /** @throws std::runtime_error when the ports of the main programs are all taken, or the list of computers is damaged. */
    explicit NetworkComputers(ProgressListener listener = {}, PairedComputers paired = PairedComputers());
    ~NetworkComputers() override;

    std::vector<std::shared_ptr<Computer>> Gather(std::chrono::milliseconds patience, std::vector<std::string>& notes) override;

private:
    struct State;
    std::unique_ptr<State> state_;
};

} // namespace ppokit::distributed
