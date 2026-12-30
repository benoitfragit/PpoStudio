// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Distributed/worker/session.hpp
 * @brief What a worker does for one main program, from its introduction to the end of the connection.
 */
#pragma once

#include "transport/channel.hpp"
#include "worker/desk.hpp"
#include "worker/notebook.hpp"
#include "worker/project_store.hpp"

#include <filesystem>
#include <functional>
#include <string>

namespace ppokit::distributed::worker {

/** @brief The commands of ppokit-run made to be started by another computer. No other is. */
bool IsServedCommand(std::string const& command) noexcept;

/** @brief What the sessions of a worker share. */
struct Workshop final
{
    Notebook& notebook;
    Desk& desk;
    ProjectStore& store;
    /** @brief The only program ever started. */
    std::filesystem::path program;
    /** @brief A program is not started with less memory left than this. */
    std::uint64_t freeMemory = std::uint64_t{256} << 20U;

    /** @brief Threads lent: the notebook's, or those of this computer. */
    std::size_t Threads() const;
};

/**
 * @brief Serves the main program at the other end of `channel`; returns once it left. What it started is then dead.
 * @param main Who it is: its code proved that it may be here.
 * @param met Told its name, once it introduced itself.
 */
void Serve(transport::Channel& channel, protocol::Identity const& main, Workshop const& workshop, std::function<void(std::string const&)> const& met = {});

} // namespace ppokit::distributed::worker
