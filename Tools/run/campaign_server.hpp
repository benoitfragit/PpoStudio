// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Tools/run/campaign_server.hpp
 * @brief The seed groups that another computer asks this one to play: `ppokit-run serve-episodes`.
 */
#pragma once

#include "campaign_messages.hpp"
#include "run_setup.hpp"
#include "ppokit/distributed/program_messages.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>

namespace ppokit::tools {

/**
 * @brief Answers the messages of campaign_messages.hpp.
 * @details Apart from the loop that reads them, so that a program which already serves something else (the collection of a
 * training) also plays its evaluations: IsCampaignMessage tells its messages apart. Threads of its own play between two messages,
 * until the main program says that the campaign is over: nothing else is asked of this program before.
 */
class CampaignServer final
{
public:
    /**
     * @param setup The project, which outlives this.
     * @param threads Threads that play.
     * @param folder Where the policies received are written; created when needed.
     */
    CampaignServer(RunSetup const& setup, std::size_t threads, std::filesystem::path folder);
    ~CampaignServer();

    /**
     * @brief Does what `message` asks.
     * @return The answer to a packet, FailedPacket included, after a short time at most; nothing for a campaign, whose failure is
     *         told to its packets, nor for its end.
     * @throws std::runtime_error for a message that is damaged or not expected.
     */
    std::optional<distributed::Bytes> Answer(distributed::Bytes const& message);

private:
    struct Opened;

    RunSetup const& setup_;
    std::size_t threads_;
    std::filesystem::path folder_;
    /** @brief CampaignOrder::number of the last campaign received. */
    std::optional<std::uint64_t> number_;
    /** @brief Null when it could not be opened: `problem_` says why. */
    std::unique_ptr<Opened> campaign_;
    std::string problem_;
};

/** @brief Plays what the main program asks until it is gone. @return The exit code. */
int ServeEpisodes(RunSetup const& setup, std::size_t threads, distributed::ProgramMessages& messages);

} // namespace ppokit::tools
