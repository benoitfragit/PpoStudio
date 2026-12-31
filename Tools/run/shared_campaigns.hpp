// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Tools/run/shared_campaigns.hpp
 * @brief The seed groups of a campaign shared between this computer and programs that answer campaign_messages.hpp.
 * @details Each thread of this computer takes a group when it is free, and each other computer always holds a little more than its
 * threads play, so that a fast one plays more and nobody waits. The groups of a computer that goes away are played by the others. In
 * the end those of a slow one are played by the others as well: a group gives the same results everywhere, and the first ones count.
 *
 * What a helper cannot play is played here in the end: when the game itself fails, the command stops with the failure that
 * one computer alone would have given.
 */
#pragma once

#include "campaign_helpers.hpp"
#include "computers_session.hpp"
#include "ppokit/distributed/computers.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace ppokit::tools {

/** @brief A program that plays seed groups: serve-episodes, or another one that answers the same messages. */
struct CampaignProgram final
{
    /** @brief The name of its computer. */
    std::string computer;
    std::size_t threads = 1;
    std::shared_ptr<distributed::RemoteProgram> program;
};

class SharedCampaigns final : public CampaignHelpers
{
public:
    using Say = std::function<void(std::string const&)>;

    /** @param say Hears one line at a time, from the thread that calls Play. */
    SharedCampaigns(std::vector<CampaignProgram> programs, Say say);

    /** @details A program that is lost, or cannot play, is forgotten: Programs tells those that are left. */
    CampaignResult Play(Campaign const& campaign, CampaignFiles const& files, CampaignPlayers const& players,
        std::size_t threads, PlayControl& control) override;

    std::vector<CampaignProgram> const& Programs() const noexcept { return programs_; }
    /** @brief Seed groups that others played in the last campaign. */
    std::size_t PlayedElsewhere() const noexcept { return elsewhere_; }

private:
    std::vector<CampaignProgram> programs_;
    Say say_;
    std::uint64_t campaigns_ = 0;
    std::size_t elsewhere_ = 0;
};

/**
 * @brief `--computers` of an evaluation: serve-episodes on each computer of a session.
 * @details The first campaign that can be shared waits for the computers added, sends them the project and starts their programs:
 * nobody is asked anything for those that this computer plays alone.
 */
class EvaluationComputers final : public CampaignHelpers
{
public:
    EvaluationComputers(std::filesystem::path project, distributed::ProgressListener listener);

    CampaignResult Play(Campaign const& campaign, CampaignFiles const& files, CampaignPlayers const& players,
        std::size_t threads, PlayControl& control) override;

private:
    std::filesystem::path project_;
    distributed::ProgressListener listener_;
    /** @brief Null before a campaign can be shared. */
    std::unique_ptr<ComputersSession> session_;
    /** @brief After the session: its programs end first. */
    SharedCampaigns campaigns_;
};

} // namespace ppokit::tools
