// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Tools/run/campaign_helpers.hpp
 * @brief Who plays a campaign with this computer; without helpers, PlayCampaign plays it.
 * @details The commands know this interface only: the network stays behind it, and PPOSTUDIO_BUILD_DISTRIBUTED=OFF leaves
 * it without an implementation.
 */
#pragma once

#include "campaign_player.hpp"

#include <cstddef>
#include <filesystem>
#include <string>

namespace ppokit::tools {

/** @brief The files a campaign plays with, and the SHA-256 they had when they were chosen. */
struct CampaignFiles final
{
    std::filesystem::path policy;
    std::string policyDigest;
    /** @brief The policy of the other side; empty without an opponent. */
    std::filesystem::path opponent;
    std::string opponentDigest;
};

class CampaignHelpers
{
public:
    virtual ~CampaignHelpers() = default;
    /**
     * @brief Plays a whole campaign with the helpers: the result of PlayCampaign, bit for bit.
     * @param players Those of this computer.
     * @param threads Threads of this computer, as in PlaySeedGroups.
     * @throws RunStopped, or the failure PlayCampaign throws.
     */
    virtual CampaignResult Play(Campaign const& campaign, CampaignFiles const& files, CampaignPlayers const& players,
        std::size_t threads, PlayControl& control) = 0;
};

} // namespace ppokit::tools
