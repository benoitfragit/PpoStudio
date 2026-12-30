// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Tools/run/campaign_messages.hpp
 * @brief The messages of a campaign whose seed groups are played by several computers.
 * @details The main program sends a campaign, then packets of seed groups of it, each once the former one is answered. The other
 * one plays without waiting for the next packet, and answers each of them, soon, with what it has finished since its last answer,
 * or says why it cannot play. In the end the main program says that the campaign is over. Every number is little-endian, and a double travels as its
 * bits, so that a report does not depend on who played what. Both programs are of the same version of PPOStudio (Computers::Gather);
 * the format has its own version all the same, for a message that would come from elsewhere.
 *
 * What is read is not trusted: every reader throws std::runtime_error, never reads past the end, and asks for memory
 * in proportion to the message only.
 */
#pragma once

#include "campaign_player.hpp"
#include "ppokit/distributed/bytes.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace ppokit::tools {

enum class CampaignMessageKind : std::uint8_t
{
    Campaign = 1,
    Packet = 2,
    Played = 3,
    Failed = 4,
    Over = 5,
};

/** @brief What a campaign plays, whole: nothing is read from the project but its libraries, task, networks and settings. */
struct CampaignOrder final
{
    /** @brief Named by the packets and the answers: another campaign has another number. */
    std::uint64_t number = 0;
    /** @brief eval::SuiteToJson. */
    std::string suite;
    /** @brief The bytes of the policy file. */
    std::string policy;
    /** @brief The bytes of the policy of the other side; empty without an opponent. */
    std::string opponent;
    /** @brief Campaign::trainingState, weights and curriculum. */
    std::optional<std::string> trainingState;
    std::vector<double> weights;
    std::optional<CurriculumEvaluationContext> curriculum;
};

/** @brief Seed groups to play after those already sent. */
struct CampaignPacket final
{
    std::uint64_t campaign = 0;
    std::uint64_t number = 0;
    /** @brief In increasing order; none to hear only what is finished. */
    std::vector<std::size_t> groups;
};

/** @brief The answer to the packet `number`. */
struct PlayedPacket final
{
    std::uint64_t campaign = 0;
    std::uint64_t number = 0;
    /** @brief Those finished since the last answer, whatever the packet they came with. */
    std::vector<SeedGroupResult> groups;
};

struct FailedPacket final
{
    std::uint64_t campaign = 0;
    std::uint64_t number = 0;
    std::string reason;
};

/** @brief Nothing more of this campaign is of use: what is still being played is left. It has no answer. */
struct CampaignOver final
{
    std::uint64_t campaign = 0;
};

/** @brief Whether `message` is one of these, of any version: a program that serves several kinds of work asks it. */
bool IsCampaignMessage(distributed::Bytes const& message) noexcept;
/** @throws std::runtime_error for something else, or for another version of the format. */
CampaignMessageKind KindOfCampaignMessage(distributed::Bytes const& message);

/** @throws std::length_error for a campaign too large for one message. */
distributed::Bytes Encode(CampaignOrder const& order);
distributed::Bytes Encode(CampaignPacket const& packet);
distributed::Bytes Encode(PlayedPacket const& played);
distributed::Bytes Encode(FailedPacket const& failed);
distributed::Bytes Encode(CampaignOver const& over);

/** @throws std::runtime_error also when a policy is not the one whose digest the message holds. */
CampaignOrder ReadCampaignOrder(distributed::Bytes const& message);
CampaignPacket ReadCampaignPacket(distributed::Bytes const& message);
PlayedPacket ReadPlayedPacket(distributed::Bytes const& message);
FailedPacket ReadFailedPacket(distributed::Bytes const& message);
CampaignOver ReadCampaignOver(distributed::Bytes const& message);

} // namespace ppokit::tools
