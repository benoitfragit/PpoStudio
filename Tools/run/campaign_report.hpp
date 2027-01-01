// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief A campaign that `train` or `eval` plays, and what they say of it: the line of the console, the event of
 *        the journal, the exit code.
 */
#pragma once

#include "campaign_helpers.hpp"
#include "campaign_player.hpp"
#include "play_control.hpp"
#include "ppokit/eval/evaluation.hpp"
#include "ppokit/runtime/run_log.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>

namespace ppokit::tools {

/** @brief Exit code of a training that never passed its --until-passed suite, or an evaluation that failed. */
inline constexpr int NotPassedExitCode = 3;

/** @brief The campaign as a journal event: built-in metrics, then the aggregates. */
runtime::EvaluationRecord ToRecord(std::uint64_t update, eval::EvaluationReport const& report, bool promoted);

/** @brief One line per campaign: its verdict, then each gate with its value. */
void PrintCampaign(eval::EvaluationReport const& report, std::optional<std::uint64_t> update, bool promoted);

/** @brief The campaign played with `helpers`, or by this computer alone when it is null. */
CampaignResult PlayWith(CampaignHelpers* helpers, Campaign const& campaign, CampaignFiles const& files,
    CampaignPlayers const& players, std::size_t threads, PlayControl& control);

} // namespace ppokit::tools
