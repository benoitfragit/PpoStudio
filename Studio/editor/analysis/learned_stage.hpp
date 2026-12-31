// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file learned_stage.hpp
 * @brief The updates of the stage being learned, for a curriculum whose rehearsals make the stages alternate.
 * @details Each stage pays on its own scale, so only updates of one stage compare. A curriculum moves on to new
 * stages and rehearses former ones: the stage that appeared last is the one being learned. Internal to the editor
 * library.
 */
#pragma once

#include "ppokit/editor/run_health.hpp"

#include <algorithm>
#include <optional>
#include <set>
#include <string_view>

namespace ppokit::editor {

/** @brief The stage being learned, without the rehearsals that interrupt it. */
struct LearnedStage final
{
    /**
     * @brief The header, the weight changes and the last updates of that stage, under their own numbers: enough for
     *        a trend when the run has them. Never empty; only rehearsals are missing between two of them.
     */
    runtime::RunLog log;
    /** @brief The first update of the run in that stage. */
    std::uint64_t since = 0;
};

/**
 * @brief The stage being learned when the last updates alternate with rehearsals.
 * @return Nothing when they all play one stage, or when no stage came back: the journal is then read as it is.
 */
inline std::optional<LearnedStage> WithoutRehearsals(runtime::RunLog const& journal)
{
    constexpr std::size_t Span = HealthWindow + TrendDistance;
    auto const begin = journal.updates.begin();
    auto const end = journal.updates.end();
    if (std::all_of(end - static_cast<std::ptrdiff_t>(std::min(journal.updates.size(), Span)), end,
            [&](runtime::UpdateRecord const& row) { return row.stage == journal.updates.back().stage; }))
        return std::nullopt;
    auto first = begin;
    std::set<std::string_view> seen;
    for (auto row = begin; row != end; ++row)
        if (seen.insert(row->stage).second) first = row;
    auto const learned = [&](runtime::UpdateRecord const& row) { return row.stage == first->stage; };
    // Until it comes back, another stage after it may as well be a run started again at an earlier one.
    if (std::none_of(std::find_if_not(first, end, learned), end, learned)) return std::nullopt;

    LearnedStage stage;
    stage.since = first->update;
    std::size_t returns = 0;
    for (auto row = end; row != first && returns < Span;)
    {
        --row;
        // An update missing from the journal may hide a change: what comes before it does not compare.
        if (row + 1 != end && row->update + 1 != (row + 1)->update) break;
        if (!learned(*row)) continue;
        returns += row->rewards.episodes != 0 ? 1 : 0;
        stage.log.updates.push_back(*row);
    }
    if (stage.log.updates.empty()) return std::nullopt;
    std::reverse(stage.log.updates.begin(), stage.log.updates.end());
    stage.log.header = journal.header;
    stage.log.weightChanges = journal.weightChanges;
    return stage;
}

} // namespace ppokit::editor
