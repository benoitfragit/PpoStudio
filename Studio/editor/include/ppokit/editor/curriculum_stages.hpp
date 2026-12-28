// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file include/ppokit/editor/curriculum_stages.hpp
 * @brief The stages of a curriculum changed one gesture at a time: a file made from nothing, stages added, copied, moved,
 *        removed and named, what each one sets, what passes it, and the replay of former stages.
 * @details Every change gives another document of the common format ("ppokit.curriculum/1") that ppokit-run reads, or
 * throws std::invalid_argument with a short reason. The shares of the replay ("rehearsal_weights") follow their stages.
 *
 * @code
 * document = CopyStage(document, 0);              // "easy" gives "easy_2", right after it
 * document = SetStageValue(document, 1, "wind", {5, 10});
 * @endcode
 */
#pragma once

#include "ppokit/editor/settings_layout.hpp"
#include "ppokit/schema/project.hpp"
#include "ppokit/schema/task_schema.hpp"

#include <cstddef>
#include <optional>
#include <string>
#include <vector>

namespace ppokit::editor {

/** @brief A curriculum of one stage, which sets what the task has by default. */
SettingsJson NewCurriculum(schema::TaskSchema const& task);

/**
 * @brief Writes curriculum.json beside project.json, unless it is there, and names it in project.json; nothing else of
 *        project.json changes.
 * @throws std::runtime_error when a file cannot be read or written.
 */
void DeclareCurriculum(schema::Project& project, schema::TaskSchema const& task);

/** @brief A stage of the task's default values after stage `after`, passed as that one is. */
SettingsJson AddStage(SettingsJson document, std::size_t after, schema::TaskSchema const& task);
/** @brief The same stage once more, right after itself. */
SettingsJson CopyStage(SettingsJson document, std::size_t stage);
/** @brief A stage takes the place `to`. A share of a stage that now comes later is dropped: only former stages are replayed. */
SettingsJson MoveStage(SettingsJson document, std::size_t from, std::size_t to);
/** @brief The last stage left cannot be removed. */
SettingsJson RemoveStage(SettingsJson document, std::size_t stage);
SettingsJson RenameStage(SettingsJson document, std::size_t stage, std::string const& name);

/** @brief What a stage sets first for a parameter: its default, as a range for a number, as the games of PPOKit read it. */
SettingsJson FirstStageValue(schema::ScenarioParameter const& parameter);
/** @brief Sets a value of a stage, or removes it when null: the environment then keeps its own. */
SettingsJson SetStageValue(SettingsJson document, std::size_t stage, std::string const& name, SettingsJson const& value);

/** @brief The metrics that say yes or no of an episode: those that may pass a stage. */
std::vector<std::string> StageMetrics(schema::TaskSchema const& task);
/** @brief A stage is passed when enough episodes hold `metric`. The numbers it had are kept if it was already so. */
SettingsJson PassOnEpisodes(SettingsJson document, std::size_t stage, std::string const& metric);
/** @brief A stage is passed when an evaluation passes, or when its `metric` reaches a value if one is given. */
SettingsJson PassOnEvaluation(SettingsJson document, std::size_t stage, std::string const& suite, std::string const& metric);
SettingsJson PassOnUpdates(SettingsJson document, std::size_t stage);
/** @brief Whether the training leaves the stage by itself once it is passed. */
SettingsJson SetAutoAdvance(SettingsJson document, std::size_t stage, bool advances);

/** @brief How former stages are played again. */
struct Rehearsal final
{
    /** @brief One block out of so many replays a former stage; 0 for none. */
    std::size_t everyBlocks = 0;
    std::uint64_t blockUpdates = 20;
    /** @brief The blocks are counted from the start of the run, not from that of the stage. */
    bool fromRun = false;
};
Rehearsal RehearsalOf(SettingsJson const& document);
SettingsJson SetRehearsal(SettingsJson document, Rehearsal const& rehearsal);
/** @brief The blocks of a stage by stage of the document, up to itself; empty when it follows the rule of every stage. */
std::vector<std::uint32_t> SharesOf(SettingsJson const& document, std::size_t stage);
/** @brief Empty shares go back to the rule of every stage. */
SettingsJson SetShares(SettingsJson document, std::size_t stage, std::vector<std::uint32_t> const& blocks);

} // namespace ppokit::editor
