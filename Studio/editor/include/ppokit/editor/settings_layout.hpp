// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file include/ppokit/editor/settings_layout.hpp
 * @brief How a JSON settings file is laid out as a form: plain values in rows, lists of
 *        similar entries in tables, the rest in groups; plus the curriculum progress said
 *        in plain words.
 * @details The studio shows files whose fields it does not know: the scenario of an
 * environment, a curriculum of stages, a schedule of gates. Rather than the raw JSON tree,
 * it shows each object as a form, the way the Training page shows PPO parameters:
 *
 * @verbatim
 *   { "levels": 6, "rolloutStartShare": 0.15,            Levels                6
 *     "stages": [ { "name": "offset", "gearUpShare": 0 },    Rollout start share   0.15
 *                 { "name": "high-far", "gearUpShare": 0.5 } ] }
 *                                                        Stages (2)
 *                                                        Name       Gear up share
 *                                                        offset     0
 *                                                        high-far   0.5
 * @endverbatim
 *
 * This header decides the layout and the wording only (no GUI, tested on every platform);
 * the studio draws it. No field name is known here: the layout follows the shape of the
 * values, so that it holds for any project.
 */
#pragma once

#include "ppokit/runtime/curriculum.hpp"

#include <nlohmann/json.hpp>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace ppokit::editor {

/** @brief JSON that keeps the order of the file, as the studio shows it. */
using SettingsJson = nlohmann::ordered_json;

/** @brief How one member of a settings object is shown. */
enum class SettingsKind
{
    /** @brief One row: a number, a text, a switch, or a short list of them. */
    Field,
    /** @brief A table: several entries with the same fields (stages, gates, entities). */
    Records,
    /** @brief A titled group holding a form of its own. */
    Group,
};

/** @brief Columns and rows of a table of records. */
struct RecordTable final
{
    /** @brief True when the records are the members of an object: their keys name the rows. */
    bool keyed = false;
    /** @brief Field keys, in the order of the file; the naming field ("name" or "id") first. */
    std::vector<std::string> columns;
    /**
     * @brief True when the records have too many different fields for one column each: the
     *        columns are then the fields every record has, and the others are shown together
     *        in a last column (OtherFields).
     */
    bool others = false;
    /** @brief Key of each record inside the collection: a member key, or an index as text. */
    std::vector<std::string> rows;
};

/**
 * @brief Most field columns a table of records may have. Records with more fields keep the
 *        fields they all share as columns; with nothing in common they are shown as groups.
 */
inline constexpr std::size_t MaximumRecordColumns = 10;
/** @brief Longest list of plain values shown (and edited) in one row. */
inline constexpr std::size_t MaximumInlineValues = 4;

/**
 * @brief Label of a field from its key: "thresholdPercent", "max_seconds" and "gear-up"
 *        become "Threshold percent", "Max seconds" and "Gear up". Acronyms are kept.
 */
std::string FieldCaption(std::string_view key);

/**
 * @brief A value on one line, without JSON punctuation where it is not needed:
 *        `0.5`, `yes`, `approach`, `[8, 12]`, `start_distance [0.2, 0.5]`, `-` for nothing.
 */
std::string CompactValue(SettingsJson const& value);

/**
 * @brief A long text cut for display: its first `limit` bytes (never inside a UTF-8
 *        character), then "... (N characters)". `counted` false leaves the count out. A shorter text is returned whole.
 */
std::string ShortenText(std::string_view text, std::size_t limit, bool counted = true);

/**
 * @brief True when CompactValue(value) says everything `value` holds. False when it only
 *        counts entries (a list of structures): the form then shows the value in full elsewhere.
 */
bool SummaryIsComplete(SettingsJson const& value);

/** @brief True for a number, a text, a switch or null. */
bool IsPlainValue(SettingsJson const& value) noexcept;

/** @brief How `value` is shown inside a form. */
SettingsKind KindOf(SettingsJson const& value);

/**
 * @brief Lays out a collection of records as a table.
 * @param collection A value for which KindOf returns SettingsKind::Records.
 * @throws std::invalid_argument for another value.
 */
RecordTable LayOutRecords(SettingsJson const& collection);

/**
 * @brief The fields of a record that have no column, on one line:
 *        "Bearing degrees [8, 12], Distance meters [7000, 9000]"; "-" when there is none.
 * @param record One record of the collection `table` was laid out from.
 */
std::string OtherFields(SettingsJson const& record, RecordTable const& table);

/**
 * @brief Row of the record called `name` (by its "name" or "id" field, or its member key).
 * @return The row index in LayOutRecords(collection).rows, or nothing.
 */
std::optional<std::size_t> RecordNamed(SettingsJson const& collection, std::string_view name);

/** @brief Where a curriculum stands, in sentences, from a curriculum status file. */
struct CurriculumProgress final
{
    /** @brief Stage being validated. */
    std::string stage;
    /** @brief Zero-based index of that stage, and the number of stages. */
    std::size_t index = 0;
    std::size_t count = 0;
    bool completed = false;
    /** @brief Update of the training the status was written at. */
    std::uint64_t update = 0;
    /** @brief "Stage 1 of 2: near", or "Completed: all 2 stages passed". */
    std::string position;
    /**
     * @brief "Moves on when 80 % of 50 episodes succeed."; for the last stage, which nothing
     *        follows, "The curriculum is completed when 80 % of 50 episodes succeed.".
     */
    std::string rule;
    /** @brief "71 % success over 31 of 50 episodes"; empty before the first episode, or when episodes are not counted. */
    std::string window;
    /** @brief True when the stage is passed on the episodes of the training: `window` then says where it stands. */
    bool countsEpisodes = false;
    /** @brief Last decision of the curriculum engine, as it worded it. */
    std::string reason;
    /**
     * @brief The standing on one short line, for the page of the run:
     *        "Stage 3 of 6: downwind · 78 % success, moves on at 92 %",
     *        "Stage 6 of 6: full · 44 % success, completes at 80 %" (the last stage is not passed yet),
     *        "Curriculum completed: all 6 stages passed".
     */
    std::string summary;
};

/**
 * @brief Reads a `ppokit.curriculum-status/1` document (written by ppokit-run).
 * @return Nothing for another document.
 */
std::optional<CurriculumProgress> ReadCurriculumProgress(SettingsJson const& status);

/** @brief "Stage 2 of 3: far": a stage by its place (`index` counts from 0) and its name. */
std::string StagePosition(std::size_t index, std::size_t count, std::string const& name);

/**
 * @brief A promotion rule cut around the numbers of the curriculum file it is made of, so
 *        that a page may put a field in place of each number.
 * @details "Moves on when 80 % of 50 episodes succeed." is the words "Moves on when",
 *          "% of", "episodes succeed." around the values of "threshold" and "window".
 */
struct PromotionSentence final
{
    /** @brief The words, in order; one more than `fields`. */
    std::vector<std::string> words;
    /** @brief Keys of the "promotion" of the stage whose values go between the words. */
    std::vector<std::string> fields;
    /** @brief Those values as the sentence shows them ("80" for a threshold of 0.8 counted in percent). */
    std::vector<std::string> values;
    /** @brief True when "threshold" is a share of episodes, shown in percent. */
    bool percent = false;
    /** @brief What follows the sentence: a held stage, a time limit. Empty for most stages. */
    std::string notes;
};

/**
 * @brief The promotion rule of a stage of a curriculum plan, cut around its numbers.
 * @param stage A stage of the plan ppokit-run executes (runtime::LoadOrchestrationPlan).
 * @param last True for the last stage of the plan: passing it completes the curriculum.
 */
PromotionSentence PromotionWords(runtime::OrchestrationStage const& stage, bool last);

/**
 * @brief The promotion rule of a stage of a curriculum plan, in one or two sentences:
 *        "Moves on when 80 % of 50 episodes succeed.", with the same words as the rule of a
 *        status (CurriculumProgress::rule).
 * @param stage A stage of the plan ppokit-run executes (runtime::LoadOrchestrationPlan).
 * @param last True for the last stage of the plan, which nothing follows: "The curriculum is
 *        completed when 80 % of 50 episodes succeed.".
 * @return The sentence; it also says a held stage and a time limit.
 */
std::string PromotionRule(runtime::OrchestrationStage const& stage, bool last = false);

} // namespace ppokit::editor
