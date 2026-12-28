// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file include/ppokit/editor/episode_values.hpp
 * @brief Every value of a recorded episode, step by step: the signals of the game, the blocks of compute.json, what the
 *        network reads, its action, V(s) and the points of each reward. And the values of a drawing at such a step.
 * @details Read beside a replay: its decision X-ray (ppokit/view/xray.hpp) and, for a project that computes from
 * signals, ppokit/view/value_trace.hpp.
 */
#pragma once

#include "ppokit/compute/block_values.hpp"
#include "ppokit/schema/task_schema.hpp"
#include "ppokit/view/value_trace.hpp"
#include "ppokit/view/xray.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace ppokit::editor {

/** @brief Where a value is on the way from the game to the points, in this order. */
enum class ValueSection : std::uint8_t
{
    Signal,
    Block,
    Input,
    Action,
    CommandBlock,
    Critic,
    Reward,
    RewardBlock
};

/** @brief Values that go together: a signal, a block, a group of the observation, one action, one reward. */
struct RecordedColumn final
{
    ValueSection section = ValueSection::Signal;
    std::string name;
    /** @brief Names of its values; empty when they have none. */
    std::vector<std::string> names;
    std::string unit;
    /** @brief Place of its first value in a row of EpisodeValues. */
    std::size_t first = 0;
    std::size_t size = 1;

    /** @brief "robot.x", "to_star.1", or the name alone for a single value. */
    std::string Label(std::size_t value) const;
};

struct RecordedEpisode final
{
    std::uint32_t number = 0;
    /** @brief Its first record. */
    std::size_t first = 0;
    /** @brief Its decisions; one more state follows the last. */
    std::size_t steps = 0;
};

/** @brief One row per state of an episode. NaN where there is nothing: an absent agent, or the action after the last step. */
using EpisodeValues = std::vector<std::vector<double>>;

/** @brief The files are open only while they are read: a timeline can be built again meanwhile. */
class EpisodeRecording final
{
public:
    /** @throws std::runtime_error when the X-ray of the replay is missing or damaged. */
    explicit EpisodeRecording(std::filesystem::path const& replay);

    std::vector<RecordedEpisode> const& Episodes() const noexcept { return episodes_; }
    std::size_t Agents() const noexcept { return agents_; }
    std::vector<RecordedColumn> const& Columns() const noexcept { return columns_; }
    /** @brief The column of this name, or null. */
    RecordedColumn const* Find(ValueSection section, std::string const& name) const noexcept;
    /** @brief Whether the signals of the game were recorded. */
    bool HasSignals() const noexcept { return signals_; }
    /** @brief Why signals that should be there are not; empty otherwise. */
    std::string const& Problem() const noexcept { return problem_; }

    /** @brief Reads one episode, as `agent` lived it. @throws std::runtime_error for a damaged file. */
    EpisodeValues Read(std::size_t episode, std::size_t agent) const;

private:
    /** @brief The recorded signals, or nothing with the reason in problem_. */
    std::optional<view::ValueTraceReader> OpenTrace(std::size_t records);
    void Add(ValueSection section, std::string name, std::size_t size, std::vector<std::string> names = {}, std::string unit = {});

    std::filesystem::path replay_;
    std::size_t agents_ = 0;
    bool signals_ = false;
    std::string problem_;
    std::vector<RecordedEpisode> episodes_;
    std::vector<RecordedColumn> columns_;
    std::size_t size_ = 0;
};

/**
 * @brief What each block of the observation drawn is worth at a recorded step, computed again from its signals: a block
 *        changed since the recording shows what it would have given.
 */
class DrawingValues final
{
public:
    /**
     * @brief Follows the drawing; nothing is done while its text is the same.
     * @param compute compute.json as drawn, or empty when the game writes everything.
     * @param game What the game writes.
     */
    void Follow(std::string const& compute, schema::TaskSchema const& game);

    /**
     * @brief The values by node of the drawing, groups included ("observation.flight").
     * @param problem Receives why nothing is computed: an unfinished drawing, a signal that was not recorded.
     */
    std::map<std::string, std::vector<double>> At(EpisodeRecording const& recording, std::vector<double> const& row, std::string& problem) const;

private:
    std::string text_;
    std::string problem_;
    std::optional<compute::BlockValues> values_;
    /** @brief The frozen policies of the drawing, and how many values each gives. */
    std::vector<std::pair<std::string, std::size_t>> policies_;
    std::vector<schema::ComputeGroup> groups_;
    /** @brief Place of each block in a row of values_. */
    std::vector<std::size_t> places_;
};

} // namespace ppokit::editor
