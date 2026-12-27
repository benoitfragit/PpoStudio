// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file PPOKit/engine/ppokit/demonstrations/demonstrations.hpp
 * @brief The demonstrations of a project: what a teacher saw and what it did, in text files anyone can write.
 * @details They are the `*.csv` files of the folder `demonstrations/`, read in the order of their names:
 *
 *     episode,observation.plant.level1,observation.plant.level2,action.pumps.pump1
 *     1,0.52,0.31,-0.2
 *     1,0.53,0.30,-0.1
 *     2,0.12,0.77,0.6
 *
 * One line per decision: what the agent would have seen, then what the environment received: a command in its own
 * unit (after "map": "tanh", if any), the number of a choice from 0, 1 or 0 for a yes/no. The names are those of
 * task.json (ColumnNames), in any order; other columns are ignored. Without a column `episode` the file is one
 * episode. A spreadsheet may write them: the separator is a comma, a semicolon or a tab, and the decimal mark may be a
 * comma when the separator is not.
 */
#pragma once

#include "ppokit/schema/task_schema.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace ppokit::demonstrations {

/** @brief The folder of a project that holds its demonstrations. */
inline constexpr char const* FolderName = "demonstrations";
/** @brief The column that numbers the episodes. */
inline constexpr char const* EpisodeColumn = "episode";

/** @brief One file, once read. */
struct File final
{
    std::filesystem::path path;
    std::size_t episodes = 0;
    std::size_t lines = 0;
    /** @brief Columns that task.json does not name: they were not read. */
    std::vector<std::string> ignored;
    /** @brief False without a column "episode": its lines are one episode. */
    bool namesEpisodes = true;
};

/** @brief Consecutive lines, from the start of an episode to its end. */
struct Episode final
{
    std::size_t file = 0;
    std::size_t first = 0;
    std::size_t lines = 0;
};

/** @brief Every demonstration of a project, checked against its task. */
class Demonstrations final
{
public:
    Demonstrations(std::size_t observationSize, std::size_t actionSize)
        : observationSize_(observationSize), actionSize_(actionSize)
    {
    }

    std::size_t Lines() const noexcept { return commands_.size() / actionSize_; }
    float const* Observation(std::size_t line) const noexcept { return observations_.data() + line * observationSize_; }
    /** @brief What the environment received, one value per component of the action. */
    float const* Command(std::size_t line) const noexcept { return commands_.data() + line * actionSize_; }
    std::vector<Episode> const& Episodes() const noexcept { return episodes_; }
    std::vector<File> const& Files() const noexcept { return files_; }

    /**
     * @brief Reads one more file.
     * @param text Its content.
     * @param path Its name, for the messages.
     * @throws std::runtime_error naming the file, the line and the column of what cannot be used; nothing is added.
     */
    void Add(std::string_view text, std::filesystem::path const& path, schema::TaskSchema const& task);

private:
    std::size_t observationSize_;
    std::size_t actionSize_;
    std::vector<float> observations_;
    std::vector<float> commands_;
    std::vector<Episode> episodes_;
    std::vector<File> files_;
};

/** @brief The names of the values of a line but `episode`: the observation, then the action, as task.json orders them. */
std::vector<std::string> ColumnNames(schema::TaskSchema const& task);

/** @brief The first line of a file of demonstrations of `task`, with commas. */
std::string HeaderLine(schema::TaskSchema const& task);

/** @brief The files of the project `root`, in the order they are read; none without the folder. */
std::vector<std::filesystem::path> DemonstrationFiles(std::filesystem::path const& root);

/**
 * @brief Reads every file of the project `root`.
 * @throws std::runtime_error when there is none, or for one that cannot be used.
 */
Demonstrations LoadDemonstrations(std::filesystem::path const& root, schema::TaskSchema const& task);

/**
 * @brief The episodes kept aside to check a copy on what it did not learn from: every `every`-th of each file, so that
 *        adding a file, or episodes at the end of one, moves none of the others.
 * @param every 0 keeps none. When no file is long enough, the last episode is kept, unless it is alone.
 * @return One flag per episode.
 */
std::vector<std::uint8_t> KeptAside(Demonstrations const& demonstrations, std::size_t every);

/** @brief How often each category of a choice is demonstrated, over the lines where the choice is active. */
struct ChoiceShare final
{
    std::string name;
    std::vector<std::size_t> counts;
};

/** @brief For each categorical or yes/no component of the action. A category never shown cannot be learned. */
std::vector<ChoiceShare> CountChoices(Demonstrations const& demonstrations, schema::TaskSchema const& task);

/** @brief Whether each component of the action counts for `observation` (task.json "active"). */
void ReadActive(schema::TaskSchema const& task, float const* observation, std::vector<std::uint8_t>& active);

/** @brief Writes a file of demonstrations: exactly the values given, to the last bit. */
class Recorder final
{
public:
    explicit Recorder(schema::TaskSchema const& task);

    void StartEpisode() noexcept { ++episode_; }
    /** @brief One decision; a component that does not count is written 0, a bounded command within its bounds. */
    void Add(float const* observation, float const* command);

    std::size_t Lines() const noexcept { return lines_; }
    std::string const& Text() const noexcept { return text_; }

private:
    schema::TaskSchema const& task_;
    std::string text_;
    std::vector<std::uint8_t> active_;
    std::size_t episode_ = 0;
    std::size_t lines_ = 0;
};

} // namespace ppokit::demonstrations
