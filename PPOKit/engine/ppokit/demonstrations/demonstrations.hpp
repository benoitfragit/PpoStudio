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
 *
 * Two more columns, both or neither, tell what each decision was worth: `reward`, the total reward of the step, and
 * `end`, 1 when the step ended the game and 0 otherwise (a game cut by its time limit is not ended). A copy does not
 * read them; an algorithm that goes on from the demonstrations needs them.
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
/** @brief The training.json the project had before it copied a teacher: Studio keeps it, and the training after the copy takes it. */
inline constexpr char const* FormerTrainingFile = "demonstrations/former.training.json";
/** @brief The column that numbers the episodes. */
inline constexpr char const* EpisodeColumn = "episode";
/** @brief The columns of what a decision was worth. */
inline constexpr char const* RewardColumn = "reward";
inline constexpr char const* EndColumn = "end";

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
    /** @brief True with the columns "reward" and "end", and nothing in them that cannot be used. */
    bool tellsRewards = false;
    /** @brief Why not, to be said after the name of the file; empty when it does. A copy needs neither. */
    std::string withoutRewards;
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
    /** @brief The reward of the step, 0 for a file that does not tell it (File::tellsRewards). */
    float Reward(std::size_t line) const noexcept { return rewards_[line]; }
    /** @brief Whether the step ended the game; false for a file that does not tell it. */
    bool Ended(std::size_t line) const noexcept { return ended_[line] != 0; }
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
    std::vector<float> rewards_;
    std::vector<std::uint8_t> ended_;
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

/**
 * @brief Refuses a command of a teacher that no policy could give: not a finite number, or not one of the choices.
 * @details Components that do not count for `observation` are left out, and a bounded command is brought within its bounds
 * by its caller: neither is a fault.
 * @throws std::runtime_error naming the action, its value and what is expected.
 */
void RequirePlayable(schema::TaskSchema const& task, float const* observation, float const* command);

/** @brief Writes a file of demonstrations: exactly the values given, to the last bit. */
class Recorder final
{
public:
    explicit Recorder(schema::TaskSchema const& task);

    void StartEpisode() noexcept { ++episode_; }
    /**
     * @brief One decision; a component that does not count is written 0, a bounded command within its bounds.
     * @param reward The total reward of the step it led to.
     * @param ended Whether that step ended the game (not: a time limit cut it).
     */
    void Add(float const* observation, float const* command, float reward, bool ended);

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
