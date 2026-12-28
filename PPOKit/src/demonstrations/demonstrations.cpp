// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file src/demonstrations/demonstrations.cpp
 * @brief Reading, checking and writing the demonstrations of a project.
 */
#include "ppokit/demonstrations/demonstrations.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <fstream>
#include <limits>
#include <locale>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <system_error>
#include <unordered_map>

namespace ppokit::demonstrations {

namespace {

constexpr std::size_t NoColumn = std::numeric_limits<std::size_t>::max();

std::string_view Trimmed(std::string_view text) noexcept
{
    auto const blank = [](char character) { return character == ' ' || character == '\r' || character == '\t'; };
    while (!text.empty() && blank(text.front())) text.remove_prefix(1);
    while (!text.empty() && blank(text.back())) text.remove_suffix(1);
    if (text.size() >= 2 && text.front() == '"' && text.back() == '"') text = text.substr(1, text.size() - 2);
    return text;
}

/** @brief The cells of a line, in a buffer used again. */
void Split(std::string_view line, char separator, std::vector<std::string_view>& cells)
{
    cells.clear();
    for (;;)
    {
        std::size_t const end = line.find(separator);
        cells.push_back(Trimmed(line.substr(0, end)));
        if (end == std::string_view::npos) return;
        line.remove_prefix(end + 1);
    }
}

/** @brief The number of a cell, or nothing when it is not a finite one. */
std::optional<float> ReadNumber(std::string_view cell, bool decimalComma)
{
    // A number of a spreadsheet is short: a longer cell is not one.
    char buffer[64];
    if (!cell.empty() && cell.front() == '+') cell.remove_prefix(1);
    if (cell.empty() || cell.size() > sizeof(buffer)) return std::nullopt;
    std::transform(cell.begin(), cell.end(), buffer,
        [decimalComma](char character) { return decimalComma && character == ',' ? '.' : character; });
    char const* const end = buffer + cell.size();
    float value = 0.F;
    auto read = std::from_chars(buffer, end, value);
    if (read.ec == std::errc::result_out_of_range)
    {
        // Too small for a float is as good as zero; too large is refused below.
        double wide = 0.0;
        read = std::from_chars(buffer, end, wide);
        value = static_cast<float>(wide);
    }
    if (read.ec != std::errc() || read.ptr != end || !std::isfinite(value)) return std::nullopt;
    return value;
}

void Append(std::string& text, float value)
{
    char buffer[32];
    auto const written = std::to_chars(buffer, buffer + sizeof(buffer), value);
    text.append(buffer, written.ptr);
}

std::string Shown(double value)
{
    std::ostringstream text;
    text.imbue(std::locale::classic());
    text << value;
    return text.str();
}

/** @brief The names of the values of one group of the observation. */
void AppendGroupNames(schema::ObservationGroup const& group, std::vector<std::string>& names)
{
    for (std::size_t element = 0; element < group.capacity; ++element)
    {
        std::string const base = "observation." + group.name + (group.isSet ? "[" + std::to_string(element) + "]" : "");
        for (std::size_t feature = 0; feature < group.features; ++feature)
        {
            names.push_back(group.featureNames.empty() ? base + "[" + std::to_string(feature) + "]"
                                                       : base + "." + group.featureNames[feature]);
        }
    }
}

bool Bounded(schema::ActionGroup const& group) noexcept
{
    return group.head == schema::ActionHead::Gaussian && group.mapping != schema::ActionMapping::None;
}

/** @brief Why the environment could not have received `value` for component `component` of `group`; empty when it could. */
std::string Refusal(schema::ActionGroup const& group, std::size_t component, float value, float const* observation)
{
    if (group.head == schema::ActionHead::Bernoulli)
        return value == 0.F || value == 1.F ? "" : "a yes/no is 1 or 0";
    if (group.head == schema::ActionHead::Categorical)
    {
        if (value < 0.F || value >= static_cast<float>(group.categories) || value != std::floor(value))
            return "the choices are the whole numbers from 0 to " + std::to_string(group.categories - 1);
        if (group.maskOffset)
        {
            auto const choice = static_cast<std::size_t>(value);
            if (!(observation[*group.maskOffset + component * group.categories + choice] > 0.5F))
                return "the observation of the same line forbids this choice";
        }
        return "";
    }
    if (!Bounded(group)) return "";
    // A program that computes a bound may miss it by a rounding error.
    double const slack = 1e-6 * std::max(1.0, std::max(std::abs(group.lowerBound), std::abs(group.upperBound)));
    if (value < group.lowerBound - slack || value > group.upperBound + slack)
        return "the command must be from " + Shown(group.lowerBound) + " to " + Shown(group.upperBound) + ", the bounds of task.json";
    return "";
}

/** @brief The lines of a text, one after the other, with their numbers. */
class LineReader final
{
public:
    explicit LineReader(std::string_view text) : rest_(text)
    {
        if (rest_.substr(0, 3) == "\xEF\xBB\xBF") rest_.remove_prefix(3);
    }
    /** @brief The next line that is not blank. */
    bool Next(std::string_view& line)
    {
        while (!rest_.empty())
        {
            std::size_t const end = rest_.find('\n');
            line = rest_.substr(0, end);
            rest_.remove_prefix(end == std::string_view::npos ? rest_.size() : end + 1);
            ++number_;
            if (line.find_first_not_of(" \r\t;,") != std::string_view::npos) return true;
        }
        return false;
    }
    std::size_t Number() const noexcept { return number_; }

private:
    std::string_view rest_;
    std::size_t number_ = 0;
};

char SeparatorOf(std::string_view header) noexcept
{
    for (char const separator : {'\t', ';'})
        if (header.find(separator) != std::string_view::npos) return separator;
    return ',';
}

std::string List(std::vector<std::string> const& names, std::size_t most)
{
    std::string text;
    for (std::size_t index = 0; index < std::min(names.size(), most); ++index) text += (index == 0 ? "" : ", ") + names[index];
    if (names.size() > most) text += " and " + std::to_string(names.size() - most) + " more";
    return text;
}

} // namespace

std::vector<std::string> ColumnNames(schema::TaskSchema const& task)
{
    std::vector<std::string> names;
    names.reserve(task.observation.size + task.actionSize);
    for (schema::ObservationGroup const& group : task.observation.groups) AppendGroupNames(group, names);
    for (schema::ActionGroup const& group : task.actions)
        for (std::string const& component : group.componentNames) names.push_back("action." + group.name + "." + component);
    return names;
}

std::string HeaderLine(schema::TaskSchema const& task)
{
    std::string line = EpisodeColumn;
    for (std::string const& name : ColumnNames(task)) line += "," + name;
    return line;
}

void ReadActive(schema::TaskSchema const& task, float const* observation, std::vector<std::uint8_t>& active)
{
    active.assign(task.actionSize, 1);
    for (schema::ActionActivity const& activity : task.activities)
    {
        bool const above = static_cast<double>(observation[activity.feature]) > activity.threshold;
        active[activity.axis] = above == (activity.test == schema::ActivityTest::Above) ? 1 : 0;
    }
}

void Demonstrations::Add(std::string_view text, std::filesystem::path const& path, schema::TaskSchema const& task)
{
    std::string const source = path.filename().string();
    std::vector<std::string> const names = ColumnNames(task);
    LineReader reader(text);
    std::string_view line;
    if (!reader.Next(line)) throw std::runtime_error(source + ": this file is empty");
    char const separator = SeparatorOf(line);
    std::vector<std::string_view> cells;
    Split(line, separator, cells);

    File file;
    file.path = path;
    std::unordered_map<std::string_view, std::size_t> known;
    for (std::size_t value = 0; value < names.size(); ++value) known.emplace(names[value], value);
    std::vector<std::size_t> valueOf(cells.size(), NoColumn);
    std::vector<std::uint8_t> found(names.size(), 0);
    std::size_t episodeColumn = NoColumn;
    std::size_t rewardColumn = NoColumn;
    std::size_t endColumn = NoColumn;
    for (std::size_t column = 0; column < cells.size(); ++column)
    {
        auto const match = known.find(cells[column]);
        std::size_t* const own = cells[column] == EpisodeColumn ? &episodeColumn
            : cells[column] == RewardColumn                     ? &rewardColumn
            : cells[column] == EndColumn                        ? &endColumn
                                                                : nullptr;
        if (match == known.end() && own == nullptr)
        {
            file.ignored.emplace_back(cells[column]);
            continue;
        }
        if (own != nullptr ? *own != NoColumn : found[match->second] != 0)
            throw std::runtime_error(source + ": the column '" + std::string(cells[column]) + "' is there twice");
        if (own != nullptr) *own = column;
        else
        {
            found[match->second] = 1;
            valueOf[column] = match->second;
        }
    }
    file.namesEpisodes = episodeColumn != NoColumn;
    file.tellsRewards = rewardColumn != NoColumn && endColumn != NoColumn;
    if (!file.tellsRewards)
    {
        // One without the other says nothing usable.
        if (rewardColumn != NoColumn) file.ignored.emplace_back(RewardColumn);
        if (endColumn != NoColumn) file.ignored.emplace_back(EndColumn);
        file.withoutRewards = "it has no columns \"reward\" and \"end\", which tell what each decision was worth";
    }
    std::vector<std::string> missing;
    for (std::size_t value = 0; value < names.size(); ++value)
        if (found[value] == 0) missing.push_back(names[value]);
    if (!missing.empty())
    {
        throw std::runtime_error(source + ": these columns are missing from its first line, which names them: " + List(missing, 6)
            + (file.ignored.empty() ? "" : " (not known: " + List(file.ignored, 6) + ")"));
    }

    std::size_t const columns = cells.size();
    std::vector<float> values(names.size());
    std::vector<float> observations;
    std::vector<float> commands;
    std::vector<float> rewards;
    std::vector<std::uint8_t> ended;
    std::vector<Episode> episodes;
    std::vector<std::uint8_t> active;
    std::set<std::string, std::less<>> closed;
    std::string current;
    std::size_t const base = Lines();
    while (reader.Next(line))
    {
        auto const refuse = [&](std::string const& reason) {
            throw std::runtime_error(source + ": line " + std::to_string(reader.Number()) + ": " + reason);
        };
        Split(line, separator, cells);
        if (cells.size() != columns)
        {
            refuse(std::to_string(cells.size()) + " cells, the first line has " + std::to_string(columns)
                + (separator == ',' ? " (with decimal commas, separate the columns with semicolons)" : ""));
        }
        for (std::size_t column = 0; column < columns; ++column)
        {
            if (valueOf[column] == NoColumn) continue;
            std::optional<float> const number = ReadNumber(cells[column], separator != ',');
            if (!number)
                refuse(names[valueOf[column]] + ": '" + std::string(cells[column].substr(0, 40)) + "' is not a number");
            values[valueOf[column]] = *number;
        }
        float const* const observation = values.data();
        float* const command = values.data() + observationSize_;
        ReadActive(task, observation, active);
        for (schema::ActionGroup const& group : task.actions)
        {
            for (std::size_t component = 0; component < group.Size(); ++component)
            {
                float& value = command[group.offset + component];
                if (active[group.offset + component] == 0)
                {
                    value = 0.F;
                    continue;
                }
                std::string const refusal = Refusal(group, component, value, observation);
                if (!refusal.empty())
                    refuse("action." + group.name + "." + group.componentNames[component] + " is " + Shown(value) + ": " + refusal);
                if (Bounded(group))
                    value = std::clamp(value, static_cast<float>(group.lowerBound), static_cast<float>(group.upperBound));
            }
        }
        float reward = 0.F;
        bool end = false;
        if (file.tellsRewards)
        {
            // A copy does not read them: what is wrong here only says that no training can learn from these rewards.
            std::string const at = "line " + std::to_string(reader.Number()) + ": ";
            std::optional<float> const told = ReadNumber(cells[rewardColumn], separator != ',');
            std::optional<float> const over = ReadNumber(cells[endColumn], separator != ',');
            if (!told) file.withoutRewards = at + "reward: '" + std::string(cells[rewardColumn].substr(0, 40)) + "' is not a number";
            else if (!over || (*over != 0.F && *over != 1.F))
            {
                file.withoutRewards = at + "end: '" + std::string(cells[endColumn].substr(0, 40))
                    + "' must be 1 when this decision ended the game, 0 otherwise";
            }
            file.tellsRewards = file.withoutRewards.empty();
            reward = told.value_or(0.F);
            end = over == 1.F;
        }
        std::string_view const episode = episodeColumn == NoColumn ? std::string_view() : cells[episodeColumn];
        if (episodes.empty() || episode != current)
        {
            if (!episodes.empty()) closed.insert(current);
            if (closed.find(episode) != closed.end())
                refuse("episode '" + std::string(episode) + "' was already over: the lines of an episode must follow one another");
            current = episode;
            episodes.push_back({files_.size(), base + observations.size() / observationSize_, 0});
        }
        else if (file.tellsRewards && ended.back() != 0)
        {
            file.tellsRewards = false;
            file.withoutRewards = "line " + std::to_string(reader.Number())
                + ": the line before ended the game (end is 1), and the episode goes on: give each game its own number in the column \"episode\"";
        }
        ++episodes.back().lines;
        observations.insert(observations.end(), observation, observation + observationSize_);
        commands.insert(commands.end(), command, command + actionSize_);
        rewards.push_back(reward);
        ended.push_back(end ? 1 : 0);
    }
    if (episodes.empty()) throw std::runtime_error(source + ": no line follows the names of the columns");
    file.episodes = episodes.size();
    file.lines = commands.size() / actionSize_;
    observations_.insert(observations_.end(), observations.begin(), observations.end());
    commands_.insert(commands_.end(), commands.begin(), commands.end());
    rewards_.insert(rewards_.end(), rewards.begin(), rewards.end());
    ended_.insert(ended_.end(), ended.begin(), ended.end());
    episodes_.insert(episodes_.end(), episodes.begin(), episodes.end());
    files_.push_back(std::move(file));
}

std::vector<std::filesystem::path> DemonstrationFiles(std::filesystem::path const& root)
{
    std::vector<std::filesystem::path> files;
    std::filesystem::path const folder = root / FolderName;
    if (!std::filesystem::is_directory(folder)) return files;
    for (auto const& entry : std::filesystem::directory_iterator(folder))
    {
        // Some machines write .CSV.
        std::string extension = entry.path().extension().string();
        std::transform(extension.begin(), extension.end(), extension.begin(),
            [](unsigned char character) { return static_cast<char>(std::tolower(character)); });
        if (entry.is_regular_file() && extension == ".csv") files.push_back(entry.path());
    }
    std::sort(files.begin(), files.end());
    return files;
}

Demonstrations LoadDemonstrations(std::filesystem::path const& root, schema::TaskSchema const& task)
{
    if (task.maximumAgents > 1)
        throw std::runtime_error("learning by imitation is for one agent, and this task is a team (task.json \"agents\")");
    if (task.observation.size == 0)
        throw std::runtime_error("learning by imitation needs an observation, and this project has none yet: draw it in Studio, Network then Observation");
    std::vector<std::filesystem::path> const files = DemonstrationFiles(root);
    if (files.empty())
    {
        throw std::runtime_error("no demonstration to learn from: record the teacher of the project with ppokit-run "
                                 "demonstrate, or put your own .csv files in " + (root / FolderName).string());
    }
    Demonstrations demonstrations(task.observation.size, task.actionSize);
    for (std::filesystem::path const& file : files)
    {
        std::ifstream in(file, std::ios::binary);
        std::ostringstream content;
        content << in.rdbuf();
        if (!in) throw std::runtime_error(file.string() + ": this file cannot be read");
        demonstrations.Add(content.str(), file, task);
    }
    return demonstrations;
}

std::vector<std::uint8_t> KeptAside(Demonstrations const& demonstrations, std::size_t every)
{
    std::vector<Episode> const& episodes = demonstrations.Episodes();
    std::vector<std::uint8_t> kept(episodes.size(), 0);
    if (every == 0) return kept;
    bool any = false;
    std::size_t place = 0;
    for (std::size_t episode = 0; episode < episodes.size(); ++episode)
    {
        place = episode != 0 && episodes[episode].file == episodes[episode - 1].file ? place + 1 : 1;
        if (place % every != 0) continue;
        kept[episode] = 1;
        any = true;
    }
    if (!any && episodes.size() > 1) kept.back() = 1;
    return kept;
}

std::vector<ChoiceShare> CountChoices(Demonstrations const& demonstrations, schema::TaskSchema const& task)
{
    std::vector<ChoiceShare> shares;
    std::vector<std::size_t> axes;
    for (schema::ActionGroup const& group : task.actions)
    {
        if (group.head == schema::ActionHead::Gaussian) continue;
        std::size_t const categories = group.head == schema::ActionHead::Bernoulli ? 2 : group.categories;
        for (std::size_t component = 0; component < group.Size(); ++component)
        {
            shares.push_back({group.name + "." + group.componentNames[component], std::vector<std::size_t>(categories, 0)});
            axes.push_back(group.offset + component);
        }
    }
    std::vector<std::uint8_t> active;
    for (std::size_t line = 0; !shares.empty() && line < demonstrations.Lines(); ++line)
    {
        ReadActive(task, demonstrations.Observation(line), active);
        for (std::size_t share = 0; share < shares.size(); ++share)
        {
            if (active[axes[share]] != 0)
                ++shares[share].counts[static_cast<std::size_t>(demonstrations.Command(line)[axes[share]])];
        }
    }
    return shares;
}

void RequirePlayable(schema::TaskSchema const& task, float const* observation, float const* command)
{
    std::vector<std::uint8_t> active;
    ReadActive(task, observation, active);
    for (schema::ActionGroup const& group : task.actions)
    {
        for (std::size_t component = 0; component < group.Size(); ++component)
        {
            float const value = command[group.offset + component];
            if (active[group.offset + component] == 0) continue;
            std::string const reason = !std::isfinite(value) ? "it is not a finite number"
                : Bounded(group) ? std::string() : Refusal(group, component, value, observation);
            if (!reason.empty())
                throw std::runtime_error("the teacher gives " + Shown(value) + " for action." + group.name + "."
                    + group.componentNames[component] + ": " + reason);
        }
    }
}

Recorder::Recorder(schema::TaskSchema const& task) : task_(task), text_(HeaderLine(task) + "," + RewardColumn + "," + EndColumn + "\n") {}

void Recorder::Add(float const* observation, float const* command, float reward, bool ended)
{
    ReadActive(task_, observation, active_);
    text_ += std::to_string(episode_);
    auto const write = [this](float value) {
        if (!std::isfinite(value)) throw std::runtime_error("demonstrations: a value of the teacher is not a finite number");
        text_ += ',';
        Append(text_, value);
    };
    for (std::size_t value = 0; value < task_.observation.size; ++value) write(observation[value]);
    for (schema::ActionGroup const& group : task_.actions)
    {
        for (std::size_t component = 0; component < group.Size(); ++component)
        {
            std::size_t const axis = group.offset + component;
            float value = active_[axis] != 0 ? command[axis] : 0.F;
            if (Bounded(group) && active_[axis] != 0 && std::isfinite(value))
                value = std::clamp(value, static_cast<float>(group.lowerBound), static_cast<float>(group.upperBound));
            write(value);
        }
    }
    write(reward);
    text_ += ended ? ",1\n" : ",0\n";
    ++lines_;
}

} // namespace ppokit::demonstrations
