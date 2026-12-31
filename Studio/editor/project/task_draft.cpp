// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Checks of a task typed from nothing, and its task.json.
 */
#include "ppokit/editor/task_draft.hpp"

#include "ppokit/schema/task_codegen.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <map>
#include <stdexcept>
#include <utility>

namespace ppokit::editor {
namespace {

using schema::ActionHead;

/** @brief Most choices of one decision, and most values of one entry: a slip of the keyboard, beyond. */
constexpr std::size_t MostChoices = 1000;
constexpr std::size_t MostValues = 1000;

/** @brief A name every generated file accepts: letters, digits and '_', starting with a letter. */
bool UsableName(std::string const& name)
{
    return !name.empty() && std::isalpha(static_cast<unsigned char>(name.front())) != 0
        && std::all_of(name.begin(), name.end(), [](unsigned char letter) { return std::isalnum(letter) != 0 || letter == '_'; });
}

std::string Quoted(std::string const& text)
{
    return nlohmann::json(text).dump();
}

/** @brief ["x", "y"] */
std::string ListOf(std::vector<std::string> const& names)
{
    std::string text = "[";
    for (std::string const& name : names) text += (text.size() > 1 ? ", " : "") + Quoted(name);
    return text + "]";
}

/** @brief "goal_reached" gives "Goal reached", the text shown beside its curve. */
std::string LabelOf(std::string name)
{
    std::replace(name.begin(), name.end(), '_', ' ');
    name.front() = static_cast<char>(std::toupper(static_cast<unsigned char>(name.front())));
    return name;
}

/** @brief How many values have each name, as the generated C++ writes it. */
std::map<std::string, std::size_t> UsesOf(std::vector<std::vector<std::string>> const& values)
{
    std::map<std::string, std::size_t> uses;
    for (std::vector<std::string> const& names : values)
        for (std::string const& name : names) ++uses[schema::ToPascalCase(name)];
    return uses;
}

/** @brief The names the values of an entry are written with: with the name of their entry where another has the same value. */
template<typename Entries>
std::vector<std::vector<std::string>> WrittenValues(Entries const& entries)
{
    std::vector<std::vector<std::string>> written;
    for (auto const& entry : entries) written.push_back(entry.values);
    std::map<std::string, std::size_t> const uses = UsesOf(written);
    for (std::size_t row = 0; row < written.size(); ++row)
        for (std::string& name : written[row])
            if (uses.at(schema::ToPascalCase(name)) > 1) name = entries[row].name + "_" + name;
    return written;
}

/** @brief The actions with the values they are written with: a choice has one, named like its action. */
std::vector<DraftAction> WithComponents(std::vector<DraftAction> actions)
{
    for (DraftAction& action : actions)
        if (action.head == ActionHead::Categorical) action.values = {action.name};
    return actions;
}

/** @brief `lines` as an object of task.json, one entry per line. */
std::string Section(std::string const& key, std::vector<std::string> const& lines)
{
    std::string text = "  " + Quoted(key) + ": {\n";
    for (std::size_t index = 0; index < lines.size(); ++index)
        text += "    " + lines[index] + (index + 1 == lines.size() ? "\n" : ",\n");
    return text + "  }";
}

std::string TextOf(TaskDraft const& draft, std::string const& project)
{
    std::vector<std::string> observations;
    auto const fields = WrittenValues(draft.observations);
    for (std::size_t row = 0; row < draft.observations.size(); ++row)
        observations.push_back(Quoted(draft.observations[row].name) + ": { \"fields\": " + ListOf(fields[row]) + " }");
    std::vector<std::string> actions;
    std::vector<DraftAction> const decisions = WithComponents(draft.actions);
    auto const components = WrittenValues(decisions);
    for (std::size_t row = 0; row < decisions.size(); ++row)
    {
        DraftAction const& action = decisions[row];
        std::string line = Quoted(action.name) + ": { \"head\": " + Quoted(schema::ActionHeadName(action.head)) + ", \"names\": "
            + ListOf(components[row]);
        if (action.head == ActionHead::Gaussian) line += ", \"bounds\": [-1, 1], \"map\": \"clip\"";
        if (action.head == ActionHead::Categorical) line += ", \"categories\": " + std::to_string(action.choices);
        actions.push_back(line + " }");
    }
    std::vector<std::string> rewards;
    for (DraftReward const& reward : draft.rewards)
        rewards.push_back(Quoted(reward.name) + ": { \"label\": " + Quoted(LabelOf(reward.name)) + ", \"weight\": "
            + nlohmann::json(reward.weight).dump() + " }");
    return "{\n  \"schema\": \"ppokit.task/1\",\n  \"name\": " + Quoted(project) + ",\n  \"namespace\": " + Quoted(project + "_game") + ",\n"
        + Section("observation", observations) + ",\n" + Section("actions", actions) + ",\n" + Section("rewards", rewards)
        + ",\n  \"metrics\": {\n    \"success\": { \"kind\": \"flag\" }\n  }\n}\n";
}

/** @brief The reason the schema or the generated C++ refuses `text`; empty when neither does. */
std::string Refusal(std::string const& text)
{
    try
    {
        schema::RequireNewProjectNames(schema::ParseTaskSchema(text, "task.json"));
        return {};
    }
    catch (std::exception const& error)
    {
        return error.what();
    }
}

/** @brief Problem of the name of `row`, alone and beside the names of the other rows. */
template<typename Entries>
std::string NameProblem(Entries const& entries, std::size_t row)
{
    std::string const& name = entries[row].name;
    if (name.empty()) return "Give it a name.";
    if (!UsableName(name)) return "Start the name with a letter.";
    for (std::size_t other = 0; other < entries.size(); ++other)
        if (other != row && schema::ToPascalCase(entries[other].name) == schema::ToPascalCase(name)) return "This name is already used.";
    return {};
}

std::string ValuesProblem(std::vector<std::string> const& values, char const* none)
{
    if (values.empty()) return none;
    if (values.size() > MostValues) return "Keep at most " + std::to_string(MostValues) + " values.";
    std::vector<std::string> seen;
    for (std::string const& value : values)
    {
        if (!UsableName(value)) return "Start each value with a letter.";
        std::string const written = schema::ToPascalCase(value);
        if (std::find(seen.begin(), seen.end(), written) != seen.end()) return "'" + value + "' is there twice.";
        seen.push_back(written);
    }
    return {};
}

/** @brief A value that another entry has too once written: the x of ship is ship_x beside another x, and so may be a third one. */
template<typename Entries>
std::string ClashProblem(Entries const& entries, std::size_t row)
{
    std::vector<std::vector<std::string>> const written = WrittenValues(entries);
    std::map<std::string, std::size_t> const uses = UsesOf(written);
    for (std::string const& name : written[row])
        if (uses.at(schema::ToPascalCase(name)) > 1) return "'" + name + "' is already used.";
    return {};
}

/** @brief A draft whose other sections are filled in, to check one entry, as it is written, with the real rules. */
TaskDraft Alone(TaskDraft const& draft, TaskSection section, std::size_t row)
{
    TaskDraft alone{{{"seen", {"seen"}}}, {{"points", 1.0}}, {{"move", ActionHead::Gaussian, {"move"}, 3}}};
    if (section == TaskSection::Observation) alone.observations = {{draft.observations[row].name, WrittenValues(draft.observations)[row]}};
    if (section == TaskSection::Reward) alone.rewards = {draft.rewards[row]};
    if (section == TaskSection::Action)
    {
        alone.actions = {draft.actions[row]};
        alone.actions[0].values = WrittenValues(WithComponents(draft.actions))[row];
    }
    return alone;
}

/** @brief The word `alone` is refused for, each one of its `entry` tried in turn: a value, else the name. */
template<typename Entry>
std::string RefusedWord(TaskDraft const& alone, Entry& entry)
{
    std::string const name = std::exchange(entry.name, "entry");
    std::vector<std::string> const values = entry.values;
    for (std::string const& value : values)
    {
        entry.values = {value};
        if (!Refusal(TextOf(alone, "draft")).empty()) return value;
    }
    return name;
}

} // namespace

std::vector<std::string> NamesIn(std::string const& typed)
{
    std::vector<std::string> names;
    std::string name;
    for (char const letter : typed + ",")
    {
        if (letter != ',' && letter != ' ' && letter != ';') name += letter;
        else if (!name.empty()) names.push_back(std::exchange(name, {}));
    }
    return names;
}

std::string EntryProblem(TaskDraft const& draft, TaskSection section, std::size_t row)
{
    std::string problem;
    switch (section)
    {
    case TaskSection::Observation:
        problem = NameProblem(draft.observations, row);
        if (problem.empty()) problem = ValuesProblem(draft.observations[row].values, "Name its values, such as x, y.");
        if (problem.empty()) problem = ClashProblem(draft.observations, row);
        break;
    case TaskSection::Reward:
        problem = NameProblem(draft.rewards, row);
        if (problem.empty() && !std::isfinite(draft.rewards[row].weight)) problem = "Type a number.";
        break;
    case TaskSection::Action:
    {
        DraftAction const& action = draft.actions[row];
        problem = NameProblem(draft.actions, row);
        if (!problem.empty()) break;
        if (action.head != ActionHead::Categorical) problem = ValuesProblem(action.values, "Name what it sets, such as x, y.");
        else if (action.choices < 2 || action.choices > MostChoices) problem = "Between 2 and " + std::to_string(MostChoices) + " choices.";
        if (problem.empty()) problem = ClashProblem(WithComponents(draft.actions), row);
        break;
    }
    }
    if (!problem.empty()) return problem;
    // What is left is a word the generated C++ keeps for itself.
    TaskDraft alone = Alone(draft, section, row);
    if (Refusal(TextOf(alone, "draft")).empty()) return {};
    std::string const word = section == TaskSection::Observation ? RefusedWord(alone, alone.observations[0])
        : section == TaskSection::Action                         ? RefusedWord(alone, alone.actions[0])
                                                                 : alone.rewards[0].name;
    return "Choose another name: '" + word + "' is reserved.";
}

std::string DraftTaskText(TaskDraft const& draft, std::string const& project)
{
    if (draft.observations.empty()) throw std::runtime_error("Add an observation first.");
    if (draft.rewards.empty()) throw std::runtime_error("Add a reward first.");
    if (draft.actions.empty()) throw std::runtime_error("Add an action first.");
    struct Rows final { TaskSection section; std::size_t count; };
    for (Rows const rows : {Rows{TaskSection::Observation, draft.observations.size()}, Rows{TaskSection::Reward, draft.rewards.size()},
             Rows{TaskSection::Action, draft.actions.size()}})
        for (std::size_t row = 0; row < rows.count; ++row)
            if (std::string const problem = EntryProblem(draft, rows.section, row); !problem.empty()) throw std::runtime_error(problem);
    std::string text = TextOf(draft, project);
    if (std::string const refusal = Refusal(text); !refusal.empty()) throw std::runtime_error(refusal);
    return text;
}

} // namespace ppokit::editor
