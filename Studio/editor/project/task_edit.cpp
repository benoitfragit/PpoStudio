// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Update one entry without reconstructing the file from the schema's defaults.
 */
#include "ppokit/editor/task_edit.hpp"

#include "task_update.hpp"

#include "ppokit/artifacts/text_file.hpp"
#include "ppokit/schema/block_graph_schema.hpp"
#include "ppokit/schema/task_codegen.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <set>
#include <stdexcept>
#include <utility>

namespace ppokit::editor {
namespace {

using Json = nlohmann::ordered_json;

// Match the graph reader's largest layer. In particular, reject huge counts before the
// task reader allocates per-feature normalization arrays or multiplies mask dimensions.
constexpr std::size_t LargestWidth = std::size_t{1} << 20U;
constexpr char Duplicate[] = "This name is already used. Choose another name.";

template<typename Entries>
auto const& Find(Entries const& entries, std::string const& name)
{
    auto const found = std::find_if(entries.begin(), entries.end(), [&](auto const& entry) { return entry.name == name; });
    if (found == entries.end()) throw std::runtime_error("This entry is missing. Reopen the task and try again.");
    return *found;
}

std::string Unused(std::string const& prefix, std::set<std::string> const& taken)
{
    for (std::size_t index = 1; ; ++index)
    {
        std::string name = prefix + "_" + std::to_string(index);
        if (!taken.count(schema::ToPascalCase(name))) return name;
    }
}

template<typename Entries>
std::string UnusedGroup(std::string const& prefix, Entries const& entries)
{
    std::set<std::string> taken;
    for (auto const& group : entries) taken.insert(schema::ToPascalCase(group.name));
    return Unused(prefix, taken);
}

void CheckNames(std::vector<std::string> const& names)
{
    std::set<std::string> seen;
    for (auto const& name : names)
    {
        if (name.empty()) throw std::runtime_error("Enter a name for each row.");
        if (!seen.insert(name).second) throw std::runtime_error(Duplicate);
    }
}

bool PerFieldNormalization(Json const& group)
{
    if (!group.contains("normalize")) return false;
    auto const& settings = group.at("normalize");
    return (settings.contains("center") && settings.at("center").is_array())
        || (settings.contains("scale") && settings.at("scale").is_array());
}

// A deleted row must not pass its references to a new row with the same spelling.
std::size_t ReferencedRow(TaskEdit const& edit, std::string const& name, std::string const& reason)
{
    // A caller replacing the list wholesale may have removed rows without recording their identity.
    auto const& rows = edit.originalNames.size() > edit.names.size() ? edit.names : edit.originalNames;
    auto const found = std::find(rows.begin(), rows.end(), name);
    if (found == rows.end()) throw std::runtime_error("Keep '" + name + "'. " + reason);
    return static_cast<std::size_t>(found - rows.begin());
}

// The parser checks index bounds, but an index that still fits may now refer to another field.
// Resolve positional references against the original names before changing the list.
void KeepFieldReferences(Json& group, Json& actions, schema::ObservationGroup const& old, TaskEdit const& edit,
    bool replaceMask)
{
    auto const& names = edit.names;
    if (old.featureNames.empty() || old.featureNames == names) return;
    if (PerFieldNormalization(group))
    {
        // Renaming in place is safe. Moving an existing field would silently change its center or scale.
        std::set<std::string> const previous(old.featureNames.begin(), old.featureNames.end());
        for (std::size_t i = 0; i < names.size(); ++i)
            if (names[i] != old.featureNames.at(i) && previous.count(names[i]))
                throw std::runtime_error("Keep the original field order. Each field has its own normalization settings.");
    }
    if (!old.isSet)
    {
        for (auto& action : actions.items())
        {
            if (!action.value().contains("active")) continue;
            for (auto& rule : action.value().at("active"))
            {
                auto& when = rule.at("when");
                auto const& field = when.get_ref<std::string const&>();
                if (std::find(old.featureNames.begin(), old.featureNames.end(), field) == old.featureNames.end()) continue;
                auto const row = ReferencedRow(edit, field, "It is used by action '" + action.key() + "'.");
                when = names[row];
            }
        }
    }
    if (old.maskFeature && !replaceMask)
    {
        auto& mask = group.at("set").at("mask");
        auto const next = ReferencedRow(edit, old.featureNames.at(*old.maskFeature), "It tells the agent which items are present.");
        if (mask.is_number_unsigned()) mask = next;
        else if (mask != "last" || next + 1 != names.size())
        {
            // A field named like a reserved mask keyword must be referenced by index.
            if (names[next] == "last" || names[next] == "none") mask = next;
            else mask = names[next];
        }
    }
    if (group.contains("normalize") && group.at("normalize").contains("exclude"))
    {
        for (auto& field : group.at("normalize").at("exclude"))
        {
            bool const indexed = field.is_number_unsigned();
            auto const& name = indexed ? old.featureNames.at(field.get<std::size_t>()) : field.get_ref<std::string const&>();
            auto const row = ReferencedRow(edit, name, "It is excluded from normalization.");
            if (indexed) field = row;
            else field = names[row];
        }
    }
}

std::optional<bool> RunningSwitch(schema::TaskSchema const& task, schema::ObservationGroup const* old, Json const& group)
{
    if (task.maximumAgents == 1) return std::nullopt;
    if (!old) return false;
    for (auto const& action : task.actions)
        if (action.maskOffset == old->offset) return std::nullopt;
    if (group.contains("normalize"))
    {
        auto const& settings = group.at("normalize");
        if (settings.is_object() && settings.size() != 1) return std::nullopt;
    }
    return old->normalization.mode == core::ObservationNormalization::Running;
}

void UpdateObservation(Json& group, Json& actions, TaskEdit const& edit, schema::TaskSchema const& task)
{
    auto const* old = edit.original.empty() ? nullptr : &Find(task.observation.groups, edit.original);
    if (old && old->isSet != edit.isSet)
        throw std::runtime_error("Keep this group's format or add a new observation.");
    Json& values = edit.isSet ? group["set"] : group;
    if (values.contains("fields") && edit.names.empty())
        throw std::runtime_error("Keep at least one field or delete the whole observation.");
    std::size_t const count = edit.names.empty() ? edit.features : edit.names.size();
    std::size_t const capacity = edit.isSet ? edit.capacity : 1;
    if (capacity == 0 || count == 0) throw std::runtime_error("Enter at least 1 for each size.");
    bool const resized = !old || capacity != old->capacity || count != old->features;
    if (resized && capacity > LargestWidth / count)
        throw std::runtime_error("Reduce the size. Use up to 1048576 values per group.");
    if (old && count != old->features && PerFieldNormalization(group))
        throw std::runtime_error("Keep the same number of fields. Each field has its own normalization settings.");
    bool const selected = edit.isSet && !edit.names.empty() && edit.presenceField.has_value();
    if (selected && *edit.presenceField >= count) throw std::runtime_error("Choose a presence field.");
    bool const replaceMask = selected && (!old || !old->maskFeature
        || old->featureNames.at(*old->maskFeature) != edit.names[*edit.presenceField]);
    if (old) KeepFieldReferences(group, actions, *old, edit, replaceMask);
    if (edit.isSet) values["capacity"] = capacity;
    if (edit.names.empty()) values[edit.isSet ? "features" : "size"] = count;
    else
    {
        CheckNames(edit.names);
        values["fields"] = edit.names;
    }
    if (replaceMask) values["mask"] = *edit.presenceField;
    else if (edit.isSet && !old) values["mask"] = "last";
    if (edit.runningNormalization.has_value())
    {
        auto const current = RunningSwitch(task, old, group);
        if (!current) throw std::runtime_error("Keep the normalization settings of this group.");
        if (*current != *edit.runningNormalization)
        {
            if (*edit.runningNormalization) group["normalize"] = "running";
            else group.erase("normalize");
        }
    }
}

// A working network may need raw indices or ranges. Check the same graph with both tasks
// before committing a switch, while still allowing a task to be built before its graph.
void CheckNormalization(schema::Project const& project, std::string const& before, std::string const& changed)
{
    auto const path = project.Network();
    if (!std::filesystem::exists(path)) return;
    auto const original = schema::ParseTaskSchema(before, "task.json");
    auto const candidate = schema::ParseTaskSchema(changed, "task.json");
    if (schema::SemanticHash(original) != schema::SemanticHash(candidate)) return;
    auto const network = artifacts::ReadTextFile(path);
    auto const validate = [&](schema::TaskSchema const& task) {
        (void)schema::ParseBlockGraph(network, "network.json", task, path.parent_path());
    };
    try
    {
        validate(original);
    }
    catch (schema::SchemaError const&)
    {
        // The network was already incomplete. Task edits remain possible while it is being designed.
        return;
    }
    validate(candidate);
}

void UpdateAction(Json& group, TaskEdit const& edit, schema::TaskSchema const& task)
{
    auto const* old = edit.original.empty() ? nullptr : &Find(task.actions, edit.original);
    if (edit.names.empty()) throw std::runtime_error("Keep at least one component or delete the whole action.");
    CheckNames(edit.names);
    if (edit.kind.head == schema::ActionHead::Categorical)
    {
        if (edit.kind.categories < 2) throw std::runtime_error("Enter at least 2 choices.");
        bool const resized = !old || old->categories != edit.kind.categories || old->Size() != edit.names.size();
        if (resized && edit.kind.categories > LargestWidth / edit.names.size())
            throw std::runtime_error("Reduce the number of choices or components.");
    }
    detail::SetActionKind(group, edit.kind);
    // Keep an implicit 'size' until the user actually edits a component.
    if (!old || edit.names != old->componentNames)
    {
        if (group.contains("active"))
        {
            Json active = Json::object();
            for (auto const& rule : group.at("active").items())
            {
                auto const row = ReferencedRow(edit, rule.key(), "This component has an activation condition.");
                active[edit.names[row]] = rule.value();
            }
            group["active"] = std::move(active);
        }
        group.erase("size");
        group["names"] = edit.names;
    }
    if (edit.kind.head == schema::ActionHead::Gaussian)
    {
        if (!std::isfinite(edit.lower) || !std::isfinite(edit.upper) || edit.lower >= edit.upper)
            throw std::runtime_error("Enter two finite limits. The lower limit must be smaller than the upper one.");
        if (!old || edit.lower != old->lowerBound || edit.upper != old->upperBound)
            group["bounds"] = {edit.lower, edit.upper};
    }
}

bool ChangesWeight(Json const& channel, TaskEdit const& edit)
{
    if (channel.contains("weight")) return channel.at("weight") != edit.weight;
    return edit.weightEdited || edit.weight != 1.0;
}

void UpdateReward(Json& channel, TaskEdit const& edit)
{
    if (edit.label.empty()) throw std::runtime_error("Enter a display name for this reward.");
    if (!std::isfinite(edit.weight)) throw std::runtime_error("Enter a finite number for the weight.");
    if (edit.original.empty() || edit.label != channel.value("label", edit.name)) channel["label"] = edit.label;
    if (edit.original.empty() || ChangesWeight(channel, edit)) channel["weight"] = edit.weight;
}

char const* SectionKey(TaskSection section)
{
    if (section == TaskSection::Observation) return "observation";
    if (section == TaskSection::Action) return "actions";
    return "rewards";
}

} // namespace

std::string UnusedTaskField(schema::TaskSchema const& task, TaskEdit const& edit)
{
    std::set<std::string> taken;
    auto const remember = [&](std::vector<std::string> const& names) {
        for (auto const& name : names) taken.insert(schema::ToPascalCase(name));
    };
    remember(edit.names);
    if (edit.section == TaskSection::Action)
    {
        for (auto const& group : task.actions) remember(group.componentNames);
        return Unused("control", taken);
    }
    for (auto const& group : task.observation.groups) remember(group.featureNames);
    return Unused("value", taken);
}

TaskEdit EditTaskEntry(schema::TaskSchema const& task, TaskSection section, std::string const& name)
{
    TaskEdit edit;
    edit.section = section;
    edit.original = edit.name = name;
    if (name.empty())
    {
        if (section == TaskSection::Reward)
        {
            edit.name = UnusedGroup("reward", task.rewards);
            edit.label = "Reward " + edit.name.substr(edit.name.find('_') + 1);
        }
        else
        {
            edit.name = section == TaskSection::Action ? UnusedGroup("action", task.actions)
                                                       : UnusedGroup("observation", task.observation.groups);
            edit.names = {UnusedTaskField(task, edit)};
        }
    }
    else if (section == TaskSection::Observation)
    {
        auto const& group = Find(task.observation.groups, name);
        edit.names = group.featureNames;
        edit.isSet = group.isSet;
        edit.capacity = group.capacity;
        edit.features = group.features;
    }
    else if (section == TaskSection::Action)
    {
        auto const& group = Find(task.actions, name);
        edit.names = group.componentNames;
        edit.kind = ActionKindOf(group);
        edit.lower = group.lowerBound;
        edit.upper = group.upperBound;
    }
    else
    {
        auto const& reward = Find(task.rewards, name);
        edit.label = reward.label;
        edit.weight = reward.weight;
    }
    if (!name.empty()) edit.originalNames = edit.names;
    return edit;
}

void TaskEdit::RemoveName(std::size_t row)
{
    if (row >= names.size()) throw std::out_of_range("This row is missing.");
    names.erase(names.begin() + static_cast<std::ptrdiff_t>(row));
    if (row < originalNames.size()) originalNames.erase(originalNames.begin() + static_cast<std::ptrdiff_t>(row));
    if (presenceField == row) presenceField.reset();
    else if (presenceField && *presenceField > row) --*presenceField;
}

bool HasPerFieldNormalization(std::string const& text, std::string const& group)
{
    return PerFieldNormalization(Json::parse(text).at("observation").at(group));
}

std::optional<bool> TeamRunningNormalization(schema::TaskSchema const& task, std::string const& text,
    std::string const& group)
{
    if (group.empty()) return RunningSwitch(task, nullptr, Json{});
    return RunningSwitch(task, &Find(task.observation.groups, group), Json::parse(text).at("observation").at(group));
}

void CheckTaskProject(schema::Project const& project, FileTexts const& expected)
{
    if (TextsOnDisk({project.Manifest()}) != expected)
        throw std::runtime_error("The project changed on disk. Reopen the task before editing it.");
}

bool TaskUsesCppLayout(schema::Project const& project)
{
    return !project.environmentLibrary.empty()
        && std::filesystem::u8path(project.environmentLibrary).extension() != ".py";
}

bool ChangesTaskContract(TaskEdit const& edit) noexcept
{
    return edit.section != TaskSection::Reward || edit.remove || edit.original != edit.name;
}

std::string WithTaskEdit(std::string const& text, TaskEdit const& edit, bool cppLayout)
{
    // Reject malformed input, including duplicate keys an ordinary JSON parse would collapse.
    auto const task = schema::ParseTaskSchema(text, "task.json");
    Json document = Json::parse(text);
    Json& entries = document.at(SectionKey(edit.section));
    bool const add = edit.original.empty();
    if ((!add && !entries.contains(edit.original)) || (add && edit.remove))
        throw std::runtime_error("This entry is missing. Reopen the task and try again.");
    if (edit.remove)
    {
        if (entries.size() == 1) throw std::runtime_error("Keep at least one entry. Add a replacement first.");
        entries.erase(edit.original);
    }
    else
    {
        if (edit.name.empty()) throw std::runtime_error("Enter a name.");
        if (edit.name != edit.original && entries.contains(edit.name)) throw std::runtime_error(Duplicate);
        Json entry = add ? Json::object() : entries.at(edit.original);
        switch (edit.section)
        {
        case TaskSection::Observation: UpdateObservation(entry, document.at("actions"), edit, task); break;
        case TaskSection::Action: UpdateAction(entry, edit, task); break;
        case TaskSection::Reward: UpdateReward(entry, edit); break;
        }
        if (add) entries[edit.name] = std::move(entry);
        else if (edit.name == edit.original)
        {
            if (entry == entries.at(edit.original)) return text;
            entries.at(edit.original) = std::move(entry);
        }
        else
        {
            // Ordered object keys are const. Erase followed by append would change C++ offsets.
            Json renamed = Json::object();
            for (auto& item : entries.items())
            {
                if (item.key() == edit.original) renamed[edit.name] = std::move(entry);
                else renamed[item.key()] = std::move(item.value());
            }
            entries = std::move(renamed);
        }
    }
    std::string changed = document.dump(2) + "\n";
    auto const candidate = schema::ParseTaskSchema(changed, "task.json");
    if (cppLayout) (void)schema::GenerateTaskLayoutHeader(candidate, "task.json");
    return changed;
}

void SaveTaskEdit(schema::Project const& project, std::string const& before, TaskEdit const& edit)
{
    std::string const changed = WithTaskEdit(before, edit, TaskUsesCppLayout(project));
    if (before == changed) return;
    if (edit.runningNormalization.value_or(false)) CheckNormalization(project, before, changed);
    bool const queue = !ChangesTaskContract(edit)
        && ChangesWeight(Json::parse(before).at("rewards").at(edit.name), edit);
    detail::WriteTaskChange(project, before, changed, queue ? edit.name : std::string{});
}

} // namespace ppokit::editor
