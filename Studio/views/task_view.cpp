// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Drawing of the observations, of the actions and of what the pages of the task share.
 */
#include "task_view.hpp"

#include "studio_theme.hpp"
#include "task_dialog.hpp"
#include "view_layout.hpp"

#include "ppokit/editor/number_text.hpp"

#include <imgui.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <utility>

namespace ppokit::studio {
namespace {

using editor::TaskSection;

/** @brief Width of the names of the entries, in font sizes, and their largest share of a narrow page. */
constexpr float NameInEms = 13.F;
constexpr float NameShare = 0.3F;
/** @brief Room above and under an entry, in font sizes. */
constexpr float EntryPaddingInEms = 0.25F;
/** @brief Width of the size of an observation ("4 values"), in font sizes. */
constexpr float SizeInEms = 7.F;
/** @brief Largest share of a narrow page for the names of the actions: their lines hold two selectors more. */
constexpr float ActionNameShare = 0.21F;
/** @brief Widths of the selectors of the kind of an action and of what happens at its limits, in font sizes. */
constexpr float KindInEms = 7.5F;
constexpr float MapInEms = 5.5F;
/** @brief Width of the names of the details, in font sizes. */
constexpr float FactNameInEms = 11.F;
/** @brief The maps of an amount, in the order of the selector. */
constexpr char const* ActionMaps[] = {"clip", "tanh", "none"};
constexpr char MapHelp[] = "Clip cuts off at the limits, tanh eases into them, none sends the value unchanged.";

/** @brief "observation", "action" or "reward". */
char const* EntryName(TaskSection section)
{
    return section == TaskSection::Observation ? "observation" : section == TaskSection::Action ? "action" : "reward";
}

std::string Joined(std::vector<std::string> const& names)
{
    std::string text;
    for (std::string const& name : names) text += (text.empty() ? "" : ", ") + name;
    return text;
}

/** @brief What an action holds: "heading, climb (from -1 to 1)", "move (3 choices)", or its values alone. */
std::string ActionText(schema::ActionGroup const& group)
{
    std::string text = Joined(group.componentNames);
    if (group.head == schema::ActionHead::Gaussian && group.mapping != schema::ActionMapping::None)
    {
        char bounds[64];
        std::snprintf(bounds, sizeof bounds, " (from %g to %g)", group.lowerBound, group.upperBound);
        text += bounds;
    }
    else if (group.head == schema::ActionHead::Categorical)
    {
        text += " (" + std::to_string(group.categories) + " choices)";
    }
    return text;
}

/** @brief Text of a cell on the line of the controls, cut at the width of its column. */
void CellText(std::string const& text, ImVec4 color)
{
    ImGui::AlignTextToFramePadding();
    TrimmedText(text.c_str(), ImGui::GetContentRegionAvail().x, color);
}

/** @brief The selector of an action's kind: another kind opens the editor, which asks what the kind needs. */
void DrawKind(TaskModel const& model, schema::ActionGroup const& group, TaskClick& click)
{
    schema::ActionHead head = group.head;
    ImGui::BeginDisabled(model.blocked != nullptr);
    ImGui::SetNextItemWidth(-1.F);
    if (TaskActionSelector(head, model.blocked))
    {
        click.edit = editor::EditTaskEntry(*model.task, TaskSection::Action, group.name);
        click.edit->kind.head = head;
    }
    ImGui::EndDisabled();
}

/** @brief What becomes of an amount at its limits. */
void DrawMap(TaskModel const& model, std::string const& action, std::string const& current, TaskClick& click)
{
    ImGui::BeginDisabled(model.locked);
    ImGui::SetNextItemWidth(-1.F);
    if (ImGui::BeginCombo("##map", current.c_str()))
    {
        for (char const* const map : ActionMaps)
        {
            if (!ImGui::Selectable(map, current == map) || current == map) continue;
            click.mapOf = action;
            click.map = map;
        }
        ImGui::EndCombo();
    }
    ImGui::EndDisabled();
    ItemTooltip(model.locked ? TaskLocked : MapHelp);
}

void DrawActionRows(TaskModel const& model, TaskViewState& state, TaskClick& click)
{
    std::vector<schema::ActionGroup> const& actions = model.task->actions;
    if (!BeginTaskEntries("actions", 5)) return;
    float const em = ImGui::GetFontSize();
    float const name = std::min(TaskNameWidth(), ImGui::GetContentRegionAvail().x * ActionNameShare);
    ImGui::TableSetupColumn("Name", ImGuiTableColumnFlags_WidthFixed, name);
    ImGui::TableSetupColumn("Values", ImGuiTableColumnFlags_WidthStretch);
    ImGui::TableSetupColumn("Kind", ImGuiTableColumnFlags_WidthFixed, em * KindInEms);
    ImGui::TableSetupColumn("Limits", ImGuiTableColumnFlags_WidthFixed, em * MapInEms);
    SetupTaskControls();
    for (char const* const title : {"Name", "Values", "Kind"})
    {
        ImGui::TableNextColumn();
        TrimmedText(title, ImGui::GetContentRegionAvail().x, FaintText);
    }
    ImGui::TableNextColumn();
    if (std::any_of(model.maps.begin(), model.maps.end(), [](std::string const& map) { return !map.empty(); }))
    {
        FaintLine("Limits");
        HelpMark(MapHelp);
    }
    for (std::size_t index = 0; index < actions.size(); ++index)
    {
        schema::ActionGroup const& group = actions[index];
        TaskEntryName(group.name);
        ImGui::TableNextColumn();
        CellText(ActionText(group), MutedText);
        ImGui::PushID(group.name.c_str());
        ImGui::TableNextColumn();
        DrawKind(model, group, click);
        ImGui::TableNextColumn();
        if (group.head == schema::ActionHead::Gaussian) DrawMap(model, group.name, model.maps[index], click);
        ImGui::PopID();
        DrawTaskControls(model, state, TaskSection::Action, group.name, actions.size() == 1, click.edit);
    }
    EndTaskEntries();
}

/** @brief One line of the details: its name, then the cursor where its value is drawn. */
void FactLabel(char const* name)
{
    ImGui::TableNextRow();
    ImGui::TableNextColumn();
    FaintLine(name);
    ImGui::TableNextColumn();
}

/** @brief Where the task comes from, and what a stage of the curriculum may set. */
void DrawFacts(TaskModel const& model, TaskClick& click)
{
    BeginCard("facts");
    if (ImGui::BeginTable("facts", 2))
    {
        ImGui::TableSetupColumn("Name", ImGuiTableColumnFlags_WidthFixed, ImGui::GetFontSize() * FactNameInEms);
        ImGui::TableSetupColumn("Value", ImGuiTableColumnFlags_WidthStretch);
        FactLabel("Task");
        ImGui::TextUnformatted(model.task->name.c_str());
        FactLabel("File");
        float const copy = ImGui::CalcTextSize("Copy the path").x + ImGui::GetStyle().ItemSpacing.x;
        TrimmedText(model.facts.file.c_str(), std::max(ImGui::GetContentRegionAvail().x - copy, 1.F), MutedText);
        ImGui::SameLine();
        CopyLink("Copy the path", model.facts.file);
        for (auto const& [name, value] : {std::pair("Environment", &model.facts.environmentLibrary),
                 std::pair("Network", &model.facts.networkLibrary), std::pair("Contract", &model.task->contract)})
        {
            if (value->empty()) continue;
            FactLabel(name);
            MutedWrapped(value->c_str());
        }
        // What a stage may set speaks of a curriculum: only for a project that has one, which has the page the link opens.
        if (!model.task->scenario.empty() && model.facts.curriculum)
        {
            FactLabel("Scenario parameters");
            std::vector<std::string> names;
            for (schema::ScenarioParameter const& parameter : model.task->scenario) names.push_back(parameter.name);
            MutedWrapped(Joined(names).c_str());
            click.curriculum = ImGui::TextLink("Open curriculum");
            ItemTooltip("Each stage can set these parameters.");
        }
        ImGui::EndTable();
    }
    EndCard();
}

} // namespace

float TaskNameWidth()
{
    return std::min(ImGui::GetFontSize() * NameInEms, ImGui::GetContentRegionAvail().x * NameShare);
}

bool BeginTaskEntries(char const* id, int columns)
{
    // Whole pixels: the outline of a field drawn between two of them fades in places.
    ImGui::PushStyleVarY(ImGuiStyleVar_CellPadding, std::round(ImGui::GetFontSize() * EntryPaddingInEms));
    if (ImGui::BeginTable(id, columns, ImGuiTableFlags_BordersInnerH)) return true;
    ImGui::PopStyleVar();
    return false;
}

void EndTaskEntries()
{
    ImGui::EndTable();
    ImGui::PopStyleVar();
}

void TaskEntryName(std::string const& name, std::string const& help)
{
    ImGui::TableNextRow();
    ImGui::TableNextColumn();
    CellText(name, ImGui::GetStyleColorVec4(ImGuiCol_Text));
    ItemTooltip(help.c_str());
}

void DrawTaskAdd(TaskModel const& model, TaskSection section, std::optional<editor::TaskEdit>& edit)
{
    constexpr char Label[] = "Add";
    ImVec2 const content = ImGui::GetCursorScreenPos();
    CardTitleEnd(ImVec2(IconLabelButtonWidth(Label), ImGui::GetFrameHeight()));
    std::string const entry = EntryName(section);
    std::string const help = (section == TaskSection::Reward ? "Add a " : "Add an ") + entry;
    if (IconLabelButton(Label, StudioIcon::New, model.blocked ? model.blocked : help.c_str(), model.blocked == nullptr))
        edit = editor::EditTaskEntry(*model.task, section);
    ImGui::SetCursorScreenPos(content);
}

void SetupTaskControls()
{
    ImGui::TableSetupColumn("Controls", ImGuiTableColumnFlags_WidthFixed, 2.F * ImGui::GetFrameHeight() + ImGui::GetStyle().ItemInnerSpacing.x);
}

void DrawTaskControls(TaskModel const& model, TaskViewState& state, TaskSection section, std::string const& name, bool last,
    std::optional<editor::TaskEdit>& edit)
{
    ImGui::TableNextColumn();
    if (state.savedRow == name)
    {
        state.scrollTo = ImGui::GetCursorScreenPos().y;
        state.savedRow.clear();
    }
    bool const free = model.blocked == nullptr;
    std::string const only = std::string("The only ") + EntryName(section) + ": add another one first.";
    ImGui::PushID(name.c_str());
    bool const edits = IconButton("edit", StudioIcon::Edit, free ? "Edit" : model.blocked, free);
    ImGui::SameLine(0.F, ImGui::GetStyle().ItemInnerSpacing.x);
    bool const removes = IconButton("delete", StudioIcon::Remove, !free ? model.blocked : last ? only.c_str() : "Delete", free && !last);
    ImGui::PopID();
    if (!edits && !removes) return;
    edit = editor::EditTaskEntry(*model.task, section, name);
    edit->remove = removes;
}

void ShowSavedEntry(TaskViewState& state)
{
    if (!state.scrollTo) return;
    ImGui::SetScrollFromPosY(*state.scrollTo - ImGui::GetWindowPos().y, 0.5F);
    state.scrollTo.reset();
}

TaskClick DrawObservations(TaskModel const& model, TaskViewState& state)
{
    TaskClick click;
    if (BeginViewColumn("task"))
    {
        click.header = DrawTaskHeader("Observations", "What the agent sees at each step: the numbers the game gives.", model.header);
        if (model.task)
        {
            schema::InputLayout const& observation = model.task->observation;
            std::string const count = editor::CountText(observation.size, "value") + " in " + editor::CountText(observation.groups.size(), "group");
            BeginCard("observations", "The agent sees", count.c_str());
            DrawTaskAdd(model, TaskSection::Observation, click.edit);
            if (BeginTaskEntries("observation", 4))
            {
                ImGui::TableSetupColumn("Name", ImGuiTableColumnFlags_WidthFixed, TaskNameWidth());
                ImGui::TableSetupColumn("Size", ImGuiTableColumnFlags_WidthFixed, ImGui::GetFontSize() * SizeInEms);
                ImGui::TableSetupColumn("Values", ImGuiTableColumnFlags_WidthStretch);
                SetupTaskControls();
                for (schema::ObservationGroup const& group : observation.groups)
                {
                    TaskEntryName(group.name);
                    ImGui::TableNextColumn();
                    CellText(group.isSet ? "up to " + std::to_string(group.capacity) + " x " + std::to_string(group.features)
                                         : editor::CountText(group.features, "value"), FaintText);
                    if (group.isSet) ItemTooltip("Maximum number of items and values per item.");
                    ImGui::TableNextColumn();
                    CellText(Joined(group.featureNames), MutedText);
                    DrawTaskControls(model, state, TaskSection::Observation, group.name, observation.groups.size() == 1, click.edit);
                }
                EndTaskEntries();
            }
            EndCard();
            if (FoldLine("Details###task-details", "file and modules", state.detailsShown)) DrawFacts(model, click);
        }
    }
    EndViewColumn();
    ShowSavedEntry(state);
    return click;
}

TaskClick DrawActions(TaskModel const& model, TaskViewState& state)
{
    TaskClick click;
    if (BeginViewColumn("task"))
    {
        click.header = DrawTaskHeader("Actions", "What the agent decides at each step.", model.header);
        if (model.task)
        {
            BeginCard("actions", "The agent controls", editor::CountText(model.task->actionSize, "output").c_str());
            DrawTaskAdd(model, TaskSection::Action, click.edit);
            DrawActionRows(model, state, click);
            if (model.mapUndo)
            {
                ImGui::BeginDisabled(model.locked);
                click.undoMap = ImGui::TextLink("Undo the change of task.json###undo-action-map");
                ImGui::EndDisabled();
            }
            EndCard();
        }
    }
    EndViewColumn();
    ShowSavedEntry(state);
    return click;
}

} // namespace ppokit::studio
