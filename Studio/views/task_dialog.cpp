// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#include "task_dialog.hpp"

#include "studio_theme.hpp"
#include "view_layout.hpp"

#include <imgui.h>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <set>
#include <utility>

namespace ppokit::studio {
namespace {

using editor::TaskSection;
using schema::ActionHead;

char const* EntryType(TaskSection section)
{
    if (section == TaskSection::Observation) return "observation";
    if (section == TaskSection::Action) return "action";
    return "reward";
}

void Problem(char const* text)
{
    ImGui::PushStyleColor(ImGuiCol_Text, HealthColor(editor::Health::Watch));
    ImGui::TextWrapped("%s", text);
    ImGui::PopStyleColor();
}

// Let ImGui grow the string, including for a long label already in the file.
void TextField(char const* id, std::string& value, ImGuiInputTextFlags flags = 0, bool* edited = nullptr)
{
    struct Input { std::string& text; bool* edited; };
    Input input{value, edited};
    auto const callback = [](ImGuiInputTextCallbackData* data) {
        auto& field = *static_cast<Input*>(data->UserData);
        if (data->EventFlag == ImGuiInputTextFlags_CallbackResize)
        {
            field.text.resize(static_cast<std::size_t>(data->BufTextLen));
            data->Buf = field.text.data();
        }
        else if (data->EventFlag == ImGuiInputTextFlags_CallbackEdit && field.edited) *field.edited = true;
        return 0;
    };
    // Retyping the selected "1" can leave the text identical. Track the edit, not just its result.
    if (edited) flags |= ImGuiInputTextFlags_CallbackEdit | ImGuiInputTextFlags_EnterReturnsTrue;
    if (ImGui::InputText(id, value.data(), value.capacity() + 1,
            flags | ImGuiInputTextFlags_CallbackResize | ImGuiInputTextFlags_AutoSelectAll, callback, &input) && edited)
        *edited = true;
}

bool ValidName(std::string const& name)
{
    if (name.empty()) Problem("Enter a name.");
    else if ((name.front() >= '0' && name.front() <= '9')
        || name.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_") != std::string::npos)
        Problem("Use letters, numbers and underscores. Start with a letter or underscore.");
    else return true;
    return false;
}

std::string Decimal(double value)
{
    char buffer[64];
    auto const end = std::to_chars(buffer, buffer + sizeof buffer, value);
    return {buffer, end.ptr};
}

// Keep incomplete and invalid input on screen. Never commit the last readable prefix.
template<class Number>
bool NumberInput(char const* label, std::string& text, Number& value, std::size_t minimum = 0, bool* edited = nullptr)
{
    ImGui::PushID(label);
    ImGui::TextUnformatted(label);
    ImGui::SetNextItemWidth(-1.F);
    TextField("##number", text, minimum ? ImGuiInputTextFlags_CharsDecimal : ImGuiInputTextFlags_CharsScientific, edited);
    ImGui::PopID();
    Number parsed{};
    auto const end = text.data() + text.size();
    auto const result = std::from_chars(text.data(), end, parsed);
    if (result.ec != std::errc{} || result.ptr != end || !std::isfinite(static_cast<double>(parsed))
        || (minimum && parsed < static_cast<Number>(minimum)))
    {
        if (!minimum) Problem("Enter a number, for example 0.5.");
        else Problem(minimum == 2 ? "Enter a whole number of 2 or more." : "Enter a whole number of 1 or more.");
        return false;
    }
    value = parsed;
    return true;
}

} // namespace

bool TaskActionSelector(schema::ActionHead& head)
{
    constexpr char const* labels[] = {"Continuous", "On/off", "Choice"};
    constexpr ActionHead heads[] = {ActionHead::Gaussian, ActionHead::Bernoulli, ActionHead::Categorical};
    int index = head == heads[0] ? 0 : head == heads[1] ? 1 : 2;
    bool const changed = ImGui::Combo("##kind", &index, labels, 3);
    if (changed) head = heads[index];
    ItemTooltip("Continuous gives a number, On/off a switch, and Choice one of several options.");
    return changed;
}

TaskDialog::TaskDialog(editor::TaskEdit entry, std::string text)
    : entry_(std::move(entry)), before_(std::move(text)), capacity_(std::to_string(entry_.capacity)),
      features_(std::to_string(entry_.features)), choices_(std::to_string(entry_.kind.categories)),
      lower_(Decimal(entry_.lower)), upper_(Decimal(entry_.upper)), weight_(Decimal(entry_.weight))
{
    title_ = entry_.remove ? "Delete " : entry_.original.empty() ? "Add " : "Edit ";
    title_ += EntryType(entry_.section);
    confirming_ = entry_.remove;
    fixedFields_ = !entry_.remove && entry_.section == TaskSection::Observation && !entry_.original.empty()
        && editor::HasPerFieldNormalization(before_, entry_.original);
}

bool TaskDialog::DrawNames(schema::TaskSchema const& task)
{
    bool const action = entry_.section == TaskSection::Action;
    bool const newSet = entry_.isSet && entry_.original.empty();
    if (newSet && !entry_.presenceField)
    {
        auto const present = std::find(entry_.names.begin(), entry_.names.end(), "present");
        if (present != entry_.names.end())
            entry_.presenceField = static_cast<std::size_t>(present - entry_.names.begin());
    }
    ImGui::SeparatorText(action ? "Components" : "Fields");
    bool valid = true;
    std::set<std::string> used;
    if (action)
    {
        for (auto const& group : task.actions)
            if (group.name != entry_.original) used.insert(group.componentNames.begin(), group.componentNames.end());
    }
    else if (!entry_.isSet)
    {
        for (auto const& group : task.observation.groups)
            if (!group.isSet && group.name != entry_.original) used.insert(group.featureNames.begin(), group.featureNames.end());
    }
    for (std::size_t i = 0; i < entry_.names.size(); ++i)
    {
        auto& name = entry_.names[i];
        ImGui::PushID(static_cast<int>(i));
        float const deleteWidth = ImGui::CalcTextSize("Delete").x + 2.F * ImGui::GetStyle().FramePadding.x;
        ImGui::SetNextItemWidth(-deleteWidth - ImGui::GetStyle().ItemSpacing.x);
        if (focusNew_ && i + 1 == entry_.names.size())
        {
            ImGui::SetKeyboardFocusHere();
            focusNew_ = false;
        }
        TextField("##name", name);
        ImGui::SameLine();
        bool const last = entry_.names.size() == 1;
        bool const presence = entry_.isSet && entry_.presenceField == i;
        ImGui::BeginDisabled(fixedFields_ || last || presence);
        if (ImGui::Button("Delete")) removing_ = i;
        ImGui::EndDisabled();
        if (fixedFields_) ItemTooltip("Keep these fields for per-field normalization.", ImGuiHoveredFlags_AllowWhenDisabled);
        else if (last) ItemTooltip("Keep at least one entry. Add another first.", ImGuiHoveredFlags_AllowWhenDisabled);
        else if (presence) ItemTooltip("Choose another presence field first.", ImGuiHoveredFlags_AllowWhenDisabled);
        if (!ValidName(name)) valid = false;
        else if (!used.insert(name).second)
        {
            Problem("This name is already used. Choose another name.");
            valid = false;
        }
        bool erase = false;
        if (removing_ == i && presence) removing_.reset();
        if (removing_ == i)
        {
            ImGui::TextWrapped("Remove '%s'? This %s will have one fewer %s.", name.c_str(),
                action ? "action" : "observation", action ? "component" : "field");
            if (ImGui::Button("Cancel")) removing_.reset();
            ImGui::SameLine();
            erase = ImGui::Button("Remove");
        }
        ImGui::PopID();
        if (erase)
        {
            entry_.RemoveName(i);
            removing_.reset();
            break;
        }
    }
    ImGui::BeginDisabled(fixedFields_);
    if (ImGui::Button(action ? "+ Add component" : "+ Add field"))
    {
        entry_.names.push_back(editor::UnusedTaskField(task, entry_));
        focusNew_ = true;
        removing_.reset();
    }
    ImGui::EndDisabled();
    if (fixedFields_) ImGui::TextWrapped("Each field has its own normalization settings. Keep the same number and order.");
    if (entry_.isSet)
    {
        ImGui::TextUnformatted("Presence field");
        HelpMark("Choose the value that tells the agent whether an item exists. Use 1 for present and 0 for absent.");
        ImGui::SetNextItemWidth(-1.F);
        auto const selected = entry_.presenceField;
        char const* preview = selected ? entry_.names[*selected].c_str()
            : newSet ? "Choose a field" : "No presence field";
        if (ImGui::BeginCombo("##presence", preview))
        {
            if (originallyUnmasked_ && ImGui::Selectable("No presence field", !selected))
                entry_.presenceField.reset();
            for (std::size_t i = 0; i < entry_.names.size(); ++i)
            {
                ImGui::PushID(static_cast<int>(i));
                if (ImGui::Selectable(entry_.names[i].c_str(), i == selected))
                {
                    entry_.presenceField = i;
                    removing_.reset();
                }
                ImGui::PopID();
            }
            ImGui::EndCombo();
        }
        if (newSet && !entry_.presenceField)
        {
            Problem("Choose the field that is 1 when an item is present and 0 when absent.");
            valid = false;
        }
    }
    return valid && !removing_;
}

bool TaskDialog::DrawFields(schema::TaskSchema const& task)
{
    bool const reward = entry_.section == TaskSection::Reward;
    ImGui::TextUnformatted(reward ? "Project ID" : "Group name");
    HelpMark(reward ? "The name the game uses for this reward. Use Display name for the text shown in Studio."
                    : "The name the project uses. Try position or steering. Use underscores instead of spaces.");
    ImGui::SetNextItemWidth(-1.F);
    if (ImGui::IsWindowAppearing()) ImGui::SetKeyboardFocusHere();
    TextField("##group", entry_.name);
    bool valid = ValidName(entry_.name);
    auto const exists = [&](auto const& rows) {
        return std::any_of(rows.begin(), rows.end(), [&](auto const& row) { return row.name == entry_.name; });
    };
    if (entry_.original != entry_.name && (reward ? exists(task.rewards) :
            entry_.section == TaskSection::Observation ? exists(task.observation.groups) : exists(task.actions)))
    {
        Problem("This name is already used. Choose another name.");
        valid = false;
    }
    if (reward)
    {
        ImGui::TextUnformatted("Display name");
        ImGui::SetNextItemWidth(-1.F);
        TextField("##label", entry_.label);
        if (entry_.label.empty())
        {
            Problem("Enter a display name.");
            valid = false;
        }
        valid = NumberInput("Weight", weight_, entry_.weight, 0, &entry_.weightEdited) && valid;
        return valid;
    }
    if (entry_.section == TaskSection::Action)
    {
        ImGui::TextUnformatted("Type");
        HelpMark("Continuous (Gaussian) for steering, On/off (Bernoulli) for a switch, "
                 "Choice (Categorical) for a direction.");
        ImGui::SetNextItemWidth(-1.F);
        TaskActionSelector(entry_.kind.head);
        if (entry_.kind.head == ActionHead::Gaussian)
        {
            bool const low = NumberInput("Minimum", lower_, entry_.lower);
            bool const high = NumberInput("Maximum", upper_, entry_.upper);
            if (low && high && entry_.lower >= entry_.upper) Problem("Set the maximum above the minimum.");
            valid = valid && low && high && entry_.lower < entry_.upper;
        }
        if (entry_.kind.head == ActionHead::Categorical)
            valid = NumberInput("Choices per component", choices_, entry_.kind.categories, 2) && valid;
    }
    else
    {
        if (entry_.original.empty())
        {
            if (ImGui::Checkbox("Repeat for multiple items", &entry_.isSet))
            {
                entry_.presenceField.reset();
                removing_.reset();
            }
            HelpMark("A set of items such as nearby players. Give the maximum number and the fields for one player.");
            bool named = !entry_.names.empty();
            if (ImGui::Checkbox("Name each field", &named))
            {
                entry_.names.swap(hiddenNames_);
                removing_.reset();
            }
            HelpMark("Turn this off to enter just the number of values.");
        }
        if (entry_.isSet) valid = NumberInput("Maximum items", capacity_, entry_.capacity, 1) && valid;
        if (entry_.names.empty())
        {
            if (entry_.isSet && entry_.original.empty())
                ImGui::TextWrapped("Include a final value for presence (1 for present, 0 for absent).");
            ImGui::BeginDisabled(fixedFields_);
            bool const sizeValid = NumberInput(entry_.isSet ? "Values per item" : "Number of values", features_, entry_.features, 1);
            ImGui::EndDisabled();
            if (fixedFields_) ImGui::TextWrapped("Keep this size. Each value has its own normalization settings.");
            return sizeValid && valid;
        }
    }
    return DrawNames(task) && valid;
}

void TaskDialog::DrawConfirmation(schema::Project const& project) const
{
    if (entry_.remove)
    {
        char const* consequence = entry_.section == TaskSection::Observation ? "The agent loses these inputs."
            : entry_.section == TaskSection::Action ? "The agent loses these controls." : "It will no longer count toward the score.";
        ImGui::TextWrapped("Delete %s '%s'? %s", EntryType(entry_.section), entry_.original.c_str(), consequence);
    }
    else
    {
        ImGui::TextWrapped("Save %s '%s'?", EntryType(entry_.section), entry_.name.c_str());
    }
    ImGui::SeparatorText("What this changes");
    ImGui::TextWrapped("Only the task definition changes. Update the game to match it.");
    if (editor::TaskUsesCppLayout(project))
        ImGui::TextWrapped("Rebuild the environment library before running the project.");
    if (entry_.section == TaskSection::Observation)
        ImGui::TextWrapped("Check the matching input in Network.");
    if (entry_.section == TaskSection::Action && !entry_.remove)
    {
        ImGui::TextUnformatted("Check the matching output in Network.");
        HelpMark(("This type uses a " + std::string(schema::ActionHeadName(entry_.kind.head)) + "_head block.").c_str());
    }
    DrawTaskModelImpact(project);
}

void DrawTaskModelImpact(schema::Project const& project)
{
    auto const models = editor::ModelsBoundToTask(project);
    if (!models.empty())
    {
        Problem("These saved models will no longer fit. The files will be kept.");
        for (auto const& model : models)
            ImGui::TextWrapped("%s", model.lexically_relative(project.root).generic_u8string().c_str());
    }
}

TaskDialog::Result TaskDialog::Apply(schema::Project const& project, editor::FileTexts const& projectOnDisk)
{
    try
    {
        if (!confirming_)
        {
            if (editor::WithTaskEdit(before_, entry_, editor::TaskUsesCppLayout(project)) == before_)
                return Result::Cancelled;
            if (editor::ChangesTaskContract(entry_))
            {
                confirming_ = true;
                error_.clear();
                return Result::Editing;
            }
        }
        editor::CheckTaskProject(project, projectOnDisk);
        editor::SaveTaskEdit(project, before_, entry_);
        return Result::Saved;
    }
    catch (std::exception const& error)
    {
        error_ = error.what();
        confirming_ = entry_.remove;
        return Result::Editing;
    }
}

TaskDialog::Result TaskDialog::Draw(schema::Project const& project, schema::TaskSchema const& task,
    editor::FileTexts const& projectOnDisk, char const* blocked)
{
    if (std::exchange(opening_, false))
    {
        if (entry_.isSet && !entry_.names.empty() && !entry_.original.empty())
        {
            for (auto const& group : task.observation.groups)
                if (group.name == entry_.original) entry_.presenceField = group.maskFeature;
            originallyUnmasked_ = !entry_.presenceField;
        }
        ImGui::OpenPopup(title_.c_str());
    }
    ImGuiViewport const& viewport = *ImGui::GetMainViewport();
    float const width = std::min(29.F * ImGui::GetFontSize(), viewport.WorkSize.x * 0.94F);
    ImGui::SetNextWindowSizeConstraints({width, 0.F}, {width, viewport.WorkSize.y * 0.96F});
    ImGui::SetNextWindowSize({width, 0.F});
    ImGui::SetNextWindowPos(viewport.GetCenter(), ImGuiCond_Always, {0.5F, 0.5F});
    if (!ImGui::BeginPopupModal(title_.c_str(), nullptr, ImGuiWindowFlags_AlwaysAutoResize))
        return Result::Cancelled;

    ImGui::SetNextWindowSizeConstraints({0.F, 0.F}, {width, viewport.WorkSize.y * 0.65F});
    ImGui::BeginChild(confirming_ ? "confirm" : "fields", {0.F, 0.F}, ImGuiChildFlags_AutoResizeY | ImGuiChildFlags_NavFlattened);
    bool valid = true;
    if (confirming_) DrawConfirmation(project);
    else
    {
        ImGui::BeginGroup();
        valid = DrawFields(task);
        ImGui::EndGroup();
        if (ImGui::IsItemEdited()) error_.clear();
    }
    ImGui::EndChild();
    if (blocked) Problem(blocked);
    else if (!error_.empty()) Problem(error_.c_str());
    ImGui::Separator();
    Result result = Result::Editing;
    ImGui::BeginDisabled(!valid || blocked);
    if (AccentButton(entry_.remove ? "Delete" : confirming_ ? "Confirm" : "Save"))
        result = Apply(project, projectOnDisk);
    ImGui::EndDisabled();
    if (confirming_ && !entry_.remove)
    {
        ImGui::SameLine();
        if (ImGui::Button("Back")) confirming_ = false;
    }
    ImGui::SameLine();
    // ImGui closes the open type list before drawing its parent on the Escape frame.
    bool const close = !selectorOpen_ && ImGui::IsKeyPressed(ImGuiKey_Escape, false);
    selectorOpen_ = ImGui::IsPopupOpen(nullptr, ImGuiPopupFlags_AnyPopupId);
    if (ImGui::Button("Cancel") || close) result = Result::Cancelled;
    if (result != Result::Editing) ImGui::CloseCurrentPopup();
    ImGui::EndPopup();
    return result;
}

} // namespace ppokit::studio
