// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Drawing and checks of the dialog of an entry of the task.
 */
#include "task_dialog.hpp"

#include "form_panel.hpp"
#include "studio_theme.hpp"
#include "view_layout.hpp"

#include "ppokit/editor/number_text.hpp"

#include <imgui.h>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <iterator>
#include <set>
#include <utility>

namespace ppokit::studio {
namespace {

using editor::TaskSection;
using schema::ActionHead;

/** @brief Width of the names of the fields, and of a number, in font sizes. */
constexpr float LabelInEms = 9.F;
constexpr float NumberInEms = 6.F;

/** @brief A kind of action, in the words of the guide of a new project. */
struct Kind final
{
    ActionHead head;
    char const* label;
    char const* help;
};
constexpr Kind Kinds[] = {
    {ActionHead::Gaussian, "Amount", "Any number between two limits: a steering wheel, a throttle."},
    {ActionHead::Bernoulli, "On or off", "A button that is pressed or not."},
    {ActionHead::Categorical, "Choice", "One option among several: left, stay or right."},
};

char const* EntryType(TaskSection section)
{
    if (section == TaskSection::Observation) return "observation";
    if (section == TaskSection::Action) return "action";
    return "reward";
}

/** @brief Starts the line of a field: its name, its "?", then the cursor where the field is drawn, as wide as the rest. */
void FieldLabel(char const* label, char const* help = nullptr)
{
    ImGui::TableNextRow();
    ImGui::TableNextColumn();
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted(label);
    if (help) HelpMark(help);
    ImGui::TableNextColumn();
    ImGui::SetNextItemWidth(-1.F);
}

// Let ImGui grow the string, including for a long label already in the file.
void TextField(char const* id, std::string& value, char const* hint = "", ImGuiInputTextFlags flags = 0, bool* edited = nullptr)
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
    if (ImGui::InputTextWithHint(id, hint, value.data(), value.capacity() + 1,
            flags | ImGuiInputTextFlags_CallbackResize | ImGuiInputTextFlags_AutoSelectAll, callback, &input) && edited)
        *edited = true;
}

/** @brief What is wrong with a name, in the words of the guide; empty for a name the game can use. */
std::string NameProblem(std::string const& name)
{
    if (name.empty()) return "Give it a name.";
    if (name.front() >= '0' && name.front() <= '9') return "Start the name with a letter.";
    bool const usable = name.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_") == std::string::npos;
    return usable ? std::string() : "Only letters, digits and _ in a name.";
}

std::string Decimal(double value)
{
    char buffer[64];
    auto const end = std::to_chars(buffer, buffer + sizeof buffer, value);
    return {buffer, end.ptr};
}

/**
 * @brief A number typed as text: what is incomplete or invalid stays on screen, and its readable prefix is never taken.
 * @param minimum Least whole number accepted; 0 for any number.
 * @return What is wrong with it; empty when `value` holds it.
 */
template<class Number>
std::string NumberInput(char const* id, std::string& text, Number& value, std::size_t minimum = 0, bool* edited = nullptr)
{
    ImGui::SetNextItemWidth(ImGui::GetFontSize() * NumberInEms);
    TextField(id, text, "", minimum ? ImGuiInputTextFlags_CharsDecimal : ImGuiInputTextFlags_CharsScientific, edited);
    Number parsed{};
    auto const end = text.data() + text.size();
    auto const result = std::from_chars(text.data(), end, parsed);
    if (result.ec != std::errc{} || result.ptr != end || !std::isfinite(static_cast<double>(parsed))
        || (minimum && parsed < static_cast<Number>(minimum)))
        return minimum ? "Type a whole number, " + std::to_string(minimum) + " or more." : "Type a number.";
    value = parsed;
    return {};
}

/** @brief Keeps the first problem of a form: one is said at a time. */
void Note(std::string& problem, std::string next)
{
    if (problem.empty()) problem = std::move(next);
}

/** @brief The line under the fields that says what is wrong; its room is there from the start: the buttons never move. */
void ProblemLine(std::string const& problem)
{
    if (problem.empty()) ImGui::Dummy(ImVec2(0.F, ImGui::GetTextLineHeight()));
    else TrimmedText(problem.c_str(), ImGui::GetContentRegionAvail().x, HealthColor(editor::Health::Watch));
}

} // namespace

bool TaskActionSelector(schema::ActionHead& head, char const* blocked)
{
    auto const current = std::find_if(std::begin(Kinds), std::end(Kinds), [&head](Kind const& kind) { return kind.head == head; });
    bool changed = false;
    if (ImGui::BeginCombo("##kind", current->label))
    {
        for (Kind const& kind : Kinds)
        {
            if (ImGui::Selectable(kind.label, kind.head == head) && kind.head != head)
            {
                head = kind.head;
                changed = true;
            }
            ItemTooltip(kind.help);
        }
        ImGui::EndCombo();
    }
    ItemTooltip(blocked ? blocked : current->help);
    return changed;
}

void DrawTaskModelImpact(schema::Project const& project)
{
    auto const models = editor::ModelsBoundToTask(project);
    if (models.empty()) return;
    std::string files;
    for (auto const& model : models) files += (files.empty() ? "" : "\n") + model.lexically_relative(project.root).generic_u8string();
    ImGui::PushStyleColor(ImGuiCol_Text, HealthColor(editor::Health::Watch));
    ImGui::TextWrapped("%s", models.size() == 1 ? "1 saved model no longer fits. Its file is kept."
                                                : (std::to_string(models.size()) + " saved models no longer fit. Their files are kept.").c_str());
    ImGui::PopStyleColor();
    ItemTooltip(files.c_str());
}

TaskDialog::TaskDialog(editor::TaskEdit entry, std::string text)
    : entry_(std::move(entry)), before_(std::move(text)), capacity_(std::to_string(entry_.capacity)),
      features_(std::to_string(entry_.features)), choices_(std::to_string(entry_.kind.categories)),
      lower_(Decimal(entry_.lower)), upper_(Decimal(entry_.upper)), weight_(Decimal(entry_.weight))
{
    confirming_ = entry_.remove;
    fixedFields_ = !entry_.remove && entry_.section == TaskSection::Observation && !entry_.original.empty()
        && editor::HasPerFieldNormalization(before_, entry_.original);
}

std::string TaskDialog::Title() const
{
    // A reward is asked about by the text its page shows.
    bool const labelled = entry_.section == TaskSection::Reward && !entry_.label.empty();
    std::string const title = entry_.remove ? "Delete '" + (labelled ? entry_.label : entry_.original) + "'?"
        : confirming_                       ? "Save '" + (labelled ? entry_.label : entry_.name) + "'?"
        : (entry_.original.empty() ? "Add " : "Edit ") + std::string(EntryType(entry_.section));
    // The same dialog from its fields to its question.
    return title + "###task-entry";
}

void TaskDialog::Open(schema::TaskSchema const& task)
{
    if (!entry_.remove && entry_.section == TaskSection::Observation && task.maximumAgents > 1)
        entry_.runningNormalization = editor::TeamRunningNormalization(task, before_, entry_.original);
    if (entry_.isSet && !entry_.names.empty() && !entry_.original.empty())
    {
        for (auto const& group : task.observation.groups)
            if (group.name == entry_.original) entry_.presenceField = group.maskFeature;
        originallyUnmasked_ = !entry_.presenceField;
    }
    OpenDialog(Title().c_str());
}

char const* TaskDialog::KeepsName(std::size_t row) const
{
    if (fixedFields_) return "Each value has its own normalization: keep the same number and order.";
    if (entry_.names.size() == 1) return "The only value: add another one first.";
    if (entry_.isSet && entry_.presenceField == row) return "It tells which items are present: choose another one first.";
    return nullptr;
}

std::string TaskDialog::DrawNames(schema::TaskSchema const& task)
{
    std::set<std::string> used;
    if (entry_.section == TaskSection::Action)
    {
        for (auto const& group : task.actions)
            if (group.name != entry_.original) used.insert(group.componentNames.begin(), group.componentNames.end());
    }
    else if (!entry_.isSet)
    {
        for (auto const& group : task.observation.groups)
            if (!group.isSet && group.name != entry_.original) used.insert(group.featureNames.begin(), group.featureNames.end());
    }
    std::string problem;
    std::optional<std::size_t> removed;
    for (std::size_t row = 0; row < entry_.names.size(); ++row)
    {
        std::string& name = entry_.names[row];
        FieldLabel(row == 0 ? "Values" : "", row == 0 ? "One name per number, in the order the game gives them." : nullptr);
        ImGui::PushID(static_cast<int>(row));
        ImGui::SetNextItemWidth(-ImGui::GetFrameHeight() - ImGui::GetStyle().ItemInnerSpacing.x);
        if (focusNew_ && row + 1 == entry_.names.size()) ImGui::SetKeyboardFocusHere();
        TextField("##name", name);
        ImGui::SameLine(0.F, ImGui::GetStyle().ItemInnerSpacing.x);
        char const* const kept = KeepsName(row);
        if (IconButton("remove", StudioIcon::Remove, kept ? kept : "Remove", kept == nullptr)) removed = row;
        ImGui::PopID();
        std::string wrong = NameProblem(name);
        if (wrong.empty() && !used.insert(name).second) wrong = "'" + name + "' is there twice.";
        Note(problem, std::move(wrong));
    }
    focusNew_ = false;
    FieldLabel("");
    if (IconLabelButton("Add a value", StudioIcon::New, fixedFields_ ? KeepsName(0) : nullptr, !fixedFields_))
    {
        entry_.names.push_back(editor::UnusedTaskField(task, entry_));
        focusNew_ = true;
    }
    if (removed) entry_.RemoveName(*removed);
    return problem;
}

std::string TaskDialog::DrawPresence()
{
    bool const newSet = entry_.original.empty();
    if (newSet && !entry_.presenceField)
    {
        auto const present = std::find(entry_.names.begin(), entry_.names.end(), "present");
        if (present != entry_.names.end()) entry_.presenceField = static_cast<std::size_t>(present - entry_.names.begin());
    }
    auto const selected = entry_.presenceField;
    FieldLabel("Present when", "The value that is 1 when an item is there and 0 when it is not.");
    if (ImGui::BeginCombo("##presence", selected ? entry_.names[*selected].c_str() : newSet ? "Choose a value" : "Always there"))
    {
        if (originallyUnmasked_ && ImGui::Selectable("Always there", !selected)) entry_.presenceField.reset();
        for (std::size_t row = 0; row < entry_.names.size(); ++row)
        {
            ImGui::PushID(static_cast<int>(row));
            if (ImGui::Selectable(entry_.names[row].c_str(), row == selected)) entry_.presenceField = row;
            ImGui::PopID();
        }
        ImGui::EndCombo();
    }
    return newSet && !entry_.presenceField ? "Choose the value that is 1 when an item is there." : std::string();
}

std::string TaskDialog::DrawName(schema::TaskSchema const& task)
{
    FieldLabel("Name", entry_.section == TaskSection::Reward ? "The name the game uses for this reward."
                                                             : "The name the game uses, such as position or steering.");
    if (std::exchange(focusFirst_, false)) ImGui::SetKeyboardFocusHere();
    TextField("##name", entry_.name);
    auto const exists = [&](auto const& rows) {
        return std::any_of(rows.begin(), rows.end(), [&](auto const& row) { return row.name == entry_.name; });
    };
    bool const taken = entry_.original != entry_.name
        && (entry_.section == TaskSection::Reward ? exists(task.rewards)
                : entry_.section == TaskSection::Observation ? exists(task.observation.groups) : exists(task.actions));
    return taken ? "This name is already used." : NameProblem(entry_.name);
}

std::string TaskDialog::DrawReward()
{
    FieldLabel("Shown as", "The text of this reward in the Studio.");
    TextField("##label", entry_.label, entry_.name.c_str());
    FieldLabel("Weight", "Multiplies the points the game gives. A negative number takes points away.");
    return NumberInput("##weight", weight_, entry_.weight, 0, &entry_.weightEdited);
}

std::string TaskDialog::DrawAction()
{
    std::string problem;
    FieldLabel("Kind");
    TaskActionSelector(entry_.kind.head);
    if (entry_.kind.head == ActionHead::Gaussian)
    {
        FieldLabel("Limits");
        Note(problem, NumberInput("##lower", lower_, entry_.lower));
        ImGui::SameLine();
        FaintLine("to");
        ImGui::SameLine();
        Note(problem, NumberInput("##upper", upper_, entry_.upper));
        if (entry_.lower >= entry_.upper) Note(problem, "Set the second limit above the first.");
    }
    if (entry_.kind.head == ActionHead::Categorical)
    {
        FieldLabel("Choices");
        Note(problem, NumberInput("##choices", choices_, entry_.kind.categories, 2));
    }
    return problem;
}

std::string TaskDialog::DrawObservation()
{
    std::string problem;
    if (entry_.original.empty())
    {
        FieldLabel("Several items", "A set such as the players nearby: the values are those of one of them.");
        if (ImGui::Checkbox("##several", &entry_.isSet)) entry_.presenceField.reset();
        FieldLabel("Named values", "Without names, only the number of values is given.");
        bool named = !entry_.names.empty();
        if (ImGui::Checkbox("##named", &named)) entry_.names.swap(hiddenNames_);
    }
    if (entry_.isSet)
    {
        FieldLabel("Items at most");
        Note(problem, NumberInput("##capacity", capacity_, entry_.capacity, 1));
    }
    if (entry_.runningNormalization.has_value())
    {
        FieldLabel("Normalize", "Learn the mean and spread of each value during training. "
            "The policy uses the saved statistics when it plays. Presence flags stay unchanged.");
        ImGui::Checkbox("Automatic", &*entry_.runningNormalization);
    }
    if (!entry_.names.empty()) return problem;
    bool const newSet = entry_.isSet && entry_.original.empty();
    FieldLabel(entry_.isSet ? "Values per item" : "Values", fixedFields_ ? "Each value has its own normalization: keep this number."
            : newSet ? "The last one tells whether the item is there: 1, or 0 when it is not." : nullptr);
    ImGui::BeginDisabled(fixedFields_);
    Note(problem, NumberInput("##features", features_, entry_.features, 1));
    ImGui::EndDisabled();
    return problem;
}

std::string TaskDialog::DrawFields(schema::TaskSchema const& task)
{
    if (!ImGui::BeginTable("entry", 2)) return {};
    ImGui::TableSetupColumn("Name", ImGuiTableColumnFlags_WidthFixed, ImGui::GetFontSize() * LabelInEms);
    ImGui::TableSetupColumn("Value", ImGuiTableColumnFlags_WidthStretch);
    std::string problem = DrawName(task);
    if (entry_.section == TaskSection::Reward) Note(problem, DrawReward());
    else
    {
        Note(problem, entry_.section == TaskSection::Action ? DrawAction() : DrawObservation());
        if (!entry_.names.empty()) Note(problem, DrawNames(task));
        if (entry_.isSet && !entry_.names.empty()) Note(problem, DrawPresence());
    }
    ImGui::EndTable();
    return problem;
}

void TaskDialog::DrawConfirmation(schema::Project const& project) const
{
    if (normalizationOnly_)
    {
        ImGui::TextWrapped("This changes how the policy reads this observation. The game can stay as it is.");
        DrawTaskModelImpact(project);
        return;
    }
    std::string text;
    if (entry_.remove)
        text = entry_.section == TaskSection::Observation ? "The agent no longer sees it. "
            : entry_.section == TaskSection::Action ? "The agent no longer controls it. " : "It no longer earns points. ";
    text += entry_.section == TaskSection::Reward ? "Change the game to match." : "Change the game and the network to match.";
    if (editor::TaskUsesCppLayout(project)) text += " Then build the environment again.";
    ImGui::TextWrapped("%s", text.c_str());
    if (entry_.section == TaskSection::Action && !entry_.remove)
        HelpMark(("In the network, this kind uses a " + std::string(schema::ActionHeadName(entry_.kind.head)) + "_head block.").c_str());
    DrawTaskModelImpact(project);
}

TaskDialog::Result TaskDialog::Apply(schema::Project const& project, editor::FileTexts const& projectOnDisk)
{
    try
    {
        // A reward without a text of its own is shown by its name.
        if (entry_.section == TaskSection::Reward && entry_.label.empty()) entry_.label = entry_.name;
        if (!confirming_)
        {
            if (editor::WithTaskEdit(before_, entry_, editor::TaskUsesCppLayout(project)) == before_)
                return Result::Cancelled;
            if (editor::ChangesTaskContract(entry_))
            {
                if (entry_.runningNormalization.has_value())
                {
                    auto layout = entry_;
                    layout.runningNormalization.reset();
                    normalizationOnly_ = editor::WithTaskEdit(before_, layout, editor::TaskUsesCppLayout(project)) == before_;
                }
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
    if (std::exchange(opening_, false)) Open(task);
    if (!BeginDialog(Title().c_str())) return Result::Cancelled;
    std::string problem;
    if (confirming_) DrawConfirmation(project);
    else
    {
        ImGui::BeginGroup();
        problem = DrawFields(task);
        ImGui::EndGroup();
        if (ImGui::IsItemEdited())
        {
            error_.clear();
            touched_ = true;
        }
    }
    std::string const refused = blocked ? blocked : !error_.empty() ? error_ : problem;
    // Nothing typed yet is not a mistake: the button alone says what is missing.
    ProblemLine(blocked || !error_.empty() || touched_ ? refused : std::string());
    FormAccept const accept{entry_.remove ? "Delete" : "Save", entry_.remove ? StudioIcon::Remove : StudioIcon::Save,
        blocked || !problem.empty() ? refused.c_str() : nullptr, blocked == nullptr && problem.empty()};
    FormAnswer const answer = FormButtons(accept, {confirming_ && !entry_.remove ? "Back" : nullptr, "Back to the fields."});
    Result result = answer == FormAnswer::Cancel ? Result::Cancelled : Result::Editing;
    if (answer == FormAnswer::Accept) result = Apply(project, projectOnDisk);
    if (answer == FormAnswer::Other) confirming_ = false;
    if (result != Result::Editing) CloseDialog();
    EndDialog();
    return result;
}

} // namespace ppokit::studio
