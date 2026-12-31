// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Drawing and checks of the rows of a task being typed.
 */
#include "task_rows.hpp"

#include "studio_icons.hpp"
#include "studio_theme.hpp"
#include "task_dialog.hpp"
#include "view_layout.hpp"

#include <algorithm>
#include <cctype>
#include <optional>
#include <utility>

namespace ppokit::studio {
namespace {

using editor::TaskSection;
using schema::ActionHead;

/** @brief Widths of the columns, in font sizes; the values take the rest. */
constexpr float NameInEms = 11.F;
constexpr float KindInEms = 8.5F;
constexpr float WeightInEms = 6.F;
/** @brief Width of a number of choices with its two buttons: four digits stay in sight. */
constexpr float ChoicesInEms = 9.5F;

/** @brief The words of one list. */
struct Words final
{
    char const* add;
    char const* nameHint;
    char const* valuesHint;
    char const* valuesHelp;
};

Words const& WordsOf(TaskSection section)
{
    static constexpr Words Observations{"Add an observation", "e.g. ship", "e.g. x, y, angle",
        "One name per number the game gives, separated by commas. Left empty: one number, named like the observation."};
    static constexpr Words Rewards{"Add a reward", "e.g. goal", "", ""};
    static constexpr Words Actions{"Add an action", "e.g. move", "e.g. x, y",
        "One name per number the agent sets, separated by commas. Left empty: one number, named like the action."};
    return section == TaskSection::Observation ? Observations : section == TaskSection::Reward ? Rewards : Actions;
}

/** @brief Keeps what a name accepts while it is typed: a space becomes '_'; a list keeps its commas and its spaces too. */
int KeepNameLetters(ImGuiInputTextCallbackData* data)
{
    bool const list = data->UserData != nullptr;
    ImWchar const letter = data->EventChar;
    if (list && (letter == ',' || letter == ' ')) return 0;
    if (letter == ' ' || letter == '-')
    {
        data->EventChar = '_';
        return 0;
    }
    return letter < 128 && (std::isalnum(static_cast<int>(letter)) != 0 || letter == '_') ? 0 : 1;
}

/** @brief A field of names. @return Whether Enter was pressed in it. */
template<std::size_t Size>
bool NamesField(char const* id, char const* hint, std::array<char, Size>& text, bool list)
{
    static bool isList = true;
    ImGui::SetNextItemWidth(-1.F);
    return ImGui::InputTextWithHint(id, hint, text.data(), text.size(),
        ImGuiInputTextFlags_CallbackCharFilter | ImGuiInputTextFlags_EnterReturnsTrue, &KeepNameLetters, list ? &isList : nullptr);
}

/** @brief Whether Enter closed the number drawn last. */
bool NumberEntered()
{
    return ImGui::IsItemDeactivated() && (ImGui::IsKeyPressed(ImGuiKey_Enter) || ImGui::IsKeyPressed(ImGuiKey_KeypadEnter));
}

/** @brief Whether the row looks like a new one: nothing typed, the weight and the kind it starts with. */
bool Untouched(TaskRows::Row const& row)
{
    static TaskRows::Row const fresh;
    return row.name[0] == '\0' && row.values[0] == '\0' && row.weight == fresh.weight && row.head == fresh.head;
}

/** @brief Whether the row has a field for the names of its values: a reward has a weight there, a choice a number of options. */
bool NamesValues(TaskSection section, TaskRows::Row const& row)
{
    return section == TaskSection::Observation || (section == TaskSection::Action && row.head != ActionHead::Categorical);
}

/** @brief The values of a row as they are typed; none is one number, which has the name of the row. */
std::vector<std::string> ValuesOf(TaskRows::Row const& row)
{
    std::vector<std::string> values = editor::NamesIn(row.values.data());
    if (values.empty() && row.name[0] != '\0') values.emplace_back(row.name.data());
    return values;
}

void AddRow(editor::TaskDraft& draft, TaskSection section, TaskRows::Row const& row)
{
    if (section == TaskSection::Observation) draft.observations.push_back({row.name.data(), ValuesOf(row)});
    else if (section == TaskSection::Reward) draft.rewards.push_back({row.name.data(), row.weight});
    else draft.actions.push_back({row.name.data(), row.head, ValuesOf(row), static_cast<std::size_t>(std::max(row.choices, 0))});
}

int ColumnsOf(TaskSection section)
{
    return section == TaskSection::Action ? 4 : 3;
}

} // namespace

TaskRows::TaskRows(TaskSection section) : section_(section), rows_(1)
{
}

void TaskRows::Fill(std::vector<Row> rows)
{
    rows_ = std::move(rows);
    if (rows_.empty()) rows_.emplace_back();
    Check();
}

void TaskRows::AddTo(editor::TaskDraft& draft) const
{
    for (Row const& row : rows_)
        if (!Untouched(row)) AddRow(draft, section_, row);
}

void TaskRows::Check()
{
    editor::TaskDraft draft;
    AddTo(draft);
    std::size_t position = 0;
    for (Row& row : rows_) row.problem = Untouched(row) ? std::string() : editor::EntryProblem(draft, section_, position++);
}

std::string TaskRows::Problem() const
{
    if (std::all_of(rows_.begin(), rows_.end(), Untouched)) return std::string(WordsOf(section_).add) + " first.";
    for (Row const& row : rows_)
        if (!row.problem.empty()) return row.name[0] == '\0' ? row.problem : std::string(row.name.data()) + ": " + row.problem;
    return {};
}

/**
 * @brief What the row holds beside its name: names, a number of choices or a weight.
 * @param focus Gives the keyboard to the field.
 * @return Whether Enter was pressed in it.
 */
bool TaskRows::DrawValues(Row& row, bool focus)
{
    if (section_ == TaskSection::Reward)
    {
        ImGui::SetNextItemWidth(-1.F);
        NumberField("##weight", row.weight, "%g");
        return NumberEntered();
    }
    if (section_ == TaskSection::Action)
    {
        ImGui::SetNextItemWidth(-1.F);
        // The list is a window of its own: its group does not see that the row changed.
        if (TaskActionSelector(row.head)) Check();
        kindCenter_ = ItemCenter();
        ImGui::TableNextColumn();
        if (row.head == ActionHead::Categorical)
        {
            ImGui::SetNextItemWidth(ImGui::GetFontSize() * ChoicesInEms);
            if (ImGui::InputInt("##choices", &row.choices, 1, 1)) Check();
            bool const entered = NumberEntered();
            ImGui::SameLine();
            ImGui::TextColored(FaintText, "choices");
            return entered;
        }
    }
    if (focus) ImGui::SetKeyboardFocusHere();
    // Left empty, the field shows the name that its one number takes.
    return NamesField("##values", row.name[0] != '\0' ? row.name.data() : WordsOf(section_).valuesHint, row.values, true);
}

/** @brief One row of the table. @return True when its bin was clicked. */
bool TaskRows::DrawRow(Row& row, bool focus)
{
    ImGui::TableNextRow();
    ImGui::TableNextColumn();
    if (focus) ImGui::SetKeyboardFocusHere();
    ImGui::PushStyleColor(ImGuiCol_Border, row.problem.empty() ? FrameOutline : HealthColor(editor::Health::Watch));
    bool const named = NamesField("##name", WordsOf(section_).nameHint, row.name, false);
    ImGui::PopStyleColor();
    ImGui::TableNextColumn();
    // Enter goes on: from the name to the names of its values while there is none, then to one more row.
    bool const toValues = named && row.name[0] != '\0' && row.values[0] == '\0' && NamesValues(section_, row);
    bool const entered = DrawValues(row, toValues) || (named && !toValues);
    add_ = add_ || (entered && &row == &rows_.back() && !Untouched(row) && row.problem.empty());
    ImGui::TableNextColumn();
    return IconButton("remove", StudioIcon::Remove, "Remove", rows_.size() > 1 || !Untouched(row));
}

void TaskRows::Draw()
{
    Words const& words = WordsOf(section_);
    float const em = ImGui::GetFontSize();
    if (std::exchange(add_, false))
    {
        if (!Untouched(rows_.back())) rows_.emplace_back();
        focus_ = true;
    }
    // A row that is filled in keeps its text: the keyboard goes to one that waits.
    bool const focus = std::exchange(focus_, false) && Untouched(rows_.back());
    ImGui::BeginGroup();
    std::optional<std::size_t> removed;
    if (ImGui::BeginTable("rows", ColumnsOf(section_)))
    {
        ImGui::TableSetupColumn("name", section_ == TaskSection::Reward ? ImGuiTableColumnFlags_WidthStretch : ImGuiTableColumnFlags_WidthFixed,
            section_ == TaskSection::Reward ? 1.F : em * NameInEms);
        if (section_ == TaskSection::Action) ImGui::TableSetupColumn("kind", ImGuiTableColumnFlags_WidthFixed, em * KindInEms);
        ImGui::TableSetupColumn("values", section_ == TaskSection::Reward ? ImGuiTableColumnFlags_WidthFixed : ImGuiTableColumnFlags_WidthStretch,
            section_ == TaskSection::Reward ? em * WeightInEms : 1.F);
        ImGui::TableSetupColumn("remove", ImGuiTableColumnFlags_WidthFixed, ImGui::GetFrameHeight());
        ImGui::TableNextColumn();
        ImGui::TextColored(FaintText, "Name");
        ImGui::TableNextColumn();
        if (section_ == TaskSection::Action)
        {
            ImGui::TextColored(FaintText, "Kind");
            ImGui::TableNextColumn();
        }
        ImGui::TextColored(FaintText, "%s", section_ == TaskSection::Reward ? "Weight" : "Values");
        HelpMark(section_ == TaskSection::Reward ? "Multiplies the points the game gives. A negative number takes points away." : words.valuesHelp);
        for (std::size_t index = 0; index < rows_.size(); ++index)
        {
            ImGui::PushID(static_cast<int>(index));
            if (DrawRow(rows_[index], focus && index + 1 == rows_.size())) removed = index;
            ImGui::PopID();
        }
        ImGui::EndTable();
    }
    if (removed)
    {
        rows_.erase(rows_.begin() + static_cast<std::ptrdiff_t>(*removed));
        if (rows_.empty()) rows_.emplace_back();
    }
    ImGui::EndGroup();
    if (removed || ImGui::IsItemEdited()) Check();
    if (IconLabelButton(words.add, StudioIcon::New, nullptr)) add_ = true;
    addCenter_ = ItemCenter();
    // Said once the row is left: not while it is typed.
    std::string const problem = Problem();
    bool const typing = ImGui::IsAnyItemActive();
    bool const started = !std::all_of(rows_.begin(), rows_.end(), Untouched);
    if (started && !typing && !problem.empty())
    {
        ImGui::SameLine();
        ImGui::AlignTextToFramePadding();
        ImGui::TextColored(HealthColor(editor::Health::Watch), "%s", problem.c_str());
    }
}

} // namespace ppokit::studio
