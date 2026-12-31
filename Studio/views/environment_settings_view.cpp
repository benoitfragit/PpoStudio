// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The page Settings of the environment: the values of the scenario it lets change, then the whole file.
 */
#include "scenario_view.hpp"

#include "open_file.hpp"
#include "page_keys.hpp"
#include "search_field.hpp"
#include "studio_theme.hpp"

#include "ppokit/editor/number_text.hpp"
#include "ppokit/editor/text_match.hpp"

#include <imgui.h>

#include <algorithm>
#include <iterator>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace ppokit::studio {
namespace {

using Json = nlohmann::ordered_json;

/** @brief Width of the field that searches a setting, and the narrowest line beside it, in font sizes. */
constexpr float FindWidthInEms = 22.F;
constexpr float NarrowestAnswerInEms = 20.F;

/** @brief Room of the unit after the fields of a setting, in font sizes. */
constexpr float UnitRoomInEms = 3.F;

/** @brief The words that end the name of a setting to say its unit, and the sign written after its field. */
constexpr std::pair<char const*, char const*> Units[] = {{"meters", "m"}, {"metres", "m"}, {"mps", "m/s"}, {"seconds", "s"},
    {"milliseconds", "ms"}, {"degrees", "\xC2\xB0"}, {"radians", "rad"}, {"percent", "%"}, {"kilograms", "kg"}, {"newtons", "N"},
    {"hertz", "Hz"}, {"hz", "Hz"}, {"pixels", "px"}};

/** @brief The name of a setting as it is shown, and its unit when its last word says one. */
struct NameAndUnit final
{
    std::string name;
    char const* unit = nullptr;
};

/** @brief "Half width meters" is "Half width", in m. "Max seconds" stays whole: "Max" alone names nothing. */
NameAndUnit SplitUnit(std::string const& label)
{
    std::size_t const space = label.rfind(' ');
    if (space == std::string::npos || space <= std::string("Max").size()) return {label};
    for (auto const& [word, sign] : Units)
        if (label.compare(space + 1, std::string::npos, word) == 0) return {label.substr(0, space), sign};
    return {label};
}

/** @brief Whether the name or the place of a setting contains the text searched, whatever the case. */
bool Matches(EditableSetting const& setting, std::string const& wanted)
{
    return wanted.empty() || editor::ContainsIgnoringCase(setting.label, wanted)
        || editor::ContainsIgnoringCase(setting.pointer, wanted);
}

/** @brief Editing rights of the scenario file: the environment decides, value by value. */
class ScenarioAccess final : public SettingsFormAccess
{
public:
    ScenarioAccess(ScenarioView& view, bool locked) noexcept : view_(view), locked_(locked) {}
    bool CanEdit(std::string const& pointer) const override { return view_.Offers(pointer); }
    bool Locked() const override { return locked_; }
    void Set(std::string const& pointer, Json value) override { view_.SetScalar(pointer, std::move(value)); }

private:
    ScenarioView& view_;
    bool locked_;
};

} // namespace

void ScenarioView::DrawEnvironment()
{
    if (BeginViewColumn("environment"))
    {
        DrawEnvironmentHeader();
        if (project_.SettingsFile()) DrawEnvironmentSettings();
    }
    EndViewColumn();
}

void ScenarioView::DrawEnvironmentHeader()
{
    using Place = ViewAction::Place;
    enum : std::size_t { Reverted, Saved, Opened, ReadAgain, Copied };
    std::size_t const changes = dirty_ ? std::max<std::size_t>(1, UnsavedScenarioChanges()) : 0;
    bool const savable = provider_ != nullptr && editingAllowed_ && dirty_;
    Place const keep = dirty_ ? Place::Header : Place::Hidden;
    std::filesystem::path const file = project_.SettingsFile().value_or(std::filesystem::path());
    std::string const place = file.lexically_normal().string();
    std::string const note = changes > 0 ? editor::CountText(changes, "unsaved change")
        : !editingAllowed_ ? std::string(ReadOnlyWhileRunning)
        : AnswersForSettings() && !statusIsError_ ? status_ : std::string();
    std::optional<std::size_t> const action = ViewHeader("Environment",
        "What the simulation does in each episode. The environment checks every value before it is saved.",
        {{"Revert", editingAllowed_ ? "Drop the unsaved changes and read the file again." : ReadOnlyWhileRunning, savable, false, keep},
            {"Save", editingAllowed_ ? "Have the environment validate the values, then write the file (Ctrl+S). They apply at the next launch."
                                     : ReadOnlyWhileRunning,
                savable, true, keep},
            {"Open the file", place.c_str(), true, false, Place::Menu},
            {"Read the file again", "The unsaved changes are kept.", true, false, Place::Menu},
            {"Copy the path", place.c_str(), true, false, Place::Menu}},
        note.empty() ? nullptr : note.c_str());
    if (action == std::optional<std::size_t>(Reverted)) Revert();
    else if (action == std::optional<std::size_t>(Saved) || (SavePressed() && savable)) SaveScenario();
    else if (action == std::optional<std::size_t>(Opened)) OpenWithDefaultProgram(file);
    else if (action == std::optional<std::size_t>(ReadAgain)) Reload();
    else if (action == std::optional<std::size_t>(Copied)) ImGui::SetClipboardText(place.c_str());
}

void ScenarioView::DrawEnvironmentSettings()
{
    if (!scenarioError_.empty())
    {
        // The first line of the page says that the file does not read, and why.
        BeginCard("unreadable");
        std::string const place = project_.SettingsFile()->lexically_normal().string();
        if (EmptyState(StudioIcon::World, "The settings are shown once their file reads.", place.c_str(), {"Read the file again"})) Reload();
        EndCard();
        return;
    }
    if (provider_ == nullptr)
    {
        BeginCard("as-written", "The whole file", "read only",
            "This environment has no way to check a change made here: edit the file itself.");
        DrawWholeScenario();
        EndCard();
        return;
    }
    DrawEnvironmentSearch();
    std::string const wanted = find_.data();
    // No task-specific list of fields is kept in the Studio: the environment says, value by
    // value, what may be edited, and the file gives the groups.
    ScenarioAccess access(*this, !editingAllowed_);
    EditableLayout const layout = LayOutEditable(scenario_, access);
    bool any = false;
    for (EditableGroup const& group : layout.groups) any = DrawEnvironmentGroup(group, wanted, access) || any;
    for (EditableSetting const& table : layout.tables)
    {
        if (!Matches(table, wanted)) continue;
        any = true;
        BeginCard(table.pointer.c_str(), table.label.c_str());
        DrawSettingsForm(scenario_.at(Json::json_pointer(table.pointer)), Json::json_pointer(table.pointer), &access);
        EndCard();
    }
    if (!any)
    {
        BeginCard("nothing");
        EmptyState(StudioIcon::Search, wanted.empty() ? "The environment lets no value of this scenario be edited here."
                                                      : "No editable setting matches this search.");
        EndCard();
    }
    BeginCard("whole-file");
    bool const shown = FoldLine("The whole file", "read only", wholeFileShown_);
    ItemTooltip("Every value of the scenario file, read only: also those the environment keeps to itself.");
    if (shown) DrawWholeScenario();
    EndCard();
}

void ScenarioView::DrawEnvironmentSearch()
{
    BeginCard("find");
    float const em = ImGui::GetFontSize();
    float const width = ImGui::GetContentRegionAvail().x;
    ImVec2 const start = ImGui::GetCursorScreenPos();
    SearchField("##find", "Search settings\xE2\x80\xA6", find_.data(), find_.size(), std::min(width, em * FindWidthInEms));
    // Why the environment refused the last Save. Its line is there from the start: an answer moves no setting.
    bool const refused = AnswersForSettings() && statusIsError_;
    bool const beside = width >= em * (FindWidthInEms + NarrowestAnswerInEms);
    if (beside) ImGui::SetCursorScreenPos(ImVec2(start.x + em * (FindWidthInEms + 1.F), start.y + ImGui::GetStyle().FramePadding.y));
    if (refused) StatusInLine(editor::Health::Watch, status_, {}, ImGui::GetContentRegionAvail().x);
    else ImGui::Dummy(ImVec2(0.F, ImGui::GetTextLineHeight()));
    EndCard();
}

bool ScenarioView::DrawEnvironmentGroup(EditableGroup const& group, std::string const& wanted, SettingsFormAccess& access)
{
    std::vector<EditableSetting> shown;
    std::copy_if(group.settings.begin(), group.settings.end(), std::back_inserter(shown),
        [&wanted](EditableSetting const& setting) { return Matches(setting, wanted); });
    if (shown.empty()) return false;
    BeginCard((group.path + "/" + group.title).c_str(), group.title.c_str(), group.path.c_str());
    // The width of the whole group: a search does not move the values it leaves in sight.
    float width = 0.F;
    for (EditableSetting const& setting : group.settings)
    {
        float const unit = SplitUnit(setting.label).unit ? UnitRoomInEms : 0.F;
        width = std::max(width, EditableSettingWidthInEms(scenario_.at(Json::json_pointer(setting.pointer))) + unit);
    }
    if (BeginSettings("settings", width))
    {
        for (EditableSetting const& setting : shown) DrawEnvironmentSetting(setting, access);
        EndSettings();
    }
    EndCard();
    return true;
}

void ScenarioView::DrawEnvironmentSetting(EditableSetting const& setting, SettingsFormAccess& access)
{
    Json::json_pointer const pointer(setting.pointer);
    ImGui::PushID(setting.pointer.c_str());
    NameAndUnit const shown = SplitUnit(setting.label);
    BeginSettingRow(shown.name.c_str());
    // The tooltip says where the value is in the file.
    ItemTooltip(setting.pointer.c_str());
    SettingExplanation(nullptr);
    DrawEditableSetting(scenario_, setting.pointer, access);
    if (shown.unit) SettingUnit(shown.unit);
    // Changed is compared with the file: the icon puts back the value it holds.
    bool const known = savedScenario_.contains(pointer);
    bool const changed = !known || scenario_.at(pointer) != savedScenario_.at(pointer);
    ImGui::BeginDisabled(!editingAllowed_);
    std::string const inTheFile = changed && known ? editor::CompactValue(savedScenario_.at(pointer)) : std::string();
    bool const back = SettingState(changed && known ? SettingMark::Changed : SettingMark::None, inTheFile.empty() ? nullptr : inTheFile.c_str());
    ImGui::EndDisabled();
    if (back)
    {
        scenario_.at(pointer) = savedScenario_.at(pointer);
        dirty_ = scenario_ != savedScenario_;
        status_.clear();
    }
    ImGui::PopID();
}

void ScenarioView::DrawWholeScenario() const
{
    MutedWrapped(project_.SettingsFile()->lexically_normal().string().c_str());
    std::string const module = project_.environmentLibrary.empty()
        ? schema::CommandExecutable(project_, schema::ProjectCommand::Inference) : project_.environmentLibrary;
    MutedWrapped(("Environment module  " + module).c_str());
    DrawSettingsForm(scenario_, Json::json_pointer{}, nullptr);
}

} // namespace ppokit::studio
