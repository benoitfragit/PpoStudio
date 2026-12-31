// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The page Settings of the environment in the window: found, changed, refused, saved, locked while a program runs.
 */
#include "window_support.hpp"

namespace {

using namespace window_tests;
using Section = studio::ProjectWindow::Section;

/** @brief The settings of a small simulation: two levels of groups, a list of records, notes the environment keeps. */
nlohmann::ordered_json Yard()
{
    return nlohmann::ordered_json::parse(R"({
        "formatVersion": 1,
        "arena": {"halfWidthMeters": 2.5, "walls": true, "start": {"distanceMeters": [0.2, 1.5], "corner": [0.0, 1.0, 2.0, 3.0]}},
        "episode": {"maxSeconds": 20.0, "seeds": 16},
        "obstacles": [{"name": "post", "radius": 0.1}, {"name": "crate", "radius": 0.2}],
        "recordedBy": {"tool": "yard-editor"}})");
}

/** @brief A copy of the reach project whose simulation has a settings file. @param editable Whether its environment lets it change. */
std::filesystem::path CopyWithSettings(std::filesystem::path const& folder, bool editable = true)
{
    CopyReach(folder);
    auto project = schema::LoadProject(folder);
    project.settings = "scenario.json";
    if (editable) project.environmentLibrary = PPOKIT_SCENARIO_ENVIRONMENT;
    WriteOrderedJson(folder / "scenario.json", Yard());
    schema::SaveProject(project);
    return folder;
}

/** @brief The text of the page, once laid out. */
std::string Page(studio::ProjectWindow& window)
{
    std::string text;
    Frame(window);
    Frame(window, &text);
    return ViewText(text);
}

/** @brief The page alone, to lock it as the window does while a program runs. */
struct PageAlone final
{
    studio::ScenarioView view;
    void Draw() { view.DrawEnvironment(); }
};

bool Has(std::string const& text, char const* part)
{
    return text.find(part) != std::string::npos;
}

/** @brief A card per group, a row per value the environment lets change; the rest is in the file, folded. */
void SettingsByGroup(std::filesystem::path const& folder)
{
    CopyWithSettings(folder);
    studio::ProjectWindow window(folder, {RunnerProgram()});
    window.Show(Section::Environment);
    std::string page = Page(window);
    Check(InOrder(page, {"Search settings", "Arena", "Half width | { 2.5 } m", "Walls | [x]", "Start Arena", "Distance | { 0.2 } { 1.5 } m",
                      "Corner | { 0 } { 1 } { 2 } { 3 }", "Episode", "Max seconds | { 20 }", "Seeds | { 16 }", "Obstacles",
                      "| Name | Radius |", "| post | { 0.1 } |", "The whole file read only"}),
        "each group has its values, their unit after them, a list its numbers, a list of records its table: " + page);
    Check(!Has(page, "meters"), "a unit is said once: " + page);
    Check(!Has(page, "Format version") && !Has(page, "yard-editor") && !Has(page, "Environment module"),
        "what the environment keeps to itself is not offered, and the whole file is folded: " + page);
    Check(!Has(page, "Save") && !Has(page, "Revert") && !Has(page, "changed") && !Has(page, "default"),
        "with nothing to save there is no Save, and an unchanged value says nothing: " + page);

    // The numbers of a list all fit beside its name: the last one is a field that can be reached.
    window.Scenario().SetWholeFileShown(true);
    page = Page(window);
    Check(InOrder(page, {"The whole file read only", "scenario.json", "Environment module", "Format version | 1", "Tool | yard-editor"}),
        "the whole file is shown on demand, with its path and its module: " + page);
    Check(!window.Unsaved(), "looking at the settings changes nothing");
}

/** @brief One value changed: Save and Revert come in the header, its row offers Reset, and nothing moves. */
void ChangedAndSaved(std::filesystem::path const& folder)
{
    CopyWithSettings(folder);
    std::filesystem::path const file = folder / "scenario.json";
    studio::ProjectWindow window(folder, {RunnerProgram()});
    window.Show(Section::Environment);
    Page(window);
    auto& view = window.Scenario();
    ImVec2 const search = FirstTextField(window);
    ImVec2 const module = FindItem(window, "The whole file");
    Check(search.x > 0.F && module.x > 0.F, "the page has its search and, at its end, the whole file");
    auto const unmoved = [&](char const* when) {
        ImVec2 const now = FindItem(window, "The whole file");
        Check(now.x == module.x && now.y == module.y, std::string("nothing moved ") + when);
    };

    Check(view.SetScalar("/episode/maxSeconds", 30.) && view.UnsavedScenarioChanges() == 1, "one value is changed");
    std::string page = Page(window);
    Check(InOrder(page, {"1 unsaved change", "[ Revert ]", "[ Save ]", "Search settings", "Max seconds | { 30 }"}),
        "the header counts the change and offers Save: " + page);
    unmoved("with the change");
    ImVec2 const back = FindByTooltip(window, "Back to 20");
    Check(back.y > search.y && back.y < module.y, "the row has the icon that puts the value back, and says which one");
    Click(window, back);
    Check(!window.Unsaved() && Has(Page(window), "Max seconds | { 20 }"), "the icon puts the value of the file back");
    unmoved("once it is back");

    Check(view.SetScalar("/episode/maxSeconds", 30.) && window.Unsaved(), "it is changed again");
    Frame(window);
    Click(window, studio::ViewActionCenter(0));
    Check(!window.Unsaved() && Has(Page(window), "Max seconds | { 20 }"), "Revert reads the file again");

    // What the environment refuses is not written; its reason stands beside the search.
    Check(view.SetScalar("/episode/maxSeconds", 0.), "a value the environment will refuse is taken in the draft");
    Frame(window);
    Click(window, studio::ViewActionCenter(1));
    page = Page(window);
    Check(window.Unsaved() && ReadOrderedJson(file) == Yard() && InOrder(page, {"[ Save ]", "Not saved: an episode lasts more than 0 s", "Arena"}),
        "a refused file is not written, and the page says why: " + page);
    unmoved("with the refusal");

    Check(view.SetScalar("/episode/maxSeconds", 40.), "the value is corrected");
    Check(!Has(Page(window), "Not saved"), "the refusal goes with it");
    Click(window, studio::ViewActionCenter(1));
    page = Page(window);
    auto expected = Yard();
    expected["episode"]["maxSeconds"] = 40.;
    Check(!window.Unsaved() && ReadOrderedJson(file) == expected, "Save writes the value and leaves the rest");
    Check(Has(page, "Scenario validated by the environment and saved.") && !Has(page, "[ Save ]"),
        "the header says that it is saved, in place of its buttons: " + page);
    unmoved("with the answer");
}

/** @brief The search keeps the settings whose name or place matches, in cards that keep their columns. */
void FindASetting(std::filesystem::path const& folder)
{
    CopyWithSettings(folder);
    studio::ProjectWindow window(folder, {RunnerProgram()});
    window.Show(Section::Environment);
    Page(window);
    ImVec2 const search = FirstTextField(window);
    Retype(window, search, "SEEDS");
    std::string page = Page(window);
    Check(InOrder(page, {"Episode", "Seeds | { 16 }"}) && !Has(page, "Max seconds") && !Has(page, "Arena"),
        "the name is found whatever the case: " + page);
    Retype(window, search, "arena/start");
    page = Page(window);
    Check(InOrder(page, {"Start Arena", "Distance", "Corner"}) && !Has(page, "Half width"), "so is the place in the file: " + page);
    Retype(window, search, "no such thing");
    page = Page(window);
    Check(Has(page, "No editable setting matches this search.") && Has(page, "The whole file"), "a search without match says so: " + page);
    Check(!window.Unsaved(), "a search changes nothing");
}

/** @brief An environment that lets nothing be changed: the file is shown as it is, and "?" says why. */
void ReadOnlySettings(std::filesystem::path const& folder)
{
    CopyWithSettings(folder, false);
    studio::ProjectWindow window(folder, {RunnerProgram()});
    window.Show(Section::Environment);
    std::string const page = Page(window);
    Check(InOrder(page, {"The whole file", "read only", "scenario.json", "Environment module", "Format version | 1", "Arena", "Half width meters | 2.5"})
            && !Has(page, "{ ") && !Has(page, "Search settings") && !Has(page, "Save"),
        "the values are shown, without a field nor a Save: " + page);
}

/** @brief The first field of a value: under the search, found where the cursor becomes a text cursor. */
template<typename View>
ImVec2 FirstValue(View& view)
{
    ImGuiIO& io = ImGui::GetIO();
    ImVec2 const search = FirstTextField(view);
    for (float y = search.y + 3.F * ImGui::GetFrameHeight(); y < io.DisplaySize.y; y += 6.F)
    {
        for (float x = 200.F; x < io.DisplaySize.x; x += 20.F)
        {
            io.AddMousePosEvent(x, y);
            Frame(view);
            if (ImGui::GetMouseCursor() == ImGuiMouseCursor_TextInput) return ImVec2(x, y);
        }
    }
    return ImVec2(-1.F, -1.F);
}

/** @brief A program that starts takes no setting away: each stays in its place, greyed, and the header says why. */
void LockedWhileAProgramRuns(std::filesystem::path const& folder)
{
    CopyWithSettings(folder);
    schema::Project const project = schema::LoadProject(folder);
    PageAlone page{studio::ScenarioView(project)};
    std::string free;
    Frame(page);
    Frame(page, &free);
    ImVec2 const field = FirstValue(page);
    Check(field.x > 0.F, "the settings are fields");
    page.view.SetEditingAllowed(false, true);
    std::string locked;
    Frame(page);
    Frame(page, &locked);
    Check(Has(locked, "Read only while a program runs.") && !Has(locked, "lets no value of this scenario be edited"),
        "the header says why nothing can be changed, and that is not the environment: " + locked);
    auto const settings = [](std::string const& text) { return text.substr(std::min(text.size(), text.find("Search settings"))); };
    Check(Has(free, "Half width | { 2.5 } m") && settings(locked) == settings(free), "the settings are all still there: " + locked);
    Retype(page, field, "9");
    Press(page, ImGuiKey_Tab);
    Check(!page.view.Dirty(), "typing in a greyed field changes nothing");
    page.view.SetEditingAllowed(true);
    Retype(page, field, "9");
    Press(page, ImGuiKey_Tab);
    Check(page.view.Dirty(), "once the program ended, the same keys change it");
    // A change waiting when a training starts elsewhere: its two buttons are dimmed, and say why.
    page.view.SetEditingAllowed(false, true);
    Frame(page);
    Frame(page);
    for (std::size_t const button : {0U, 1U})
        Check(Has(TooltipAt(page, studio::ViewActionCenter(button)), "Read only while a program runs."), "Revert and Save say why they cannot be clicked");
}

/** @brief What a Save answers stays on its page: the settings and the curriculum are two files. */
void EachPageHasItsAnswer(std::filesystem::path const& folder)
{
    CopyWithSettings(folder);
    studio::ProjectWindow window(folder, {RunnerProgram()});
    auto& view = window.Scenario();
    window.Show(Section::Environment);
    Check(view.SetScalar("/episode/maxSeconds", 0.) && !window.SaveAll() && Has(Page(window), "an episode lasts more than 0 s"),
        "the environment refuses the settings, on their page");
    window.Show(Section::Curriculum);
    std::string page = Page(window);
    Check(!Has(page, "an episode lasts more than 0 s") && Has(page, "Not started yet."), "the page of the curriculum still says where it stands: " + page);
    Check(view.SetScalar("/episode/maxSeconds", 40.) && window.SaveAll(), "the settings are corrected and saved");
    page = Page(window);
    Check(!Has(page, "Scenario validated") && Has(page, "Not started yet."), "their answer is not on the page of the curriculum: " + page);
    Check(view.SetExternalScalar("/stages/0/promotion/window", std::uint64_t{40}) && window.SaveAll() && Has(Page(window), "Curriculum saved."),
        "the curriculum answers on its own page");
    window.Show(Section::Environment);
    page = Page(window);
    Check(!Has(page, "Curriculum saved.") && Has(page, "Half width"), "and not on the one of the settings: " + page);
}

/** @brief A file that does not read: the first line of the page says why, and one button reads it again. */
void UnreadableSettings(std::filesystem::path const& folder)
{
    CopyWithSettings(folder);
    std::ofstream(folder / "scenario.json") << "{ \"arena\": ";
    studio::ProjectWindow window(folder, {RunnerProgram()});
    window.Show(Section::Environment);
    std::string page = Page(window);
    Check(InOrder(page, {"The scenario cannot be read.", "[ Read the file again ]"}) && !Has(page, "Search settings"),
        "the page says that the file does not read: " + page);
    WriteOrderedJson(folder / "scenario.json", Yard());
    ImVec2 const again = FindItem(window, "Read the file again");
    Check(again.x > 0.F, "the button is there to click");
    if (again.x > 0.F) Click(window, again);
    page = Page(window);
    Check(Has(page, "Half width | { 2.5 }"), "once repaired, its settings are shown: " + page);
}

/** @brief A program that keeps the settings of its learner in its own file: the page Training shows them as they are, in one card. */
void LearnerWithItsOwnFile(std::filesystem::path const& folder)
{
    CopyReach(folder);
    auto project = schema::LoadProject(folder);
    project.learnerSettings = "learner.json";
    WriteOrderedJson(folder / "learner.json", nlohmann::ordered_json::parse(R"({"rate": 0.0003, "replay": {"size": 1000}})"));
    schema::SaveProject(project);
    studio::ProjectWindow window(folder, {RunnerProgram()});
    window.Show(Section::Training);
    std::string const page = Page(window);
    Check(InOrder(page, {"Learner settings", "read only", "Copy the path", "learner.json", "Rate | 0.0003", "Replay 1", "Size | 1000"})
            && !Has(page, "{ "),
        "the values are shown with where they are, and without a field: " + page);
}

void Checks(std::filesystem::path const& root)
{
    SettingsByGroup(root / "by_group");
    ChangedAndSaved(root / "changed_and_saved");
    FindASetting(root / "find");
    ReadOnlySettings(root / "read_only");
    LockedWhileAProgramRuns(root / "locked");
    EachPageHasItsAnswer(root / "answers");
    UnreadableSettings(root / "unreadable");
    LearnerWithItsOwnFile(root / "learner");
}

} // namespace

int main()
{
    return RunChecks("settings", Checks);
}
