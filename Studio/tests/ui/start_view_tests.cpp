// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The start screen, run headless. Its tiles share one line. "New project" asks one thing at a time and
 *        writes the task that was typed; "From a template" offers the templates of ppokit-new as cards, and
 *        Create writes, through the studio, exactly the files tools::WriteNewProject writes for that template.
 */
#include "file_dialogs.hpp"
#include "form_panel.hpp"
#include "studio_app.hpp"
#include "studio_theme.hpp"

#include "ppokit/editor/task_draft.hpp"
#include "ppokit/schema/project.hpp"
#include "ppokit/tools/scaffold.hpp"

#include <imgui.h>
#include <imgui_internal.h>
#include <imnodes.h>
#include <implot.h>

#include <cmath>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <map>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;
using namespace ppokit;
using studio::FormAnswer;
using studio::FormButtonCenter;
using Page = studio::StartView::Page;
using Step = studio::ProjectGuide::Step;

/** @brief Size of the headless window, in pixels. */
constexpr float WindowWidth = 1500.F;
constexpr float WindowHeight = 1100.F;

int failures = 0;

void Check(bool condition, std::string const& description)
{
    if (!condition)
    {
        std::cerr << "FAILED: " << description << '\n';
        ++failures;
    }
}

bool Has(std::string const& text, std::string const& part)
{
    return text.find(part) != std::string::npos;
}

/** @brief One frame of the studio; `renderedText` receives the text of its widgets. */
void Frame(studio::StudioApp& app, std::string* renderedText = nullptr)
{
    ImGui::NewFrame();
    ImGui::SetNextWindowPos(ImVec2(0.F, 0.F));
    ImGui::SetNextWindowSize(ImGui::GetIO().DisplaySize);
    ImGui::Begin("studio", nullptr, ImGuiWindowFlags_NoDecoration);
    if (renderedText != nullptr)
    {
        ImGui::LogToBuffer(2);
    }
    app.Draw();
    if (renderedText != nullptr)
    {
        *renderedText = ImGui::GetCurrentContext()->LogBuffer.c_str();
        ImGui::LogFinish();
    }
    ImGui::End();
    ImGui::Render();
}

/** @brief A left click at `point`: press in one frame, release in the next. */
void Click(studio::StudioApp& app, ImVec2 point)
{
    ImGuiIO& io = ImGui::GetIO();
    io.AddMousePosEvent(point.x, point.y);
    Frame(app);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    Frame(app);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    Frame(app);
    io.AddMousePosEvent(-1.F, -1.F);
    Frame(app);
}

/** @brief Every file below `folder`, by its path relative to it. */
std::map<std::string, std::string> FilesOf(fs::path const& folder)
{
    std::map<std::string, std::string> files;
    for (fs::directory_entry const& entry : fs::recursive_directory_iterator(folder))
    {
        if (entry.is_regular_file())
        {
            std::ifstream stream(entry.path(), std::ios::binary);
            files[fs::relative(entry.path(), folder).generic_string()] =
                std::string(std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>());
        }
    }
    return files;
}

/** @brief The project.json of a folder names the template's libraries for the project's name. */
bool NamesLibrariesOf(fs::path const& folder, std::string const& name)
{
    schema::Project const project = schema::LoadProject(folder);
    return project.name == name && project.program.executable == "ppokit-run";
}

/** @brief The form shows one card per template, with what each one teaches. */
void FormOffersTheTemplates(studio::StudioApp& app)
{
    std::string text;
    Frame(app, &text);
    Check(app.Start().Shown() == Page::Home && app.Start().Template().CardCenters().empty(),
        "the start screen opens without the form of the templates");
    Click(app, app.Start().LastHotspots().fromTemplate);
    Check(app.Start().Shown() == Page::Template, "a click on the From a template tile opens the form");
    Frame(app, &text);
    std::vector<tools::ProjectTemplate> const& templates = tools::ProjectTemplates();
    Check(app.Start().Template().CardCenters().size() == templates.size() && templates.size() == 4,
        "the form draws one card per template of ppokit-new");
    Check(app.Start().Template().Chosen() == tools::DefaultProjectTemplate,
        "the default template of ppokit-new is selected until a card is chosen");
    bool inside = true;
    for (ImVec2 const& card : app.Start().Template().CardCenters())
    {
        inside = inside && card.x > 0.F && card.x < WindowWidth && card.y > 0.F && card.y < WindowHeight;
    }
    Check(inside, "every card is drawn inside the window");
    for (tools::ProjectTemplate const& known : templates)
    {
        app.Start().Template().Choose(known.name);
        Frame(app, &text);
        Check(Has(text, known.title) && Has(text, known.teaches), "the form says what " + known.name + " teaches: [" + text + "]");
    }
    app.Start().Template().Choose(tools::DefaultProjectTemplate);
}

/** @brief The form and its main button are inside a small window, and the button stays there when it is smaller still. */
void CreateIsAlwaysVisible(studio::StudioApp& app, std::string const& form)
{
    ImGuiIO& io = ImGui::GetIO();
    // 1366 x 768 at 100 % and at 150 % (as seen by a font of the usual size), then a window made very low.
    for (ImVec2 const size : {ImVec2(1366.F, 768.F), ImVec2(911.F, 512.F), ImVec2(640.F, 240.F)})
    {
        io.DisplaySize = size;
        Frame(app);
        Frame(app);
        Frame(app);
        ImVec2 const create = FormButtonCenter(FormAnswer::Accept);
        float const half = ImGui::GetFrameHeight() * 0.5F;
        Check(create.x > 0.F && create.x < size.x && create.y - half > 0.F && create.y + half < size.y,
            form + ": Create is inside a window of " + std::to_string(static_cast<int>(size.x)) + " x "
                + std::to_string(static_cast<int>(size.y)) + ": y " + std::to_string(create.y));
    }
    io.DisplaySize = ImVec2(WindowWidth, WindowHeight);
    Frame(app);
}

/** @brief A click on a card selects its template; the others stay one click away. */
void ClickSelectsACard(studio::StudioApp& app)
{
    std::vector<tools::ProjectTemplate> const& templates = tools::ProjectTemplates();
    for (std::size_t index = templates.size(); index-- > 0;)
    {
        Click(app, app.Start().Template().CardCenters()[index]);
        Check(app.Start().Template().Chosen() == templates[index].name,
            "a click on the card '" + templates[index].title + "' selects the template " + templates[index].name);
    }
    Check(!app.Start().Template().Choose("no_such_template") && app.Start().Template().Chosen() == templates[0].name,
        "an unknown template is refused and the selection stays");
}

/**
 * @brief Create writes the template's project through the studio: the same bytes as
 *        tools::WriteNewProject (what ppokit-new --template writes), and the studio opens it.
 */
void CreateWritesTheTemplate(fs::path const& root, std::string const& templateName)
{
    std::string const name = templateName + "_made";
    fs::path const parent = root / ("studio-" + templateName);
    fs::path const reference = root / ("generator-" + templateName);
    fs::create_directories(parent);
    studio::StudioApp app(root / ("recent-" + templateName + ".txt"), {});
    Frame(app);
    Click(app, app.Start().LastHotspots().fromTemplate);
    Click(app, FormButtonCenter(FormAnswer::Accept));
    Check(!app.Start().Template().Project() && app.Project() == nullptr && app.Start().Shown() == Page::Template,
        templateName + ": Create asks nothing while the form has no name");
    std::size_t const index =
        static_cast<std::size_t>(tools::FindProjectTemplate(templateName) - tools::ProjectTemplates().data());
    Click(app, app.Start().Template().CardCenters()[index]);
    app.Start().Template().Fill(name, parent);
    Frame(app);
    Click(app, FormButtonCenter(FormAnswer::Accept));
    Frame(app);
    Check(fs::exists(parent / name / "project.json"), templateName + ": a click on Create writes the project");
    if (!fs::exists(parent / name / "project.json"))
    {
        return;
    }
    tools::WriteNewProject(name, reference, false, templateName);
    Check(FilesOf(parent / name) == FilesOf(reference / name),
        templateName + ": the studio writes the files of ppokit-new --template " + templateName + ", byte for byte");
    Check(NamesLibrariesOf(parent / name, name), templateName + ": the new project.json loads");
    Check(app.Project() != nullptr, templateName + ": the studio opens the project it created");
    std::string text;
    Frame(app, &text);
    Frame(app, &text);
    Check(app.Start().Shown() == Page::Home, templateName + ": the form is closed once the project is created");
}

/**
 * @brief The name typed becomes the name of a folder: "My Game" is welcome and the form shows
 *        my_game before Create. A folder that already holds that project keeps the form open,
 *        with the reason beside the name, and nothing is written; another name then creates it.
 */
void NameIsShownAndChecked(fs::path const& root)
{
    fs::path const parent = root / "named";
    fs::create_directories(parent / "my_game");
    std::ofstream(parent / "my_game" / "kept.txt") << "a file of the user\n";
    auto const kept = FilesOf(parent / "my_game");
    studio::StudioApp app(root / "recent-named.txt", {});
    Frame(app);
    Click(app, app.Start().LastHotspots().fromTemplate);
    // The form opens with its Name field being edited: a card takes the keyboard from it, as before a paste.
    Click(app, app.Start().Template().CardCenters()[0]);
    std::string text;

    app.Start().Template().Fill("My Game", parent);
    Frame(app, &text);
    Check(Has(text, "my_game already exists in this folder"),
        "a name that is taken is said beside the field while it is typed: [" + text + "]");
    Click(app, FormButtonCenter(FormAnswer::Accept));
    Check(!app.Start().Template().Project(), "Create asks nothing for a folder that already exists");
    Frame(app, &text);
    Check(app.Start().Shown() == Page::Template && app.Project() == nullptr && Has(text, "my_game already exists in this folder")
            && FilesOf(parent / "my_game") == kept,
        "the form stays open with the reason, and the folder is left as it was: [" + text + "]");
    // The dimmed button says what to change.
    ImGui::GetIO().AddMousePosEvent(FormButtonCenter(FormAnswer::Accept).x, FormButtonCenter(FormAnswer::Accept).y);
    bool told = false;
    for (int frame = 0; frame < 60 && !told; ++frame)
    {
        Frame(app, &text);
        told = Has(text, "Choose another name: this one already exists in the folder.");
    }
    ImGui::GetIO().AddMousePosEvent(-1.F, -1.F);
    Check(told, "hovering Create says to choose another name: [" + text + "]");

    // Nothing usable in what was typed: the rule, in a few words.
    app.Start().Template().Fill("123", parent);
    Frame(app, &text);
    Check(Has(text, "a-z, 0-9 and _ only, a letter first") && !app.Start().Template().Project(),
        "a name without a letter gets the rule: [" + text + "]");
    // A name that is already one says nothing more.
    app.Start().Template().Fill("my_game_2", parent);
    Frame(app, &text);
    Check(!Has(text, "will be named") && !Has(text, "already exists"), "a name written as a folder needs no remark: [" + text + "]");

    app.Start().Template().Fill("My Game 2", parent);
    Frame(app, &text);
    Check(Has(text, "will be named my_game_2"), "the form shows the name the project will have: [" + text + "]");
    Click(app, FormButtonCenter(FormAnswer::Accept));
    Frame(app);
    Check(fs::exists(parent / "my_game_2" / "project.json") && !fs::exists(parent / "My Game 2")
            && NamesLibrariesOf(parent / "my_game_2", "my_game_2"),
        "Create writes the project under the name that was shown");
    Check(app.Project() != nullptr && app.Start().Shown() == Page::Home, "and the form closes once the project is open");
}

/** @brief Types `text` in the field that has the keyboard. */
void Type(studio::StudioApp& app, std::string const& text)
{
    ImGui::GetIO().AddInputCharactersUTF8(text.c_str());
    Frame(app);
}

/** @brief Types `text` in the field that has the keyboard, then Enter. */
void TypeAndEnter(studio::StudioApp& app, std::string const& text)
{
    ImGuiIO& io = ImGui::GetIO();
    Type(app, text);
    io.AddKeyEvent(ImGuiKey_Enter, true);
    Frame(app);
    io.AddKeyEvent(ImGuiKey_Enter, false);
    Frame(app);
}

/** @brief A path typed with "~" is in the home folder, as in a terminal: never in a folder named "~". */
void TildeIsTheHomeFolder(fs::path const& root)
{
    fs::path const home = root / "home";
    fs::path const elsewhere = root / "elsewhere";
    fs::create_directories(home / "games");
    fs::create_directories(elsewhere);
#if defined(_WIN32)
    _wputenv_s(L"USERPROFILE", home.c_str());
#else
    ::setenv("HOME", home.c_str(), 1);
#endif
    fs::path const before = fs::current_path();
    fs::current_path(elsewhere);
    {
        studio::StudioApp app(root / "recent-home.txt", {});
        app.Start().Show(Page::Template);
        app.Start().Template().Fill("kart", "~/games");
        Frame(app);
        Frame(app);
        Click(app, FormButtonCenter(FormAnswer::Accept));
        Frame(app);
        Check(fs::exists(home / "games" / "kart" / "project.json") && fs::is_empty(elsewhere),
            "Create writes in the home folder the project whose folder is typed ~/games");
        // The folder is taken now: the form says it for the typed path too.
        studio::StudioApp again(root / "recent-home.txt", {});
        again.Start().Show(Page::Template);
        again.Start().Template().Fill("kart", "~/games");
        Check(!again.Start().Template().Project(), "a project that exists in the home folder is not created again");
    }
    if (!studio::NativeDialogsAvailable())
    {
        fs::remove(root / "recent-home.txt");
        tools::WriteNewProject("rally", home / "games", false, "reach");
        studio::StudioApp app(root / "recent-home.txt", {});
        Frame(app);
        Click(app, app.Start().LastHotspots().openProject);
        TypeAndEnter(app, "~/games/rally");
        Check(app.Project() != nullptr && app.Project()->Project().root == home / "games" / "rally",
            "Open finds the project whose folder is typed ~/games/rally");
    }
    fs::current_path(before);
}

/** @brief The part of the window named after `name`: a child, whatever its parent. */
ImGuiWindow const* Part(char const* name)
{
    for (ImGuiWindow const* const window : ImGui::GetCurrentContext()->Windows)
        if (window->Active && std::string(window->Name).find(std::string("/") + name) != std::string::npos
            && std::string(window->Name).rfind('/') == std::string(window->Name).find(std::string("/") + name)) return window;
    return nullptr;
}

/** @brief Without a folder picker "Open project" shows a field: ready to type in, whole, and with its error under it. */
void OpenByItsPath(fs::path const& root)
{
    if (studio::NativeDialogsAvailable()) return;
    fs::path const list = root / "recent-path.txt";
    std::ofstream recent(list);
    for (char const* const name : {"one", "two", "three", "four"})
    {
        tools::WriteNewProject(name, root / "recent", false, "reach");
        recent << (root / "recent" / name).u8string() << '\n';
    }
    recent.close();
    ImGuiIO& io = ImGui::GetIO();
    studio::StudioApp app(list, {});
    Frame(app);
    // A window too low for the list: its scroll bar is beside the content, not over it.
    io.DisplaySize = ImVec2(1366.F, 480.F);
    Frame(app);
    Click(app, app.Start().LastHotspots().openProject);
    Frame(app);
    ImGuiWindow const* const column = Part("start-column");
    ImGuiWindow const* const panel = Part("open-path");
    Check(column != nullptr && panel != nullptr && column->ScrollbarY, "the field is there, in a column that scrolls");
    if (column == nullptr || panel == nullptr) return;
    Check(panel->Pos.x + panel->Size.x <= column->InnerRect.Max.x + 0.5F, "the scroll bar covers nothing");
    float const centred = column->ContentRegionRect.GetWidth();
    Check(app.Start().LastHotspots().openPathRight <= panel->WorkRect.Max.x + 0.5F,
        "the Open button is whole: " + std::to_string(app.Start().LastHotspots().openPathRight) + " in " + std::to_string(panel->WorkRect.Max.x));
    io.DisplaySize = ImVec2(WindowWidth, WindowHeight);
    Frame(app);
    Frame(app);
    Check(!column->ScrollbarY && column->ContentRegionRect.GetWidth() == centred, "and shifts nothing when it goes");
    float const before = app.Start().LastHotspots().projectPath.y;
    Check(io.WantTextInput, "the keyboard is in the field");
    TypeAndEnter(app, (root / "nowhere").u8string());
    std::string text;
    Frame(app, &text);
    Check(app.Project() == nullptr && Has(text, "nowhere") && app.Start().LastHotspots().projectPath.y == before,
        "an error is under the field, which does not move: " + std::to_string(before) + " then "
            + std::to_string(app.Start().LastHotspots().projectPath.y) + " " + text);
}

/** @brief Enter creates the project from the Folder field as from the Name field. */
void EnterInTheFolderCreates(fs::path const& root)
{
    studio::StudioApp app(root / "recent-enter.txt", {});
    Frame(app);
    Click(app, app.Start().LastHotspots().fromTemplate);
    Click(app, app.Start().Template().CardCenters()[0]);
    app.Start().Template().Fill("kayak", root / "enter");
    Frame(app);
    Click(app, app.Start().Template().LocationCenter());
    TypeAndEnter(app, "");
    Check(app.Project() != nullptr && fs::exists(root / "enter" / "kayak" / "project.json"), "Enter in Folder creates the project");
}

/** @brief A template comes with its curriculum, to be switched on in the project; one that does not exist writes nothing. */
void TheCurriculumWaitsInTheProject(fs::path const& root)
{
    studio::StudioApp app(root / "recent-curriculum.txt", {});
    fs::path const parent = root / "curriculum";
    bool const created = app.CreateProject(studio::TemplateProject{"staged", parent, "pong"});
    Check(created && app.Project() != nullptr, "the project of a template is created and opened");
    if (!created) return;
    schema::Project const staged = schema::LoadProject(parent / "staged");
    Check(!staged.RunsCommonCurriculum() && !staged.externalCurriculum.empty() && fs::exists(parent / "staged" / staged.externalCurriculum),
        "its curriculum is there and off: the Environment page switches it on");
    studio::StudioApp other(root / "recent-unknown.txt", {});
    Check(!other.CreateProject(studio::TemplateProject{"lost", parent, "no_such_template"}) && !fs::exists(parent / "lost"),
        "an unknown template writes nothing");
    std::string text;
    Frame(other, &text);
    Check(Has(text, "no_such_template"), "and the start screen says why: [" + text + "]");
}

/** @brief A key pressed in one frame and released in the next. */
void Press(studio::StudioApp& app, ImGuiKey key)
{
    ImGui::GetIO().AddKeyEvent(key, true);
    Frame(app);
    ImGui::GetIO().AddKeyEvent(key, false);
    Frame(app);
    Frame(app);
}

/** @brief The tiles are one line of equal cards, whole, whatever the window and with or without the demo. */
void TilesShareALine(fs::path const& root)
{
    ImGuiIO& io = ImGui::GetIO();
    studio::StudioApp app(root / "recent-tiles.txt", {});
    for (ImVec2 const size : {ImVec2(1366.F, 768.F), ImVec2(900.F, 600.F)})
    {
        io.DisplaySize = size;
        for (bool const demo : {true, false})
        {
            app.Start().OfferDemo(demo);
            Frame(app);
            Frame(app);
            Frame(app);
            std::vector<ImVec4> const tiles = app.Start().LastHotspots().tiles;
            std::string const window = std::to_string(static_cast<int>(size.x)) + (demo ? " with the demo" : " without the demo");
            Check(tiles.size() == (demo ? 4U : 3U), window + ": the tiles are there");
            if (tiles.size() < 3) return;
            auto const near = [](float left, float right) { return std::abs(left - right) < 1.F; };
            ImVec4 const& first = tiles.front();
            for (std::size_t index = 0; index < tiles.size(); ++index)
            {
                ImVec4 const& tile = tiles[index];
                std::string const name = window + ", tile " + std::to_string(index);
                Check(near(tile.z - tile.x, first.z - first.x) && near(tile.w - tile.y, first.w - first.y), name + " has the size of the others");
                Check(near(tile.y, first.y) && (index == 0 || tile.x > tiles[index - 1].z), name + " is on their line, beside them");
                Check(tile.x > 0.F && tile.z < size.x && tile.y > 0.F && tile.w < size.y, name + " is whole in the window");
            }
            // A tile is a whole number of pixels wide: less than one is lost for each.
            Check(std::abs(first.x - (size.x - tiles.back().z)) < static_cast<float>(tiles.size()), window + ": the line is in the middle: " + std::to_string(first.x) + " and " + std::to_string(size.x - tiles.back().z));
            Check(ImGui::CalcTextSize("Watch an AI learn").x < first.z - first.x, window + ": the longest name fits in its tile");
            ImGuiWindow const* const column = Part("start-column");
            Check(column != nullptr && !column->ScrollbarY, window + ": nothing to scroll");
        }
    }
    io.DisplaySize = ImVec2(WindowWidth, WindowHeight);
}

/** @brief A row of the guide as it is typed. */
studio::TaskRows::Row Typed(std::string const& name, std::string const& values = {}, double weight = 1.0)
{
    studio::TaskRows::Row row;
    name.copy(row.name.data(), row.name.size() - 1);
    values.copy(row.values.data(), row.values.size() - 1);
    row.weight = weight;
    return row;
}

studio::TaskRows::Row Choice(std::string const& name, int choices)
{
    studio::TaskRows::Row row = Typed(name);
    row.head = schema::ActionHead::Categorical;
    row.choices = choices;
    return row;
}

/** @brief Middle of the entry `index` of the list that is open. */
ImVec2 EntryOfOpenList(int index)
{
    ImGuiWindow const& list = *ImGui::GetCurrentContext()->OpenPopupStack.back().Window;
    float const line = ImGui::GetTextLineHeight() + ImGui::GetStyle().ItemSpacing.y;
    return ImVec2((list.WorkRect.Min.x + list.WorkRect.Max.x) * 0.5F, list.WorkRect.Min.y + ImGui::GetTextLineHeight() * 0.5F + line * static_cast<float>(index));
}

int OpenLists()
{
    return ImGui::GetCurrentContext()->OpenPopupStack.Size;
}

/** @brief The guide from the first name to Create, with the keyboard as a user has it, and the project it writes. */
void TheGuideWritesWhatWasTyped(fs::path const& root)
{
    fs::path const parent = root / "guided";
    fs::create_directories(parent);
    studio::StudioApp app(root / "recent-guided.txt", {}, studio::StudioFolders{parent, {}});
    ImGuiIO& io = ImGui::GetIO();
    std::string text;
    Frame(app);
    Click(app, app.Start().LastHotspots().newProject);
    Frame(app, &text);
    studio::ProjectGuide& guide = app.Start().Guide();
    Check(app.Start().Shown() == Page::Guide && guide.Shown() == Step::Project, "a click on the New project tile opens the guide at its first step");
    std::size_t last = 0;
    for (char const* const step : {"New project", "Project", "Observations", "Rewards", "Actions"})
    {
        std::size_t const place = text.find(step, last);
        Check(place != std::string::npos, std::string("the guide names its steps in order, ") + step + ": [" + text + "]");
        last = place == std::string::npos ? last : place;
    }
    Check(!Has(text, "nput"), "what the agent sees has one name, Observations: [" + text + "]");
    Frame(app);
    Check(io.WantTextInput, "the name is typed first");
    TypeAndEnter(app, "My Ship");
    Frame(app);
    Check(guide.Shown() == Step::Observations, "Enter goes to the observations");

    Type(app, "ship");
    Press(app, ImGuiKey_Tab);
    TypeAndEnter(app, "x, y, angle");
    Frame(app);
    Type(app, "target");
    Press(app, ImGuiKey_Tab);
    Type(app, "x, y");
    Check(guide.Rows(Step::Observations).Rows().size() == 2 && guide.Rows(Step::Observations).Problem().empty(),
        "two observations are typed: " + guide.Rows(Step::Observations).Problem());
    Click(app, FormButtonCenter(FormAnswer::Accept));
    Check(guide.Shown() == Step::Rewards, "Next goes to the rewards");
    Frame(app);
    Type(app, "goal");
    Click(app, guide.Rows(Step::Rewards).AddCenter());
    Frame(app);
    Type(app, "fuel");
    Press(app, ImGuiKey_Tab);
    Type(app, "-0.1");
    Click(app, guide.Rows(Step::Rewards).AddCenter());
    Check(guide.Rows(Step::Rewards).Rows().size() == 3 && guide.Rows(Step::Rewards).Rows()[1].weight == -0.1,
        "the button adds a row each time, and the weight is the one typed");
    Click(app, FormButtonCenter(FormAnswer::Accept));
    Check(guide.Shown() == Step::Actions, "a row left empty is no obstacle: the actions come last");
    Frame(app);
    Type(app, "move");
    Press(app, ImGuiKey_Tab);
    TypeAndEnter(app, "thrust, turn");
    Frame(app);
    Type(app, "fire");

    // The list of the kinds takes Escape for itself; a kind is one click in it.
    ImVec2 const kind = guide.Rows(Step::Actions).KindCenter();
    Click(app, kind);
    Check(OpenLists() == 1, "a click on Kind opens its list");
    Press(app, ImGuiKey_Escape);
    Check(OpenLists() == 0 && app.Start().Shown() == Page::Guide && guide.Shown() == Step::Actions, "Escape closes the list, not the guide");
    Click(app, kind);
    if (OpenLists() == 1) Click(app, EntryOfOpenList(1));
    Check(guide.Rows(Step::Actions).Rows().size() == 2 && guide.Rows(Step::Actions).Rows()[1].head == schema::ActionHead::Bernoulli,
        "a click in the list chooses On or off");
    Frame(app, &text);
    std::size_t const named = text.find("fire");
    Check(named != std::string::npos && text.find("fire", named + 1) != std::string::npos && guide.Project().has_value(),
        "its name is enough: the field of its values shows the name they take: [" + text + "]");

    // Escape leaves the guide, which still holds everything.
    Press(app, ImGuiKey_Escape);
    Check(app.Start().Shown() == Page::Home && fs::is_empty(parent), "Escape goes back to the start and nothing is written");
    Click(app, app.Start().LastHotspots().newProject);
    Check(guide.Shown() == Step::Actions && guide.Project().has_value(), "the guide opens again where it was left, with what was typed");
    Click(app, FormButtonCenter(FormAnswer::Accept));
    Frame(app);

    fs::path const folder = parent / "my_ship";
    Check(app.Project() != nullptr && fs::exists(folder / "project.json"), "Create writes the project and opens it");
    if (app.Project() == nullptr) return;
    editor::TaskDraft const typed{{{"ship", {"x", "y", "angle"}}, {"target", {"x", "y"}}}, {{"goal", 1.0}, {"fuel", -0.1}},
        {{"move", schema::ActionHead::Gaussian, {"thrust", "turn"}, 3}, {"fire", schema::ActionHead::Bernoulli, {"fire"}, 3}}};
    std::string const task = editor::DraftTaskText(typed, "my_ship");
    tools::WriteTaskProject("my_ship", root / "guided-reference", task);
    std::map<std::string, std::string> const files = FilesOf(folder);
    Check(files.at("task.json") == task, "task.json holds what was typed: " + files.at("task.json"));
    Check(files == FilesOf(root / "guided-reference" / "my_ship"), "the files are those of ppokit-new --task, byte for byte");
    Check(Has(files.at("README.md"), "`task.cpp`") && files.count("task.cpp") == 1, "its README says which file to fill in");
    Frame(app, &text);
    Frame(app, &text);
    Check(Has(text, "Not built yet") && Has(text, "How to build it"), "the first page says what to do next: [" + text + "]");
    Check(app.Start().Shown() == Page::Home && guide.Shown() == Step::Project && guide.Place().Name().empty()
            && guide.Rows(Step::Observations).Rows().size() == 1 && guide.Rows(Step::Observations).Rows()[0].name[0] == '\0',
        "the next project starts from nothing");
}

/** @brief What a step says while its rows cannot be used: beside them, on the dimmed button, and the step stays. */
void Refuses(studio::StudioApp& app, Step step, std::vector<studio::TaskRows::Row> const& rows, std::string const& expected)
{
    studio::ProjectGuide& guide = app.Start().Guide();
    guide.Rows(step).Fill(rows);
    bool const last = step == Step::Actions;
    std::string text;
    Frame(app);
    Frame(app, &text);
    Check(guide.Rows(step).Problem() == expected, "expected [" + expected + "], got [" + guide.Rows(step).Problem() + "]");
    if (!rows.empty()) Check(Has(text, expected), "it is said beside the rows: [" + text + "]");
    Click(app, FormButtonCenter(FormAnswer::Accept));
    Check(guide.Shown() == step && app.Project() == nullptr && !guide.Project(), "the button does nothing: " + expected);
    if (!last) Check(!guide.GoTo(static_cast<Step>(static_cast<std::size_t>(step) + 1)), "nor does the next step: " + expected);
}

void EachStepSaysWhatItMisses(fs::path const& root)
{
    fs::path const parent = root / "refused";
    fs::create_directories(parent / "taken");
    std::ofstream(parent / "taken" / "kept.txt") << "a file of the user\n";
    studio::StudioApp app(root / "recent-refused.txt", {}, studio::StudioFolders{parent, {}});
    studio::ProjectGuide& guide = app.Start().Guide();
    app.Start().Show(Page::Guide);
    Frame(app);
    Frame(app);
    Check(guide.Place().Problem() == "Give it a name first." && !guide.GoTo(Step::Observations), "a project has a name first");
    Click(app, FormButtonCenter(FormAnswer::Accept));
    Check(guide.Shown() == Step::Project, "Next stays on the name");
    guide.Place().Fill("taken", parent);
    Check(guide.Place().Problem() == "Choose another name: this one already exists in the folder." && !guide.GoTo(Step::Observations),
        "a folder that holds something is not written in");
    guide.Place().Fill("PPOKit", parent);
    std::string shown;
    Frame(app, &shown);
    Check(guide.Place().Problem() == "Choose another name: ppokit is the name of the library." && !guide.GoTo(Step::Observations)
            && Has(shown, "ppokit is the name of the library"),
        "a project named like the library would not compile, and the field says so: [" + shown + "]");
    guide.Place().Fill("free", {});
    Check(guide.Place().Problem() == "Choose a folder first." && !guide.GoTo(Step::Observations), "a project has a folder");
    guide.Place().Fill("free", parent);
    Check(guide.GoTo(Step::Observations) && !guide.GoTo(Step::Actions), "a step cannot be jumped over");

    Refuses(app, Step::Observations, {}, "Add an observation first.");
    guide.Rows(Step::Observations).Fill({Typed("distance"), Typed("ship", "x, y")});
    Check(guide.Rows(Step::Observations).Problem().empty(), "a name alone is one number: " + guide.Rows(Step::Observations).Problem());
    Refuses(app, Step::Observations, {Typed("", "x")}, "Give it a name.");
    Refuses(app, Step::Observations, {Typed("2nd", "x")}, "2nd: Start the name with a letter.");
    Refuses(app, Step::Observations, {Typed("ship", "x, 2")}, "ship: Start each value with a letter.");
    Refuses(app, Step::Observations, {Typed("ship", "x, x")}, "ship: 'x' is there twice.");
    Refuses(app, Step::Observations, {Typed("ship", "x"), Typed("ship", "y")}, "ship: This name is already used.");
    Refuses(app, Step::Observations, {Typed("ship", "x"), Typed("target", "x"), Typed("radar", "ship_x")}, "ship: 'ship_x' is already used.");
    guide.Rows(Step::Observations).Fill({Typed("ship", "x, y")});
    Check(guide.GoTo(Step::Rewards), "one observation is enough");

    Refuses(app, Step::Rewards, {}, "Add a reward first.");
    Refuses(app, Step::Rewards, {Typed("goal", {}, std::numeric_limits<double>::quiet_NaN())}, "goal: Type a number.");
    Refuses(app, Step::Rewards, {Typed("goal"), Typed("Goal")}, "goal: This name is already used.");
    Refuses(app, Step::Rewards, {Typed("goal"), Typed("", {}, -5.0)}, "Give it a name.");
    guide.Rows(Step::Rewards).Fill({Typed("goal")});
    Check(guide.GoTo(Step::Actions), "one reward is enough");

    Refuses(app, Step::Actions, {}, "Add an action first.");
    guide.Rows(Step::Actions).Fill({Typed("move")});
    std::optional<studio::GuidedProject> const single = guide.Project();
    Check(single && Has(single->task, "\"names\": [\"move\"]"), "an action without values sets one amount, which has its name");
    Refuses(app, Step::Actions, {Choice("gear", 1)}, "gear: Between 2 and 1000 choices.");
    Refuses(app, Step::Actions, {Choice("gear", 3), Choice("", 3)}, "Give it a name.");
    guide.Rows(Step::Actions).Fill({Choice("gear", 3)});
    Check(guide.Project().has_value(), "one action completes the project");
    Check(!fs::exists(parent / "free"), "nothing was written on the way");
}

/** @brief The guide keeps its place from step to step, and when something went wrong. */
void StepsKeepTheirPlace(fs::path const& root)
{
    ImGuiIO& io = ImGui::GetIO();
    studio::StudioApp app(root / "recent-steps.txt", {}, studio::StudioFolders{root / "steps", {}});
    studio::ProjectGuide& guide = app.Start().Guide();
    app.Start().Show(Page::Guide);
    guide.Place().Fill("steady", root / "steps");
    guide.Rows(Step::Observations).Fill({Typed("ship", "x, y")});
    guide.Rows(Step::Rewards).Fill({Typed("goal"), Typed("fuel"), Typed("time"), Typed("crash")});
    guide.Rows(Step::Actions).Fill({Typed("move", "x")});
    for (ImVec2 const size : {ImVec2(1366.F, 768.F), ImVec2(900.F, 600.F)})
    {
        io.DisplaySize = size;
        guide.GoTo(Step::Project);
        for (int frame = 0; frame < 3; ++frame) Frame(app);
        float const line = FormButtonCenter(FormAnswer::Cancel).y;
        for (Step const step : {Step::Observations, Step::Rewards, Step::Actions})
        {
            Check(guide.GoTo(step), "a complete step is one click away");
            for (int frame = 0; frame < 3; ++frame) Frame(app);
            Check(std::abs(FormButtonCenter(FormAnswer::Cancel).y - line) < 1.F, "the buttons stay where they are at step "
                + std::to_string(static_cast<int>(step)) + ": " + std::to_string(line) + " then " + std::to_string(FormButtonCenter(FormAnswer::Cancel).y));
        }
    }
    io.DisplaySize = ImVec2(WindowWidth, WindowHeight);
    for (int frame = 0; frame < 3; ++frame) Frame(app);

    // Said under the form, which does not move.
    float const before = FormButtonCenter(FormAnswer::Accept).y;
    app.Start().ShowError("The disk is full.");
    std::string text;
    Frame(app, &text);
    Frame(app, &text);
    Check(Has(text, "The disk is full.") && std::abs(FormButtonCenter(FormAnswer::Accept).y - before) < 1.F, "a failure is shown and moves nothing: [" + text + "]");
}

/** @brief The name typed is taken while the guide waits: it opens on the step that says so, and Create says it too. */
void ANameTakenMeanwhileIsSaid(fs::path const& root)
{
    fs::path const parent = root / "meanwhile";
    fs::create_directories(parent);
    std::string const taken = "Choose another name: this one already exists in the folder.";
    studio::StudioApp app(root / "recent-meanwhile.txt", {}, studio::StudioFolders{parent, {}});
    studio::ProjectGuide& guide = app.Start().Guide();
    app.Start().Show(Page::Guide);
    guide.Place().Fill("lander", parent);
    guide.Rows(Step::Observations).Fill({Typed("ship", "x")});
    guide.Rows(Step::Rewards).Fill({Typed("goal")});
    guide.Rows(Step::Actions).Fill({Typed("move", "x")});
    Check(guide.GoTo(Step::Actions), "the project is described");
    for (int frame = 0; frame < 3; ++frame) Frame(app);
    tools::WriteNewProject("lander", parent, false);

    ImVec2 const create = FormButtonCenter(FormAnswer::Accept);
    ImGui::GetIO().AddMousePosEvent(create.x, create.y);
    std::string text;
    for (int frame = 0; frame < 60; ++frame) Frame(app);
    Frame(app, &text);
    Check(Has(text, taken), "Create says what it waits for: [" + text + "]");
    Click(app, create);
    Check(app.Project() == nullptr && guide.Shown() == Step::Actions, "and is dimmed");

    app.Start().Show(Page::Home);
    Frame(app);
    app.Start().Show(Page::Guide);
    Frame(app);
    Check(guide.Shown() == Step::Project, "the guide opens on the step to change");
    guide.Place().Fill("lander_2", parent);
    Check(guide.GoTo(Step::Actions) && guide.Rows(Step::Actions).Rows().size() == 1, "the rest is kept");
    app.Start().Show(Page::Home);
    app.Start().Show(Page::Guide);
    Check(guide.Shown() == Step::Actions, "a guide that misses nothing opens where it was left");
}

/** @brief A step that is filled in is found as it was left; one more row is there when it is asked for. */
void AFilledStepIsFoundAsItWas(fs::path const& root)
{
    studio::StudioApp app(root / "recent-back.txt", {}, studio::StudioFolders{root / "back", {}});
    studio::ProjectGuide& guide = app.Start().Guide();
    studio::TaskRows const& observations = guide.Rows(Step::Observations);
    app.Start().Show(Page::Guide);
    guide.Place().Fill("steady", root / "back");
    guide.Rows(Step::Observations).Fill({Typed("ship", "x, y")});
    guide.Rows(Step::Rewards).Fill({Typed("goal"), Typed("fuel")});
    Check(guide.GoTo(Step::Rewards), "the steps are filled in");
    Frame(app);
    Frame(app);
    Click(app, FormButtonCenter(FormAnswer::Other));
    Frame(app);
    Check(guide.Shown() == Step::Observations && observations.Rows().size() == 1 && guide.Rows(Step::Rewards).Rows().size() == 2,
        "Back shows the rows as they were: " + std::to_string(observations.Rows().size()));
    Click(app, observations.AddCenter());
    for (int frame = 0; frame < 3; ++frame) Frame(app);
    Check(observations.Rows().size() == 2 && ImGui::GetIO().WantTextInput, "the button adds a row, ready to be typed in");
    Click(app, observations.AddCenter());
    Frame(app);
    Check(observations.Rows().size() == 2, "while it is empty there is no need for another");
}

/** @brief Enter goes on from every field: from a name to the values it still misses, then to one more row. */
void EnterGoesOn(fs::path const& root)
{
    studio::StudioApp app(root / "recent-enter-rows.txt", {}, studio::StudioFolders{root / "rows", {}});
    studio::ProjectGuide& guide = app.Start().Guide();
    app.Start().Show(Page::Guide);
    guide.Place().Fill("quick", root / "rows");
    auto const enter = [&app](std::string const& text) {
        TypeAndEnter(app, text);
        Frame(app);
    };
    auto const names = [&guide](Step step) {
        std::string typed;
        for (studio::TaskRows::Row const& row : guide.Rows(step).Rows()) typed += std::string(row.name.data()) + "=" + row.values.data() + ";";
        return typed;
    };
    guide.GoTo(Step::Observations);
    for (int frame = 0; frame < 3; ++frame) Frame(app);
    for (char const* const text : {"ship", "x, y", "target", "x"}) enter(text);
    Check(names(Step::Observations) == "ship=x, y;target=x;=;", "the observations are typed with Enter alone: " + names(Step::Observations));
    guide.GoTo(Step::Rewards);
    for (int frame = 0; frame < 3; ++frame) Frame(app);
    enter("goal");
    Type(app, "fuel");
    Press(app, ImGuiKey_Tab);
    enter("-2");
    enter("time");
    Check(names(Step::Rewards) == "goal=;fuel=;time=;=;" && guide.Rows(Step::Rewards).Rows()[1].weight == -2.0,
        "so are the rewards, from the name or from the weight: " + names(Step::Rewards));
    enter("");
    Check(guide.Rows(Step::Rewards).Rows().size() == 4, "Enter in a row that waits adds none");
    guide.GoTo(Step::Actions);
    for (int frame = 0; frame < 3; ++frame) Frame(app);
    for (char const* const text : {"move", "thrust", "look", "turn"}) enter(text);
    Check(names(Step::Actions) == "move=thrust;look=turn;=;", "and the actions: " + names(Step::Actions));
}

/** @brief The kind of an action says what its row needs: a choice has a number of options, the others name what they set. */
void TheKindSaysWhatTheRowNeeds(fs::path const& root)
{
    studio::StudioApp app(root / "recent-kind.txt", {}, studio::StudioFolders{root / "kind", {}});
    studio::ProjectGuide& guide = app.Start().Guide();
    studio::TaskRows const& actions = guide.Rows(Step::Actions);
    app.Start().Show(Page::Guide);
    guide.Place().Fill("chooser", root / "kind");
    guide.Rows(Step::Observations).Fill({Typed("ship", "x")});
    guide.Rows(Step::Rewards).Fill({Typed("goal")});
    guide.GoTo(Step::Actions);
    for (int frame = 0; frame < 3; ++frame) Frame(app);
    Type(app, "gear");
    auto const choose = [&app, &actions](int kind) {
        Click(app, actions.KindCenter());
        if (OpenLists() == 1) Click(app, EntryOfOpenList(kind));
        Frame(app);
    };
    choose(2);
    Check(actions.Rows()[0].head == schema::ActionHead::Categorical && actions.Problem().empty() && guide.Project().has_value(),
        "a choice only needs its name: " + actions.Problem());
    // The number of options is just after the kind, in a field that shows all the digits of the largest one.
    ImVec2 const number(actions.KindCenter().x + ImGui::GetFontSize() * 5.4F, actions.KindCenter().y);
    Click(app, ImVec2(number.x + ImGui::CalcTextSize("000").x, number.y));
    Check(actions.Rows()[0].choices == 3, "the buttons that change the number are not over its digits: " + std::to_string(actions.Rows()[0].choices));
    Click(app, number);
    Press(app, ImGuiKey_Backspace);
    Press(app, ImGuiKey_Delete);
    Type(app, "1");
    Check(actions.Rows()[0].choices == 1 && actions.Problem() == "gear: Between 2 and 1000 choices.",
        "a choice has several options: " + std::to_string(actions.Rows()[0].choices) + " " + actions.Problem());
    choose(1);
    Check(actions.Rows()[0].head == schema::ActionHead::Bernoulli && actions.Problem().empty() && guide.Project().has_value(),
        "On or off only needs its name too: " + actions.Problem());
}

int Run()
{
    ImGui::CreateContext();
    ImPlot::CreateContext();
    ImNodes::CreateContext();
    studio::ApplyStudioTheme();
    ImGuiIO& io = ImGui::GetIO();
    io.DisplaySize = ImVec2(WindowWidth, WindowHeight);
    io.DeltaTime = 1.F / 60.F;
    io.IniFilename = nullptr;
    unsigned char* pixels = nullptr;
    int width = 0;
    int height = 0;
    io.Fonts->GetTexDataAsRGBA32(&pixels, &width, &height);

    fs::path const root = fs::temp_directory_path() / "ppokit_start_view_tests";
    std::error_code removed;
    fs::remove_all(root, removed);
    fs::create_directories(root);
    {
        studio::StudioApp app(root / "recent.txt", {});
        FormOffersTheTemplates(app);
        CreateIsAlwaysVisible(app, "From a template");
        ClickSelectsACard(app);
        app.Start().Show(Page::Guide);
        CreateIsAlwaysVisible(app, "New project");
    }
    TilesShareALine(root);
    TheGuideWritesWhatWasTyped(root);
    EachStepSaysWhatItMisses(root);
    StepsKeepTheirPlace(root);
    ANameTakenMeanwhileIsSaid(root);
    AFilledStepIsFoundAsItWas(root);
    EnterGoesOn(root);
    TheKindSaysWhatTheRowNeeds(root);
    for (tools::ProjectTemplate const& known : tools::ProjectTemplates())
    {
        CreateWritesTheTemplate(root, known.name);
    }
    NameIsShownAndChecked(root);
    TildeIsTheHomeFolder(root);
    OpenByItsPath(root);
    EnterInTheFolderCreates(root);
    TheCurriculumWaitsInTheProject(root);
    fs::remove_all(root, removed);

    ImNodes::DestroyContext();
    ImPlot::DestroyContext();
    ImGui::DestroyContext();
    return failures;
}

} // namespace

int main()
{
    try
    {
        int const failed = Run();
        if (failed != 0)
        {
            std::cerr << failed << " start view check(s) failed\n";
            return 1;
        }
    }
    catch (std::exception const& error)
    {
        std::cerr << "FAILED: unexpected exception: " << error.what() << '\n';
        return 1;
    }
    std::cout << "start view checks passed\n";
    return 0;
}
