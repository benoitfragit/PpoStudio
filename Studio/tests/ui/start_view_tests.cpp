// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file studio/tests/start_view_tests.cpp
 * @brief The "New project" form of the start screen, run headless: it offers the templates
 *        of ppokit-new as cards, a click on a card selects it, and Create writes, through the
 *        studio, exactly the files tools::WriteNewProject writes for that template.
 */
#include "file_dialogs.hpp"
#include "studio_app.hpp"
#include "studio_theme.hpp"

#include "ppokit/schema/project.hpp"
#include "ppokit/tools/scaffold.hpp"

#include <imgui.h>
#include <imgui_internal.h>
#include <imnodes.h>
#include <implot.h>

#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;
using namespace ppokit;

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
    Check(!app.Start().Creating() && app.Start().LastHotspots().cards.empty(),
        "the start screen opens without the New project form");
    Click(app, app.Start().LastHotspots().newProject);
    Check(app.Start().Creating(), "a click on the New project tile opens the form");
    Frame(app, &text);
    std::vector<tools::ProjectTemplate> const& templates = tools::ProjectTemplates();
    Check(app.Start().LastHotspots().cards.size() == templates.size() && templates.size() == 4,
        "the form draws one card per template of ppokit-new");
    Check(app.Start().ChosenTemplate() == tools::DefaultProjectTemplate,
        "the default template of ppokit-new is selected until a card is chosen");
    bool inside = true;
    for (ImVec2 const& card : app.Start().LastHotspots().cards)
    {
        inside = inside && card.x > 0.F && card.x < WindowWidth && card.y > 0.F && card.y < WindowHeight;
    }
    Check(inside, "every card is drawn inside the window");
}

/** @brief The form and its Create button are inside a small window, and Create stays there when it is smaller still. */
void CreateIsAlwaysVisible(studio::StudioApp& app)
{
    ImGuiIO& io = ImGui::GetIO();
    // 1366 x 768 at 100 % and at 150 % (as seen by a font of the usual size), then a window made very low.
    for (ImVec2 const size : {ImVec2(1366.F, 768.F), ImVec2(911.F, 512.F), ImVec2(640.F, 240.F)})
    {
        io.DisplaySize = size;
        Frame(app);
        Frame(app);
        Frame(app);
        ImVec2 const create = app.Start().LastHotspots().create;
        float const half = ImGui::GetFrameHeight() * 0.5F;
        Check(create.x > 0.F && create.x < size.x && create.y - half > 0.F && create.y + half < size.y,
            "Create is inside a window of " + std::to_string(static_cast<int>(size.x)) + " x "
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
        Click(app, app.Start().LastHotspots().cards[index]);
        Check(app.Start().ChosenTemplate() == templates[index].name,
            "a click on the card '" + templates[index].title + "' selects the template " + templates[index].name);
    }
    Check(!app.Start().ChooseTemplate("no_such_template") && app.Start().ChosenTemplate() == templates[0].name,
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
    Click(app, app.Start().LastHotspots().newProject);
    Check(!app.Start().RequestCreate(), templateName + ": Create asks nothing while the form has no name");
    std::size_t const index =
        static_cast<std::size_t>(tools::FindProjectTemplate(templateName) - tools::ProjectTemplates().data());
    Click(app, app.Start().LastHotspots().cards[index]);
    app.Start().FillCreateForm(name, parent);
    Frame(app);
    Click(app, app.Start().LastHotspots().create);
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
    Check(!app.Start().Creating(), templateName + ": the form is closed once the project is created");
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
    Click(app, app.Start().LastHotspots().newProject);
    // The form opens with its Name field being edited: a card takes the keyboard from it, as before a paste.
    Click(app, app.Start().LastHotspots().cards[0]);
    std::string text;

    app.Start().FillCreateForm("My Game", parent);
    Frame(app, &text);
    Check(Has(text, "my_game already exists in this folder"),
        "a name that is taken is said beside the field while it is typed: [" + text + "]");
    Click(app, app.Start().LastHotspots().create);
    Check(!app.Start().RequestCreate(), "Create asks nothing for a folder that already exists");
    Frame(app, &text);
    Check(app.Start().Creating() && app.Project() == nullptr && Has(text, "my_game already exists in this folder")
            && FilesOf(parent / "my_game") == kept,
        "the form stays open with the reason, and the folder is left as it was: [" + text + "]");
    // The dimmed button says what to change.
    ImGui::GetIO().AddMousePosEvent(app.Start().LastHotspots().create.x, app.Start().LastHotspots().create.y);
    bool told = false;
    for (int frame = 0; frame < 60 && !told; ++frame)
    {
        Frame(app, &text);
        told = Has(text, "Choose another name: this one already exists in the folder.");
    }
    ImGui::GetIO().AddMousePosEvent(-1.F, -1.F);
    Check(told, "hovering Create says to choose another name: [" + text + "]");

    // Nothing usable in what was typed: the rule, in a few words.
    app.Start().FillCreateForm("123", parent);
    Frame(app, &text);
    Check(Has(text, "a-z, 0-9 and _ only, a letter first") && !app.Start().RequestCreate(),
        "a name without a letter gets the rule: [" + text + "]");
    // A name that is already one says nothing more.
    app.Start().FillCreateForm("my_game_2", parent);
    Frame(app, &text);
    Check(!Has(text, "will be named") && !Has(text, "already exists"), "a name written as a folder needs no remark: [" + text + "]");

    app.Start().FillCreateForm("My Game 2", parent);
    Frame(app, &text);
    Check(Has(text, "will be named my_game_2"), "the form shows the name the project will have: [" + text + "]");
    Click(app, app.Start().LastHotspots().create);
    Frame(app);
    Check(fs::exists(parent / "my_game_2" / "project.json") && !fs::exists(parent / "My Game 2")
            && NamesLibrariesOf(parent / "my_game_2", "my_game_2"),
        "Create writes the project under the name that was shown");
    Check(app.Project() != nullptr && !app.Start().Creating(), "and the form closes once the project is open");
}

/** @brief Types `text` in the field that has the keyboard, then Enter. */
void TypeAndEnter(studio::StudioApp& app, std::string const& text)
{
    ImGuiIO& io = ImGui::GetIO();
    io.AddInputCharactersUTF8(text.c_str());
    Frame(app);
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
        app.Start().OpenCreateForm();
        app.Start().FillCreateForm("kart", "~/games");
        Frame(app);
        Frame(app);
        Click(app, app.Start().LastHotspots().create);
        Frame(app);
        Check(fs::exists(home / "games" / "kart" / "project.json") && fs::is_empty(elsewhere),
            "Create writes in the home folder the project whose folder is typed ~/games");
        // The folder is taken now: the form says it for the typed path too.
        studio::StudioApp again(root / "recent-home.txt", {});
        again.Start().OpenCreateForm();
        again.Start().FillCreateForm("kart", "~/games");
        Check(!again.Start().RequestCreate(), "a project that exists in the home folder is not created again");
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
    Click(app, app.Start().LastHotspots().newProject);
    Click(app, app.Start().LastHotspots().cards[0]);
    app.Start().FillCreateForm("kayak", root / "enter");
    Frame(app);
    Click(app, app.Start().LastHotspots().location);
    TypeAndEnter(app, "");
    Check(app.Project() != nullptr && fs::exists(root / "enter" / "kayak" / "project.json"), "Enter in Folder creates the project");
}

/** @brief The curriculum box of the form reaches the generator. */
void CurriculumIsPassedOn(fs::path const& root)
{
    studio::StudioApp app(root / "recent-curriculum.txt", {});
    Check(app.CreateProject("staged", root / "curriculum", true, "pong")
            && schema::LoadProject(root / "curriculum" / "staged").RunsCommonCurriculum(),
        "a template created with its curriculum switched on trains with it");
    studio::StudioApp other(root / "recent-unknown.txt", {});
    Check(!other.CreateProject("lost", root / "curriculum", false, "no_such_template")
            && !fs::exists(root / "curriculum" / "lost"),
        "an unknown template writes nothing and the start screen says why");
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
        CreateIsAlwaysVisible(app);
        ClickSelectsACard(app);
    }
    for (tools::ProjectTemplate const& known : tools::ProjectTemplates())
    {
        CreateWritesTheTemplate(root, known.name);
    }
    NameIsShownAndChecked(root);
    TildeIsTheHomeFolder(root);
    OpenByItsPath(root);
    EnterInTheFolderCreates(root);
    CurriculumIsPassedOn(root);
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
