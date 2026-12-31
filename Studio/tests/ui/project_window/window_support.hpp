// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief What the test programs of the project window share: frames without a screen, clicks, short copies of a project.
 */
#pragma once

#include "studio_app.hpp"
#include "form_panel.hpp"
#include "launch_settings.hpp"
#include "studio_theme.hpp"
#include "task_header.hpp"
#include "view_layout.hpp"
#include "ppokit/artifacts/artifact.hpp"
#include "ppokit/editor/recent_projects.hpp"
#include "ppokit/editor/tune_document.hpp"
#include "ppokit/live/datagram.hpp"
#include "ppokit/runtime/curriculum.hpp"
#include "ppokit/runtime/run_log.hpp"
#include "ppokit/runtime/writer_lock.hpp"
#include "ppokit/schema/project.hpp"
#include "ppokit/tools/scaffold.hpp"
#include <imgui.h>
#include <imgui_internal.h>
#include <imnodes.h>
#include <implot.h>
#include <nlohmann/json.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <functional>
#include <initializer_list>
#include <map>
#include <set>
#include <sstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace window_tests {

using namespace ppokit;

/** @brief Checks that failed so far. */
inline int failures = 0;

/** @brief A JSON file, its keys in the order of the file. */
inline nlohmann::ordered_json ReadOrderedJson(std::filesystem::path const& path)
{
    std::ifstream stream(path);
    return nlohmann::ordered_json::parse(stream);
}

inline void WriteOrderedJson(std::filesystem::path const& path, nlohmann::ordered_json const& json)
{
    std::ofstream(path) << json.dump(2) << '\n';
}

inline void Check(bool condition, std::string const& description)
{
    if (!condition)
    {
        std::cerr << "FAILED: " << description << '\n';
        ++failures;
    }
}

template<typename View>
inline void Frame(View& view, std::string* renderedText = nullptr)
{
    ImGui::NewFrame();
    ImGui::SetNextWindowPos(ImVec2(0.F, 0.F));
    ImGui::SetNextWindowSize(ImGui::GetIO().DisplaySize);
    ImGui::Begin("studio", nullptr, ImGuiWindowFlags_NoDecoration);
    if (renderedText) ImGui::LogToBuffer(2);
    view.Draw();
    if (renderedText)
    {
        *renderedText = ImGui::GetCurrentContext()->LogBuffer.c_str();
        // ImGui ends its lines as the system does: the checks read them the same everywhere.
        renderedText->erase(std::remove(renderedText->begin(), renderedText->end(), '\r'), renderedText->end());
        ImGui::LogFinish();
    }
    ImGui::End();
    ImGui::Render();
}

/** @brief A left click at `point`: press in one frame, release in the next. */
template<typename View>
inline void Click(View& view, ImVec2 point)
{
    ImGuiIO& io = ImGui::GetIO();
    io.AddMousePosEvent(point.x, point.y);
    Frame(view);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    Frame(view);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    Frame(view);
    io.AddMousePosEvent(-1.F, -1.F);
    Frame(view);
}

inline bool ConsoleHas(studio::ProjectWindow const& window, std::string const& part)
{
    for (std::string const& line : window.ConsoleLines())
    {
        if (line.find(part) != std::string::npos)
        {
            return true;
        }
    }
    return false;
}

/** @brief Joins the process console for an actionable integration-test failure. */
inline std::string ConsoleText(studio::ProjectWindow const& window)
{
    std::string text;
    for (std::string const& line : window.ConsoleLines())
    {
        if (!text.empty()) text += '\n';
        text += line;
    }
    return text;
}

/** @brief Returns the common runner used by Studio integration tests. */
inline std::filesystem::path RunnerProgram()
{
    char const* const overrideProgram = std::getenv("PPOKIT_STUDIO_TEST_RUNNER");
    return overrideProgram != nullptr && overrideProgram[0] != '\0'
        ? std::filesystem::path(overrideProgram)
        : std::filesystem::path(PPOKIT_RUN_PROGRAM);
}

/** @brief Draws frames until the program ends (at most 60 s). */
inline void WaitForProgram(studio::ProjectWindow& window)
{
    for (int frame = 0; frame < 6000 && window.Running(); ++frame)
    {
        Frame(window);
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    Frame(window);
}

/** @brief A copy of the reach project whose commands are short (3 updates, 2 episodes). */
inline std::filesystem::path CopyReach(std::filesystem::path const& into)
{
    std::filesystem::path const source = PPOKIT_REACH_PROJECT;
    std::filesystem::create_directories(into / "eval");
    for (char const* file : {"task.json", "network.json", "training.json", "curriculum.json", "eval/smoke.json"})
    {
        std::filesystem::copy_file(source / file, into / file, std::filesystem::copy_options::overwrite_existing);
    }
    schema::Project project;
    project.root = into;
    project.name = "reach";
    project.controlProtocol = "udp/1";
    project.program.executable = "ppokit-run";
    project.program.train = schema::ProjectCommandLine{{}, {"train", "--project", "{project}", "--updates", "3"}};
    project.program.evaluate = schema::ProjectCommandLine{{}, {"eval", "--project", "{project}"}};
    project.program.inference = schema::ProjectCommandLine{{}, {"play", "--project", "{project}", "--episodes", "2"}};
    project.environmentLibrary = PPOKIT_REACH_ENVIRONMENT;
    project.networkLibrary = PPOKIT_REACH_NETWORK;
    project.externalCurriculum = "curriculum.json";
    schema::SaveProject(project);
    return into;
}

/** @brief Headless host exposing the launch button's position for interaction tests. */
struct LaunchSettingsHost
{
    studio::LaunchSettings settings;
    schema::Project project;
    ImVec2 buttonCenter{};
    /** @brief False for a project with its own program: only the stop timeout is offered. */
    bool runnerOptions = true;
    /** @brief Where the button is drawn, from the left of the window. */
    float left = 0.F;

    void Draw()
    {
        if (left > 0.F) ImGui::SetCursorPosX(left);
        ImVec2 const topLeft = ImGui::GetCursorScreenPos();
        buttonCenter = ImVec2(topLeft.x + studio::LaunchSettings::OpenerWidth() * 0.5F, topLeft.y + ImGui::GetFrameHeight() * 0.5F);
        settings.Draw(project, {}, runnerOptions);
    }

    /** @brief The panel of the settings, or null when it is closed. */
    static ImGuiWindow const* Popup()
    {
        ImGuiWindow const* popup = nullptr;
        for (ImGuiWindow const* window : ImGui::GetCurrentContext()->Windows)
        {
            if (window->Active && !window->Hidden && (window->Flags & ImGuiWindowFlags_Popup) != 0) popup = window;
        }
        return popup;
    }

    /** @brief The scope of the items of one of its lists ("launch", "advanced"), for FindItem. */
    static ImGuiID Rows(char const* list)
    {
        ImGuiWindow const* const popup = Popup();
        for (ImGuiWindow const* window : ImGui::GetCurrentContext()->Windows)
            if (popup != nullptr && window->Active && window->ParentWindow == popup) return ImHashStr(list, 0, window->ID);
        return 0;
    }
};

/** @brief The text of the frame drawn with the pointer on the menu entry of `section`: its tooltip included. */
inline std::string HoverMenuEntry(studio::ProjectWindow& window, studio::ProjectWindow::Section section)
{
    ImGuiIO& io = ImGui::GetIO();
    ImVec2 const center = window.NavigationEntryCenter(section);
    io.AddMousePosEvent(center.x, center.y);
    // A tooltip that just opened is sized in its second frame.
    Frame(window);
    Frame(window);
    std::string text;
    Frame(window, &text);
    io.AddMousePosEvent(-1.F, -1.F);
    Frame(window);
    Frame(window);
    return text;
}

/** @brief How many times `part` occurs in `text`. */
inline std::size_t Occurrences(std::string const& text, std::string const& part)
{
    std::size_t count = 0;
    for (std::size_t found = text.find(part); found != std::string::npos; found = text.find(part, found + part.size()))
    {
        ++count;
    }
    return count;
}

/** @brief The whole text of a file. */
inline std::string ReadText(std::filesystem::path const& path)
{
    std::ifstream file(path, std::ios::binary);
    std::stringstream text;
    text << file.rdbuf();
    return text.str();
}

/** @brief One frame of the whole application in a full-screen window; returns its text, popups included. */
inline std::string AppFrame(studio::StudioApp& app)
{
    ImGui::NewFrame();
    ImGui::SetNextWindowPos(ImVec2(0.F, 0.F));
    ImGui::SetNextWindowSize(ImGui::GetIO().DisplaySize);
    ImGui::Begin("studio", nullptr, ImGuiWindowFlags_NoDecoration);
    ImGui::LogToBuffer(4);
    app.Draw();
    std::string const text = ImGui::GetCurrentContext()->LogBuffer.c_str();
    ImGui::LogFinish();
    ImGui::End();
    ImGui::Render();
    return text;
}

/** @brief A left click at `point` of the application. */
inline void AppClick(studio::StudioApp& app, ImVec2 point)
{
    ImGuiIO& io = ImGui::GetIO();
    io.AddMousePosEvent(point.x, point.y);
    AppFrame(app);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    AppFrame(app);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    AppFrame(app);
    io.AddMousePosEvent(-1.F, -1.F);
    AppFrame(app);
}

/** @brief What the frame shows after the menu: the view of the section. */
inline std::string ViewText(std::string const& frame)
{
    // The entries of the menu are drawn, not logged: the separator of the top bar comes just before the view.
    std::size_t const caption = frame.find("\n---");
    Check(caption != std::string::npos, "the frame has a top bar and a view: " + frame);
    if (caption == std::string::npos)
    {
        return {};
    }
    std::size_t const lineEnd = frame.find('\n', caption + 1);
    return lineEnd == std::string::npos ? std::string() : frame.substr(lineEnd + 1);
}

/** @brief A point inside an item identified by its label and window, or a negative one if absent. */
template<typename View>
inline ImVec2 FindItem(View& view, char const* label, ImGuiID scope = 0)
{
    ImGuiContext const& context = *ImGui::GetCurrentContext();
    ImGuiIO& io = ImGui::GetIO();
    ImVec2 found(-1.F, -1.F);
    for (float y = 3.F; y < io.DisplaySize.y && found.x < 0.F; y += 6.F)
    {
        for (float x = 5.F; x < io.DisplaySize.x && found.x < 0.F; x += 14.F)
        {
            io.AddMousePosEvent(x, y);
            Frame(view);
            for (ImGuiWindow const* window : context.Windows)
            {
                if (context.HoveredId != 0 && context.HoveredId == ImHashStr(label, 0, scope ? scope : window->ID))
                {
                    found = ImVec2(x, y);
                }
            }
        }
    }
    io.AddMousePosEvent(-1.F, -1.F);
    Frame(view);
    return found;
}

/** @brief The text of the frame drawn with the pointer at rest on `point`: its tooltip, which waits a little, comes with it. */
template<typename View>
std::string TooltipAt(View& view, ImVec2 point)
{
    constexpr int PatientFrames = 40;
    ImGui::GetIO().AddMousePosEvent(point.x, point.y);
    for (int frame = 0; frame < PatientFrames; ++frame) Frame(view);
    std::string text;
    Frame(view, &text);
    ImGui::GetIO().AddMousePosEvent(-1.F, -1.F);
    Frame(view);
    return text;
}

/** @brief A point inside the first item whose tooltip says `help`, or a negative one if there is none. */
template<typename View>
ImVec2 FindByTooltip(View& view, std::string const& help)
{
    ImGuiIO& io = ImGui::GetIO();
    std::set<ImGuiID> tried{0};
    for (float y = 3.F; y < io.DisplaySize.y; y += 6.F)
    {
        for (float x = 5.F; x < io.DisplaySize.x; x += 14.F)
        {
            io.AddMousePosEvent(x, y);
            Frame(view);
            ImVec2 const point(x, y);
            if (tried.insert(ImGui::GetCurrentContext()->HoveredId).second && TooltipAt(view, point).find(help) != std::string::npos) return point;
        }
    }
    io.AddMousePosEvent(-1.F, -1.F);
    Frame(view);
    return ImVec2(-1.F, -1.F);
}

/**
 * @brief Opens, as the mouse does, a fold of the page.
 * @param above Identifiers of what holds it, outermost first.
 */
template<typename View>
inline void OpenFold(View& view, std::vector<std::string> const& above, std::string const& label)
{
    ImGuiIO& io = ImGui::GetIO();
    for (float y = 3.F; y < io.DisplaySize.y; y += 8.F)
    {
        for (float x = 5.F; x < io.DisplaySize.x; x += 40.F)
        {
            io.AddMousePosEvent(x, y);
            Frame(view);
            ImGuiWindow const* const window = ImGui::GetCurrentContext()->HoveredWindow;
            if (window == nullptr || ImGui::GetCurrentContext()->HoveredId == 0) continue;
            ImGuiID scope = window->ID;
            for (std::string const& group : above) scope = ImHashStr(group.c_str(), 0, scope);
            if (ImGui::GetCurrentContext()->HoveredId != ImHashStr(label.c_str(), 0, ImHashStr("fold", 0, scope))) continue;
            Click(view, ImVec2(x, y));
            return;
        }
    }
    io.AddMousePosEvent(-1.F, -1.F);
    Frame(view);
    Check(false, "the page has the fold " + label);
}

/**
 * @brief Opens, as the mouse does, a group folded in the form of a settings file.
 * @param above JSON pointers of the groups that hold it, outermost first.
 * @param path JSON pointer of the group to open.
 */
template<typename View>
inline void OpenGroup(View& view, std::vector<std::string> const& above, std::string const& path)
{
    OpenFold(view, above, "###" + path);
}

/** @brief Where an item of the tables of the page is, by its label and by the entry of its row; negative without one. */
inline ImVec2 FindInTables(studio::ProjectWindow& window, char const* label, char const* entry = nullptr)
{
    ImGuiContext& context = *ImGui::GetCurrentContext();
    ImGuiIO& io = ImGui::GetIO();
    for (int index = 0; index < context.Tables.GetMapSize(); ++index)
    {
        ImGuiTable const* const table = context.Tables.TryGetMapData(index);
        if (table == nullptr || table->LastFrameActive != context.FrameCount) continue;
        ImRect const area = table->OuterRect;
        ImGuiID const wanted = ImHashStr(label, 0, entry ? ImHashStr(entry, 0, table->ID) : table->ID);
        for (float y = area.Min.y + 3.F; y < std::min(area.Max.y, io.DisplaySize.y); y += 6.F)
        {
            for (float x = area.Min.x + 3.F; x < area.Max.x; x += 10.F)
            {
                io.AddMousePosEvent(x, y);
                Frame(window);
                if (context.HoveredId == wanted) return ImVec2(x, y);
            }
        }
    }
    io.AddMousePosEvent(-1.F, -1.F);
    Frame(window);
    return ImVec2(-1.F, -1.F);
}

/** @brief Whether the parts stand in `text` in that order. */
inline bool InOrder(std::string const& text, std::vector<std::string> const& parts)
{
    std::size_t from = 0;
    for (std::string const& part : parts)
    {
        from = text.find(part, from);
        if (from == std::string::npos)
        {
            return false;
        }
        from += part.size();
    }
    return true;
}

/** @brief The text of the curriculum page of a project, read again from its files. */
inline std::string CurriculumPage(std::filesystem::path const& folder)
{
    studio::ProjectWindow window(folder, {RunnerProgram()});
    window.Show(studio::ProjectWindow::Section::Curriculum);
    Frame(window);
    std::string rendered;
    Frame(window, &rendered);
    return rendered;
}

/** @brief Opens a part of the task by its tab, as the mouse does. @return The text of its page. */
inline std::string TaskTab(studio::ProjectWindow& window, std::string const& name)
{
    using Section = studio::ProjectWindow::Section;
    std::map<std::string, Section> const parts{{"Observations", Section::Task}, {"Actions", Section::Actions}, {"Rewards", Section::Rewards}};
    window.Show(Section::Task);
    Frame(window);
    Frame(window);
    std::string page;
    Frame(window, &page);
    Check(page.find("Observations Actions Rewards") != std::string::npos, "the environment offers Observations, Actions and Rewards in order: " + page);
    Click(window, window.NavigationEntryCenter(parts.at(name)));
    Check(window.Shown() == parts.at(name), "a click on its tab opens " + name);
    Frame(window, &page);
    return page;
}

/** @brief Polls the window (as frames do) until `done` holds, at most `limit`. */
template<typename Done>
inline bool PollUntil(studio::ProjectWindow& window, Done done, std::chrono::milliseconds limit)
{
    auto const deadline = std::chrono::steady_clock::now() + limit;
    while (!done() && std::chrono::steady_clock::now() < deadline)
    {
        Frame(window);
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return done();
}

/** @brief The command of the last program the window started, as its console shows it. */
inline std::string LastCommand(studio::ProjectWindow const& window)
{
    std::string command;
    for (std::string const& line : window.ConsoleLines())
    {
        if (line.rfind("> ", 0) == 0) command = line;
    }
    return command;
}

/** @brief The first text field from the top left of the page, found as the mouse finds it: where the cursor becomes a text cursor. */
template<typename View>
inline ImVec2 FirstTextField(View& view)
{
    ImGuiIO& io = ImGui::GetIO();
    for (float y = 60.F; y < io.DisplaySize.y; y += 6.F)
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

/** @brief The last text field of the page, found the same way from the bottom. */
template<typename View>
inline ImVec2 LastTextField(View& view)
{
    ImGuiIO& io = ImGui::GetIO();
    for (float y = io.DisplaySize.y - 6.F; y > 0.F; y -= 6.F)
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

/** @brief Types `text` in place of what the field at `point` holds, without leaving the field. */
template<typename View>
inline void Retype(View& view, ImVec2 point, char const* text)
{
    ImGuiIO& io = ImGui::GetIO();
    Click(view, point);
    io.AddKeyEvent(ImGuiMod_Ctrl, true);
    io.AddKeyEvent(ImGuiKey_A, true);
    Frame(view);
    io.AddKeyEvent(ImGuiKey_A, false);
    io.AddKeyEvent(ImGuiMod_Ctrl, false);
    Frame(view);
    for (char const* letter = text; *letter != '\0'; ++letter)
    {
        io.AddInputCharacter(static_cast<unsigned int>(*letter));
        Frame(view);
    }
}

/** @brief Presses `key`, with Ctrl when asked, then releases it; one frame more lets the page answer. */
template<typename View>
inline void Press(View& view, ImGuiKey key, bool control = false)
{
    ImGuiIO& io = ImGui::GetIO();
    if (control) io.AddKeyEvent(ImGuiMod_Ctrl, true);
    io.AddKeyEvent(key, true);
    Frame(view);
    io.AddKeyEvent(key, false);
    if (control) io.AddKeyEvent(ImGuiMod_Ctrl, false);
    Frame(view);
    Frame(view);
}

/** @brief The text of the frame, menus and questions included. */
inline std::string Shown(studio::ProjectWindow& window)
{
    std::string text;
    Frame(window, &text);
    return text;
}

/** @brief The folder where ppokit-run keeps the other computers, for this program and those it starts. */
inline void UseComputersFolder(std::filesystem::path const& folder)
{
    std::filesystem::create_directories(folder);
#if defined(_WIN32)
    _putenv_s("PPOKIT_COMPUTERS_DIR", folder.string().c_str());
#else
    ::setenv("PPOKIT_COMPUTERS_DIR", folder.c_str(), 1);
#endif
}

/** @brief A window without a screen, for the time of the checks, and a folder that is removed at the end. */
inline int RunChecks(std::string const& name, void (*checks)(std::filesystem::path const& root))
{
    ImGui::CreateContext();
    ImPlot::CreateContext();
    ImNodes::CreateContext();
    studio::ApplyStudioTheme();
    ImGuiIO& io = ImGui::GetIO();
    io.DisplaySize = ImVec2(1500.F, 920.F);
    io.DeltaTime = 1.F / 60.F;
    io.IniFilename = nullptr;
    // The tests have their own clipboard: Copy must not replace what the person who runs them had copied.
    static std::string clipboard;
    ImGuiPlatformIO& platform = ImGui::GetPlatformIO();
    platform.Platform_SetClipboardTextFn = [](ImGuiContext*, char const* copied) { clipboard = copied; };
    platform.Platform_GetClipboardTextFn = [](ImGuiContext*) -> char const* { return clipboard.c_str(); };
    unsigned char* pixels = nullptr;
    int width = 0;
    int height = 0;
    io.Fonts->GetTexDataAsRGBA32(&pixels, &width, &height);

    std::filesystem::path const root = std::filesystem::temp_directory_path() / ("ppokit_project_" + name + "_tests");
    std::error_code removed;
    std::filesystem::remove_all(root, removed);
    // Never the computers of the person who runs the tests.
    UseComputersFolder(root / "computers");
    try
    {
        checks(root);
    }
    catch (std::exception const& error)
    {
        std::cerr << "FAILED: " << error.what() << '\n';
        ++failures;
    }
    std::filesystem::remove_all(root, removed);
    ImNodes::DestroyContext();
    ImPlot::DestroyContext();
    ImGui::DestroyContext();
    if (failures != 0)
    {
        std::cerr << failures << " check(s) of the project window (" << name << ") failed\n";
        return 1;
    }
    std::cout << "project window (" << name << ") checks passed\n";
    return 0;
}

} // namespace window_tests
