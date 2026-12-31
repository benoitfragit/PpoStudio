// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief PPOStudio: open or create a project folder, then design, train, evaluate and
 *        run it.
 *
 * Usage: ppokit-studio                                   start screen
 *        ppokit-studio <project folder>                  open that project
 *        ppokit-studio --check <task.json> <network.json> validate a network, no window
 *
 * --check exits with 0 when the network fits the task (used by the tests). ppokit-run also asks for
 * the "team_critic" section of a team, which a program with its own trainer does not need.
 */
#include "desktop_window.hpp"
#include "graph_editor_view.hpp"
#include "studio_app.hpp"
#include "studio_theme.hpp"

#include "ppokit/component/native_module.hpp"
#include "ppokit/editor/recent_projects.hpp"
#include "ppokit/schema/project.hpp"
#include "ppokit/schema/task_schema.hpp"

#include <imgui.h>
#include <imnodes.h>
#include <implot.h>
#include <raylib.h>
#include <rlImGui.h>

#include <chrono>
#include <cmath>
#include <exception>
#include <filesystem>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

#ifndef PPOKIT_PROGRAM_REGISTRY
#define PPOKIT_PROGRAM_REGISTRY ""
#endif
#ifndef PPOSTUDIO_INSTALLED_PONG
#define PPOSTUDIO_INSTALLED_PONG "../share/PPOStudio/examples/pong"
#endif

namespace {

/** @brief Size of the window at a display scale of 100 %, when the screen has room for it. */
constexpr int WindowWidth = 1500;
constexpr int WindowHeight = 920;
/** @brief Time between two looks at the run while the window is minimised. */
constexpr auto MinimisedPeriod = std::chrono::milliseconds(100);

int Check(std::filesystem::path const& taskPath, std::filesystem::path const& networkPath)
{
    auto const task = ppokit::schema::LoadTaskSchema(taskPath);
    auto const validation = ppokit::studio::OpenGraphDocument(networkPath, {}).Validate(task);
    std::cout << (validation.valid ? "valid: " + networkPath.string() : validation.message) << '\n';
    return validation.valid ? 0 : 1;
}

/** @brief Gives the window its usual size, at the scale of the display, or the whole work area of a smaller screen. */
void FitToScreen()
{
    float const scale = GetWindowScaleDPI().y;
    int const width = static_cast<int>(std::lround(static_cast<float>(WindowWidth) * scale));
    int const height = static_cast<int>(std::lround(static_cast<float>(WindowHeight) * scale));
    ppokit::viewer::DesktopArea const client = ppokit::viewer::FitWindow(
        width, height, ppokit::viewer::PrimaryWorkArea(), ppokit::viewer::CurrentWindowFrame());
    ppokit::viewer::PlaceWindow(client);
}

/** @brief Opens the window and the ImGui, imnodes and ImPlot contexts, in the studio's look. */
void OpenWindow()
{
    // Hidden until it has the size of the screen: the size of the monitor is only known afterwards.
    // Without ALWAYS_RUN, raylib would block the whole loop while the window is minimised.
    SetConfigFlags(FLAG_WINDOW_RESIZABLE | FLAG_MSAA_4X_HINT | FLAG_WINDOW_HIDDEN | FLAG_WINDOW_ALWAYS_RUN);
    InitWindow(WindowWidth, WindowHeight, "PPOStudio");
    FitToScreen();
    ClearWindowState(FLAG_WINDOW_HIDDEN);
    SetTargetFPS(60);
    // Escape must not close the studio with unsaved work: only the window button does.
    SetExitKey(KEY_NULL);
    rlImGuiBeginInitImGui();
    // The windows of Studio have no place to remember: no imgui.ini in the folder it was started from.
    ImGui::GetIO().IniFilename = nullptr;
    // One click types in any number, also in one that can be dragged.
    ImGui::GetIO().ConfigDragClickToInputText = true;
    ppokit::studio::LoadStudioFonts(GetWindowScaleDPI().y);
    rlImGuiEndInitImGui();
    ImNodes::CreateContext();
    ImPlot::CreateContext();
    ppokit::studio::ApplyStudioTheme();
}

void CloseWindowAndContexts()
{
    ImPlot::DestroyContext();
    ImNodes::DestroyContext();
    rlImGuiShutdown();
    CloseWindow();
}

/** @brief Frames until the window closes; closing with unsaved changes asks first. */
void FrameLoop(ppokit::studio::StudioApp& app)
{
    while (!app.QuitConfirmed())
    {
        if (WindowShouldClose())
        {
            app.RequestQuit();
            // Closed from the task bar: the window comes back for the question, not for a training that stops.
            if (IsWindowMinimized() && app.QuitWaitsForWindow())
            {
                RestoreWindow();
            }
        }
        if (IsWindowMinimized())
        {
            // Nothing is drawn (on Windows such a window has no size), but the run is still followed.
            app.Follow();
            std::this_thread::sleep_for(MinimisedPeriod);
            PollInputEvents();
            continue;
        }
        BeginDrawing();
        ClearBackground(Color{7, 10, 16, 255});
        rlImGuiBegin();
        ImGui::SetNextWindowPos(ImVec2{0.F, 0.F}, ImGuiCond_Always);
        ImGui::SetNextWindowSize(ImVec2{static_cast<float>(GetScreenWidth()), static_cast<float>(GetScreenHeight())},
            ImGuiCond_Always);
        ImGui::Begin("##ppokit-studio", nullptr, ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoSavedSettings);
        Vector2 const position = GetWindowPosition();
        app.SetDesktopPosition(ImVec2{position.x, position.y});
        app.Draw();
        ImGui::End();
        rlImGuiEnd();
        EndDrawing();
    }
}

int RunStudio(std::filesystem::path const* project)
{
    OpenWindow();
    {
        std::vector<std::filesystem::path> programs = ppokit::studio::KnownPrograms(
            GetApplicationDirectory(), ppokit::schema::ReadProgramRegistry(PPOKIT_PROGRAM_REGISTRY));
        // The Visualiseurs a network.json names are found among the libraries of the build.
        ppokit::component::SetKnownModules(programs);
        std::filesystem::path const beside = GetApplicationDirectory();
        ppokit::studio::StudioFolders const folders{ppokit::editor::DefaultProjectsFolder(), beside / PPOSTUDIO_INSTALLED_PONG};
        ppokit::studio::StudioApp app(ppokit::editor::DefaultRecentProjectsFile(), std::move(programs), folders);
        if (project != nullptr)
        {
            app.OpenProject(*project);
        }
        FrameLoop(app);
    }
    CloseWindowAndContexts();
    return 0;
}

void PrintUsage()
{
    std::cerr << "usage: ppokit-studio                                    start screen\n"
                 "       ppokit-studio <project folder>                   open that project\n"
                 "       ppokit-studio --check <task.json> <network.json> validate a network, no window\n";
}

} // namespace

int main(int argc, char** argv)
{
    try
    {
        if (argc == 1)
        {
            return RunStudio(nullptr);
        }
        std::string const first = argv[1];
        if (argc == 4 && first == "--check")
        {
            return Check(argv[2], argv[3]);
        }
        if (argc == 2 && first.rfind("--", 0) != 0)
        {
            std::filesystem::path const project = first;
            return RunStudio(&project);
        }
        PrintUsage();
        return 2;
    }
    catch (std::exception const& error)
    {
        std::cerr << "ppokit-studio: " << error.what() << '\n';
        return 1;
    }
}
