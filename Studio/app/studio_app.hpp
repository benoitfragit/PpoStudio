// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The studio: the start screen, or the project the user opened; with a question
 *        before unsaved changes are lost (going back, or quitting).
 */
#pragma once

#include "pong_demo.hpp"
#include "project_window.hpp"
#include "start_view.hpp"

#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace ppokit::studio {

/** @brief Folders the studio writes in and reads from, besides the projects the user opens. */
struct StudioFolders final
{
    /** @brief Where new projects go; empty: the current folder, and no demo. */
    std::filesystem::path projects;
    /** @brief The Pong example of the installation, with its built libraries; it may not exist. */
    std::filesystem::path installedPong;
};

class StudioApp final
{
public:
    /**
     * @param recentFile Where the recent projects are kept.
     * @param programs Programs the project windows may launch (schema::ReadProgramRegistry and others).
     * @param folders Where new projects and the demo go.
     */
    StudioApp(std::filesystem::path recentFile, std::vector<std::filesystem::path> programs, StudioFolders folders = {});

    void Draw();
    /** @brief In place of Draw while the window is minimised: the run of the project goes on, and so does a close asked before. */
    void Follow();
    /** @brief Where the window is on the desktop: the player of the demo opens over a part of it. */
    void SetDesktopPosition(ImVec2 position) noexcept { desktopPosition_ = position; }

    /** @brief Opens the project in `folder`; on failure the start screen shows why. */
    bool OpenProject(std::filesystem::path const& folder);
    /** @brief Creates the project of the "From a template" form and opens it; its form says why it could not. */
    bool CreateProject(TemplateProject const& asked);
    /** @brief Creates the project typed in the guide and opens it; the guide says why it could not. */
    bool CreateProject(GuidedProject const& asked);

    /**
     * @brief The one-click demo: opens the Pong project of the projects folder, created when it is
     *        missing, trains it from zero and then plays its best agent.
     * @details A former training of the demo is archived by the runner, not lost. While another
     *          window trains the demo, it is opened and nothing starts.
     * @return False when it cannot start; the start screen, or the status of the project, says why.
     */
    bool StartDemo();

    /** @brief The window asks to close: true when it may (nothing unsaved), else a question is shown. */
    bool RequestQuit();
    /**
     * @brief Whether the close that was asked waits for a frame: the page takes the value being typed, then the question is asked.
     *        A minimised window must come back for it.
     */
    bool QuitWaitsForWindow() const noexcept { return quitAfterField_ || pending_ == Pending::Quit; }
    /** @brief Whether the user confirmed quitting (after RequestQuit). */
    bool QuitConfirmed() const noexcept { return quitConfirmed_; }

    ProjectWindow* Project() noexcept { return project_.get(); }
    StartView& Start() noexcept { return start_; }

private:
    /** @brief What the unsaved-changes question is about. */
    enum class Pending
    {
        None,
        Back,
        Quit,
    };

    /** @brief Opens the project `write` writes and closes its form; the start screen shows what went wrong. */
    bool OpenWritten(std::function<std::filesystem::path()> const& write);
    /** @brief Does what was asked on the start screen. */
    void Do(OpenChoice const& asked) { OpenProject(asked.folder); }
    void Do(DemoChoice const&) { StartDemo(); }
    void Do(TemplateProject const& asked) { CreateProject(asked); }
    void Do(GuidedProject const& asked) { CreateProject(asked); }
    void DrawUnsavedQuestion();
    void Leave();
    void FinishClose(Pending destination);

    std::filesystem::path recentFile_;
    std::vector<std::filesystem::path> programs_;
    StudioFolders folders_;
    /** @brief The built Pong libraries; without them the start screen offers no demo. */
    std::optional<PongLibraries> pong_;
    StartView start_;
    std::unique_ptr<ProjectWindow> project_;
    std::optional<ImVec2> desktopPosition_;
    Pending pending_ = Pending::None;
    Pending stopping_ = Pending::None;
    /** @brief The window asked to close while a field had the cursor: asked again once its page took the value. */
    bool quitAfterField_ = false;
    bool quitConfirmed_ = false;
};

/** @brief Executable files in `folder` (programs beside the studio). */
std::vector<std::filesystem::path> ProgramsIn(std::filesystem::path const& folder);

/**
 * @brief Programs the projects may launch: those of `folder` (beside the studio), then those
 *        the build registered under another file name.
 * @details An installed studio still knows the build it comes from. While that build folder
 * exists, each program has two copies: the one installed with the studio is used.
 */
std::vector<std::filesystem::path> KnownPrograms(std::filesystem::path const& folder,
    std::vector<std::filesystem::path> const& registered);

} // namespace ppokit::studio
