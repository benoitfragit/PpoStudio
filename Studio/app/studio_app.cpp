// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Start screen, project window and the unsaved-changes question.
 */
#include "studio_app.hpp"

#include "form_panel.hpp"
#include "page_keys.hpp"
#include "studio_theme.hpp"

#include "ppokit/editor/recent_projects.hpp"
#include "ppokit/tools/scaffold.hpp"

#include <imgui.h>

#include <algorithm>
#include <cstddef>
#include <exception>
#include <utility>

namespace ppokit::studio {
namespace {

/** @brief Identifier of the question asked before leaving with unsaved changes; its title comes before it. */
constexpr char UnsavedPopup[] = "###unsaved-changes";

} // namespace

StudioApp::StudioApp(std::filesystem::path recentFile, std::vector<std::filesystem::path> programs, StudioFolders folders)
    : recentFile_(std::move(recentFile)), programs_(std::move(programs)), folders_(std::move(folders)),
      start_(recentFile_, folders_.projects)
{
    if (!folders_.projects.empty())
    {
        pong_ = FindPongLibraries(folders_.installedPong, programs_);
    }
    start_.OfferDemo(pong_.has_value());
}

bool StudioApp::OpenProject(std::filesystem::path const& folder)
{
    try
    {
        project_ = std::make_unique<ProjectWindow>(folder, programs_);
    }
    catch (std::exception const& error)
    {
        start_.ShowError(error.what());
        return false;
    }
    editor::RememberProject(recentFile_, folder);
    start_.Refresh();
    return true;
}

bool StudioApp::CreateProject(TemplateProject const& asked)
{
    return OpenWritten([&asked] { return tools::WriteNewProject(asked.name, asked.parent, false, asked.projectTemplate); });
}

bool StudioApp::CreateProject(GuidedProject const& asked)
{
    return OpenWritten([&asked] { return tools::WriteTaskProject(asked.name, asked.parent, asked.task); });
}

bool StudioApp::OpenWritten(std::function<std::filesystem::path()> const& write)
{
    std::filesystem::path folder;
    try
    {
        folder = write();
    }
    catch (std::exception const& error)
    {
        start_.ShowError(error.what());
        return false;
    }
    if (!OpenProject(folder)) return false;
    start_.Created();
    return true;
}

bool StudioApp::StartDemo()
{
    if (!pong_)
    {
        start_.ShowError("This PPOStudio was built without its Pong example.");
        return false;
    }
    PongDemo demo;
    try
    {
        demo = PreparePongDemo(folders_.projects, *pong_);
    }
    catch (std::exception const& error)
    {
        start_.ShowError(error.what());
        return false;
    }
    if (!OpenProject(demo.folder))
    {
        return false;
    }
    if (desktopPosition_) project_->SetDesktopPosition(*desktopPosition_);
    // Said when the demo is created beside a folder of its name that is not the demo.
    std::string const where = demo.avoided.empty() ? std::string()
        : "The demo is in " + demo.folder.filename().u8string() + ": your " + demo.avoided.filename().u8string()
            + " is untouched.";
    return project_->TrainThenPlay(demo.busy, where);
}

bool StudioApp::RequestQuit()
{
    // The value being typed may be the only change: the page takes it first, while it draws the next frame.
    // A close asked again before that frame waits for it too: the field is left already.
    if (project_ && (quitAfterField_ || LeaveField()))
    {
        quitAfterField_ = true;
        return false;
    }
    if (project_ && project_->Unsaved())
    {
        pending_ = Pending::Quit;
        return false;
    }
    FinishClose(Pending::Quit);
    return quitConfirmed_;
}

void StudioApp::FinishClose(Pending destination)
{
    if (project_ && !project_->ReadyToClose())
    {
        stopping_ = destination;
        return;
    }
    stopping_ = Pending::None;
    if (destination == Pending::Quit)
    {
        quitConfirmed_ = true;
    }
    else
    {
        Leave();
    }
}

void StudioApp::Leave()
{
    project_.reset();
    start_.Refresh();
}

void StudioApp::Draw()
{
    if (!project_)
    {
        start_.Draw();
        CloseMenuOnEscape();
        // A project that could not be written or opened leaves its form as it was, with the reason.
        if (std::optional<StartChoice> const choice = start_.TakeChoice()) std::visit([this](auto const& asked) { Do(asked); }, *choice);
        return;
    }
    if (desktopPosition_) project_->SetDesktopPosition(*desktopPosition_);
    project_->Draw();
    if (std::exchange(quitAfterField_, false))
    {
        RequestQuit();
    }
    if (stopping_ != Pending::None)
    {
        FinishClose(stopping_);
        return;
    }
    if (project_->CloseRequested())
    {
        project_->ClearCloseRequest();
        if (project_->Unsaved())
        {
            pending_ = Pending::Back;
        }
        else
        {
            FinishClose(Pending::Back);
            return;
        }
    }
    DrawUnsavedQuestion();
}

void StudioApp::Follow()
{
    if (!project_) return;
    project_->Follow();
    if (stopping_ != Pending::None) FinishClose(stopping_);
}

void StudioApp::DrawUnsavedQuestion()
{
    if (pending_ == Pending::None)
    {
        return;
    }
    // The title says what is at stake; the identifier after ### stays the same whatever the title.
    ProjectWindow::LeaveQuestion const question = project_->UnsavedQuestion();
    std::string const title = question.title + UnsavedPopup;
    if (!ImGui::IsPopupOpen(title.c_str())) OpenDialog(title.c_str());
    if (!BeginDialog(title.c_str())) return;
    for (std::string const& line : question.lines) ImGui::TextWrapped("%s", line.c_str());
    FormAnswer const answer = FormButtons({"Save", StudioIcon::Save, "Save the changed project files, then continue."},
        {"Discard", "Leave without writing the changes."});
    bool const quitting = pending_ == Pending::Quit;
    bool const leave = answer == FormAnswer::Accept ? project_->SaveAll() : answer == FormAnswer::Other;
    if (answer != FormAnswer::None)
    {
        CloseDialog();
        pending_ = Pending::None;
    }
    EndDialog();
    if (leave)
    {
        FinishClose(quitting ? Pending::Quit : Pending::Back);
    }
}

std::vector<std::filesystem::path> ProgramsIn(std::filesystem::path const& folder)
{
    std::vector<std::filesystem::path> programs;
    std::error_code error;
    for (auto const& entry : std::filesystem::directory_iterator(folder, error))
    {
        if (entry.is_regular_file(error))
        {
            programs.push_back(entry.path());
        }
    }
    return programs;
}

std::vector<std::filesystem::path> KnownPrograms(std::filesystem::path const& folder,
    std::vector<std::filesystem::path> const& registered)
{
    std::vector<std::filesystem::path> programs = ProgramsIn(folder);
    std::size_t const beside = programs.size();
    for (std::filesystem::path const& program : registered)
    {
        auto const end = programs.begin() + static_cast<std::ptrdiff_t>(beside);
        if (std::none_of(programs.begin(), end,
                [&program](std::filesystem::path const& known) { return known.filename() == program.filename(); }))
        {
            programs.push_back(program);
        }
    }
    return programs;
}

} // namespace ppokit::studio
