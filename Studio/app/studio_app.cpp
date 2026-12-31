// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file studio/studio_app.cpp
 * @brief Start screen, project window and the unsaved-changes question.
 */
#include "studio_app.hpp"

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
/** @brief Widest line of that question, in font sizes. */
constexpr float QuestionWidthInEms = 34.F;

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

bool StudioApp::CreateProject(std::string const& name, std::filesystem::path const& parent, bool enableCurriculum)
{
    return CreateProject(name, parent, enableCurriculum, tools::DefaultProjectTemplate);
}

bool StudioApp::CreateProject(std::string const& name, std::filesystem::path const& parent, bool enableCurriculum,
    std::string const& projectTemplate)
{
    std::filesystem::path folder;
    try
    {
        folder = tools::WriteNewProject(name, parent, enableCurriculum, projectTemplate);
    }
    catch (std::exception const& error)
    {
        start_.ShowError(error.what());
        return false;
    }
    return OpenProject(folder);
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
        if (std::optional<StartChoice> const choice = start_.TakeChoice())
        {
            if (choice->kind == StartChoice::Kind::Open)
            {
                OpenProject(choice->folder);
            }
            else if (choice->kind == StartChoice::Kind::Demo)
            {
                StartDemo();
            }
            else if (CreateProject(choice->name, choice->folder, choice->enableCurriculum, choice->projectTemplate))
            {
                // A project that could not be written or opened leaves the form as it was, with the reason.
                start_.CloseCreateForm();
            }
        }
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
    std::string const popup = question.title + UnsavedPopup;
    if (!ImGui::IsPopupOpen(popup.c_str()))
    {
        ImGui::OpenPopup(popup.c_str());
    }
    if (!ImGui::BeginPopupModal(popup.c_str(), nullptr, ImGuiWindowFlags_AlwaysAutoResize))
    {
        return;
    }
    ImGui::PushTextWrapPos(ImGui::GetFontSize() * QuestionWidthInEms);
    for (std::string const& line : question.lines)
    {
        ImGui::TextUnformatted(line.c_str());
    }
    ImGui::PopTextWrapPos();
    ImGui::Spacing();
    bool const quitting = pending_ == Pending::Quit;
    bool done = false;
    bool leave = false;
    if (ImGui::Button("Cancel") || CancelPressed())
    {
        done = true;
    }
    ItemTooltip("Stay in the project: nothing is saved, nothing is lost.");
    ImGui::SameLine();
    if (ImGui::Button("Discard"))
    {
        done = true;
        leave = true;
    }
    ItemTooltip("Leave without writing the changes.");
    ImGui::SameLine();
    bool const save = AccentButton("Save");
    ImGui::SetItemDefaultFocus();
    if (save || (!done && AnswerPressed()))
    {
        done = true;
        leave = project_->SaveAll();
    }
    ItemTooltip("Save the changed project files, then continue.");
    if (done)
    {
        ImGui::CloseCurrentPopup();
        pending_ = Pending::None;
    }
    ImGui::EndPopup();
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
