// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#include "export_panel.hpp"

#include "file_dialogs.hpp"
#include "open_file.hpp"
#include "studio_icons.hpp"
#include "studio_theme.hpp"
#include "view_layout.hpp"

#include <imgui.h>

#include <algorithm>
#include <exception>

namespace ppokit::studio {
namespace {
namespace fs = std::filesystem;

void Field(char const* id, std::string& value, bool browse = false)
{
    ImGui::SetNextItemWidth(browse ? -ImGui::GetFrameHeight() - ImGui::GetStyle().ItemSpacing.x * 2.F : -1.F);
    value.resize(std::max<std::size_t>(value.size() + 1, 4096));
    ImGui::InputText(id, value.data(), value.size());
    value.resize(std::char_traits<char>::length(value.c_str()));
}

void NextButton(char const* label)
{
    ContinueLine(ImGui::CalcTextSize(label).x + ImGui::GetStyle().FramePadding.x * 2.F);
}

} // namespace

ExportPanel::ExportPanel(fs::path const& project, std::vector<fs::path> const& programs)
    : project_(project), destination_((project / "export").u8string())
{
    // Use the runner beside Studio or registered by its build, even for projects with a custom Train command.
#ifdef _WIN32
    constexpr char Runner[] = "ppokit-run.exe";
#else
    constexpr char Runner[] = "ppokit-run";
#endif
    for (auto const& program : programs)
        if (program.filename() == Runner)
        {
            runner_ = program;
            break;
        }
}

void ExportPanel::Form()
{
    bool const browse = NativeDialogsAvailable();
    constexpr char const* Choices[] = {"LATEST", "BEST", "Policy file"};
    ImGui::TextUnformatted("Trained actor (saved project files only)");
    ImGui::SetNextItemWidth(-1.F);
    ImGui::Combo("##source", &source_, Choices, 3);
    if (source_ == 2)
    {
        Field("##policy", policy_, browse);
        if (browse)
        {
            ImGui::SameLine();
            if (IconButton("choose-policy", StudioIcon::Open, "Choose a policy file"))
                if (auto file = PickPolicy(project_)) policy_ = file->u8string();
        }
        MutedWrapped("Use an absolute path or a path relative to the project.");
    }
    else if (source_ == 1) MutedWrapped("BEST uses the first saved suite with a best agent, in file name order.");
    else MutedWrapped("LATEST uses the last training save.");

    ImGui::TextUnformatted("Destination folder");
    Field("##destination", destination_, browse);
    if (browse)
    {
        ImGui::SameLine();
        if (IconButton("choose-folder", StudioIcon::Open, "Choose a destination"))
            if (auto folder = PickFolder(project_, L"Where to save the exported actor")) destination_ = folder->u8string();
    }
    ImGui::TextUnformatted("File name without .h");
    Field("##name", request_.name);
    ImGui::TextWrapped("C prefix in lowercase (policy gives policy_act)");
    Field("##prefix", request_.prefix);
    if (job_.Compiler().empty()) MutedWrapped("No C compiler found on PATH. You can run the test later.");
    else
    {
        ImGui::Checkbox("Compile and run the generated test locally", &request_.verify);
        if (request_.verify) MutedWrapped(job_.Compiler().u8string().c_str());
    }
}

void ExportPanel::Check()
{
    problem_.clear();
    try
    {
        request_.source = static_cast<editor::ExportSource>(source_);
        request_.destination = fs::u8path(destination_);
        request_.policy = fs::u8path(policy_);
        job_.Start(runner_, project_, request_);
    }
    catch (std::exception const& error) { problem_ = error.what(); }
}

bool ExportPanel::Draw()
{
    constexpr char Title[] = "Export C99";
    if (opening_)
    {
        ImGui::OpenPopup(Title);
        opening_ = false;
    }
    auto const size = ImGui::GetIO().DisplaySize;
    float const em = ImGui::GetFontSize();
    ImGui::SetNextWindowSize({std::min(size.x * .92F, 36.F * em), std::min(size.y * .90F, 33.F * em)});
    if (!ImGui::BeginPopupModal(Title, nullptr, ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoSavedSettings))
        return false;

    job_.Poll();
    bool const editing = !job_.Ready() && !job_.Saved() && !job_.Busy();
    if (editing) Form();
    else if (job_.Busy()) MutedWrapped("Checking the saved project and generating the C files...");
    else
    {
        if (problem_.empty())
            StatusLine(editor::Health::Good, job_.Saved() ? "Saved all three files." : "Compatible. Ready to save.");
        if (job_.Log().find("Warning: this test replays no decision") != std::string::npos)
            StatusLine(editor::Health::Watch, "The test checks invalid inputs only. No decisions were compared.");
        else if (request_.verify) MutedWrapped("Local test passed. See the decision count below.");
        ImGui::TextWrapped("%s", job_.Destination().u8string().c_str());
        CopyLink("Copy folder path", job_.Destination().u8string());
        auto const& name = request_.name;
        ImGui::TextWrapped("%s.h, %s_test.c, %s_report.md", name.c_str(), name.c_str(), name.c_str());
    }
    ImGui::Separator();
    if (editing)
    {
        if (AccentButton("Check compatibility")) Check();
    }
    else if (job_.Ready())
    {
        if (AccentButton("Save files"))
        {
            job_.Save();
            problem_.clear();
            if (job_.Ready()) problem_ = "Save failed. Resolve the issue below and retry, or choose Edit.";
        }
        NextButton("Edit");
        if (ImGui::Button("Edit"))
        {
            job_.Cancel();
            problem_.clear();
        }
    }
    else if (job_.Saved())
    {
        if (ImGui::Button("Open folder") && !OpenWithDefaultProgram(job_.Destination()))
            problem_ = "Could not open this folder. Copy its path above.";
    }
    if (editing || !job_.Busy()) NextButton("Cancel");
    bool const close = ImGui::Button(job_.Saved() ? "Close" : "Cancel") || ImGui::IsKeyPressed(ImGuiKey_Escape);
    if (close) ImGui::CloseCurrentPopup();
    if (!problem_.empty()) StatusLine(editor::Health::Problem, problem_.c_str());
    if (!job_.Log().empty())
    {
        if (editing && !job_.Busy() && problem_.empty()) StatusLine(editor::Health::Problem, "Check failed. Adjust the settings and retry.");
        ImGui::TextWrapped("%s", job_.Log().c_str());
    }
    ImGui::EndPopup();
    return !close;
}

} // namespace ppokit::studio
