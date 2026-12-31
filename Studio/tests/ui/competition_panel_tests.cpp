// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The self-play part of the launch settings, run headless: its folded settings say when they are not saved, they are
 *        saved before they count, and a project without matches has nothing of it.
 */
#include "competition_panel.hpp"

#include "ppokit/schema/project.hpp"

#include <imgui.h>
#include <imgui_internal.h>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {

using namespace ppokit;

int failures = 0;

void Check(bool condition, std::string const& description)
{
    if (!condition)
    {
        std::cerr << "FAILED: " << description << '\n';
        ++failures;
    }
}

bool Has(std::string const& text, char const* part)
{
    return text.find(part) != std::string::npos;
}

/** @brief A project whose training plays against frozen opponents, or an ordinary one. */
schema::Project Project(std::filesystem::path const& folder, bool selfPlay)
{
    std::filesystem::create_directories(folder);
    std::ofstream(folder / "project.json") << R"({"schema": "ppokit.project/1", "name": "match", "program": {
        "executable": "ppokit-run", "train": ["train", "--project", "{project}")" << (selfPlay ? R"(, "--competition", "competition.json")" : "")
        << R"(]}, "libraries": {"environment": "missing_environment", "network": "ppokit_graph_network"}})";
    return schema::LoadProject(folder);
}

/** @brief The text of the section, drawn for two frames. */
std::string Text(studio::CompetitionPanel& panel, schema::Project const& project)
{
    std::string text;
    for (int frame = 0; frame < 2; ++frame)
    {
        ImGui::NewFrame();
        ImGui::SetNextWindowPos(ImVec2(0.F, 0.F));
        ImGui::SetNextWindowSize(ImGui::GetIO().DisplaySize);
        ImGui::Begin("launch", nullptr, ImGuiWindowFlags_NoDecoration);
        ImGui::LogToBuffer(4);
        panel.Draw(project);
        text = ImGui::GetCurrentContext()->LogBuffer.c_str();
        ImGui::LogFinish();
        ImGui::End();
        ImGui::Render();
    }
    return text;
}

int Run()
{
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.DisplaySize = ImVec2(900.F, 700.F);
    io.DeltaTime = 1.F / 60.F;
    io.IniFilename = nullptr;
    unsigned char* pixels = nullptr;
    int width = 0;
    int height = 0;
    io.Fonts->GetTexDataAsRGBA32(&pixels, &width, &height);
    std::filesystem::path const root = std::filesystem::temp_directory_path() / "ppokit_competition_panel_tests";
    std::filesystem::remove_all(root);

    studio::CompetitionPanel none;
    Check(Text(none, Project(root / "ordinary", false)).empty() && !none.Visible(), "a game without matches has nothing of it");

    schema::Project const project = Project(root / "match", true);
    std::vector<std::string> arguments = project.program.train->arguments;
    studio::CompetitionPanel unsaved;
    std::string text = Text(unsaved, project);
    Check(unsaved.Visible() && Has(text, "Train against frozen opponents") && Has(text, "Evaluation opponent") && Has(text, "Training matches")
            && Has(text, "none yet") && Has(text, "Self-play settings") && Has(text, "not saved") && !Has(text, "Policies kept"),
        "the choice, the opponent and the matches, then the folded settings, which say that they are not saved: " + text);
    bool refused = false;
    try { unsaved.Apply(schema::ProjectCommand::Train, arguments); }
    catch (std::exception const&) { refused = true; }
    Check(refused, "such a training does not start");
    unsaved.SetShown(true);
    text = Text(unsaved, project);
    Check(Has(text, "Snapshot every") && Has(text, "Policies kept") && Has(text, "Script share (0 to 1)")
            && Has(text, "Script name") && Has(text, "Save self-play settings") && Has(text, "Reload settings"),
        "unfolded, it has each setting and what saves them: " + text);

    std::ofstream(project.root / "competition.json") << R"({"schema": "ppokit.competition/1"})";
    studio::CompetitionPanel saved;
    text = Text(saved, project);
    Check(Has(text, "Self-play settings") && !Has(text, "not saved"), "saved, the line says nothing more: " + text);
    saved.SetShown(true);
    text = Text(saved, project);
    Check(!Has(text, "Save self-play settings"), "nothing to save, no button for it: " + text);
    saved.Apply(schema::ProjectCommand::Train, arguments);
    Check(std::count(arguments.begin(), arguments.end(), "--competition") == 1, "the training keeps its option");
    ImGuiWindow const* const window = ImGui::FindWindowByName("launch");
    Check(window->DC.CursorMaxPos.x <= window->WorkRect.Max.x + 1.F, "the section stays in its window");

    std::filesystem::remove_all(root);
    ImGui::DestroyContext();
    return failures;
}

} // namespace

int main()
{
    try
    {
        if (Run() != 0)
        {
            std::cerr << failures << " self-play check(s) failed\n";
            return 1;
        }
    }
    catch (std::exception const& error)
    {
        std::cerr << "FAILED: " << error.what() << '\n';
        return 1;
    }
    std::cout << "PPOKit studio self-play tests passed\n";
    return 0;
}
