// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief SAC in the window, headless on a copy of the cart example: the algorithms a task refuses, the change
 *        of an action map and its undo, and what the Training page says and repairs once SAC is chosen.
 * @details The last part needs parsers that know SAC: without them the test returns 77 (skipped).
 */
#include "page_text.hpp"
#include "graph_editor_view.hpp"
#include "project_window.hpp"
#include "studio_theme.hpp"
#include "train_settings_view.hpp"

#include "ppokit/editor/algorithm_catalog.hpp"
#include "ppokit/editor/algorithm_readiness.hpp"
#include "ppokit/editor/graph_document.hpp"
#include "ppokit/schema/train_schema.hpp"

#include <imgui.h>
#include <imgui_internal.h>
#include <imnodes.h>
#include <implot.h>

#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>

namespace {

using namespace ppokit;
using Section = studio::ProjectWindow::Section;

int failures = 0;

void Check(bool condition, std::string const& description)
{
    if (!condition)
    {
        std::cerr << "FAILED: " << description << '\n';
        ++failures;
    }
}

void Frame(studio::ProjectWindow& window, std::string* text = nullptr)
{
    ImGui::NewFrame();
    ImGui::SetNextWindowPos(ImVec2(0.F, 0.F));
    ImGui::SetNextWindowSize(ImGui::GetIO().DisplaySize);
    ImGui::Begin("studio", nullptr, ImGuiWindowFlags_NoDecoration);
    if (text) ImGui::LogToBuffer(2);
    window.Draw();
    if (text) *text = EndLog();
    ImGui::End();
    ImGui::Render();
}

std::string ReadFile(std::filesystem::path const& path)
{
    std::ifstream stream(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>()};
}

std::filesystem::path CopyCart(std::filesystem::path const& into)
{
    std::filesystem::remove_all(into);
    std::filesystem::create_directories(into);
    for (char const* file : {"project.json", "task.json", "network.json", "training.json"})
        std::filesystem::copy_file(std::filesystem::path(PPOKIT_CART_PROJECT) / file, into / file);
    return into;
}

void MapsAndRefusals(std::filesystem::path const& folder)
{
    studio::ProjectWindow window(CopyCart(folder), {});
    Frame(window);
    Check(window.Training() != nullptr, "the cart project has a Training page");
    std::size_t index = 0;
    for (editor::AlgorithmEntry const& entry : editor::AlgorithmCatalog())
    {
        // DQN chooses among a few actions: it is the one that cannot push by any amount.
        bool const continuous = std::string(entry.name) != "dqn";
        Check(window.Training()->Refusal(index).empty() == continuous,
            std::string(entry.name) + ": offered for a continuous action only when it can learn it");
        ++index;
    }
    std::string const before = ReadFile(folder / "task.json");
    Check(window.ChangeActionMap({"push"}, "none"), "the map of an action is changed: " + window.Status());
    Check(ReadFile(folder / "task.json") != before && window.CanUndoActionMap(), "written, and it can be undone");
    Check(window.UndoActionMap() && ReadFile(folder / "task.json") == before && !window.CanUndoActionMap(),
        "undone byte for byte");
    Check(!window.ChangeActionMap({"nothing"}, "none") && ReadFile(folder / "task.json") == before,
        "an unknown action changes nothing");
}

/** After a change of the actions, the compiled environment is out of date until it is built again or the change undone. */
void OutdatedEnvironment(std::filesystem::path const& folder)
{
    CopyCart(folder);
    schema::Project const project = schema::LoadProject(folder);
    std::filesystem::path const library = schema::LocalLibraryFiles(project, project.environmentLibrary).back();
    std::filesystem::path const network = schema::LocalLibraryFiles(project, project.networkLibrary).back();
    for (std::filesystem::path const& file : {library, network}) std::ofstream(file, std::ios::binary) << "built";
    studio::ProjectWindow window(folder, {});
    window.Show(Section::Training);
    std::string page;
    auto const said = [&] {
        Frame(window);
        Frame(window, &page);
        return page.find(studio::ProjectWindow::OutdatedSummary) != std::string::npos;
    };
    Check(!window.EnvironmentOutdated() && !said() && page.find("Main settings") != std::string::npos,
        "nothing to build at first: " + page);
    Check(window.ChangeActionMap({"push"}, "none") && window.EnvironmentOutdated() && said(), "the page says to build it again: " + page);
    Check(page.find("Copy the command") != std::string::npos && page.find("work together") == std::string::npos,
        "with the command, and without saying that all is well: " + page);
    bool command = false;
    for (auto const& issue : window.Issues()) command = command || issue.command == "cmake --build build --config Release";
    Check(command, "the command is that of the guides");
    Check(window.UndoActionMap() && !window.EnvironmentOutdated() && !said(), "undone: nothing to build");
    Check(window.ChangeActionMap({"push"}, "none") && window.ChangeActionMap({"push"}, "clip") && !window.EnvironmentOutdated(),
        "changed there and back: nothing to build");
    Check(window.ChangeActionMap({"push"}, "none") && window.EnvironmentOutdated(), "changed again");
    std::filesystem::last_write_time(library, std::filesystem::last_write_time(library) + std::chrono::seconds(5));
    Check(!window.EnvironmentOutdated() && !said(), "built again: the line goes away");
    Check(window.UndoActionMap() && window.EnvironmentOutdated(), "an undo after the build asks for another one");
}

void RepairsForSac(std::filesystem::path const& folder)
{
    CopyCart(folder);
    std::ofstream(folder / "training.json", std::ios::binary)
        << R"({ "schema": "ppokit.train/1", "algorithm": "sac" })";
    studio::ProjectWindow window(folder, {});
    window.Show(Section::Training);
    std::string page;
    Frame(window);
    Frame(window, &page);
    auto const count = [&window] {
        std::size_t problems = 0;
        for (auto const& issue : window.Issues()) problems += issue.readiness ? 1U : 0U;
        return problems;
    };
    Check(count() == 3 && page.find("Fix") != std::string::npos, "three problems with their repair: " + page);
    std::string const network = ReadFile(folder / "network.json");
    window.Repair(editor::ReadinessFix::StateLogStd);
    window.Repair(editor::ReadinessFix::CriticAction);
    Check(count() == 1 && window.Unsaved() && ReadFile(folder / "network.json") == network,
        "the network is repaired on its page, nothing is written yet");
    Check(window.ChangeActionMap({"push"}, "tanh") && count() == 0, "then the actions: " + window.Status());
    Check(window.Unsaved(), "the change of task.json keeps what is not saved");
    Check(window.SaveAll(), "and everything saves: " + window.Status());
}

} // namespace

int main()
{
    ImGui::CreateContext();
    ImPlot::CreateContext();
    ImNodes::CreateContext();
    studio::ApplyStudioTheme();
    ImGuiIO& io = ImGui::GetIO();
    io.DisplaySize = ImVec2(1366.F, 768.F);
    io.DeltaTime = 1.F / 60.F;
    io.IniFilename = nullptr;
    unsigned char* pixels = nullptr;
    int width = 0;
    int height = 0;
    io.Fonts->GetTexDataAsRGBA32(&pixels, &width, &height);
    bool sacKnown = true;
    try
    {
        (void)schema::ParseTrainingPlan(R"({ "schema": "ppokit.train/1", "algorithm": "sac" })", "train.json");
    }
    catch (std::exception const&)
    {
        sacKnown = false;
    }
    try
    {
        std::filesystem::path const root = std::filesystem::temp_directory_path() / "ppokit_sac_view_tests";
        MapsAndRefusals(root / "cart");
        OutdatedEnvironment(root / "outdated");
        if (sacKnown) RepairsForSac(root / "sac");
        std::filesystem::remove_all(root);
    }
    catch (std::exception const& error)
    {
        std::cerr << "FAILED: " << error.what() << '\n';
        return 1;
    }
    if (failures != 0) return 1;
    if (!sacKnown) std::cout << "SKIPPED: the repairs for SAC need parsers that know it\n";
    return sacKnown ? 0 : 77;
}
