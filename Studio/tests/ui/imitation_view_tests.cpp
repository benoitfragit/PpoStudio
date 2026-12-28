// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file studio/tests/imitation_view_tests.cpp
 * @brief Copying a teacher in the window, headless on a copy of the cart example: nothing to copy yet, a file of
 *        demonstrations that appears, one that cannot be read, and the score of the copy beside its teacher.
 */
#include "project_window.hpp"
#include "studio_theme.hpp"

#include <imgui.h>
#include <imgui_internal.h>
#include <imnodes.h>
#include <implot.h>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <thread>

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
    if (text)
    {
        *text = ImGui::GetCurrentContext()->LogBuffer.c_str();
        ImGui::LogFinish();
    }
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
    for (char const* file : {"project.json", "task.json", "compute.json", "network.json", "training.json"})
        std::filesystem::copy_file(std::filesystem::path(PPOKIT_CART_PROJECT) / file, into / file);
    return into;
}

bool Contains(std::string const& text, char const* part)
{
    return text.find(part) != std::string::npos;
}

/** @brief The page once the window has looked at its folder again. */
std::string PageLater(studio::ProjectWindow& window)
{
    std::this_thread::sleep_for(std::chrono::milliseconds(1100));
    std::string page;
    Frame(window);
    Frame(window, &page);
    return page;
}

void FromNothingToTrain(std::filesystem::path const& folder)
{
    CopyCart(folder);
    std::ofstream(folder / "training.json", std::ios::binary) << R"({ "schema": "ppokit.train/1", "algorithm": "imitation" })";
    studio::ProjectWindow window(folder, {});
    window.Show(Section::Training);
    std::string page;
    Frame(window);
    Frame(window, &page);
    Check(Contains(page, "record a teacher first") && Contains(page, "Record the teacher") && Contains(page, "Demonstrations"),
        "nothing to copy: one sentence and its button: " + page);
    Check(!Contains(page, "These values work together."), "and nothing says that all is well");
    Check(!Contains(page, "Find good settings"), "the search of PPO settings is not offered");

    std::string lines = "episode,observation.cart.position,observation.cart.speed,action.push.push,comment\n";
    for (int episode = 1; episode <= 10; ++episode) lines += std::to_string(episode) + ",0.5,0,-0.4,by hand\n";
    std::filesystem::create_directories(folder / "demonstrations");
    std::ofstream(folder / "demonstrations" / "mine.csv", std::ios::binary) << lines;
    page = PageLater(window);
    Check(Contains(page, "10 episodes, 10 decisions. 8 to learn from, 2 kept aside"), "a file of the user is found: " + page);
    Check(Contains(page, "mine.csv") && !Contains(page, "record a teacher first"), "named, and nothing is left to do");

    std::ofstream(folder / "demonstrations" / "mine.csv", std::ios::binary) << "episode,observation.cart.position\n1,0.5\n";
    page = PageLater(window);
    Check(Contains(page, "A file of demonstrations cannot be read."), "a file that cannot be used is said: " + page);
    std::size_t repairs = 0;
    for (auto const& issue : window.Issues())
        repairs += issue.readiness && issue.fix != editor::ReadinessFix::None ? 1U : 0U;
    Check(repairs == 0, "without a repair that would not help");
}

/** @brief The page of a training that goes on from a copy says so, and what it starts from. */
void GoesOnFromTheCopy(std::filesystem::path const& folder)
{
    CopyCart(folder);
    std::ofstream(folder / "training.json", std::ios::binary)
        << R"({ "schema": "ppokit.train/1", "algorithm": "ppo", "improve": { "policy": "demonstrations/copy.ppokit" } })";
    std::string page;
    {
        studio::ProjectWindow window(folder, {});
        window.Show(Section::Training);
        Frame(window);
        Frame(window, &page);
        Check(Contains(page, "Starting point") && Contains(page, "The agent starts from the copy.") && Contains(page, "Start from zero instead"),
            "the page says where the agent starts: " + page);
        Check(!Contains(page, "Improve the copy") && !Contains(page, "learns from the demonstrations"), "and nothing that is not so");
    }
    std::ofstream(folder / "training.json", std::ios::binary) << R"({ "schema": "ppokit.train/1" })";
    studio::ProjectWindow window(folder, {});
    window.Show(Section::Training);
    Frame(window);
    Frame(window, &page);
    Check(!Contains(page, "Starting point"), "a training from zero does not speak of a copy");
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
    try
    {
        std::filesystem::path const root = std::filesystem::temp_directory_path() / "ppokit_imitation_view_tests";
        FromNothingToTrain(root / "cart");
        GoesOnFromTheCopy(root / "improve");
        std::filesystem::remove_all(root);
    }
    catch (std::exception const& error)
    {
        std::cerr << "FAILED: " << error.what() << '\n';
        return 1;
    }
    return failures == 0 ? 0 : 1;
}
