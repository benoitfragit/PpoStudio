// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief "Computers" of the launch settings, headless, with a ppokit-run that has no network
 *        (tests/support/computers_program.cpp): alone, a computer added by its code, its switch, its details, its removal,
 *        and what is asked of a project that cannot be shared yet.
 */
#include "computers_panel.hpp"
#include "form_panel.hpp"
#include "launch_settings.hpp"

#include "ppokit/schema/project.hpp"

#include <imgui.h>
#include <imgui_internal.h>

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <iterator>
#include <string>
#include <thread>
#include <utility>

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

void WriteFile(std::filesystem::path const& path, std::string const& text) { std::ofstream(path, std::ios::binary) << text; }

/** @brief The launch settings, their panel open, as the top bar of a project draws them. */
struct Host final
{
    studio::LaunchSettings settings;
    studio::ComputersPanel panel;
    studio::ComputersContext context;
    schema::Project project;
    int agreed = 0;

    std::string Frame()
    {
        panel.Poll();
        ImGui::NewFrame();
        ImGui::SetNextWindowPos(ImVec2(0.F, 0.F));
        ImGui::SetNextWindowSize(ImGui::GetIO().DisplaySize);
        ImGui::Begin("studio", nullptr, ImGuiWindowFlags_NoDecoration);
        ImGui::LogToBuffer(4);
        settings.Draw(project, {}, true, {}, [this] { agreed += panel.Draw(context) ? 1 : 0; });
        std::string const text = ImGui::GetCurrentContext()->LogBuffer.c_str();
        ImGui::LogFinish();
        ImGui::End();
        ImGui::Render();
        return text;
    }

    void Click(ImVec2 point)
    {
        ImGuiIO& io = ImGui::GetIO();
        Check(point.x > 0.F && point.y > 0.F, "what is clicked was drawn");
        io.AddMousePosEvent(point.x, point.y);
        Frame();
        io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
        Frame();
        io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
        Frame();
        io.AddMousePosEvent(-1.F, -1.F);
        Frame();
    }

    void Press(ImGuiKey key)
    {
        ImGui::GetIO().AddKeyEvent(key, true);
        Frame();
        ImGui::GetIO().AddKeyEvent(key, false);
        Frame();
    }

    void Type(char const* text)
    {
        ImGui::GetIO().AddInputCharactersUTF8(text);
        Frame();
        Frame();
    }

    /** @brief Draws frames until the text of one satisfies `done`, at most 10 s; the last text. */
    std::string Until(std::function<bool(std::string const&)> const& done)
    {
        std::string text;
        for (int attempt = 0; attempt < 1000; ++attempt)
        {
            text = Frame();
            if (done(text)) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        return text;
    }

    std::string UntilSays(std::string const& words)
    {
        std::string const text = Until([&](std::string const& now) { return now.find(words) != std::string::npos; });
        Check(text.find(words) != std::string::npos, "expected \"" + words + "\" in: " + text);
        return text;
    }
};

bool Has(std::string const& text, char const* part) { return text.find(part) != std::string::npos; }

std::size_t Calls(std::filesystem::path const& folder, std::string const& command)
{
    std::ifstream stream(folder / "calls.log");
    std::string const log{std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>()};
    std::size_t count = 0;
    for (std::size_t at = log.find(command); at != std::string::npos; at = log.find(command, at + 1)) ++count;
    return count;
}

void OpenPanel(Host& host)
{
    host.Frame();
    // Left open by the host before.
    if (!ImGui::GetCurrentContext()->OpenPopupStack.empty()) host.Press(ImGuiKey_Escape);
    // The button of the panel is the first thing of the window.
    ImVec2 const padding = ImGui::GetStyle().WindowPadding;
    host.Click(ImVec2(padding.x + 20.F, padding.y + 8.F));
    host.Frame();
    Check(!ImGui::GetCurrentContext()->OpenPopupStack.empty(), "the launch settings are open");
}

void WithoutTheCommand(std::filesystem::path const& folder)
{
    WriteFile(folder / "no_computers", "");
    Host host;
    host.panel.Session().SetRunner(PPOKIT_COMPUTERS_PROGRAM);
    OpenPanel(host);
    std::string const text = host.Until([&](std::string const&) { return host.panel.Session().Missing(); });
    Check(Has(text, "Length") && !Has(host.Frame(), "Computers"), "a ppokit-run without the command shows no line at all: " + text);
    std::filesystem::remove(folder / "no_computers");
}

void AddedAndRemoved(std::filesystem::path const& folder)
{
    Host host;
    host.context.project = folder;
    host.context.projectState = "as saved";
    host.panel.Session().SetRunner(PPOKIT_COMPUTERS_PROGRAM);
    OpenPanel(host);
    std::string text = host.UntilSays("Computers");
    Check(Has(text, "This computer") && Has(text, "Add a computer") && !Has(text, "threads"),
        "alone there is one line and the way to add another: " + text);
    Check(Calls(folder, "computers watch") == 0 && !host.panel.Session().Watching(), "and nothing listens on the network");

    host.Click(host.panel.Spots().add);
    text = host.UntilSays("PC-Salon");
    Check(Has(text, "found") && Has(text, "start ppokit-worker") && !Has(text, "192.168.1.20"), "the window lists the computers that announce themselves: " + text);

    // The field is ready: typing and Enter are enough.
    host.Type("k7qm");
    host.Press(ImGuiKey_Enter);
    host.UntilSays("4 typed");
    host.Click(host.panel.Spots().notShown);
    host.UntilSays("192.168.1.20");
    host.Press(ImGuiKey_Escape);
    text = host.Frame();
    Check(!Has(text, "ppokit-worker") && Has(text, "Length"), "Escape closes the window, and leaves the launch settings open: " + text);
    host.Until([&](std::string const&) { return !host.panel.Session().Watching(); });
    Check(!host.panel.Session().Watching(), "nothing watches once it is closed");

    host.Click(host.panel.Spots().add);
    host.Type("wrong-wrong-wrong-2");
    host.Press(ImGuiKey_Enter);
    host.UntilSays("None of the computers seen (PC-Salon) has this code");
    host.Press(ImGuiKey_Escape);
    host.Click(host.panel.Spots().add);
    host.Type(" k7qm-4txb 9rwd-2hpc ");
    host.Click(host.panel.Spots().confirmAdd);
    text = host.UntilSays("With PC-Salon: about 1.6x faster.");
    Check(!Has(text, "ppokit-worker") && Has(text, "This computer") && Has(text, "PC-Salon") && Has(text, "16 threads") && Has(text, "38 %") && Has(text, "62 %"),
        "added, it has its row, its part, and the sentence of the estimate: " + text);
    for (int frame = 0; frame < 30; ++frame) host.Frame();
    Check(Calls(folder, "computers estimate") == 1, "the estimate is asked once");
    Check(host.panel.Promise() == "With PC-Salon: about 1.6x faster.", "Train can say it too");

    host.context.lacksRandomKey = true;
    host.UntilSays("cannot share its trainings yet");
    host.Click(host.panel.Spots().randomKey);
    Check(host.agreed == 1, "one button agrees to the key");
    host.context.lacksRandomKey = false;

    host.Frame();
    host.Click(host.panel.Spots().details);
    text = host.Frame();
    Check(Has(text, "Name") && Has(text, "192.168.1.21") && Has(text, "PPOStudio 2.9.0 (linux-x64)") && Has(text, "Test"), "its details open on a click: " + text);
    // A new name is asked for by Save, as in every form.
    host.Click(studio::FormButtonCenter(studio::FormAnswer::Accept));
    Check(Calls(folder, "computers rename") == 0 && !Has(host.Frame(), "192.168.1.21"), "saved as it was, nothing is asked for and the details close");
    host.Click(host.panel.Spots().use);
    host.Until([&](std::string const&) { return Calls(folder, "computers disable 21fc") == 1 && host.panel.Session().Requested() == nullptr; });
    text = host.Frame();
    Check(!host.panel.Session().OthersEnabled() && Has(text, "PC-Salon") && !Has(text, "faster"), "switched off, it stays in the list and promises nothing: " + text);

    host.Click(host.panel.Spots().remove);
    Check(Has(host.Frame(), "Remove PC-Salon?") && Calls(folder, "computers remove") == 0, "a removal is confirmed first");
    host.Click(host.panel.Spots().confirmRemove);
    host.Until([&](std::string const& now) { return !Has(now, "PC-Salon"); });
    text = host.Frame();
    Check(Has(text, "Add a computer") && !Has(text, "PC-Salon"), "removed, this computer is alone again: " + text);
}

/** @brief A computer that went away while it was measured, then came back: the answer without it does not stay. */
void MeasuredAgainWhenItReturns(std::filesystem::path const& folder)
{
    auto const read = [&](char const* name) {
        std::ifstream stream(folder / name);
        return std::string{std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>()};
    };
    std::string const network = read("network.json");
    std::string const estimate = read("estimate.json");
    WriteFile(folder / "computers.json", R"({"schema":"ppokit.paired_computers/1","self":"","computers":[{"id":"21fc","name":"PC-Salon","code":"","enabled":true,"threads":0}]})");
    WriteFile(folder / "estimate.json", R"({"schema":"ppokit.computers-estimate/1","refused":"No other computer helps. Start it.","computers":[{"id":"","name":"This computer","this":true,"environments":8}]})");
    Host host;
    host.context.project = folder;
    host.panel.Session().SetRunner(PPOKIT_COMPUTERS_PROGRAM);
    OpenPanel(host);
    Check(!Has(host.UntilSays("No other computer helps."), "Start it."), "only the first sentence is spread in the window");
    WriteFile(folder / "network.json", R"({"computers":[]})");
    host.UntilSays("No other computer answers");
    WriteFile(folder / "estimate.json", estimate);
    WriteFile(folder / "network.json", network);
    host.UntilSays("With PC-Salon: about 1.6x faster.");
}

/** @brief A computer that does not answer keeps its one line: what to do is in the tooltip of its state. */
void SaysWhyOnOneLine(std::filesystem::path const& folder)
{
    std::ifstream stream(folder / "network.json");
    std::string const network{std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>()};
    stream.close();
    Host host;
    host.context.project = folder;
    host.panel.Session().SetRunner(PPOKIT_COMPUTERS_PROGRAM);
    OpenPanel(host);
    host.UntilSays("PC-Salon");
    float const add = host.panel.Spots().add.y;
    float const line = host.panel.Spots().remove.y;
    WriteFile(folder / "network.json", R"({"computers":[{"id":"21fc","name":"PC-Salon","state":"offline","advice":"Start ppokit-worker there."}]})");
    std::string const text = host.UntilSays("Not there");
    Check(!Has(text, "it is off") && !Has(text, "Start ppokit-worker there."), "only the first words are on the line: " + text);
    Check(host.panel.Spots().remove.y == line && host.panel.Spots().add.y <= add, "the lines keep their place: " + std::to_string(add) + " then "
            + std::to_string(host.panel.Spots().add.y));
    WriteFile(folder / "network.json", network);
}

void FitsASmallWindow(std::filesystem::path const& folder)
{
    ImVec2 const size = std::exchange(ImGui::GetIO().DisplaySize, ImVec2(640.F, 480.F));
    WriteFile(folder / "computers.json", R"({"schema":"ppokit.paired_computers/1","self":"","computers":[
        {"id":"21fc","name":"PC-Salon","code":"","enabled":true,"threads":0},{"id":"99","name":"PC-Bureau","code":"","enabled":true,"threads":2}]})");
    Host host;
    host.context.project = folder;
    host.panel.Session().SetRunner(PPOKIT_COMPUTERS_PROGRAM);
    OpenPanel(host);
    host.UntilSays("PC-Bureau");
    ImGuiWindow const* const popup = ImGui::GetCurrentContext()->OpenPopupStack.back().Window;
    Check(popup != nullptr && popup->Size.x <= 640.F * 0.9F + 1.F && popup->ScrollMax.x <= 0.F, "the rows fit a small window");
    ImGui::GetIO().DisplaySize = size;
}

int Run()
{
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.DisplaySize = ImVec2(1500.F, 920.F);
    io.DeltaTime = 1.F / 60.F;
    io.IniFilename = nullptr;
    unsigned char* pixels = nullptr;
    int width = 0;
    int height = 0;
    io.Fonts->GetTexDataAsRGBA32(&pixels, &width, &height);

    std::filesystem::path const folder = std::filesystem::temp_directory_path() / "ppokit_computers_panel_tests";
    std::filesystem::remove_all(folder);
    std::filesystem::create_directories(folder);
#if defined(_WIN32)
    _putenv_s("PPOKIT_COMPUTERS_DIR", folder.string().c_str());
#else
    ::setenv("PPOKIT_COMPUTERS_DIR", folder.c_str(), 1);
#endif
    WriteFile(folder / "network.json", R"({"addresses":["192.168.1.20"],"computers":[{"id":"21fc","name":"PC-Salon","state":"ready",
        "offered_threads":16,"address":"192.168.1.21","variant":"linux-x64","version":"2.9.0","code":"K7QM4TXB9RWD2HPC"}]})");
    WriteFile(folder / "estimate.json", R"({"schema":"ppokit.computers-estimate/1","speedup":1.6,"sentence":"With PC-Salon: about 1.6x faster.",
        "computers":[{"id":"","name":"This computer","this":true,"environments":6},{"id":"21fc","name":"PC-Salon","environments":10}]})");
    WithoutTheCommand(folder);
    AddedAndRemoved(folder);
    MeasuredAgainWhenItReturns(folder);
    SaysWhyOnOneLine(folder);
    FitsASmallWindow(folder);
    std::filesystem::remove_all(folder);
    ImGui::DestroyContext();
    return failures;
}

} // namespace

int main()
{
    if (Run() != 0) return 1;
    std::cout << "studio computers checks passed\n";
    return 0;
}
