// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The Console page, run headless: its actions are there only when they have something to do, a search
 *        without result offers the way back, and nothing moves while a program writes.
 */
#include "console_view.hpp"
#include "segments.hpp"
#include "studio_theme.hpp"
#include "view_layout.hpp"

#include "ppokit/editor/process.hpp"

#include <imgui.h>
#include <imgui_internal.h>
#include <imnodes.h>

#include <iostream>
#include <string>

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

/** @brief The page over some lines, in a window of `width` pixels. */
struct Page final
{
    editor::ConsoleLog log{editor::Process::MaximumLines};
    studio::ConsoleState state;
    float width = 1100.F;
    bool cleared = false;
    std::string text;

    void Frame()
    {
        ImGui::NewFrame();
        ImGui::SetNextWindowPos(ImVec2(0.F, 0.F));
        ImGui::SetNextWindowSize(ImVec2(width, ImGui::GetIO().DisplaySize.y));
        ImGui::Begin("page", nullptr, ImGuiWindowFlags_NoDecoration);
        ImGui::LogToBuffer(4);
        if (studio::DrawConsole(log, state).clear)
        {
            log.Clear();
            cleared = true;
        }
        text = ImGui::GetCurrentContext()->LogBuffer.c_str();
        ImGui::LogFinish();
        ImGui::End();
        ImGui::Render();
    }

    void Click(ImVec2 point)
    {
        ImGuiIO& io = ImGui::GetIO();
        io.AddMousePosEvent(point.x, point.y);
        Frame();
        io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
        Frame();
        io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
        Frame();
        io.AddMousePosEvent(-1.F, -1.F);
        Frame();
    }

    bool Has(std::string const& part) const { return text.find(part) != std::string::npos; }

    /** @brief Left end of the search field, on the line of the subjects or on the next one: the pointer becomes a text cursor. */
    ImVec2 SearchField()
    {
        ImVec2 const subjects = studio::SegmentCenter(0);
        for (float const y : {subjects.y, subjects.y + ImGui::GetFrameHeightWithSpacing()})
        {
            for (float x = 4.F; x < width; x += 2.F)
            {
                ImGui::GetIO().AddMousePosEvent(x, y);
                Frame();
                if (ImGui::GetMouseCursor() == ImGuiMouseCursor_TextInput) return ImVec2(x, y);
            }
        }
        return ImVec2(-1.F, -1.F);
    }
};

bool Drawn(ImVec2 center)
{
    return center.x > 0.F && center.y > 0.F;
}

/** @brief Nothing to copy, nothing to clear: neither is drawn. */
void AnEmptyConsoleHasNoAction()
{
    Page page;
    page.Frame();
    page.Frame();
    Check(page.Has("Nothing yet") && !page.Has("Follow the end"), "a console where nothing was written says so, and only that: " + page.text);
    Check(!Drawn(studio::ViewActionCenter(0)) && !Drawn(studio::ViewActionCenter(1)), "it has nothing to copy or to clear");
}

void CopiesAndClears()
{
    Page page;
    page.log.Add("> ppokit-run train");
    page.log.Add("warning: a checkpoint is missing");
    page.Frame();
    page.Frame();
    Check(page.Has("All \xC2\xB7 2") && page.Has("Warnings \xC2\xB7 1") && page.Has("Evaluations \xC2\xB7 0"), "each subject has its count: " + page.text);
    page.Click(studio::ViewActionCenter(0));
    Check(std::string(ImGui::GetClipboardText()) == "> ppokit-run train\nwarning: a checkpoint is missing\n", "Copy takes the lines shown");
    page.Click(studio::ViewActionCenter(1));
    Check(page.cleared && page.log.Lines().empty() && page.Has("Nothing yet"), "Clear empties the page");
}

/** @brief A search without result: nothing to copy, Clear where it was, and a button that shows every line again. */
void ASearchWithoutResultOffersTheWayBack()
{
    Page page;
    page.log.Add("episode 1");
    page.Frame();
    page.Frame();
    ImVec2 const clear = studio::ViewActionCenter(1);
    page.state.filter = editor::ConsoleFilter::Warnings;
    page.state.search = {'x', 'y', 'z'};
    page.Frame();
    page.Frame();
    Check(page.Has("No line matches this filter and this search.") && page.Has("Show every line"), "the page says that nothing matches");
    Check(!Drawn(studio::ViewActionCenter(0)), "there is nothing to copy");
    Check(studio::ViewActionCenter(1).x == clear.x && studio::ViewActionCenter(1).y == clear.y, "Clear has not moved");
    // The button is in the middle of the card of the lines.
    for (ImGuiWindow const* const window : ImGui::GetCurrentContext()->Windows)
    {
        if (!window->WasActive || std::string(window->Name).find("console-lines") == std::string::npos) continue;
        float const middle = window->Pos.x + window->Size.x * 0.5F;
        for (float y = window->Pos.y; y < window->Pos.y + window->Size.y && page.state.search[0] != '\0'; y += 10.F) page.Click(ImVec2(middle, y));
        break;
    }
    Check(page.state.search[0] == '\0' && page.state.filter == editor::ConsoleFilter::All && page.Has("episode 1"),
        "the button shows every line again: " + page.text);
}

/** @brief The search and "Follow the end" stay in place while a program writes, in a large and in a narrow window. */
void NothingMovesWhileAProgramWrites()
{
    for (float const width : {1100.F, 640.F})
    {
        Page page;
        page.width = width;
        page.log.Add("episode 0");
        page.Frame();
        page.Frame();
        ImVec2 const before = page.SearchField();
        for (int line = 1; line < 4000; ++line) page.log.Add("warning: evaluation " + std::to_string(line));
        page.Frame();
        page.Frame();
        ImVec2 const after = page.SearchField();
        Check(before.x > 0.F && before.x == after.x && before.y == after.y,
            "the search field stays in place in a window of " + std::to_string(static_cast<int>(width)) + " pixels");
        bool inside = true;
        for (ImGuiWindow const* const window : ImGui::GetCurrentContext()->Windows)
        {
            inside = inside && (!window->WasActive || window->ScrollMax.x == 0.F);
        }
        Check(inside, "nothing goes out of a window of " + std::to_string(static_cast<int>(width)) + " pixels");
    }
}

/** @brief A click on a subject counts even when the program writes a line while the button is down. */
void ASubjectIsChosenWhileAProgramWrites()
{
    Page page;
    page.log.Add("episode 0");
    page.state.filter = editor::ConsoleFilter::Warnings;
    page.Frame();
    page.Frame();
    ImGuiIO& io = ImGui::GetIO();
    ImVec2 const all = studio::SegmentCenter(0);
    io.AddMousePosEvent(all.x, all.y);
    page.Frame();
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    page.Frame();
    page.log.Add("episode 1");
    page.Frame();
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    page.Frame();
    io.AddMousePosEvent(-1.F, -1.F);
    page.Frame();
    Check(page.state.filter == editor::ConsoleFilter::All, "the subject clicked is shown although a line came during the click");
}

} // namespace

int main()
{
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImNodes::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.DisplaySize = ImVec2(1200.F, 700.F);
    io.DeltaTime = 1.F / 60.F;
    io.IniFilename = nullptr;
    unsigned char* pixels = nullptr;
    int width = 0;
    int height = 0;
    io.Fonts->GetTexDataAsRGBA32(&pixels, &width, &height);
    studio::ApplyStudioTheme();
    AnEmptyConsoleHasNoAction();
    CopiesAndClears();
    ASearchWithoutResultOffersTheWayBack();
    NothingMovesWhileAProgramWrites();
    ASubjectIsChosenWhileAProgramWrites();
    ImNodes::DestroyContext();
    ImGui::DestroyContext();
    if (failures != 0)
    {
        std::cerr << failures << " console view check(s) failed\n";
        return 1;
    }
    std::cout << "PPOKit studio console view tests passed\n";
    return 0;
}
