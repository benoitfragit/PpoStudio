// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief First screen of the studio: four things to do on one line, and the folders the user
 *        opened before. The studio never searches the disk itself.
 */
#pragma once

#include "project_guide.hpp"
#include "template_form.hpp"

#include <imgui.h>

#include <array>
#include <filesystem>
#include <optional>
#include <string>
#include <variant>
#include <vector>

namespace ppokit::studio {

/** @brief Open the project in `folder`. */
struct OpenChoice final
{
    std::filesystem::path folder;
};

/** @brief Open the Pong demo and train it (StudioApp::StartDemo). */
struct DemoChoice final
{
};

/** @brief What the user asked for on the start screen: open, watch the demo, or create one of the two kinds of project. */
using StartChoice = std::variant<OpenChoice, DemoChoice, TemplateProject, GuidedProject>;

class StartView final
{
public:
    /**
     * @param recentFile Where the recent folders are kept (editor/recent_projects.hpp).
     * @param projects Folder the two creation forms propose; empty for the current one.
     */
    explicit StartView(std::filesystem::path recentFile, std::filesystem::path const& projects = {});

    /** @brief Whether the tile of the demo is shown. */
    void OfferDemo(bool offered) noexcept { demo_ = offered; }

    void Draw();

    /** @brief The choice made since the last call. */
    std::optional<StartChoice> TakeChoice();

    /** @brief Shows why the last choice failed. */
    void ShowError(std::string message) { error_ = std::move(message); }

    /** @brief Reads the recent folders again (after a project was opened). */
    void Refresh();

    std::vector<std::filesystem::path> const& Recent() const noexcept { return recent_; }

    /** @brief What the screen shows. */
    enum class Page
    {
        /** @brief The four tiles and the recent projects. */
        Home,
        /** @brief "New project": the observations, the rewards and the actions, one step at a time. */
        Guide,
        /** @brief "From a template": one of the small games. */
        Template,
    };
    Page Shown() const noexcept { return page_; }
    /** @brief Shows a page, as its tile does. */
    void Show(Page page);
    /** @brief The project was created: the form it came from is closed and forgets it. */
    void Created();

    ProjectGuide& Guide() noexcept { return guide_; }
    TemplateForm& Template() noexcept { return template_; }

    /** @brief Where the last frame drew what a user clicks, in pixels; (-1, -1) for what it did not draw. */
    struct Hotspots final
    {
        /** @brief Centre of each tile. */
        ImVec2 newProject{-1.F, -1.F};
        ImVec2 fromTemplate{-1.F, -1.F};
        ImVec2 openProject{-1.F, -1.F};
        ImVec2 demo{-1.F, -1.F};
        /** @brief Left, top, right and bottom of each tile, in the order of the screen. */
        std::vector<ImVec4> tiles;
        /** @brief Centre of the path field "Open project" shows where there is no folder picker. */
        ImVec2 projectPath{-1.F, -1.F};
        /** @brief Right edge of the Open button beside that field. */
        float openPathRight = -1.F;
    };
    Hotspots const& LastHotspots() const noexcept { return hotspots_; }

private:
    /** @brief Height of the content, to center it in the window. */
    float EstimatedHeight() const;
    void TakeGuided();
    void DrawHome(float width);
    void DrawBrand(float width);
    void DrawTiles(float width);
    void OpenFolder();
    void DrawOpenByPath(float width);
    void DrawError(float width) const;
    void DrawRecent(float width);
    bool DrawRecentRow(std::filesystem::path const& folder, float width);

    std::filesystem::path recentFile_;
    std::vector<std::filesystem::path> recent_;
    ProjectGuide guide_;
    TemplateForm template_;
    Page page_ = Page::Home;
    std::optional<StartChoice> choice_;
    std::string error_;
    bool demo_ = false;
    /** @brief Without a native folder picker, "Open project" shows a path field. */
    bool typingPath_ = false;
    /** @brief The path field just opened: it takes the keyboard. */
    bool focusPath_ = false;
    Hotspots hotspots_;
    std::array<char, 512> path_{};
};

} // namespace ppokit::studio
