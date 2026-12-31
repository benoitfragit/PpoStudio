// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file studio/start_view.hpp
 * @brief First screen of the studio: open a project folder, create one, or reopen one of
 *        the folders the user opened before. The studio never searches the disk itself.
 */
#pragma once

#include <imgui.h>

#include <array>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace ppokit::studio {

/** @brief What the user asked for on the start screen. */
struct StartChoice final
{
    enum class Kind
    {
        /** @brief Open the project in `folder`. */
        Open,
        /** @brief Create project `name` in `folder`, then open it. */
        Create,
        /** @brief Open the Pong demo and train it (StudioApp::StartDemo). */
        Demo,
    };
    Kind kind = Kind::Open;
    std::filesystem::path folder;
    std::string name;
    /** @brief Create: whether Train follows the generated curriculum (off: standard training). */
    bool enableCurriculum = false;
    /** @brief Create: name of the template the project starts from (tools::ProjectTemplates). */
    std::string projectTemplate = "reach";
};

class StartView final
{
public:
    /**
     * @param recentFile Where the recent folders are kept (editor/recent_projects.hpp).
     * @param projects Folder the "New project" form proposes; empty for the current one.
     */
    explicit StartView(std::filesystem::path recentFile, std::filesystem::path const& projects = {});

    /** @brief Whether the button of the demo is shown. */
    void OfferDemo(bool offered) noexcept { demo_ = offered; }

    void Draw();

    /** @brief The choice made since the last call. */
    std::optional<StartChoice> TakeChoice();

    /** @brief Shows why the last choice failed. */
    void ShowError(std::string message) { error_ = std::move(message); }

    /** @brief Reads the recent folders again (after a project was opened). */
    void Refresh();

    std::vector<std::filesystem::path> const& Recent() const noexcept { return recent_; }

    /** @brief Shows the "New project" form, as the "New project" tile does. */
    void OpenCreateForm();
    /** @brief Whether the "New project" form is shown. */
    bool Creating() const noexcept { return creating_; }
    /**
     * @brief Selects the template of the project being created, as a click on its card does.
     * @return False, and nothing changes, when no template has this name.
     */
    bool ChooseTemplate(std::string const& name);
    /** @brief Name of the template selected in the form: the default one until a card is chosen. */
    std::string const& ChosenTemplate() const;
    /** @brief Fills the name and the parent folder of the form, as typing them does. */
    void FillCreateForm(std::string const& name, std::filesystem::path const& parent);
    /**
     * @brief Asks for the project of the form, as the Create button does: the choice is ready
     *        for TakeChoice, under the name the form shows (tools::ProjectNameFrom what was typed:
     *        "My Game" gives my_game). The form stays until CloseCreateForm: a project that
     *        cannot be written leaves it as it was, with the reason.
     * @return False, and nothing is asked, while the name has no letter, the parent folder is
     *         empty, or the folder of the project already exists and is not empty.
     */
    bool RequestCreate();
    /** @brief Closes the "New project" form and forgets its name: the project is open. */
    void CloseCreateForm() noexcept;

    /** @brief Where the last frame drew what a user clicks, in pixels; (-1, -1) for what it did not draw. */
    struct Hotspots final
    {
        /** @brief Centre of the button of the demo. */
        ImVec2 demo{-1.F, -1.F};
        /** @brief Centre of the "Open project" tile. */
        ImVec2 openProject{-1.F, -1.F};
        /** @brief Centre of the path field "Open project" shows where there is no folder picker. */
        ImVec2 projectPath{-1.F, -1.F};
        /** @brief Right edge of the Open button beside that field. */
        float openPathRight = -1.F;
        /** @brief Centre of the "New project" tile. */
        ImVec2 newProject{-1.F, -1.F};
        /** @brief Centre of each template card, in tools::ProjectTemplates() order; empty while the form is closed. */
        std::vector<ImVec2> cards;
        /** @brief Centre of the Folder field of the form. */
        ImVec2 location{-1.F, -1.F};
        /** @brief Centre of the Create button of the form. */
        ImVec2 create{-1.F, -1.F};
    };
    Hotspots const& LastHotspots() const noexcept { return hotspots_; }

private:
    /** @brief Height of the content, to center it in the window. */
    float EstimatedHeight() const;
    void DrawBrand(float width);
    void DrawDemo(float width);
    void DrawActions(float width);
    void OpenFolder();
    void DrawOpenByPath(float width);
    void DrawCreate(float width);
    void DrawCreateFields();
    void DrawCreateButtons(bool typing);
    /** @brief The name the project of the form will have (tools::ProjectNameFrom); empty while nothing usable is typed. */
    std::string CreateName() const;
    /** @brief Whether the folder of that project already exists and is not empty: nothing would be written. */
    bool CreateFolderTaken() const;
    void DrawTemplateCards(float width);
    bool DrawTemplateCard(std::size_t index, ImVec2 size);
    void DrawRecent(float width);
    bool DrawRecentRow(std::filesystem::path const& folder, float width);

    std::filesystem::path recentFile_;
    std::vector<std::filesystem::path> recent_;
    std::optional<StartChoice> choice_;
    std::string error_;
    bool demo_ = false;
    bool creating_ = false;
    /** @brief The form just opened: the name is typed first. */
    bool focusName_ = false;
    /** @brief The path field just opened: it takes the keyboard. */
    bool focusPath_ = false;
    /** @brief "Use a curriculum" of the project being created; off by default. */
    bool enableCurriculum_ = false;
    /** @brief Position in tools::ProjectTemplates() of the card selected in the form. */
    std::size_t template_ = 0;
    /** @brief Without a native folder picker, "Open project" shows a path field. */
    bool typingPath_ = false;
    Hotspots hotspots_;
    std::array<char, 512> pathBuffer_{};
    std::array<char, 64> nameBuffer_{};
    std::array<char, 512> locationBuffer_{};
};

} // namespace ppokit::studio
