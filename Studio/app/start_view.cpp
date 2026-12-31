// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Drawing of the start screen.
 */
#include "start_view.hpp"

#include "file_dialogs.hpp"
#include "studio_icons.hpp"
#include "studio_theme.hpp"
#include "view_layout.hpp"

#include "ppokit/editor/recent_projects.hpp"

#include <algorithm>
#include <exception>
#include <utility>

namespace ppokit::studio {
namespace {

/** @brief Width of the centered column of the start screen, in pixels at the studio font size. */
constexpr float ColumnWidth = 720.F;
/** @brief Side of the logo, height of the tiles and room between two of them, at the studio font size. */
constexpr float LogoSide = 72.F;
constexpr float TileHeight = 136.F;
constexpr float TileGap = 16.F;
/** @brief Share of the free height left above the content: it sits a little above the middle of the window. */
constexpr float ShareAbove = 0.38F;

/** @brief `pixels` at the scale of the display, which the size of the font carries. */
float Scaled(float pixels)
{
    return pixels * ImGui::GetFontSize() / StudioFontSize;
}

} // namespace

StartView::StartView(std::filesystem::path recentFile, std::filesystem::path const& projects)
    : recentFile_(std::move(recentFile)), guide_(projects), template_(projects)
{
    Refresh();
}

void StartView::Refresh()
{
    recent_ = editor::LoadRecentProjects(recentFile_);
}

std::optional<StartChoice> StartView::TakeChoice()
{
    if (choice_) error_.clear();
    return std::exchange(choice_, std::nullopt);
}

void StartView::Show(Page page)
{
    page_ = page;
    typingPath_ = false;
    error_.clear();
    if (page == Page::Guide) guide_.Open();
    if (page == Page::Template) template_.Open();
}

void StartView::Created()
{
    if (page_ == Page::Guide) guide_.Forget();
    if (page_ == Page::Template) template_.ForgetName();
    page_ = Page::Home;
}

void StartView::Draw()
{
    hotspots_ = Hotspots{};
    float const width = std::min(Scaled(ColumnWidth), ImGui::GetContentRegionAvail().x);
    float const free = ImGui::GetContentRegionAvail().y - EstimatedHeight();
    ImGui::Dummy(ImVec2(0.F, std::max(ImGui::GetFontSize(), free * ShareAbove)));
    ImGui::SetCursorPosX(ImGui::GetCursorPosX() + std::max(0.F, (ImGui::GetContentRegionAvail().x - width) * 0.5F));
    // A column of its own, so that centered text is centered in the column, not in the window. Its scroll bar is beside it.
    ImGui::SetNextWindowContentSize(ImVec2(width, 0.F));
    ImGui::BeginChild("start-column", ImVec2(std::min(width + ImGui::GetStyle().ScrollbarSize, ImGui::GetContentRegionAvail().x), 0.F),
        ImGuiChildFlags_None, ImGuiWindowFlags_NoBackground);
    switch (page_)
    {
    case Page::Home:
        DrawHome(width);
        break;
    case Page::Guide:
        switch (guide_.Draw(width))
        {
        case ProjectGuide::Answer::Create: TakeGuided(); break;
        case ProjectGuide::Answer::Cancel: Show(Page::Home); break;
        case ProjectGuide::Answer::None: break;
        }
        DrawError(width);
        break;
    case Page::Template:
        switch (template_.Draw(width))
        {
        case TemplateForm::Answer::Create:
            if (auto project = template_.Project()) choice_ = std::move(*project);
            break;
        case TemplateForm::Answer::Cancel: Show(Page::Home); break;
        case TemplateForm::Answer::None: break;
        }
        DrawError(width);
        break;
    }
    ImGui::EndChild();
}

/** @brief Asks for the project typed in the guide; a task that cannot be written is said under it, as any other failure. */
void StartView::TakeGuided()
{
    try
    {
        if (auto project = guide_.Project()) choice_ = std::move(*project);
    }
    catch (std::exception const& error)
    {
        ShowError(error.what());
    }
}

float StartView::EstimatedHeight() const
{
    if (page_ == Page::Guide) return guide_.Height();
    if (page_ == Page::Template) return template_.Height();
    float const line = ImGui::GetFrameHeightWithSpacing();
    float const recentRows = static_cast<float>(recent_.size());
    return Scaled(LogoSide + TileHeight) + line * (4.F + (typingPath_ ? 2.F : 0.F) + 1.6F * recentRows);
}

void StartView::DrawHome(float width)
{
    DrawBrand(width);
    DrawTiles(width);
    if (typingPath_) DrawOpenByPath(width);
    // Under the field it is about, which stays where it is.
    DrawError(width);
    DrawRecent(width);
}

void StartView::DrawError(float width) const
{
    if (error_.empty()) return;
    ImGui::Spacing();
    ImGui::PushTextWrapPos(ImGui::GetCursorPosX() + width);
    ImGui::TextColored(HealthColor(editor::Health::Problem), "%s", error_.c_str());
    ImGui::PopTextWrapPos();
    ImGui::Spacing();
}

void StartView::DrawBrand(float width)
{
    // The logo: the learning loop, dark on a light rounded square.
    float const side = Scaled(LogoSide);
    ImVec2 const cursor = ImGui::GetCursorScreenPos();
    ImVec2 const corner(cursor.x + (width - side) * 0.5F, cursor.y);
    ImDrawList& drawList = *ImGui::GetWindowDrawList();
    drawList.AddRectFilled(corner, ImVec2(corner.x + side, corner.y + side),
        ImGui::ColorConvertFloat4ToU32(ImVec4(0.96F, 0.97F, 0.98F, 1.F)), side * 0.2F);
    PaintIcon(drawList, StudioIcon::Overview, ImVec2(corner.x + side * 0.1F, corner.y + side * 0.1F),
        side * 0.8F, ImGui::ColorConvertFloat4ToU32(BackgroundSurface));
    ImGui::Dummy(ImVec2(width, side + ImGui::GetStyle().ItemSpacing.y));
    CenteredText("P P O S T U D I O", MutedText);
    ImGui::Dummy(ImVec2(width, ImGui::GetFontSize() * 1.6F));
}

/** @brief What can be done from here: the tiles share one line and one look. */
void StartView::DrawTiles(float width)
{
    struct Tile final
    {
        char const* label;
        StudioIcon icon;
        char const* help;
        ImVec2* center;
        bool shown = true;
    };
    Tile const tiles[] = {
        {"New project", StudioIcon::New, "Your own game: say what the agent sees, what earns points and what it can do.",
            &hotspots_.newProject},
        {"From a template", StudioIcon::Template, "A small game that already trains, to look at and to change.", &hotspots_.fromTemplate},
        {"Open project", StudioIcon::Open, "The folder of a project: the one with project.json.", &hotspots_.openProject},
        {"Watch an AI learn", StudioIcon::Watch,
            "It learns Pong from zero in a few seconds, then plays. Nothing to install or to build.", &hotspots_.demo, demo_},
    };
    auto const shown = static_cast<float>(std::count_if(std::begin(tiles), std::end(tiles), [](Tile const& tile) { return tile.shown; }));
    float const gap = Scaled(TileGap);
    ImVec2 const size((width - gap * static_cast<float>(std::size(tiles) - 1)) / static_cast<float>(std::size(tiles)), Scaled(TileHeight));
    ImGui::SetCursorPosX(ImGui::GetCursorPosX() + (width - size.x * shown - gap * (shown - 1.F)) * 0.5F);
    char const* pressed = nullptr;
    for (Tile const& tile : tiles)
    {
        if (!tile.shown) continue;
        if (&tile != std::begin(tiles)) ImGui::SameLine(0.F, gap);
        if (IconTile(tile.label, tile.icon, tile.help, size)) pressed = tile.label;
        *tile.center = ItemCenter();
        ImVec2 const corner = ImGui::GetItemRectMin();
        hotspots_.tiles.emplace_back(corner.x, corner.y, ImGui::GetItemRectMax().x, ImGui::GetItemRectMax().y);
    }
    if (pressed == tiles[0].label) Show(Page::Guide);
    else if (pressed == tiles[1].label) Show(Page::Template);
    else if (pressed == tiles[2].label) OpenFolder();
    else if (pressed == tiles[3].label) choice_ = DemoChoice{};
}

/** @brief Opens the native folder picker, or the typed-path field where there is none. */
void StartView::OpenFolder()
{
    if (!NativeDialogsAvailable())
    {
        typingPath_ = !typingPath_;
        focusPath_ = typingPath_;
        return;
    }
    std::filesystem::path const start = recent_.empty() ? std::filesystem::path() : recent_.front().parent_path();
    if (std::optional<std::filesystem::path> const folder = PickFolder(start, L"Open a PPOStudio project folder"))
        choice_ = OpenChoice{*folder};
}

void StartView::DrawOpenByPath(float width)
{
    ImGui::Dummy(ImVec2(0.F, ImGui::GetStyle().ItemSpacing.y));
    BeginPanel("open-path", ImVec2(width, ImGui::GetFrameHeight() + 2.F * ImGui::GetStyle().WindowPadding.y));
    ImGui::SetNextItemWidth(-IconLabelButtonWidth("Open") - ImGui::GetStyle().ItemSpacing.x);
    if (std::exchange(focusPath_, false)) ImGui::SetKeyboardFocusHere();
    bool const entered = ImGui::InputTextWithHint("##project-path", "project folder (the one with project.json)",
        path_.data(), path_.size(), ImGuiInputTextFlags_EnterReturnsTrue);
    hotspots_.projectPath = ItemCenter();
    ImGui::SameLine();
    bool const open = IconLabelButton("Open", StudioIcon::Open, "Open the project in this folder.", path_[0] != '\0', true);
    hotspots_.openPathRight = ImGui::GetItemRectMax().x;
    if ((open || entered) && path_[0] != '\0') choice_ = OpenChoice{editor::TypedPath(path_.data())};
    EndPanel();
}

void StartView::DrawRecent(float width)
{
    if (recent_.empty()) return;
    ImGui::Dummy(ImVec2(width, ImGui::GetFontSize()));
    IconText(StudioIcon::Recent, MutedText);
    ImGui::SameLine();
    ImGui::TextColored(MutedText, "Recent projects");
    std::optional<std::filesystem::path> forgotten;
    for (std::filesystem::path const& folder : recent_)
    {
        ImGui::PushID(folder.u8string().c_str());
        if (DrawRecentRow(folder, width)) forgotten = folder;
        ImGui::PopID();
    }
    if (forgotten)
    {
        editor::ForgetProject(recentFile_, *forgotten);
        Refresh();
    }
}

/**
 * @brief One recent project as a card: name and folder; a click opens it, the trash icon forgets it.
 * @return True when the user asked to forget it.
 */
bool StartView::DrawRecentRow(std::filesystem::path const& folder, float width)
{
    float const line = ImGui::GetTextLineHeight();
    float const padding = ImGui::GetStyle().FramePadding.x;
    float const height = line * 2.F + padding * 1.6F;
    float const trash = ImGui::GetFrameHeight();
    ImVec2 const topLeft = ImGui::GetCursorScreenPos();
    ImVec2 const bottomRight(topLeft.x + width, topLeft.y + height);
    if (ImGui::InvisibleButton("open", ImVec2(width - trash - padding, height))) choice_ = OpenChoice{folder};
    bool const hovered = ImGui::IsItemHovered();
    ItemTooltip("Open this project.");
    ImDrawList& drawList = *ImGui::GetWindowDrawList();
    drawList.AddRectFilled(topLeft, bottomRight, ImGui::ColorConvertFloat4ToU32(hovered ? RaisedSurface : PanelSurface),
        height * 0.2F);
    ImVec2 const text(topLeft.x + padding * 1.5F, topLeft.y + padding * 0.8F);
    drawList.AddText(text, ImGui::GetColorU32(ImGuiCol_Text), folder.filename().u8string().c_str());
    drawList.AddText(ImVec2(text.x, text.y + line), ImGui::ColorConvertFloat4ToU32(MutedText),
        folder.parent_path().u8string().c_str());
    ImGui::SameLine(0.F, 0.F);
    ImGui::SetCursorScreenPos(ImVec2(bottomRight.x - trash - padding, topLeft.y + (height - trash) * 0.5F));
    bool const forget = IconButton("forget", StudioIcon::Remove, "Remove from this list (the folder is not touched).");
    ImGui::SetCursorScreenPos(ImVec2(topLeft.x, bottomRight.y + ImGui::GetStyle().ItemSpacing.y));
    ImGui::Dummy(ImVec2(0.F, 0.F));
    return forget;
}

} // namespace ppokit::studio
