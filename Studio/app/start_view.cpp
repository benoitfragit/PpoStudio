// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file studio/start_view.cpp
 * @brief Drawing of the start screen.
 */
#include "start_view.hpp"

#include "file_dialogs.hpp"
#include "studio_icons.hpp"
#include "studio_theme.hpp"

#include "ppokit/editor/recent_projects.hpp"
#include "ppokit/tools/scaffold.hpp"

#include <imgui.h>

#include <algorithm>
#include <cstring>
#include <utility>

namespace ppokit::studio {
namespace {

/** @brief Width of the centered column of the start screen, in pixels at the studio font size. */
constexpr float ColumnWidth = 680.F;
/** @brief Side of the logo and of the action tiles, in pixels at the studio font size. */
constexpr float LogoSide = 72.F;
constexpr float TileSide = 116.F;
/** @brief Text lines of a template card of the "New project" form: its title and what it teaches. */
constexpr float CardLines = 2.F;
/** @brief Cards per row of the form. */
constexpr std::size_t CardColumns = 2;
/** @brief Narrowest card, in font sizes: a minimised or very narrow window still gives a drawable card. */
constexpr float SmallestCardInEms = 8.F;
/** @brief Lines of the "New project" form besides the cards (EstimatedHeight). */
constexpr float FormLines = 7.F;
/** @brief What a project is named with, in the help of the field. */
constexpr char NameRule[] = "Lowercase letters, digits and '_', starting with a letter. \"My Game\" becomes my_game.";

/** @brief `pixels` at the scale of the display, which the size of the font carries. */
float Scaled(float pixels)
{
    return pixels * ImGui::GetFontSize() / StudioFontSize;
}

/** @brief Height of a template card. */
float CardHeight()
{
    return ImGui::GetTextLineHeightWithSpacing() * CardLines + ImGui::GetStyle().FramePadding.y;
}

/** @brief Rows of cards of the form. */
float CardRows()
{
    return static_cast<float>((tools::ProjectTemplates().size() + CardColumns - 1) / CardColumns);
}

template<std::size_t Size>
void CopyInto(std::array<char, Size>& buffer, std::string const& text)
{
    std::size_t const length = std::min(text.size(), buffer.size() - 1);
    std::memcpy(buffer.data(), text.data(), length);
    buffer[length] = '\0';
}

/** @brief Centre of the widget drawn last, in pixels. */
ImVec2 LastItemCenter()
{
    ImVec2 const low = ImGui::GetItemRectMin();
    ImVec2 const high = ImGui::GetItemRectMax();
    return ImVec2((low.x + high.x) * 0.5F, (low.y + high.y) * 0.5F);
}

/** @brief The template of the form at `index`. */
tools::ProjectTemplate const& TemplateAt(std::size_t index)
{
    return tools::ProjectTemplates()[index];
}

} // namespace

StartView::StartView(std::filesystem::path recentFile, std::filesystem::path const& projects)
    : recentFile_(std::move(recentFile))
{
    Refresh();
    std::error_code error;
    CopyInto(locationBuffer_, (projects.empty() ? std::filesystem::current_path(error) : projects).u8string());
}

void StartView::Refresh()
{
    recent_ = editor::LoadRecentProjects(recentFile_);
}

std::optional<StartChoice> StartView::TakeChoice()
{
    if (choice_)
    {
        error_.clear();
    }
    return std::exchange(choice_, std::nullopt);
}

void StartView::Draw()
{
    hotspots_ = Hotspots{};
    float const width = std::min(Scaled(ColumnWidth), ImGui::GetContentRegionAvail().x);
    // The content sits a little above the middle of the window, as on MFDStudio's start page.
    float const free = ImGui::GetContentRegionAvail().y - EstimatedHeight();
    ImGui::Dummy(ImVec2(0.F, std::max(ImGui::GetFontSize(), free * 0.38F)));
    ImGui::SetCursorPosX(ImGui::GetCursorPosX() + std::max(0.F, (ImGui::GetContentRegionAvail().x - width) * 0.5F));
    // A column of its own, so that centered text is centered in the column, not in the window. Its scroll bar is beside it.
    ImGui::SetNextWindowContentSize(ImVec2(width, 0.F));
    ImGui::BeginChild("start-column", ImVec2(std::min(width + ImGui::GetStyle().ScrollbarSize, ImGui::GetContentRegionAvail().x), 0.F),
        ImGuiChildFlags_None, ImGuiWindowFlags_NoBackground);
    ImGui::PushItemWidth(width);
    // The form takes the place of the logo and of the tiles: it then fits a small screen.
    if (!creating_)
    {
        DrawBrand(width);
        DrawDemo(width);
        DrawActions(width);
    }
    if (typingPath_)
    {
        DrawOpenByPath(width);
    }
    // Under the field it is about, which stays where it is.
    if (!error_.empty())
    {
        ImGui::Spacing();
        ImGui::PushTextWrapPos(ImGui::GetCursorPosX() + width);
        ImGui::TextColored(HealthColor(editor::Health::Problem), "%s", error_.c_str());
        ImGui::PopTextWrapPos();
    }
    if (creating_)
    {
        DrawCreate(width);
    }
    else
    {
        DrawRecent(width);
    }
    ImGui::PopItemWidth();
    ImGui::EndChild();
}

float StartView::EstimatedHeight() const
{
    float const line = ImGui::GetFrameHeightWithSpacing();
    if (creating_)
    {
        return CardRows() * (CardHeight() + ImGui::GetStyle().ItemSpacing.y) + line * FormLines;
    }
    float const recentRows = static_cast<float>(recent_.size());
    return Scaled(LogoSide + TileSide) + line * (4.F + (demo_ ? 2.5F : 0.F) + (typingPath_ ? 2.F : 0.F) + 1.6F * recentRows);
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
    ImGui::Dummy(ImVec2(width, ImGui::GetFontSize()));
}

/** @brief The first thing a new user can do: one large button, no file, no form. */
void StartView::DrawDemo(float width)
{
    if (!demo_)
    {
        return;
    }
    constexpr char Label[] = "Watch an AI learn Pong";
    ImVec2 const padding = ImGui::GetStyle().FramePadding;
    ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(padding.x * 1.6F, padding.y * 1.7F));
    ImGui::SetCursorPosX(ImGui::GetCursorPosX() + std::max(0.F, (width - IconLabelButtonWidth(Label)) * 0.5F));
    bool const pressed = IconLabelButton(Label, StudioIcon::Train,
        "It starts from zero, learns in a few seconds, then plays. Nothing to install or to build.", true, true);
    ImGui::PopStyleVar();
    hotspots_.demo = LastItemCenter();
    ImGui::Dummy(ImVec2(width, ImGui::GetFontSize() * 0.6F));
    if (pressed)
    {
        creating_ = false;
        choice_ = StartChoice{StartChoice::Kind::Demo, {}, {}};
    }
}

void StartView::DrawActions(float width)
{
    float const side = Scaled(TileSide);
    float const spacing = ImGui::GetStyle().ItemSpacing.x * 2.F;
    float const row = side * 2.F + spacing;
    ImGui::SetCursorPosX(ImGui::GetCursorPosX() + std::max(0.F, (width - row) * 0.5F));
    bool const openProject = IconTile("Open project", StudioIcon::Open,
        "Open the folder of a project (the one with project.json).", side);
    hotspots_.openProject = LastItemCenter();
    if (openProject)
    {
        OpenFolder();
    }
    ImGui::SameLine(0.F, spacing);
    bool const newProject = IconTile("New project", StudioIcon::New,
        "Start your own project from an example. Its game is written in C++: it has to be built once.", side);
    hotspots_.newProject = LastItemCenter();
    if (newProject)
    {
        OpenCreateForm();
    }
}

/** @brief Opens the native folder picker, or the typed-path field where there is none. */
void StartView::OpenFolder()
{
    creating_ = false;
    if (!NativeDialogsAvailable())
    {
        typingPath_ = !typingPath_;
        focusPath_ = typingPath_;
        return;
    }
    std::filesystem::path const start = recent_.empty() ? std::filesystem::path() : recent_.front().parent_path();
    if (std::optional<std::filesystem::path> const folder = PickFolder(start, L"Open a PPOStudio project folder"))
    {
        choice_ = StartChoice{StartChoice::Kind::Open, *folder, {}};
    }
}

void StartView::DrawOpenByPath(float width)
{
    ImGui::Spacing();
    BeginPanel("open-path", ImVec2(width, ImGui::GetFrameHeightWithSpacing() + 2.F * ImGui::GetStyle().WindowPadding.y));
    ImGui::SetNextItemWidth(-IconLabelButtonWidth("Open") - ImGui::GetStyle().ItemSpacing.x);
    if (std::exchange(focusPath_, false)) ImGui::SetKeyboardFocusHere();
    bool const entered = ImGui::InputTextWithHint("##project-path", "project folder (the one with project.json)",
        pathBuffer_.data(), pathBuffer_.size(), ImGuiInputTextFlags_EnterReturnsTrue);
    hotspots_.projectPath = LastItemCenter();
    ImGui::SameLine();
    bool const open = IconLabelButton("Open", StudioIcon::Open, "Open the project in this folder.", pathBuffer_[0] != '\0', true);
    hotspots_.openPathRight = ImGui::GetItemRectMax().x;
    if ((open || entered) && pathBuffer_[0] != '\0')
    {
        choice_ = StartChoice{StartChoice::Kind::Open, editor::TypedPath(pathBuffer_.data()), {}};
    }
    EndPanel();
}

void StartView::OpenCreateForm()
{
    creating_ = true;
    focusName_ = true;
    typingPath_ = false;
}

bool StartView::ChooseTemplate(std::string const& name)
{
    tools::ProjectTemplate const* const chosen = tools::FindProjectTemplate(name);
    if (chosen == nullptr)
    {
        return false;
    }
    template_ = static_cast<std::size_t>(chosen - tools::ProjectTemplates().data());
    // A curriculum cannot be asked of a template that has none.
    enableCurriculum_ = enableCurriculum_ && chosen->hasCurriculum;
    return true;
}

std::string const& StartView::ChosenTemplate() const
{
    return TemplateAt(template_).name;
}

void StartView::FillCreateForm(std::string const& name, std::filesystem::path const& parent)
{
    CopyInto(nameBuffer_, name);
    CopyInto(locationBuffer_, parent.u8string());
}

void StartView::CloseCreateForm() noexcept
{
    creating_ = false;
    // The next project needs another name: this one now exists.
    nameBuffer_[0] = '\0';
}

std::string StartView::CreateName() const
{
    return tools::ProjectNameFrom(nameBuffer_.data());
}

bool StartView::CreateFolderTaken() const
{
    std::string const name = CreateName();
    return !name.empty() && locationBuffer_[0] != '\0'
        && tools::ProjectFolderTaken(name, editor::TypedPath(locationBuffer_.data()));
}

bool StartView::RequestCreate()
{
    std::string const name = CreateName();
    if (name.empty() || locationBuffer_[0] == '\0' || CreateFolderTaken())
    {
        return false;
    }
    choice_ = StartChoice{StartChoice::Kind::Create, editor::TypedPath(locationBuffer_.data()), name,
        enableCurriculum_ && TemplateAt(template_).hasCurriculum, ChosenTemplate()};
    return true;
}

/**
 * @brief One template as a card: its title and what it teaches; the tooltip describes the task.
 * @return True when the card was clicked.
 */
bool StartView::DrawTemplateCard(std::size_t index, ImVec2 size)
{
    tools::ProjectTemplate const& card = TemplateAt(index);
    bool const selected = index == template_;
    ImGui::PushID(card.name.c_str());
    ImVec2 const corner = ImGui::GetCursorScreenPos();
    bool const clicked = ImGui::InvisibleButton("card", size);
    bool const hovered = ImGui::IsItemHovered();
    ItemTooltip(card.summary.c_str());
    hotspots_.cards.push_back(ImVec2(corner.x + size.x * 0.5F, corner.y + size.y * 0.5F));
    ImDrawList& drawList = *ImGui::GetWindowDrawList();
    ImVec2 const opposite(corner.x + size.x, corner.y + size.y);
    float const rounding = ImGui::GetStyle().FrameRounding;
    drawList.AddRectFilled(corner, opposite,
        ImGui::ColorConvertFloat4ToU32(selected || hovered ? RaisedSurface : PanelSurface), rounding);
    drawList.AddRect(corner, opposite, ImGui::ColorConvertFloat4ToU32(selected ? PrimaryAccent : FrameOutline),
        rounding, 0, selected ? 2.F : 1.F);
    // The texts are drawn over the button and end with the card.
    ImVec2 const padding = ImGui::GetStyle().FramePadding;
    ImVec2 const at(corner.x + padding.x, corner.y + padding.y);
    drawList.PushClipRect(corner, ImVec2(opposite.x - padding.x, opposite.y), true);
    drawList.AddText(at, ImGui::GetColorU32(ImGuiCol_Text), card.title.c_str());
    drawList.AddText(ImVec2(at.x, at.y + ImGui::GetTextLineHeightWithSpacing()),
        ImGui::ColorConvertFloat4ToU32(PrimaryAccent), card.teaches.c_str());
    drawList.PopClipRect();
    ImGui::PopID();
    return clicked;
}

/** @brief The templates as rows of cards; a click selects the one the project starts from. */
void StartView::DrawTemplateCards(float width)
{
    float const spacing = ImGui::GetStyle().ItemSpacing.x;
    float const cardWidth = (width - spacing * static_cast<float>(CardColumns - 1)) / static_cast<float>(CardColumns);
    ImVec2 const size(std::max(cardWidth, ImGui::GetFontSize() * SmallestCardInEms), CardHeight());
    for (std::size_t index = 0; index < tools::ProjectTemplates().size(); ++index)
    {
        if (index % CardColumns != 0)
        {
            ImGui::SameLine(0.F, spacing);
        }
        if (DrawTemplateCard(index, size))
        {
            ChooseTemplate(TemplateAt(index).name);
        }
    }
}

void StartView::DrawCreate(float width)
{
    ImGuiStyle const& style = ImGui::GetStyle();
    // The buttons stay under the fields, whatever the height: only the fields scroll.
    float const buttons = ImGui::GetFrameHeight() + style.ItemSpacing.y + 2.F * style.WindowPadding.y;
    float const room = std::max(ImGui::GetFrameHeight(), ImGui::GetContentRegionAvail().y - buttons - 2.F * style.ItemSpacing.y);
    ImGui::PushStyleVar(ImGuiStyleVar_ChildBorderSize, 1.F);
    ImGui::PushStyleColor(ImGuiCol_ChildBg, PanelSurface);
    ImGui::BeginChild("create", ImVec2(width, 0.F),
        ImGuiChildFlags_Borders | ImGuiChildFlags_AlwaysUseWindowPadding | ImGuiChildFlags_AutoResizeY);
    ImGui::PopStyleColor();
    ImGui::PopStyleVar();
    ImGui::SetNextWindowSizeConstraints(ImVec2(0.F, 0.F), ImVec2(width, room));
    ImGui::BeginChild("fields", ImVec2(0.F, 0.F), ImGuiChildFlags_AutoResizeY);
    // Escape in a field gives its text back; only elsewhere does it leave the form.
    bool const typing = ImGui::GetIO().WantTextInput;
    DrawCreateFields();
    ImGui::EndChild();
    DrawCreateButtons(typing);
    ImGui::EndChild();
}

/** @brief What the project starts from, its name and its folder. */
void StartView::DrawCreateFields()
{
    TitleText("New project");
    DrawTemplateCards(ImGui::GetContentRegionAvail().x);
    float const labels = ImGui::GetFontSize() * 6.F;
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted("Name");
    HelpMark(NameRule);
    ImGui::SameLine(labels);
    ImGui::SetNextItemWidth(ImGui::GetFontSize() * 14.F);
    if (focusName_)
    {
        ImGui::SetKeyboardFocusHere();
        focusName_ = false;
    }
    bool const entered = ImGui::InputTextWithHint("##name", "e.g. lander", nameBuffer_.data(), nameBuffer_.size(),
        ImGuiInputTextFlags_EnterReturnsTrue);
    // Said while it is typed, not when Create stays dimmed or after it failed.
    std::string const name = CreateName();
    if (nameBuffer_[0] != '\0' && name.empty())
    {
        ImGui::SameLine();
        ImGui::TextColored(HealthColor(editor::Health::Watch), "a-z, 0-9 and _ only, a letter first");
    }
    else if (CreateFolderTaken())
    {
        ImGui::SameLine();
        ImGui::TextColored(HealthColor(editor::Health::Watch), "%s already exists in this folder", name.c_str());
    }
    else if (!name.empty() && name != nameBuffer_.data())
    {
        // "My Game" is welcome: the name of the folder and of the libraries is shown.
        ImGui::SameLine();
        ImGui::TextColored(MutedText, "will be named %s", name.c_str());
    }
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted("Folder");
    HelpMark("The folder of the project is created in this one.");
    ImGui::SameLine(labels);
    bool const browse = NativeDialogsAvailable();
    ImGui::SetNextItemWidth(browse ? -ImGui::GetFrameHeight() - ImGui::GetStyle().ItemSpacing.x * 2.F : -1.F);
    bool const located = ImGui::InputText("##location", locationBuffer_.data(), locationBuffer_.size(), ImGuiInputTextFlags_EnterReturnsTrue);
    hotspots_.location = LastItemCenter();
    if (browse)
    {
        ImGui::SameLine();
        if (IconButton("browse", StudioIcon::Open, "Choose the folder"))
        {
            if (std::optional<std::filesystem::path> const folder =
                    PickFolder(editor::TypedPath(locationBuffer_.data()), L"Where to create the project"))
            {
                CopyInto(locationBuffer_, folder->u8string());
            }
        }
    }
    ImGui::Checkbox("Use a curriculum", &enableCurriculum_);
    HelpMark("Train in stages, from easy to hard. It can be changed later in Environment > Curriculum.");
    if (entered || located)
    {
        RequestCreate();
    }
}

/** @brief Create and Cancel; Escape cancels too. */
void StartView::DrawCreateButtons(bool typing)
{
    bool const named = !CreateName().empty();
    bool const taken = CreateFolderTaken();
    bool const valid = named && locationBuffer_[0] != '\0' && !taken;
    std::string help = "Write the project and open it.";
    if (!named) help = "Give it a name first.";
    else if (taken) help = "Choose another name: this one already exists in the folder.";
    else if (!valid) help = "Choose a folder first.";
    bool const create = IconLabelButton("Create", StudioIcon::New, help.c_str(), valid, true);
    hotspots_.create = LastItemCenter();
    if (create)
    {
        RequestCreate();
    }
    ImGui::SameLine();
    if (ImGui::Button("Cancel") || (!typing && ImGui::IsKeyPressed(ImGuiKey_Escape, false)))
    {
        creating_ = false;
    }
}

void StartView::DrawRecent(float width)
{
    if (recent_.empty())
    {
        return;
    }
    ImGui::Dummy(ImVec2(width, ImGui::GetFontSize()));
    IconText(StudioIcon::Recent, MutedText);
    ImGui::SameLine();
    ImGui::TextColored(MutedText, "Recent projects");
    std::optional<std::filesystem::path> forgotten;
    for (std::filesystem::path const& folder : recent_)
    {
        ImGui::PushID(folder.u8string().c_str());
        if (DrawRecentRow(folder, width))
        {
            forgotten = folder;
        }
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
    if (ImGui::InvisibleButton("open", ImVec2(width - trash - padding, height)))
    {
        choice_ = StartChoice{StartChoice::Kind::Open, folder, {}};
    }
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
