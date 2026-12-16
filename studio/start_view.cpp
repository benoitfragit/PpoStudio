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

/** @brief Width of the centered column of the start screen. */
constexpr float ColumnWidth = 680.F;
/** @brief Side of the logo and of the action tiles. */
constexpr float LogoSide = 72.F;
constexpr float TileSide = 116.F;
/** @brief Height of a template card of the "New project" form, in text lines. */
constexpr float CardLines = 5.8F;
/** @brief Cards per row of the form. */
constexpr std::size_t CardColumns = 2;
/** @brief Narrowest card, in font sizes: a minimised or very narrow window still gives a drawable card. */
constexpr float SmallestCardInEms = 8.F;
/** @brief Lines of the "New project" form besides the cards (EstimatedHeight). */
constexpr float FormLines = 9.F;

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

StartView::StartView(std::filesystem::path recentFile) : recentFile_(std::move(recentFile))
{
    Refresh();
    std::error_code error;
    CopyInto(locationBuffer_, std::filesystem::current_path(error).string());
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
    float const width = std::min(ColumnWidth, ImGui::GetContentRegionAvail().x);
    // The content sits a little above the middle of the window, as on MFDStudio's start page.
    float const free = ImGui::GetContentRegionAvail().y - EstimatedHeight();
    ImGui::Dummy(ImVec2(0.F, std::max(ImGui::GetFontSize(), free * 0.38F)));
    ImGui::SetCursorPosX(ImGui::GetCursorPosX() + std::max(0.F, (ImGui::GetContentRegionAvail().x - width) * 0.5F));
    // A column of its own, so that centered text is centered in the column, not in the window.
    ImGui::BeginChild("start-column", ImVec2(width, 0.F), ImGuiChildFlags_None, ImGuiWindowFlags_NoBackground);
    ImGui::PushItemWidth(width);
    if (!creating_)
    {
        // The form needs the height of the logo: the whole of it then fits a window of the default size.
        DrawBrand(width);
    }
    DrawActions(width);
    if (!error_.empty())
    {
        ImGui::Spacing();
        ImGui::PushTextWrapPos(ImGui::GetCursorPosX() + width);
        ImGui::TextColored(HealthColor(editor::Health::Problem), "%s", error_.c_str());
        ImGui::PopTextWrapPos();
    }
    if (typingPath_)
    {
        DrawOpenByPath(width);
    }
    if (creating_)
    {
        DrawCreate(width);
    }
    DrawRecent(width);
    ImGui::PopItemWidth();
    ImGui::EndChild();
}

float StartView::EstimatedHeight() const
{
    float const line = ImGui::GetFrameHeightWithSpacing();
    float const recentRows = static_cast<float>(std::max<std::size_t>(recent_.size(), 1));
    float const cardRows =
        static_cast<float>((tools::ProjectTemplates().size() + CardColumns - 1) / CardColumns);
    float const formLines = creating_ ? FormLines + cardRows * CardLines : (typingPath_ ? 2.F : 0.F);
    return (creating_ ? 0.F : LogoSide) + TileSide + line * (7.F + formLines + 1.6F * recentRows);
}

void StartView::DrawBrand(float width)
{
    // The logo: the learning loop, dark on a light rounded square.
    ImVec2 const cursor = ImGui::GetCursorScreenPos();
    ImVec2 const corner(cursor.x + (width - LogoSide) * 0.5F, cursor.y);
    ImDrawList& drawList = *ImGui::GetWindowDrawList();
    drawList.AddRectFilled(corner, ImVec2(corner.x + LogoSide, corner.y + LogoSide),
        ImGui::ColorConvertFloat4ToU32(ImVec4(0.96F, 0.97F, 0.98F, 1.F)), LogoSide * 0.2F);
    PaintIcon(drawList, StudioIcon::Overview, ImVec2(corner.x + LogoSide * 0.1F, corner.y + LogoSide * 0.1F),
        LogoSide * 0.8F, ImGui::ColorConvertFloat4ToU32(BackgroundSurface));
    ImGui::Dummy(ImVec2(width, LogoSide + ImGui::GetStyle().ItemSpacing.y));
    CenteredText("P P O K I T    S T U D I O", MutedText);
    ImGui::Dummy(ImVec2(width, ImGui::GetFontSize()));
    CenteredText("Open or create a project", ImGui::GetStyleColorVec4(ImGuiCol_Text), 1.F, true);
    CenteredText("A project folder holds your task, network, training and results.", MutedText);
    ImGui::Dummy(ImVec2(width, ImGui::GetFontSize() * 0.6F));
}

void StartView::DrawActions(float width)
{
    float const spacing = ImGui::GetStyle().ItemSpacing.x * 2.F;
    float const row = TileSide * 2.F + spacing;
    ImGui::SetCursorPosX(ImGui::GetCursorPosX() + std::max(0.F, (width - row) * 0.5F));
    if (IconTile("Open project", StudioIcon::Open, "Open the folder of a project (the one with project.json).",
            TileSide))
    {
        OpenFolder();
    }
    ImGui::SameLine(0.F, spacing);
    bool const newProject = IconTile("New project", StudioIcon::New,
        "Create a project that already trains, from a template (a point that moves to a target, Pong, a team, "
        "a task that needs memory), to change into your own task. Its program has to be built once.",
        TileSide);
    hotspots_.newProject = LastItemCenter();
    if (newProject)
    {
        if (creating_)
        {
            creating_ = false;
        }
        else
        {
            OpenCreateForm();
        }
    }
    ImGui::Spacing();
    CenteredText("Open an existing project folder, or create a new one.", MutedText);
}

/** @brief Opens the native folder picker, or the typed-path field where there is none. */
void StartView::OpenFolder()
{
    creating_ = false;
    if (!NativeDialogsAvailable())
    {
        typingPath_ = !typingPath_;
        return;
    }
    std::filesystem::path const start = recent_.empty() ? std::filesystem::path() : recent_.front().parent_path();
    if (std::optional<std::filesystem::path> const folder = PickFolder(start, L"Open a PPOKit project folder"))
    {
        choice_ = StartChoice{StartChoice::Kind::Open, *folder, {}};
    }
}

void StartView::DrawOpenByPath(float width)
{
    ImGui::Spacing();
    BeginPanel("open-path", ImVec2(width, ImGui::GetFrameHeightWithSpacing() + 2.F * ImGui::GetStyle().WindowPadding.y));
    ImGui::SetNextItemWidth(-ImGui::GetFontSize() * 5.F);
    bool const entered = ImGui::InputTextWithHint("##project-path", "project folder (the one with project.json)",
        pathBuffer_.data(), pathBuffer_.size(), ImGuiInputTextFlags_EnterReturnsTrue);
    ImGui::SameLine();
    if ((IconLabelButton("Open", StudioIcon::Open, "Open the project in this folder.", pathBuffer_[0] != '\0', true)
            || entered)
        && pathBuffer_[0] != '\0')
    {
        choice_ = StartChoice{StartChoice::Kind::Open, std::filesystem::path(pathBuffer_.data()), {}};
    }
    EndPanel();
}

void StartView::OpenCreateForm()
{
    creating_ = true;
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
    CopyInto(locationBuffer_, parent.string());
}

bool StartView::RequestCreate()
{
    std::string const name = nameBuffer_.data();
    if (!tools::ValidProjectName(name) || locationBuffer_[0] == '\0')
    {
        return false;
    }
    choice_ = StartChoice{StartChoice::Kind::Create, std::filesystem::path(locationBuffer_.data()), name,
        enableCurriculum_ && TemplateAt(template_).hasCurriculum, ChosenTemplate()};
    creating_ = false;
    return true;
}

/**
 * @brief One template as a card: its title, what it teaches and one sentence on the task.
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
    hotspots_.cards.push_back(ImVec2(corner.x + size.x * 0.5F, corner.y + size.y * 0.5F));
    ImDrawList& drawList = *ImGui::GetWindowDrawList();
    ImVec2 const opposite(corner.x + size.x, corner.y + size.y);
    float const rounding = ImGui::GetStyle().FrameRounding;
    drawList.AddRectFilled(corner, opposite,
        ImGui::ColorConvertFloat4ToU32(selected || hovered ? RaisedSurface : PanelSurface), rounding);
    drawList.AddRect(corner, opposite, ImGui::ColorConvertFloat4ToU32(selected ? PrimaryAccent : FrameOutline),
        rounding, 0, selected ? 2.F : 1.F);
    // The texts are drawn over the button, wrapped to the card.
    ImVec2 const padding = ImGui::GetStyle().FramePadding;
    float const wrap = size.x - 2.F * padding.x;
    float const line = ImGui::GetTextLineHeightWithSpacing();
    ImVec2 at(corner.x + padding.x, corner.y + padding.y);
    drawList.AddText(at, ImGui::GetColorU32(ImGuiCol_Text), card.title.c_str());
    at.y += line;
    drawList.AddText(ImGui::GetFont(), ImGui::GetFontSize(), at, ImGui::ColorConvertFloat4ToU32(PrimaryAccent),
        card.teaches.c_str(), nullptr, wrap);
    at.y += ImGui::CalcTextSize(card.teaches.c_str(), nullptr, false, wrap).y + ImGui::GetStyle().ItemSpacing.y;
    drawList.AddText(ImGui::GetFont(), ImGui::GetFontSize(), at, ImGui::ColorConvertFloat4ToU32(MutedText),
        card.summary.c_str(), nullptr, wrap);
    if (hovered)
    {
        ImGui::SetTooltip("%s\nppokit-new <name> --template %s writes the same project.",
            card.watchable ? "It has a world: its evaluations can be replayed in the viewer."
                           : "It has no world: nothing to replay in the viewer.",
            card.name.c_str());
    }
    ImGui::PopID();
    return clicked;
}

/** @brief The templates as rows of cards; a click selects the one the project starts from. */
void StartView::DrawTemplateCards(float width)
{
    float const spacing = ImGui::GetStyle().ItemSpacing.x;
    float const cardWidth = (width - spacing * static_cast<float>(CardColumns - 1)) / static_cast<float>(CardColumns);
    ImVec2 const size(std::max(cardWidth, ImGui::GetFontSize() * SmallestCardInEms),
        ImGui::GetTextLineHeightWithSpacing() * CardLines);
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
    ImGui::Spacing();
    float const cardRows =
        static_cast<float>((tools::ProjectTemplates().size() + CardColumns - 1) / CardColumns);
    float const height = ImGui::GetFrameHeightWithSpacing() * 7.F
        + (ImGui::GetTextLineHeightWithSpacing() * CardLines + ImGui::GetStyle().ItemSpacing.y) * cardRows
        + 2.F * ImGui::GetStyle().WindowPadding.y;
    BeginPanel("create", ImVec2(width, height));
    ImGui::TextUnformatted("Create a project");
    MutedWrapped("Choose what the project starts from: each one trains once built (its README.md says how), and "
                 "shows one thing.");
    DrawTemplateCards(ImGui::GetContentRegionAvail().x);
    MutedWrapped("Then choose a name and the folder that will contain your new project.");
    ImGui::SetNextItemWidth(ImGui::GetFontSize() * 14.F);
    ImGui::InputTextWithHint("Name", "e.g. lander", nameBuffer_.data(), nameBuffer_.size());
    HelpMark("Lowercase letters, digits and '_', starting with a letter. It names the folder and the program.");
    ImGui::TextUnformatted("Parent folder");
    ImGui::SetNextItemWidth(-ImGui::GetFontSize() * 6.F);
    ImGui::InputText("##location", locationBuffer_.data(), locationBuffer_.size());
    ItemTooltip("Folder in which the project folder is created.");
    if (NativeDialogsAvailable())
    {
        ImGui::SameLine();
        if (IconButton("browse", StudioIcon::Open, "Choose the folder"))
        {
            if (std::optional<std::filesystem::path> const folder =
                    PickFolder(std::filesystem::path(locationBuffer_.data()), L"Where to create the project"))
            {
                CopyInto(locationBuffer_, folder->string());
            }
        }
    }
    ImGui::Checkbox("Use a curriculum", &enableCurriculum_);
    HelpMark("Off: Train runs standard training on the environment as configured.\n"
             "On: Train follows stages from easy to hard (curriculum.json).\n"
             "The stages are written either way; this can be changed later in the Curriculum section.");
    std::string const name = nameBuffer_.data();
    bool const validName = tools::ValidProjectName(name);
    bool const valid = validName && locationBuffer_[0] != '\0';
    if (!validName)
        MutedWrapped("Name: start with a lowercase letter; use lowercase letters, digits or underscores.");
    else if (locationBuffer_[0] == '\0')
        MutedWrapped("Choose a parent folder to enable Create.");
    bool const create = IconLabelButton("Create", StudioIcon::New,
        valid ? "Write the project folder and open it." : "Enter a valid name and parent folder first.", valid, true);
    hotspots_.create = LastItemCenter();
    if (create)
    {
        RequestCreate();
    }
    ImGui::SameLine();
    if (ImGui::Button("Cancel"))
    {
        creating_ = false;
    }
    EndPanel();
}

void StartView::DrawRecent(float width)
{
    ImGui::Dummy(ImVec2(width, ImGui::GetFontSize()));
    IconText(StudioIcon::Recent, MutedText);
    ImGui::SameLine();
    ImGui::TextColored(MutedText, "Recent projects");
    if (recent_.empty())
    {
        MutedWrapped("The projects you open appear here.");
        return;
    }
    std::optional<std::filesystem::path> forgotten;
    for (std::filesystem::path const& folder : recent_)
    {
        ImGui::PushID(folder.string().c_str());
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
    drawList.AddText(text, ImGui::GetColorU32(ImGuiCol_Text), folder.filename().string().c_str());
    drawList.AddText(ImVec2(text.x, text.y + line), ImGui::ColorConvertFloat4ToU32(MutedText),
        folder.parent_path().string().c_str());
    ImGui::SameLine(0.F, 0.F);
    ImGui::SetCursorScreenPos(ImVec2(bottomRight.x - trash - padding, topLeft.y + (height - trash) * 0.5F));
    bool const forget = IconButton("forget", StudioIcon::Remove, "Remove from this list (the folder is not touched).");
    ImGui::SetCursorScreenPos(ImVec2(topLeft.x, bottomRight.y + ImGui::GetStyle().ItemSpacing.y));
    ImGui::Dummy(ImVec2(0.F, 0.F));
    return forget;
}

} // namespace ppokit::studio
