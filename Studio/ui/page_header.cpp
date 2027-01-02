// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Drawing of the header of a page (documented in the header).
 */
#include "page_header.hpp"

#include "studio_theme.hpp"
#include "view_layout.hpp"

#include <algorithm>
#include <utility>

namespace ppokit::studio {
namespace {

/** @brief Size of the name of a page and of its tabs, as a share of body text. */
constexpr float PageNameScale = 1.18F;
/** @brief Room between two tabs of a page, in font sizes. */
constexpr float PageTabGapInEms = 1.4F;
/** @brief Thickness of the line under the tab shown, in font sizes. */
constexpr float PageTabLineInEms = 0.13F;
/** @brief Radius of the dot of a page, in text lines. */
constexpr float PageMarkInLines = 0.18F;
/** @brief Identifier of the menu of the rare actions. */
constexpr char MenuId[] = "page-menu";

/** @brief Middle of each action of the header drawn last (ViewActionCenter). */
std::vector<ImVec2> lastActionCenters;
/** @brief Middle of their arrows (ViewActionChoiceCenter), and the one clicked. */
std::vector<ImVec2> lastChoiceCenters;
std::optional<std::size_t> choiceClicked;
/** @brief Tabs of the next header (SetPageTabs), the one shown, the one clicked and where they were drawn. */
std::vector<PageTab> pageTabs;
std::size_t pageTabShown = 0;
std::optional<std::size_t> pageTabClicked;
std::vector<ImVec2> pageTabCenters;

/** @brief Width of the actions of a header, with its note, its menu and the spacing between them. */
float ActionsWidth(std::vector<ViewAction> const& actions, char const* note)
{
    float const spacing = ImGui::GetStyle().ItemSpacing.x;
    float width = note != nullptr ? ImGui::CalcTextSize(note).x + spacing : 0.F;
    bool menu = false;
    for (ViewAction const& action : actions)
    {
        if (action.place == ViewAction::Place::Header) width += ViewActionWidth(action) + (action.choice ? SplitArrowWidth() : 0.F) + spacing;
        menu = menu || action.place == ViewAction::Place::Menu;
    }
    if (menu) width += ImGui::GetFrameHeight() + spacing;
    return std::max(0.F, width - spacing);
}

/** @brief The actions as they fit in `room` pixels: the last buttons go to the menu, but the filled one, which is the one to press. */
std::vector<ViewAction> FittingActions(std::vector<ViewAction> actions, char const* note, float room)
{
    while (ActionsWidth(actions, note) > room)
    {
        auto const last = std::find_if(actions.rbegin(), actions.rend(),
            [](ViewAction const& action) { return action.place == ViewAction::Place::Header && !action.emphasized; });
        if (last == actions.rend()) break;
        last->place = ViewAction::Place::Menu;
    }
    return actions;
}

/** @brief The "..." button and the actions behind it. @return The one chosen, if any. */
std::optional<std::size_t> DrawMenu(std::vector<ViewAction> const& actions)
{
    if (IconButton("page-more", StudioIcon::More, "More")) ImGui::OpenPopup(MenuId);
    ImVec2 const center = ItemCenter();
    ImVec2 const corner(ImGui::GetItemRectMax().x, ImGui::GetItemRectMax().y);
    std::size_t index = 0;
    for (ViewAction const& action : actions)
    {
        if (action.place == ViewAction::Place::Menu) lastActionCenters[index] = center;
        ++index;
    }
    // Its right edge is the one of the button: the menu stays over the page.
    ImGui::SetNextWindowPos(corner, ImGuiCond_Appearing, ImVec2(1.F, 0.F));
    if (!ImGui::BeginPopup(MenuId)) return std::nullopt;
    std::optional<std::size_t> chosen;
    index = 0;
    for (ViewAction const& action : actions)
    {
        if (action.place == ViewAction::Place::Menu)
        {
            if (ImGui::MenuItem(action.label, nullptr, false, action.enabled)) chosen = index;
            ItemTooltip(action.tooltip);
        }
        ++index;
    }
    ImGui::EndPopup();
    return chosen;
}

/**
 * @brief One tab: its name, a line under the one shown, and its dot. The last item is then the tab with its dot.
 * @return Right end of the name: a dot that appears does not move the next tab.
 */
float DrawPageTab(std::size_t index)
{
    PageTab const& tab = pageTabs[index];
    bool const shown = index == pageTabShown;
    float const em = ImGui::GetFontSize();
    ImGui::PushFont(nullptr, ImGui::GetStyle().FontSizeBase * PageNameScale);
    ImVec2 const text = ImGui::CalcTextSize(tab.label.c_str());
    ImGui::PopFont();
    float const mark = tab.mark == PageMark::None ? 0.F : em;
    ImVec2 const corner = ImGui::GetCursorScreenPos();
    ImVec2 const size(text.x + mark, HeaderHeight());
    ImGui::PushID("page-tab");
    if (ImGui::InvisibleButton(tab.label.c_str(), size)) pageTabClicked = index;
    ImGui::PopID();
    bool const hovered = ImGui::IsItemHovered();
    ItemTooltip(tab.help.c_str(), tab.mark == PageMark::Problem ? ImGuiHoveredFlags_None : ImGuiHoveredFlags_ForTooltip);
    pageTabCenters[index] = ImVec2(corner.x + size.x * 0.5F, corner.y + size.y * 0.5F);
    // Drawn as text of the window: the names of the pages can be read and copied like any other.
    ImGui::PushFont(nullptr, ImGui::GetStyle().FontSizeBase * PageNameScale);
    ImGui::SetCursorScreenPos(ImVec2(corner.x, corner.y + (size.y - text.y) * 0.5F));
    ImGui::TextColored(shown || hovered ? ImGui::GetStyleColorVec4(ImGuiCol_Text) : MutedText, "%s", tab.label.c_str());
    ImGui::PopFont();
    if (shown)
    {
        ImGui::GetWindowDrawList()->AddRectFilled(ImVec2(corner.x, corner.y + size.y - em * PageTabLineInEms),
            ImVec2(corner.x + text.x, corner.y + size.y), ImGui::GetColorU32(PrimaryAccent));
    }
    DrawPageMark(tab.mark, ImVec2(corner.x + size.x - em * 0.3F, pageTabCenters[index].y));
    ImGui::SetCursorScreenPos(corner);
    ImGui::Dummy(size);
    return corner.x + text.x;
}

/** @brief The name of a page, or the tabs of its menu entry, then the "?" of its purpose. */
void DrawTitle(char const* title, char const* purpose)
{
    ImGui::BeginGroup();
    pageTabCenters.assign(pageTabs.size(), ImVec2(0.F, 0.F));
    ImVec2 const start = ImGui::GetCursorScreenPos();
    if (pageTabs.empty())
    {
        // Its text stands where the one of a tab does: the name does not jump from page to page.
        float const text = ImGui::GetStyle().FontSizeBase * PageNameScale * ImGui::GetStyle().FontScaleDpi;
        ImGui::SetCursorScreenPos(ImVec2(start.x, start.y + (HeaderHeight() - text) * 0.5F));
        TitleText(title, PageNameScale);
    }
    float nameEnd = 0.F;
    for (std::size_t index = 0; index < pageTabs.size(); ++index)
    {
        if (index != 0) ImGui::SetCursorScreenPos(ImVec2(nameEnd + ImGui::GetFontSize() * PageTabGapInEms, start.y));
        nameEnd = DrawPageTab(index);
    }
    if (purpose != nullptr && purpose[0] != '\0') HelpMark(purpose);
    ImGui::EndGroup();
}

} // namespace

float HeaderHeight()
{
    return ImGui::GetFrameHeight();
}

float ViewActionWidth(ViewAction const& action)
{
    return action.icon ? IconLabelButtonWidth(action.label) : ButtonWidth(action.label);
}

bool DrawViewAction(ViewAction const& action)
{
    if (action.icon) return IconLabelButton(action.label, *action.icon, action.tooltip, action.enabled, action.emphasized);
    ImGui::BeginDisabled(!action.enabled);
    bool const pressed = action.emphasized && action.enabled ? AccentButton(action.label) : ImGui::Button(action.label);
    ImGui::EndDisabled();
    ItemTooltip(action.tooltip);
    return pressed && action.enabled;
}

void DrawPageMark(PageMark mark, ImVec2 center)
{
    if (mark == PageMark::None) return;
    ImDrawList& drawList = *ImGui::GetWindowDrawList();
    float const radius = ImGui::GetTextLineHeight() * PageMarkInLines;
    if (mark == PageMark::Unsaved) drawList.AddCircle(center, radius, ImGui::GetColorU32(MutedText));
    else drawList.AddCircleFilled(center, radius,
            ImGui::GetColorU32(HealthColor(mark == PageMark::Problem ? editor::Health::Watch : editor::Health::Good)));
}

void SetPageTabs(std::vector<PageTab> tabs, std::size_t shown)
{
    pageTabs = std::move(tabs);
    pageTabShown = shown;
    pageTabClicked.reset();
    pageTabCenters.clear();
}

std::optional<std::size_t> TakePageTab()
{
    pageTabs.clear();
    return std::exchange(pageTabClicked, std::nullopt);
}

ImVec2 PageTabCenter(std::size_t index)
{
    return index < pageTabCenters.size() ? pageTabCenters[index] : ImVec2(0.F, 0.F);
}

std::optional<std::size_t> ViewHeader(char const* title, char const* purpose,
    std::initializer_list<ViewAction> actions, char const* note)
{
    ImVec2 const start = ImGui::GetCursorScreenPos();
    float const available = ImGui::GetContentRegionAvail().x;
    DrawTitle(title, purpose);
    float const titleWidth = ImGui::GetItemRectSize().x;
    std::optional<std::size_t> clicked;
    lastActionCenters.assign(actions.size(), ImVec2(0.F, 0.F));
    lastChoiceCenters.assign(actions.size(), ImVec2(0.F, 0.F));
    choiceClicked.reset();
    float const room = available - titleWidth - ImGui::GetStyle().ItemSpacing.x;
    std::vector<ViewAction> shown = FittingActions(actions, note, room);
    float const width = ActionsWidth(shown, note);
    if (width > 0.F)
    {
        // Beside the title; under it on a window too narrow for the least of them.
        if (width <= room) ImGui::SetCursorScreenPos(ImVec2(start.x + available - width, start.y));
        else shown = FittingActions(actions, note, available);
        bool first = true;
        auto const next = [&first] { if (!std::exchange(first, false)) ImGui::SameLine(); };
        if (note != nullptr)
        {
            next();
            ImGui::AlignTextToFramePadding();
            FaintLine(note);
        }
        std::size_t index = 0;
        for (ViewAction const& action : shown)
        {
            if (action.place == ViewAction::Place::Header)
            {
                next();
                if (action.choice && action.icon)
                {
                    SplitClick const click = SplitIconLabelButton(action.label, *action.icon, action.tooltip, action.choice, action.enabled,
                        lastChoiceCenters[index]);
                    if (click == SplitClick::Button) clicked = index;
                    else if (click == SplitClick::Arrow) choiceClicked = index;
                }
                else if (DrawViewAction(action)) clicked = index;
                lastActionCenters[index] = ItemCenter();
                if (action.choice) lastActionCenters[index].x -= SplitArrowWidth() * 0.5F;
            }
            ++index;
        }
        if (std::any_of(shown.begin(), shown.end(), [](ViewAction const& action) { return action.place == ViewAction::Place::Menu; }))
        {
            next();
            if (auto const chosen = DrawMenu(shown)) clicked = chosen;
        }
    }
    ImGui::Spacing();
    return clicked;
}

ImVec2 ViewActionCenter(std::size_t index)
{
    return index < lastActionCenters.size() ? lastActionCenters[index] : ImVec2(0.F, 0.F);
}

std::optional<std::size_t> ViewActionChoice() noexcept
{
    return choiceClicked;
}

ImVec2 ViewActionChoiceCenter(std::size_t index)
{
    return index < lastChoiceCenters.size() ? lastChoiceCenters[index] : ImVec2(0.F, 0.F);
}

} // namespace ppokit::studio
