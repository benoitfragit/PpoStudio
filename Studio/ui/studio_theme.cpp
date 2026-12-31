// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Studio fonts, colors and shared widgets.
 */
#include "studio_theme.hpp"

#include <imgui.h>
#include <imnodes.h>
#include <implot.h>

#include <algorithm>
#include <cfloat>
#include <array>
#include <cmath>
#include <filesystem>
#include <initializer_list>
#include <string>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <Windows.h>
#endif

namespace ppokit::studio {
namespace {

constexpr float MinimumDisplayScale = 0.75F;
constexpr float MaximumDisplayScale = 3.F;
/** @brief Headings are this much larger than body text. */
constexpr float HeadingScale = 1.12F;
/** @brief Tooltips wrap after this many font sizes. */
constexpr float TooltipWidthInFonts = 32.F;
/** @brief Distance from the pointer to a tooltip, in font sizes. */
constexpr float TooltipGapInFonts = 1.5F;

/** @brief Width of the right side of the window that the game covers, and the frame that said so last (LeaveRightSide). */
float rightSide = 0.F;
int rightSideFrame = -2;
/** @brief Frame of the last tooltip that was moved: a second text for the same item goes under the first one. */
int movedTooltipFrame = -1;
/** @brief Diameter of the "?" of an explanation, in font sizes. */
constexpr float HelpMarkInEms = 1.F;
/** @brief Size of its question mark, as a share of body text. */
constexpr float HelpMarkTextScale = 0.75F;

/** @brief Rounding of frames, buttons, panels and popups, in pixels. */
constexpr float SmallRounding = 6.F;

ImFont* headingFont = nullptr;
ImFont* monoFont = nullptr;

/** @brief Path of a font in the Windows font folder, empty elsewhere or when missing. */
std::filesystem::path WindowsFont([[maybe_unused]] wchar_t const* fileName)
{
#if defined(_WIN32)
    std::array<wchar_t, MAX_PATH + 1U> windows{};
    UINT const length = GetWindowsDirectoryW(windows.data(), static_cast<UINT>(windows.size()));
    if (length == 0U || length >= windows.size())
    {
        return {};
    }
    std::filesystem::path const path = std::filesystem::path(std::wstring(windows.data(), length)) / "Fonts" / fileName;
    std::error_code error;
    return std::filesystem::is_regular_file(path, error) ? path : std::filesystem::path{};
#else
    return {};
#endif
}

/** @brief The first of `candidates` that exists (fonts of Linux distributions), empty when none. */
std::filesystem::path FirstFont(std::initializer_list<char const*> candidates)
{
    for (char const* candidate : candidates)
    {
        std::error_code error;
        if (std::filesystem::is_regular_file(candidate, error))
        {
            return candidate;
        }
    }
    return {};
}

/** @brief Body font: Segoe UI on Windows, Inter or DejaVu Sans elsewhere. */
std::filesystem::path BodyFont()
{
    std::filesystem::path const windows = WindowsFont(L"segoeui.ttf");
    if (!windows.empty())
    {
        return windows;
    }
    return FirstFont({"/usr/share/fonts/opentype/inter/Inter-Regular.otf", "/usr/share/fonts/truetype/inter/Inter-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/Library/Fonts/Arial.ttf"});
}

/** @brief Heading font: Segoe UI Semibold on Windows, Inter SemiBold or DejaVu Sans Bold elsewhere. */
std::filesystem::path HeadingFont()
{
    std::filesystem::path const windows = WindowsFont(L"seguisb.ttf");
    if (!windows.empty())
    {
        return windows;
    }
    return FirstFont({"/usr/share/fonts/opentype/inter/Inter-SemiBold.otf",
        "/usr/share/fonts/truetype/inter/Inter-SemiBold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"});
}

/** @brief Monospace font: Consolas on Windows, DejaVu or Liberation Mono elsewhere. */
std::filesystem::path MonoFont()
{
    std::filesystem::path const windows = WindowsFont(L"consola.ttf");
    if (!windows.empty())
    {
        return windows;
    }
    return FirstFont({"/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf", "/System/Library/Fonts/Menlo.ttc"});
}

ImFont* AddFont(std::filesystem::path const& path, float size, ImFontConfig const& configuration)
{
    ImGuiIO& io = ImGui::GetIO();
    if (!path.empty())
    {
        ImFontConfig copy = configuration;
        if (ImFont* const font = io.Fonts->AddFontFromFileTTF(path.string().c_str(), size, &copy))
        {
            return font;
        }
    }
    ImFontConfig fallback = configuration;
    fallback.SizePixels = size;
    return io.Fonts->AddFontDefault(&fallback);
}

/** @brief Room beside a plot, in pixels at the studio font size: half of "10000", the last label of the updates, stands out of its end. */
constexpr float PlotSidePadding = 26.F;
/** @brief The curves of every plot take the colors of the studio, in order. */
constexpr char CurveColormap[] = "ppostudio";

void StyleImPlot()
{
    if (ImPlot::GetCurrentContext() == nullptr)
    {
        return;
    }
    ImPlotStyle& plot = ImPlot::GetStyle();
    plot.LineWeight = 1.8F;
    plot.PlotPadding = ImVec2(PlotSidePadding, 10.F);
    plot.PlotBorderSize = 0.F;
    // A curve or a threshold at the very top or bottom of its range stays off the frame.
    plot.FitPadding = ImVec2(0.F, 0.08F);
    plot.Colors[ImPlotCol_PlotBg] = BackgroundSurface;
    plot.Colors[ImPlotCol_FrameBg] = PanelSurface;
    plot.Colors[ImPlotCol_LegendBg] = ImVec4(PanelSurface.x, PanelSurface.y, PanelSurface.z, 0.92F);
    plot.Colors[ImPlotCol_LegendBorder] = ImVec4(0.F, 0.F, 0.F, 0.F);
    plot.Colors[ImPlotCol_AxisGrid] = Hairline;
    ImPlotColormap const known = ImPlot::GetColormapIndex(CurveColormap);
    plot.Colormap = known >= 0 ? known : ImPlot::AddColormap(CurveColormap, CurveColors.data(), static_cast<int>(CurveColors.size()));
}

void StyleImNodes()
{
    if (ImNodes::GetCurrentContext() == nullptr)
    {
        return;
    }
    ImNodesStyle& nodes = ImNodes::GetStyle();
    nodes.NodeCornerRounding = SmallRounding;
    nodes.NodePadding = ImVec2(10.F, 7.F);
    nodes.NodeBorderThickness = 1.F;
    nodes.LinkThickness = 2.4F;
    nodes.PinCircleRadius = 4.5F;
    nodes.GridSpacing = 28.F;
    unsigned int* colors = nodes.Colors;
    colors[ImNodesCol_GridBackground] = ImGui::ColorConvertFloat4ToU32(BackgroundSurface);
    colors[ImNodesCol_GridLine] = IM_COL32(86, 102, 126, 38);
    colors[ImNodesCol_NodeBackground] = ImGui::ColorConvertFloat4ToU32(RaisedSurface);
    colors[ImNodesCol_NodeBackgroundHovered] = IM_COL32(32, 44, 62, 255);
    colors[ImNodesCol_NodeBackgroundSelected] = IM_COL32(30, 52, 78, 255);
    colors[ImNodesCol_NodeOutline] = IM_COL32(86, 102, 126, 90);
    colors[ImNodesCol_TitleBar] = IM_COL32(43, 55, 69, 255);
    colors[ImNodesCol_TitleBarHovered] = IM_COL32(55, 70, 86, 255);
    // Dark enough for the light name and the muted kind written on it.
    colors[ImNodesCol_TitleBarSelected] = ImGui::ColorConvertFloat4ToU32(
        ImVec4(PrimaryAccent.x * 0.4F, PrimaryAccent.y * 0.4F, PrimaryAccent.z * 0.4F, 1.F));
    colors[ImNodesCol_Link] = ImGui::ColorConvertFloat4ToU32(
        ImVec4(PrimaryAccent.x, PrimaryAccent.y, PrimaryAccent.z, 0.75F));
    colors[ImNodesCol_LinkHovered] = ImGui::ColorConvertFloat4ToU32(PrimaryAccent);
    colors[ImNodesCol_LinkSelected] = IM_COL32(255, 255, 255, 255);
    colors[ImNodesCol_Pin] = ImGui::ColorConvertFloat4ToU32(PrimaryAccent);
    colors[ImNodesCol_PinHovered] = IM_COL32(255, 255, 255, 255);
    colors[ImNodesCol_BoxSelector] = IM_COL32(109, 183, 255, 40);
    colors[ImNodesCol_BoxSelectorOutline] = IM_COL32(109, 183, 255, 160);
    // The small map: its blocks lighter than its ground, what is selected in the accent.
    ImU32 const mapGround = ImGui::ColorConvertFloat4ToU32(PanelSurface);
    ImU32 const mapLine = ImGui::ColorConvertFloat4ToU32(FrameOutline);
    ImU32 const mapDetail = ImGui::ColorConvertFloat4ToU32(FaintText);
    ImU32 const mapSelected = ImGui::ColorConvertFloat4ToU32(PrimaryAccent);
    colors[ImNodesCol_MiniMapBackground] = mapGround;
    colors[ImNodesCol_MiniMapBackgroundHovered] = mapGround;
    colors[ImNodesCol_MiniMapOutline] = mapLine;
    colors[ImNodesCol_MiniMapOutlineHovered] = mapDetail;
    colors[ImNodesCol_MiniMapNodeBackground] = mapLine;
    colors[ImNodesCol_MiniMapNodeBackgroundHovered] = mapDetail;
    colors[ImNodesCol_MiniMapNodeBackgroundSelected] = mapSelected;
    colors[ImNodesCol_MiniMapNodeOutline] = mapLine;
    colors[ImNodesCol_MiniMapLink] = mapDetail;
    colors[ImNodesCol_MiniMapLinkSelected] = mapSelected;
    colors[ImNodesCol_MiniMapCanvas] = IM_COL32(86, 102, 126, 24);
    colors[ImNodesCol_MiniMapCanvasOutline] = mapDetail;
}

} // namespace

void LoadStudioFonts(float displayScale)
{
    float const scale = std::isfinite(displayScale) ? std::clamp(displayScale, MinimumDisplayScale, MaximumDisplayScale)
                                                    : 1.F;
    float const size = std::ceil(StudioFontSize * scale);
    ImFontConfig configuration;
    configuration.OversampleH = 2;
    configuration.OversampleV = 1;
    configuration.PixelSnapH = false;
    ImFont* const body = AddFont(BodyFont(), size, configuration);
    ImGui::GetIO().FontDefault = body;
    std::filesystem::path const semibold = HeadingFont();
    headingFont = semibold.empty() ? body : AddFont(semibold, std::ceil(size * HeadingScale), configuration);
    std::filesystem::path const mono = MonoFont();
    monoFont = mono.empty() ? body : AddFont(mono, size, configuration);
}

void ApplyStudioTheme()
{
    ImGuiStyle& style = ImGui::GetStyle();
    style.WindowRounding = SmallRounding;
    style.ChildRounding = SmallRounding;
    style.FrameRounding = SmallRounding;
    style.PopupRounding = SmallRounding;
    style.ScrollbarRounding = SmallRounding;
    style.GrabRounding = SmallRounding;
    style.TabRounding = SmallRounding;
    style.WindowPadding = ImVec2(14.F, 14.F);
    style.FramePadding = ImVec2(10.F, 7.F);
    style.ItemSpacing = ImVec2(10.F, 8.F);
    style.ItemInnerSpacing = ImVec2(8.F, 6.F);
    style.IndentSpacing = 20.F;
    style.ScrollbarSize = 11.F;
    style.GrabMinSize = 14.F;
    style.DisabledAlpha = 0.62F;
    style.WindowBorderSize = 0.F;
    style.ChildBorderSize = 0.F;
    style.FrameBorderSize = 1.F;
    style.PopupBorderSize = 1.F;
    style.TabBorderSize = 0.F;
    style.TabBarBorderSize = 1.F;
    style.SeparatorTextBorderSize = 1.F;

    // Areas are separated by one-pixel lines; the accent marks what is selected or primary.
    ImVec4 const primary = PrimaryAccent;
    ImVec4 const transparent(0.F, 0.F, 0.F, 0.F);
    ImVec4* colors = style.Colors;
    colors[ImGuiCol_Text] = ImVec4(0.925F, 0.953F, 0.992F, 1.F);
    colors[ImGuiCol_TextDisabled] = MutedText;
    colors[ImGuiCol_WindowBg] = BackgroundSurface;
    colors[ImGuiCol_ChildBg] = PanelSurface;
    colors[ImGuiCol_PopupBg] = ImVec4(PanelSurface.x, PanelSurface.y, PanelSurface.z, 0.98F);
    colors[ImGuiCol_Border] = FrameOutline;
    colors[ImGuiCol_BorderShadow] = transparent;
    colors[ImGuiCol_FrameBg] = BackgroundSurface;
    colors[ImGuiCol_FrameBgHovered] = ImVec4(primary.x, primary.y, primary.z, 0.18F);
    colors[ImGuiCol_FrameBgActive] = ImVec4(primary.x, primary.y, primary.z, 0.27F);
    colors[ImGuiCol_TitleBg] = BackgroundSurface;
    colors[ImGuiCol_TitleBgActive] = PanelSurface;
    colors[ImGuiCol_MenuBarBg] = BackgroundSurface;
    colors[ImGuiCol_ScrollbarBg] = ImVec4(BackgroundSurface.x, BackgroundSurface.y, BackgroundSurface.z, 0.18F);
    colors[ImGuiCol_ScrollbarGrab] = ImVec4(0.337F, 0.4F, 0.494F, 0.42F);
    colors[ImGuiCol_ScrollbarGrabHovered] = ImVec4(primary.x, primary.y, primary.z, 0.5F);
    colors[ImGuiCol_ScrollbarGrabActive] = primary;
    colors[ImGuiCol_CheckMark] = primary;
    colors[ImGuiCol_SliderGrab] = primary;
    colors[ImGuiCol_SliderGrabActive] = primary;
    // An ordinary button is an outline; only the main action of a bar is filled (AccentButton).
    colors[ImGuiCol_Button] = transparent;
    colors[ImGuiCol_ButtonHovered] = RaisedSurface;
    colors[ImGuiCol_ButtonActive] = ImVec4(primary.x, primary.y, primary.z, 0.2F);
    colors[ImGuiCol_Header] = ImVec4(primary.x, primary.y, primary.z, 0.2F);
    colors[ImGuiCol_HeaderHovered] = ImVec4(primary.x, primary.y, primary.z, 0.26F);
    colors[ImGuiCol_HeaderActive] = ImVec4(primary.x, primary.y, primary.z, 0.34F);
    colors[ImGuiCol_Separator] = Hairline;
    colors[ImGuiCol_SeparatorHovered] = primary;
    colors[ImGuiCol_SeparatorActive] = primary;
    colors[ImGuiCol_ResizeGrip] = ImVec4(primary.x, primary.y, primary.z, 0.24F);
    colors[ImGuiCol_ResizeGripHovered] = ImVec4(primary.x, primary.y, primary.z, 0.62F);
    colors[ImGuiCol_ResizeGripActive] = primary;
    // Tabs are plain words on the page; the selected one carries the accent line.
    colors[ImGuiCol_Tab] = transparent;
    colors[ImGuiCol_TabHovered] = RaisedSurface;
    colors[ImGuiCol_TabSelected] = RaisedSurface;
    colors[ImGuiCol_TabSelectedOverline] = primary;
    colors[ImGuiCol_TabDimmed] = transparent;
    colors[ImGuiCol_TabDimmedSelected] = transparent;
    colors[ImGuiCol_TableHeaderBg] = transparent;
    colors[ImGuiCol_TableRowBg] = transparent;
    colors[ImGuiCol_TableRowBgAlt] = transparent;
    colors[ImGuiCol_TableBorderLight] = Hairline;
    colors[ImGuiCol_TableBorderStrong] = Hairline;
    colors[ImGuiCol_TextLink] = primary;
    colors[ImGuiCol_TextSelectedBg] = ImVec4(primary.x, primary.y, primary.z, 0.3F);
    colors[ImGuiCol_NavCursor] = primary;
    colors[ImGuiCol_DragDropTarget] = primary;
    colors[ImGuiCol_ModalWindowDimBg] = ImVec4(0.F, 0.F, 0.F, 0.58F);
    StyleImPlot();
    StyleImNodes();
}

ImVec4 HealthColor(editor::Health health) noexcept
{
    switch (health)
    {
    case editor::Health::Good:
        return ImVec4(0.533F, 0.722F, 0.678F, 1.F);
    case editor::Health::Watch:
    case editor::Health::Problem:
        return ImVec4(0.84F, 0.72F, 0.49F, 1.F);
    case editor::Health::Unknown:
        break;
    }
    return MutedText;
}

void PushMonoFont()
{
    // The size stays the current one. Without a loaded font (headless tests) ImGui keeps the
    // current font, and PopMonoFont stays balanced.
    ImGui::PushFont(monoFont, 0.F);
}

void PopMonoFont()
{
    ImGui::PopFont();
}

void MonoText(char const* text, ImVec4 color)
{
    PushMonoFont();
    ImGui::TextColored(color, "%s", text);
    PopMonoFont();
}

void PushTitleFont(float scale)
{
    // Without a loaded heading font (headless tests) ImGui keeps the current font.
    ImGui::PushFont(headingFont, ImGui::GetStyle().FontSizeBase * scale);
}

void PopTitleFont()
{
    ImGui::PopFont();
}

void TitleText(char const* text, float scale)
{
    PushTitleFont(scale);
    ImGui::TextUnformatted(text);
    PopTitleFont();
}

bool AccentButton(char const* label)
{
    // The full accent at rest, as Train: a darker one reads as a button that cannot be clicked.
    ImVec4 const accent = PrimaryAccent;
    ImGui::PushStyleColor(ImGuiCol_Button, accent);
    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(accent.x * 0.88F, accent.y * 0.88F, accent.z * 0.88F, 1.F));
    ImGui::PushStyleColor(ImGuiCol_ButtonActive, ImVec4(accent.x * 0.72F, accent.y * 0.72F, accent.z * 0.72F, 1.F));
    ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(0.02F, 0.05F, 0.1F, 1.F));
    bool const pressed = ImGui::Button(label);
    ImGui::PopStyleColor(4);
    return pressed;
}

void LeaveRightSide(float width)
{
    rightSide = width;
    rightSideFrame = ImGui::GetFrameCount();
}

float RightSideTaken()
{
    // A page that is no longer drawn has nothing on its right any more.
    return ImGui::GetFrameCount() - rightSideFrame <= 1 ? rightSide : 0.F;
}

/** @brief Moves the next tooltip to the left, when a part of it would be under the game. */
static void KeepTooltipInSight(char const* text)
{
    float const taken = RightSideTaken();
    if (taken <= 0.F || movedTooltipFrame == ImGui::GetFrameCount()) return;
    ImGuiViewport const& viewport = *ImGui::GetMainViewport();
    ImVec2 const pointer = ImGui::GetMousePos();
    ImVec2 const padding = ImGui::GetStyle().WindowPadding;
    ImVec2 const lines = ImGui::CalcTextSize(text, nullptr, false, ImGui::GetFontSize() * TooltipWidthInFonts);
    float const gap = ImGui::GetFontSize() * TooltipGapInFonts;
    float const width = lines.x + 2.F * padding.x;
    float const end = viewport.WorkPos.x + viewport.WorkSize.x - taken;
    if (pointer.x >= end || pointer.x + gap + width <= end) return;
    float const lowest = viewport.WorkPos.y + viewport.WorkSize.y - lines.y - 2.F * padding.y;
    ImGui::SetNextWindowPos(ImVec2(std::max(viewport.WorkPos.x, end - width), std::min(pointer.y + gap, lowest)));
    movedTooltipFrame = ImGui::GetFrameCount();
}

void ItemTooltip(char const* text, ImGuiHoveredFlags hoverFlags)
{
    if (text == nullptr || text[0] == '\0'
        || !ImGui::IsItemHovered(hoverFlags | ImGuiHoveredFlags_AllowWhenDisabled))
    {
        return;
    }
    KeepTooltipInSight(text);
    ImGui::BeginTooltip();
    ImGui::PushTextWrapPos(ImGui::GetFontSize() * TooltipWidthInFonts);
    ImGui::TextUnformatted(text);
    ImGui::PopTextWrapPos();
    ImGui::EndTooltip();
}

void HelpMark(char const* help)
{
    ImVec2 const minimum = ImGui::GetItemRectMin();
    float const middle = (minimum.y + ImGui::GetItemRectMax().y) * 0.5F;
    float const diameter = ImGui::GetFontSize() * HelpMarkInEms;
    ImGui::SameLine();
    ImVec2 const corner = ImGui::GetCursorScreenPos();
    ImVec2 const center(corner.x + diameter * 0.5F, middle);
    ImGui::Dummy(ImVec2(diameter, ImGui::GetTextLineHeight()));
    ImVec2 const half(diameter * 0.5F, diameter * 0.5F);
    bool const hovered = ImGui::IsMouseHoveringRect(ImVec2(center.x - half.x, center.y - half.y),
        ImVec2(center.x + half.x, center.y + half.y));
    ImU32 const color = ImGui::GetColorU32(hovered ? MutedText : FaintText);
    ImDrawList& drawList = *ImGui::GetWindowDrawList();
    drawList.AddCircle(center, half.x, color);
    float const size = ImGui::GetFontSize() * HelpMarkTextScale;
    ImVec2 const text = ImGui::GetFont()->CalcTextSizeA(size, FLT_MAX, 0.F, "?");
    drawList.AddText(ImGui::GetFont(), size, ImVec2(center.x - text.x * 0.5F, center.y - text.y * 0.5F), color, "?");
    if (help != nullptr) ItemTooltip(help, ImGuiHoveredFlags_None);
}

void FaintLine(char const* text)
{
    ImGui::PushStyleColor(ImGuiCol_Text, FaintText);
    ImGui::TextUnformatted(text);
    ImGui::PopStyleColor();
}

void MutedWrapped(char const* text)
{
    ImGui::PushStyleColor(ImGuiCol_Text, MutedText);
    ImGui::TextWrapped("%s", text);
    ImGui::PopStyleColor();
}

bool ToggleChip(char const* label, bool selected, char const* tooltip)
{
    ImVec4 const fill = selected ? ImVec4(PrimaryAccent.x, PrimaryAccent.y, PrimaryAccent.z, 0.22F) : PanelSurface;
    ImGui::PushStyleColor(ImGuiCol_Button, fill);
    ImGui::PushStyleColor(ImGuiCol_Text, selected ? PrimaryAccent : MutedText);
    bool const pressed = ImGui::Button(label);
    ImGui::PopStyleColor(2);
    ItemTooltip(tooltip);
    return pressed;
}

bool BeginPanel(char const* id, ImVec2 size)
{
    ImGui::PushStyleVar(ImGuiStyleVar_ChildBorderSize, 1.F);
    ImGui::PushStyleColor(ImGuiCol_ChildBg, PanelSurface);
    bool const open = ImGui::BeginChild(id, size, ImGuiChildFlags_Borders | ImGuiChildFlags_AlwaysUseWindowPadding);
    ImGui::PopStyleColor();
    ImGui::PopStyleVar();
    return open;
}

void EndPanel()
{
    ImGui::EndChild();
}

void CenteredText(char const* text, ImVec4 color, float scale, bool heading)
{
    ImFont* const font = heading && headingFont != nullptr ? headingFont : ImGui::GetFont();
    ImGui::PushFont(font, ImGui::GetStyle().FontSizeBase * scale * (heading ? HeadingScale : 1.F));
    float const width = ImGui::CalcTextSize(text).x;
    ImGui::SetCursorPosX(ImGui::GetCursorPosX() + std::max(0.F, (ImGui::GetContentRegionAvail().x - width) * 0.5F));
    ImGui::TextColored(color, "%s", text);
    ImGui::PopFont();
}

} // namespace ppokit::studio
