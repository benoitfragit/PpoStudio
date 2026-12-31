// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Look of the PPOKit studio: Segoe UI and a monospace font for figures, dark surfaces
 *        separated by one-pixel lines, small rounding and a single accent (steel blue). Green
 *        says "fine" and amber "look at this"; red only marks a computer that cannot be used. Plus the small widgets
 *        every view uses (headings, help markers, buttons).
 */
#pragma once

#include "ppokit/editor/run_health.hpp"

#include <imgui.h>

#include <array>

namespace ppokit::studio {

/**
 * @brief Loads the studio fonts: Segoe UI (body), Segoe UI Semibold (headings) and Consolas
 *        (figures and identifiers) on Windows, their usual equivalents or ImGui's default
 *        font elsewhere. Call between font-atlas setup calls
 *        (rlImGuiBeginInitImGui / rlImGuiEndInitImGui), once.
 * @param displayScale Monitor scale (1 = 96 dpi), clamped to [0.75, 3].
 */
void LoadStudioFonts(float displayScale);

/** @brief Colors, rounding and spacing of the studio; also styles ImPlot and imnodes when present. */
void ApplyStudioTheme();

/** @brief Pixel size of body text at scale 1. */
inline constexpr float StudioFontSize = 17.F;

/** @brief The only accent of the studio: steel blue. */
inline constexpr ImVec4 PrimaryAccent{0.58F, 0.70F, 0.82F, 1.F};
/** @brief Muted text for secondary information. */
inline constexpr ImVec4 MutedText{0.65F, 0.714F, 0.804F, 1.F};
/** @brief Fainter text: captions of groups, units, the technical name under a plain question. */
inline constexpr ImVec4 FaintText{0.557F, 0.608F, 0.678F, 1.F};
/** @brief The dot of another computer that cannot be used: away, or not the same PPOStudio. */
inline constexpr ImVec4 UnavailableRed{0.88F, 0.42F, 0.40F, 1.F};
/** @brief Raised surface: the hovered or selected entry of a list, a pressed button. */
inline constexpr ImVec4 RaisedSurface{0.110F, 0.129F, 0.161F, 1.F};
/** @brief Panel surface: the menu, the cards, side panels. */
inline constexpr ImVec4 PanelSurface{0.059F, 0.071F, 0.092F, 1.F};
/** @brief Background of the window. */
inline constexpr ImVec4 BackgroundSurface{0.035F, 0.043F, 0.059F, 1.F};
/** @brief One-pixel line between two areas or two sections. */
inline constexpr ImVec4 Hairline{0.125F, 0.149F, 0.184F, 1.F};
/** @brief One-pixel outline of a button or a field. */
inline constexpr ImVec4 FrameOutline{0.184F, 0.216F, 0.259F, 1.F};

/** @brief Colors of the curves of a plot and of the parts of a bar, in their order: the accent alone, then hues far apart. */
inline constexpr std::array<ImVec4, 8> CurveColors{PrimaryAccent, ImVec4{0.45F, 0.74F, 0.53F, 1.F}, ImVec4{0.89F, 0.69F, 0.38F, 1.F},
    ImVec4{0.66F, 0.56F, 0.84F, 1.F}, ImVec4{0.86F, 0.47F, 0.47F, 1.F}, ImVec4{0.40F, 0.74F, 0.76F, 1.F}, ImVec4{0.86F, 0.58F, 0.74F, 1.F},
    ImVec4{0.74F, 0.70F, 0.55F, 1.F}};

/**
 * @brief Color of a verdict: green when fine, amber when something is to watch or to fix,
 *        muted when unknown. A problem is amber too: the sentence beside it says how serious it is.
 */
ImVec4 HealthColor(editor::Health health) noexcept;

/** @brief Switches to the monospace font, for figures and identifiers; closed by PopMonoFont. */
void PushMonoFont();
/** @brief Closes PushMonoFont. */
void PopMonoFont();
/** @brief One line of text in the monospace font. */
void MonoText(char const* text, ImVec4 color);

/** @brief Switches to the heading font, for a title drawn otherwise than by TitleText; closed by PopTitleFont. */
void PushTitleFont(float scale = 1.F);
/** @brief Closes PushTitleFont. */
void PopTitleFont();

/**
 * @brief One line of text in the heading font.
 * @param text Text, one line.
 * @param scale Size factor (1 = the size of body text).
 */
void TitleText(char const* text, float scale = 1.F);

/** @brief Filled primary button for the main action of a panel. */
bool AccentButton(char const* label);

/**
 * @brief One choice of a segmented control: tinted and accented when selected.
 * @param label Visible text (also the ImGui identifier).
 * @param selected True for the current choice.
 * @param tooltip Explanation on hover.
 * @return True when clicked.
 */
bool ToggleChip(char const* label, bool selected, char const* tooltip);

/**
 * @brief Keeps the dialogs and the tooltips out of the right side of the window, which the game covers during a training.
 * @details Said again in each frame: they have the whole window otherwise.
 * @param width Width of that side, in pixels; 0 for none.
 */
void LeaveRightSide(float width);

/** @brief Width of that side, in pixels. */
float RightSideTaken();

/**
 * @brief Wrapped tooltip on the last item, with a short hover delay by default.
 * @param text Explanation, or nullptr for no tooltip.
 * @param hoverFlags Hover policy; ImGuiHoveredFlags_None shows help immediately.
 */
void ItemTooltip(char const* text,
    ImGuiHoveredFlags hoverFlags = ImGuiHoveredFlags_DelayShort | ImGuiHoveredFlags_NoSharedDelay);

/**
 * @brief A small "?" on the line of the item drawn last: the explanation is its tooltip, so
 *        that the page shows values and not sentences.
 * @param help The explanation; nullptr draws the mark only, for a caller with a richer tooltip.
 */
void HelpMark(char const* help);

/** @brief One line of faint text: a caption, a unit. */
void FaintLine(char const* text);

/** @brief Muted wrapped text. */
void MutedWrapped(char const* text);

/**
 * @brief Opens a framed panel: panel surface, a one-pixel border and inner padding.
 * @param id ImGui identifier.
 * @param size Size as for ImGui::BeginChild (0 = fill, negative = leave that much).
 * @return What ImGui::BeginChild returned; EndPanel must be called in every case.
 */
bool BeginPanel(char const* id, ImVec2 size);

/** @brief Closes a panel opened by BeginPanel. */
void EndPanel();

/**
 * @brief Text centered in the available width, at `scale` times the current font size.
 * @param text Text, one line.
 * @param color Text color.
 * @param scale Size factor (1 = current font size).
 * @param heading True uses the heading font.
 */
void CenteredText(char const* text, ImVec4 color, float scale = 1.F, bool heading = false);

} // namespace ppokit::studio
