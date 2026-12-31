// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief How a page is laid out: one reading column, its header, its cards, and sentences that say a state in plain words.
 * @details A page reads from top to bottom in one column. Its header says what it is and holds its actions
 * (page_header.hpp); each subject has its card (card.hpp); a choice among a few is drawn by segments.hpp, a list of
 * settings by settings_rows.hpp. The parts only draw: the page that calls them owns the values. Needs a current ImGui context.
 *
 * @code
 * BeginViewColumn("training");
 * if (auto const action = ViewHeader("Training", "How PPO learns.", {{"Save", "Writes training.json."}})) Save();
 * StatusLine(editor::Health::Good, "These values work together.", "32 learning steps per update.");
 * BeginCard("main", "Main settings");
 * ...
 * EndCard();
 * EndViewColumn();
 * @endcode
 */
#pragma once

#include "card.hpp"
#include "page_header.hpp"
#include "segments.hpp"
#include "sentence.hpp"
#include "settings_rows.hpp"

#include "ppokit/editor/run_health.hpp"

#include <imgui.h>

#include <string>

namespace ppokit::studio {

/** @brief Widest reading column of a view, in pixels at the studio font size. */
inline constexpr float ViewColumnWidth = 1100.F;
/** @brief What a page says while a program that runs forbids its edits. */
inline constexpr char ReadOnlyWhileRunning[] = "Read only while a program runs.";

/**
 * @brief Opens the reading column of a view: left-aligned, at most ViewColumnWidth wide.
 * @param id ImGui identifier of the column.
 * @return What ImGui::BeginChild returned; EndViewColumn must be called in every case.
 */
bool BeginViewColumn(char const* id);

/** @brief Closes the column opened by BeginViewColumn. */
void EndViewColumn();

/**
 * @brief Opens the area of a page, which scrolls. Its scroll bar keeps its place when there is nothing to scroll: what is
 *        on the right does not move from page to page, nor when something is unfolded. Closed by ImGui::EndChild.
 * @param id ImGui identifier of the area.
 * @param size Its size, as ImGui::BeginChild takes it.
 */
void BeginPageArea(char const* id, ImVec2 const& size);

/** @brief Draws the title and separator. An optional muted subtitle shares the title
 *         line when it fits and wraps below it otherwise. */
void SectionHeader(char const* title, char const* subtitle = nullptr);

/** @brief A problem in plain words, as a status line shows it. */
struct ViewProblem final
{
    /** @brief What is wrong, as a short sentence ("training.json cannot be read."); empty for no problem. */
    std::string summary;
    /** @brief The reason, where it is, or what to do about it. */
    std::string detail;

    /** @brief True when there is a problem. */
    bool Any() const noexcept { return !summary.empty(); }
    /** @brief The summary and the detail as one text, for a tooltip. */
    std::string Text() const { return detail.empty() ? summary : summary + " " + detail; }
};

/**
 * @brief A state in plain words: a colored dot, a sentence that says how things are and, in
 *        muted text, what to do or the detail.
 * @param health Color of the dot: green when fine, amber when something is to look at.
 * @param sentence What the state is ("Ready to train.").
 * @param detail What to do about it or what it rests on, or nullptr.
 */
void StatusLine(editor::Health health, char const* sentence, char const* detail = nullptr);

/**
 * @brief The same on one line of `width` pixels, however long the words are: what is under it stays where it is when the
 *        state changes. What does not fit ends with "..." and is whole in its tooltip.
 */
void StatusInLine(editor::Health health, std::string const& sentence, std::string const& detail, float width);

/**
 * @brief Puts the next item on the line of the last one when it fits there; else it starts the next line.
 * @param width Width of the next item, in pixels.
 * @param gap Space before it, in pixels; negative for the usual one.
 */
void ContinueLine(float width, float gap = -1.F);

/**
 * @brief One line of text cut with "..." when it is wider than `width` pixels: it is then whole in its tooltip.
 * @param help What the tooltip says of it, cut or not, or nullptr.
 */
void TrimmedText(char const* text, float width, ImVec4 color, char const* help = nullptr);

/** @brief Width a button takes for `label`, in pixels. */
float ButtonWidth(char const* label);

/** @brief Height of the line of a page header, in pixels. */
float HeaderHeight();

/** @brief End of the visible part of an ImGui label: its "##identifier" suffix is not shown. */
char const* VisibleEnd(char const* label) noexcept;

/** @brief Middle of the item drawn last, in screen coordinates. */
ImVec2 ItemCenter();

/**
 * @brief A link that copies `text` to the clipboard and reads "Copied" for a moment, so the click shows.
 * @param label What the link offers, such as "Copy the path".
 * @return True on the frame of the click.
 */
bool CopyLink(char const* label, std::string const& text);

/**
 * @brief A thin horizontal bar filled from the left: a share or a progress.
 * @param fraction Filled share, from 0 to 1 (clamped).
 * @param width Width of the bar, in pixels.
 */
void ThinBar(float fraction, float width);

} // namespace ppokit::studio
