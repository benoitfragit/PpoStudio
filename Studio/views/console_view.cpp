// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Drawing of the Console page (documented in the header).
 */
#include "console_view.hpp"

#include "search_field.hpp"
#include "studio_icons.hpp"
#include "studio_theme.hpp"
#include "view_layout.hpp"

#include "ppokit/editor/process.hpp"

#include <imgui.h>

#include <algorithm>
#include <cstddef>
#include <optional>
#include <string>
#include <vector>

namespace ppokit::studio {
namespace {

using editor::ConsoleFilter;

/** @brief Least height of the lines, in lines of text. */
constexpr float MinimumConsoleLines = 8.F;
/** @brief Width of the search field when there is room for it, and the least one, in font sizes. */
constexpr float SearchWidthInEms = 16.F;
constexpr float MinimumSearchWidthInEms = 7.F;
constexpr char FollowLabel[] = "Follow the end";
/** @brief Positions of the actions in the header. */
constexpr std::size_t CopyAction = 0;
constexpr std::size_t ClearAction = 1;

/** @brief One subject of the lines. */
struct Subject final
{
    ConsoleFilter filter;
    char const* label;
    char const* help;
};

constexpr Subject Subjects[] = {
    {ConsoleFilter::All, "All", "Every line."},
    {ConsoleFilter::Evaluations, "Evaluations", "The lines about evaluation campaigns and the BEST policy."},
    {ConsoleFilter::Warnings, "Warnings", "Warnings, errors, refusals, and a program that ended on a failure."},
};

/** @brief The choices of the subjects with the counts `count` gives. */
template<typename Count>
std::vector<Segment> SubjectChoices(Count const& count)
{
    std::vector<Segment> choices;
    for (Subject const& subject : Subjects)
    {
        choices.push_back({std::string(subject.label) + " \xC2\xB7 " + std::to_string(count(subject.filter)), subject.help});
    }
    return choices;
}

/**
 * @brief The subjects with their counts on the left, the search and "Follow the end" at the right end.
 * @details Their places depend on the width of the page only, as if every count were the longest one: nothing
 * moves while a program writes. In a narrow window the search has its own line.
 */
void DrawTools(editor::ConsoleLog const& log, ConsoleState& state)
{
    float const em = ImGui::GetFontSize();
    float const start = ImGui::GetCursorPosX();
    float const width = ImGui::GetContentRegionAvail().x;
    float const follow = ImGui::GetFrameHeight() + ImGui::GetStyle().ItemInnerSpacing.x + ImGui::CalcTextSize(FollowLabel).x;
    float const subjects = SegmentsWidth(SubjectChoices([](ConsoleFilter) { return editor::Process::MaximumLines; }));
    float const beside = width - subjects - follow - em * 2.F;
    bool const oneLine = beside >= em * MinimumSearchWidthInEms;
    float const search = std::clamp(oneLine ? beside : width - follow - em, em * MinimumSearchWidthInEms, em * SearchWidthInEms);

    std::size_t chosen = 0;
    while (Subjects[chosen].filter != state.filter) ++chosen;
    // The counts follow the search: a choice says what it will show.
    std::vector<Segment> const choices =
        SubjectChoices([&](ConsoleFilter filter) { return log.Shown(filter, state.search.data()).size(); });
    if (std::optional<std::size_t> const other = Segments("console-subjects", choices, chosen)) state.filter = Subjects[*other].filter;
    if (oneLine) ImGui::SameLine();
    ImGui::SetCursorPosX(start + width - follow - em - search);
    SearchField("##console-search", "Search the lines\xE2\x80\xA6", state.search.data(), state.search.size(), search);
    ImGui::SameLine(0.F, em);
    ImGui::Checkbox(FollowLabel, &state.follow);
    ItemTooltip("Keeps the last line in view while the program writes.");
}

/** @brief Green for good news, amber for what to look at, muted for the studio's own lines. */
ImVec4 LineColor(std::string const& text)
{
    editor::ConsoleLine const sorted = editor::ClassifyConsoleLine(text);
    if (sorted.good) return HealthColor(editor::Health::Good);
    if (sorted.warning) return HealthColor(editor::Health::Watch);
    return sorted.command ? MutedText : ImGui::GetStyleColorVec4(ImGuiCol_Text);
}

/** @brief The lines in a monospaced font, one line of the page each: a long one is whole in its tooltip. */
void DrawLines(editor::ConsoleLog const& log, ConsoleState& state)
{
    // The tools above may have changed what is shown.
    std::vector<std::size_t> const& shown = log.Shown(state.filter, state.search.data());
    if (shown.empty())
    {
        if (EmptyState(StudioIcon::Search, "No line matches this filter and this search.", nullptr,
                {"Show every line", "Takes the filter and the search away."}))
        {
            state.filter = ConsoleFilter::All;
            state.search[0] = '\0';
        }
        return;
    }
    PushMonoFont();
    ImGuiListClipper clipper;
    clipper.Begin(static_cast<int>(shown.size()));
    while (clipper.Step())
    {
        for (int row = clipper.DisplayStart; row < clipper.DisplayEnd; ++row)
        {
            std::string const& text = log.Lines()[shown[static_cast<std::size_t>(row)]];
            TrimmedText(text.c_str(), ImGui::GetContentRegionAvail().x, LineColor(text));
        }
    }
    PopMonoFont();
    if (state.follow && ImGui::GetScrollY() >= ImGui::GetScrollMaxY() - 1.F)
    {
        ImGui::SetScrollHereY(1.F);
    }
}

/** @brief The lines shown, one under the other, for the clipboard. */
std::string ShownText(editor::ConsoleLog const& log, std::vector<std::size_t> const& shown)
{
    std::string text;
    for (std::size_t const line : shown) text += log.Lines()[line] + "\n";
    return text;
}

} // namespace

ConsoleClick DrawConsole(editor::ConsoleLog const& log, ConsoleState& state)
{
    using Place = ViewAction::Place;
    ConsoleClick click;
    // The lines take what is left of the height of the page, under the header of the column.
    float const bottom = ImGui::GetCursorScreenPos().y + ImGui::GetContentRegionAvail().y;
    if (BeginViewColumn("console"))
    {
        bool const written = !log.Lines().empty();
        std::vector<std::size_t> const& shown = log.Shown(state.filter, state.search.data());
        std::optional<std::size_t> const action =
            ViewHeader("Console", "Everything the program writes while it trains, evaluates or plays.",
                {{"Copy", "Copies the lines shown.", true, false, shown.empty() ? Place::Hidden : Place::Header},
                    {"Clear", "Empties this page.", true, false, written ? Place::Header : Place::Hidden}});
        if (action == CopyAction) ImGui::SetClipboardText(ShownText(log, shown).c_str());
        click.clear = action == ClearAction;
        if (written)
        {
            DrawTools(log, state);
            float const height = std::max(bottom - ImGui::GetCursorScreenPos().y, ImGui::GetTextLineHeightWithSpacing() * MinimumConsoleLines);
            if (BeginPanel("console-lines", ImVec2(0.F, height))) DrawLines(log, state);
            EndPanel();
        }
        else
        {
            EmptyState(StudioIcon::Console, "Nothing yet", "What a program writes is listed here once it is started.");
        }
    }
    EndViewColumn();
    return click;
}

} // namespace ppokit::studio
