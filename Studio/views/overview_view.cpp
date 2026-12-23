/**
 * @file studio/overview_view.cpp
 * @brief The Overview: the last training of the project, on one screen.
 */
#include "overview_view.hpp"

#include "studio_theme.hpp"
#include "view_layout.hpp"

#include <imgui.h>
#include <implot.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ppokit::studio {
namespace {

using Json = nlohmann::ordered_json;

/** @brief Shown in place of a figure that does not exist yet. */
constexpr char NoFigure[] = "\xE2\x80\x94";
/** @brief Separator of the parts of a line ("validation · update 4200"). */
constexpr char Dot[] = " \xC2\xB7 ";
/** @brief The title of the block is this much larger than body text. */
constexpr float TitleScale = 1.3F;
/** @brief A figure is this much larger than body text. */
constexpr float FigureScale = 1.3F;
/** @brief Height of the curve, in pixels at the studio font size. */
constexpr float CurveHeight = 190.F;
/** @brief Widest progress bar of the curriculum line, in font sizes. */
constexpr float CurriculumBarInEms = 16.F;
/** @brief Width of the names of the parts of the project, in font sizes. */
constexpr float PartNameInEms = 8.F;
/** @brief Room above and under the line of a part, in font sizes. */
constexpr float PartPaddingInEms = 0.35F;
/** @brief Seconds in a day. */
constexpr std::time_t Day = 24 * 60 * 60;
/** @brief Height of a box of "How it learns", in text lines (its title, its caption and a margin). */
constexpr float BoxHeightInLines = 3.F;
/** @brief Room left around the text of a box, on each side, in font sizes. */
constexpr float BoxPaddingInEms = 0.6F;
/** @brief Space between two boxes, where the arrow is drawn, in font sizes. */
constexpr float ArrowGapInEms = 1.8F;
/** @brief Size of the head of an arrow, in font sizes. */
constexpr float ArrowHeadInEms = 0.35F;
/** @brief Offset of each box behind a stack (several agents), in font sizes. */
constexpr float StackOffsetInEms = 0.25F;
/** @brief The title of an explanation is this much larger than body text. */
constexpr float StepTitleScale = 1.1F;
/** @brief Half of a length: what centres one thing in another. */
constexpr float Half = 0.5F;
/** @brief Thickness of an arrow and of the outline of the chosen box; other outlines are 1 pixel. */
constexpr float BoldLine = 1.5F;
constexpr float ThinLine = 1.F;
/** @brief Half-width of an arrow head, as a share of its length. */
constexpr float ArrowHeadSpread = 0.7F;
/** @brief Space between a box and the arrow that leaves or reaches it, in font sizes. */
constexpr float ArrowClearanceInEms = 0.2F;
/** @brief Gap between the two boxes of a pair, as a multiple of the gap of the pipeline. */
constexpr float PairGapScale = 1.5F;
/** @brief Text lines a box shows: its title and its caption. */
constexpr float BoxTextLines = 2.F;
/** @brief Smallest side of a box: ImGui refuses an invisible button without a size. */
constexpr float SmallestBoxSide = 1.F;
/** @brief What the Overview says of a project whose libraries are not built. */
constexpr char NotBuiltTitle[] = "Not built yet";
/** @brief How long the Copy button of the build lines says "Copied". */
constexpr double CopiedSeconds = 2.;

/** @brief `time` as local calendar time. */
std::tm LocalTime(std::time_t time)
{
    std::tm local{};
#if defined(_WIN32)
    localtime_s(&local, &time);
#else
    localtime_r(&time, &local);
#endif
    return local;
}

bool SameDay(std::tm const& first, std::tm const& second) noexcept
{
    return first.tm_year == second.tm_year && first.tm_yday == second.tm_yday;
}

/** @brief A value of a report with three significant digits ("0.95", "547"). */
std::string FigureText(double value)
{
    std::array<char, 32> text{};
    std::snprintf(text.data(), text.size(), "%.3g", value);
    return text.data();
}

/** @brief A share as a whole percentage ("78 %"). */
std::string PercentText(double share)
{
    return std::to_string(static_cast<int>(std::lround(share * 100.))) + " %";
}

/**
 * @brief Value of a metric of a report: a built-in one, or an aggregate of the episode
 *        metrics ("stopped.rate").
 * @return Nothing when the report has no such metric.
 */
std::optional<double> MetricOf(eval::EvaluationReport const& report, std::string const& name)
{
    for (eval::NamedValue const& aggregate : report.aggregates)
    {
        if (aggregate.name == name)
        {
            return aggregate.value;
        }
    }
    try
    {
        return report.Metric(name);
    }
    catch (std::invalid_argument const&)
    {
        return std::nullopt;
    }
}

/** @brief A whole number of a status document, or nothing when the field is absent or of another type. */
std::optional<std::size_t> CountOf(Json const& object, char const* field)
{
    auto const found = object.find(field);
    if (found == object.end() || !found->is_number_unsigned())
    {
        return std::nullopt;
    }
    return found->get<std::size_t>();
}

/** @brief One figure: its caption, the value in the monospace font, then what it means. */
void DrawFigure(char const* caption, OverviewFigure const& figure)
{
    ImGui::TextColored(FaintText, "%s", caption);
    PushMonoFont();
    ImGui::PushFont(nullptr, ImGui::GetStyle().FontSizeBase * FigureScale);
    ImGui::TextUnformatted(figure.value.c_str());
    ImGui::PopFont();
    PopMonoFont();
    ImGui::PushStyleColor(ImGuiCol_Text, FaintText);
    ImGui::TextWrapped("%s", figure.note.c_str());
    ImGui::PopStyleColor();
}

/** @brief The curve of the mean episode reward, without legend: its caption says what it is. */
void DrawCurve(editor::Series const& series)
{
    ImGui::TextColored(MutedText, "Mean episode reward");
    float const height = CurveHeight * ImGui::GetFontSize() / StudioFontSize;
    constexpr ImPlotFlags flags = ImPlotFlags_NoLegend | ImPlotFlags_NoMenus | ImPlotFlags_NoBoxSelect
        | ImPlotFlags_NoMouseText;
    if (!ImPlot::BeginPlot("##mean-episode-reward", ImVec2(-1.F, height), flags))
    {
        return;
    }
    ImPlot::SetupAxes(nullptr, nullptr, ImPlotAxisFlags_AutoFit, ImPlotAxisFlags_AutoFit);
    ImPlot::SetNextLineStyle(PrimaryAccent);
    ImPlot::PlotLine("Mean episode reward", series.updates.data(), series.values.data(),
        static_cast<int>(series.values.size()), ImPlotLineFlags_SkipNaN);
    ImPlot::EndPlot();
}

/** @brief The figures side by side, under a thin line. */
void DrawFigures(OverviewModel const& model)
{
    ImGui::Separator();
    // The journal holds the evaluations of the training: without it there is none to show.
    if (ImGui::BeginTable("##figures", model.journal ? 3 : 2, ImGuiTableFlags_SizingStretchSame))
    {
        ImGui::TableNextRow();
        ImGui::TableNextColumn();
        DrawFigure("BEST", model.best);
        ImGui::TableNextColumn();
        DrawFigure("LATEST", model.latest);
        if (model.journal)
        {
            ImGui::TableNextColumn();
            DrawFigure("Last evaluation", model.evaluation);
        }
        ImGui::EndTable();
    }
}

/** @brief One line: the stage, a thin bar of the progress towards the next one, and the two shares. */
void DrawCurriculum(OverviewCurriculum const& curriculum)
{
    ImGui::Separator();
    ImGui::TextColored(MutedText, "Curriculum");
    ImGui::SameLine();
    MonoText(curriculum.stage.c_str(), ImGui::GetStyleColorVec4(ImGuiCol_Text));
    if (!curriculum.progress)
    {
        return;
    }
    ImGui::SameLine();
    float const figuresWidth = ImGui::CalcTextSize(curriculum.figures.c_str()).x + ImGui::GetStyle().ItemSpacing.x;
    float const width = std::min(ImGui::GetContentRegionAvail().x - figuresWidth,
        ImGui::GetFontSize() * CurriculumBarInEms);
    ThinBar(*curriculum.progress, std::max(0.F, width));
    ImGui::SameLine();
    MonoText(curriculum.figures.c_str(), FaintText);
}

/** @brief A diagram box at `corner`: drawn where it is, the cursor is not moved for the next item. */
struct BoxPlace final
{
    ImVec2 corner;
    ImVec2 size;
};

/** @brief The widest title or caption of `boxes`, with the padding of a box: the narrowest box that holds them. */
float BoxWidthFor(std::vector<editor::GuideBox> const& boxes)
{
    float widest = 0.F;
    for (editor::GuideBox const& box : boxes)
    {
        widest = std::max({widest, ImGui::CalcTextSize(box.title.c_str()).x, ImGui::CalcTextSize(box.caption.c_str()).x});
    }
    return widest + ImGui::GetFontSize() * BoxPaddingInEms * 2.F;
}

/** @brief One line of a box, centered in its width; an item, so that it is read like any text. */
void CenteredLine(std::string const& text, float left, float width, float top, ImVec4 color)
{
    float const textWidth = ImGui::CalcTextSize(text.c_str()).x;
    ImGui::SetCursorScreenPos(ImVec2(left + std::max(0.F, (width - textWidth) * Half), top));
    ImGui::TextColored(color, "%s", text.c_str());
}

/** @brief The outlines of the boxes behind a stack: several agents. */
void DrawStackBehind(ImDrawList& drawList, BoxPlace const& place, float offset)
{
    float const rounding = ImGui::GetStyle().FrameRounding;
    for (int depth = 2; depth >= 1; --depth)
    {
        float const shift = offset * static_cast<float>(depth);
        ImVec2 const topLeft(place.corner.x + shift, place.corner.y - shift);
        ImVec2 const bottomRight(topLeft.x + place.size.x, topLeft.y + place.size.y);
        drawList.AddRectFilled(topLeft, bottomRight, ImGui::GetColorU32(PanelSurface), rounding);
        drawList.AddRect(topLeft, bottomRight, ImGui::GetColorU32(FrameOutline), rounding);
    }
}

/**
 * @brief One box of a diagram: its title and caption centered, its explanation on hover.
 * @param id ImGui identifier of the box.
 * @param box What the box says.
 * @param place Where it is drawn.
 * @param selected True outlines it in the accent: its explanation is shown under the diagram.
 * @param stacked True draws two boxes behind it, for several agents.
 * @return True when clicked.
 */
bool DrawGuideBox(char const* id, editor::GuideBox const& box, BoxPlace place, bool selected, bool stacked)
{
    ImDrawList& drawList = *ImGui::GetWindowDrawList();
    float const offset = ImGui::GetFontSize() * StackOffsetInEms;
    if (stacked)
    {
        // The stack fits in the place of the box: the front box is smaller, the others rise behind it.
        place.corner.y += offset * 2.F;
        place.size = ImVec2(place.size.x - offset * 2.F, place.size.y - offset * 2.F);
        DrawStackBehind(drawList, place, offset);
    }
    // A column without width (a collapsed or just-created window) leaves no room: ImGui asserts on a zero size.
    place.size.x = std::max(place.size.x, SmallestBoxSide);
    place.size.y = std::max(place.size.y, SmallestBoxSide);
    ImGui::SetCursorScreenPos(place.corner);
    bool const clicked = ImGui::InvisibleButton(id, place.size);
    bool const hovered = ImGui::IsItemHovered();
    ItemTooltip(box.explanation.c_str());
    ImVec2 const bottomRight(place.corner.x + place.size.x, place.corner.y + place.size.y);
    float const rounding = ImGui::GetStyle().FrameRounding;
    drawList.AddRectFilled(place.corner, bottomRight, ImGui::GetColorU32(RaisedSurface), rounding);
    drawList.AddRect(place.corner, bottomRight, ImGui::GetColorU32(hovered || selected ? PrimaryAccent : FrameOutline),
        rounding, ImDrawFlags_None, selected ? BoldLine : ThinLine);
    float const line = ImGui::GetTextLineHeight();
    float const top = place.corner.y + (place.size.y - line * BoxTextLines) * Half;
    ImGui::PushClipRect(place.corner, bottomRight, true);
    CenteredLine(box.title, place.corner.x, place.size.x, top, ImGui::GetStyleColorVec4(ImGuiCol_Text));
    CenteredLine(box.caption, place.corner.x, place.size.x, top + line, FaintText);
    ImGui::PopClipRect();
    return clicked;
}

/** @brief An arrow from `from` to `to`, in the faint color of captions. */
void DrawArrow(ImVec2 from, ImVec2 to)
{
    ImDrawList& drawList = *ImGui::GetWindowDrawList();
    ImU32 const color = ImGui::GetColorU32(FaintText);
    float const dx = to.x - from.x;
    float const dy = to.y - from.y;
    float const length = std::sqrt(dx * dx + dy * dy);
    if (length <= 0.F)
    {
        return;
    }
    float const head = ImGui::GetFontSize() * ArrowHeadInEms;
    ImVec2 const along(dx / length, dy / length);
    ImVec2 const base(to.x - along.x * head, to.y - along.y * head);
    drawList.AddLine(from, base, color, BoldLine);
    drawList.AddTriangleFilled(to, ImVec2(base.x - along.y * head * ArrowHeadSpread, base.y + along.x * head * ArrowHeadSpread),
        ImVec2(base.x + along.y * head * ArrowHeadSpread, base.y - along.x * head * ArrowHeadSpread), color);
}

/** @brief An arrow between two boxes side by side. */
void ArrowBetween(BoxPlace const& left, BoxPlace const& right)
{
    float const gap = ImGui::GetFontSize() * ArrowClearanceInEms;
    DrawArrow(ImVec2(left.corner.x + left.size.x + gap, left.corner.y + left.size.y * Half),
        ImVec2(right.corner.x - gap, right.corner.y + right.size.y * Half));
}

/** @brief Puts the cursor under a diagram drawn from `origin`, `height` pixels high. */
void EndDiagram(ImVec2 origin, float height)
{
    ImGui::SetCursorScreenPos(origin);
    ImGui::Dummy(ImVec2(0.F, height));
}

/**
 * @brief The steps of an update as boxes, as many per row as the column holds, an arrow
 *        between two boxes of a row. A click on a box chooses the step explained under them.
 */
void DrawPipeline(OverviewGuide const& guide, OverviewState& state)
{
    std::size_t const count = guide.pipeline.size();
    float const gap = ImGui::GetFontSize() * ArrowGapInEms;
    float const available = ImGui::GetContentRegionAvail().x;
    float const narrowest = BoxWidthFor(guide.pipeline);
    std::size_t const perRow = std::clamp<std::size_t>(
        static_cast<std::size_t>(std::max(1.F, (available + gap) / (narrowest + gap))), 1, count);
    float const width = (available - gap * static_cast<float>(perRow - 1)) / static_cast<float>(perRow);
    float const height = ImGui::GetTextLineHeight() * BoxHeightInLines;
    float const rowGap = gap * Half;
    ImVec2 const origin = ImGui::GetCursorScreenPos();
    std::vector<BoxPlace> places;
    for (std::size_t step = 0; step < count; ++step)
    {
        std::size_t const column = step % perRow;
        std::size_t const row = step / perRow;
        BoxPlace const place{ImVec2(origin.x + static_cast<float>(column) * (width + gap),
                                 origin.y + static_cast<float>(row) * (height + rowGap)),
            ImVec2(width, height)};
        std::string const id = "##step-" + std::to_string(step);
        if (DrawGuideBox(id.c_str(), guide.pipeline[step], place, state.step == step, false))
        {
            state.step = step;
        }
        if (column != 0)
        {
            ArrowBetween(places.back(), place);
        }
        places.push_back(place);
    }
    std::size_t const rows = (count + perRow - 1) / perRow;
    EndDiagram(origin, static_cast<float>(rows) * height + static_cast<float>(rows - 1) * rowGap);
}

/** @brief The step chosen: its name and what it does. */
void DrawStepExplanation(OverviewGuide const& guide, OverviewState const& state)
{
    editor::GuideBox const& step = guide.pipeline[std::min(state.step, guide.pipeline.size() - 1)];
    ImGui::Spacing();
    TitleText(step.title.c_str(), StepTitleScale);
    ImGui::TextWrapped("%s", step.explanation.c_str());
}

/** @brief Two boxes side by side with an arrow from the first to the second; the cursor goes under them. */
void DrawBoxPair(char const* id, editor::GuideBox const& from, editor::GuideBox const& to, float width, bool stacked)
{
    float const gap = ImGui::GetFontSize() * ArrowGapInEms * PairGapScale;
    float const height = ImGui::GetTextLineHeight() * BoxHeightInLines;
    ImVec2 const origin = ImGui::GetCursorScreenPos();
    BoxPlace const left{origin, ImVec2(width, height)};
    BoxPlace const right{ImVec2(origin.x + width + gap, origin.y), ImVec2(width, height)};
    ImGui::PushID(id);
    DrawGuideBox("##from", from, left, false, stacked);
    DrawGuideBox("##to", to, right, false, false);
    ImGui::PopID();
    ArrowBetween(left, right);
    EndDiagram(origin, height);
}

/** @brief A team: what MAPPO changes, then the agents feeding the shared policy and the team state feeding the critic. */
void DrawTeam(OverviewGuide const& guide)
{
    SectionHeader("A team: MAPPO", "how teammates share what they learn");
    ImGui::TextWrapped("%s", guide.teamSummary.c_str());
    ImGui::Spacing();
    float const gap = ImGui::GetFontSize() * ArrowGapInEms * PairGapScale;
    float const width = std::min(BoxWidthFor(guide.team) + ImGui::GetFontSize() * StackOffsetInEms * 2.F,
        (ImGui::GetContentRegionAvail().x - gap) * Half);
    DrawBoxPair("acting", guide.team[0], guide.team[1], width, true);
    ImGui::Spacing();
    DrawBoxPair("judging", guide.team[2], guide.team[3], width, false);
    ImGui::TextColored(FaintText, "Hover a box for what it does. At play time only the first row runs.");
}

/** @brief "How it learns": the steps of one update, the one chosen explained, then the team diagram. */
void DrawGuide(OverviewGuide const& guide, OverviewState& state)
{
    if (guide.pipeline.empty())
    {
        return;
    }
    SectionHeader("How it learns", guide.teamAgents > 0 ? "one update of MAPPO" : "one update of PPO");
    if (!guide.updateSentence.empty())
    {
        MutedWrapped(guide.updateSentence.c_str());
    }
    ImGui::Spacing();
    DrawPipeline(guide, state);
    DrawStepExplanation(guide, state);
    if (!guide.source.empty())
    {
        ImGui::TextColored(FaintText, "%s", guide.source.c_str());
    }
    if (guide.teamAgents > 0 && guide.team.size() == 4)
    {
        ImGui::Spacing();
        DrawTeam(guide);
    }
}

/** @brief The link that opens or closes "How it learns", then the guide when open. */
void DrawGuideLink(OverviewGuide const& guide, OverviewState& state)
{
    if (guide.pipeline.empty())
    {
        return;
    }
    ImGui::Spacing();
    char const* const label = state.guideShown ? "Hide how it learns###how-it-learns" : "Show how it learns###how-it-learns";
    if (ImGui::TextLink(label))
    {
        state.guideShown = !state.guideShown;
    }
    ItemTooltip(guide.teamAgents > 0 ? "The steps of one update of MAPPO, with the numbers of this project, and how a "
                                       "team shares one policy."
                                     : "The steps of one update of PPO, with the numbers of this project.");
    if (state.guideShown)
    {
        DrawGuide(guide, state);
    }
}

/** @brief The parts of the project, a line each: the name opens the page. Returns the one clicked. */
std::optional<std::size_t> DrawParts(std::vector<OverviewPart> const& parts)
{
    std::optional<std::size_t> clicked;
    if (parts.empty())
    {
        return clicked;
    }
    SectionHeader("Project");
    ImGui::PushStyleVar(ImGuiStyleVar_CellPadding,
        ImVec2(ImGui::GetStyle().CellPadding.x, ImGui::GetFontSize() * PartPaddingInEms));
    bool const open = ImGui::BeginTable("##parts", 2, ImGuiTableFlags_BordersInnerH | ImGuiTableFlags_SizingFixedFit);
    if (!open)
    {
        ImGui::PopStyleVar();
        return clicked;
    }
    ImGui::TableSetupColumn("Part", ImGuiTableColumnFlags_WidthFixed, ImGui::GetFontSize() * PartNameInEms);
    ImGui::TableSetupColumn("Fact", ImGuiTableColumnFlags_WidthStretch);
    for (std::size_t index = 0; index < parts.size(); ++index)
    {
        ImGui::TableNextRow();
        ImGui::TableNextColumn();
        if (ImGui::TextLink(parts[index].name.c_str()))
        {
            clicked = index;
        }
        ImGui::TableNextColumn();
        if (parts[index].attention)
        {
            StatusLine(editor::Health::Watch, parts[index].fact.c_str());
        }
        else
        {
            MutedWrapped(parts[index].fact.c_str());
        }
    }
    ImGui::EndTable();
    ImGui::PopStyleVar();
    return clicked;
}

/** @brief The title of a training whose journal is here, with its date, and the link to its curves. */
bool DrawTrainingTitle(OverviewModel const& model)
{
    float const lineStart = ImGui::GetCursorPosX();
    float const available = ImGui::GetContentRegionAvail().x;
    TitleText("Last training", TitleScale);
    ImGui::SameLine();
    std::string const when = model.when + Dot + model.duration;
    ImGui::TextColored(FaintText, "%s", when.c_str());
    ImGui::SameLine(lineStart + available - ImGui::CalcTextSize("Open progress").x);
    return ImGui::TextLink("Open progress");
}

/**
 * @brief Lines to type in a terminal, in a frame: the monospace font, one command per line. A
 *        line is never wrapped (a path cut in two cannot be read): one wider than the column scrolls.
 */
void DrawCommandLines(std::vector<std::string> const& lines)
{
    ImGuiStyle const& style = ImGui::GetStyle();
    PushMonoFont();
    float widest = 0.F;
    for (std::string const& line : lines)
    {
        widest = std::max(widest, ImGui::CalcTextSize(line.c_str()).x);
    }
    float height = static_cast<float>(lines.size()) * ImGui::GetTextLineHeightWithSpacing() - style.ItemSpacing.y
        + 2.F * style.WindowPadding.y;
    PopMonoFont();
    if (widest + 2.F * style.WindowPadding.x > ImGui::GetContentRegionAvail().x)
    {
        height += style.ScrollbarSize;
    }
    ImGui::PushStyleColor(ImGuiCol_ChildBg, PanelSurface);
    if (ImGui::BeginChild("##commands", ImVec2(0.F, height), ImGuiChildFlags_Borders | ImGuiChildFlags_AlwaysUseWindowPadding,
            ImGuiWindowFlags_HorizontalScrollbar))
    {
        for (std::string const& line : lines)
        {
            MonoText(line.c_str(), ImGui::GetStyleColorVec4(ImGuiCol_Text));
        }
    }
    ImGui::EndChild();
    ImGui::PopStyleColor();
}

/**
 * @brief What to do about a project that is not built yet: the lines to copy into a terminal,
 *        as ppokit-new prints them, and one button that copies them all; or the hint of a
 *        project that has no such lines.
 */
void DrawBuild(tools::ProjectBuild const& build, OverviewState& state)
{
    if (build.lines.empty())
    {
        MutedWrapped(build.hint.c_str());
        return;
    }
    ImGui::TextColored(FaintText, "In a terminal:");
    DrawCommandLines(build.lines);
    bool const copied = state.copiedAt >= 0. && ImGui::GetTime() - state.copiedAt < CopiedSeconds;
    if (ImGui::Button(copied ? "Copied###copy-build" : "Copy###copy-build"))
    {
        // With its last end of line: pasted, the build starts.
        ImGui::SetClipboardText(build.Text().c_str());
        state.copiedAt = ImGui::GetTime();
    }
    ItemTooltip("Copy these lines, then paste them in a terminal.");
}

/** @brief Where the agent stands: its last training, a model without its journal, or nothing yet. True for "Open progress". */
bool DrawAgent(OverviewModel const& model, OverviewState& state)
{
    bool openRun = false;
    if (!model.trained)
    {
        // What stands before a first training is said first.
        TitleText(model.notBuilt ? NotBuiltTitle : "Not trained yet", TitleScale);
    }
    else if (model.journal)
    {
        openRun = DrawTrainingTitle(model);
    }
    else
    {
        TitleText("Trained", TitleScale);
        ImGui::SameLine();
        ImGui::TextColored(FaintText, "curves not on this computer");
        ItemTooltip("The project came with its trained model, without the journal of its training "
                    "(checkpoints/metrics.jsonl). The next Train writes one.");
    }
    ImGui::Spacing();
    if (model.notBuilt)
    {
        if (model.trained)
        {
            StatusLine(editor::Health::Watch, NotBuiltTitle);
        }
        DrawBuild(*model.notBuilt, state);
    }
    else if (!model.trained)
    {
        MutedWrapped("Press Train to start.");
    }
    return openRun;
}

} // namespace

std::string WhenText(std::time_t written, std::time_t now)
{
    std::tm const local = LocalTime(written);
    std::array<char, 32> text{};
    char const* format = "%Y-%m-%d %H:%M";
    if (SameDay(local, LocalTime(now)))
    {
        format = "today %H:%M";
    }
    else if (SameDay(local, LocalTime(now - Day)))
    {
        format = "yesterday %H:%M";
    }
    std::strftime(text.data(), text.size(), format, &local);
    return text.data();
}

OverviewFigure BestFigure(std::optional<eval::BestRecord> const& best, std::string const& rankedBy)
{
    if (!best)
    {
        return {NoFigure, "No BEST yet: an evaluation that passes promotes one."};
    }
    std::string const update = "update " + std::to_string(best->update);
    std::optional<double> const ranked = rankedBy.empty() ? std::nullopt : MetricOf(best->report, rankedBy);
    if (ranked)
    {
        std::string const label = rankedBy == "success_rate" ? "termination rate" : rankedBy;
        return {FigureText(*ranked), label + Dot + update};
    }
    return {FigureText(best->report.successRate), std::string("termination rate") + Dot + update};
}

OverviewFigure NoBestFigure(std::vector<std::string> const& bestSuites,
    std::optional<runtime::EvaluationRecord> const& lastEvaluation)
{
    if (bestSuites.empty())
    {
        return {NoFigure, "No test keeps one. See Evaluation > Keep as BEST."};
    }
    std::string names;
    for (std::string const& suite : bestSuites)
    {
        names += (names.empty() ? "'" : " or '") + suite + "'";
    }
    bool const keeps = lastEvaluation
        && std::find(bestSuites.begin(), bestSuites.end(), lastEvaluation->suite) != bestSuites.end();
    if (lastEvaluation && lastEvaluation->passed && !keeps)
    {
        return {NoFigure, "No BEST yet: '" + lastEvaluation->suite + "' passed but keeps no BEST; a pass of " + names
                + " promotes one."};
    }
    return {NoFigure, "No BEST yet: a passing evaluation of " + names + " promotes one."};
}

OverviewFigure LatestFigure(std::optional<editor::TrainCheckpoint> const& checkpoint, editor::TrainStart start)
{
    if (!checkpoint || !checkpoint->update)
    {
        return {NoFigure, "No checkpoint: Train starts a new training."};
    }
    char const* const note = start == editor::TrainStart::Fresh ? "Train starts over (launch settings)."
                                                                : "Train resumes here";
    return {std::to_string(*checkpoint->update), note};
}

OverviewFigure EvaluationFigure(runtime::RunLog const& log)
{
    if (log.evaluations.empty())
    {
        return {NoFigure, "No evaluation ran during this training."};
    }
    runtime::EvaluationRecord const& last = log.evaluations.back();
    return {last.passed ? "passed" : "failed", last.suite + Dot + "update " + std::to_string(last.update)};
}

std::optional<OverviewCurriculum> CurriculumLine(Json const& status)
{
    if (!status.is_object() || status.value("schema", std::string{}) != "ppokit.curriculum-status/1")
    {
        return std::nullopt;
    }
    std::optional<std::size_t> const index = CountOf(status, "index");
    std::optional<std::size_t> const count = CountOf(status, "count");
    if (!index || !count)
    {
        return std::nullopt;
    }
    OverviewCurriculum line;
    line.stage = "stage " + std::to_string(*index + 1) + " / " + std::to_string(*count);
    std::string const name = status.value("stage", std::string{});
    if (!name.empty())
    {
        line.stage += Dot + name;
    }
    if (status.value("completed", false))
    {
        line.stage += std::string(Dot) + "completed";
        return line;
    }
    // A curriculum that promotes on the episodes of the training counts them in a window.
    auto const window = status.find("window");
    auto const criterion = status.find("criterion");
    if (window == status.end() || !window->is_object() || criterion == status.end() || !criterion->is_object())
    {
        return line;
    }
    std::optional<std::size_t> const episodes = CountOf(*window, "episodes");
    std::optional<std::size_t> const successes = CountOf(*window, "successes");
    auto const threshold = criterion->find("threshold");
    if (!episodes || !successes || *episodes == 0 || threshold == criterion->end() || !threshold->is_number())
    {
        return line;
    }
    double const share = static_cast<double>(*successes) / static_cast<double>(*episodes);
    line.progress = static_cast<float>(std::clamp(share, 0., 1.));
    line.figures = PercentText(share) + " / " + PercentText(threshold->get<double>());
    return line;
}

OverviewGuide GuideOf(editor::LearningNumbers const& numbers, std::size_t teamAgents, std::string source)
{
    OverviewGuide guide;
    guide.pipeline = editor::LearningPipeline(numbers, teamAgents > 0);
    guide.updateSentence = editor::UpdateSentence(numbers, teamAgents > 0);
    guide.source = std::move(source);
    guide.teamAgents = teamAgents;
    if (teamAgents > 0)
    {
        guide.team = editor::TeamDiagram(teamAgents);
        guide.teamSummary = editor::TeamSummary(teamAgents);
    }
    return guide;
}

OverviewClick DrawOverview(OverviewModel const& model, OverviewState& state)
{
    OverviewClick click;
    if (BeginViewColumn("overview"))
    {
        click.run = DrawAgent(model, state);
        if (model.trained)
        {
            if (model.journal)
            {
                DrawCurve(model.meanReturn);
            }
            DrawFigures(model);
            if (model.curriculum)
            {
                DrawCurriculum(*model.curriculum);
            }
        }
        click.part = DrawParts(model.parts);
        DrawGuideLink(model.guide, state);
    }
    EndViewColumn();
    return click;
}

} // namespace ppokit::studio
