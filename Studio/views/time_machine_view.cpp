// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file studio/time_machine_view.cpp
 * @brief The Time machine page (documented in the header).
 */
#include "time_machine_view.hpp"

#include "studio_theme.hpp"
#include "view_layout.hpp"

#include "ppokit/editor/settings_layout.hpp"
#include "ppokit/editor/number_text.hpp"
#include "ppokit/runtime/history.hpp"

#include <algorithm>
#include <system_error>

namespace ppokit::studio {
namespace {

namespace fs = std::filesystem;

/** @brief Significant digits of a score. */
constexpr int ScoreDigits = 3;
/** @brief Height of the strip, in text lines. */
constexpr float StripHeightInLines = 9.F;
/** @brief Room left around the points inside the strip, in text lines: left and right, then top and bottom. */
constexpr ImVec2 StripPaddingInLines{1.6F, 1.5F};
/** @brief Radius of a point of the strip, and of the area that takes its click, in text lines. */
constexpr float PointRadiusInLines = 0.28F;
constexpr float PointHitRadiusInLines = 0.6F;
/** @brief Radius of the ring around a chosen point, in text lines. */
constexpr float ChosenRingInLines = 0.5F;
/** @brief Thickness of the line between the points and of the ring of a chosen point, in pixels. */
constexpr float StripLineThickness = 1.5F;
constexpr float ChosenRingThickness = 2.F;
/** @brief Width of the selectors of the suite and of the snapshot compared with, in font sizes. */
constexpr float SuiteSelectorWidthInEms = 16.F;
constexpr float CompareSelectorWidthInEms = 9.F;
/** @brief Width of the bar of a build in progress, in font sizes. */
constexpr float ProgressBarWidthInEms = 16.F;
/** @brief Most characters of the console line shown under a build in progress. */
constexpr std::size_t ConsoleLineCapacity = 110;
/** @brief Color of snapshot B, compared with A (the accent): a warm tone that reads against it. */
constexpr ImVec4 ComparedColor{0.86F, 0.70F, 0.50F, 1.F};
/** @brief Captions of the two chosen snapshots on the strip. */
constexpr char FirstMark[] = "A";
constexpr char SecondMark[] = "B";

std::string Score(double value)
{
    return editor::GeneralText(value, ScoreDigits);
}

std::string Plural(std::size_t count, char const* one, char const* several)
{
    return std::to_string(count) + " " + (count == 1 ? one : several);
}

std::string UpdateLabel(std::uint64_t update)
{
    return "update " + std::to_string(update);
}

bool Contains(std::vector<std::string> const& names, std::string const& name)
{
    return std::find(names.begin(), names.end(), name) != names.end();
}

/** @brief "13 snapshots kept, from update 0 to update 60 (one every 5 updates)". */
std::string HistorySentence(editor::HistorySummary const& history)
{
    std::string text = Plural(history.updates.size(), "snapshot", "snapshots") + " kept";
    if (history.updates.size() > 1)
    {
        text += ", from update " + std::to_string(history.updates.front()) + " to update "
            + std::to_string(history.updates.back());
    }
    else if (history.updates.size() == 1)
    {
        text += ", at update " + std::to_string(history.updates.front());
    }
    if (history.every > 0)
    {
        text += " (one every " + Plural(static_cast<std::size_t>(history.every), "update", "updates") + ")";
    }
    return text;
}

/** @brief The suites of the project, then those that only have a timeline. */
std::vector<std::string> SuitesOf(editor::TimelineDocument const& document, std::vector<std::string> const& projectSuites)
{
    std::vector<std::string> suites = projectSuites;
    for (editor::Timeline const& timeline : document.timelines)
    {
        if (!Contains(suites, timeline.suite))
        {
            suites.push_back(timeline.suite);
        }
    }
    return suites;
}

/** @brief Position of the suite shown: the one wanted, else the first with a timeline, else the first. */
std::size_t ChosenSuite(editor::TimelineDocument const& document, std::vector<std::string> const& suites,
    std::string const& wanted)
{
    for (std::size_t index = 0; index < suites.size(); ++index)
    {
        if (suites[index] == wanted)
        {
            return index;
        }
    }
    for (std::size_t index = 0; index < suites.size(); ++index)
    {
        if (editor::FindTimeline(document, suites[index]) != nullptr)
        {
            return index;
        }
    }
    return 0;
}

void FillNoHistory(TimeMachineModel& model)
{
    model.state = TimeMachineModel::State::NoHistory;
    model.headline = "No learning history yet.";
    model.detail = "Check \"Keep learning history\" below, then Train: the training keeps a snapshot of its policy "
                   "along the way, and this page replays the same episodes with each of them.";
}

void FillNoTimeline(TimeMachineModel& model, editor::HistorySummary const& history)
{
    model.state = TimeMachineModel::State::NoTimeline;
    if (model.suites.empty())
    {
        model.headline = HistorySentence(history) + ". The project has no evaluation suite to play them on.";
        model.detail = "Create a suite in Evaluation: a timeline plays it with each snapshot.";
        return;
    }
    model.headline = HistorySentence(history) + ". No timeline of '" + model.SuiteName() + "' yet.";
    model.detail = "Build timeline plays the suite with each snapshot: one score and one replay per snapshot.";
}

void FillReady(TimeMachineModel& model, editor::TimelineDocument const& document, editor::Timeline const& timeline,
    editor::TimelineSources const& sources)
{
    model.state = TimeMachineModel::State::Ready;
    bool replays = false;
    for (editor::TimelineSnapshot const& snapshot : timeline.snapshots)
    {
        model.points.push_back({snapshot.update, snapshot.meanReturn, snapshot.passed, !snapshot.replay.empty()});
        replays = replays || !snapshot.replay.empty();
    }
    model.click = editor::DescribeClick(timeline);
    model.clickPoint = editor::FirstPassing(timeline);
    if (!model.clickPoint)
    {
        model.clickPoint = editor::BiggestJump(timeline);
    }
    model.headline = model.click.empty() ? "The timeline of '" + timeline.suite + "' has no snapshot." : model.click;
    model.detail = Plural(timeline.snapshots.size(), "snapshot", "snapshots") + " played on '" + timeline.suite + "', "
        + Plural(static_cast<std::size_t>(timeline.recordedEpisodes), "episode", "episodes") + " recorded for each.";
    if (document.HasHistory())
    {
        model.staleness = editor::CheckTimeline(document.history, timeline, sources);
        model.outdatedReason = editor::DescribeStaleness(model.staleness, timeline.suite);
    }
    if (!replays && !timeline.snapshots.empty())
    {
        model.replayNote = "This task has no \"world\" section (task.json): the scores are shown, but there is "
                           "nothing to replay in the viewer.";
    }
}

/** @brief A replay of the viewer for a snapshot. */
TimeMachineReplay ReplayOf(editor::TimelineSnapshot const& snapshot)
{
    return {snapshot.replay, UpdateLabel(snapshot.update)};
}

bool HasReplay(editor::Timeline const& timeline, std::size_t index)
{
    return index < timeline.snapshots.size() && !timeline.snapshots[index].replay.empty();
}

/** @brief Date of a file as a number; 0 when it does not exist. */
long long FileDate(fs::path const& file)
{
    std::error_code error;
    fs::file_time_type const time = fs::last_write_time(file, error);
    return error ? 0 : static_cast<long long>(time.time_since_epoch().count());
}

/** @brief Middle of the item drawn last. */
ImVec2 LastItemCenter()
{
    ImVec2 const minimum = ImGui::GetItemRectMin();
    ImVec2 const maximum = ImGui::GetItemRectMax();
    return ImVec2((minimum.x + maximum.x) * 0.5F, (minimum.y + maximum.y) * 0.5F);
}

/** @brief Smallest and largest score of the points; a flat series is widened so that it has a height. */
ImVec2 ScoreRange(std::vector<TimeMachinePoint> const& points)
{
    double lowest = points.front().score;
    double highest = points.front().score;
    for (TimeMachinePoint const& point : points)
    {
        lowest = std::min(lowest, point.score);
        highest = std::max(highest, point.score);
    }
    if (highest - lowest <= 0.0)
    {
        lowest -= 0.5;
        highest += 0.5;
    }
    return ImVec2(static_cast<float>(lowest), static_cast<float>(highest));
}

/** @brief Where each point of the strip is drawn inside the rectangle from `corner` of `size`. */
std::vector<ImVec2> PointCenters(std::vector<TimeMachinePoint> const& points, ImVec2 corner, ImVec2 size)
{
    float const line = ImGui::GetTextLineHeight();
    ImVec2 const padding(line * StripPaddingInLines.x, line * StripPaddingInLines.y);
    float const width = std::max(size.x - 2.F * padding.x, 1.F);
    float const height = std::max(size.y - 2.F * padding.y, 1.F);
    ImVec2 const range = ScoreRange(points);
    std::vector<ImVec2> centers;
    for (std::size_t index = 0; index < points.size(); ++index)
    {
        // One snapshot per notch, evenly: the updates kept are denser at the start of a training.
        float const along = points.size() > 1 ? static_cast<float>(index) / static_cast<float>(points.size() - 1) : 0.5F;
        float const up = (static_cast<float>(points[index].score) - range.x) / (range.y - range.x);
        centers.push_back(ImVec2(corner.x + padding.x + along * width, corner.y + padding.y + (1.F - up) * height));
    }
    return centers;
}

/** @brief "update 10: mean return 1.06, passed", the tooltip of a point. */
std::string PointTooltip(TimeMachinePoint const& point)
{
    return UpdateLabel(point.update) + ": mean return " + Score(point.score) + (point.passed ? ", passed" : ", not passed");
}

} // namespace

TimeMachineModel BuildTimeMachineModel(editor::TimelineDocument const& document,
    std::vector<std::string> const& projectSuites, editor::TimelineSources const& sources,
    std::string const& wantedSuite)
{
    TimeMachineModel model;
    model.problems = document.problems;
    model.suites = SuitesOf(document, projectSuites);
    model.suite = ChosenSuite(document, model.suites, wantedSuite);
    editor::Timeline const* const timeline = editor::FindTimeline(document, model.SuiteName());
    if (timeline != nullptr)
    {
        FillReady(model, document, *timeline, sources);
    }
    else if (document.HasHistory())
    {
        FillNoTimeline(model, document.history);
    }
    else
    {
        FillNoHistory(model);
    }
    return model;
}

ReplayRequest PlayRequest(editor::Timeline const& timeline, std::size_t selected)
{
    ReplayRequest request;
    if (!HasReplay(timeline, selected))
    {
        return request;
    }
    for (std::size_t index = 0; index < timeline.snapshots.size(); ++index)
    {
        if (!HasReplay(timeline, index))
        {
            continue;
        }
        if (index == selected)
        {
            request.first = request.replays.size();
        }
        request.replays.push_back(ReplayOf(timeline.snapshots[index]));
    }
    return request;
}

ReplayRequest FlipRequest(editor::Timeline const& timeline, std::size_t first, std::size_t second)
{
    ReplayRequest request;
    if (first != second && HasReplay(timeline, first) && HasReplay(timeline, second))
    {
        request.replays = {ReplayOf(timeline.snapshots[first]), ReplayOf(timeline.snapshots[second])};
    }
    return request;
}

std::vector<std::string> TimelineArguments(fs::path const& project, std::string const& suite)
{
    std::vector<std::string> arguments = {"timeline", "--project", project.u8string()};
    if (!suite.empty())
    {
        arguments.insert(arguments.end(), {"--suite", suite});
    }
    arguments.insert(arguments.end(), {"--episodes", std::to_string(TimelineReplayEpisodes), "--xray"});
    return arguments;
}

std::vector<std::string> ViewerReplayArguments(ReplayRequest const& request)
{
    std::vector<std::string> arguments;
    for (TimeMachineReplay const& replay : request.replays)
    {
        arguments.insert(arguments.end(), {"--replay", replay.file.u8string(), "--replay-label", replay.label});
    }
    arguments.insert(arguments.end(), {"--replay-start", std::to_string(request.first)});
    if (request.shift)
    {
        std::vector<std::string> const shift = ViewerShiftArguments(*request.shift);
        arguments.insert(arguments.end(), shift.begin(), shift.end());
    }
    return arguments;
}

std::string DescribeSnapshot(editor::Timeline const& timeline, std::size_t index)
{
    if (index >= timeline.snapshots.size())
    {
        return {};
    }
    editor::TimelineSnapshot const& snapshot = timeline.snapshots[index];
    std::string text = "Update " + std::to_string(snapshot.update) + (snapshot.update == 0 ? " (before any learning)" : "")
        + ": mean return " + Score(snapshot.meanReturn) + " on '" + timeline.suite + "', "
        + (snapshot.passed ? "passed" : "not passed") + ".";
    return text + " Episodes last " + Score(snapshot.meanLength) + " steps on average.";
}

TimeMachineView::TimeMachineView(fs::path checkpoints) : checkpoints_(std::move(checkpoints))
{
}

void TimeMachineView::ChooseSuite(std::string const& suite)
{
    if (suite != wantedSuite_)
    {
        wantedSuite_ = suite;
        followClick_ = true;
        compared_.reset();
        read_ = false;
    }
}

std::string TimeMachineView::FilesStamp() const
{
    std::string stamp = std::to_string(FileDate(runtime::HistoryFolder(checkpoints_) / runtime::HistoryIndexFile))
        + " " + std::to_string(FileDate(runtime::HistoryFolder(checkpoints_)));
    std::error_code error;
    for (fs::directory_iterator entry(checkpoints_ / runtime::TimelineFolderName, error), end; !error && entry != end;
        entry.increment(error))
    {
        stamp += " " + entry->path().filename().u8string() + ":"
            + std::to_string(FileDate(entry->path() / runtime::TimelineFile));
    }
    return stamp;
}

void TimeMachineView::ReadWhenChanged(TimeMachineContext const& context)
{
    std::string stamp = FilesStamp();
    if (read_ && stamp == stamp_ && context.suites == projectSuites_ && context.sources == sources_)
    {
        return;
    }
    bool const filesChanged = !read_ || stamp != stamp_;
    stamp_ = std::move(stamp);
    projectSuites_ = context.suites;
    sources_ = context.sources;
    read_ = true;
    if (filesChanged)
    {
        document_ = editor::ReadTimelineDocument(checkpoints_);
    }
    model_ = BuildTimeMachineModel(document_, projectSuites_, sources_, wantedSuite_);
    if (followClick_ && !model_.points.empty())
    {
        // Until the user chooses, the page stands where it clicked (else on the last snapshot).
        selected_ = model_.clickPoint.value_or(model_.points.size() - 1);
    }
    ClampSelection();
}

void TimeMachineView::ClampSelection()
{
    if (model_.points.empty())
    {
        selected_ = 0;
        compared_.reset();
        return;
    }
    selected_ = std::min(selected_, model_.points.size() - 1);
    if (compared_ && *compared_ >= model_.points.size())
    {
        compared_.reset();
    }
}

std::optional<TimeMachineAction> TimeMachineView::Draw(LaunchSettings& launch, TimeMachineContext const& context)
{
    hotspots_ = Hotspots{};
    ReadWhenChanged(context);
    ClampSelection();
    std::optional<TimeMachineAction> action;
    if (BeginViewColumn("time machine"))
    {
        if (DrawHeader(context))
        {
            action = TimeMachineAction{TimeMachineAction::Kind::BuildTimeline, model_.SuiteName(), {}};
        }
        DrawState(context);
        DrawSuiteChoice();
        if (context.building)
        {
            DrawBuildProgress(context);
        }
        if (model_.state == TimeMachineModel::State::Ready && !model_.points.empty())
        {
            DrawStrip();
            DrawSlider();
            if (std::optional<TimeMachineAction> asked = DrawSnapshotActions(context))
            {
                action = std::move(asked);
            }
        }
        DrawHistory(launch, context);
    }
    EndViewColumn();
    return action;
}

bool TimeMachineView::DrawHeader(TimeMachineContext const& context)
{
    bool const hasWork = model_.state != TimeMachineModel::State::NoHistory && !model_.suites.empty()
        && document_.HasHistory();
    char const* tooltip = "Plays the suite with each snapshot of the learning history (ppokit-run timeline): one score "
                          "and one replay per snapshot.";
    if (!context.runner)
    {
        tooltip = "Timelines are built by ppokit-run: this project trains with its own program.";
    }
    else if (!hasWork)
    {
        tooltip = "Needs a learning history (see below) and an evaluation suite.";
    }
    else if (context.building)
    {
        tooltip = "The timeline is being built.";
    }
    else if (!context.canBuild)
    {
        tooltip = "Another program of the project is running: stop it first.";
    }
    bool const enabled = context.runner && hasWork && context.canBuild && !context.building;
    bool const wanted = model_.state == TimeMachineModel::State::NoTimeline || model_.Outdated();
    std::optional<std::size_t> const clicked = ViewHeader("Time machine",
        "Replays the same episodes with the policy of update 0, 10, 100...: watch how the agent learned, and where "
        "it clicked.",
        {{"Build timeline", tooltip, enabled, wanted}});
    return clicked.has_value() && enabled;
}

void TimeMachineView::DrawState(TimeMachineContext const& context)
{
    for (std::string const& problem : model_.problems)
    {
        StatusLine(editor::Health::Watch, problem.c_str());
    }
    bool const ready = model_.state == TimeMachineModel::State::Ready;
    // The box the detail points to is not offered to a project that trains with its own program.
    bool const noBox = model_.state == TimeMachineModel::State::NoHistory && !context.runner;
    StatusLine(ready ? editor::Health::Good : editor::Health::Unknown, model_.headline.c_str(),
        noBox ? nullptr : model_.detail.c_str());
    if (model_.Outdated() && !context.building)
    {
        StatusLine(editor::Health::Watch, model_.outdatedReason.c_str(),
            "Build timeline again: it plays the snapshots kept, on the suite and the task as they are now.");
    }
    if (!model_.replayNote.empty())
    {
        MutedWrapped(model_.replayNote.c_str());
    }
}

void TimeMachineView::DrawSuiteChoice()
{
    if (model_.suites.size() < 2)
    {
        return;
    }
    ImGui::AlignTextToFramePadding();
    ImGui::TextColored(MutedText, "Suite");
    ImGui::SameLine();
    ImGui::SetNextItemWidth(ImGui::GetFontSize() * SuiteSelectorWidthInEms);
    if (ImGui::BeginCombo("##time-machine-suite", model_.SuiteName().c_str()))
    {
        for (std::string const& suite : model_.suites)
        {
            bool const built = editor::FindTimeline(document_, suite) != nullptr;
            std::string const label = built ? suite : suite + "  (no timeline yet)";
            if (ImGui::Selectable(label.c_str(), suite == model_.SuiteName()))
            {
                ChooseSuite(suite);
            }
        }
        ImGui::EndCombo();
    }
    ItemTooltip("The evaluation suite whose episodes are replayed. Build timeline plays the suite chosen here.");
}

void TimeMachineView::DrawBuildProgress(TimeMachineContext const& context)
{
    std::optional<editor::TimelineProgress> progress;
    if (context.buildConsole != nullptr)
    {
        progress = editor::ReadTimelineProgress(*context.buildConsole);
    }
    if (!progress)
    {
        StatusLine(editor::Health::Good, "Building the timeline: the program is starting.");
        return;
    }
    std::string const sentence = "Building the timeline of '" + progress->suite + "': snapshot "
        + std::to_string(std::min(progress->done + 1, progress->total)) + " of " + std::to_string(progress->total) + ".";
    StatusLine(editor::Health::Good, sentence.c_str(), "Stop, in the top bar, ends it; the timeline on disk stays as it was.");
    float const fraction = progress->total == 0 ? 0.F
        : static_cast<float>(progress->done) / static_cast<float>(progress->total);
    ThinBar(fraction, ImGui::GetFontSize() * ProgressBarWidthInEms);
    if (!context.buildConsole->empty())
    {
        MonoText(editor::ShortenText(context.buildConsole->back(), ConsoleLineCapacity).c_str(), FaintText);
    }
}

void TimeMachineView::DrawStrip()
{
    float const line = ImGui::GetTextLineHeight();
    ImVec2 const corner = ImGui::GetCursorScreenPos();
    ImVec2 const size(ImGui::GetContentRegionAvail().x, line * StripHeightInLines);
    ImDrawList& drawList = *ImGui::GetWindowDrawList();
    drawList.AddRectFilled(corner, ImVec2(corner.x + size.x, corner.y + size.y), ImGui::GetColorU32(PanelSurface),
        ImGui::GetStyle().FrameRounding);
    drawList.AddRect(corner, ImVec2(corner.x + size.x, corner.y + size.y), ImGui::GetColorU32(Hairline),
        ImGui::GetStyle().FrameRounding);
    std::vector<ImVec2> const centers = PointCenters(model_.points, corner, size);
    if (model_.clickPoint)
    {
        // Where it clicked: a thin line down the strip.
        float const x = centers[*model_.clickPoint].x;
        drawList.AddLine(ImVec2(x, corner.y + line * 0.3F), ImVec2(x, corner.y + size.y - line * 0.3F),
            ImGui::GetColorU32(FrameOutline));
    }
    drawList.AddPolyline(centers.data(), static_cast<int>(centers.size()), ImGui::GetColorU32(MutedText), ImDrawFlags_None,
        StripLineThickness);
    ImVec2 const range = ScoreRange(model_.points);
    std::string const highest = Score(range.y);
    std::string const lowest = Score(range.x);
    drawList.AddText(ImVec2(corner.x + line * 0.4F, corner.y + line * 0.2F), ImGui::GetColorU32(FaintText), highest.c_str());
    drawList.AddText(ImVec2(corner.x + line * 0.4F, corner.y + size.y - line * 1.2F), ImGui::GetColorU32(FaintText),
        lowest.c_str());
    for (std::size_t index = 0; index < centers.size(); ++index)
    {
        DrawStripPoint(index, centers[index]);
    }
    hotspots_.points = centers;
    // The points were placed by hand: the strip itself is the item that takes its room.
    ImGui::SetCursorScreenPos(corner);
    ImGui::Dummy(size);
}

void TimeMachineView::DrawStripPoint(std::size_t index, ImVec2 center)
{
    float const line = ImGui::GetTextLineHeight();
    float const hit = line * PointHitRadiusInLines;
    TimeMachinePoint const& point = model_.points[index];
    ImGui::SetCursorScreenPos(ImVec2(center.x - hit, center.y - hit));
    ImGui::PushID(static_cast<int>(index));
    if (ImGui::InvisibleButton("##snapshot", ImVec2(2.F * hit, 2.F * hit)))
    {
        selected_ = index;
        followClick_ = false;
    }
    ImGui::PopID();
    ItemTooltip(PointTooltip(point).c_str(), ImGuiHoveredFlags_None);
    ImDrawList& drawList = *ImGui::GetWindowDrawList();
    // Green once the suite is passed; before, the muted tone of what is not there yet.
    ImU32 const fill = ImGui::GetColorU32(point.passed ? HealthColor(editor::Health::Good) : MutedText);
    drawList.AddCircleFilled(center, line * PointRadiusInLines, fill);
    bool const first = index == selected_;
    bool const second = compared_ && *compared_ == index && !first;
    if (first || second)
    {
        ImU32 const color = ImGui::GetColorU32(first ? PrimaryAccent : ComparedColor);
        drawList.AddCircle(center, line * ChosenRingInLines, color, 0, ChosenRingThickness);
        if (compared_)
        {
            char const* const mark = first ? FirstMark : SecondMark;
            drawList.AddText(ImVec2(center.x - ImGui::CalcTextSize(mark).x * 0.5F, center.y - line * 1.6F), color, mark);
        }
    }
}

void TimeMachineView::DrawSlider()
{
    int position = static_cast<int>(selected_);
    int const last = static_cast<int>(model_.points.size()) - 1;
    std::string const label = UpdateLabel(model_.points[selected_].update);
    ImGui::SetNextItemWidth(ImGui::GetContentRegionAvail().x);
    ImGui::BeginDisabled(last == 0);
    if (ImGui::SliderInt("##time-machine-slider", &position, 0, std::max(last, 1), label.c_str(),
            ImGuiSliderFlags_AlwaysClamp | ImGuiSliderFlags_NoInput))
    {
        selected_ = static_cast<std::size_t>(std::clamp(position, 0, last));
        followClick_ = false;
    }
    ImGui::EndDisabled();
    ItemTooltip("Drag across the training: one notch per snapshot.");
}

void TimeMachineView::DrawCompareChoice()
{
    std::string const current = compared_ ? UpdateLabel(model_.points[*compared_].update) : std::string("nothing");
    ImGui::AlignTextToFramePadding();
    ImGui::TextColored(MutedText, "Compare with");
    ImGui::SameLine();
    ImGui::SetNextItemWidth(ImGui::GetFontSize() * CompareSelectorWidthInEms);
    if (ImGui::BeginCombo("##time-machine-compare", current.c_str()))
    {
        if (ImGui::Selectable("nothing", !compared_))
        {
            compared_.reset();
        }
        for (std::size_t index = 0; index < model_.points.size(); ++index)
        {
            if (index == selected_ || !model_.points[index].hasReplay)
            {
                continue;
            }
            if (ImGui::Selectable(UpdateLabel(model_.points[index].update).c_str(), compared_ && *compared_ == index))
            {
                compared_ = index;
            }
        }
        ImGui::EndCombo();
    }
    ItemTooltip("A second snapshot (B) to compare the chosen one (A) with: Flip A/B opens the viewer on these two.");
}

std::optional<TimeMachineAction> TimeMachineView::DrawSnapshotActions(TimeMachineContext const& context)
{
    editor::Timeline const* const timeline = editor::FindTimeline(document_, model_.SuiteName());
    if (timeline == nullptr)
    {
        return std::nullopt;
    }
    ImGui::TextWrapped("%s", DescribeSnapshot(*timeline, selected_).c_str());
    if (compared_)
    {
        MutedWrapped(("B: " + DescribeSnapshot(*timeline, *compared_)).c_str());
    }
    if (!model_.replayNote.empty())
    {
        return std::nullopt; // Nothing to replay: the note above says why.
    }
    std::optional<TimeMachineAction> action;
    ReplayRequest play = PlayRequest(*timeline, selected_);
    bool const viewer = context.viewerProblem.empty();
    ImGui::BeginDisabled(!viewer || play.replays.empty());
    if (AccentButton("Play"))
    {
        action = TimeMachineAction{TimeMachineAction::Kind::Play, model_.SuiteName(), std::move(play)};
    }
    ImGui::EndDisabled();
    hotspots_.play = LastItemCenter();
    ItemTooltip("Opens the viewer on this snapshot, with every snapshot loaded: PageDown and PageUp go to the next "
                "and the previous one at the same episode and step.");
    ImGui::SameLine();
    DrawCompareChoice();
    ImGui::SameLine();
    ReplayRequest flip = compared_ ? FlipRequest(*timeline, selected_, *compared_) : ReplayRequest{};
    ImGui::BeginDisabled(!viewer || flip.replays.empty());
    if (ImGui::Button("Flip A/B"))
    {
        action = TimeMachineAction{TimeMachineAction::Kind::Play, model_.SuiteName(), std::move(flip)};
    }
    ImGui::EndDisabled();
    hotspots_.flip = LastItemCenter();
    ItemTooltip("Opens the viewer on A and B only: PageDown (or PageUp) flips between them at the same step. "
                "Choose B with \"Compare with\".");
    if (context.project != nullptr)
    {
        ImGui::SameLine();
        ImGui::BeginDisabled(!viewer || play.replays.empty());
        if (ImGui::Button(inputShift_.Open() ? "Hide inputs###try-input" : "Try another input...###try-input"))
        {
            inputShift_.SetOpen(!inputShift_.Open());
        }
        ImGui::EndDisabled();
        hotspots_.tryInput = LastItemCenter();
        ItemTooltip("Would the agent have decided otherwise with another value of one input? Choose the input, then "
                    "change it at any moment of the replay.");
        ImGui::SameLine();
        ImGui::BeginDisabled(timeline->snapshots[selected_].replay.empty());
        if (ImGui::Button(values_.Open() ? "Hide values###values" : "See the values...###values")) values_.SetOpen(!values_.Open());
        ImGui::EndDisabled();
        hotspots_.seeValues = LastItemCenter();
        ItemTooltip("Every value of an episode, step by step: the signals of the game, each block, what the network reads, its action and the points.");
    }
    if (!viewer)
    {
        MutedWrapped(context.viewerProblem.c_str());
    }
    else if (std::optional<TimeMachineAction> asked = DrawInputShift(context, *timeline))
    {
        action = std::move(asked);
    }
    if (std::optional<TimeMachineAction> asked = DrawValues(context, *timeline)) action = std::move(asked);
    return action;
}

std::optional<TimeMachineAction> TimeMachineView::DrawValues(TimeMachineContext const& context, editor::Timeline const& timeline)
{
    editor::TimelineSnapshot const& snapshot = timeline.snapshots[selected_];
    if (context.project == nullptr || !values_.Open() || snapshot.replay.empty()) return std::nullopt;
    if (!values_.Draw(snapshot.replay, UpdateLabel(snapshot.update), !context.project->compute.empty())) return std::nullopt;
    return TimeMachineAction{TimeMachineAction::Kind::ShowValues, model_.SuiteName(), {}};
}

std::optional<TimeMachineAction> TimeMachineView::DrawInputShift(
    TimeMachineContext const& context, editor::Timeline const& timeline)
{
    if (context.project == nullptr || !inputShift_.Open())
    {
        return std::nullopt;
    }
    editor::TimelineSnapshot const& snapshot = timeline.snapshots[selected_];
    if (snapshot.replay.empty())
    {
        return std::nullopt;
    }
    std::optional<InputShift> shift = inputShift_.Draw(*context.project, snapshot.replay,
        runtime::HistorySnapshotFolder(checkpoints_, snapshot.update) / runtime::HistoryPolicyFile);
    hotspots_.openShift = inputShift_.StartCenter();
    if (!shift)
    {
        return std::nullopt;
    }
    ReplayRequest request;
    request.replays.push_back({snapshot.replay, UpdateLabel(snapshot.update)});
    request.shift = std::move(shift);
    return TimeMachineAction{TimeMachineAction::Kind::Play, model_.SuiteName(), std::move(request)};
}

void TimeMachineView::DrawHistory(LaunchSettings& launch, TimeMachineContext const& context)
{
    std::string const kept = document_.HasHistory() ? HistorySentence(document_.history) : std::string("none yet");
    SectionHeader("Learning history", kept.c_str());
    if (!context.runner)
    {
        MutedWrapped("This project trains with its own program: only a training run by ppokit-run keeps a learning "
                     "history (ppokit-run train --history-every N).");
        return;
    }
    // The box is the first thing DrawHistory draws: a square of the height of a frame.
    ImVec2 const corner = ImGui::GetCursorScreenPos();
    float const half = ImGui::GetFrameHeight() * 0.5F;
    hotspots_.keepHistory = ImVec2(corner.x + half, corner.y + half);
    launch.DrawHistory();
}

} // namespace ppokit::studio
