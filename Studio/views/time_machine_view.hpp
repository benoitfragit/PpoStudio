// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The Time machine page: the same seeded episodes replayed by the policy of update 0,
 *        10, 100..., to watch how the agent learned and where it clicked.
 * @details From top to bottom:
 * - the header and "Build timeline" (`ppokit-run timeline`, started by the project window), filled when it is the thing to do;
 * - the card of the timeline: "where it clicked" in one sentence (while it is built, how far that is), a strip of the score
 *   against the update with one point per snapshot (click one, or drag the slider under it), the chosen snapshot in one
 *   sentence, "Play" (the viewer opens on that snapshot with every snapshot loaded: PageUp and PageDown go from one to the
 *   other at the same step), "Compare with" for a second snapshot and "Flip A/B" (the viewer with those two only), and "Try
 *   another input" (input_shift_panel.hpp). Without a timeline, or without a history, the card says what to do first;
 * - the card of the learning history: what was kept, and the "Keep learning history" box of the launch settings.
 *
 * The page reads the files `ppokit-run` wrote (ppokit/editor/timeline_document.hpp) and asks
 * its owner to start programs: it starts none itself. What it shows for a document is built
 * by BuildTimeMachineModel, which the tests check without drawing. Drawing needs a current
 * ImGui context, nothing else.
 */
#pragma once

#include "input_shift_panel.hpp"
#include "launch_settings.hpp"

#include "ppokit/editor/timeline_document.hpp"

#include <imgui.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace ppokit::studio {

/** @brief One point of the strip: a snapshot and its score. */
struct TimeMachinePoint final
{
    std::uint64_t update = 0;
    /** @brief Mean return over the suite. */
    double score = 0.0;
    bool passed = false;
    /** @brief Whether the snapshot has a replay to play. */
    bool hasReplay = false;
};

/** @brief What the page shows for the files of a project and a suite. */
struct TimeMachineModel final
{
    /** @brief How far the project is on the way to a timeline. */
    enum class State
    {
        /** @brief The training kept no snapshot: the page says how to get them. */
        NoHistory,
        /** @brief Snapshots exist, the suite has no timeline: the page offers to build it. */
        NoTimeline,
        /** @brief The suite has a timeline: the strip is shown. */
        Ready,
    };
    State state = State::NoHistory;
    /** @brief The state in one sentence ("No learning history yet."). */
    std::string headline;
    /** @brief What to do about it, or what it rests on. */
    std::string detail;
    /** @brief Suites to choose from: those of the project, then those that only have a timeline. */
    std::vector<std::string> suites;
    /** @brief Position in `suites` of the suite shown (0 when there is none). */
    std::size_t suite = 0;
    /** @brief The snapshots of the suite's timeline, in update order; empty unless Ready. */
    std::vector<TimeMachinePoint> points;
    /** @brief "Where it clicked", in one sentence (editor::DescribeClick). */
    std::string click;
    /** @brief Position in `points` of the snapshot that sentence is about, if any. */
    std::optional<std::size_t> clickPoint;
    /** @brief Whether the timeline shown still shows the project (editor::CheckTimeline). */
    editor::TimelineStaleness staleness = editor::TimelineStaleness::Current;
    /** @brief Why the timeline is outdated, in one sentence (editor::DescribeStaleness); empty when it is not. */
    std::string outdatedReason;
    /** @brief Why Play is not offered ("This task has no world to replay..."); empty when replays exist. */
    std::string replayNote;
    /** @brief The files that do not read, one sentence each. */
    std::vector<std::string> problems;

    /** @brief Name of the suite shown; empty when the project has none. */
    std::string SuiteName() const { return suite < suites.size() ? suites[suite] : std::string(); }
    /** @brief True when a snapshot passes the suite shown. */
    bool Passes() const noexcept
    {
        return std::any_of(points.begin(), points.end(), [](TimeMachinePoint const& point) { return point.passed; });
    }
    /** @brief True when the timeline shown no longer shows the project: Build timeline is suggested. */
    bool Outdated() const noexcept { return staleness != editor::TimelineStaleness::Current; }
};

/**
 * @brief Builds what the page shows.
 * @param document History and timelines read from the checkpoints folder.
 * @param projectSuites Names of the evaluation suites of the project (eval/).
 * @param sources The suites and the task of the project now, which a timeline must match.
 * @param wantedSuite Suite the user chose; another one is shown when it does not exist
 *        (the first with a timeline, else the first).
 * @return The model.
 */
TimeMachineModel BuildTimeMachineModel(editor::TimelineDocument const& document,
    std::vector<std::string> const& projectSuites, editor::TimelineSources const& sources,
    std::string const& wantedSuite);

/** @brief One replay handed to the viewer, and the name its status line gives it. */
struct TimeMachineReplay final
{
    std::filesystem::path file;
    /** @brief "update 10". */
    std::string label;
};

/** @brief The replays the viewer opens, and the one it shows first. */
struct ReplayRequest final
{
    std::vector<TimeMachineReplay> replays;
    /** @brief Position in `replays` of the one shown first. */
    std::size_t first = 0;
    /** @brief The input F7 and F8 change in the viewer; only with a single replay. */
    std::optional<InputShift> shift;
    /** @brief Exact episode of an evaluation, counted from zero in campaign order. */
    std::optional<std::size_t> episode;
};

/**
 * @brief What "Play" opens: every snapshot that has a replay, in update order, starting on the chosen one.
 * @param timeline Timeline of the suite.
 * @param selected Position of the chosen snapshot.
 * @return The request; no replay when the chosen snapshot has none (or does not exist).
 */
ReplayRequest PlayRequest(editor::Timeline const& timeline, std::size_t selected);

/**
 * @brief What "Flip A/B" opens: the two snapshots only, A first, so that PageUp or PageDown flips them.
 * @param timeline Timeline of the suite.
 * @param first Position of snapshot A.
 * @param second Position of snapshot B.
 * @return The request; no replay when they are the same snapshot or one has no replay.
 */
ReplayRequest FlipRequest(editor::Timeline const& timeline, std::size_t first, std::size_t second);

/**
 * @brief Episodes each snapshot of a timeline built from the Studio records in its replay:
 *        one trained episode lasts about a second, a few make a clip long enough to compare.
 */
inline constexpr std::size_t TimelineReplayEpisodes = 3;

/**
 * @brief The arguments of `ppokit-run timeline` for a project, as "Build timeline" runs it:
 *        TimelineReplayEpisodes episodes per replay, and the decision X-ray beside each one
 *        (without --xray a rebuild would remove the X-ray files a command-line build made).
 * @param project Folder of the project.
 * @param suite Suite to play; empty for every suite of the project.
 * @return "timeline --project DIR [--suite NAME] --episodes 3 --xray".
 */
std::vector<std::string> TimelineArguments(std::filesystem::path const& project, std::string const& suite);

/**
 * @brief The arguments of ppokit-viewer for a replay request, after its "--view LIBRARY".
 * @return "--replay FILE --replay-label TEXT" for each replay, then "--replay-start INDEX", then
 *         the six options of the input shift, if any.
 */
std::vector<std::string> ViewerReplayArguments(ReplayRequest const& request);

/**
 * @brief A snapshot in one sentence: "Update 10: return per episode 1.06 on 'validation', passed.
 *        Episodes last 62 steps on average."
 */
std::string DescribeSnapshot(editor::Timeline const& timeline, std::size_t index);

/** @brief What the owner of the page knows and the page does not. */
struct TimeMachineContext final
{
    /** @brief Names of the evaluation suites of the project. */
    std::vector<std::string> suites;
    /** @brief What a timeline built now would be built from: an older timeline is said outdated. */
    editor::TimelineSources sources;
    /** @brief Whether ppokit-run trains the project: it alone keeps a history and builds timelines. */
    bool runner = true;
    /** @brief Whether "Build timeline" may start now (nothing else runs). */
    bool canBuild = true;
    /** @brief Whether a timeline is being built. */
    bool building = false;
    /** @brief Console lines of the build in progress, oldest first; null without one. */
    std::vector<std::string> const* buildConsole = nullptr;
    /** @brief Project whose decisions "Try another input" plays again; null hides it. */
    schema::Project const* project = nullptr;
    /** @brief Why the viewer cannot open a replay ("ppokit-viewer not found..."); empty when it can. */
    std::string viewerProblem;
};

/** @brief What the page asks its owner to start. */
struct TimeMachineAction final
{
    enum class Kind
    {
        /** @brief Start `ppokit-run timeline` for `suite`. */
        BuildTimeline,
        /** @brief Open the viewer on `replay`. */
        Play,
    };
    Kind kind = Kind::BuildTimeline;
    std::string suite;
    ReplayRequest replay;
};

class TimeMachineView final
{
public:
    /** @param checkpoints The checkpoints folder of the project; it may not exist yet. */
    explicit TimeMachineView(std::filesystem::path checkpoints);

    /**
     * @brief Draws the page.
     * @param launch Launch settings of the window: the page shows their "Keep learning history" box.
     * @param context What runs and what the project has.
     * @return What the user asked to start in this frame, if anything.
     */
    std::optional<TimeMachineAction> Draw(LaunchSettings& launch, TimeMachineContext const& context);

    /** @brief Reads the files again at the next Draw (a training or a build just ended). */
    void Refresh() noexcept { stamp_.clear(); read_ = false; }

    /** @brief What the last Draw showed. */
    TimeMachineModel const& Model() const noexcept { return model_; }
    /** @brief Position of the chosen snapshot (A) in the points of the model. */
    std::size_t Selected() const noexcept { return selected_; }
    /** @brief Chooses snapshot A, as a click on its point does (clamped at the next Draw). */
    void Select(std::size_t snapshot) noexcept { selected_ = snapshot; followClick_ = false; }
    /** @brief Position of the snapshot compared with (B), if one is chosen. */
    std::optional<std::size_t> const& Compared() const noexcept { return compared_; }
    /** @brief Chooses snapshot B, as "Compare with..." does; nothing to compare with none. */
    void Compare(std::optional<std::size_t> snapshot) noexcept { compared_ = snapshot; }
    /** @brief Chooses the suite shown, as its selector does. */
    void ChooseSuite(std::string const& suite);

    /** @brief Where the last frame drew its controls, in screen coordinates: the tests click there. */
    struct Hotspots final
    {
        /** @brief The box "Keep learning history"; (0, 0) when it was not drawn. */
        ImVec2 keepHistory;
        /** @brief The buttons "Play" and "Flip A/B"; (0, 0) when not drawn. */
        ImVec2 play;
        ImVec2 flip;
        /** @brief The button "Try another input..." and, once it is open, the one that opens the viewer. */
        ImVec2 tryInput;
        ImVec2 openShift;
        /** @brief The point of each snapshot on the strip. */
        std::vector<ImVec2> points;
    };
    Hotspots const& LastHotspots() const noexcept { return hotspots_; }

private:
    /** @brief Reads the files again when one of them changed since the last read; rebuilds the
               model when they, the suites or the sources changed. */
    void ReadWhenChanged(TimeMachineContext const& context);
    /** @brief The dates of the files the page reads: it reads them again when this text changes. */
    std::string FilesStamp() const;
    /** @brief Keeps the chosen snapshots within the points of the model. */
    void ClampSelection();
    /** @brief Title, purpose and "Build timeline"; true when it was clicked. */
    bool DrawHeader(TimeMachineContext const& context);
    /** @brief How far a build is: a sentence, the last line of its console and the share done. */
    struct BuildProgress final
    {
        std::string sentence;
        std::string lastLine;
        float fraction = 0.F;
    };
    static BuildProgress ProgressOf(TimeMachineContext const& context);
    /** @brief The card of the timeline: its curve and what can be replayed, or why there is none yet. */
    std::optional<TimeMachineAction> DrawTimeline(TimeMachineContext const& context);
    /** @brief What the card says while the suite has no timeline. */
    void DrawEmpty(TimeMachineContext const& context);
    /** @brief The selector of the suite, at the end of the title, when there are several. */
    void DrawSuiteChoice();
    /** @brief One line: how far the build is, and the last line of its console. */
    void DrawBuildProgress(TimeMachineContext const& context);
    /** @brief The score of each snapshot against its update: one clickable point each. */
    void DrawStrip();
    /** @brief One point of the strip at `center`: its dot, its marks, its click and its tooltip. */
    void DrawStripPoint(std::size_t index, ImVec2 center);
    /** @brief The slider under the strip: one notch per snapshot. */
    void DrawSlider();
    /** @brief The chosen snapshot in a sentence, Play, "Compare with..." and Flip A/B. */
    std::optional<TimeMachineAction> DrawSnapshotActions(TimeMachineContext const& context);
    /** @brief "Try another input": the chosen snapshot in the viewer, with one input to change. */
    std::optional<TimeMachineAction> DrawInputShift(TimeMachineContext const& context, editor::Timeline const& timeline);
    /** @brief The selector of snapshot B. */
    void DrawCompareChoice();
    /** @brief The card of the learning history: what was kept, and the box that keeps it at the next training. */
    void DrawHistory(LaunchSettings& launch, TimeMachineContext const& context);

    std::filesystem::path checkpoints_;
    editor::TimelineDocument document_;
    TimeMachineModel model_;
    /** @brief Suite the user chose; empty until then. */
    std::string wantedSuite_;
    /** @brief Suites of the project and what a timeline is built from, at the last read: the
               model is rebuilt when they change. */
    std::vector<std::string> projectSuites_;
    editor::TimelineSources sources_;
    std::string stamp_;
    /** @brief When the files are looked at again, on ImGui's clock. */
    double lookAt_ = 0.;
    bool read_ = false;
    std::size_t selected_ = 0;
    std::optional<std::size_t> compared_;
    /** @brief True until the user chooses a snapshot: the page then starts on where it clicked. */
    bool followClick_ = true;
    InputShiftPanel inputShift_;
    Hotspots hotspots_;
};

} // namespace ppokit::studio
