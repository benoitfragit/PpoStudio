// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The page Progress of a training, read from its journal (metrics.jsonl).
 * @details The first card says whether the agent learns, whether its goal is reached and what to look at
 * (editor/run_health.hpp), with the figures of the run and the stage of its curriculum. It keeps its place and its size
 * at rest and while the run trains. Under it, one view at a time:
 * - Rewards: the return per episode, where it comes from (one row per reward: its share, its part of an episode, its
 *   weight, which can be changed while the studio supervises the training); the curve of each reward and the changes of
 *   the weights are folded;
 * - Learning: what the assistant finds, then at most three questions, the verdict first then the curves with their
 *   thresholds, with a link to the setting a verdict says to change; the other statistics are folded;
 * - Probes: the diagnostics of a team, then the blocks of a network, one curve per block;
 * - Speed: where the time of the updates goes, what would make the training faster, and the steps per second;
 * - Settings used: the hyper-parameters of the run, read only;
 * - Compare: a snapshot of another project beside this run.
 * Every curve, statistic and parameter has a help tooltip (ppokit/editor/ppo_help.hpp).
 *
 * While it follows the run, what the journal gains is read as it grows. The weights edited here are sent
 * on the control channel of the training the studio supervises (ppokit/ipc/control.hpp).
 *
 * Needs a current ImGui and ImPlot context, nothing else (the tests run it headless).
 */
#pragma once

#include "assistant_xray.hpp"

#include "ppokit/editor/computers.hpp"
#include "ppokit/editor/learning_guide.hpp"
#include "ppokit/editor/live_weights.hpp"
#include "ppokit/editor/probe_series.hpp"
#include "ppokit/editor/run_compare.hpp"
#include "ppokit/editor/run_health.hpp"
#include "ppokit/editor/run_log_follower.hpp"
#include "ppokit/editor/imitation_progress.hpp"
#include "ppokit/editor/run_series.hpp"
#include "ppokit/ipc/control.hpp"
#include "ppokit/runtime/run_log.hpp"

#include "ppokit/schema/project.hpp"

#include "open_file.hpp"
#include "page_header.hpp"

#include <imgui.h>

#include <array>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <future>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace ppokit::studio {

/** @brief The studio follows and steers a training started from a terminal. */
inline constexpr char ConnectRunLabel[] = "Connect a terminal run";
inline constexpr char ConnectRunHelp[] = "Follow and steer a training started from a terminal: it gives a private argument to add "
                                         "to its command line.";

/** @brief What the window of the project adds to the first card of the page. */
struct ProgressPage final
{
    /** @brief The project trains by stages: the line of its stage keeps its place, also while the stage is not known yet. */
    bool staged = false;
    /** @brief Where its curriculum stands ("Stage 1 of 2: near \u00b7 44 % success, moves on at 80 %"); empty without one. */
    std::string stage;
    /** @brief The project trains a team: its blocks are probed by a setting of the training, those of one agent by a launch setting. */
    bool team = false;
    /** @brief What the window draws at the right end of the first card, and its width in pixels; nothing when empty. */
    std::function<void()> corner;
    float cornerWidth = 0.F;
};

/** @brief How the report asked for ended, for the message of the window. */
struct ReportNotice final
{
    std::string text;
    bool problem = false;
};

class TrainingDashboardView final
{
public:
    /** @brief The views of the page, in the order of their choices. */
    enum class Tab : std::uint8_t
    {
        Rewards,
        Learning,
        Probes,
        Speed,
        Settings,
        Compare,
    };

    explicit TrainingDashboardView(std::filesystem::path journal, std::filesystem::path checkpoints = {},
        std::optional<schema::Project> project = {});

    /**
     * @brief Draws the header of the page: `viewer`, and behind "..." the report, the reading of the journal and the
     *        connection to a run of a terminal.
     * @param viewer "Open viewer" or "Close viewer"; hidden when the project has no game to show.
     * @return True when `viewer` was clicked.
     */
    bool DrawHeader(ViewAction const& viewer = {"Open viewer", nullptr, true, false, ViewAction::Place::Hidden, std::nullopt});
    /** @brief Draws the verdict of the run and the view chosen in the current ImGui window. */
    void Draw(ProgressPage const& page = {});
    /**
     * @brief The Training setting a verdict link asked to open, once.
     * @return The name of a PPO parameter ("actor_learning_rate") after a click on such a link, else nothing.
     */
    std::optional<std::string> TakeSettingRequest();
    /** @brief Unfolds or folds the curve of each reward. */
    void SetCurvesShown(bool shown) noexcept { curvesShown_ = shown; }
    /** @brief Unfolds or folds the changes of the weights. */
    void SetHistoryShown(bool shown) noexcept { historyShown_ = shown; }
    /** @brief Unfolds or folds the statistics no question uses (policy loss...). */
    void SetOtherStatisticsShown(bool shown) noexcept { otherStatisticsShown_ = shown; }
    /** @brief Unfolds the numbers of the blocks of the network in Probes. */
    void SetBlockValuesShown(bool shown) noexcept { blockValuesShown_ = shown; }
    /** @brief Unfolds what each agent of a team chose, in Probes. */
    void SetTeamActionsShown(bool shown) noexcept { teamActionsShown_ = shown; }
    /** @brief Chooses the network and the statistic of the Probes tab. */
    void SelectProbes(std::size_t network, editor::ProbeStatistic statistic) noexcept
    {
        probeNetwork_ = network;
        probeStatistic_ = statistic;
    }

    /**
     * @brief Re-reads the journal if it changed on disk.
     * @return True when a new version was loaded. A malformed journal keeps the last good
     *         one on screen and shows the error.
     */
    bool Refresh();
    /** @brief Once per frame, or per turn of a minimised window: refreshes now and then, unless told not to follow. */
    void FollowJournal();

    /** @brief Loaded journal, or null before the run wrote its start event. */
    runtime::RunLog const* Log() const noexcept { return log_ ? &*log_ : nullptr; }
    std::string const& Error() const noexcept { return error_; }
    void SetFollow(bool follow) noexcept { follow_ = follow; }
    void SetRewardView(editor::RewardView view);
    /** @brief Chooses the view the page shows. */
    void SelectTab(Tab tab) noexcept { tab_ = tab; }
    /** @brief Replaces what opens the report (OpenWithDefaultProgram): a test opens no browser. */
    void SetReportOpener(std::function<bool(std::filesystem::path const&)> open) { openReport_ = std::move(open); }
    /** @brief "Open report": writes the page of `ppokit-run report` in the background; PollReport then opens it. */
    void StartReport();
    /** @brief Opens the report once it is written, also while another page is shown. */
    void PollReport();
    /** @brief Once after a report was written or could not be: what to say of it. */
    std::optional<ReportNotice> TakeReportNotice() { return std::exchange(reportNotice_, std::nullopt); }
    /** @brief The weights being edited for the running training. */
    editor::LiveWeights& Weights() noexcept { return weights_; }
    /** @brief Takes the supervised training's answer to the weights sent, if it has arrived. */
    void PollSupervisor();
    /** @brief Routes weight edits to the supervised training; null when the studio supervises none. */
    void SetSupervisor(ipc::Supervisor* supervisor) noexcept;
    /** @brief The studio starts a training: the journal may be the one of the run before until its first update. */
    void TrainingStarted();
    /** @brief The training the studio started has ended: what the journal holds now is no longer being written. */
    void TrainingEnded();
    /**
     * @brief Looks once a second whether a training started elsewhere (a terminal) writes the journal:
     *        its end is then shown at once. To call at every frame, also while another page is shown.
     */
    void PollElsewhere();
    /** @brief Whether a training this studio did not start runs in the project, as of the last PollElsewhere. */
    bool TrainsElsewhere() const noexcept { return elsewhere_; }
    /** @brief The other computers that help the training now, by their identities. */
    std::vector<std::string> ComputersHelping();
    /** @brief Offers "Connect a terminal run" in the "..." menu and on the empty page, or not: a run is already followed. */
    void OfferConnection(bool offered) noexcept { connectionOffered_ = offered; }
    /** @brief True once after a click on "Connect a terminal run". */
    bool TakeConnectionRequest() noexcept { return std::exchange(connectionRequested_, false); }
    /** @brief What the training is for: its summary says, once it ended, whether it got there. */
    void SetGoal(editor::RunGoal goal);
    /** @brief Whether the journal on screen belongs to a run that still trains, also one started elsewhere. */
    bool Trains() const;
    /**
     * @brief Audits the evaluation X-ray of the latest policy in the background, as "Check evaluation X-ray"
     *        does. When none was recorded, TakeXrayRequest asks for one, once.
     */
    void CheckXray();
    /** @brief The suite whose X-ray the page asks the studio to record; it then answers with XrayRecorded. */
    std::optional<std::string> TakeXrayRequest() { return std::exchange(xrayRequest_, std::nullopt); }
    /** @brief The recording asked for has ended, or could not start: the audit looks again and says what it finds. */
    void XrayRecorded();
    /** @brief Whether that audit, or the recording it waits for, still runs. */
    bool CheckingXray() const noexcept { return audit_.valid() || recordingXray_; }

private:
    /** @brief The page of a project without a journal: what to do to get one. */
    void DrawNothingYet(ProgressPage const& page);
    /** @brief What the window draws at the right end of the first line of the card that opens the page. */
    static void DrawCorner(ProgressPage const& page);
    /** @brief The first card: the verdict, its reason, the figures of the run and the stage of its curriculum. */
    void DrawVerdict(ProgressPage const& page);
    void DrawFigures();
    /** @brief "training \u00b7 3 s ago", "starting", "ended 7 s ago": what the run does, under its number of updates. */
    std::string StateText() const;
    /** @brief The choices of the views: a dot marks those where something is to look at. */
    void DrawTabs();
    /** @brief How the computers share the training in progress; nothing for a training of this one alone. */
    void DrawComputers();
    /** @brief Shows the journal as it was just read. */
    void ShowLog();
    /** @brief Whether the run takes weight changes now. */
    bool WeightsEditable() const;
    void DrawRewards();
    /** @brief The return per episode: its latest value, what its trend means, its curve. */
    void DrawReturn();
    /** @brief For imitation, in place of the rewards: its score on the tests, beside that of its teacher. */
    void DrawCopy();
    /** @brief "Where the return comes from": share, reward per episode and weight of each channel. */
    void DrawBreakdown();
    void DrawChannelRow(std::size_t channel, bool editable);
    /** @brief At the end of the title: Discard and Apply while a weight is edited, else the answer of the run. */
    void DrawWeightActions();
    /** @brief Sends the edited weights to the supervised training. */
    void SendWeights();
    void DrawWeightHistory();
    /** @brief One curve per channel, in the reward view chosen. */
    void DrawRewardCurves();
    void DrawCompare();
    /** @brief The project and the suite to compare with. @return True when the comparison is asked for. */
    bool DrawReference();
    void CompareWithReference();
    /** @brief Forgets the comparison, and the X-ray check that followed its suite. */
    void ForgetComparison();
    void DrawComparison(editor::RunComparison const& comparison);
    void DrawLearning();
    /** @brief The card of the assistant: what it finds, and the check of the evaluation X-ray. */
    void DrawAssistant();
    /** @brief Takes the answer of the audit, or the request to record that it calls for. */
    void PollXray();
    void StartXrayAudit();
    /** @brief One question: its technical name, its verdict with a link to the setting, its curves. */
    void DrawQuestion(editor::LearningQuestion const& question);
    /** @brief The curve of a PPO statistic of the journal, or null. */
    editor::Series const* SeriesOf(std::string const& metric) const;
    /** @brief The statistics of the journal no question shows. */
    std::vector<editor::Series const*> OtherStatistics() const;
    void DrawStatistics(std::vector<editor::Series const*> const& statistics);
    void DrawProbes();
    /** @brief The agents of a team at one of its samples. @return False when the journal has none. */
    bool DrawTeamDiagnostics();
    std::uint64_t teamSample_ = 0; // zero follows the latest sampled update
    bool team_ = false; // ProgressPage::team of this frame
    /** @brief Why there are no probes yet, and how they come. */
    void DrawNoProbes();
    /** @brief The choices of the network and of the statistic. */
    void DrawProbeChoices(std::vector<std::string> const& networks);
    void DrawProbeRemarks(runtime::ProbeRecord const& record);
    void DrawProbePlot(std::string const& network);
    /** @brief "Where the time goes": the shares of the last update and of the run, the hint, the steps per second. */
    void DrawSpeed();
    /** @brief The legend of the time bars: each part, its share of the whole run (as the hint says it), its help on hover. */
    void DrawTimeLegend(editor::TimeShares const& shares);
    void DrawSettings();
    void RebuildSeries();

    std::filesystem::path path_;
    std::filesystem::path checkpoints_;
    editor::ComputersStatusFile computers_{checkpoints_};
    std::optional<schema::Project> project_;
    std::vector<std::string> findings_;
    std::string auditText_;
    std::future<tools::XrayCheck> audit_;
    bool discardAudit_ = false;
    std::optional<std::string> xrayRequest_;
    /** @brief From the request of a recording to its end. */
    bool recordingXray_ = false;
    /** @brief The audit that runs follows a recording: it asks for no other. */
    bool xrayRecorded_ = false;
    /** @brief The report being written: its error, empty when it worked. */
    std::future<std::string> report_;
    std::optional<ReportNotice> reportNotice_;
    std::function<bool(std::filesystem::path const&)> openReport_ = OpenWithDefaultProgram;
    std::array<char, 4096> referenceProject_{};
    std::array<char, 512> comparisonSuite_{};
    std::optional<editor::RunComparison> comparison_;
    std::string comparisonError_;
    editor::RunLogFollower follower_{path_};
    std::optional<runtime::RunLog> log_;
    std::string error_;
    /** @brief The last look found nothing to read yet: `error_` then says what is awaited, not what is wrong. */
    bool waiting_ = false;
    std::filesystem::file_time_type fileTime_{};
    /** @brief While a training of the studio runs: when the journal was last written before it started. */
    std::optional<std::filesystem::file_time_type> writtenBefore_;
    /** @brief When the last training ended, as far as the studio saw it; a journal written later is news. */
    std::optional<std::filesystem::file_time_type> endedAt_;
    bool elsewhere_ = false;
    bool connectionOffered_ = false;
    bool connectionRequested_ = false;
    std::optional<std::chrono::steady_clock::time_point> elsewhereReadAt_;
    bool Starting() const { return writtenBefore_ && log_ && (log_->updates.empty() || fileTime_ == *writtenBefore_); }
    bool Ended() const { return endedAt_ && fileTime_ <= *endedAt_; }
    bool follow_ = true;
    int framesSinceRefresh_ = 0;
    editor::RewardView view_ = editor::RewardView::WeightedStepMean;
    Tab tab_ = Tab::Rewards;
    std::vector<editor::Series> rewardSeries_;
    editor::Series returnSeries_;
    /** @brief The run copies a teacher (imitation), and its score once it was tested. */
    bool copies_ = false;
    std::optional<editor::CopyScore> copyScore_;
    std::vector<editor::Series> metricSeries_;
    std::vector<editor::HealthCard> health_;
    editor::RunSummary summary_;
    /** @brief The summary once the run no longer trains (editor::SummariseEndedRun). */
    editor::RunSummary endedSummary_;
    /** @brief Where the run stands on its goal, once it was tested, and the steps it was trained on. */
    std::optional<editor::GoalStanding> standing_;
    std::size_t steps_ = 0;
    /** @brief A block of the last probes has a remark. */
    bool probesMarked_ = false;
    editor::RunGoal goal_;
    std::vector<editor::LearningQuestion> questions_;
    std::vector<editor::ChannelShare> breakdown_;
    /** @brief Time of the last update that has a timing, and of the whole run (Speed). */
    std::optional<editor::TimeShares> lastTime_;
    std::optional<editor::TimeShares> runTime_;
    editor::Series stepsPerSecond_;
    bool curvesShown_ = false;
    bool historyShown_ = false;
    bool otherStatisticsShown_ = false;
    bool blockValuesShown_ = false;
    bool teamActionsShown_ = false;
    std::optional<std::string> settingRequest_;
    std::vector<double> weightChanges_;
    editor::LiveWeights weights_;
    ipc::Supervisor* supervisor_ = nullptr;
    std::size_t probeNetwork_ = 0;
    editor::ProbeStatistic probeStatistic_ = editor::ProbeStatistic::Deviation;
};

} // namespace ppokit::studio
