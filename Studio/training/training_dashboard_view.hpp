// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file studio/training_dashboard_view.hpp
 * @brief ImGui + ImPlot dashboard of a training run, read from its journal (metrics.jsonl).
 * @details A line says whether the run is still training; a summary line says, in plain
 * words, whether it is going well (editor/run_health.hpp). Six tabs:
 * - Rewards: the return per episode and what its trend means; "Where the return comes from"
 *   (one row per reward channel: its share, its reward per episode, its weight, which can be
 *   changed while the studio supervises the training); the weight history
 *   and the reward curves per channel (per step weighted or raw, per episode, cumulative)
 *   behind links;
 * - Learning: at most three questions, the verdict first then the curves with their
 *   thresholds (pace of the policy, exploration, critic), with a link to the Training
 *   setting a verdict says to change; the other statistics behind a link;
 * - Probes: the network and the statistic as segmented choices, a status line or one
 *   remark per block in plain words, one curve per block;
 * - Speed: where the wall-clock time goes (decisions, environment, record, rest of the
 *   collection, update) for the last update and the whole run as stacked bars, what would
 *   make the training faster in one sentence, and the environment steps per second;
 * - Compare: a snapshot of a reference project alongside this run;
 * - Settings: the run's hyper-parameters, read only.
 * Every curve, statistic and parameter has a help tooltip (ppokit/editor/ppo_help.hpp).
 *
 * With "Follow" on, what the journal gains is read as it grows. The weights edited here are sent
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

class TrainingDashboardView final
{
public:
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
     * @brief Draws the state of the run, its summary line and the tabs in the current ImGui window.
     * @param where The run in a few words, for the first line; Subtitle() when empty.
     * @param stage Where the curriculum of the project stands ("Stage 1 of 2: pair · ..."), on a
     *        line of its own that wraps: it stays readable however narrow the page is. Empty without curriculum.
     */
    void Draw(std::string const& where = {}, std::string const& stage = {});
    /** @brief "Update 4210 · trained 3 h 05": the run in a few words, for the header of the page; empty without journal. */
    std::string Subtitle() const;
    /**
     * @brief The Training setting a verdict link asked to open, once.
     * @return The name of a PPO parameter ("actor_learning_rate") after a click on such a link, else nothing.
     */
    std::optional<std::string> TakeSettingRequest();
    /** @brief Shows or hides the reward curves per channel, as their link does. */
    void SetCurvesShown(bool shown) noexcept { curvesShown_ = shown; }
    /** @brief Shows or hides the weight history, as its link does. */
    void SetHistoryShown(bool shown) noexcept { historyShown_ = shown; }
    /** @brief Shows or hides the statistics no question uses (policy loss...), as their link does. */
    void SetOtherStatisticsShown(bool shown) noexcept { otherStatisticsShown_ = shown; }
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
    /** @brief Opens a tab at the next Draw. */
    void SelectTab(Tab tab) noexcept { pendingTab_ = tab; }
    /** @brief Replaces what opens the report (OpenWithDefaultProgram): a test opens no browser. */
    void SetReportOpener(std::function<bool(std::filesystem::path const&)> open) { openReport_ = std::move(open); }
    /** @brief Opens the report once it is written, also while another page is shown. */
    void PollReport();
    /** @brief The middle of the "Open report" button; (0, 0) when the last frame did not draw it. */
    ImVec2 ReportButtonCenter() const noexcept { return reportButton_; }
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
    /** @brief Offers "Connect a terminal run" in the "..." menu, or not: a run is already followed. */
    void OfferConnection(bool offered) noexcept { connectionOffered_ = offered; }
    /** @brief True once after a click on "Connect a terminal run". */
    bool TakeConnectionRequest() noexcept { return std::exchange(connectionRequested_, false); }
    /** @brief Whether the training passed the last stage of its curriculum: a run that missed its goal is then not told to train longer. */
    void SetCurriculumCompleted(bool completed);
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
    /** @brief SetSelected for the tab requested by SelectTab. */
    int TabFlags(Tab tab) const noexcept;
    /** @brief Where the run is, whether it still trains, the report and the "..." menu, then the journal error if any. */
    void DrawRunLine(std::string const& where);
    /** @brief How the computers share the training in progress; nothing for a training of this one alone. */
    void DrawComputers();
    /** @brief The "..." menu, rarely needed: Follow, Reload and the connection to a run of a terminal. */
    void DrawMoreMenu();
    /** @brief "starting", "training", "ended" or "stopped or paused". */
    void DrawRunState();
    /** @brief Shows the journal as it was just read. */
    void ShowLog();
    /** @brief Whether the run takes weight changes now. */
    bool WeightsEditable() const;
    /** @brief "Open report": writes the page of `ppokit-run report` in the background, then opens it. */
    void DrawReport();
    void DrawRewards();
    /** @brief The return per episode: its latest value, what its trend means, its curve. */
    void DrawReturn();
    /**
     * @brief Keeps the height of a text that changes at each update, so that nothing under it moves while the run trains.
     * @param top Where the text started, as GetCursorPosY.
     * @param height The height kept, one of place_; a longer text raises it.
     */
    void KeepPlace(float top, float& height) const;
    /** @brief For imitation, in place of the rewards: its score on the tests, beside that of its teacher. */
    void DrawCopy();
    /** @brief "Where the return comes from": share, reward per episode and weight of each channel. */
    void DrawBreakdown();
    void DrawChannelRow(std::size_t channel, bool editable);
    /** @brief Apply at next update, Discard, and the answer of the run. */
    void DrawWeightActions();
    /** @brief Sends the edited weights to the supervised training. */
    void SendWeights();
    void DrawWeightHistory();
    /** @brief One curve per channel, in the reward view chosen. */
    void DrawRewardCurves();
    void DrawCompare();
    void DrawLearning();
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
    bool DrawTeamDiagnostics();
    std::uint64_t teamSample_ = 0; // zero follows the latest sampled update
    /** @brief Why there are no probes yet, and when they come. */
    void DrawNoProbes() const;
    void DrawProbeRemarks(std::string const& network);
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
    std::string reportText_;
    std::function<bool(std::filesystem::path const&)> openReport_ = OpenWithDefaultProgram;
    ImVec2 reportButton_;
    std::array<char, 4096> referenceProject_{};
    std::array<char, 512> comparisonSuite_{};
    std::optional<editor::RunComparison> comparison_;
    std::string comparisonError_;
    editor::RunLogFollower follower_{path_};
    std::optional<runtime::RunLog> log_;
    std::string error_;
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
    std::optional<Tab> pendingTab_;
    std::vector<bool> visible_;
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
    /** @brief While the run trains, the place kept for the texts that change with it, at this width of the page. */
    struct Place final
    {
        float width = 0.F;
        /** @brief Left edge of "Open report", after the age of the last update. */
        float report = 0.F;
        float verdict = 0.F;
        float message = 0.F;
    };
    Place place_;
    bool curriculumCompleted_ = false;
    std::vector<editor::LearningQuestion> questions_;
    std::vector<editor::ChannelShare> breakdown_;
    /** @brief Time of the last update that has a timing, and of the whole run (Speed). */
    std::optional<editor::TimeShares> lastTime_;
    std::optional<editor::TimeShares> runTime_;
    editor::Series stepsPerSecond_;
    bool curvesShown_ = false;
    bool historyShown_ = false;
    bool otherStatisticsShown_ = false;
    std::optional<std::string> settingRequest_;
    std::vector<double> weightChanges_;
    editor::LiveWeights weights_;
    ipc::Supervisor* supervisor_ = nullptr;
    std::size_t probeNetwork_ = 0;
    editor::ProbeStatistic probeStatistic_ = editor::ProbeStatistic::Deviation;
};

} // namespace ppokit::studio
