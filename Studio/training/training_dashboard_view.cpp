// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The page Progress of a training: its journal as it grows, its state, its verdict and its views.
 * @details Each view has its file: progress_rewards.cpp, progress_learning.cpp, progress_probes.cpp (with
 * team_diagnostics_view.cpp), progress_speed.cpp, progress_settings.cpp and progress_compare.cpp.
 */
#include "training_dashboard_view.hpp"

#include "studio_theme.hpp"
#include "view_layout.hpp"

#include "ppokit/editor/probe_series.hpp"
#include "ppokit/editor/run_assistant.hpp"
#include "ppokit/editor/run_health.hpp"
#include "ppokit/editor/run_report.hpp"
#include "ppokit/editor/training_lock.hpp"
#include "ppokit/schema/project.hpp"
#include "ppokit/schema/task_schema.hpp"

#include <imgui.h>

#include <algorithm>
#include <chrono>
#include <string>
#include <system_error>
#include <utility>

namespace ppokit::studio {
namespace {

/** @brief Frames between two checks of the journal on disk while following (~0.5 s at 60 Hz). */
constexpr int FollowInterval = 30;
/** @brief A run with no new update for this long (and three update intervals) looks stopped. */
constexpr double StoppedAfterSeconds = 120.0;
/** @brief How often PollElsewhere looks. */
constexpr auto ElsewherePeriod = std::chrono::seconds(1);

/** @brief Whether the journal has something to read: a training creates it, then writes its first line. */
bool Begun(std::filesystem::path const& journal)
{
    std::error_code error;
    std::uintmax_t const size = std::filesystem::file_size(journal, error);
    return !error && size != 0;
}

} // namespace

TrainingDashboardView::TrainingDashboardView(std::filesystem::path journal, std::filesystem::path checkpoints,
    std::optional<schema::Project> project)
    : path_(std::move(journal)), checkpoints_(checkpoints.empty() ? path_.parent_path() : std::move(checkpoints)),
      project_(std::move(project))
{
    Refresh();
}

void TrainingDashboardView::SetRewardView(editor::RewardView view)
{
    view_ = view;
    RebuildSeries();
}

bool TrainingDashboardView::Refresh()
{
    waiting_ = !Begun(path_);
    if (waiting_)
    {
        std::error_code error;
        // Emptied by a training that starts again: what is shown stays until its first line.
        if (!log_ || !std::filesystem::exists(path_, error)) error_ = "Waiting for " + path_.filename().string() + " (no journal yet)";
        return false;
    }
    try
    {
        editor::RunLogFollower::Change const change = follower_.Read(log_);
        if (change == editor::RunLogFollower::Change::None)
        {
            return false;
        }
        if (change == editor::RunLogFollower::Change::Replaced)
        {
            metricSeries_.clear();
        }
    }
    catch (schema::SchemaError const& failure)
    {
        // Keep the last good journal on screen.
        error_ = failure.what();
        return false;
    }
    fileTime_ = follower_.WrittenAt();
    ShowLog();
    return true;
}

void TrainingDashboardView::ShowLog()
{
    comparison_.reset();
    comparisonError_.clear();
    discardAudit_ = true;
    auditText_.clear();
    error_.clear();
    RebuildSeries();
    weights_.Sync(*log_);
}

void TrainingDashboardView::SetSupervisor(ipc::Supervisor* supervisor) noexcept
{
    supervisor_ = supervisor;
}

void TrainingDashboardView::PollSupervisor()
{
    if (!supervisor_)
    {
        return;
    }
    if (std::optional<runtime::WeightAnswer> const answer = supervisor_->TakeAnswer())
    {
        weights_.Receive(*answer);
    }
}

void TrainingDashboardView::SetGoal(editor::RunGoal goal)
{
    if (goal.suite == goal_.suite && goal.curriculumCompleted == goal_.curriculumCompleted) return;
    goal_ = std::move(goal);
    RebuildSeries();
}

void TrainingDashboardView::RebuildSeries()
{
    if (!log_)
    {
        return;
    }
    rewardSeries_ = editor::RewardSeries(*log_, view_);
    returnSeries_ = editor::ReturnSeries(*log_);
    copies_ = editor::IsImitationJournal(*log_);
    copyScore_ = (copies_ || editor::IsImprovementJournal(*log_)) && project_ ? editor::ScoreOfCopy(*log_, project_->Evaluations(), project_->Checkpoints()) : std::nullopt;
    editor::ExtendMetricSeries(*log_, metricSeries_);
    health_ = editor::RunHealth(*log_);
    summary_ = editor::SummariseRun(health_);
    questions_ = editor::LearningQuestions(*log_);
    findings_ = editor::LearningAssistant(*log_, health_, questions_);
    endedSummary_ = editor::SummariseEndedRun(health_, *log_, !findings_.empty(), goal_);
    breakdown_ = editor::ReturnBreakdown(*log_);
    lastTime_.reset();
    for (auto update = log_->updates.rbegin(); update != log_->updates.rend() && !lastTime_; ++update)
    {
        lastTime_ = editor::TimeSharesOf(*update);
    }
    runTime_ = editor::RunTimeShares(*log_);
    stepsPerSecond_ = editor::StepsPerSecondSeries(*log_);
    standing_ = editor::StandingOnGoal(*log_, goal_.suite);
    steps_ = 0;
    for (runtime::UpdateRecord const& update : log_->updates) steps_ += update.rewards.steps;
    std::vector<std::string> const networks = editor::ProbeNetworks(*log_);
    probesMarked_ = std::any_of(networks.begin(), networks.end(),
        [this](std::string const& network) { return !editor::CheckProbes(*log_, network).empty(); });
    weightChanges_.clear();
    for (runtime::WeightChange const& change : log_->weightChanges)
    {
        weightChanges_.push_back(static_cast<double>(change.fromUpdate));
    }
}

void TrainingDashboardView::FollowJournal()
{
    if (!follow_ || ++framesSinceRefresh_ < FollowInterval) return;
    framesSinceRefresh_ = 0;
    Refresh();
}

std::optional<std::string> TrainingDashboardView::TakeSettingRequest()
{
    std::optional<std::string> request = std::move(settingRequest_);
    settingRequest_.reset();
    return request;
}

bool TrainingDashboardView::DrawHeader(ViewAction const& viewer)
{
    using Place = ViewAction::Place;
    enum Action : std::size_t { Viewer, Report, Follow, ReadAgain, Connect };
    PollReport();
    bool const writing = report_.valid();
    std::string const journal = path_.u8string();
    std::optional<std::size_t> const chosen = ViewHeader("Progress", nullptr,
        {viewer,
            {writing ? "Writing the report..." : "Open report",
                "One page that explains this run: verdict, curves with what they mean, possible reasons and how to test them. It "
                "opens in your browser and can be sent as it is.",
                log_ && !log_->updates.empty() && !writing, false, Place::Menu, std::nullopt},
            {follow_ ? "Stop following the run" : "Follow the run",
                follow_ ? "The page then stays as it is while the training goes on." : "The page then reads the journal as it grows.",
                true, false, Place::Menu, std::nullopt},
            {"Read again now", journal.c_str(), true, false, Place::Menu, std::nullopt},
            {ConnectRunLabel, ConnectRunHelp, true, false, connectionOffered_ ? Place::Menu : Place::Hidden, std::nullopt}});
    if (chosen == Report) StartReport();
    if (chosen == Follow) follow_ = !follow_;
    if (chosen == ReadAgain)
    {
        follower_.Forget();
        Refresh();
    }
    if (chosen == Connect) connectionRequested_ = true;
    return chosen == Viewer;
}

void TrainingDashboardView::Draw(ProgressPage const& page)
{
    PollSupervisor();
    FollowJournal();
    if (!log_)
    {
        DrawNothingYet(page);
        return;
    }
    team_ = page.team;
    DrawVerdict(page);
    DrawTabs();
    switch (tab_)
    {
    case Tab::Rewards:
        if (copies_) DrawCopy();
        else DrawRewards();
        break;
    case Tab::Learning:
        DrawLearning();
        break;
    case Tab::Probes:
        DrawProbes();
        break;
    case Tab::Speed:
        DrawSpeed();
        break;
    case Tab::Settings:
        DrawSettings();
        break;
    case Tab::Compare:
        DrawCompare();
        break;
    }
}

void TrainingDashboardView::DrawNothingYet(ProgressPage const& page)
{
    BeginCard("nothing");
    DrawCorner(page);
    if (!waiting_ && !error_.empty())
    {
        StatusLine(editor::Health::Watch, "The journal of the training cannot be read.", error_.c_str());
    }
    else
    {
        EmptyAction const connect{connectionOffered_ ? ConnectRunLabel : nullptr, ConnectRunHelp, EmptyAction::Look::Link, true};
        if (EmptyState(StudioIcon::Curve, "No curves yet",
                writtenBefore_ ? "They appear after the first update." : "Press Train: they appear after the first update.", connect))
            connectionRequested_ = true;
    }
    EndCard();
}

void TrainingDashboardView::DrawTabs()
{
    bool const advice = std::any_of(questions_.begin(), questions_.end(), [](editor::LearningQuestion const& question) {
        return question.health == editor::Health::Watch || question.health == editor::Health::Problem;
    });
    editor::ComputersStatus const* const computers = Trains() ? computers_.Read() : nullptr;
    // In the order of Tab.
    std::vector<Segment> const views{
        {copies_ ? "Score" : "Rewards", copies_ ? "How the copy does on the tests, beside its teacher."
                : "The return per episode, and where it comes from.", weights_.AnyEdited()},
        {"Learning", "What the statistics of the training say, and what to change.", advice},
        {"Probes", "What the blocks of the networks put out.", probesMarked_},
        {"Speed", "Where the time of the training goes.", computers != nullptr && !computers->message.empty()},
        {"Settings used", "The settings of this run, read only.", false},
        {"Compare", "This run beside the one of another project.", false}};
    if (std::optional<std::size_t> const chosen = Segments("views", views, static_cast<std::size_t>(tab_))) tab_ = static_cast<Tab>(*chosen);
}

std::vector<std::string> TrainingDashboardView::ComputersHelping()
{
    std::vector<std::string> helping;
    editor::ComputersStatus const* const status = Trains() ? computers_.Read() : nullptr;
    if (status == nullptr) return helping;
    for (editor::ComputerAtWork const& computer : status->computers)
        if (!computer.here && !computer.lost) helping.push_back(computer.part.id);
    return helping;
}

void TrainingDashboardView::PollReport()
{
    if (!report_.valid() || report_.wait_for(std::chrono::seconds(0)) != std::future_status::ready)
    {
        return;
    }
    std::filesystem::path const file = path_.parent_path() / editor::RunReportFile;
    std::string const failure = report_.get();
    if (!failure.empty()) reportNotice_ = {"The report was not written: " + failure, true};
    else if (openReport_(file)) reportNotice_ = {"Report written, it should open in your browser: " + file.u8string(), false};
    else reportNotice_ = {"Report written. Open it in a browser: " + file.u8string(), false};
}

void TrainingDashboardView::StartReport()
{
    if (!log_ || log_->updates.empty() || report_.valid()) return;
    try
    {
        // The verdict of the page is the one this page shows: a run that ended short of its test says so.
        bool const ended = !Trains() && !Starting();
        std::filesystem::path const file = path_.parent_path() / editor::RunReportFile;
        report_ = std::async(std::launch::async,
            [log = *log_, project = project_, file, ended, goal = goal_]() -> std::string {
            try
            {
                editor::RunReportOptions options;
                options.ended = ended;
                options.goal = goal;
                if (project)
                {
                    options.projectName = project->name;
                    // A page to send: its command names no folder of this computer.
                    options.xray = tools::AssistantXray(*project, log.updates.back().update, {});
                }
                editor::WriteRunReport(file, log, options);
                return {};
            }
            catch (std::exception const& error)
            {
                return error.what();
            }
        });
    }
    catch (std::exception const& error)
    {
        reportNotice_ = {std::string("The report was not written: ") + error.what(), true};
    }
}

void TrainingDashboardView::TrainingStarted()
{
    std::error_code error;
    auto const written = std::filesystem::last_write_time(path_, error);
    writtenBefore_ = error ? std::filesystem::file_time_type::min() : written;
    endedAt_.reset();
    elsewhere_ = false;
    // The report asked for is one of the run before.
    reportNotice_.reset();
}

void TrainingDashboardView::TrainingEnded()
{
    writtenBefore_.reset();
    endedAt_ = std::filesystem::file_time_type::clock::now();
    // The clock of a network drive may be ahead of this one.
    std::error_code error;
    if (auto const written = std::filesystem::last_write_time(path_, error); !error) endedAt_ = std::max(*endedAt_, written);
    if (follow_) Refresh();
}

void TrainingDashboardView::PollElsewhere()
{
    auto const now = std::chrono::steady_clock::now();
    if (elsewhereReadAt_ && now - *elsewhereReadAt_ < ElsewherePeriod) return;
    elsewhereReadAt_ = now;
    std::error_code error;
    auto const written = std::filesystem::last_write_time(path_, error);
    // A run known to have ended is not asked again: a training that starts must find its lock free.
    bool const known = error || (endedAt_ && written <= *endedAt_);
    if (writtenBefore_ || (!elsewhere_ && known))
    {
        elsewhere_ = false;
        return;
    }
    editor::TrainingLock const lock = editor::ReadTrainingLock(path_);
    elsewhere_ = lock == editor::TrainingLock::Held;
    if (lock == editor::TrainingLock::Free && !error) endedAt_ = written;
}

bool TrainingDashboardView::Trains() const
{
    if (!log_) return false;
    if (elsewhere_) return true;
    if (Ended()) return false;
    if (writtenBefore_) return true;
    // The journal is written at each update: its age says whether a run started elsewhere still trains.
    double const age = std::chrono::duration<double>(std::filesystem::file_time_type::clock::now() - fileTime_).count();
    std::size_t const updates = log_->updates.size();
    double const interval = updates == 0 ? 0.0 : log_->updates.back().elapsedSeconds / static_cast<double>(updates);
    return age < std::max(StoppedAfterSeconds, 3.0 * interval);
}

} // namespace ppokit::studio
