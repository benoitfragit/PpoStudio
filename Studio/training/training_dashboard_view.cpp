// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file studio/training_dashboard_view.cpp
 * @brief Drawing of the run dashboard: its state, its summary line, and the tabs Rewards,
 *        Learning, Probes, Speed, Settings and Compare.
 */
#include "training_dashboard_view.hpp"

#include "help_tooltip.hpp"
#include "plot_curve.hpp"
#include "studio_theme.hpp"
#include "view_layout.hpp"

#include "ppokit/core/dqn_settings.hpp"
#include "ppokit/core/imitation_settings.hpp"
#include "ppokit/core/sac_settings.hpp"
#include "ppokit/editor/number_text.hpp"
#include "ppokit/editor/algorithm_catalog.hpp"
#include "ppokit/editor/ppo_help.hpp"
#include "ppokit/editor/recent_projects.hpp"
#include "ppokit/editor/run_health.hpp"
#include "ppokit/editor/run_report.hpp"
#include "ppokit/schema/project.hpp"
#include "ppokit/editor/run_assistant.hpp"
#include "ppokit/editor/training_lock.hpp"
#include "ppokit/schema/task_schema.hpp"

#include <imgui.h>
#include <implot.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cmath>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>

namespace ppokit::studio {
namespace {

/** @brief Frames between two checks of the journal on disk while following (~0.5 s at 60 Hz). */
constexpr int FollowInterval = 30;
constexpr float RewardPlotHeight = 240.F;
constexpr float MetricPlotHeight = 150.F;
/** @brief A run with no new update for this long (and three update intervals) looks stopped. */
constexpr double StoppedAfterSeconds = 120.0;
/** @brief How often PollElsewhere looks. */
constexpr auto ElsewherePeriod = std::chrono::seconds(1);
/** @brief Width of the bar of a channel's share of the return, in font sizes. */
constexpr float ShareBarInEms = 10.F;
/** @brief Height of a stacked bar of Speed, in text lines. */
constexpr float TimeBarInLines = 1.2F;
/** @brief Side of a colour square of the Speed legend, in font sizes. */
constexpr float LegendSquareInEms = 0.7F;
/** @brief Gap between two entries of the Speed legend, in font sizes. */
constexpr float LegendGapInEms = 1.2F;
/** @brief Half of a length: what centres one thing in another. */
constexpr float Half = 0.5F;
/** @brief Width of the caption column before a stacked bar of Speed, in font sizes. */
constexpr float TimeCaptionInEms = 7.F;

constexpr editor::RewardView RewardViews[] = {editor::RewardView::WeightedStepMean,
    editor::RewardView::EpisodeMean, editor::RewardView::Cumulative, editor::RewardView::StepMean};

/** @brief Journal metrics compared with the target KL of the run. */
bool IsKlMetric(std::string const& name)
{
    return name == "approx_kl" || name == "max_approx_kl" || name == "max_sampled_kl";
}

/** @brief A setting of the journal header, or nothing. */
std::optional<double> SettingOf(runtime::RunLog const& log, char const* wanted)
{
    for (auto const& [name, value] : log.header.settings)
    {
        if (name == wanted)
        {
            return value;
        }
    }
    return std::nullopt;
}

/** @brief A reward with its sign, as the breakdown shows it: "+12.1", "-0.4". */
std::string SignedText(double value)
{
    char text[32];
    std::snprintf(text, sizeof(text), "%+.3g", value);
    return text;
}

/** @brief Name of a network of the probes as a choice: "actor" reads "Actor". */
std::string Capitalised(std::string text)
{
    if (!text.empty())
    {
        text[0] = static_cast<char>(std::toupper(static_cast<unsigned char>(text[0])));
    }
    return text;
}

/** @brief One curve in the accent color: a plot that holds a single series needs no legend. */
void PlotAccent(editor::Series const& series)
{
    if (series.values.empty())
    {
        return;
    }
    ImPlot::SetNextLineStyle(PrimaryAccent);
    // A first point alone makes no line: it is marked, or the plot looks empty.
    PlotCurve(series.label.c_str(), series, ImPlotLineFlags_SkipNaN, series.values.size() == 1 ? ImPlotMarker_Circle : ImPlotMarker_None);
}

/**
 * @brief A level a curve is compared with: an amber horizontal line, named on the axis.
 * @param series The curve compared: the line spans its updates, so that the axis fits both.
 */
void PlotReference(editor::Series const* series, double level, char const* label)
{
    ImVec4 const color = HealthColor(editor::Health::Watch);
    if (series != nullptr && !series->updates.empty())
    {
        double const updates[2] = {series->updates.front(), series->updates.back()};
        double const levels[2] = {level, level};
        ImPlot::SetNextLineStyle(color);
        ImPlot::PlotLine(label, updates, levels, 2);
    }
    ImPlot::TagY(level, color, "%s", label);
}

/**
 * @brief Color of a part of the time: shades of the accent, from the full accent (decisions)
 *        to near the outline color (update), so that the bar stays in the studio's one color.
 */
/**
 * @brief Colours of the parts of the time, in TimeParts order: hues far apart, so that the
 *        legend and the bars tell the five parts apart at a glance.
 */
constexpr std::array<ImVec4, editor::TimePartCount> TimePartColors{ImVec4(0.58F, 0.70F, 0.82F, 1.F),
    ImVec4(0.45F, 0.74F, 0.53F, 1.F), ImVec4(0.89F, 0.69F, 0.38F, 1.F), ImVec4(0.66F, 0.56F, 0.84F, 1.F),
    ImVec4(0.86F, 0.47F, 0.47F, 1.F)};

ImVec4 TimePartColor(std::size_t part)
{
    return TimePartColors[part % TimePartColors.size()];
}

/** @brief Seconds with two or three significant digits ("0.42 s", "12.5 s"). */
std::string SecondsText(double seconds)
{
    char text[32];
    std::snprintf(text, sizeof(text), "%.3g s", seconds);
    return text;
}

/** @brief "Environment: 6 s (50 %)", for the tooltip of a part of a bar. */
std::string PartText(editor::TimeShares const& shares, editor::TimePart part)
{
    return std::string(editor::TimePartLabel(part)) + ": " + SecondsText(shares.Seconds(part)) + " ("
        + editor::ShareText(shares.Share(part)) + ")";
}

/**
 * @brief One stacked bar: its caption, the parts of the time from left to right, the total
 *        on the right. Hovering a part says its name, its seconds and its share.
 */
void TimeBar(char const* caption, editor::TimeShares const& shares)
{
    ImGui::AlignTextToFramePadding();
    ImGui::TextColored(MutedText, "%s", caption);
    float const em = ImGui::GetFontSize();
    ImGui::SameLine(em * TimeCaptionInEms);
    std::string const total = SecondsText(shares.Total());
    // The total is drawn in the monospace font: it is measured in it, so that its unit is not cut.
    PushMonoFont();
    float const totalWidth = ImGui::CalcTextSize(total.c_str()).x;
    PopMonoFont();
    float const width = std::max(em, ImGui::GetContentRegionAvail().x - totalWidth - ImGui::GetStyle().ItemSpacing.x);
    float const height = ImGui::GetTextLineHeight() * TimeBarInLines;
    ImVec2 const corner = ImGui::GetCursorScreenPos();
    ImGui::InvisibleButton(caption, ImVec2(width, height));
    bool const hovered = ImGui::IsItemHovered();
    float const mouse = ImGui::GetIO().MousePos.x;
    ImDrawList& drawList = *ImGui::GetWindowDrawList();
    float left = corner.x;
    for (std::size_t index = 0; index < editor::TimePartCount; ++index)
    {
        editor::TimePart const part = editor::TimeParts[index];
        float const right = left + width * static_cast<float>(shares.Share(part));
        if (right <= left)
        {
            continue;
        }
        drawList.AddRectFilled(ImVec2(left, corner.y), ImVec2(right, corner.y + height),
            ImGui::GetColorU32(TimePartColor(index)));
        if (hovered && mouse >= left && mouse < right)
        {
            ImGui::SetTooltip("%s", PartText(shares, part).c_str());
        }
        left = right;
    }
    ImGui::SameLine();
    MonoText(total.c_str(), FaintText);
}

/** @brief Inspect one recorded update without averaging across networks or filling gaps. */
void DrawBlockValues(runtime::ProbeRecord const& record)
{
    if (!ImGui::TreeNodeEx("Inspect block values", ImGuiTreeNodeFlags_SpanAvailWidth))
    {
        return;
    }
    MutedWrapped("SD is the standard deviation of the outputs. Gradient is the recorded mean L2 norm.");
    auto number = [](double value) { return std::isfinite(value) ? editor::GeneralText(value, 5) : "missing"; };
    if (ImGui::BeginTable("probe-values", 3, ImGuiTableFlags_BordersInnerH))
    {
        ImGui::TableSetupColumn("Block", ImGuiTableColumnFlags_WidthStretch, 1.F);
        ImGui::TableSetupColumn("Outputs", ImGuiTableColumnFlags_WidthStretch, 1.8F);
        ImGui::TableSetupColumn("Gradient", ImGuiTableColumnFlags_WidthStretch, 1.F);
        ImGui::TableHeadersRow();
        for (auto const& block : record.blocks)
        {
            ImGui::TableNextColumn();
            ImGui::TextWrapped("%s", block.block.c_str());
            MutedWrapped(block.type.c_str());
            ImGui::TableNextColumn();
            if (block.samples == 0)
            {
                MutedWrapped("No output samples");
            }
            else
            {
                ImGui::TextWrapped("%zu values", block.samples);
                ImGui::TextWrapped("Mean %s / SD %s", number(block.mean).c_str(), number(block.deviation).c_str());
                ImGui::TextWrapped("Range %s to %s", number(block.minimum).c_str(), number(block.maximum).c_str());
            }
            ImGui::TableNextColumn();
            if (block.hasGradient)
            {
                ImGui::TextWrapped("%s", number(block.gradientNorm).c_str());
            }
            else
            {
                MutedWrapped("Not recorded");
            }
        }
        ImGui::EndTable();
    }
    ImGui::TreePop();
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
    std::error_code error;
    if (!std::filesystem::exists(path_, error))
    {
        error_ = "Waiting for " + path_.filename().string() + " (no journal yet)";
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
    if (visible_.size() != log_->header.channels.size())
    {
        visible_.assign(log_->header.channels.size(), true);
    }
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

void TrainingDashboardView::SetCurriculumCompleted(bool completed)
{
    if (completed == curriculumCompleted_) return;
    curriculumCompleted_ = completed;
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
    endedSummary_ = editor::SummariseEndedRun(health_, *log_, !findings_.empty(), curriculumCompleted_);
    breakdown_ = editor::ReturnBreakdown(*log_);
    lastTime_.reset();
    for (auto update = log_->updates.rbegin(); update != log_->updates.rend() && !lastTime_; ++update)
    {
        lastTime_ = editor::TimeSharesOf(*update);
    }
    runTime_ = editor::RunTimeShares(*log_);
    stepsPerSecond_ = editor::StepsPerSecondSeries(*log_);
    weightChanges_.clear();
    for (runtime::WeightChange const& change : log_->weightChanges)
    {
        weightChanges_.push_back(static_cast<double>(change.fromUpdate));
    }
}

std::string TrainingDashboardView::Subtitle() const
{
    if (!log_)
    {
        return {};
    }
    std::size_t const updates = log_->updates.size();
    double const elapsed = updates == 0 ? 0.0 : log_->updates.back().elapsedSeconds;
    return "Update " + std::to_string(updates) + " \xC2\xB7 trained " + editor::FormatDuration(elapsed);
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

void TrainingDashboardView::Draw(std::string const& where, std::string const& stage)
{
    PollSupervisor();
    FollowJournal();
    std::error_code error;
    if (!log_ && !std::filesystem::exists(path_, error))
    {
        TitleText("No curves yet");
        MutedWrapped(writtenBefore_ ? "They appear after the first update." : "Press Train: they appear after the first update.");
        return;
    }
    bool const trains = Trains() || Starting();
    if (float const width = ImGui::GetContentRegionAvail().x; !trains || place_.width != width)
    {
        // Two lines each: the verdict is a sentence and its detail, the message one text that wraps.
        place_ = {width, 0.F, 2.F * ImGui::GetTextLineHeightWithSpacing(),
            2.F * ImGui::GetTextLineHeight() + ImGui::GetStyle().ItemSpacing.y};
    }
    DrawRunLine(where.empty() ? Subtitle() : where);
    if (!log_)
    {
        return;
    }
    if (!stage.empty())
    {
        // Under the line of the run, not at its end: the game shown beside the curves leaves little width.
        ImGui::PushTextWrapPos(0.F);
        ImGui::TextUnformatted(stage.c_str());
        ImGui::PopTextWrapPos();
    }
    DrawComputers();
    // A run that ended short of its tests is not "going well", however green its checks are.
    editor::RunSummary const& summary = trains ? summary_ : endedSummary_;
    float const top = ImGui::GetCursorPosY();
    StatusLine(summary.health, summary.headline.c_str(), summary.sentence.c_str());
    KeepPlace(top, place_.verdict);
    ImGui::Spacing();
    if (ImGui::BeginTabBar("dashboard", ImGuiTabBarFlags_DrawSelectedOverline))
    {
        // The tab title says when edited weights are not sent yet.
        int const rewardFlags = TabFlags(Tab::Rewards)
            | (weights_.AnyEdited() ? ImGuiTabItemFlags_UnsavedDocument : ImGuiTabItemFlags_None);
        if (ImGui::BeginTabItem(copies_ ? "Score" : "Rewards", nullptr, rewardFlags))
        {
            if (copies_) DrawCopy();
            else DrawRewards();
            ImGui::EndTabItem();
        }
        if (ImGui::BeginTabItem("Learning", nullptr, TabFlags(Tab::Learning)))
        {
            DrawLearning();
            ImGui::EndTabItem();
        }
        if (ImGui::BeginTabItem("Probes", nullptr, TabFlags(Tab::Probes)))
        {
            DrawProbes();
            ImGui::EndTabItem();
        }
        if (ImGui::BeginTabItem("Speed", nullptr, TabFlags(Tab::Speed)))
        {
            DrawSpeed();
            ImGui::EndTabItem();
        }
        if (ImGui::BeginTabItem("Settings used", nullptr, TabFlags(Tab::Settings)))
        {
            DrawSettings();
            ImGui::EndTabItem();
        }
        if (ImGui::BeginTabItem("Compare", nullptr, TabFlags(Tab::Compare)))
        {
            DrawCompare();
            ImGui::EndTabItem();
        }
        pendingTab_.reset();
        ImGui::EndTabBar();
    }
}

void TrainingDashboardView::DrawComputers()
{
    // What the file says of a training that has ended is no longer news.
    editor::ComputersStatus const* const status = Trains() ? computers_.Read() : nullptr;
    if (status == nullptr || status->computers.empty()) return;
    if (!status->message.empty()) StatusLine(editor::Health::Watch, status->Event().c_str(), status->EventDetail().c_str());
    ImGui::TextUnformatted(status->Headline().c_str());
    ItemTooltip(status->Times().c_str());
    std::string const parts = status->Parts();
    if (parts.empty()) return;
    ContinueLine(ImGui::CalcTextSize(parts.c_str()).x);
    ImGui::TextColored(MutedText, "%s", parts.c_str());
    ItemTooltip(status->Times().c_str());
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

int TrainingDashboardView::TabFlags(Tab tab) const noexcept
{
    return pendingTab_ == tab ? ImGuiTabItemFlags_SetSelected : ImGuiTabItemFlags_None;
}

void TrainingDashboardView::PollReport()
{
    if (!report_.valid() || report_.wait_for(std::chrono::seconds(0)) != std::future_status::ready)
    {
        return;
    }
    std::filesystem::path const file = path_.parent_path() / editor::RunReportFile;
    std::string const failure = report_.get();
    reportText_ = !failure.empty() ? "The report was not written: " + failure
        : openReport_(file) ? "Report written, it should open in your browser: " + file.u8string()
                            : "Report written. Open it in a browser: " + file.u8string();
}

void TrainingDashboardView::DrawReport()
{
    reportButton_ = ImVec2();
    PollReport();
    std::filesystem::path const file = path_.parent_path() / editor::RunReportFile;
    if (!log_ || log_->updates.empty())
    {
        return;
    }
    ImGui::SameLine();
    if (Trains() || Starting())
    {
        place_.report = std::max(place_.report, ImGui::GetCursorPosX());
        ImGui::SetCursorPosX(place_.report);
    }
    bool const writing = report_.valid();
    ImGui::BeginDisabled(writing);
    bool const clicked = ImGui::Button(writing ? "Writing report...###report" : "Open report###report");
    ImGui::EndDisabled();
    ImVec2 const from = ImGui::GetItemRectMin();
    ImVec2 const to = ImGui::GetItemRectMax();
    reportButton_ = ImVec2(Half * (from.x + to.x), Half * (from.y + to.y));
    ItemTooltip("One page that explains this run: verdict, curves with what they mean, possible reasons and how to "
                "test them. It opens in your browser and can be sent as it is.");
    if (clicked)
    {
        reportText_.clear();
        try
        {
            // The verdict of the page is the one this page shows: a run that ended short of its test says so.
            bool const ended = !Trains() && !Starting();
            report_ = std::async(std::launch::async,
                [log = *log_, project = project_, file, ended, completed = curriculumCompleted_]() -> std::string {
                try
                {
                    editor::RunReportOptions options;
                    options.ended = ended;
                    options.curriculumCompleted = completed;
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
            reportText_ = std::string("The report was not written: ") + error.what();
        }
    }
}

void TrainingDashboardView::DrawMoreMenu()
{
    if (ImGui::Button("...")) ImGui::OpenPopup("more");
    ItemTooltip("How this page reads the journal of the run.");
    if (!ImGui::BeginPopup("more")) return;
    ImGui::MenuItem("Follow the run", nullptr, &follow_);
    if (ImGui::MenuItem("Read again now"))
    {
        follower_.Forget();
        Refresh();
    }
    ItemTooltip(path_.string().c_str());
    if (connectionOffered_)
    {
        connectionRequested_ = ImGui::MenuItem(ConnectRunLabel) || connectionRequested_;
        ItemTooltip(ConnectRunHelp);
    }
    ImGui::EndPopup();
}

void TrainingDashboardView::DrawRunLine(std::string const& where)
{
    ImGui::AlignTextToFramePadding();
    if (log_)
    {
        ImGui::TextUnformatted(where.c_str());
        ImGui::SameLine();
        DrawRunState();
    }
    else
    {
        ImGui::TextColored(MutedText, "%s", path_.filename().string().c_str());
    }
    DrawReport();
    ImGui::SameLine();
    DrawMoreMenu();
    if (!reportText_.empty())
    {
        MutedWrapped(reportText_.c_str());
    }
    if (!error_.empty())
    {
        if (log_)
        {
            // The last good journal stays on screen.
            StatusLine(editor::Health::Watch, "The journal cannot be read any further.", error_.c_str());
        }
        else
        {
            MutedWrapped(error_.c_str());
        }
    }
}

void TrainingDashboardView::TrainingStarted()
{
    std::error_code error;
    auto const written = std::filesystem::last_write_time(path_, error);
    writtenBefore_ = error ? std::filesystem::file_time_type::min() : written;
    endedAt_.reset();
    elsewhere_ = false;
    reportText_.clear();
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

void TrainingDashboardView::DrawRunState()
{
    double const age = std::chrono::duration<double>(std::filesystem::file_time_type::clock::now() - fileTime_).count();
    std::string const since = editor::FormatDuration(age);
    ImGui::AlignTextToFramePadding();
    if (WeightsEditable() && supervisor_->LastState() == ipc::State::Paused)
        ImGui::TextColored(MutedText, "\xC2\xB7 paused (last update %s ago)", since.c_str());
    else if (Starting())
        ImGui::TextColored(HealthColor(editor::Health::Good), "\xC2\xB7 starting (no new update yet)");
    else if (Trains())
        ImGui::TextColored(HealthColor(editor::Health::Good), "\xC2\xB7 training (last update %s ago)", since.c_str());
    else if (Ended())
        ImGui::TextColored(MutedText, "\xC2\xB7 ended (last update %s ago)", since.c_str());
    else
        ImGui::TextColored(MutedText, "\xC2\xB7 stopped or paused (no update for %s)", since.c_str());
}

bool TrainingDashboardView::WeightsEditable() const
{
    return supervisor_ != nullptr && supervisor_->Connected();
}

void TrainingDashboardView::DrawRewards()
{
    // The question of a training that goes on from a copy: has it passed the teacher?
    if (copyScore_) DrawCopy();
    DrawReturn();
    DrawBreakdown();
    ImGui::Spacing();
    if (!log_->weightChanges.empty())
    {
        if (ImGui::TextLink(historyShown_ ? "Hide the weight history###weight-history" : "Weight history###weight-history"))
        {
            historyShown_ = !historyShown_;
        }
        ItemTooltip("The weight changes made during this run, update by update.");
        ImGui::SameLine();
    }
    if (ImGui::TextLink(curvesShown_ ? "Hide the reward curves per channel###reward-curves"
                                     : "Show the reward curves per channel###reward-curves"))
    {
        curvesShown_ = !curvesShown_;
    }
    ItemTooltip("One curve per reward channel: per step, per episode or cumulated.");
    if (historyShown_)
    {
        DrawWeightHistory();
    }
    if (curvesShown_)
    {
        DrawRewardCurves();
    }
}

void TrainingDashboardView::DrawCopy()
{
    if (!copyScore_)
    {
        MutedWrapped("No test yet: they show how the copy does when it plays by itself. The Learning tab says how close its "
                     "decisions are to those of its teacher.");
        return;
    }
    editor::CopyScore const& score = *copyScore_;
    TitleText(score.improves ? "The agent and its teacher" : "The copy and its teacher");
    MutedWrapped(score.Sentence().c_str());
    std::string const read = score.metric + " on '" + score.suite + "', " + (score.lowerIsBetter ? "lower" : "higher")
        + " is better. One point per test during the training.";
    if (ImPlot::BeginPlot("##copy", ImVec2(-1.F, MetricPlotHeight), ImPlotFlags_NoLegend | ImPlotFlags_NoMenus))
    {
        ImPlot::SetupAxes("update", nullptr, ImPlotAxisFlags_AutoFit, ImPlotAxisFlags_AutoFit);
        PlotAccent(score.copy);
        if (score.teacher) PlotReference(&score.copy, *score.teacher, "teacher");
        ImPlot::EndPlot();
    }
    MutedWrapped(read.c_str());
}

void TrainingDashboardView::KeepPlace(float top, float& height) const
{
    if (!Trains() && !Starting()) return;
    float const used = ImGui::GetCursorPosY() - top;
    height = std::max(height, used);
    if (height > used) ImGui::Dummy(ImVec2(0.F, std::max(0.F, height - used - ImGui::GetStyle().ItemSpacing.y)));
}

void TrainingDashboardView::DrawReturn()
{
    TitleText("Return per episode");
    // The first card of the run is the episode return: its value, then what its trend means.
    if (!health_.empty())
    {
        editor::HealthCard const& card = health_.front();
        ImGui::SameLine();
        MonoText(card.value.c_str(), HealthColor(card.health));
        float const top = ImGui::GetCursorPosY();
        MutedWrapped(card.message.c_str());
        KeepPlace(top, place_.message);
    }
    if (ImPlot::BeginPlot("##return", ImVec2(-1.F, MetricPlotHeight), ImPlotFlags_NoLegend | ImPlotFlags_NoMenus))
    {
        ImPlot::SetupAxes("update", nullptr, ImPlotAxisFlags_AutoFit, ImPlotAxisFlags_AutoFit);
        PlotAccent(returnSeries_);
        if (!weightChanges_.empty())
        {
            ImPlot::SetNextLineStyle(FaintText);
            ImPlot::PlotInfLines("weights changed", weightChanges_.data(), static_cast<int>(weightChanges_.size()));
        }
        ImPlot::EndPlot();
    }
    if (!weightChanges_.empty())
    {
        ImGui::TextColored(FaintText, "Vertical lines: the reward weights changed.");
    }
}

void TrainingDashboardView::DrawBreakdown()
{
    bool const editable = WeightsEditable();
    SectionHeader("Where the return comes from",
        editable ? "per episode \xC2\xB7 change a weight and it applies to the running training" : "per episode");
    if (breakdown_.empty())
    {
        MutedWrapped("No episode has ended yet: the rewards per episode and their shares come with the first one.");
    }
    if (ImGui::BeginTable("breakdown", 4, ImGuiTableFlags_SizingStretchProp | ImGuiTableFlags_BordersInnerH))
    {
        ImGui::TableSetupColumn("Channel", ImGuiTableColumnFlags_WidthStretch, 3.F);
        ImGui::TableSetupColumn("Share", ImGuiTableColumnFlags_WidthStretch, 2.5F);
        ImGui::TableSetupColumn("Reward", ImGuiTableColumnFlags_WidthStretch, 1.5F);
        ImGui::TableSetupColumn("Weight", ImGuiTableColumnFlags_WidthStretch, 3.F);
        ImGui::PushStyleColor(ImGuiCol_Text, MutedText);
        ImGui::TableHeadersRow();
        ImGui::PopStyleColor();
        for (std::size_t channel = 0; channel < weights_.Channels(); ++channel)
        {
            DrawChannelRow(channel, editable);
        }
        ImGui::EndTable();
    }
    if (editable)
    {
        DrawWeightActions();
    }
}

void TrainingDashboardView::DrawChannelRow(std::size_t channel, bool editable)
{
    runtime::RunChannel const& entry = log_->header.channels[channel];
    ImGui::PushID(static_cast<int>(channel));
    ImGui::TableNextRow();
    ImGui::TableNextColumn();
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted(entry.label.c_str());
    ItemTooltip(("Channel " + entry.name + ". Its weighted contribution is shown before any final reward clamp.").c_str());
    ImGui::TableNextColumn();
    if (channel < breakdown_.size())
    {
        // The bar sits on the line of the fields of its row.
        ImGui::SetCursorPosY(ImGui::GetCursorPosY() + ImGui::GetStyle().FramePadding.y);
        ThinBar(static_cast<float>(breakdown_[channel].share), ImGui::GetFontSize() * ShareBarInEms);
        char share[32];
        std::snprintf(share, sizeof(share), "%.0f %% of the rewards per episode", 100.0 * breakdown_[channel].share);
        ItemTooltip(share);
    }
    ImGui::TableNextColumn();
    if (channel < breakdown_.size())
    {
        ImGui::AlignTextToFramePadding();
        MonoText(SignedText(breakdown_[channel].reward).c_str(), ImGui::GetStyleColorVec4(ImGuiCol_Text));
    }
    ImGui::TableNextColumn();
    if (!editable)
    {
        char weight[32];
        std::snprintf(weight, sizeof(weight), "%g", weights_.Current(channel));
        ImGui::AlignTextToFramePadding();
        MonoText(weight, ImGui::GetStyleColorVec4(ImGuiCol_Text));
        ItemTooltip("It can be changed here while a training started from the Studio runs.");
    }
    else
    {
        double draft = weights_.Draft(channel);
        // About 1 % of the weight per pixel, so that small and large weights both drag well.
        float const speed = static_cast<float>(std::max(std::abs(weights_.Current(channel)), 0.1) * 0.01);
        ImGui::SetNextItemWidth(ImGui::GetFontSize() * 7.F);
        PushMonoFont();
        if (ImGui::DragScalar("##draft", ImGuiDataType_Double, &draft, speed, nullptr, nullptr, "%.4g"))
        {
            weights_.SetDraft(channel, draft);
        }
        PopMonoFont();
        char help[160];
        std::snprintf(help, sizeof(help), "Drag, or double-click to type. Sent only when you press Apply.\n"
                                          "In force: %g (at start: %g)", weights_.Current(channel), entry.weight);
        ItemTooltip(help);
        if (weights_.Edited(channel))
        {
            ImGui::SameLine();
            ImGui::TextColored(HealthColor(editor::Health::Watch), "edited \xC2\xB7 in force %g", weights_.Current(channel));
        }
    }
    ImGui::PopID();
}

void TrainingDashboardView::DrawWeightActions()
{
    bool const pending = weights_.Status() == editor::LiveWeights::State::Pending;
    ImGui::BeginDisabled(!weights_.AnyEdited() || pending);
    if (ImGui::Button("Apply at next update"))
    {
        SendWeights();
    }
    ItemTooltip("Send the edited weights to the run; it answers at its next update, saves them with its "
                "settings, and the change appears as a vertical line on the return.");
    ImGui::SameLine();
    if (ImGui::Button("Discard"))
    {
        weights_.Discard();
    }
    ItemTooltip("Back to the weights in force");
    ImGui::EndDisabled();
    if (weights_.Status() == editor::LiveWeights::State::Idle)
    {
        return;
    }
    bool const applied = weights_.Status() == editor::LiveWeights::State::Applied;
    std::string const answer = weights_.Message() + (pending ? " (the run must be training)" : "");
    ContinueLine(ImGui::CalcTextSize(answer.c_str()).x);
    ImGui::PushStyleColor(ImGuiCol_Text, HealthColor(applied ? editor::Health::Good : editor::Health::Watch));
    ImGui::TextWrapped("%s", answer.c_str());
    ImGui::PopStyleColor();
}

void TrainingDashboardView::SendWeights()
{
    if (!supervisor_)
    {
        return;
    }
    if (std::optional<runtime::WeightRequest> const request = weights_.SendLive())
    {
        if (!supervisor_->SetRewards(*request))
        {
            weights_.Receive({request->id, false, "Another command is pending or the request is too large"});
        }
    }
}

void TrainingDashboardView::DrawWeightHistory()
{
    SectionHeader("Weight history", "changes during this run");
    for (runtime::WeightChange const& change : log_->weightChanges)
    {
        std::string line = "From update " + std::to_string(change.fromUpdate) + ":";
        for (std::size_t channel = 0; channel < change.weights.size() && channel < change.previous.size(); ++channel)
        {
            if (change.weights[channel] != change.previous[channel])
            {
                std::ostringstream text;
                text << "  " << log_->header.channels[channel].label << " " << change.previous[channel] << " -> "
                     << change.weights[channel];
                line += text.str();
            }
        }
        ImGui::TextWrapped("%s", line.c_str());
    }
}

void TrainingDashboardView::DrawRewardCurves()
{
    SectionHeader("Reward per channel");
    bool first = true;
    for (editor::RewardView const view : RewardViews)
    {
        editor::HelpEntry const* const help = editor::FindHelp(editor::RewardViewName(view));
        if (!first)
        {
            ImGui::SameLine();
        }
        first = false;
        if (ToggleChip(help->title, view_ == view, nullptr))
        {
            SetRewardView(view);
        }
        HelpTooltip(*help);
    }
    // Channel toggles, with their label and weight.
    for (std::size_t channel = 0; channel < log_->header.channels.size(); ++channel)
    {
        runtime::RunChannel const& entry = log_->header.channels[channel];
        bool visible = visible_[channel];
        ImGui::PushID(static_cast<int>(channel));
        if (channel != 0)
        {
            ContinueLine(ImGui::GetFrameHeight() + ImGui::GetStyle().ItemInnerSpacing.x + ImGui::CalcTextSize(entry.label.c_str()).x);
        }
        if (ImGui::Checkbox(entry.label.c_str(), &visible))
        {
            visible_[channel] = visible;
        }
        ImGui::PopID();
        char help[160];
        std::snprintf(help, sizeof(help), "Channel %s\nweight now: %g (at start: %g)", entry.name.c_str(),
            weights_.Current(channel), entry.weight);
        ItemTooltip(help);
    }
    if (ImPlot::BeginPlot("##rewards", ImVec2(-1.F, RewardPlotHeight)))
    {
        ImPlot::SetupAxes("update", editor::FindHelp(editor::RewardViewName(view_))->title,
            ImPlotAxisFlags_AutoFit, ImPlotAxisFlags_AutoFit);
        ImPlot::SetupLegend(ImPlotLocation_NorthEast, ImPlotLegendFlags_Outside);
        for (std::size_t channel = 0; channel < rewardSeries_.size(); ++channel)
        {
            if (visible_[channel])
            {
                PlotCurve(rewardSeries_[channel].label.c_str(), rewardSeries_[channel]);
            }
        }
        if (view_ == editor::RewardView::EpisodeMean)
        {
            PlotCurve(returnSeries_.label.c_str(), returnSeries_);
        }
        if (!weightChanges_.empty())
        {
            ImPlot::PlotInfLines("weights changed", weightChanges_.data(), static_cast<int>(weightChanges_.size()));
        }
        ImPlot::EndPlot();
    }
}

editor::Series const* TrainingDashboardView::SeriesOf(std::string const& metric) const
{
    auto const found = std::find_if(metricSeries_.begin(), metricSeries_.end(),
        [&metric](editor::Series const& series) { return series.name == metric; });
    return found != metricSeries_.end() ? &*found : nullptr;
}

std::vector<editor::Series const*> TrainingDashboardView::OtherStatistics() const
{
    std::vector<editor::Series const*> others;
    for (editor::Series const& series : metricSeries_)
    {
        bool const asked = std::any_of(questions_.begin(), questions_.end(), [&series](editor::LearningQuestion const& question) {
            return std::any_of(question.figures.begin(), question.figures.end(),
                [&series](editor::LearningFigure const& figure) { return figure.metric == series.name; });
        });
        if (!asked)
        {
            others.push_back(&series);
        }
    }
    return others;
}

void TrainingDashboardView::DrawCompare()
{
    MutedWrapped("A is the reference project. B is the displayed run. Compare again to refresh the snapshot.");
    auto input = [this](char const* label, char const* hint, auto& buffer) {
        ImGui::SetNextItemWidth(-1.F);
        bool const entered = ImGui::InputTextWithHint(label, hint, buffer.data(), buffer.size(),
            ImGuiInputTextFlags_EnterReturnsTrue);
        if (ImGui::IsItemEdited())
        {
            comparison_.reset();
            comparisonError_.clear();
            auditText_.clear();
            discardAudit_ = true;
        }
        return entered;
    };
    bool const projectEntered = input("##reference", "A: project folder", referenceProject_);
    bool const suiteEntered = input("##suite", "Evaluation suite (optional)", comparisonSuite_);
    bool const ready = referenceProject_.front() != '\0' && error_.empty();
    ImGui::BeginDisabled(!ready);
    bool const compare = ImGui::Button("Compare runs");
    ImGui::EndDisabled();
    if (ready && (compare || projectEntered || suiteEntered))
    {
        comparison_.reset();
        comparisonError_.clear();
        auditText_.clear();
        discardAudit_ = true;
        try
        {
            auto const project = schema::LoadProject(editor::TypedPath(referenceProject_.data()));
            if (!std::filesystem::is_regular_file(project.Journal()))
                throw std::runtime_error("Reference journal is missing or not a regular file.");
            auto const reference = runtime::LoadRunLog(project.Journal());
            comparison_ = editor::CompareRuns(reference, *log_, project.Checkpoints(), checkpoints_, comparisonSuite_.data());
        }
        catch (std::exception const& failure)
        {
            comparisonError_ = failure.what();
        }
    }
    if (!comparisonError_.empty()) MutedWrapped(comparisonError_.c_str());
    if (!comparison_ || !error_.empty()) return;

    ImGui::PushTextWrapPos();
    for (auto const& message : comparison_->messages) ImGui::TextUnformatted(message.c_str());
    ImGui::PopTextWrapPos();
    int plotIndex = 0;
    for (auto const& curve : comparison_->curves)
    {
        ImGui::TextWrapped("%s", curve.a.label.c_str());
        ImGui::PushID(plotIndex++);
        if (ImPlot::BeginPlot("##comparison", ImVec2(-1.F, MetricPlotHeight), ImPlotFlags_NoMenus))
        {
            ImPlot::SetupAxes("update", nullptr, ImPlotAxisFlags_AutoFit, ImPlotAxisFlags_AutoFit);
            ImPlot::SetupLegend(ImPlotLocation_NorthEast, ImPlotLegendFlags_Outside);
            PlotCurve("A", curve.a, ImPlotLineFlags_None, ImPlotMarker_Circle);
            PlotCurve("B", curve.b, ImPlotLineFlags_None, ImPlotMarker_Square);
            ImPlot::EndPlot();
        }
        ImGui::PopID();
    }
}

void TrainingDashboardView::DrawLearning()
{
    PollXray();
    if (error_.empty())
    {
        auto const* reference = comparison_ ? &*comparison_ : nullptr;
        for (auto const& line : editor::AssistantText(*log_, findings_, reference, auditText_))
            ImGui::TextWrapped("%s", line.c_str());
        if (recordingXray_) MutedWrapped("Recording an evaluation X-ray...");
        else if (audit_.valid()) MutedWrapped("Checking X-ray...");
        else if (project_ && !log_->updates.empty())
        {
            if (ImGui::Button("Check evaluation X-ray")) CheckXray();
            ItemTooltip("Plays the test episodes again and checks that every decision of the agent is reproduced.");
        }
        ImGui::Separator();
    }
    if (metricSeries_.empty())
    {
        MutedWrapped("No update yet: the training statistics come with the first one.");
        return;
    }
    for (editor::LearningQuestion const& question : questions_)
    {
        ImGui::PushID(question.question.c_str());
        DrawQuestion(question);
        ImGui::PopID();
    }
    std::vector<editor::Series const*> const others = OtherStatistics();
    if (others.empty())
    {
        return;
    }
    bool const policyLoss = std::any_of(others.begin(), others.end(),
        [](editor::Series const* series) { return series->name == "policy_loss"; });
    std::size_t const further = others.size() - (policyLoss ? 1U : 0U);
    std::string label = otherStatisticsShown_ ? "Hide " : "Show ";
    if (policyLoss)
    {
        label += "policy loss";
        if (further != 0)
        {
            label += " and " + std::to_string(further) + " other statistic" + (further == 1 ? "" : "s");
        }
    }
    else
    {
        label += std::to_string(further) + " other statistic" + (further == 1 ? "" : "s");
    }
    ImGui::Spacing();
    if (ImGui::TextLink((label + "###other-statistics").c_str()))
    {
        otherStatisticsShown_ = !otherStatisticsShown_;
    }
    if (otherStatisticsShown_)
    {
        DrawStatistics(others);
    }
}

void TrainingDashboardView::CheckXray()
{
    if (CheckingXray() || !project_ || !log_ || log_->updates.empty()) return;
    xrayRecorded_ = false;
    StartXrayAudit();
}

void TrainingDashboardView::XrayRecorded()
{
    recordingXray_ = false;
    if (audit_.valid() || !project_ || !log_ || log_->updates.empty()) return;
    xrayRecorded_ = true;
    StartXrayAudit();
}

void TrainingDashboardView::StartXrayAudit()
{
    discardAudit_ = false;
    auditText_.clear();
    try
    {
        std::string const suite = comparison_ ? comparisonSuite_.data() : "";
        audit_ = std::async(std::launch::async, tools::CheckLatestXray, *project_, log_->updates.back().update, suite);
    }
    catch (std::exception const&) { auditText_ = "X-ray unavailable. Cannot start audit."; }
}

void TrainingDashboardView::PollXray()
{
    if (!audit_.valid() || audit_.wait_for(std::chrono::seconds(0)) != std::future_status::ready) return;
    tools::XrayCheck const check = audit_.get();
    if (discardAudit_) return;
    if (!check.suiteToRecord.empty() && !xrayRecorded_)
    {
        xrayRequest_ = check.suiteToRecord;
        recordingXray_ = true;
        return;
    }
    auditText_ = check.text;
}

void TrainingDashboardView::DrawQuestion(editor::LearningQuestion const& question)
{
    ImGui::Spacing();
    TitleText(question.question.c_str(), 1.15F);
    ImGui::TextColored(FaintText, "%s", question.technical.c_str());
    // The answer first, then the curves.
    StatusLine(question.health, question.verdict.c_str());
    if (!question.setting.empty())
    {
        editor::HelpEntry const* const help = editor::FindHelp(question.setting);
        std::string const link = std::string("Open \"") + (help != nullptr ? help->title : question.setting.c_str())
            + "\" in Training";
        ContinueLine(ImGui::CalcTextSize(link.c_str()).x);
        if (ImGui::TextLink(link.c_str()))
        {
            settingRequest_ = question.setting;
        }
        ItemTooltip("Shows this setting in Training > Settings. A change applies to the next training.");
    }
    if (!ImGui::BeginTable("figures", static_cast<int>(std::max<std::size_t>(question.figures.size(), 2)),
            ImGuiTableFlags_SizingStretchSame))
    {
        return;
    }
    for (editor::LearningFigure const& figure : question.figures)
    {
        ImGui::TableNextColumn();
        editor::HelpEntry const* const help = editor::FindHelp(figure.metric);
        ImGui::TextColored(MutedText, "%s", help != nullptr ? help->title : figure.metric.c_str());
        if (help != nullptr)
        {
            HelpTooltip(*help);
        }
        ImGui::SameLine();
        MonoText(figure.text.c_str(), ImGui::GetStyleColorVec4(ImGuiCol_Text));
        std::string const id = "##" + figure.metric;
        if (ImPlot::BeginPlot(id.c_str(), ImVec2(-1.F, MetricPlotHeight), ImPlotFlags_NoLegend | ImPlotFlags_NoMenus))
        {
            ImPlot::SetupAxes(nullptr, nullptr, ImPlotAxisFlags_AutoFit, ImPlotAxisFlags_AutoFit);
            editor::Series const* const series = SeriesOf(figure.metric);
            if (series != nullptr)
            {
                PlotAccent(*series);
            }
            if (figure.reference)
            {
                PlotReference(series, *figure.reference, figure.referenceLabel.c_str());
            }
            ImPlot::EndPlot();
        }
    }
    ImGui::EndTable();
}

void TrainingDashboardView::DrawStatistics(std::vector<editor::Series const*> const& statistics)
{
    if (!ImGui::BeginTable("statistics", 2, ImGuiTableFlags_SizingStretchSame))
    {
        return;
    }
    for (editor::Series const* series : statistics)
    {
        ImGui::TableNextColumn();
        editor::HelpEntry const* const help = editor::FindHelp(series->name);
        ImGui::TextColored(MutedText, "%s", series->label.c_str());
        if (help != nullptr)
        {
            HelpTooltip(*help);
        }
        std::string const id = "##" + series->name;
        if (ImPlot::BeginPlot(id.c_str(), ImVec2(-1.F, MetricPlotHeight), ImPlotFlags_NoLegend | ImPlotFlags_NoMenus))
        {
            ImPlot::SetupAxes(nullptr, nullptr, ImPlotAxisFlags_AutoFit, ImPlotAxisFlags_AutoFit);
            PlotAccent(*series);
            // A KL of any kind is read against the target of the run.
            std::optional<double> const target = SettingOf(*log_, "target_kl");
            if (IsKlMetric(series->name) && target && *target > 0.0)
            {
                PlotReference(series, *target, "target KL");
            }
            ImPlot::EndPlot();
        }
    }
    ImGui::EndTable();
}

void TrainingDashboardView::DrawProbes()
{
    bool const team = DrawTeamDiagnostics();
    std::vector<std::string> const networks = editor::ProbeNetworks(*log_);
    if (networks.empty())
    {
        if (!team) DrawNoProbes();
        return;
    }
    probeNetwork_ = std::min(probeNetwork_, networks.size() - 1);
    float const right = ImGui::GetCursorScreenPos().x + ImGui::GetContentRegionAvail().x;
    auto continueRow = [right](char const* label, float gap) {
        float const width = ImGui::CalcTextSize(label, nullptr, true).x + 2.F * ImGui::GetStyle().FramePadding.x;
        if (ImGui::GetItemRectMax().x + gap + width <= right)
        {
            ImGui::SameLine(0.F, gap);
        }
    };
    for (std::size_t network = 0; network < networks.size(); ++network)
    {
        std::string const label = Capitalised(networks[network]) + "###network-" + std::to_string(network);
        if (network != 0) continueRow(label.c_str(), 0.F);
        if (ToggleChip(label.c_str(), probeNetwork_ == network, "The network whose blocks are shown."))
        {
            probeNetwork_ = network;
        }
    }
    bool first = true;
    for (editor::ProbeStatistic const statistic : editor::ProbeStatistics)
    {
        editor::HelpEntry const* const help = editor::FindHelp(editor::ProbeStatisticName(statistic));
        continueRow(help->title, first ? ImGui::GetFontSize() * 1.5F : 0.F);
        first = false;
        if (ToggleChip(help->title, probeStatistic_ == statistic, nullptr))
        {
            probeStatistic_ = statistic;
        }
        HelpTooltip(*help);
    }
    ImGui::Spacing();
    DrawProbeRemarks(networks[probeNetwork_]);
    DrawProbePlot(networks[probeNetwork_]);
}

void TrainingDashboardView::DrawNoProbes() const
{
    double const every = SettingOf(*log_, "probe_every").value_or(0.0);
    MutedWrapped("No block measurements in this run yet. They show which layers saturate or stop learning.");
    MutedWrapped("To record them, train again after one change. One agent: Launch settings > Probes. "
                 "A team: Training settings > Probe the network blocks, or Launch settings > MAPPO diagnostics.");
    if (every > 0.0)
    {
        char text[128];
        std::snprintf(text, sizeof(text), "This run measures every %g updates.", every);
        MutedWrapped(text);
    }
}

void TrainingDashboardView::DrawProbeRemarks(std::string const& network)
{
    auto const latest = std::find_if(log_->probes.rbegin(), log_->probes.rend(),
        [&](runtime::ProbeRecord const& record) { return record.network == network; });
    if (latest == log_->probes.rend()) return;

    auto const checked = std::count_if(latest->blocks.begin(), latest->blocks.end(),
        [](runtime::BlockProbe const& block) { return block.samples != 0 && block.hasGradient; });
    std::string const scope = "Probe update " + std::to_string(latest->update) + " / " + network;
    if (checked == 0)
    {
        StatusLine(editor::Health::Unknown, "No sampled blocks with parameters.", scope.c_str());
        DrawBlockValues(*latest);
        return;
    }
    std::vector<editor::ProbeRemark> const remarks = editor::CheckProbes(*log_, network);
    std::string const coverage = scope + " / blocks checked: " + std::to_string(checked) + " of "
        + std::to_string(latest->blocks.size());
    if (remarks.empty())
    {
        StatusLine(editor::Health::Unknown, "No threshold crossed.", coverage.c_str());
    }
    else
    {
        MutedWrapped(coverage.c_str());
        for (editor::ProbeRemark const& remark : remarks)
        {
            StatusLine(editor::Health::Watch, remark.message.c_str());
        }
    }
    DrawBlockValues(*latest);
}

void TrainingDashboardView::DrawProbePlot(std::string const& network)
{
    if (!ImPlot::BeginPlot("##probes", ImVec2(-1.F, RewardPlotHeight), ImPlotFlags_NoMenus))
    {
        return;
    }
    editor::HelpEntry const* const help = editor::FindHelp(editor::ProbeStatisticName(probeStatistic_));
    ImPlot::SetupAxes("update", help->title, ImPlotAxisFlags_AutoFit, ImPlotAxisFlags_AutoFit);
    ImPlot::SetupLegend(ImPlotLocation_NorthEast, ImPlotLegendFlags_Outside);
    bool const logarithmic = probeStatistic_ == editor::ProbeStatistic::GradientNorm;
    if (logarithmic)
    {
        // Gradient sizes span orders of magnitude: a vanishing block must stay visible.
        ImPlot::SetupAxisScale(ImAxis_Y1, ImPlotScale_Log10);
    }
    for (std::string const& block : editor::ProbeBlocks(*log_, network))
    {
        // Preserve gaps and keep isolated observations visible on either side.
        PlotCurve(block.c_str(), editor::ProbeSeries(*log_, network, block, probeStatistic_), ImPlotLineFlags_None,
            ImPlotMarker_Circle, logarithmic);
    }
    ImPlot::EndPlot();
}

void TrainingDashboardView::DrawSpeed()
{
    if (!lastTime_ || !runTime_)
    {
        MutedWrapped("This journal has no timing: the time each update spends choosing actions, stepping the "
                     "environments and optimizing is recorded by recent versions of ppokit-run. Train again to see "
                     "where the time goes.");
        return;
    }
    SectionHeader("Where the time goes", "wall-clock time of the updates");
    TimeBar("Last update", *lastTime_);
    TimeBar("Whole run", *runTime_);
    DrawTimeLegend(*runTime_);
    ImGui::Spacing();
    // The advice follows the whole run, as the legend: one slow update says less than all of them.
    StatusLine(editor::Health::Unknown, editor::SpeedHint(*runTime_, editor::LearnerOf(*log_)).c_str());
    ImGui::Spacing();
    editor::HelpEntry const* const help = editor::FindHelp(stepsPerSecond_.name);
    ImGui::TextColored(MutedText, "%s", stepsPerSecond_.label.c_str());
    if (help != nullptr)
    {
        HelpTooltip(*help);
    }
    if (!stepsPerSecond_.values.empty())
    {
        ImGui::SameLine();
        char text[32];
        std::snprintf(text, sizeof(text), "%.0f", stepsPerSecond_.values.back());
        MonoText(text, ImGui::GetStyleColorVec4(ImGuiCol_Text));
        ImGui::SameLine();
        ImGui::TextColored(FaintText, "at the last update");
    }
    if (ImPlot::BeginPlot("##steps-per-second", ImVec2(-1.F, MetricPlotHeight), ImPlotFlags_NoLegend | ImPlotFlags_NoMenus))
    {
        ImPlot::SetupAxes(nullptr, nullptr, ImPlotAxisFlags_AutoFit, ImPlotAxisFlags_AutoFit);
        PlotAccent(stepsPerSecond_);
        ImPlot::EndPlot();
    }
}

void TrainingDashboardView::DrawTimeLegend(editor::TimeShares const& shares)
{
    float const square = ImGui::GetFontSize() * LegendSquareInEms;
    float const line = ImGui::GetTextLineHeight();
    ImGui::TextColored(FaintText, "Whole run:");
    for (std::size_t index = 0; index < editor::TimePartCount; ++index)
    {
        editor::TimePart const part = editor::TimeParts[index];
        std::string const text = std::string(editor::TimePartLabel(part)) + " " + editor::ShareText(shares.Share(part));
        ContinueLine(square + ImGui::GetStyle().ItemSpacing.x + ImGui::CalcTextSize(text.c_str()).x,
            ImGui::GetFontSize() * (index == 0 ? Half : LegendGapInEms));
        ImVec2 const corner = ImGui::GetCursorScreenPos();
        ImGui::Dummy(ImVec2(square, line));
        ImGui::GetWindowDrawList()->AddRectFilled(ImVec2(corner.x, corner.y + (line - square) * Half),
            ImVec2(corner.x + square, corner.y + (line + square) * Half), ImGui::GetColorU32(TimePartColor(index)));
        ImGui::SameLine();
        ImGui::TextColored(MutedText, "%s", text.c_str());
        if (editor::HelpEntry const* const help = editor::TimePartHelp(part))
        {
            HelpTooltip(*help);
        }
    }
}

void TrainingDashboardView::DrawSettings()
{
    MutedWrapped("Read only: as at the start of this run. A change made since applies from the next Train on.");
    if (!BeginSettings("run-settings"))
    {
        return;
    }
    // Each algorithm but PPO has its own names of choices and help, known here by a setting it alone has.
    auto const& settings = log_->header.settings;
    auto const has = [&settings](std::string_view name) {
        return std::any_of(settings.begin(), settings.end(), [&](auto const& setting) { return setting.first == name; });
    };
    char const* const algorithm = has(core::SpecOf(core::ImitationParameter::ValidationEvery).name) ? "imitation"
        : has(core::SpecOf(core::SacParameter::RandomSteps).name) ? "sac"
        : has(core::SpecOf(core::DqnParameter::ReplaySteps).name) ? "dqn" : nullptr;
    auto const& catalog = editor::AlgorithmCatalog();
    auto const entry = std::find_if(catalog.begin(), catalog.end(),
        [&](editor::AlgorithmEntry const& one) { return algorithm != nullptr && std::string_view(one.name) == algorithm; });
    bool const own = entry != catalog.end();
    core::PpoParameterSpec const* const specs = own ? entry->specs : core::PpoParameterSpecs.data();
    std::size_t const count = own ? entry->count : core::PpoParameterCount;
    for (auto const& setting : settings)
    {
        std::string const& name = setting.first;
        double const value = setting.second;
        auto const* const spec = std::find_if(specs, specs + count, [&](auto const& one) { return name == one.name; });
        editor::HelpEntry const* const help = own && spec != specs + count
            ? &entry->help()[static_cast<std::size_t>(spec - specs)]
            : editor::FindHelp(name);
        ImGui::PushID(name.c_str());
        BeginSettingRow(help != nullptr ? help->title : name.c_str());
        if (help != nullptr)
        {
            HelpTooltip(*help);
        }
        SettingExplanation(help != nullptr ? help->what : nullptr);
        char text[32];
        std::snprintf(text, sizeof(text), "%g", value);
        char const* const choice = spec != specs + count ? core::ChoiceName(*spec, value) : nullptr;
        ImGui::AlignTextToFramePadding();
        MonoText(choice != nullptr ? choice : text, ImGui::GetStyleColorVec4(ImGuiCol_Text));
        SettingState(SettingMark::None);
        ImGui::PopID();
    }
    EndSettings();
}

} // namespace ppokit::studio
