// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file studio/tests/training_dashboard_view_tests.cpp
 * @brief The run dashboard, run headless on a journal written like a live run: every tab
 *        and reward view, a growing journal followed on disk, weights changed while the
 *        studio supervises the run, a malformed append; then the summary line, the breakdown
 *        of the return and the questions of Learning (verdict, figures, link to the setting)
 *        read as text; a run ended short of its test, and the command that records a missing
 *        evaluation X-ray.
 */
#include "training_dashboard_view.hpp"

#include "ppokit/editor/run_report.hpp"

#include "ppokit/ipc/control.hpp"
#include "ppokit/runtime/run_log.hpp"
#include "ppokit/runtime/writer_lock.hpp"
#include "ppokit/runtime/weight_request.hpp"
#include "ppokit/schema/project.hpp"

#include <imgui.h>
#include <imgui_internal.h>
#include <implot.h>

#include <chrono>
#include <filesystem>
#include <thread>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <system_error>
#include <vector>

namespace {

using namespace ppokit;

int failures = 0;

void Check(bool condition, std::string const& description)
{
    if (!condition)
    {
        std::cerr << "FAILED: " << description << '\n';
        ++failures;
    }
}

/**
 * @brief Draws one frame of the dashboard.
 * @param text When given, receives the text of the frame, as ImGui logs it.
 */
void Frame(studio::TrainingDashboardView& view, std::string* text = nullptr)
{
    ImGui::NewFrame();
    ImGui::SetNextWindowPos(ImVec2(0.F, 0.F));
    ImGui::SetNextWindowSize(ImGui::GetIO().DisplaySize);
    ImGui::Begin("dashboard", nullptr, ImGuiWindowFlags_NoDecoration);
    if (text != nullptr)
    {
        ImGui::LogToBuffer(6);
    }
    view.Draw();
    if (text != nullptr)
    {
        *text = ImGui::GetCurrentContext()->LogBuffer.c_str();
        ImGui::LogFinish();
    }
    ImGui::End();
    ImGui::Render();
}

/**
 * @brief Runs the studio's control session and draws the dashboard until `done`.
 * @param done The event awaited, checked after each tick and frame.
 * @return False when `done` is still false at a bounded deadline.
 */
template <class Done>
bool Pump(ipc::Supervisor& supervisor, studio::TrainingDashboardView& view, Done done)
{
    auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (std::chrono::steady_clock::now() < deadline)
    {
        supervisor.Tick();
        Frame(view);
        if (done())
        {
            return true;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    return false;
}

/** @brief The text of a tab, once it is the selected one. */
std::string TabText(studio::TrainingDashboardView& view, studio::TrainingDashboardView::Tab tab)
{
    view.SelectTab(tab);
    Frame(view);
    std::string text;
    Frame(view, &text);
    return text;
}

bool Has(std::string const& text, char const* part)
{
    return text.find(part) != std::string::npos;
}

/**
 * @brief A journal of 30 updates whose statistics all read well or all read badly.
 * @param healthy True for a rising return, a KL under its target and a critic that follows.
 */
void WriteRun(std::filesystem::path const& path, bool healthy)
{
    std::filesystem::remove(path);
    runtime::RunHeader header;
    header.task = healthy ? "healthy" : "troubled";
    header.channels = {{"path", "Path", 1.0}, {"crash", "Crash", 0.5}};
    header.settings = {{"target_kl", 0.02}, {"actor_learning_rate", 0.0003}};
    runtime::RunLogWriter writer(path, header);
    for (std::uint64_t update = 1; update <= 30; ++update)
    {
        runtime::UpdateRecord record;
        record.update = update;
        record.elapsedSeconds = static_cast<double>(update) * 60.0;
        record.rewards.steps = 100;
        record.rewards.episodes = 4;
        record.rewards.episodeReturnMean = healthy ? static_cast<double>(update) : 5.0;
        record.rewards.channels = {{0.1, 0.1, 9.0, 9.0 * static_cast<double>(update)},
            {-0.03, -0.015, -3.0, -3.0 * static_cast<double>(update)}};
        record.ppo = {{"policy_loss", -0.01}, {"value_loss", 0.5}, {"entropy", 1.4},
            {"approx_kl", healthy ? 0.009 : 0.09}, {"clip_fraction", healthy ? 0.12 : 0.45},
            {"explained_variance", healthy ? 0.82 : -0.5}};
        // The environments take 6 of the 12 seconds of an update.
        record.timing = {{"decide_seconds", 1.0}, {"environment_seconds", 6.0}, {"record_seconds", 1.0},
            {"collection_seconds", 10.0}, {"update_seconds", 2.0},
            {"environment_steps_per_second", 100.0 + static_cast<double>(update)}};
        writer.WriteUpdate(record);
    }
}

/** @brief The summary line, the breakdown of the return and the questions of Learning, read as text. */
void VerdictsFirst()
{
    using Tab = studio::TrainingDashboardView::Tab;
    std::filesystem::path const path = std::filesystem::temp_directory_path() / "ppokit_dashboard_verdicts.jsonl";
    WriteRun(path, true);
    {
        studio::TrainingDashboardView view(path);
        Check(view.Subtitle() == "Update 30 \xC2\xB7 trained 30 min", "the subtitle sums the run up: " + view.Subtitle());
        std::string const rewards = TabText(view, Tab::Rewards);
        Check(Has(rewards, "Going well.") && Has(rewards, "The return keeps rising and the learning is healthy."),
            "a healthy run says so in one line: " + rewards);
        Check(Has(rewards, "Return per episode") && Has(rewards, "Rising over the last 10 updates.")
                && Has(rewards, "Where the return comes from") && Has(rewards, "Path") && Has(rewards, "+9")
                && Has(rewards, "Crash") && Has(rewards, "-3"),
            "Rewards: the return and what its trend means, then each channel with its reward per episode: " + rewards);
        Check(!Has(rewards, "Reward per channel") && Has(rewards, "Show the reward curves per channel")
                && !Has(rewards, "Weight history"),
            "the curves per channel are behind a link; no weight changed, so no history link");
        view.SetCurvesShown(true);
        Check(Has(TabText(view, Tab::Rewards), "Reward per channel"), "the link shows the curves per channel");
        view.SetCurvesShown(false);

        std::string const learning = TabText(view, Tab::Learning);
        Check(Has(learning, "No known problem pattern") && !Has(learning, "Why isn't learning"),
            "Learning assistant abstains on incomplete evidence");
        Check(Has(learning, "Is the policy changing at a safe pace?") && Has(learning, "approximate KL, clip fraction")
                && Has(learning, "Within target.") && Has(learning, "0.009 \xC2\xB7 within target 0.02")
                && Has(learning, "12 % \xC2\xB7 under 30 %"),
            "Learning: a question, its technical name, the verdict, then every number with its meaning: " + learning);
        Check(Has(learning, "Is it still exploring?") && Has(learning, "Average policy entropy changed little. This alone cannot confirm exploration.")
                && Has(learning, "Does the critic track changes in its targets?") && Has(learning, "82 % of target variance"),
            "the three questions are asked");
        Check(learning.find("Within target.") < learning.find("0.009 \xC2\xB7 within target"),
            "the verdict comes before the figures and their curves");
        Check(!Has(learning, "in Training") && Has(learning, "Show policy loss") && !Has(learning, "Policy loss\n"),
            "nothing to change: no link to a setting; the policy loss is behind its link: " + learning);
        view.SetOtherStatisticsShown(true);
        Check(Has(TabText(view, Tab::Learning), "Hide policy loss"), "the link shows the policy loss");
        Check(!view.TakeSettingRequest(), "no setting was asked for");

        std::string const speed = TabText(view, Tab::Speed);
        Check(Has(speed, "Where the time goes") && Has(speed, "Last update") && Has(speed, "Whole run")
                && Has(speed, "Environment 50 %") && Has(speed, "Update 17 %") && Has(speed, "Other collection 17 %"),
            "Speed: the bars of the last update and of the run, each part with its share: " + speed);
        Check(Has(speed, "The environments take most of the time (50 %)") && Has(speed, "Collection threads"),
            "Speed says what would make the training faster: " + speed);
        Check(Has(speed, "Environment steps per second") && Has(speed, "130"),
            "Speed ends with the steps per second, latest first: " + speed);
    }
    WriteRun(path, false);
    {
        studio::TrainingDashboardView view(path);
        std::string const learning = TabText(view, Tab::Learning);
        Check(Has(learning, "Needs attention: critic fit, policy change."),
            "a troubled run names what to look at: " + learning);
        Check(Has(learning, "Too large: lower the learning rate.") && Has(learning, "0.09 \xC2\xB7 above target 0.02")
                && Has(learning, "Open \"Actor learning rate\" in Training")
                && Has(learning, "Worse than a constant. Check target scale and value loss.")
                && !Has(learning, "Open \"Critic learning rate\" in Training"),
            "link the actor setting without prescribing a critic learning rate: " + learning);
    }
    std::error_code ignored;
    std::filesystem::remove(path, ignored);
}

/**
 * @brief A run whose checks are green but whose last test failed: "Going well." while it
 *        trains, and once ended which test it missed and how far, with what to do.
 */
void EndedShortOfItsTest()
{
    using Tab = studio::TrainingDashboardView::Tab;
    std::filesystem::path const path = std::filesystem::temp_directory_path() / "ppokit_dashboard_ended.jsonl";
    WriteRun(path, true);
    {
        // The test of the last update, as the training writes it after the update.
        runtime::RunLogWriter writer = runtime::RunLogWriter::Resume(path, runtime::LoadRunLog(path).header, 30);
        runtime::EvaluationRecord campaign;
        campaign.suite = "validation";
        campaign.update = 30;
        campaign.gates = {{"success.rate", ">=", 0.95, 0.4, false}};
        campaign.passed = false;
        writer.WriteEvaluation(campaign);
    }
    studio::TrainingDashboardView view(path);
    std::string const training = TabText(view, Tab::Rewards);
    Check(view.Trains() && Has(training, "Going well.") && !Has(training, "Goal not reached."),
        "while it trains, a test not passed yet is no verdict on the run: " + training);
    view.TrainingEnded();
    std::string const ended = TabText(view, Tab::Rewards);
    Check(!Has(ended, "Going well.") && Has(ended, "Goal not reached.")
            && Has(ended, "'validation' at 40 % of 95 %. The return was still rising: train longer."),
        "ended short of its test, the summary says which test, how far, and what to do: " + ended);
    std::error_code ignored;
    std::filesystem::remove(path, ignored);
}

#if defined(PPOKIT_PONG_PROJECT)
/**
 * @brief "Check evaluation X-ray" on a project that recorded none asks the studio for the
 *        recording of its suite, once; the page never shows a command.
 */
void MissingXrayIsAskedFor()
{
    using Tab = studio::TrainingDashboardView::Tab;
    std::filesystem::path const folder = std::filesystem::temp_directory_path() / "ppokit_dashboard_xray";
    std::filesystem::remove_all(folder);
    std::filesystem::create_directories(folder);
    std::filesystem::copy(PPOKIT_PONG_PROJECT, folder, std::filesystem::copy_options::recursive);
    schema::Project const project = schema::LoadProject(folder);
    std::filesystem::create_directories(project.Checkpoints());
    WriteRun(project.Journal(), true);
    studio::TrainingDashboardView view(project.Journal(), project.Checkpoints(), project);
    std::string text = TabText(view, Tab::Learning);
    Check(Has(text, "Check evaluation X-ray") && !view.TakeXrayRequest(), "nothing is recorded before the check: " + text);
    std::optional<std::string> asked;
    auto const untilAnswered = [&] {
        asked.reset();
        for (int attempt = 0; attempt < 1000 && !asked && (attempt == 0 || view.CheckingXray()); ++attempt)
        {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            Frame(view);
            asked = view.TakeXrayRequest();
        }
        text.clear();
        Frame(view, &text);
    };
    view.CheckXray();
    untilAnswered();
    Check(asked == std::optional<std::string>("pong_validation") && Has(text, "Recording an evaluation X-ray...")
            && !Has(text, "Check evaluation X-ray"),
        "the suite of the training is the one to record, and the page says that it is: " + text);
    // The recording could not be made: the answer is said, and nothing is asked again by itself.
    view.XrayRecorded();
    untilAnswered();
    Check(!asked && Has(text, "No evaluation X-ray to check.") && !Has(text, "ppokit-run") && Has(text, "Check evaluation X-ray"),
        "without a recording the page says so, without a command: " + text);
    std::filesystem::remove_all(folder);
}
#endif

void WriteUpdate(runtime::RunLogWriter& writer, runtime::RewardLedger& ledger, std::uint64_t update)
{
    double const step[2] = {1.0, -0.5};
    ledger.Record(0, step);
    if (update % 2 == 1)
    {
        ledger.EndEpisode(0);
    }
    runtime::UpdateRecord record;
    record.update = update;
    record.elapsedSeconds = static_cast<double>(update);
    runtime::TeamUpdateStatistics statistics;
    statistics.approximateKl = 0.001F * static_cast<float>(update);
    record.ppo = runtime::PpoMetrics(statistics);
    record.rewards = ledger.Summarize();
    writer.WriteUpdate(record);
}

/** @brief A run the studio saw end is not shown as training while its journal is still recent. */
void RunState()
{
    std::filesystem::path const path = std::filesystem::temp_directory_path() / "ppokit_dashboard_state.jsonl";
    WriteRun(path, true);
    studio::TrainingDashboardView view(path);
    std::string text;
    Frame(view, &text);
    Check(view.Trains() && Has(text, "training (last update"), "a journal just written is a run that trains: " + text);
    view.TrainingEnded();
    text.clear();
    Frame(view, &text);
    Check(!view.Trains() && Has(text, "ended (last update"), "its end is shown at once: " + text);
    view.TrainingStarted();
    text.clear();
    Frame(view, &text);
    Check(view.Trains() && Has(text, "starting (no new update yet)"), "started again, it is not ended: " + text);
    view.TrainingEnded();
    // Started again from a terminal: the journal is written after that end.
    std::filesystem::last_write_time(path, std::filesystem::file_time_type::clock::now() + std::chrono::seconds(2));
    Check(view.Refresh() && view.Trains(), "a journal written after that end trains again");
    std::filesystem::last_write_time(path, std::filesystem::file_time_type::clock::now() - std::chrono::hours(1));
    studio::TrainingDashboardView old(path);
    text.clear();
    Frame(old, &text);
    Check(!old.Trains() && Has(text, "stopped or paused"), "an old journal is a stopped run: " + text);
    std::error_code ignored;
    std::filesystem::remove(path, ignored);
}

/** @brief A training of a terminal holds the writer lock of the project: its end shows as soon as it lets it go. */
void TerminalRun()
{
    std::filesystem::path const folder = std::filesystem::temp_directory_path() / "ppokit_dashboard_terminal";
    std::filesystem::remove_all(folder);
    std::filesystem::create_directories(folder);
    std::filesystem::path const path = folder / "metrics.jsonl";
    WriteRun(path, true);
    studio::TrainingDashboardView view(path);
    std::string text;
    auto const after = [&view, &text](std::chrono::milliseconds wait)
    {
        std::this_thread::sleep_for(wait);
        view.PollElsewhere();
        text.clear();
        Frame(view, &text);
    };
    after(std::chrono::milliseconds(0));
    Check(!view.TrainsElsewhere() && view.Trains(), "without a lock the age of the journal says it: " + text);
    {
        runtime::WriterLock const training({path});
        after(std::chrono::milliseconds(1100));
        // An update may last longer than the age that means "stopped": the lock says it still trains.
        std::filesystem::last_write_time(path, std::filesystem::file_time_type::clock::now() - std::chrono::hours(1));
        view.Refresh();
        after(std::chrono::milliseconds(1100));
        Check(view.TrainsElsewhere() && view.Trains() && Has(text, "training (last update"), "it trains in a terminal: " + text);
    }
    std::filesystem::last_write_time(path, std::filesystem::file_time_type::clock::now());
    view.Refresh();
    after(std::chrono::milliseconds(1100));
    Check(!view.TrainsElsewhere() && !view.Trains() && Has(text, "ended (last update"), "its end is said at once: " + text);
    std::filesystem::last_write_time(path, std::filesystem::file_time_type::clock::now() - std::chrono::hours(1));
    studio::TrainingDashboardView opened(path);
    opened.PollElsewhere();
    text.clear();
    Frame(opened, &text);
    Check(Has(text, "ended (last update"), "a project opened long after says it too, not \"stopped or paused\": " + text);
    std::filesystem::remove_all(folder);
}

/** @brief "Open report" writes the page beside the journal, then hands it to the browser once. */
void Report()
{
    std::filesystem::path const folder = std::filesystem::temp_directory_path() / "ppokit_dashboard_report";
    std::filesystem::remove_all(folder);
    std::filesystem::create_directories(folder);
    std::filesystem::path const path = folder / "metrics.jsonl";
    std::filesystem::path const report = folder / editor::RunReportFile;
    WriteRun(path, true);
    studio::TrainingDashboardView view(path);
    std::vector<std::filesystem::path> opened;
    bool works = true;
    view.SetReportOpener([&](std::filesystem::path const& file) {
        opened.push_back(file);
        return works;
    });
    auto const click = [&view] {
        ImGuiIO& io = ImGui::GetIO();
        ImVec2 const point = view.ReportButtonCenter();
        io.AddMousePosEvent(point.x, point.y);
        Frame(view);
        io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
        Frame(view);
        io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
        Frame(view);
        io.AddMousePosEvent(-1.F, -1.F);
    };
    auto const until = [&view](char const* part) {
        std::string text;
        for (int attempt = 0; attempt < 500 && !Has(text, part); ++attempt)
        {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            text.clear();
            Frame(view, &text);
        }
        return Has(text, part);
    };
    Frame(view);
    Check(view.ReportButtonCenter().x > 0.F && !std::filesystem::exists(report), "the report is written on demand only");
    click();
    Check(until("it should open in your browser") && opened == std::vector<std::filesystem::path>{report}
            && std::filesystem::file_size(report) > 0,
        "Open report writes the page and opens it once");
    works = false;
    click();
    Check(until("Report written. Open it in a browser"), "without a browser the page says where the report is");
    std::filesystem::remove(report);
    std::filesystem::create_directories(report / "not-a-file");
    click();
    Check(until("The report was not written") && opened.size() == 2, "a report that cannot be written is said, and not opened");
    std::filesystem::remove_all(folder);
}

/** @brief The checks; an exception is reported by main rather than aborting the process. */
int Run()
{
    ImGui::CreateContext();
    ImPlot::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.DisplaySize = ImVec2(1400.F, 900.F);
    io.DeltaTime = 1.F / 60.F;
    io.IniFilename = nullptr;
    unsigned char* pixels = nullptr;
    int width = 0;
    int height = 0;
    io.Fonts->GetTexDataAsRGBA32(&pixels, &width, &height);

    std::filesystem::path const path = std::filesystem::temp_directory_path() / "ppokit_dashboard_tests.jsonl";
    std::filesystem::remove(path);
    {
        studio::TrainingDashboardView waiting(path);
        Frame(waiting);
        Check(waiting.Log() == nullptr && !waiting.Error().empty(), "no journal yet: the view waits");
    }

    runtime::RunHeader header;
    header.task = "team_reach";
    header.channels = {{"distance", "Distance to the targets", 1.0}, {"effort", "Control effort", 0.1}};
    header.settings = runtime::PpoSettingsValues(runtime::TeamPpoSettings{});
    runtime::RunLogWriter writer(path, header);
    runtime::RewardLedger ledger({1.0, 0.1}, 1);
    for (std::uint64_t update = 1; update <= 4; ++update)
    {
        WriteUpdate(writer, ledger, update);
    }
    writer.WriteWeights({5, {1.0, 0.1}, {1.0, 0.3}});

    studio::TrainingDashboardView view(path);
    Check(view.Log() != nullptr && view.Log()->updates.size() == 4, "the journal is loaded");
    for (auto const tab : {studio::TrainingDashboardView::Tab::Rewards, studio::TrainingDashboardView::Tab::Learning,
             studio::TrainingDashboardView::Tab::Probes, studio::TrainingDashboardView::Tab::Speed,
             studio::TrainingDashboardView::Tab::Settings,
             studio::TrainingDashboardView::Tab::Rewards})
    {
        view.SelectTab(tab);
        Frame(view);
        Frame(view);
    }
    {
        using Tab = studio::TrainingDashboardView::Tab;
        std::string const young = TabText(view, Tab::Rewards);
        Check(Has(young, "Return per episode") && Has(young, "Needs about 15 updates to show a trend."),
            "four updates: the return has no trend yet, and says so: " + young);
        Check(Has(young, "Weight history")
                && !Has(young, "change a weight and it applies to the running training")
                && Has(young, "Distance to the targets") && Has(young, "Control effort"),
            "a run the studio does not supervise shows its weights read-only "
            "and offers the history of the change it journaled: " + young);
        view.SetHistoryShown(true);
        Check(Has(TabText(view, Tab::Rewards), "From update 5:"), "the weight history lists the change");
        view.SetHistoryShown(false);
        std::string const probes = TabText(view, Tab::Probes);
        Check(Has(probes, "No block measurements in this run yet.") && Has(probes, "Launch settings > Probes") && !Has(probes, "restart the run"), "without probes the tab keeps its explanation: " + probes);
        std::string const speed = TabText(view, studio::TrainingDashboardView::Tab::Speed);
        Check(Has(speed, "This journal has no timing"), "without timing, Speed says why it is empty: " + speed);
        std::string const compare = TabText(view, Tab::Compare);
        Check(Has(compare, "A is the reference project") && Has(compare, "Compare runs"),
            "Compare identifies the two runs and waits for an explicit request: " + compare);
        std::string const settings = TabText(view, Tab::Settings);
        Check(Has(settings, "Read only: as at the start of this run.") && Has(settings, "Discount factor (gamma)"),
            "Settings: the run's hyper-parameters, read only: " + settings);
        view.SelectTab(Tab::Rewards);
        Frame(view);
    }
    for (auto const mode : {editor::RewardView::EpisodeMean, editor::RewardView::Cumulative,
             editor::RewardView::StepMean, editor::RewardView::WeightedStepMean})
    {
        view.SetRewardView(mode);
        Frame(view);
    }

    // The run goes on: following picks up the new updates within half a second of frames.
    WriteUpdate(writer, ledger, 5);
    WriteUpdate(writer, ledger, 6);
    for (int frame = 0; frame < 31; ++frame)
    {
        Frame(view);
    }
    Check(view.Log()->updates.size() == 6 && view.Log()->weightChanges.size() == 1,
        "following a live run reloads the journal");

    // Probes appear in their tab, with their remarks, for every statistic.
    runtime::BlockProbe probe;
    probe.block = "trunk";
    probe.type = "mlp";
    probe.samples = 64;
    probe.deviation = 0.5;
    probe.deadShare = 0.8;
    probe.hasGradient = true;
    probe.gradientNorm = 0.01;
    writer.WriteProbes({4, "actor", {probe}});
    view.Refresh();
    view.SelectTab(studio::TrainingDashboardView::Tab::Probes);
    Frame(view);
    Check(view.Log()->probes.size() == 1, "the probes are loaded");
    {
        std::string probes;
        Frame(view, &probes);
        Check(Has(probes, "[ Actor ]") && Has(probes, "[ Output spread ]") && Has(probes, "[ Gradient size ]")
                && Has(probes, "of the outputs of 'trunk' are exactly zero") && !Has(probes, "looks healthy"),
            "Probes: the network and the statistic are choices, and a block with a problem gets its remark: " + probes);
        Check(Has(probes, "Inspect block values") && Has(probes, "64 values")
                && Has(probes, "Mean 0 / SD 0.5") && Has(probes, "0.01"),
            "inspection reports the observed outputs and parameter gradient: " + probes);
        auto const original = io.DisplaySize;
        io.DisplaySize.x = 480.F;
        Frame(view);
        Frame(view, &probes);
        auto const first = probes.find("[ Actor ]");
        auto const last = probes.find("[ Gradient size ]");
        Check(first != std::string::npos && last != std::string::npos && probes.find('\n', first) < last,
            "a narrow column wraps the probe buttons before Gradient size: " + probes);
        io.DisplaySize = original;
        for (editor::ProbeStatistic const statistic : editor::ProbeStatistics)
        {
            view.SelectProbes(0, statistic);
            Frame(view);
        }
    }

    // Weights changed while the studio supervises the run: the run answers at its next update.
    view.SelectTab(studio::TrainingDashboardView::Tab::Rewards);
    Check(view.Weights().Current(1) == 0.3, "the weights in force include the journaled change");
    {
        ipc::Supervisor supervisor;
        ipc::Worker worker(supervisor.Endpoint(), true);
        view.SetSupervisor(&supervisor);
        Check(Pump(supervisor, view, [&] { return supervisor.Connected(); }), "the run joins the studio's session");
        std::string const supervised = TabText(view, studio::TrainingDashboardView::Tab::Rewards);
        Check(Has(supervised, "change a weight and it applies to the running training")
                && !Has(supervised, "Weights can be changed while a training started from the studio"),
            "a supervised training takes weight changes, and the tab says so: " + supervised);
        view.Weights().SetDraft(0, 2.0);
        std::optional<runtime::WeightRequest> const sent = view.Weights().SendLive();
        Check(sent && supervisor.SetRewards(*sent)
                && view.Weights().Status() == editor::LiveWeights::State::Pending,
            "the edited weight is sent on the control channel");
        std::optional<runtime::WeightRequest> request;
        Check(Pump(supervisor, view, [&] { request = worker.TakeWeights(); return request.has_value(); })
                && request->weights.size() == 1 && request->weights[0].first == 0 && request->weights[0].second == 2.0,
            "the run receives the edited channel only");
        if (request)
        {
            writer.WriteWeights({7, {1.0, 0.3}, {2.0, 0.3}});
            worker.Answer({request->id, true, "Applied from update 7."});
        }
        Check(Pump(supervisor, view, [&] {
                  return view.Weights().Status() == editor::LiveWeights::State::Applied && view.Weights().Current(0) == 2.0;
              }) && !view.Weights().AnyEdited(),
            "the answer and the new weight in force are shown");
        view.SetSupervisor(nullptr);
    }

    // A corrupted line: the last good journal stays on screen with the error.
    {
        std::ofstream append(path, std::ios::app);
        append << "{broken\n";
    }
    for (int frame = 0; frame < 31; ++frame)
    {
        Frame(view);
    }
    Check(view.Log()->updates.size() == 6 && view.Error().find("line 11") != std::string::npos,
        "a malformed journal keeps the last good one, got: " + view.Error());

    VerdictsFirst();
    EndedShortOfItsTest();
#if defined(PPOKIT_PONG_PROJECT)
    MissingXrayIsAskedFor();
#endif
    RunState();
    TerminalRun();
    Report();

    // A masked set can produce a record without a single observed output.
    auto const maskedPath = path.parent_path() / "ppokit_dashboard_masked.jsonl";
    std::filesystem::remove(maskedPath);
    {
        runtime::RunLogWriter maskedWriter(maskedPath, header);
        runtime::RewardLedger maskedLedger({1.0, 0.1}, 1);
        WriteUpdate(maskedWriter, maskedLedger, 1);
        probe.samples = 0;
        probe.deadShare = 0.0;
        maskedWriter.WriteProbes({1, "actor", {probe}});
        studio::TrainingDashboardView masked(maskedPath);
        auto const empty = TabText(masked, studio::TrainingDashboardView::Tab::Probes);
        Check(Has(empty, "No sampled blocks with parameters") && Has(empty, "No output samples")
                && !Has(empty, "looks healthy"),
            "an empty observation is not a clean bill of health");
        WriteUpdate(maskedWriter, maskedLedger, 2);
        probe.samples = 64;
        maskedWriter.WriteProbes({2, "actor", {probe}});
        masked.Refresh();
        auto const measured = TabText(masked, studio::TrainingDashboardView::Tab::Probes);
        Check(Has(measured, "No threshold crossed") && Has(measured, "update 2") && !Has(measured, "looks healthy"),
            "the latest probe identifies the scope of its checks");
        WriteUpdate(maskedWriter, maskedLedger, 3);
        probe.gradientNorm = std::numeric_limits<double>::quiet_NaN();
        maskedWriter.WriteProbes({3, "actor", {probe}});
        masked.Refresh();
        auto const missing = TabText(masked, studio::TrainingDashboardView::Tab::Probes);
        Check(Has(missing, "incomplete probe data") && Has(missing, "missing") && !Has(missing, "No threshold crossed"),
            "JSON null for a parameter gradient cannot certify the block");
    }
    std::filesystem::remove(maskedPath);

    std::error_code ignored;
    std::filesystem::remove(path, ignored);
    ImPlot::DestroyContext();
    ImGui::DestroyContext();
    if (failures != 0)
    {
        std::cerr << failures << " dashboard check(s) failed\n";
        return 1;
    }
    std::cout << "PPOKit studio dashboard tests passed\n";
    return 0;
}

} // namespace

int main()
{
    try
    {
        return Run();
    }
    catch (std::exception const& error)
    {
        std::cerr << "FAILED: " << error.what() << '\n';
        return 1;
    }
}
