// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The run dashboard, run headless on a journal written like a live run: every tab
 *        and reward view, a growing journal followed on disk, weights changed while the
 *        studio supervises the run, a malformed append; then the summary line, the breakdown
 *        of the return and the questions of Learning (verdict, figures, link to the setting)
 *        read as text; a run ended short of its test, and the command that records a missing
 *        evaluation X-ray.
 */
#include "page_text.hpp"
#include "training_dashboard_view.hpp"
#include "plot_curve.hpp"
#include "segments.hpp"
#include "studio_theme.hpp"
#include "view_layout.hpp"

#include "ppokit/editor/run_report.hpp"

#include "ppokit/ipc/control.hpp"
#include "ppokit/runtime/run_log.hpp"
#include "ppokit/runtime/team_diagnostics.hpp"
#include "ppokit/runtime/writer_lock.hpp"
#include "ppokit/runtime/weight_request.hpp"
#include "ppokit/schema/project.hpp"
#include "ppokit/schema/train_schema.hpp"

#include <imgui.h>
#include <imgui_internal.h>
#include <implot.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <thread>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <system_error>
#include <utility>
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
 * @param page What the window knows of the run.
 */
void Frame(studio::TrainingDashboardView& view, std::string* text = nullptr, studio::ProgressPage const& page = {})
{
    ImGui::NewFrame();
    ImGui::SetNextWindowPos(ImVec2(0.F, 0.F));
    ImGui::SetNextWindowSize(ImGui::GetIO().DisplaySize);
    ImGui::Begin("dashboard", nullptr, ImGuiWindowFlags_NoDecoration);
    if (text != nullptr)
    {
        ImGui::LogToBuffer(6);
    }
    view.DrawHeader();
    view.Draw(page);
    if (text != nullptr) *text = EndLog();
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

/** @brief A journal of `updates` updates with the statistics of a run. */
void WriteLongRun(std::filesystem::path const& path, std::size_t updates)
{
    std::filesystem::remove(path);
    std::ofstream file(path, std::ios::binary);
    file << R"({"schema":"ppokit.run/1","event":"start","task":"long","channels":[{"name":"path","label":"Path","weight":1}],)"
         << R"("settings":{"target_kl":0.02}})" << '\n';
    for (std::size_t update = 1; update <= updates; ++update)
    {
        double const wave = static_cast<double>(update * 7919 % 101) / 100.0;
        file << R"({"event":"update","update":)" << update << R"(,"elapsed_s":)" << update
             << R"(,"steps":100,"episodes":4,"episode_return_mean":)" << wave << R"(,"ppo":{)";
        for (char const* const metric : {"policy_loss", "value_loss", "entropy", "approx_kl", "clip_fraction",
                 "explained_variance", "actor_gradient_norm", "critic_gradient_norm", "value_mean"})
        {
            file << '"' << metric << "\":" << wave << (std::string(metric) == "value_mean" ? "" : ",");
        }
        file << R"(},"rewards":{"path":{"step_mean":1,"weighted_step_mean":1,"episode_mean":1,"cumulative":)" << update
             << R"(}},"timing":{"decide_seconds":1,"environment_seconds":6,"record_seconds":1,"collection_seconds":10,)"
             << R"("update_seconds":2,"environment_steps_per_second":)" << 100.0 + wave << "}}\n";
    }
}

/** @brief A curve thinned to the width of its plot keeps its ends, its extremes and its gaps. */
void ThinnedCurve()
{
    static constexpr std::size_t Columns = 100; // static: MSVC does not read it in a lambda otherwise
    double const missing = std::numeric_limits<double>::quiet_NaN();
    editor::Series curve;
    curve.name = "name";
    curve.label = "label";
    for (std::size_t point = 0; point < 2 * Columns; ++point)
    {
        curve.updates.push_back(static_cast<double>(point + 1));
        curve.values.push_back(static_cast<double>(point * 37 % 101));
    }
    editor::Series const few = studio::ThinCurve(curve, Columns);
    Check(few.updates == curve.updates && few.values == curve.values && few.label == "label", "a short curve is drawn as it is");

    for (std::size_t point = 2 * Columns; point < 20000; ++point)
    {
        curve.updates.push_back(static_cast<double>(point + 1));
        curve.values.push_back(static_cast<double>(point * 37 % 101));
    }
    curve.values[777] = 5000.0;
    curve.values[13001] = -4000.0;
    curve.values.front() = 50.5;
    curve.values.back() = missing;
    for (std::size_t point = 5000; point < 7000; ++point) curve.values[point] = missing;
    curve.values[9000] = missing;
    editor::Series const thin = studio::ThinCurve(curve, Columns);
    Check(thin.updates.size() == thin.values.size() && thin.updates.size() <= 2 * Columns + 6,
        "a long curve has about two points per column: " + std::to_string(thin.updates.size()));
    Check(thin.updates.front() == 1.0 && thin.values.front() == 50.5 && thin.updates.back() == 20000.0 && std::isnan(thin.values.back()),
        "its ends stay, so that the axis keeps its limits");
    Check(std::is_sorted(thin.updates.begin(), thin.updates.end()), "its points stay in order");
    bool own = true;
    std::vector<double> lowest(Columns + 1, 1e9), highest(Columns + 1, -1e9), low = lowest, high = highest;
    auto const column = [](double update) { return static_cast<std::size_t>((update - 1.0) * static_cast<double>(Columns) / 19999.0); };
    auto const extend = [&column](editor::Series const& of, std::vector<double>& least, std::vector<double>& most) {
        for (std::size_t point = 0; point < of.values.size(); ++point)
        {
            if (std::isnan(of.values[point])) continue;
            least[column(of.updates[point])] = std::min(least[column(of.updates[point])], of.values[point]);
            most[column(of.updates[point])] = std::max(most[column(of.updates[point])], of.values[point]);
        }
    };
    for (std::size_t point = 0; point < thin.values.size(); ++point)
    {
        double const value = curve.values[static_cast<std::size_t>(thin.updates[point]) - 1];
        own = own && (value == thin.values[point] || (std::isnan(value) && std::isnan(thin.values[point])));
    }
    Check(own, "every point is one of the curve");
    extend(curve, lowest, highest);
    extend(thin, low, high);
    Check(low == lowest && high == highest, "every column keeps its lowest and its highest value");
    bool gap = false;
    for (std::size_t point = 1; point < thin.values.size(); ++point)
    {
        if (std::isnan(thin.values[point - 1]) || std::isnan(thin.values[point])) continue;
        for (double update = thin.updates[point - 1]; update <= thin.updates[point]; ++update)
            gap = gap || std::isnan(curve.values[static_cast<std::size_t>(update) - 1]);
    }
    Check(!gap, "no segment crosses a missing value");

    std::fill(curve.values.begin(), curve.values.end(), 1.0);
    curve.values[0] = curve.values[2] = 0.0;
    curve.values[1] = 1e-8;
    editor::Series const logarithmic = studio::ThinCurve(curve, Columns, true);
    Check(std::count(logarithmic.values.begin(), logarithmic.values.end(), 1e-8) == 1,
        "a logarithmic axis keeps the lowest value it can show, not a 0 beside it");

    std::fill(curve.values.begin(), curve.values.end(), missing);
    Check(studio::ThinCurve(curve, Columns).values.size() == 2, "a curve without values keeps its ends");
    std::fill(curve.updates.begin(), curve.updates.end(), 3.0);
    std::fill(curve.values.begin(), curve.values.end(), 1.0);
    Check(!studio::ThinCurve(curve, 0).values.empty(), "a curve at one update is still drawn");
}

/** @brief A long run is drawn whole: no list of the frame needs more vertices than a small one, whatever its length. */
void LongRunIsDrawnWhole()
{
    using Tab = studio::TrainingDashboardView::Tab;
    constexpr int Most = 65536;
    std::filesystem::path const path = std::filesystem::temp_directory_path() / "ppokit_dashboard_long.jsonl";
    WriteLongRun(path, 12000);
    {
        studio::TrainingDashboardView view(path);
        view.SetOtherStatisticsShown(true);
        view.SetCurvesShown(true);
        for (Tab const tab : {Tab::Rewards, Tab::Learning, Tab::Speed})
        {
            TabText(view, tab);
            int largest = 0;
            for (ImDrawList const* const list : ImGui::GetDrawData()->CmdLists) largest = std::max(largest, list->VtxBuffer.Size);
            Check(largest > 0 && largest < Most, "tab " + std::to_string(static_cast<int>(tab)) + " of a long run draws "
                    + std::to_string(largest) + " vertices");
        }
    }
    std::filesystem::remove(path);
}

/** @brief A long curve is thinned once, not at every frame: whatever changes in it, the next frame draws it as it is then. */
void LongCurveIsNeverStale()
{
    editor::Series curve;
    for (std::size_t point = 0; point < 20000; ++point)
    {
        curve.updates.push_back(static_cast<double>(point + 1));
        curve.values.push_back(static_cast<double>(point * 37 % 101) / 101.0);
    }
    // The lines of the plot, in a window of `width`; `kept` draws through PlotCurve, else the points are thinned here.
    auto const drawn = [&curve](bool kept, float width, bool logarithmic = false) {
        ImGui::NewFrame();
        ImGui::SetNextWindowPos(ImVec2(0.F, 0.F));
        ImGui::SetNextWindowSize(ImVec2(width, 400.F));
        ImGui::Begin("curve", nullptr, ImGuiWindowFlags_NoDecoration);
        if (ImPlot::BeginPlot("plot", ImVec2(-1.F, 300.F)))
        {
            ImPlot::SetupAxesLimits(0.0, 20001.0, -3.0, 3.0, ImPlotCond_Always);
            if (kept) studio::PlotCurve("curve", curve, ImPlotLineFlags_SkipNaN, ImPlotMarker_None, logarithmic);
            else
            {
                editor::Series const thin = studio::ThinCurve(curve, static_cast<std::size_t>(ImPlot::GetPlotSize().x), logarithmic);
                ImPlot::PlotLine("curve", thin.updates.data(), thin.values.data(), static_cast<int>(thin.values.size()), ImPlotLineFlags_SkipNaN);
            }
            ImPlot::EndPlot();
        }
        ImGui::End();
        ImGui::Render();
        std::vector<std::pair<float, float>> points;
        for (ImDrawList const* const list : ImGui::GetDrawData()->CmdLists)
            for (ImDrawVert const& vertex : list->VtxBuffer) points.emplace_back(vertex.pos.x, vertex.pos.y);
        return points;
    };
    auto const checked = [&drawn](std::string const& what, float width, bool logarithmic = false) {
        auto const expected = drawn(false, width, logarithmic);
        bool const first = drawn(true, width, logarithmic) == expected;
        Check(first && drawn(true, width, logarithmic) == expected, "a long curve is drawn as it is: " + what);
        return expected;
    };
    drawn(true, 900.F); // The first frame of a window settles its layout.
    auto former = checked("opened", 900.F);
    auto const changed = [&former, &checked](std::string const& what, float width = 900.F, bool logarithmic = false) {
        auto const now = checked(what, width, logarithmic);
        Check(now != former, what + ": the drawing changes");
        former = now;
    };
    curve.values[12345] = 2.5;
    changed("one value changed in place");
    curve.values[12345] = std::numeric_limits<double>::quiet_NaN();
    checked("a value lost", 900.F);
    for (std::size_t point = 5000; point < 6000; ++point) curve.values[point] = -curve.values[point];
    changed("a part turned over");
    curve.updates[19999] = 20000.5;
    curve.updates[0] = 0.5;
    changed("the updates moved");
    // A logarithmic axis keeps other points: the lowest above 0.
    changed("for a logarithmic axis", 900.F, true);
    changed("for a linear axis again");
    changed("a narrower page", 700.F);
    curve.values[300] = 0.0;
    curve.updates.push_back(20001.0);
    curve.values.push_back(-2.5);
    changed("an update more", 700.F);
    curve.updates.erase(curve.updates.begin(), curve.updates.begin() + 9000);
    curve.values.erase(curve.values.begin(), curve.values.begin() + 9000);
    changed("a shorter run", 700.F);
}

/** @brief A journal that another run replaced: the curves are those of the new one, as in a page just opened. */
void ReplacedJournal()
{
    std::filesystem::path const path = std::filesystem::temp_directory_path() / "ppokit_dashboard_replaced.jsonl";
    auto const drawn = [](studio::TrainingDashboardView& view) {
        view.SetOtherStatisticsShown(true);
        TabText(view, studio::TrainingDashboardView::Tab::Learning);
        std::vector<std::pair<float, float>> points;
        for (ImDrawList const* const list : ImGui::GetDrawData()->CmdLists)
            for (ImDrawVert const& vertex : list->VtxBuffer) points.emplace_back(vertex.pos.x, vertex.pos.y);
        return points;
    };
    WriteLongRun(path, 40);
    {
        studio::TrainingDashboardView view(path);
        auto const former = drawn(view);
        WriteRun(path, false);
        Check(view.Refresh(), "the new journal is read");
        auto const replaced = drawn(view);
        studio::TrainingDashboardView opened(path);
        Check(replaced != former && replaced == drawn(opened), "nothing of the former run stays in the curves");
    }
    std::filesystem::remove(path);
}

/** @brief Updates too short to end an episode leave holes in the return: the curve is that of the other updates. */
void ReturnWithHolesIsDrawn()
{
    std::filesystem::path const path = std::filesystem::temp_directory_path() / "ppokit_dashboard_holes.jsonl";
    auto const curve = [&path](bool holes) {
        std::filesystem::remove(path);
        {
            runtime::RunHeader header;
            header.task = "holes";
            header.channels = {{"path", "Path", 1.0}};
            runtime::RunLogWriter writer(path, header);
            for (std::uint64_t update = 1; update < 40; ++update)
            {
                if (update % 2 == 0 && !holes) continue;
                runtime::UpdateRecord record;
                record.update = update;
                record.rewards.steps = 100;
                record.rewards.episodes = update % 2;
                record.rewards.episodeReturnMean = static_cast<double>(update % 7);
                record.rewards.channels = {{0.1, 0.1, 9.0, 9.0}};
                writer.WriteUpdate(record);
            }
        }
        studio::TrainingDashboardView view(path);
        TabText(view, studio::TrainingDashboardView::Tab::Rewards);
        ImU32 const accent = ImGui::ColorConvertFloat4ToU32(studio::PrimaryAccent);
        std::vector<std::pair<float, float>> points;
        for (ImDrawList const* const list : ImGui::GetDrawData()->CmdLists)
            for (ImDrawVert const& vertex : list->VtxBuffer)
                if (vertex.col == accent) points.emplace_back(vertex.pos.x, vertex.pos.y);
        return points;
    };
    auto const whole = curve(false);
    Check(whole.size() >= 20 && curve(true) == whole, "a return with holes is drawn as the updates that ended an episode");
    std::filesystem::remove(path);
}

/** @brief Beside the game the page is narrow: its sentences wrap, none leaves it. */
void NarrowPage()
{
    using Tab = studio::TrainingDashboardView::Tab;
    std::filesystem::path const path = std::filesystem::temp_directory_path() / "ppokit_dashboard_narrow.jsonl";
    WriteRun(path, true);
    {
        ImGuiIO& io = ImGui::GetIO();
        ImVec2 const usual = io.DisplaySize;
        io.DisplaySize = ImVec2(560.F, 900.F);
        studio::TrainingDashboardView view(path);
        for (bool const changed : {false, true})
        {
            if (changed)
            {
                std::ofstream(path, std::ios::app | std::ios::binary)
                    << R"({"event":"weights","from_update":21,"previous":[1,0.5],"weights":[2,0.25]})" << '\n';
                view.Refresh();
                view.SetHistoryShown(true);
            }
            for (Tab const tab : {Tab::Rewards, Tab::Learning, Tab::Speed})
            {
                TabText(view, tab);
                ImGuiWindow const* const window = ImGui::FindWindowByName("dashboard");
                float const content = window->DC.CursorMaxPos.x;
                Check(content <= window->WorkRect.Max.x + 1.F, "tab " + std::to_string(static_cast<int>(tab)) + " stays in a narrow page: "
                        + std::to_string(content) + " of " + std::to_string(window->WorkRect.Max.x));
            }
        }
        // The longest verdict of the return: too few episodes to tell.
        WriteLongRun(path, 40);
        view.Refresh();
        std::string const verdict = TabText(view, Tab::Rewards);
        ImGuiWindow const* const window = ImGui::FindWindowByName("dashboard");
        Check(Has(verdict, "Varies from update to update") && window->DC.CursorMaxPos.x <= window->WorkRect.Max.x + 1.F,
            "a long remark stays in the page: " + std::to_string(window->DC.CursorMaxPos.x) + " " + verdict);
        io.DisplaySize = usual;
        Frame(view);
    }
    std::filesystem::remove(path);
}

/** @brief A run that refuses new weights says why beside the buttons: the edits stay, so that they can be corrected. */
void RefusedWeightsSayWhy()
{
    std::filesystem::path const path = std::filesystem::temp_directory_path() / "ppokit_dashboard_refused.jsonl";
    WriteRun(path, true);
    {
        studio::TrainingDashboardView view(path);
        ipc::Supervisor supervisor;
        ipc::Worker worker(supervisor.Endpoint(), true);
        view.SetSupervisor(&supervisor);
        Check(Pump(supervisor, view, [&] { return supervisor.Connected(); }), "the run joins the window");
        view.Weights().SetDraft(0, 2.0);
        std::optional<runtime::WeightRequest> const sent = view.Weights().SendLive();
        Check(sent && supervisor.SetRewards(*sent), "the new weight is sent");
        std::optional<runtime::WeightRequest> request;
        Check(Pump(supervisor, view, [&] { request = worker.TakeWeights(); return request.has_value(); }), "the run receives it");
        if (request) worker.Answer({request->id, false, "The weight is too large."});
        Check(Pump(supervisor, view, [&] { return view.Weights().Status() == editor::LiveWeights::State::Refused; }), "and refuses it");
        std::string const text = TabText(view, studio::TrainingDashboardView::Tab::Rewards);
        Check(Has(text, "The weight is too large.") && Has(text, "Discard") && Has(text, "Apply at next update"),
            "the reason is beside the two buttons: " + text);
        view.SetSupervisor(nullptr);
    }
    std::filesystem::remove(path);
}

/** @brief How far the widest cell of a table of the last frame goes past its column; 0 when every cell is whole. */
float LargestCut(int columns)
{
    float cut = 0.F;
    ImPool<ImGuiTable>& tables = ImGui::GetCurrentContext()->Tables;
    for (int index = 0; index < tables.GetMapSize(); ++index)
    {
        ImGuiTable* const table = tables.TryGetMapData(index);
        if (!table || table->ColumnsCount != columns || table->LastFrameActive != ImGui::GetFrameCount()) continue;
        for (int column = 0; column < columns; ++column)
            cut = std::max(cut, table->Columns[column].ContentMaxXUnfrozen - table->Columns[column].WorkMaxX);
    }
    return cut;
}

/** @brief Beside the viewer the page is narrow: the weights that can be changed still show whole, changed or not. */
void WeightsFitANarrowPage()
{
    std::filesystem::path const path = std::filesystem::temp_directory_path() / "ppokit_dashboard_narrow_weights.jsonl";
    WriteRun(path, true);
    {
        ImGuiIO& io = ImGui::GetIO();
        ImVec2 const usual = io.DisplaySize;
        studio::TrainingDashboardView view(path);
        ipc::Supervisor supervisor;
        ipc::Worker worker(supervisor.Endpoint(), true);
        view.SetSupervisor(&supervisor);
        Check(Pump(supervisor, view, [&] { return supervisor.Connected(); }), "the run joins the window");
        view.SelectTab(studio::TrainingDashboardView::Tab::Rewards);
        for (float const width : {340.F, 420.F, 520.F, 900.F})
        {
            io.DisplaySize = ImVec2(width, usual.y);
            view.Weights().Discard();
            for (bool const edited : {false, true})
            {
                if (edited) view.Weights().SetDraft(0, 2.0);
                Frame(view);
                Frame(view);
                Check(LargestCut(4) <= 1.F, "in a page of " + std::to_string(width) + " pixels a weight is cut by "
                    + std::to_string(LargestCut(4)) + (edited ? ", once changed" : ""));
            }
        }
        std::string const text = TabText(view, studio::TrainingDashboardView::Tab::Rewards);
        Check(Has(text, "in force 1"), "with room, the weight in force is said beside its change: " + text);
        io.DisplaySize = usual;
        view.SetSupervisor(nullptr);
    }
    std::filesystem::remove(path);
}

/** @brief A copy of a teacher plays no episode: its figures are its agreement and its time, without a return nor steps. */
void CopyShowsItsAgreement()
{
    std::filesystem::path const path = std::filesystem::temp_directory_path() / "ppokit_dashboard_copy.jsonl";
    std::filesystem::remove(path);
    {
        runtime::RunHeader header;
        header.task = "copy";
        header.channels = {{"path", "Path", 1.0}};
        header.settings = {{"validation_every", 5.0}, {"learning_rate", 0.001}};
        runtime::RunLogWriter writer(path, header);
        for (std::uint64_t update = 1; update <= 30; ++update)
        {
            runtime::UpdateRecord record;
            record.update = update;
            record.elapsedSeconds = static_cast<double>(update);
            record.rewards.channels = {runtime::ChannelSummary{}};
            record.ppo = {{"agreement", 0.95}, {"imitation_loss", 0.1}, {"validation_loss", 0.11}};
            writer.WriteUpdate(record);
        }
    }
    {
        studio::TrainingDashboardView view(path);
        for (auto const tab : {studio::TrainingDashboardView::Tab::Rewards, studio::TrainingDashboardView::Tab::Learning})
        {
            std::string const text = TabText(view, tab);
            Check(Has(text, "Agreement with the teacher") && Has(text, "0.95"), "the agreement is the figure of a copy: " + text);
            Check(!Has(text, "Return") && !Has(text, " steps"), "it plays nothing, so nothing is said of a return nor of steps: " + text);
        }
    }
    std::filesystem::remove(path);
}

/** @brief Between its creation and its first line, a journal is that of a training that starts, not one that cannot be read. */
void EmptyJournalIsATrainingThatStarts()
{
    std::filesystem::path const path = std::filesystem::temp_directory_path() / "ppokit_dashboard_empty.jsonl";
    std::filesystem::remove(path);
    {
        studio::TrainingDashboardView view(path);
        studio::ProgressPage page;
        page.corner = [] { ImGui::TextUnformatted("the choice of the window"); };
        page.cornerWidth = 100.F;
        std::string text;
        auto const read = [&] {
            view.Refresh();
            Frame(view, nullptr, page);
            Frame(view, &text, page);
        };
        read();
        Check(Has(text, "No curves yet") && Has(text, "the choice of the window"), "before the first journal, what the window adds is already there: " + text);
        { std::ofstream create(path, std::ios::binary); }
        read();
        Check(Has(text, "No curves yet") && !Has(text, "cannot be read"), "an empty journal is no error: " + text);
        std::ofstream(path, std::ios::binary) << "not a journal\n";
        read();
        Check(Has(text, "The journal of the training cannot be read."), "one that does not read still is: " + text);
        WriteRun(path, true);
        read();
        Check(Has(text, "Return per episode") && Has(text, "the choice of the window"), "then the run is there: " + text);
        { std::ofstream again(path, std::ios::binary); }
        read();
        Check(Has(text, "Return per episode") && !Has(text, "cannot be read"), "a training that starts again empties it: the page waits: " + text);
    }
    std::filesystem::remove(path);
}

/** @brief The first line can come between two looks at the journal: the page still waits, it says nothing of a journal that cannot be read. */
void FirstLineBetweenTwoLooksIsNoError()
{
    std::filesystem::path const path = std::filesystem::temp_directory_path() / "ppokit_dashboard_first_line.jsonl";
    std::filesystem::remove(path);
    {
        studio::TrainingDashboardView view(path);
        WriteRun(path, true);
        std::string text;
        Frame(view, nullptr);
        Frame(view, &text);
        Check(Has(text, "No curves yet") && !Has(text, "cannot be read"), "the page waits for its next look: " + text);
        view.Refresh();
        Frame(view, nullptr);
        Frame(view, &text);
        Check(Has(text, "Return per episode"), "then the run is there: " + text);
    }
    std::filesystem::remove(path);
}

/** @brief The summary line, the breakdown of the return and the questions of Learning, read as text. */
void VerdictsFirst()
{
    using Tab = studio::TrainingDashboardView::Tab;
    std::filesystem::path const path = std::filesystem::temp_directory_path() / "ppokit_dashboard_verdicts.jsonl";
    WriteRun(path, true);
    {
        studio::TrainingDashboardView view(path);
        std::string const rewards = TabText(view, Tab::Rewards);
        Check(Has(rewards, "Going well.") && Has(rewards, "The return keeps rising and the learning is healthy."),
            "a healthy run says so in one line: " + rewards);
        Check(Has(rewards, "Return per episode") && Has(rewards, "Rising over the last 10 updates.")
                && Has(rewards, "Where the return comes from") && Has(rewards, "Path") && Has(rewards, "+9")
                && Has(rewards, "Crash") && Has(rewards, "-3"),
            "Rewards: the return and what its trend means, then each channel with its reward per episode: " + rewards);
        Check(!Has(rewards, "Per step (weighted)") && Has(rewards, "Curve of each reward")
                && !Has(rewards, "Weight history"),
            "the curves of the rewards are folded; no weight changed, so no history");
        view.SetCurvesShown(true);
        Check(Has(TabText(view, Tab::Rewards), "Per step (weighted)"), "unfolded, they are there");
        view.SetCurvesShown(false);

        std::string const learning = TabText(view, Tab::Learning);
        Check(Has(learning, "No known problem pattern") && !Has(learning, "Why isn't learning"),
            "Learning assistant abstains on incomplete evidence");
        Check(Has(learning, "Is the policy changing at a safe pace?") && Has(learning, "Policy change")
                && Has(learning, "Clipped samples") && Has(learning, "Within target.") && Has(learning, "0.009 \xC2\xB7 within target 0.02")
                && Has(learning, "12 % \xC2\xB7 under 30 %"),
            "Learning: a question, the verdict, then every number with its plain name and its meaning: " + learning);
        Check(Has(learning, "Is it still exploring?") && Has(learning, "Average policy entropy changed little. This alone cannot confirm exploration.")
                && Has(learning, "Does the critic track changes in its targets?") && Has(learning, "82 % of target variance"),
            "the three questions are asked");
        Check(learning.find("Within target.") < learning.find("0.009 \xC2\xB7 within target"),
            "the verdict comes before the figures and their curves");
        Check(!Has(learning, "Open \"") && Has(learning, "Other statistics") && !Has(learning, "Policy loss"),
            "nothing to change: no link to a setting; the policy loss is folded: " + learning);
        view.SetOtherStatisticsShown(true);
        std::string const others = TabText(view, Tab::Learning);
        Check(Has(others, "Policy loss"), "unfolded, the policy loss is there");
        Check(Has(others, "The same at every update"), "what never changes is a number, not a flat curve: " + others);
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
                && Has(learning, "Open \"Learning rate\"")
                && Has(learning, "Worse than a constant. Check target scale and value loss.")
                && !Has(learning, "Open \"Critic learning rate\""),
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
    Check(view.Trains() && Has(text, "training \xC2\xB7 "), "a journal just written is a run that trains: " + text);
    view.TrainingEnded();
    text.clear();
    Frame(view, &text);
    Check(!view.Trains() && Has(text, "ended ") && Has(text, " ago"), "its end is shown at once: " + text);
    view.TrainingStarted();
    text.clear();
    Frame(view, &text);
    Check(view.Trains() && Has(text, "starting"), "started again, it is not ended: " + text);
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

/**
 * @brief While a run trains its verdict changes at any update: the views, the curve and the weights
 *        under it stay where they are, however long the sentence, and so does the menu of the header.
 *        They are at the same place once the run has ended.
 */
void StaysInPlaceWhileItTrains()
{
    std::filesystem::path const path = std::filesystem::temp_directory_path() / "ppokit_dashboard_place.jsonl";
    ImGuiIO& io = ImGui::GetIO();
    ImVec2 const previous = io.DisplaySize;
    // The width the page has in a window of 1366 x 768 with the game beside it.
    io.DisplaySize = ImVec2(548.F + 2.F * ImGui::GetStyle().WindowPadding.x, 768.F);
    struct Place
    {
        float tabs = 0.F;
        float end = 0.F;
        float menu = 0.F;
    };
    auto const place = [](studio::TrainingDashboardView& view) {
        Frame(view);
        Frame(view);
        ImGuiWindow const* const window = ImGui::FindWindowByName("dashboard");
        return Place{studio::SegmentCenter(0).y, window->DC.CursorMaxPos.y + window->Scroll.y, studio::ViewActionCenter(1).x};
    };
    // One update more each time: the return rises, then varies with one episode per update, then the updates are too large.
    auto const write = [&path](std::uint64_t updates, int shape) {
        std::filesystem::remove(path);
        runtime::RunHeader header;
        header.task = "place";
        header.channels = {{"path", "Path", 1.0}, {"crash", "Crash", 0.5}};
        header.settings = {{"target_kl", 0.02}, {"actor_learning_rate", 0.0003}};
        runtime::RunLogWriter writer(path, header);
        for (std::uint64_t update = 1; update <= updates; ++update)
        {
            runtime::UpdateRecord record;
            record.update = update;
            // The time of the run gains a digit on the way.
            record.elapsedSeconds = static_cast<double>(update) * 1.9;
            record.rewards.steps = 100;
            record.rewards.episodes = 1;
            record.rewards.episodeReturnMean = shape == 0 ? static_cast<double>(update)
                : (update > updates - 5 ? 3.0 : 4.0) + static_cast<double>(update % 3);
            record.rewards.channels.assign(header.channels.size(), {0.1, 0.1, 9.0, 9.0});
            record.ppo = {{"entropy", 1.4}, {"approx_kl", shape == 2 ? 0.09 : 0.009}, {"clip_fraction", 0.12}, {"explained_variance", 0.82}};
            writer.WriteUpdate(record);
        }
    };
    write(50, 0);
    studio::TrainingDashboardView view(path);
    view.TrainingStarted();
    view.SelectTab(studio::TrainingDashboardView::Tab::Rewards);
    std::string text;
    Place first;
    std::uint64_t updates = 50;
    for (int const shape : {0, 1, 0, 1})
    {
        write(++updates, shape);
        view.Refresh();
        Place const now = place(view);
        if (updates == 51) first = now;
        Frame(view, &text);
        Check(Has(text, shape == 0 ? "Nothing to change." : "with no clear fall"), "the sentence follows the run: " + text);
        Check(now.tabs == first.tabs && now.end == first.end && now.menu == first.menu,
            "nothing moves at update " + std::to_string(updates) + ": tabs " + std::to_string(first.tabs) + " then "
                + std::to_string(now.tabs) + ", end " + std::to_string(first.end) + " then " + std::to_string(now.end)
                + ", menu " + std::to_string(first.menu) + " then " + std::to_string(now.menu));
    }
    // A sentence too long for its line is cut there, whole in its tooltip.
    write(++updates, 2);
    view.Refresh();
    Place const longest = place(view);
    Frame(view, &text);
    Check(Has(text, "Needs attention"), "updates that are too large are said: " + text);
    write(++updates, 0);
    view.Refresh();
    Place const after = place(view);
    Check(longest.tabs == first.tabs && longest.end == first.end && after.tabs == first.tabs && after.end == first.end,
        "a long sentence moves nothing, nor the shorter one that follows");
    view.TrainingEnded();
    Place const rest = place(view);
    Check(rest.tabs == first.tabs && rest.end == first.end && rest.menu == first.menu, "at rest the page is the one of the run that trains");
    io.DisplaySize = previous;
    std::error_code ignored;
    std::filesystem::remove(path, ignored);
}

/** @brief A training shared with other computers says what they bring, and what happened to one that was lost. */
void SharedTraining()
{
    std::filesystem::path const folder = std::filesystem::temp_directory_path() / "ppokit_dashboard_shared";
    std::filesystem::remove_all(folder);
    std::filesystem::create_directories(folder);
    WriteRun(folder / "metrics.jsonl", true);
    auto const draw = [&](bool trains) {
        studio::TrainingDashboardView view(folder / "metrics.jsonl");
        view.Refresh();
        if (!trains) view.TrainingEnded();
        return TabText(view, studio::TrainingDashboardView::Tab::Speed);
    };
    std::string const alone = draw(true);
    Check(!Has(alone, "PC-Salon") && !Has(alone, "computer"), "a training of one computer says nothing of computers: " + alone);
    auto const write = [&](char const* message, char const* state) {
        std::ofstream(folder / "computers.json") << R"({"schema":"ppokit.computers-status/1","update":3,"speedup":1.6,"message":")" << message
            << R"(","computers":[{"id":"","name":"This computer","this":true,"state":"working","environments":8,"collect_seconds":11},)"
            << R"({"id":"21fc","name":"PC-Salon","state":")" << state << R"(","environments":8,"collect_seconds":7,"wait_seconds":4}]})";
    };
    write("", "working");
    std::string text = draw(true);
    Check(Has(text, "1.6x faster with PC-Salon.") && Has(text, "This computer 50 %, PC-Salon 50 %") && Has(text, "The others wait for this computer."),
        "with another one, the gain, the parts and who is waited for: " + text);
    text = draw(false);
    Check(!Has(text, "PC-Salon"), "a training that ended says no more of it: " + text);
    write("PC-Salon was lost. The training goes on here.", "lost");
    text = draw(true);
    Check(Has(text, "PC-Salon was lost.") && Has(text, "The training goes on here."), "a computer that was lost is said: " + text);
    std::filesystem::remove_all(folder);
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
        Check(view.TrainsElsewhere() && view.Trains() && Has(text, "training \xC2\xB7 "), "it trains in a terminal: " + text);
    }
    std::filesystem::last_write_time(path, std::filesystem::file_time_type::clock::now());
    view.Refresh();
    after(std::chrono::milliseconds(1100));
    Check(!view.TrainsElsewhere() && !view.Trains() && Has(text, "ended "), "its end is said at once: " + text);
    std::filesystem::last_write_time(path, std::filesystem::file_time_type::clock::now() - std::chrono::hours(1));
    studio::TrainingDashboardView opened(path);
    opened.PollElsewhere();
    text.clear();
    Frame(opened, &text);
    Check(Has(text, "ended "), "a project opened long after says it too, not \"stopped or paused\": " + text);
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
        auto const press = [&io, &view](ImVec2 point) {
            io.AddMousePosEvent(point.x, point.y);
            Frame(view);
            io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
            Frame(view);
            io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
            Frame(view);
        };
        Frame(view);
        press(studio::ViewActionCenter(1));
        // A menu takes its size in the frame that opens it.
        Frame(view);
        ImGuiContext const& context = *ImGui::GetCurrentContext();
        Check(context.OpenPopupStack.Size == 1, "the menu of the header opens");
        if (context.OpenPopupStack.Size != 1 || context.OpenPopupStack[0].Window == nullptr) return;
        // Its first entry, under the padding of the menu.
        ImGuiWindow const& menu = *context.OpenPopupStack[0].Window;
        press(ImVec2(menu.Pos.x + 0.5F * menu.Size.x, menu.DC.CursorStartPos.y + 0.5F * ImGui::GetTextLineHeight()));
        Check(context.OpenPopupStack.Size == 0, "the choice of an entry closes the menu");
        io.AddMousePosEvent(-1.F, -1.F);
    };
    auto const until = [&view](char const* part) {
        for (int attempt = 0; attempt < 500; ++attempt)
        {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            Frame(view);
            view.PollReport();
            if (std::optional<studio::ReportNotice> const notice = view.TakeReportNotice()) return Has(notice->text, part);
        }
        return false;
    };
    Frame(view);
    Check(!std::filesystem::exists(report) && !view.TakeReportNotice(), "the report is written on demand only");
    click();
    Check(until("it should open in your browser") && opened == std::vector<std::filesystem::path>{report}
            && std::filesystem::file_size(report) > 0,
        "Open report writes the page and opens it once");
    works = false;
    click();
    Check(until("Report written. Open it in a browser"), "without a browser the page says where the report is");
    Check(!view.TakeReportNotice(), "what became of the report is said once");
    click();
    for (int attempt = 0; attempt < 500 && opened.size() < 3; ++attempt)
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        view.PollReport();
    }
    view.TrainingStarted();
    Check(opened.size() == 3 && !view.TakeReportNotice(), "a training that starts takes away what was to be said of the report of the one before");
    view.TrainingEnded();
    std::filesystem::remove(report);
    std::filesystem::create_directories(report / "not-a-file");
    click();
    Check(until("The report was not written") && opened.size() == 3, "a report that cannot be written is said, and not opened");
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
        Check(Has(young, "Return per episode") && Has(young, "Needs about 15 updates to show a trend.") && Has(young, "too early to say"),
            "four updates: the return has no trend yet, and says so: " + young);
        Check(Has(young, "Weight history")
                && !Has(young, "Apply at next update")
                && Has(young, "Distance to the targets") && Has(young, "Control effort"),
            "a run the studio does not supervise shows its weights read-only "
            "and offers the history of the change it journaled: " + young);
        view.SetHistoryShown(true);
        Check(Has(TabText(view, Tab::Rewards), "From update 5:"), "the weight history lists the change");
        view.SetHistoryShown(false);
        std::string const probes = TabText(view, Tab::Probes);
        Check(Has(probes, "This run does not measure its blocks") && Has(probes, "Launch settings") && !Has(probes, "Blocks of the network"),
            "without probes the view says what gives them, and nothing else: " + probes);
        std::string const speed = TabText(view, studio::TrainingDashboardView::Tab::Speed);
        Check(Has(speed, "This journal has no timing"), "without timing, Speed says why it is empty: " + speed);
        std::string const compare = TabText(view, Tab::Compare);
        Check(Has(compare, "Compare with another project") && Has(compare, "Nothing compared yet"),
            "Compare asks for the other run and waits for an explicit request: " + compare);
        {
            std::filesystem::path const untrained = std::filesystem::temp_directory_path() / "ppokit_dashboard_untrained";
            std::filesystem::remove_all(untrained);
            std::filesystem::create_directories(untrained);
            std::ofstream(untrained / "project.json") << R"({"schema": "ppokit.project/1", "name": "untrained", "program": {
                "executable": "ppokit-run", "train": ["train", "--project", "{project}"]},
                "libraries": {"environment": "reach_environment", "network": "ppokit_graph_network"}})";
            ImGuiIO& io = ImGui::GetIO();
            ImVec2 field(-1.F, -1.F);
            for (float y = 4.F; y < io.DisplaySize.y && field.x < 0.F; y += 8.F)
            {
                io.AddMousePosEvent(60.F, y);
                Frame(view);
                if (ImGui::GetMouseCursor() == ImGuiMouseCursor_TextInput) field = ImVec2(60.F, y);
            }
            for (bool const down : {true, false})
            {
                io.AddMouseButtonEvent(ImGuiMouseButton_Left, down);
                Frame(view);
            }
            io.AddMousePosEvent(-1.F, -1.F);
            io.AddInputCharactersUTF8(untrained.u8string().c_str());
            Frame(view);
            for (bool const down : {true, false})
            {
                io.AddKeyEvent(ImGuiKey_Enter, down);
                Frame(view);
            }
            std::string const answer = TabText(view, Tab::Compare);
            Check(Has(answer, "This project has no training yet.") && !Has(answer, "journal"),
                "a project that was never trained is said so: " + answer);
            std::filesystem::remove_all(untrained);
        }
        std::string const settings = TabText(view, Tab::Settings);
        Check(Has(settings, "as at the start of this run") && Has(settings, "Horizon (gamma)"),
            "Settings: the run's hyper-parameters, read only: " + settings);
        {
            std::filesystem::path const dqnPath = std::filesystem::temp_directory_path() / "ppokit_dashboard_dqn_tests.jsonl";
            std::filesystem::remove(dqnPath);
            {
                runtime::RunHeader dqn;
                dqn.task = "choice";
                dqn.settings = runtime::SettingsValues(ppokit::schema::ParseTrainingPlan(
                    R"({"schema": "ppokit.train/1", "algorithm": "dqn", "dqn": {"loss": "squared"}})", "training.json"));
                runtime::RunLogWriter const journal(dqnPath, dqn);
            }
            studio::TrainingDashboardView replay(dqnPath);
            std::string const shown = TabText(replay, Tab::Settings);
            Check(Has(shown, "Error measure (loss)") && Has(shown, "squared") && Has(shown, "Double DQN"),
                "the settings of DQN have their titles, and its choices their names: " + shown);
            std::filesystem::remove(dqnPath);
        }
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
        Check(Has(probes, "Actor") && Has(probes, "Output spread") && Has(probes, "Gradient size")
                && Has(probes, "of the outputs of 'trunk' are exactly zero") && !Has(probes, "looks healthy"),
            "Probes: the network and the statistic are choices, and a block with a problem gets its remark: " + probes);
        Check(Has(probes, "Values of each block") && !Has(probes, "0 / 0.5"), "the numbers of the blocks are folded: " + probes);
        view.SetBlockValuesShown(true);
        probes = TabText(view, studio::TrainingDashboardView::Tab::Probes);
        Check(Has(probes, "Mean / SD") && Has(probes, "64") && Has(probes, "0 / 0.5") && Has(probes, "0.01"),
            "inspection reports the observed outputs and parameter gradient: " + probes);
        auto const original = io.DisplaySize;
        io.DisplaySize.x = 480.F;
        Frame(view);
        Frame(view, &probes);
        ImGuiWindow const* const window = ImGui::FindWindowByName("dashboard");
        Check(Has(probes, "Output spread") && window->DC.CursorMaxPos.x <= window->WorkRect.Max.x + 1.F,
            "in a narrow page the choice of the statistic stays in it: " + std::to_string(window->DC.CursorMaxPos.x) + " of "
                + std::to_string(window->WorkRect.Max.x) + " " + probes);
        io.DisplaySize = original;
        view.SetBlockValuesShown(false);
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
        Check(!Has(supervised, "Apply at next update") && !Has(supervised, "Discard"), "nothing to apply before a weight is changed: " + supervised);
        view.Weights().SetDraft(0, 2.0);
        std::string const edited = TabText(view, studio::TrainingDashboardView::Tab::Rewards);
        Check(Has(edited, "Apply at next update") && Has(edited, "Discard"),
            "a supervised training takes weight changes, and the view offers to apply them: " + edited);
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

    RefusedWeightsSayWhy();
    WeightsFitANarrowPage();
    CopyShowsItsAgreement();
    EmptyJournalIsATrainingThatStarts();
    FirstLineBetweenTwoLooksIsNoError();
    VerdictsFirst();
    ThinnedCurve();
    LongRunIsDrawnWhole();
    LongCurveIsNeverStale();
    NarrowPage();
    ReturnWithHolesIsDrawn();
    ReplacedJournal();
    EndedShortOfItsTest();
#if defined(PPOKIT_PONG_PROJECT)
    MissingXrayIsAskedFor();
#endif
    RunState();
    StaysInPlaceWhileItTrains();
    SharedTraining();
    TerminalRun();
    Report();

    // A team sample is visible even without block probes. The zero cosine denominator
    // of an inactive role must not invent a conflict.
    auto const teamPath = path.parent_path() / "ppokit_dashboard_team.jsonl";
    {
        runtime::RunLogWriter teamWriter(teamPath, header);
        auto team = std::make_shared<runtime::TeamReport>();
        team->slots.resize(2);
        team->slots[0].identity = "Alpha";
        team->slots[1].identity = "Bravo";
        team->slots[0].role = "left";
        team->slots[1].role = "right";
        for (auto& slot : team->slots)
        {
            slot.members = slot.active = 1;
            slot.heads.push_back({"move.choice"});
        }
        team->roles = {{"left", 1, 1.}, {"right", 1, 2.}};
        team->pairs.push_back({0, 1, -0.5});
        runtime::UpdateRecord record;
        record.update = 1;
        record.rewards.channels.resize(2);
        record.team = team;
        teamWriter.WriteUpdate(record);
        studio::TrainingDashboardView dashboard(teamPath);
        auto const text = TabText(dashboard, studio::TrainingDashboardView::Tab::Probes);
        Check(Has(text, "Agents of the team") && Has(text, "Alpha") && Has(text, "Conflict") && Has(text, "left"),
            "team sample, identity and gradient conflict in Probes: " + text);
        record.update = 2;
        team->pairs[0].cosine.reset();
        team->roles[1].norm.reset();
        team->roles[1].rows = 0;
        team->slots[1].active = 0;
        teamWriter.WriteUpdate(record);
        dashboard.Refresh();
        auto const next = TabText(dashboard, studio::TrainingDashboardView::Tab::Probes);
        Check(!Has(next, "Conflict") && Has(next, "unavailable"), "undefined cosine is not a conflict: " + next);
        Check(Has(next, "Actions of each agent") && !Has(next, "move.choice"), "what each agent chose is folded: " + next);
        dashboard.SetTeamActionsShown(true);
        auto const actions = TabText(dashboard, studio::TrainingDashboardView::Tab::Probes);
        Check(Has(actions, "move.choice") && Has(actions, "Saturated"), "unfolded, it lists the actions of each agent: " + actions);
    }
    std::filesystem::remove(teamPath);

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
        masked.SetBlockValuesShown(true);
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
