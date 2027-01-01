// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The window of the game opened from the window of a project: ppokit-viewer on a run, or on replays.
 */
#include "project_window.hpp"

#include "evaluation_view.hpp"
#include "page_header.hpp"
#include "project_window_parts.hpp"
#include "time_machine_view.hpp"

#include "ppokit/editor/evaluation_replay.hpp"
#include "ppokit/eval/evaluation.hpp"
#include "ppokit/ipc/control.hpp"
#include "ppokit/schema/block_graph_schema.hpp"
#include "ppokit/schema/project.hpp"

#include <nlohmann/json.hpp>

#include <imgui.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <exception>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ppokit::studio {
namespace {

/** @brief How often the Time machine checks again that the project has a viewer and a Visualiseur. */
constexpr auto ReplayViewerPeriod = std::chrono::seconds(2);

/**
 * @brief Why the window of a live game closed by itself. New projects all send their game to the same port: two of them
 *        watched at once is what a user meets.
 * @param start What it means for the run: "No live view", "Play stopped".
 * @param message What the viewer said ("PPOKit datagram: port 47000 is taken"), without its name; empty when it said nothing.
 * @param again What to do once the other viewer is closed (" and press Open viewer"); empty for nothing.
 */
std::string LiveViewProblem(std::string const& start, std::string const& message, char const* again)
{
    constexpr std::string_view Port = "port ";
    constexpr std::string_view Taken = " is taken";
    std::size_t const taken = message.rfind(Taken);
    std::size_t const port = message.rfind(Port, taken);
    if (taken == std::string::npos || port == std::string::npos)
        return start + ": its game window closed with an error" + (message.empty() ? std::string(".") : ": " + message);
    std::size_t const number = port + Port.size();
    return start + ": another viewer already uses port " + message.substr(number, taken - number) + ". Close it" + again
        + ", or change \"port\" in network.json.";
}

/** @brief The player of a training: its share of the width, its top under the top bar and its own title bar, in font sizes. */
constexpr float PlayerWidthShare = 0.38F;
constexpr float PlayerTopInEms = 7.F;
/** @brief Narrowest window the page shares with the player; on a smaller one the player covers a part of it. */
constexpr float SharedWindowInEms = 72.F;
/** @brief Why the viewer cannot open: no observer of the network draws the game. */
constexpr char NoVisualiserText[] = "This project has no visualiser to show the game.";

/** @brief The registered ppokit-viewer, or empty. */
std::filesystem::path FindViewer(std::vector<std::filesystem::path> const& programs)
{
    for (std::filesystem::path const& program : programs)
    {
        if (program.stem() == "ppokit-viewer")
        {
            return program;
        }
    }
    return {};
}

/** @brief The "port" an observer's configuration sends to, if it has one. */
std::optional<int> ObserverPort(schema::ObserverSpec const& observer)
{
    nlohmann::json const config = nlohmann::json::parse(observer.config, nullptr, false);
    if (!config.is_object() || !config.contains("port") || !config.at("port").is_number())
    {
        return std::nullopt;
    }
    double const port = config.at("port").get<double>();
    if (!(port >= 0.0 && port <= 65535.0)) return std::nullopt;
    return static_cast<int>(port);
}

} // namespace

void ProjectWindow::PollViewerOutput()
{
    GameViewer::Output output = viewer_.TakeOutput();
    for (std::string& line : output.lines) console_.Add(std::move(line));
    if (output.replayFailed)
        Report("The viewer closed with an error" + (viewer_.Message().empty() ? std::string(".") : ": " + viewer_.Message()), true);
    if (output.liveFailed)
        Report(LiveViewProblem("No live view", viewer_.Message(), " and press Open viewer"), true);
}

void ProjectWindow::StopUnwatchedPlay()
{
    if (running_ != schema::ProjectCommand::Inference || !process_.Running() || livePending_)
    {
        return;
    }
    if (viewerForRun_ && viewer_.Running())
    {
        playWatched_ = true;
        return;
    }
    if (!playWatched_ || stopRequested_)
    {
        return;
    }
    // Esc or the close button of the game window: nothing is left to watch, so the game ends too.
    playWatched_ = false;
    bool const failed = viewer_.Failed();
    gameClosed_ = failed ? LiveViewProblem("Play stopped", viewer_.Message(), "") : "Play stopped: its game window was closed.";
    gameClosedIsError_ = failed;
    RequestStop();
}

bool ProjectWindow::PlayerFits() const
{
    // Once this window moves or changes size, the player is not where the page left it the room.
    ImVec2 const window = ImGui::GetIO().DisplaySize;
    return playerWindow_ && desktopPosition_ && playerWindow_->x == desktopPosition_->x && playerWindow_->y == desktopPosition_->y
        && playerWindow_->z == window.x && playerWindow_->w == window.y && window.x >= ImGui::GetFontSize() * SharedWindowInEms;
}

ImVec4 ProjectWindow::PlayerPlace() const
{
    ImVec2 const window = ImGui::GetIO().DisplaySize;
    float const em = ImGui::GetFontSize();
    float const top = em * PlayerTopInEms;
    float const width = std::max(em, window.x * PlayerWidthShare);
    // About square, as most games are, with a line of text above and below.
    float const height = std::max(em, std::min(width + em * 4.F, window.y - top - em));
    return {window.x - width - em, top, width, height};
}

void ProjectWindow::OpenViewer(bool const quietWithoutVisualiseur)
{
    if (!task_)
    {
        if (!quietWithoutVisualiseur)
        {
            Report("The visualiser cannot be found: task.json has an error.", true);
        }
        return;
    }
    try
    {
        schema::BlockGraphSchema const graphs = schema::LoadBlockGraph(project_.Network(), *task_);
        for (schema::ObserverSpec const& observer : graphs.observers)
        {
            std::optional<int> const port = ObserverPort(observer);
            if (!port)
            {
                continue;
            }
            std::filesystem::path const viewer = FindViewer(programs_);
            if (viewer.empty())
            {
                Report(MissingProgramText("ppokit-viewer"), true);
                return;
            }
            auto session = NewSession();
            std::vector<std::string> arguments{"--view", observer.component.library->Path().u8string(), "--port",
                std::to_string(*port), "--control", session->Endpoint()};
            // A training is watched beside its curves; Play and "Open viewer" have a window of their own.
            bool const beside = quietWithoutVisualiseur && running_ == schema::ProjectCommand::Train && desktopPosition_
                && ImGui::GetIO().DisplaySize.x > 0.F;
            if (beside)
            {
                ImVec4 const place = PlayerPlace();
                arguments.push_back("--place");
                arguments.push_back(std::to_string(static_cast<int>(desktopPosition_->x + place.x)) + ","
                    + std::to_string(static_cast<int>(desktopPosition_->y + place.y)) + ","
                    + std::to_string(static_cast<int>(place.z)) + "," + std::to_string(static_cast<int>(place.w)));
            }
            viewer_.Start(GameViewer::Game::Live, viewer, arguments, project_.root, std::move(session));
            viewerForRun_ = quietWithoutVisualiseur;
            playerWindow_.reset();
            if (beside)
            {
                ImVec2 const window = ImGui::GetIO().DisplaySize;
                playerWindow_ = ImVec4(desktopPosition_->x, desktopPosition_->y, window.x, window.y);
            }
            if (!quietWithoutVisualiseur) Report("Viewer opened.", false);
            return;
        }
        if (!quietWithoutVisualiseur)
        {
            Report(NoVisualiserText, true);
        }
    }
    catch (std::exception const& error)
    {
        if (!quietWithoutVisualiseur)
        {
            Report(error.what(), true);
        }
    }
}

void ProjectWindow::WatchEpisode(std::size_t index)
{
    bool const recorded = std::exchange(episodeToWatch_, std::nullopt).has_value();
    auto const* saved = evaluation_->SavedResult();
    if (!saved || index >= saved->episodeCount) return;
    auto report = eval::EvaluationReportPath(project_.Checkpoints(), saved->report.suite);
    auto const problem = editor::EvaluationReplayProblem(report, evaluation_->SavedDigest(), saved->report.policySha256);
    if (!problem.empty())
    {
        // Just recorded, and still not a replay of this evaluation: recording once more would not help.
        if (recorded) Report(problem, true);
        else if (RecordEvaluationReplay())
        {
            episodeToWatch_ = index;
            suiteToWatch_ = evaluation_->SelectedSuite();
        }
        return;
    }
    ReplayRequest request;
    request.replays = {{report.replace_extension(".ppkr"), "episode " + std::to_string(index + 1)}};
    request.episode = index;
    OpenReplayViewer(request);
}

ViewAction ProjectWindow::ViewerAction()
{
    bool const open = viewer_.Running();
    auto const now = std::chrono::steady_clock::now();
    if (!viewerOfferedAt_ || now - *viewerOfferedAt_ >= OverviewPeriod)
    {
        viewerOfferedAt_ = now;
        viewerOffered_ = HasObservers();
    }
    // A project without a visualiser has no game to show: nothing offers to.
    return {open ? "Close viewer" : "Open viewer", open ? "Closes the window of the game." : "Shows the game this training plays, in its own window.",
        !viewer_.Closing(), false, open || viewerOffered_ ? ViewAction::Place::Header : ViewAction::Place::Hidden, std::nullopt};
}

std::filesystem::path ProjectWindow::VisualiseurLibrary(std::string& problem) const
{
    if (!task_)
    {
        problem = "The visualiser cannot be found: task.json has an error.";
        return {};
    }
    try
    {
        schema::BlockGraphSchema const graphs = schema::LoadBlockGraph(project_.Network(), *task_);
        for (schema::ObserverSpec const& observer : graphs.observers)
        {
            if (ObserverPort(observer) && observer.component.library)
            {
                return observer.component.library->Path();
            }
        }
        problem = NoVisualiserText;
    }
    catch (std::exception const& error)
    {
        problem = std::string("The network does not load: ") + error.what();
    }
    return {};
}

void ProjectWindow::RefreshReplayViewerProblem()
{
    // Finding the Visualiseur loads network.json: not at every frame.
    auto const now = std::chrono::steady_clock::now();
    if (replayViewerCheckedAt_ && now - *replayViewerCheckedAt_ < ReplayViewerPeriod)
    {
        return;
    }
    replayViewerCheckedAt_ = now;
    replayViewerProblem_.clear();
    if (FindViewer(programs_).empty())
    {
        replayViewerProblem_ = MissingProgramText("ppokit-viewer");
        return;
    }
    (void)VisualiseurLibrary(replayViewerProblem_);
}

bool ProjectWindow::OpenReplayViewer(ReplayRequest const& request)
{
    if (request.replays.empty())
    {
        Report("This snapshot has no replay to play.", true);
        return false;
    }
    if (FindViewer(programs_).empty())
    {
        Report(MissingProgramText("ppokit-viewer"), true);
        return false;
    }
    std::string problem;
    if (VisualiseurLibrary(problem).empty())
    {
        Report(problem, true);
        return false;
    }
    if (!viewer_.Running())
    {
        pendingReplay_.reset();
        return StartReplayViewer(request);
    }
    // A viewer holds nothing to save: the one open, on a run or on other replays, is replaced.
    // Kill does not wait for the exit: the new viewer starts at a later poll, once it is over.
    if (viewerForRun_ && running_ == schema::ProjectCommand::Inference && process_.Running())
    {
        // The game that plays gives its window to the replay: nothing is left to watch, so it ends too.
        playWatched_ = false;
        viewerForRun_ = false;
        gameClosed_ = "Play stopped: the replay takes its window.";
        gameClosedIsError_ = false;
        RequestStop();
    }
    viewer_.Replace();
    viewerForRun_ = false;
    pendingReplay_ = std::make_unique<ReplayRequest>(request);
    Report("Closing the previous viewer: the replays open in a moment.", false);
    return true;
}

void ProjectWindow::StartPendingReplayViewer()
{
    if (!pendingReplay_ || viewer_.Running())
    {
        return;
    }
    ReplayRequest const request = std::move(*pendingReplay_);
    pendingReplay_.reset();
    StartReplayViewer(request);
}

bool ProjectWindow::StartReplayViewer(ReplayRequest const& request)
{
    std::filesystem::path const viewer = FindViewer(programs_);
    std::string problem;
    std::filesystem::path const library = VisualiseurLibrary(problem);
    if (viewer.empty() || library.empty())
    {
        Report(problem.empty() ? MissingProgramText("ppokit-viewer") : problem, true);
        return false;
    }
    try
    {
        std::vector<std::string> arguments = {"--view", library.u8string()};
        std::vector<std::string> const replays = ViewerReplayArguments(request);
        arguments.insert(arguments.end(), replays.begin(), replays.end());
        std::unique_ptr<ipc::Supervisor> session = NewSession();
        arguments.insert(arguments.end(), {"--control", session->Endpoint()});
        viewer_.Start(GameViewer::Game::Replay, viewer, arguments, project_.root, std::move(session));
        playerWindow_.reset();
        viewerForRun_ = false;
    }
    catch (std::exception const& error)
    {
        Report(error.what(), true);
        return false;
    }
    std::string const opened = "Replay of " + request.replays[request.first].label + " opened.";
    if (request.shift)
    {
        Report(opened + " F8 raises and F7 lowers " + request.shift->name + ", R puts it back.", false);
        return true;
    }
    Report(opened, false);
    return true;
}

} // namespace ppokit::studio
