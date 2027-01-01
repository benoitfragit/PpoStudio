// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The program ppokit-viewer the studio opens: started, followed, stopped.
 */
#include "game_viewer.hpp"

#include "project_window_parts.hpp"

#include <utility>

namespace ppokit::studio {

void GameViewer::Start(Game game, std::filesystem::path const& program, std::vector<std::string> const& arguments,
    std::filesystem::path const& folder, std::unique_ptr<ipc::Supervisor> session)
{
    process_.Start(program, arguments, folder);
    if (game == Game::Replay)
    {
        replayWatched_ = true;
        liveWatched_ = false;
    }
    else
    {
        liveWatched_ = true;
    }
    message_.clear();
    control_ = std::move(session);
    stopAt_.reset();
}

void GameViewer::RequestStop()
{
    if (!process_.Running() || stopAt_) return;
    liveWatched_ = false;
    if (control_) control_->Request(ipc::Command::Stop);
    stopAt_ = std::chrono::steady_clock::now();
}

void GameViewer::Replace()
{
    replayWatched_ = false;
    liveWatched_ = false;
    process_.Kill();
    control_.reset();
    stopAt_.reset();
}

void GameViewer::Tick()
{
    if (control_) control_->Tick();
    if (stopAt_ && std::chrono::steady_clock::now() - *stopAt_ >= InteractiveStopTimeout)
    {
        replayWatched_ = false;
        process_.Kill();
    }
}

GameViewer::Output GameViewer::TakeOutput()
{
    Output output;
    bool const ended = !process_.Running();
    // Its own messages only: raylib writes a page of them at each start.
    std::string const prefix = "ppokit-viewer: ";
    for (std::string& line : process_.TakeLines())
    {
        if (line.rfind(prefix, 0) != 0) continue;
        message_ = line.substr(prefix.size());
        output.lines.push_back(std::move(line));
    }
    if (!ended) return output;
    bool const failed = Failed();
    output.replayFailed = std::exchange(replayWatched_, false) && failed;
    output.liveFailed = std::exchange(liveWatched_, false) && failed;
    return output;
}

void GameViewer::Release()
{
    if (!process_.Running()) { control_.reset(); stopAt_.reset(); }
}

} // namespace ppokit::studio
