// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The window of the game: the program ppokit-viewer the studio opens on a run or on replays, its session, its
 *        messages, how it is stopped.
 * @details What it shows and when it opens is decided by the window of the project (project_window_viewer.cpp).
 */
#pragma once

#include "ppokit/editor/process.hpp"
#include "ppokit/ipc/control.hpp"

#include <chrono>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace ppokit::studio {

class GameViewer final
{
public:
    /** @brief What it was opened on. */
    enum class Game
    {
        /** @brief The game of a run, as it is played. */
        Live,
        Replay,
    };
    /** @brief What it wrote since the last time, and whether it just closed with an error nobody asked for. */
    struct Output final
    {
        /** @brief Its own messages, for the console. */
        std::vector<std::string> lines;
        bool replayFailed = false;
        bool liveFailed = false;
    };

    bool Running() { return process_.Running(); }
    /** @brief Whether it was asked to close and has not been seen closed yet. */
    bool Closing() const noexcept { return stopAt_.has_value(); }
    /** @brief Whether it closed with an error. */
    bool Failed() { return process_.ExitCode().value_or(0) != 0; }
    /** @brief A replay viewer that nothing asked to stop. */
    bool ShowsReplay() const noexcept { return replayWatched_; }
    /** @brief Last message: it may arrive some frames before the end of the program. */
    std::string const& Message() const noexcept { return message_; }

    /**
     * @brief Starts `program`, whose `arguments` name the endpoint of `session`.
     * @throws std::runtime_error when it cannot be started; nothing changes then.
     */
    void Start(Game game, std::filesystem::path const& program, std::vector<std::string> const& arguments,
        std::filesystem::path const& folder, std::unique_ptr<ipc::Supervisor> session);
    /** @brief Stop the viewer independently, with a short forced-termination deadline. */
    void RequestStop();
    /** @brief Ends it at once, to open another in its place: how it ends is no news. */
    void Replace();

    /** @brief Keeps its session alive, and ends a viewer that does not close in time. */
    void Tick();
    Output TakeOutput();
    /** @brief Forgets the session of a viewer that is closed. */
    void Release();

private:
    std::unique_ptr<ipc::Supervisor> control_;
    std::optional<std::chrono::steady_clock::time_point> stopAt_;
    editor::Process process_;
    /** @brief A replay viewer runs that nothing asked to stop: an error at its end is news. */
    bool replayWatched_ = false;
    /** @brief The same for the viewer of a live game. */
    bool liveWatched_ = false;
    std::string message_;
};

} // namespace ppokit::studio
