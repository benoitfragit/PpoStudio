/**
 * @file viewer/main.cpp
 * @brief ppokit-viewer: a window on the world of a run, drawn by an example's Visualiseur view.
 * @details It listens for the frames a Visualiseur observer sends in UDP and hands them to
 * its view, which draws through the viewer. It attaches and detaches at any time: start it
 * before, during or after a run. Nothing else: no rewards, no training controls (that is
 * the studio's job).
 *
 * @verbatim
 * ppokit-viewer --view LIBRARY [--view-name NAME] [--port 47000] [--config JSON]
 * ppokit-viewer --view LIBRARY --replay FILE [--replay-rate FRAMES_PER_SECOND]
 * ppokit-viewer --view LIBRARY --replay FILE --replay-label TEXT --replay FILE ... [--replay-start INDEX]
 * @endverbatim
 * With --replay it plays back a file recorded by ppokit-run eval --replay instead of
 * listening: Space pauses and resumes, Right and Left step one frame, Up and Down double and
 * halve the speed, Home starts again. With several --replay (the snapshots of a training
 * timeline, `ppokit-run timeline`), PageDown and PageUp go to the next and the previous one
 * at the same episode and step, and the status line names the one shown (its --replay-label).
 * The command line is read by viewer_options.hpp.
 */
#include "raylib_draw.hpp"
#include "replay_switch.hpp"
#include "viewer_options.hpp"
#include "xray_panel.hpp"

#include "ppokit/view/replay.hpp"
#include "ppokit/view/view_library.hpp"

#include <raylib.h>

#include "ppokit/ipc/control.hpp"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace {

using ppokit::viewer::ViewerOptions;

/** @brief The command line as the options reader takes it: without the program name. */
std::vector<std::string> ArgumentsOf(int argc, char** argv)
{
    return std::vector<std::string>(argv + std::min(argc, 1), argv + argc);
}

/** @brief The replays of a playback, the one shown and its player. */
struct Playback final
{
    /** @brief The frames of each replay of the command line, all read before the window opens. */
    std::vector<std::vector<ppokit::view::ReplayFrame>> replays;
    /** @brief Position of the replay shown. */
    std::size_t current = 0;
    std::unique_ptr<ppokit::view::ReplayPlayer> player;

    std::vector<ppokit::view::ReplayFrame> const& Frames() const noexcept { return replays[current]; }
};

/** @brief Reads every replay of the command line; no player when it names none. */
Playback OpenPlayback(ViewerOptions const& options)
{
    Playback playback;
    for (ppokit::viewer::ReplaySource const& source : options.replays)
    {
        playback.replays.push_back(ppokit::view::ReadReplay(source.file));
    }
    if (!playback.replays.empty())
    {
        playback.current = options.replayStart;
        playback.player = std::make_unique<ppokit::view::ReplayPlayer>(playback.Frames().size(), options.replayRate);
    }
    return playback;
}

/**
 * @brief PageDown and PageUp: goes to the next or the previous replay, at the episode and
 *        step shown.
 * @return True when the replay shown changed.
 */
bool ReadSwitchKeys(Playback& playback, double replayRate)
{
    int const direction = (IsKeyPressed(KEY_PAGE_DOWN) ? 1 : 0) - (IsKeyPressed(KEY_PAGE_UP) ? 1 : 0);
    if (direction == 0 || playback.replays.size() < 2)
    {
        return false;
    }
    ppokit::view::ReplayFrame const& shown = playback.Frames()[playback.player->Index()];
    std::uint32_t const episode = shown.episode;
    std::uint32_t const step = shown.step;
    playback.current = ppokit::viewer::NeighbourReplay(playback.current, playback.replays.size(), direction);
    std::size_t const frame = ppokit::viewer::FrameFor(playback.Frames(), episode, step);
    *playback.player = ppokit::viewer::ContinuePlayer(*playback.player, playback.Frames().size(), replayRate, frame);
    return true;
}

/** @brief The mouse since the previous frame, for the view's camera. */
PpokitViewInput ReadInput() noexcept
{
    PpokitViewInput input{};
    Vector2 const mouse = GetMousePosition();
    input.mouseX = mouse.x;
    input.mouseY = mouse.y;
    input.wheel = GetMouseWheelMove();
    if (IsMouseButtonDown(MOUSE_BUTTON_LEFT))
    {
        Vector2 const delta = GetMouseDelta();
        input.dragX = delta.x;
        input.dragY = delta.y;
        input.buttons |= 1U;
    }
    if (IsMouseButtonDown(MOUSE_BUTTON_RIGHT))
    {
        input.buttons |= 2U;
    }
    return input;
}

/** @brief One line at the bottom: the port, and whether frames arrive. */
void DrawStatus(ppokit::view::ViewerSession const& session)
{
    char text[160];
    double const age = session.SecondsSinceLast();
    if (age < 0.0)
    {
        std::snprintf(text, sizeof(text), "waiting for frames on UDP port %u", static_cast<unsigned>(session.Port()));
    }
    else if (age < 1.0)
    {
        std::snprintf(text, sizeof(text), "live on port %u  |  %llu frames", static_cast<unsigned>(session.Port()),
            static_cast<unsigned long long>(session.Received()));
    }
    else
    {
        std::snprintf(text, sizeof(text), "port %u  |  no frame for %.0f s (run paused or ended)",
            static_cast<unsigned>(session.Port()), age);
    }
    DrawText(text, 10, GetScreenHeight() - 24, 16, Color{200, 200, 200, 255});
}

/** @brief Applies the playback keys pressed since the previous frame. */
void ReadReplayKeys(ppokit::view::ReplayPlayer& player) noexcept
{
    constexpr double SpeedStep = 2.0;
    if (IsKeyPressed(KEY_SPACE))
    {
        player.TogglePause();
    }
    if (IsKeyPressed(KEY_RIGHT) || IsKeyPressedRepeat(KEY_RIGHT))
    {
        player.Step(1);
    }
    if (IsKeyPressed(KEY_LEFT) || IsKeyPressedRepeat(KEY_LEFT))
    {
        player.Step(-1);
    }
    if (IsKeyPressed(KEY_UP))
    {
        player.ScaleSpeed(SpeedStep);
    }
    if (IsKeyPressed(KEY_DOWN))
    {
        player.ScaleSpeed(1.0 / SpeedStep);
    }
    if (IsKeyPressed(KEY_HOME))
    {
        player.Restart();
    }
}

/**
 * @brief One line at the bottom: where the playback is, and its keys.
 * @param name Start of the line: "replay", or the replay shown among several (ReplayStatusName).
 * @param several True with more than one replay: PageUp and PageDown are then among the keys.
 */
void DrawReplayStatus(ppokit::view::ReplayPlayer const& player, ppokit::view::ReplayFrame const& frame,
    std::string const& name, std::string const& keys)
{
    char text[400];
    std::snprintf(text, sizeof(text), "%s  |  episode %u step %u  |  frame %zu/%zu  |  %s x%.3g  |  %s",
        name.c_str(), static_cast<unsigned>(frame.episode + 1), static_cast<unsigned>(frame.step), player.Index() + 1,
        player.Count(), player.Paused() ? "paused" : (player.AtEnd() ? "ended" : "playing"), player.Speed(),
        keys.c_str());
    DrawText(text, 10, GetScreenHeight() - 24, 16, Color{200, 200, 200, 255});
}

/** @brief Shows the X-ray beside the replay switched to, when it has one; says why on the console otherwise. */
void SwitchXray(ppokit::viewer::XrayOverlay& xray, std::string const& replay)
{
    try
    {
        xray.Switch(replay);
    }
    catch (std::exception const& error)
    {
        std::cerr << "ppokit-viewer: no X-ray for " << replay << ": " << error.what() << '\n';
    }
}

} // namespace

int main(int argc, char** argv)
{
    try
    {
        ViewerOptions const options = ppokit::viewer::ParseViewerOptions(ArgumentsOf(argc, argv));
        if (options.help)
        {
            std::cout << ppokit::viewer::ViewerUsage();
            return 0;
        }
        std::unique_ptr<ppokit::ipc::Worker> control;
        if (!options.controlEndpoint.empty()) control = std::make_unique<ppokit::ipc::Worker>(options.controlEndpoint, false);
        auto const library = ppokit::view::ViewLibrary::Open(options.library);
        SetConfigFlags(FLAG_WINDOW_RESIZABLE | FLAG_MSAA_4X_HINT);
        InitWindow(1280, 720, "PPOKit viewer");
        SetTargetFPS(60);
        {
            // The replays are read before the window opens; a playback listens on no fixed port.
            Playback playback = OpenPlayback(options);
            std::vector<unsigned char> replayBytes;
            bool const replaying = playback.player != nullptr;
            std::string const firstReplay = replaying ? options.replays[playback.current].file : std::string();
            // X shows the panel, Tab changes the agent; nothing without a file beside the replay.
            ppokit::viewer::XrayOverlay xray(options.xray, firstReplay);
            std::uint16_t const port = replaying ? std::uint16_t{0} : options.port;
            ppokit::view::ViewerSession session(library, options.viewName, port, options.config);
            SetWindowTitle((std::string("PPOKit viewer - ") + session.ViewName()).c_str());
            ppokit::viewer::RaylibDrawing drawing;
            // The frame the view was given last; none yet.
            std::optional<std::size_t> shown;
            while (!WindowShouldClose() && (!control || control->Continue()))
            {
                if (replaying)
                {
                    ReadReplayKeys(*playback.player);
                    if (ReadSwitchKeys(playback, options.replayRate))
                    {
                        shown.reset();
                        SwitchXray(xray, options.replays[playback.current].file);
                    }
                    xray.ReadKeys();
                    playback.player->Advance(GetFrameTime());
                    if (shown != playback.player->Index())
                    {
                        shown = playback.player->Index();
                        playback.Frames()[*shown].Unpack(replayBytes);
                        session.Show(replayBytes.data(), replayBytes.size());
                    }
                }
                else
                {
                    session.Poll();
                }
                session.Input(ReadInput());
                BeginDrawing();
                PpokitDraw const draw =
                    drawing.Table(static_cast<float>(GetScreenWidth()), static_cast<float>(GetScreenHeight()));
                session.Render(draw);
                if (replaying)
                {
                    ppokit::view::ReplayFrame const& frame = playback.Frames()[*shown];
                    DrawReplayStatus(*playback.player, frame, ppokit::viewer::ReplayStatusName(options, playback.current),
                        ppokit::viewer::ReplayKeysHint(playback.replays.size() > 1, xray.Loaded(), xray.Agents()));
                    xray.Draw(frame.episode, frame.step);
                }
                else
                {
                    DrawStatus(session);
                }
                EndDrawing();
            }
        }
        CloseWindow();
        if (control) control->Finish();
        return 0;
    }
    catch (std::exception const& error)
    {
        std::cerr << "ppokit-viewer: " << error.what() << '\n';
        return 1;
    }
}
