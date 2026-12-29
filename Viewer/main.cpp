// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file viewer/main.cpp
 * @brief ppokit-viewer: a window on the world of a run, drawn by an example's Visualiseur view.
 * @details It listens for the frames a Visualiseur observer sends in UDP and hands them to
 * its view, which draws through the viewer. It attaches and detaches at any time: start it
 * before, during or after a run. Nothing else: no rewards, no training controls (that is
 * the studio's job).
 *
 * @verbatim
 * ppokit-viewer --view LIBRARY [--view-name NAME] [--port 47000] [--config JSON] [--place X,Y,WIDTH,HEIGHT]
 * ppokit-viewer --view LIBRARY --replay FILE [--replay-episode INDEX] [--replay-rate FRAMES_PER_SECOND]
 * ppokit-viewer --view LIBRARY --replay FILE --replay-label TEXT --replay FILE ... [--replay-start INDEX]
 * @endverbatim
 * With --replay it plays back a file recorded by ppokit-run eval --replay instead of
 * listening: Space pauses and resumes, Right and Left step one frame, Up and Down double and
 * halve the speed, Home starts again. With several --replay (the snapshots of a training
 * timeline, `ppokit-run timeline`), PageDown and PageUp go to the next and the previous one
 * at the same episode and step, and the status line names the one shown (its --replay-label).
 * The command line is read by viewer_options.hpp.
 */
#include "desktop_window.hpp"
#include "raylib_draw.hpp"
#include "replay_switch.hpp"
#include "viewer_options.hpp"
#include "xray_panel.hpp"
#include "shift_controller.hpp"
#include "viewer_metrics.hpp"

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
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using ppokit::viewer::Playback;
using ppokit::viewer::ViewerMetrics;
using ppokit::viewer::ViewerOptions;

/** @brief Outlive all view resources, including when opening a replay throws. */
class ViewerWindow final
{
public:
    /** @param place Where the window goes (--place), above the others; a usual window without it. */
    explicit ViewerWindow(std::optional<ppokit::viewer::WindowPlace> const& place)
    {
        unsigned int flags = FLAG_WINDOW_RESIZABLE | FLAG_MSAA_4X_HINT;
#if defined(_WIN32)
        flags |= FLAG_WINDOW_HIGHDPI;
#endif
        if (place) flags |= FLAG_WINDOW_HIDDEN | FLAG_WINDOW_TOPMOST;
        SetConfigFlags(flags);
        InitWindow(1280, 720, "PPOStudio viewer");
        SetTargetFPS(60);
        if (place)
        {
            ppokit::viewer::PlaceWindow({place->x, place->y, place->width, place->height});
            // The keyboard stays with the window it is placed over. Set before InitWindow, raylib would take it at the show.
            SetWindowState(FLAG_WINDOW_UNFOCUSED);
            ClearWindowState(FLAG_WINDOW_HIDDEN);
            return;
        }
#if defined(_WIN32)
        int const monitor = GetCurrentMonitor();
        if (ppokit::viewer::NeedsMaximize(GetRenderWidth(), GetRenderHeight(),
                GetMonitorWidth(monitor), GetMonitorHeight(monitor)))
        {
            MaximizeWindow();
        }
#endif
    }

    ViewerMetrics const& Metrics() noexcept
    {
#if defined(_WIN32)
        // GLFW reports physical framebuffer sizes even when GetScreenWidth changes
        // units after a resize. raylib already scales the drawing matrix.
        Vector2 const scale = GetWindowScaleDPI();
        metrics_.Update(GetRenderWidth(), GetRenderHeight(), scale.x, scale.y);
        // GetMousePosition uses this scale, but GetMouseDelta returns raw pixels.
        SetMouseScale(1.F / metrics_.scaleX, 1.F / metrics_.scaleY);
#else
        metrics_.Update(GetScreenWidth(), GetScreenHeight(), 1.F, 1.F);
#endif
        return metrics_;
    }

    ~ViewerWindow() { CloseWindow(); }
    ViewerWindow(ViewerWindow const&) = delete;
    ViewerWindow& operator=(ViewerWindow const&) = delete;

private:
    ViewerMetrics metrics_;
};

/** @brief The command line as the options reader takes it: without the program name. */
std::vector<std::string> ArgumentsOf(int argc, char** argv)
{
    return std::vector<std::string>(argv + std::min(argc, 1), argv + argc);
}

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
        ppokit::viewer::StartPlayback(playback, options);
    }
    return playback;
}

/** @brief The mouse since the previous frame, for the view's camera. */
PpokitViewInput ReadInput(ViewerMetrics const& metrics) noexcept
{
    PpokitViewInput input{};
    Vector2 const mouse = GetMousePosition();
    input.mouseX = mouse.x;
    input.mouseY = mouse.y;
    input.wheel = GetMouseWheelMove();
    if (IsMouseButtonDown(MOUSE_BUTTON_LEFT))
    {
        Vector2 const delta = GetMouseDelta();
        input.dragX = metrics.DragX(delta.x);
        input.dragY = metrics.DragY(delta.y);
        input.buttons |= 1U;
    }
    if (IsMouseButtonDown(MOUSE_BUTTON_RIGHT))
    {
        input.buttons |= 2U;
    }
    return input;
}

/** @brief One line at the bottom: the port, and whether frames arrive. */
void DrawStatus(int height, ppokit::view::ViewerSession const& session)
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
    DrawText(text, 10, height - 24, 16, Color{200, 200, 200, 255});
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
 * @param keys Hints for the available controls.
 */
void DrawReplayStatus(int height, ppokit::view::ReplayPlayer const& player, ppokit::view::ReplayFrame const& frame,
    std::string const& name, std::string const& keys)
{
    char text[400];
    std::snprintf(text, sizeof(text), "%s  |  episode %u step %u  |  frame %zu/%zu  |  %s x%.3g  |  %s",
        name.c_str(), static_cast<unsigned>(frame.episode + 1), static_cast<unsigned>(frame.step), player.Index() + 1,
        player.Count(), player.Paused() ? "paused" : (player.AtEnd() ? "ended" : "playing"), player.Speed(),
        keys.c_str());
    DrawText(text, 10, height - 24, 16, Color{200, 200, 200, 255});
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
        if (argc == 2 && std::string(argv[1]) == "--version")
        {
            std::cout << "ppokit-viewer " PPOSTUDIO_VERSION "\n";
            return 0;
        }
        ViewerOptions const options = ppokit::viewer::ParseViewerOptions(ArgumentsOf(argc, argv));
        if (options.help)
        {
            std::cout << ppokit::viewer::ViewerUsage();
            return 0;
        }
        std::unique_ptr<ppokit::ipc::Worker> control;
        if (!options.controlEndpoint.empty()) control = std::make_unique<ppokit::ipc::Worker>(options.controlEndpoint, false);
        auto const library = ppokit::view::ViewLibrary::Open(options.library);
        {
            ViewerWindow window(options.place);
            // A playback listens on no fixed port.
            Playback playback = OpenPlayback(options);
            std::vector<unsigned char> replayBytes;
            bool const replaying = playback.player != nullptr;
            std::string const firstReplay = replaying ? options.replays[playback.current].file : std::string();
            // X shows the panel, Tab changes the agent; nothing without a file beside the replay.
            auto const initialXray = options.shift && options.xray.empty()
                ? ppokit::view::XrayPathFor(firstReplay).string() : options.xray;
            ppokit::viewer::XrayOverlay xray(initialXray, firstReplay);
            std::optional<ppokit::viewer::ShiftController> shift;
            if (options.shift)
            {
                if (!xray.Loaded()) throw std::invalid_argument("input shift requires a recorded X-ray");
                ppokit::viewer::ValidateShiftReplay(xray.Recording(), playback.Frames(), *options.shift);
                shift.emplace(*options.shift);
                playback.player->Step(0);
            }
            std::uint16_t const port = replaying ? std::uint16_t{0} : options.port;
            std::optional<ppokit::view::ViewerSession> session(std::in_place, library, options.viewName, port, options.config);
            SetWindowTitle((std::string("PPOStudio viewer - ") + session->ViewName()).c_str());
            ppokit::viewer::RaylibDrawing drawing;
            // The frame the view was given last; none yet.
            std::optional<std::size_t> shown;
            while (!WindowShouldClose() && (!control || control->Continue()))
            {
                if (replaying)
                {
                    ReadReplayKeys(*playback.player);
                    int const direction = (IsKeyPressed(KEY_PAGE_DOWN) ? 1 : 0) - (IsKeyPressed(KEY_PAGE_UP) ? 1 : 0);
                    if (ppokit::viewer::SwitchReplay(playback, direction, options, library, session))
                    {
                        shown.reset();
                        SwitchXray(xray, options.replays[playback.current].file);
                    }
                    else if (direction != 0 && playback.refused)
                    {
                        std::cerr << "ppokit-viewer: " << ppokit::viewer::NoFramesReason(options, *playback.refused) << '\n';
                    }
                    xray.ReadKeys();
                    // Loading the replay may itself take longer than the requested episode.
                    if (shown || !options.replayEpisode) playback.player->Advance(GetFrameTime());
                    if (shown != playback.player->Index())
                    {
                        shown = playback.player->Index();
                        playback.Frames()[*shown].Unpack(replayBytes);
                        session->Show(replayBytes.data(), replayBytes.size());
                    }
                }
                else
                {
                    session->Poll();
                }
                ppokit::viewer::XrayPanelSection const* comparison = nullptr;
                if (shift)
                {
                    using ppokit::viewer::ShiftKey;
                    auto key = ShiftKey::None;
                    if (IsKeyPressed(KEY_R)) key = ShiftKey::Reset;
                    else if (IsKeyPressed(KEY_F7)) key = ShiftKey::Decrease;
                    else if (IsKeyPressed(KEY_F8)) key = ShiftKey::Increase;
                    comparison = shift->Update(xray.Recording(), playback.player->Index(),
                        xray.Visible() && playback.player->Paused(), key);
                }
                ViewerMetrics const& metrics = window.Metrics();
                int const height = static_cast<int>(metrics.height);
                session->Input(ReadInput(metrics));
                BeginDrawing();
                PpokitDraw const draw = drawing.Table(metrics.width, metrics.height);
                session->Render(draw);
                if (replaying)
                {
                    ppokit::view::ReplayFrame const& frame = playback.Frames()[*shown];
                    DrawReplayStatus(height, *playback.player, frame,
                        ppokit::viewer::ReplayStatusName(options, playback.current),
                        ppokit::viewer::ReplayKeysHint(playback.replays.size() > 1, xray.Loaded(), xray.Agents()));
                    if (playback.refused)
                    {
                        std::string const reason = ppokit::viewer::NoFramesReason(options, *playback.refused);
                        DrawText(reason.c_str(), 10, height - 48, 16, Color{242, 193, 78, 255});
                    }
                    xray.Draw(metrics.width, metrics.height, frame.episode, frame.step, comparison);
                }
                else
                {
                    DrawStatus(height, *session);
                }
                EndDrawing();
            }
        }
        if (control) control->Finish();
        return 0;
    }
    catch (std::exception const& error)
    {
        std::cerr << "ppokit-viewer: " << error.what() << '\n';
        return 1;
    }
}
