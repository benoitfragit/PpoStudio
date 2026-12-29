// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file tests/viewer_options_tests.cpp
 * @brief The command line of ppokit-viewer and its switch between replays, without a window:
 *        one replay as before, several with their labels and the one shown first, the faults
 *        named; the frame of another replay at the same episode and step, and a player that
 *        goes on as the previous one.
 */
#include "replay_switch.hpp"
#include "viewer_metrics.hpp"
#include "window_fit.hpp"
#include "viewer_options.hpp"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace ppokit;
using Arguments = std::vector<std::string>;

int failures = 0;

void Check(bool condition, std::string const& description)
{
    if (!condition)
    {
        std::cerr << "FAILED: " << description << '\n';
        ++failures;
    }
}

/** @brief The message of the error these arguments give; empty when they are accepted. */
std::string ErrorOf(Arguments const& arguments)
{
    try
    {
        (void)viewer::ParseViewerOptions(arguments);
    }
    catch (std::invalid_argument const& error)
    {
        return error.what();
    }
    return {};
}

bool Has(std::string const& text, char const* part)
{
    return text.find(part) != std::string::npos;
}

/** @brief Frames of a replay: `lengths[e]` steps (0, 1, ...) for each episode e. */
std::vector<view::ReplayFrame> Frames(std::vector<std::uint32_t> const& lengths)
{
    std::vector<view::ReplayFrame> frames;
    for (std::uint32_t episode = 0; episode < lengths.size(); ++episode)
    {
        for (std::uint32_t step = 0; step < lengths[episode]; ++step)
        {
            view::ReplayFrame frame;
            frame.episode = episode;
            frame.step = step;
            frames.push_back(frame);
        }
    }
    return frames;
}

void ReadsLiveAndSingleReplay()
{
    viewer::ViewerOptions const live = viewer::ParseViewerOptions(
        {"--view", "view.so", "--view-name", "dots", "--port", "47010", "--config", "{\"a\":1}", "--control", "9/s"});
    Check(live.library == "view.so" && live.viewName == "dots" && live.port == 47010 && live.config == "{\"a\":1}"
            && live.controlEndpoint == "9/s" && live.replays.empty() && !live.shift,
        "a live viewer reads its view, its port, its configuration and its control channel");
    viewer::ViewerOptions const defaults = viewer::ParseViewerOptions({"--view", "view.so"});
    Check(defaults.port == viewer::DefaultViewerPort && defaults.config == "{}"
            && defaults.replayRate == viewer::DefaultReplayRate && defaults.replayStart == 0 && defaults.xray.empty(),
        "the defaults are those of before: port 47000, an empty configuration, 10 steps per second");

    viewer::ViewerOptions const one = viewer::ParseViewerOptions(
        {"--view", "view.so", "--replay", "runs/evaluation_smoke.ppkr", "--replay-rate", "25", "--xray", "x.ppkx"});
    Check(one.replays.size() == 1 && one.replays[0].file == "runs/evaluation_smoke.ppkr" && one.replayRate == 25.0
            && one.xray == "x.ppkx" && one.replayStart == 0 && !one.shift,
        "one --replay is read as before, with its rate and its X-ray file");
    Check(one.replays[0].label == "evaluation_smoke", "a replay without label is named after its file");
    Check(viewer::ReplayStatusName(one, 0) == "replay", "the status line of a single replay starts as before");
    Check(viewer::ParseViewerOptions({"--view", "view.so", "--replay"}).replays.empty(),
        "a last option without value is ignored, as before");
}

void ReadsSeveralReplays()
{
    viewer::ViewerOptions const several = viewer::ParseViewerOptions({"--view", "view.so", "--replay", "t/00000000.ppkr",
        "--replay-label", "update 0", "--replay", "t/00000010.ppkr", "--replay", "t/00000100.ppkr", "--replay-label",
        "update 100", "--replay-start", "2"});
    Check(several.replays.size() == 3 && several.replays[0].label == "update 0" && several.replays[1].label == "00000010"
            && several.replays[2].label == "update 100" && several.replays[2].file == "t/00000100.ppkr",
        "each --replay is kept in order; --replay-label names the one before it");
    Check(several.replayStart == 2, "--replay-start chooses the replay shown first");
    Check(viewer::ReplayStatusName(several, 0) == "replay 1/3  update 0"
            && viewer::ReplayStatusName(several, 2) == "replay 3/3  update 100",
        "among several, the status line says which replay is shown: " + viewer::ReplayStatusName(several, 2));

    Check(Has(ErrorOf({"--replay", "a.ppkr"}), "--view LIBRARY is required"), "the view is required");
    Check(Has(ErrorOf({"--view", "v", "--speed", "2"}), "unknown option '--speed'"), "an unknown option is named");
    Check(Has(ErrorOf({"--view", "v", "--replay-label", "update 0", "--replay", "a.ppkr"}),
              "--replay-label 'update 0' must follow the --replay it names"),
        "a label before any replay is refused");
    Check(Has(ErrorOf({"--view", "v", "--replay", "a.ppkr", "--replay-label", "A", "--replay-label", "B"}),
              "already has the label 'A'"),
        "two labels for one replay are refused");
    Check(Has(ErrorOf({"--view", "v", "--replay", "a.ppkr", "--replay", "b.ppkr", "--replay-start", "2"}),
              "--replay-start 2: 2 replay(s) given, the first is 0"),
        "a start beyond the replays is refused");
    Check(Has(ErrorOf({"--view", "v", "--replay-start", "1"}), "0 replay(s) given"),
        "a start without replay is refused");
}

void StartsAtTheRequestedEpisode()
{
    auto options = viewer::ParseViewerOptions({"--view", "v", "--replay", "a.ppkr", "--replay", "b.ppkr",
        "--replay-start", "1", "--replay-episode", "2"});
    viewer::Playback playback;
    playback.replays = {Frames({1, 1, 1}), Frames({3, 0, 4})};
    viewer::StartPlayback(playback, options);
    auto const& first = playback.Frames()[playback.player->Index()];
    Check(playback.current == 1 && first.episode == 2 && first.step == 0 && !playback.player->Paused(),
        "the requested episode starts playing at its first frame in the selected replay");
    options.replayEpisode = 1;
    std::string reason;
    try
    {
        viewer::StartPlayback(playback, options);
    }
    catch (std::runtime_error const& error)
    {
        reason = error.what();
    }
    Check(Has(reason, "b.ppkr") && Has(reason, "--replay-episode 1"),
        "an absent episode names the file and index instead of showing a neighbouring episode");
    Check(Has(ErrorOf({"--view", "v", "--replay-episode", "0"}), "requires --replay"),
        "even episode zero needs a replay");
    Check(Has(ErrorOf({"--view", "v", "--replay", "a.ppkr", "--replay-episode"}), "--replay-episode"),
        "a missing episode index is refused");
    Check(Has(ErrorOf({"--view", "v", "--replay", "a.ppkr", "--replay-episode", "4294967296"}), "--replay-episode"),
        "an episode number too large for a replay frame is refused");
}

void ReadsAPlace()
{
    Check(!viewer::ParseViewerOptions({"--view", "v"}).place, "without --place, the viewer has a window of its own");
    viewer::ViewerOptions const placed = viewer::ParseViewerOptions({"--view", "v", "--place", "-1366,40,560,365"});
    Check(placed.place && placed.place->x == -1366 && placed.place->y == 40 && placed.place->width == 560
            && placed.place->height == 365,
        "--place gives the corner, which may be on a screen to the left, and the size");
    for (char const* wrong : {"", "1,2,3", "1,2,3,4,5", "1,2,3,x", "1;2;3;4", "1,2,3,4 "})
    {
        Check(Has(ErrorOf({"--view", "v", "--place", wrong}), "expected X,Y,WIDTH,HEIGHT"),
            std::string("a wrong place is refused: '") + wrong + "'");
    }
    Check(Has(ErrorOf({"--view", "v", "--place", "0,0,0,365"}), "WIDTH and HEIGHT go from 1"), "an empty place is refused");
}

void ShiftArguments()
{
    Arguments const flags{"--shift-project", "my pong", "--shift-policy", "latest/policy.ppokit",
        "--coordinate", "0", "--delta", "1e-1", "--lower", "-1", "--upper", "1"};
    Arguments const replay{"--view", "pong", "--replay", "episode.ppkr"};
    auto withReplay = [&](Arguments args) {
        args.insert(args.end(), replay.begin(), replay.end());
        return args;
    };
    Arguments valid = withReplay(flags);
    auto const options = viewer::ParseViewerOptions(valid);
    Check(options.shift && options.shift->project == "my pong" && options.shift->policy == "latest/policy.ppokit"
            && options.shift->coordinate == 0 && options.shift->delta == 0.1F && options.shift->lower == -1.F
            && options.shift->upper == 1.F && options.xray.empty(),
        "one replay accepts a complete shift, even before --view, with automatic X-ray discovery");
    valid.insert(valid.end(), {"--xray", "record.xray"});
    Check(viewer::ParseViewerOptions(valid).xray == "record.xray", "a shift accepts an explicit X-ray");
    Arguments live = flags;
    live.insert(live.end(), {"--view", "pong"});
    Check(Has(ErrorOf(live), "--replay"), "a live run cannot be shifted");
    Arguments multiple = valid;
    multiple.insert(multiple.end(), {"--replay", "another.ppkr"});
    Check(Has(ErrorOf(multiple), "--replay"), "a shift must name exactly one replay");

    for (std::size_t i = 0; i < flags.size(); i += 2)
    {
        auto const& name = flags[i];
        Arguments partial = flags;
        partial.erase(partial.begin() + i, partial.begin() + i + 2);
        Check(Has(ErrorOf(withReplay(partial)), name.c_str()), "missing shift option " + name);
        Arguments duplicate = valid;
        duplicate.insert(duplicate.end(), {name, flags[i + 1]});
        Check(Has(ErrorOf(duplicate), name.c_str()), "duplicate shift option " + name);
        Arguments dangling = replay;
        dangling.push_back(name);
        Check(Has(ErrorOf(dangling), name.c_str()), "trailing shift option " + name);
    }
    auto invalid = [&](std::size_t index, std::string const& value) {
        Arguments args = flags;
        args[index] = value;
        Check(Has(ErrorOf(withReplay(args)), flags[index - 1].c_str()),
            "invalid " + flags[index - 1] + " value '" + value + "'");
    };
    invalid(1, "");
    invalid(3, "--coordinate");
    for (auto value : {"-1", "1.5", "1x", "18446744073709551616"}) invalid(5, value);
    for (auto value : {"-1", "0", "nan", "inf", "1e99", "1e-99", " 1", "1x"}) invalid(7, value);
    invalid(9, "nan");
    invalid(9, "1");
    invalid(11, "-2");
    invalid(11, "inf");
    Check(Has(viewer::ViewerUsage(), "--shift-project DIR --shift-policy FILE --coordinate J --delta D --lower L --upper U"),
        "usage groups all shift options");
}

/** @brief A new window is never larger than the work area of the monitor, title bar included. */
void WindowsFitTheScreen()
{
    auto const is = [](viewer::DesktopArea const& area, int x, int y, int width, int height) {
        return area.x == x && area.y == y && area.width == width && area.height == height;
    };
    viewer::WindowFrame const frame{8, 31, 8, 8};
    Check(is(viewer::FitWindow(1500, 920, {0, 0, 1920, 1040}, frame), 210, 71, 1500, 920), "a window with room keeps its size, centred");
    Check(is(viewer::FitWindow(1500, 920, {0, 0, 1366, 728}, frame), 8, 31, 1350, 689), "a small screen is filled, never exceeded");
    Check(is(viewer::FitWindow(2250, 1380, {0, 0, 1366, 768}, {}), 0, 0, 1366, 768), "so it is at 150 %");
    Check(is(viewer::FitWindow(1500, 920, {60, 27, 2500, 1400}, {}), 560, 267, 1500, 920), "a panel on the left or at the top is left free");
    Check(is(viewer::FitWindow(1500, 920, {}, frame), 0, 0, 1500, 920), "an unknown screen changes nothing");
}

/** @brief Keep the same logical canvas and drag distances across changes of monitor. */
void ViewerDpiTransitions()
{
    Check(viewer::NeedsMaximize(1920, 1080, 1920, 1080), "leave room for decorations on a 1080p monitor");
    Check(viewer::NeedsMaximize(1920, 1080, 2560, 1080), "height alone can fill a monitor");
    Check(viewer::NeedsMaximize(1920, 1080, 1600, 1200), "width alone can exceed a monitor");
    Check(!viewer::NeedsMaximize(1920, 1080, 3840, 2160), "keep the requested window on a 4K monitor");
    Check(!viewer::NeedsMaximize(1920, 1080, 0, 0), "ignore unavailable monitor geometry");
    viewer::ViewerMetrics metrics;
    auto const originalSize = [&] { return metrics.width == 1280.F && metrics.height == 720.F; };
    Check(originalSize() && metrics.scaleX == 1.F && metrics.scaleY == 1.F, "default viewer canvas at 100%");
    metrics.Update(1280, 720, 1.F, 1.F);
    Check(metrics.DragX(-8.F) == -8.F && metrics.DragY(6.F) == 6.F, "100% preserves signed drags");

    metrics.Update(1920, 1080, 1.5F, 1.5F);
    Check(originalSize() && metrics.DragX(-12.F) == 0.F && metrics.DragY(9.F) == 0.F,
        "moving to 150% suppresses the coordinate jump");
    metrics.Update(1920, 1080, 1.5F, 1.5F);
    Check(metrics.DragX(-12.F) == -8.F && metrics.DragY(9.F) == 6.F, "150% resumes logical dragging");
    metrics.Update(1919, 1081, 1.5F, 1.5F);
    Check(std::abs(metrics.width * 1.5F - 1919.F) < 0.001F && std::abs(metrics.height * 1.5F - 1081.F) < 0.001F,
        "odd pixel dimensions retain fractional logical extents");
    metrics.Update(1280, 720, 1.F, 1.F);
    Check(originalSize() && metrics.DragX(8.F) == 0.F && metrics.DragY(-6.F) == 0.F,
        "returning to 100% discards the transition delta");
    metrics.Update(1280, 720, 1.F, 1.F);
    Check(metrics.DragX(8.F) == 8.F && metrics.DragY(-6.F) == -6.F, "returning to 100% restores input");
}

void ViewerDpiFallbacks()
{
    viewer::ViewerMetrics metrics;
    metrics.Update(1500, 1000, 1.5F, 1.25F);
    metrics.Update(1500, 1000, 1.5F, 1.25F);
    Check(metrics.width == 1000.F && metrics.height == 800.F
            && metrics.DragX(15.F) == 10.F && metrics.DragY(-15.F) == -12.F,
        "each axis uses its own pixel scale");
    for (float invalid : {0.F, -1.F, std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()})
    {
        metrics.Update(1500, 1000, invalid, 2.F);
        Check(metrics.scaleX == 1.5F && metrics.scaleY == 1.25F, "invalid horizontal DPI retains both scales");
        metrics.Update(1500, 1000, 2.F, invalid);
        Check(metrics.scaleX == 1.5F && metrics.scaleY == 1.25F, "invalid vertical DPI retains both scales");
    }
    metrics.Update(0, 0, 1.5F, 1.25F);
    Check(metrics.width == 1000.F && metrics.height == 800.F, "minimizing retains the last valid canvas");
    metrics.Update(1200, 750, 1.5F, 1.25F);
    Check(metrics.width == 800.F && metrics.height == 600.F, "a restored window accepts its new size");
}

void SwitchesReplay()
{
    Check(viewer::NeighbourReplay(0, 3, 1) == 1 && viewer::NeighbourReplay(2, 3, 1) == 0
            && viewer::NeighbourReplay(0, 3, -1) == 2 && viewer::NeighbourReplay(1, 3, -1) == 0,
        "PageDown goes to the next replay and PageUp to the previous one, around the ends");
    Check(viewer::NeighbourReplay(0, 2, 1) == 1 && viewer::NeighbourReplay(0, 2, -1) == 1,
        "two replays flip with either key");
    Check(viewer::NeighbourReplay(0, 1, 1) == 0 && viewer::NeighbourReplay(0, 1, -1) == 0,
        "a single replay stays where it is");

    // Episode 0 of 5 steps, episode 1 of 3 steps: positions 0-4 and 5-7.
    std::vector<view::ReplayFrame> const frames = Frames({5, 3});
    Check(viewer::FrameFor(frames, 0, 2) == 2 && viewer::FrameFor(frames, 1, 1) == 6,
        "the same episode and step is found");
    Check(viewer::FrameFor(frames, 1, 40) == 7, "an episode that ended earlier here gives its last frame");
    Check(viewer::FrameFor(frames, 0, 40) == 4, "a step beyond the first episode stays in that episode");
    Check(viewer::FrameFor(frames, 6, 0) == 7, "an episode this replay does not have gives its last frame");
    Check(viewer::FrameFor(frames, 0, 0) == 0, "the first frame is the first frame");

    view::ReplayPlayer playing(20, 10.0);
    playing.ScaleSpeed(4.0);
    view::ReplayPlayer const next = viewer::ContinuePlayer(playing, 8, 10.0, 6);
    Check(next.Index() == 6 && next.Count() == 8 && !next.Paused() && next.Speed() == 4.0,
        "the player of the new replay starts at the frame found, playing at the same speed");
    view::ReplayPlayer paused(20, 10.0);
    paused.Step(3);
    view::ReplayPlayer const held = viewer::ContinuePlayer(paused, 8, 10.0, 2);
    Check(held.Index() == 2 && held.Paused() && held.Speed() == 1.0, "a paused playback stays paused after the switch");
}

void KeepsTheReplayWhenAnotherHasNoFrames()
{
    viewer::ViewerOptions options = viewer::ParseViewerOptions(
        {"--view", "v", "--replay", "good.ppkr", "--replay", "empty.ppkr", "--replay", "other.ppkr"});
    viewer::Playback playback;
    playback.replays = {Frames({5}), {}, {}};
    viewer::StartPlayback(playback, options);
    playback.player->Step(3);
    std::optional<view::ViewerSession> session;
    Check(!viewer::SwitchReplay(playback, 1, options, nullptr, session) && playback.current == 0
            && playback.player->Index() == 3 && playback.refused == std::size_t{1},
        "a replay without frames is refused and the one shown stays at its moment");
    Check(!viewer::SwitchReplay(playback, 0, options, nullptr, session) && playback.refused == std::size_t{1},
        "the refusal stays on screen until another replay is asked for");
    Check(!viewer::SwitchReplay(playback, -1, options, nullptr, session) && playback.refused == std::size_t{2},
        "the other direction names its own file");
    playback.replays = {{}, Frames({5}), {}, {}};
    playback.current = 1;
    Check(!viewer::SwitchReplay(playback, 1, options, nullptr, session) && playback.current == 1
            && playback.refused == std::size_t{2}, "the walk past them ends at the replay shown");
    options.replayStart = 1;
    playback.replays = {Frames({5}), {}, {}};
    std::string reason;
    try
    {
        viewer::StartPlayback(playback, options);
    }
    catch (std::runtime_error const& error)
    {
        reason = error.what();
    }
    Check(reason == "empty.ppkr has no frames to show", "starting with a replay without frames names its file: " + reason);
}

view::ReplayFrame PongFrame(std::uint32_t step, float x)
{
    view::FrameWriter writer({{"ball", 2}, {"paddle", 2}, {"score", 3}}, 1);
    float const ball[]{x, 0.3F};
    float const paddle[]{0.5F, 0.1F};
    float const score[]{1.0F, 5.0F, 0.0F};
    float const* const groups[]{ball, paddle, score};
    auto const size = writer.Write(step, 1, groups);
    view::ReplayFrame frame;
    frame.step = step;
    frame.size = static_cast<std::uint32_t>(size);
    view::PackZeroRuns(writer.Data(), size, frame.packed);
    return frame;
}

struct PongCircles final
{
    int balls = 0;
    int trails = 0;
    float ballX = 0;
    float trailX = 0;
};

PongCircles DrawPongCircles(view::ViewerSession& session)
{
    PongCircles circles;
    PpokitDraw draw{};
    draw.context = &circles;
    draw.width = 640.F;
    draw.height = 680.F;
    draw.clear = [](void*, PpokitColor) {};
    draw.line2d = [](void*, float, float, float, float, float, PpokitColor) {};
    draw.rectangle2d = [](void*, float, float, float, float, int, PpokitColor) {};
    draw.text2d = [](void*, char const*, float, float, float, PpokitColor) {};
    draw.circle2d = [](void* context, float x, float, float, int, PpokitColor color) {
        auto& got = *static_cast<PongCircles*>(context);
        if (color == 0xF2C14EFFU)
        {
            ++got.balls;
            got.ballX = x;
        }
        else if (color == 0xF2C14E50U)
        {
            ++got.trails;
            got.trailX = x;
        }
    };
    session.Render(draw);
    return circles;
}

void PongReplayViews(char const* module)
{
    auto const library = view::ViewLibrary::Open(module);
    viewer::ViewerOptions options;
    options.viewName = "pong";
    std::optional<view::ViewerSession> session(std::in_place, library, options.viewName, std::uint16_t{0}, options.config);
    viewer::Playback playback;
    playback.replays = {{PongFrame(0, 0.50F), PongFrame(1, 0.51F)},
        {PongFrame(0, 0.57F), PongFrame(1, 0.58F), PongFrame(2, 0.59F)}};
    playback.player = std::make_unique<view::ReplayPlayer>(playback.Frames().size(), options.replayRate);
    auto show = [&](std::size_t step) {
        std::vector<unsigned char> bytes;
        playback.Frames()[step].Unpack(bytes);
        session->Show(bytes.data(), bytes.size());
        return DrawPongCircles(*session);
    };

    show(0);
    playback.player->Step(1);
    playback.player->ScaleSpeed(2.0);
    auto const from = show(1);
    Check(from.balls == 1 && from.trails == 1 && session->Received() == 2, "one replay builds a real Pong trail");
    Check(!viewer::SwitchReplay(playback, 0, options, library, session) && session->Received() == 2,
        "no direction retains the current view");

    // Same score and <0.15 difference in ball x: Pong's spatial jump heuristic does not clear the old trail.
    Check(viewer::SwitchReplay(playback, 1, options, library, session) && playback.current == 1
            && playback.player->Index() == 1 && playback.player->Paused() && playback.player->Speed() == 2.0,
        "the real switch keeps the selected moment, pause state and speed");
    Check(session->Received() == 0, "the selected source has a fresh view before its first frame");
    auto const to = show(playback.player->Index());
    Check(to.balls == 1 && to.trails == 0 && to.ballX > from.ballX, "Pong draws the selected replay without foreign trail");

    playback.player->Step(1);
    auto const after = show(playback.player->Index());
    Check(after.balls == 1 && after.trails == 1 && std::abs(after.trailX - to.ballX) < 1e-4F,
        "another frame in the same replay builds its own trail");
    Check(viewer::SwitchReplay(playback, -1, options, library, session) && playback.current == 0
            && playback.player->Index() == 1,
        "returning from a later frame clamps to the shorter source");
    Check(show(playback.player->Index()).trails == 0, "returning does not resurrect a previous trail");
    playback.replays.insert(playback.replays.begin() + 1, std::vector<view::ReplayFrame>{});
    Check(viewer::SwitchReplay(playback, 1, options, library, session) && playback.current == 2
            && playback.refused == std::size_t{1},
        "a replay without frames is passed over to the one after it");
    playback.replays.resize(1);
    playback.current = 0;
    show(0);
    Check(!viewer::SwitchReplay(playback, -1, options, library, session) && session->Received() == 1,
        "a single replay ignores switching and retains its view");
}

/** @brief --help prints the usage; a number that does not read is named with its option. */
void HelpAndNumbers()
{
    Check(viewer::ParseViewerOptions({"--help"}).help && viewer::ParseViewerOptions({"--view", "v.so", "-h"}).help,
        "--help and -h ask for the usage, with or without other options");
    std::string const usage = viewer::ViewerUsage();
    Check(Has(usage, "Usage: ppokit-viewer --view LIBRARY") && Has(usage, "--replay-start INDEX")
            && Has(usage, "--replay-episode INDEX") && Has(usage, "X shows"),
        "the usage lists the forms and the keys: " + usage);
    Check(ErrorOf({"--view", "v.so", "--port", "abc"}) == "--port 'abc': expected a whole number from 1 to 65535",
        "a port that is not a number is named: " + ErrorOf({"--view", "v.so", "--port", "abc"}));
    Check(Has(ErrorOf({"--view", "v.so", "--port", "70000"}), "from 1 to 65535"), "a port out of range is refused, not wrapped");
    Check(Has(ErrorOf({"--view", "v.so", "--port", "-1"}), "--port '-1'"), "a negative port is refused");
    Check(ErrorOf({"--view", "v.so", "--replay-rate", "fast"}) == "--replay-rate 'fast': expected a number above 0",
        "a rate that is not a number is named");
    Check(Has(ErrorOf({"--view", "v.so", "--replay-rate", "0"}), "above 0"), "a rate of 0 is refused");
    Check(Has(ErrorOf({"--view", "v.so", "--replay-start", "x"}), "--replay-start 'x'"), "a start that is not a number is named");
    Check(viewer::ParseViewerOptions({"--view", "v.so", "--port", "47001", "--replay-rate", "2.5"}).replayRate == 2.5,
        "good numbers still read");
    Check(Has(ErrorOf({"--port", "47000"}), "--help"), "a missing --view points to --help");

    Check(viewer::ReplayKeysHint(false, false, 0) == "Space, arrows, Home", "one replay without X-ray: the playback keys");
    Check(viewer::ReplayKeysHint(true, true, 3) == "Space, arrows, Home, PageUp/PageDown: snapshot (wraps), X: X-ray, Tab: agent",
        "several replays of a team with an X-ray: every key: " + viewer::ReplayKeysHint(true, true, 3));
    Check(viewer::ReplayKeysHint(false, true, 1) == "Space, arrows, Home, X: X-ray", "a single agent has no Tab");
}

} // namespace

int main(int argc, char** argv)
{
    if (argc == 1)
    {
        HelpAndNumbers();
        ReadsLiveAndSingleReplay();
        KeepsTheReplayWhenAnotherHasNoFrames();
        ReadsSeveralReplays();
        StartsAtTheRequestedEpisode();
        ReadsAPlace();
        ShiftArguments();
        WindowsFitTheScreen();
        ViewerDpiTransitions();
        ViewerDpiFallbacks();
        SwitchesReplay();
    }
    else if (argc == 2)
    {
        PongReplayViews(argv[1]);
    }
    else
    {
        return EXIT_FAILURE;
    }
    if (failures != 0)
    {
        std::cerr << failures << " check(s) failed\n";
        return EXIT_FAILURE;
    }
    std::cout << "viewer options tests passed\n";
    return EXIT_SUCCESS;
}
