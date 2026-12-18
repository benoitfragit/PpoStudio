/**
 * @file tests/viewer_options_tests.cpp
 * @brief The command line of ppokit-viewer and its switch between replays, without a window:
 *        one replay as before, several with their labels and the one shown first, the faults
 *        named; the frame of another replay at the same episode and step, and a player that
 *        goes on as the previous one.
 */
#include "replay_switch.hpp"
#include "viewer_options.hpp"

#include <cstdlib>
#include <iostream>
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
            && live.controlEndpoint == "9/s" && live.replays.empty(),
        "a live viewer reads its view, its port, its configuration and its control channel");
    viewer::ViewerOptions const defaults = viewer::ParseViewerOptions({"--view", "view.so"});
    Check(defaults.port == viewer::DefaultViewerPort && defaults.config == "{}"
            && defaults.replayRate == viewer::DefaultReplayRate && defaults.replayStart == 0 && defaults.xray.empty(),
        "the defaults are those of before: port 47000, an empty configuration, 10 steps per second");

    viewer::ViewerOptions const one = viewer::ParseViewerOptions(
        {"--view", "view.so", "--replay", "runs/evaluation_smoke.ppkr", "--replay-rate", "25", "--xray", "x.ppkx"});
    Check(one.replays.size() == 1 && one.replays[0].file == "runs/evaluation_smoke.ppkr" && one.replayRate == 25.0
            && one.xray == "x.ppkx" && one.replayStart == 0,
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

/** @brief --help prints the usage; a number that does not read is named with its option. */
void HelpAndNumbers()
{
    Check(viewer::ParseViewerOptions({"--help"}).help && viewer::ParseViewerOptions({"--view", "v.so", "-h"}).help,
        "--help and -h ask for the usage, with or without other options");
    std::string const usage = viewer::ViewerUsage();
    Check(Has(usage, "Usage: ppokit-viewer --view LIBRARY") && Has(usage, "--replay-start INDEX") && Has(usage, "X shows"),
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

int main()
{
    HelpAndNumbers();
    ReadsLiveAndSingleReplay();
    ReadsSeveralReplays();
    SwitchesReplay();
    if (failures != 0)
    {
        std::cerr << failures << " check(s) failed\n";
        return EXIT_FAILURE;
    }
    std::cout << "viewer options tests passed\n";
    return EXIT_SUCCESS;
}
