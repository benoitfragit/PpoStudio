// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file viewer/viewer_options.hpp
 * @brief The command line of ppokit-viewer, read without a window (the tests check it).
 * @details
 * @verbatim
 * ppokit-viewer --view LIBRARY [--view-name NAME] [--port 47000] [--config JSON] [--place X,Y,WIDTH,HEIGHT]
 * ppokit-viewer --view LIBRARY --replay FILE [--replay-episode INDEX] [--replay-rate FRAMES_PER_SECOND] [--xray FILE]
 *               [--shift-project DIR --shift-policy FILE --coordinate J --delta D --lower L --upper U]
 * ppokit-viewer --view LIBRARY --replay FILE --replay-label TEXT --replay FILE --replay-label TEXT ...
 *               [--replay-start INDEX]
 * @endverbatim
 * `--replay` may be given several times: the snapshots of a training timeline, between which
 * PageUp and PageDown switch. `--replay-label` names the replay given just before it.
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace ppokit::viewer {

/** @brief UDP port the viewer listens on when --port does not say. */
inline constexpr std::uint16_t DefaultViewerPort = 47000;
/** @brief Recorded steps shown per second at speed 1 when --replay-rate does not say. */
inline constexpr double DefaultReplayRate = 10.0;

/** @brief One replay file to play back, and how the status line names it. */
struct ReplaySource final
{
    std::string file;
    /** @brief Text of --replay-label; the name of the file without its extension when not given. */
    std::string label;
};

/** @brief A bounded change to one recorded observation, requested for a single replay. */
struct ShiftOptions final
{
    std::string project;
    std::string policy;
    std::size_t coordinate = 0;
    float delta = 0.F;
    float lower = 0.F;
    float upper = 0.F;
};

/** @brief A place on the desktop, in its pixels. */
struct WindowPlace final
{
    int x = 0;
    int y = 0;
    int width = 0;
    int height = 0;
};

/** @brief What the command line asks of the viewer. */
struct ViewerOptions final
{
    std::string library;
    std::string controlEndpoint;
    std::string viewName;
    std::uint16_t port = DefaultViewerPort;
    std::string config = "{}";
    /** @brief Replay files to play back, in the order given; empty to listen to a run. */
    std::vector<ReplaySource> replays;
    /** @brief Position in `replays` of the one shown first (--replay-start). */
    std::size_t replayStart = 0;
    /** @brief Zero-based episode to show first in that replay, when specified. */
    std::optional<std::uint32_t> replayEpisode;
    /** @brief Recorded steps shown per second at speed 1. */
    double replayRate = DefaultReplayRate;
    /** @brief X-ray file shown beside the first replay shown (--xray); empty to look for the one beside it. */
    std::string xray;
    /** @brief --place: where the picture goes on the desktop, above the other windows; absent for a usual window. */
    std::optional<WindowPlace> place;
    /** @brief --help (or -h) was given: print ViewerUsage() and stop; nothing else is read. */
    bool help = false;
    /** @brief Absent unless all six shift options are supplied. */
    std::optional<ShiftOptions> shift;
};

/** @brief The usage text of ppokit-viewer, for --help and after a mistake on the command line. */
std::string ViewerUsage();

/**
 * @brief Reads the options of the viewer.
 * @param arguments The command line without the program name: options, each followed by its value.
 * @return The options; every replay has a label.
 * @throws std::invalid_argument for an unknown option, a missing --view, a number that does
 *         not read or is out of range (named with its option: "--port 'abc': expected a whole
 *         number from 1 to 65535"), a --replay-label before any --replay or after one that
 *         already has a label, a --replay-start outside the list, or invalid shift options.
 */
ViewerOptions ParseViewerOptions(std::vector<std::string> const& arguments);

/**
 * @brief Start of the status line of a replay.
 * @param options Options of the viewer, with at least one replay.
 * @param current Position of the replay shown.
 * @return "replay" for a single replay; "replay 3/13  update 10" among several.
 */
std::string ReplayStatusName(ViewerOptions const& options, std::size_t current);

/**
 * @brief The keys of a replay, at the end of the status line.
 * @param several Several replays: PageUp and PageDown change snapshot (the last wraps to the first).
 * @param xray An X-ray file goes with the replay shown: X shows its panel.
 * @param agents Agents the X-ray records; Tab changes the agent when there are several.
 * @return "Space, arrows, Home" and the keys that apply.
 */
std::string ReplayKeysHint(bool several, bool xray, std::size_t agents);

} // namespace ppokit::viewer
