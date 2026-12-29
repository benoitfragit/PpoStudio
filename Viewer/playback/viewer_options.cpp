// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file viewer/viewer_options.cpp
 * @brief The command line of ppokit-viewer (documented in the header).
 */
#include "viewer_options.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <map>
#include <stdexcept>
#include <string_view>

namespace ppokit::viewer {
namespace {

/** @brief Largest UDP port. */
constexpr unsigned long long LargestPort = 65535;
/** @brief Replay and episode indices fit in 32 bits, like ReplayFrame::episode. */
constexpr unsigned long long LargestReplayIndex = std::numeric_limits<std::uint32_t>::max();

/**
 * @brief The whole number `value` of `option`, from `lowest` to `highest`.
 * @throws std::invalid_argument naming the option when it does not read or is out of range.
 */
unsigned long long WholeNumber(std::string const& option, std::string const& value, unsigned long long lowest,
    unsigned long long highest)
{
    char* end = nullptr;
    bool const digits = !value.empty() && value.find_first_not_of("0123456789") == std::string::npos;
    unsigned long long const number = digits ? std::strtoull(value.c_str(), &end, 10) : 0;
    if (!digits || number < lowest || number > highest)
    {
        throw std::invalid_argument(option + " '" + value + "': expected a whole number from " + std::to_string(lowest)
            + " to " + std::to_string(highest));
    }
    return number;
}

/**
 * @brief The positive number `value` of `option`.
 * @throws std::invalid_argument naming the option when it does not read or is not above 0.
 */
double PositiveNumber(std::string const& option, std::string const& value)
{
    char* end = nullptr;
    double const number = value.empty() ? 0.0 : std::strtod(value.c_str(), &end);
    if (value.empty() || end != value.c_str() + value.size() || !std::isfinite(number) || number <= 0.0)
    {
        throw std::invalid_argument(option + " '" + value + "': expected a number above 0");
    }
    return number;
}

/** @brief Whether the command line asks for the usage. */
bool AsksForHelp(std::vector<std::string> const& arguments)
{
    for (std::string const& argument : arguments)
    {
        if (argument == "--help" || argument == "-h")
        {
            return true;
        }
    }
    return false;
}

constexpr std::array<std::string_view, 6> ShiftFlags{
    "--shift-project", "--shift-policy", "--coordinate", "--delta", "--lower", "--upper"};

bool IsShiftFlag(std::string_view name)
{
    return std::find(ShiftFlags.begin(), ShiftFlags.end(), name) != ShiftFlags.end();
}

/** @brief Validate the complete group before the viewer opens a library or a window. */
ShiftOptions ReadShift(std::vector<std::string> const& arguments)
{
    std::map<std::string_view, std::string_view> values;
    for (std::size_t index = 0; index < arguments.size(); index += 2)
    {
        auto const& name = arguments[index];
        if (index + 1 == arguments.size() || arguments[index + 1].empty() || arguments[index + 1].find("--") == 0)
            throw std::invalid_argument("missing value for " + name);
        if (!values.emplace(name, arguments[index + 1]).second)
            throw std::invalid_argument("duplicate option for a single replay shift: " + name);
    }
    if (!values.count("--replay"))
        throw std::invalid_argument("a shift requires exactly one --replay FILE");
    for (auto const name : ShiftFlags)
    {
        if (!values.count(name)) throw std::invalid_argument("a shift requires " + std::string(name));
    }
    auto const number = [&](char const* name, auto& result) {
        auto const text = values.at(name);
        auto const end = text.data() + text.size();
        auto const parsed = std::from_chars(text.data(), end, result);
        if (parsed.ec != std::errc{} || parsed.ptr != end || !std::isfinite(result))
            throw std::invalid_argument(std::string("invalid shift value for ") + name);
    };
    ShiftOptions shift;
    shift.project = values.at("--shift-project");
    shift.policy = values.at("--shift-policy");
    number("--coordinate", shift.coordinate);
    number("--delta", shift.delta);
    number("--lower", shift.lower);
    number("--upper", shift.upper);
    if (shift.delta <= 0.F) throw std::invalid_argument("--delta must be positive");
    if (shift.lower >= shift.upper) throw std::invalid_argument("--lower must be less than --upper");
    return shift;
}

/** @brief Reads "X,Y,WIDTH,HEIGHT". */
WindowPlace ReadPlace(std::string const& value)
{
    std::array<int, 4> numbers{};
    char const* at = value.data();
    char const* const end = value.data() + value.size();
    for (std::size_t index = 0; index < numbers.size(); ++index)
    {
        auto const parsed = std::from_chars(at, end, numbers[index]);
        bool const last = index + 1 == numbers.size();
        if (parsed.ec != std::errc{} || (last ? parsed.ptr != end : parsed.ptr == end || *parsed.ptr != ','))
        {
            throw std::invalid_argument("--place '" + value + "': expected X,Y,WIDTH,HEIGHT in whole pixels");
        }
        at = parsed.ptr + 1;
    }
    WindowPlace const place{numbers[0], numbers[1], numbers[2], numbers[3]};
    constexpr int LargestSide = 16384;
    if (place.width < 1 || place.height < 1 || place.width > LargestSide || place.height > LargestSide)
    {
        throw std::invalid_argument("--place '" + value + "': WIDTH and HEIGHT go from 1 to " + std::to_string(LargestSide));
    }
    return place;
}

/** @brief Names the replay given last, which must exist and have no label yet. */
void LabelLastReplay(ViewerOptions& options, std::string const& label)
{
    if (options.replays.empty())
    {
        throw std::invalid_argument("--replay-label '" + label + "' must follow the --replay it names");
    }
    if (!options.replays.back().label.empty())
    {
        throw std::invalid_argument("--replay-label '" + label + "': the replay " + options.replays.back().file
            + " already has the label '" + options.replays.back().label + "'");
    }
    options.replays.back().label = label;
}

/** @brief Applies one option and its value. */
void ApplyOption(ViewerOptions& options, std::string const& option, std::string const& value)
{
    if (option == "--view")
    {
        options.library = value;
    }
    else if (option == "--control")
    {
        options.controlEndpoint = value;
    }
    else if (option == "--view-name")
    {
        options.viewName = value;
    }
    else if (option == "--port")
    {
        options.port = static_cast<std::uint16_t>(WholeNumber(option, value, 1, LargestPort));
    }
    else if (option == "--config")
    {
        options.config = value;
    }
    else if (option == "--replay")
    {
        options.replays.push_back({value, {}});
    }
    else if (option == "--replay-label")
    {
        LabelLastReplay(options, value);
    }
    else if (option == "--replay-start")
    {
        options.replayStart = static_cast<std::size_t>(WholeNumber(option, value, 0, LargestReplayIndex));
    }
    else if (option == "--replay-episode")
    {
        options.replayEpisode = static_cast<std::uint32_t>(WholeNumber(option, value, 0, LargestReplayIndex));
    }
    else if (option == "--replay-rate")
    {
        options.replayRate = PositiveNumber(option, value);
    }
    else if (option == "--place")
    {
        options.place = ReadPlace(value);
    }
    else if (option == "--xray")
    {
        options.xray = value;
    }
    else
    {
        throw std::invalid_argument("unknown option '" + option + "' (ppokit-viewer --help lists them)");
    }
}

/** @brief Gives the replays without --replay-label the name of their file. */
void NameUnlabelledReplays(ViewerOptions& options)
{
    for (ReplaySource& replay : options.replays)
    {
        if (replay.label.empty())
        {
            replay.label = std::filesystem::u8path(replay.file).stem().u8string();
        }
    }
}

} // namespace

std::string ViewerUsage()
{
    return "Usage: ppokit-viewer --view LIBRARY [--view-name NAME] [--port 47000] [--config JSON] [--place X,Y,WIDTH,HEIGHT]\n"
           "       ppokit-viewer --view LIBRARY --replay FILE [--replay-episode INDEX] [--replay-rate FRAMES_PER_SECOND] [--xray FILE]\n"
           "                     [--shift-project DIR --shift-policy FILE --coordinate J --delta D --lower L --upper U]\n"
           "       ppokit-viewer --view LIBRARY --replay FILE --replay-label TEXT --replay FILE ... [--replay-start INDEX]\n"
           "\n"
           "Draws the world of a run with the view library (the visualiser of a project): live, listening\n"
           "for the frames its observer sends on --port, or playing back replays of `ppokit-run eval --replay`\n"
           "and `ppokit-run timeline`.\n"
           "--replay-episode starts at the first frame of an episode, counting from 0.\n"
           "--place gives the picture a place on the desktop, in pixels, above the other windows and\n"
           "without taking the keyboard.\n"
           "For one replay, give all six shift options together. J is a zero-based observation index,\n"
           "D a positive step, and L and U finite bounds with L < U.\n"
           "With the panel paused, F7/F8 subtract/add one step and R resets the input shift.\n"
           "Replay keys: Space pauses, Left and Right step, Up and Down change the speed, Home starts again;\n"
           "PageUp and PageDown change replay at the same step; X shows the decision X-ray, Tab its agent.\n";
}

ViewerOptions ParseViewerOptions(std::vector<std::string> const& arguments)
{
    ViewerOptions options;
    if (AsksForHelp(arguments))
    {
        options.help = true;
        return options;
    }
    for (std::size_t index = 0; index < arguments.size(); index += 2)
    {
        if (IsShiftFlag(arguments[index]))
        {
            if (!options.shift) options.shift = ReadShift(arguments);
            continue;
        }
        if (index + 1 == arguments.size())
        {
            if (arguments[index] == "--replay-episode")
                throw std::invalid_argument("--replay-episode requires an episode index");
            break; // Legacy invocations ignore a trailing option.
        }
        ApplyOption(options, arguments[index], arguments[index + 1]);
    }
    if (options.library.empty())
    {
        throw std::invalid_argument("--view LIBRARY is required: the view library of the project (its visualiser), "
                                    "e.g. --view pong_visualiser (ppokit-viewer --help lists the options)");
    }
    if (options.replayStart != 0 && options.replayStart >= options.replays.size())
    {
        throw std::invalid_argument("--replay-start " + std::to_string(options.replayStart) + ": "
            + std::to_string(options.replays.size()) + " replay(s) given, the first is 0");
    }
    if (options.replayEpisode && options.replays.empty())
        throw std::invalid_argument("--replay-episode requires --replay FILE");
    NameUnlabelledReplays(options);
    return options;
}

std::string ReplayStatusName(ViewerOptions const& options, std::size_t current)
{
    if (options.replays.size() < 2)
    {
        return "replay";
    }
    return "replay " + std::to_string(current + 1) + "/" + std::to_string(options.replays.size()) + "  "
        + options.replays[current].label;
}

std::string ReplayKeysHint(bool several, bool xray, std::size_t agents)
{
    std::string hint = "Space, arrows, Home";
    if (several)
    {
        hint += ", PageUp/PageDown: snapshot (wraps)";
    }
    if (xray)
    {
        hint += ", X: X-ray";
        if (agents > 1)
        {
            hint += ", Tab: agent";
        }
    }
    return hint;
}

} // namespace ppokit::viewer
