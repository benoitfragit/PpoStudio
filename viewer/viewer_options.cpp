/**
 * @file viewer/viewer_options.cpp
 * @brief The command line of ppokit-viewer (documented in the header).
 */
#include "viewer_options.hpp"

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <stdexcept>

namespace ppokit::viewer {
namespace {

/** @brief Largest UDP port. */
constexpr unsigned long long LargestPort = 65535;
/** @brief Largest --replay-start: far more snapshots than a timeline keeps. */
constexpr unsigned long long LargestReplayStart = std::numeric_limits<std::uint32_t>::max();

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
        options.replayStart = static_cast<std::size_t>(WholeNumber(option, value, 0, LargestReplayStart));
    }
    else if (option == "--replay-rate")
    {
        options.replayRate = PositiveNumber(option, value);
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
    return "Usage: ppokit-viewer --view LIBRARY [--view-name NAME] [--port 47000] [--config JSON]\n"
           "       ppokit-viewer --view LIBRARY --replay FILE [--replay-rate FRAMES_PER_SECOND] [--xray FILE]\n"
           "       ppokit-viewer --view LIBRARY --replay FILE --replay-label TEXT --replay FILE ... [--replay-start INDEX]\n"
           "\n"
           "Draws the world of a run with the view library (the visualiser of a project): live, listening\n"
           "for the frames its observer sends on --port, or playing back replays of `ppokit-run eval --replay`\n"
           "and `ppokit-run timeline`.\n"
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
    // Options go by pairs; a last option without value is ignored, as it always was.
    for (std::size_t index = 0; index + 1 < arguments.size(); index += 2)
    {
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
