/**
 * @file pong_demo.hpp
 * @brief The one-click demo of the start screen: a Pong project that needs no compiler.
 * @details Its files are those of examples/pong with settings of its own (examples/pong/demo),
 * and its libraries are copies of the ones built with the studio: the folder then trains with
 * an installed studio as with one run from its build tree.
 */
#pragma once

#include <filesystem>
#include <optional>
#include <vector>

namespace ppokit::studio {

/** @brief Name of the demo project and of its folder; "pong_demo_2", "_3"... when that name is taken. */
inline constexpr char PongDemoName[] = "pong_demo";

/** @brief The libraries a Pong project loads, already built. */
struct PongLibraries final
{
    std::filesystem::path environment;
    std::filesystem::path visualiser;
    std::filesystem::path network;
};

/**
 * @brief Finds the libraries of Pong.
 * @param installed The Pong example of an installation (share/PPOStudio/examples/pong), looked at first.
 * @param programs Programs and libraries of the build tree (KnownPrograms).
 * @return Nothing when one of them is missing: this studio was built without the example.
 */
std::optional<PongLibraries> FindPongLibraries(
    std::filesystem::path const& installed, std::vector<std::filesystem::path> const& programs);

/** @brief The demo project, ready to train. */
struct PongDemo final
{
    std::filesystem::path folder;
    /** @brief A training of this project runs already, in another window or a terminal. */
    bool busy = false;
    /** @brief The folder of the usual name when it holds something else: it was left as it is. */
    std::filesystem::path avoided;
};

/**
 * @brief Creates the demo project in `projects`, or completes the one already there.
 * @details The files the user changed stay as they are. The libraries follow the studio: after
 * an update of it they are replaced, with the task.json they were built for.
 *
 * Where it goes is decided before anything is written, the training lock included: a folder
 * named pong_demo that is not a demo (another project, a half written folder, a file) is left
 * as it is, and the demo goes to the first free name after it (pong_demo_2, pong_demo_3...).
 * @throws std::runtime_error with the folder and the reason when it cannot be written.
 */
PongDemo PreparePongDemo(std::filesystem::path const& projects, PongLibraries const& libraries);

} // namespace ppokit::studio
