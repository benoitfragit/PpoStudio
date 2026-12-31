// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The optional scenario editor/1 of an environment library, linked with the reach environment
 *        (reach_scenario_environment) for the tests of the page Settings: which values of the
 *        settings file may be changed, and what is checked before they are written.
 */
#include "ppokit/environment/environment_abi.h"
#include "ppokit/environment/run_profile.h"

#include <nlohmann/json.hpp>

#include <cstdio>
#include <exception>
#include <fstream>
#include <string>

namespace {

/** @brief What the simulation keeps to itself: the format of its file and the notes of its author. */
constexpr char const* Kept[] = {"/formatVersion", "/recordedBy"};

int Refuse(char* error, std::size_t errorSize, char const* reason)
{
    std::snprintf(error, errorSize, "%s", reason);
    return 1;
}

} // namespace

extern "C" PPOKIT_ENVIRONMENT_EXPORT int ppokit_environment_scenario_editable_v1(char const* pointer)
{
    std::string const path = pointer;
    for (char const* kept : Kept)
        if (path.rfind(kept, 0) == 0) return 0;
    return 1;
}

extern "C" PPOKIT_ENVIRONMENT_EXPORT int ppokit_environment_validate_scenario_v1(
    char const*, char const* candidate, char* error, std::size_t errorSize)
{
    try
    {
        std::ifstream input(candidate);
        auto const settings = nlohmann::json::parse(input);
        if (settings.at("episode").at("maxSeconds").get<double>() <= 0.) return Refuse(error, errorSize, "an episode lasts more than 0 s");
        return 0;
    }
    catch (std::exception const& failure)
    {
        return Refuse(error, errorSize, failure.what());
    }
}
