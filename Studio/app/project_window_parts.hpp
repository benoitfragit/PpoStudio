// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief What the files of the window of a project (project_window_*.cpp) share: how a program
 *        is started and named, how often files are read.
 */
#pragma once

#include "ppokit/ipc/control.hpp"
#include "ppokit/schema/project.hpp"

#include <nlohmann/json_fwd.hpp>

#include <chrono>
#include <memory>
#include <string>
#include <vector>

namespace ppokit::studio {

/** @brief How often the Overview reads the journal and the checkpoints again. */
inline constexpr auto OverviewPeriod = std::chrono::seconds(1);
/** @brief How often the files of the project are looked at: one changed, broken or repaired by another program shows by itself. */
inline constexpr auto ReadAgainPeriod = std::chrono::seconds(1);
/** @brief Read-only runs and viewers never need to wait for an optimizer checkpoint. */
inline constexpr auto InteractiveStopTimeout = std::chrono::seconds(2);
/** @brief How the console echoes the command of a program: the start of the line. */
inline constexpr char ConsoleCommandPrefix[] = "> ";

/**
 * @brief The session of a program the studio starts or joins. Its signs of life do not wait for a frame: a window minimised,
 *        held by its title bar or behind a file dialog draws none, and a paused training must stay paused.
 */
std::unique_ptr<ipc::Supervisor> NewSession();

/** @brief The text of a task.json as JSON, without the weights of its rewards, its order kept (it is that of the values); discarded when it does not read. */
nlohmann::ordered_json WithoutRewardWeights(std::string const& task);

/** @brief Why nothing starts without the program `name`: one of PPOStudio, or the own program of a project. */
std::string MissingProgramText(std::string const& name);

/** @brief Makes an evaluation play `suite` alone, in place of the suite the project command names. */
void SelectSuite(std::vector<std::string>& arguments, std::string const& suite);

/** @brief What a program started by `command` is doing: "Training". */
char const* Verb(schema::ProjectCommand command) noexcept;

} // namespace ppokit::studio
