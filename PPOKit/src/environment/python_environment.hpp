// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file src/environment/python_environment.hpp
 * @brief A game written in Python, behind the function table of an environment library.
 * @details project.json names a Python file ("libraries": {"environment": "game.py"}) whose
 * function make() returns a Gymnasium environment, or a PettingZoo parallel environment for a
 * team. Nothing is compiled. Each environment of a run has its own Python process
 * (python_worker.py): the games run at the same time, and a crash of one is an error message.
 */
#pragma once

#include "ppokit/environment/environment_library.hpp"

#include <filesystem>

namespace ppokit::environment::detail {

/** @brief Return code of a call that ended because the player closed the window of the game. */
constexpr int WindowClosedCode = 0x5043;

/** @brief The functions that play a Python file. They read task.json beside it when an environment is created. */
EnvironmentFunctions PythonFunctions() noexcept;

/** @brief Whether the file has a function teacher(game, observation), read without running it. */
bool DefinesTeacher(std::filesystem::path const& script);

/** @brief Ends the Python processes kept for the next environments of `script`. */
void ForgetPythonWorkers(std::filesystem::path const& script) noexcept;

} // namespace ppokit::environment::detail
