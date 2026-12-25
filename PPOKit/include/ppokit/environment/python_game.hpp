// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file include/ppokit/environment/python_game.hpp
 * @brief Games written in Python (tutorials/python-games.md on the website): the interpreter that runs them
 *        and the window that shows them.
 */
#pragma once

#include <filesystem>
#include <stdexcept>
#include <string>

namespace ppokit::environment {

/** @brief The environment variable that names the Python interpreter, before any other choice. */
inline constexpr char PythonVariable[] = "PPOSTUDIO_PYTHON";

/** @brief Whether the "environment" of project.json names a Python file rather than a compiled library. */
bool IsPythonGame(std::filesystem::path const& library);

/**
 * @brief The Python interpreter of a project folder.
 * @details In order: PPOSTUDIO_PYTHON, the virtual environment `.venv` or `venv` of the folder,
 *          the activated one (VIRTUAL_ENV), then python3 or python on the PATH.
 * @return Its path; empty when none is found.
 */
std::filesystem::path FindPython(std::filesystem::path const& project);

/** @brief Fixes PPOSTUDIO_PYTHON for this process and the ones it starts (a copy of a project has no .venv). */
void UsePython(std::filesystem::path const& interpreter);

/** @brief Whether the Python games created from now on open their window (make(render_mode="human")). */
void ShowPythonGames(bool show) noexcept;

/** @brief The player closed the window of the game: a wish to stop, not a failure. */
class GameWindowClosed final : public std::runtime_error
{
public:
    using std::runtime_error::runtime_error;
};

} // namespace ppokit::environment
