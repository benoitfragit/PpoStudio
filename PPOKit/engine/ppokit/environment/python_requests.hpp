// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file PPOKit/engine/ppokit/environment/python_requests.hpp
 * @brief Lets several Python games play at the same time from one thread.
 * @details The step of a Python game is a request to its process, then a wait for the answer. Sending the
 * requests of every environment before waiting for the first answer makes the processes work together:
 *
 * @code
 * for (Environment& game : games) AskStep(game, actions);
 * for (Environment& game : games) game.Step(actions, ...);   // reads the answer, or throws, as without AskStep
 * @endcode
 *
 * Only for the environments of a Python game (IsPythonGame), and always followed by the call it announces.
 */
#pragma once

#include "ppokit/environment/environment_library.hpp"

namespace ppokit::environment {

/** @brief Sends the actions of the next Step of a Python game, without waiting for its answer. */
void AskStep(Environment& game, float const* actions);

/** @brief Asks a Python game for the episode of the next Reset, without waiting for it. */
void AskReset(Environment& game);

/** @brief During check only, leave finite-value diagnostics to the caller that knows which rows are present. */
class InspectPythonSignals final
{
public:
    InspectPythonSignals() noexcept;
    ~InspectPythonSignals();
    InspectPythonSignals(InspectPythonSignals const&) = delete;
    InspectPythonSignals& operator=(InspectPythonSignals const&) = delete;

private:
    bool previous_;
};

} // namespace ppokit::environment
