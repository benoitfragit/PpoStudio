// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file learning_plateau.hpp
 * @brief A plateau proved by evaluations: the same gate keeps failing without a clear gain.
 * @details A flat training return alone cannot tell a finished run from a stuck one, so the
 * learning assistant asks a journaled suite. Internal to the editor library.
 */
#pragma once

#include "ppokit/runtime/run_log.hpp"

#include <cstdint>
#include <optional>
#include <string>

namespace ppokit::editor {

/** @brief Fewest evaluations, and fewest updates between the first and the last, of a plateau. */
inline constexpr std::size_t PlateauEvaluations = 6;
inline constexpr std::uint64_t PlateauUpdates = 30;
/** @brief Share of the target KL under which an update hardly moves the policy: too little for a run that is stuck. */
inline constexpr double SmallKlShare = 0.05;

/**
 * @brief Evidence that the current stage is stuck, or nothing.
 * @param log A journal with increasing updates and a valid weight history.
 * @param learnedSince The first update of the stage being learned when rehearsals interrupt it: an evaluation plays
 *        that stage all the same. Without one, the stage is the one the last updates train without interruption.
 * @return One sentence naming the suite, the gate, the updates and both means.
 */
std::optional<std::string> StalledGate(runtime::RunLog const& log, std::optional<std::uint64_t> learnedSince = std::nullopt);

} // namespace ppokit::editor
