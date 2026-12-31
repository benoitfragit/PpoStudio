// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Tools/run/trial_messages.hpp
 * @brief The messages of a trial carried out by another computer.
 * @details
 * @verbatim
 *   main program                     the other one (serve-trial)
 *     Order                    ->
 *     Folder...                ->      for a next rung: the folder of the trial so far
 *                              <-      Done
 *                              <-      Folder...: the folder of the trial
 *                              <-      Failed, at any moment, when it could not be carried out
 *                              <-      Working, every second, whatever is carried out: a program that says nothing hangs
 * @endverbatim
 * Every message but the last one names its trial, so that several may be carried out at once. A folder travels as distributed::FolderSender
 * writes it. An order and an outcome are JSON, which holds every double exactly. What is read is not trusted: every reader
 * throws a std::exception for anything else than what is written here.
 */
#pragma once

#include "trials.hpp"
#include "ppokit/distributed/bytes.hpp"

#include <cstdint>
#include <string>

namespace ppokit::tools {

enum class TrialMessageKind : std::uint8_t
{
    Order = 1,
    Folder = 2,
    Done = 3,
    Failed = 4,
    Working = 5,
};

struct TrialMessage final
{
    TrialMessageKind kind = TrialMessageKind::Order;
    /** @brief The number the main program gave to the trial. */
    std::uint64_t trial = 0;
    distributed::Bytes contents;
};

distributed::Bytes Encode(TrialMessage const& message);
/** @throws std::runtime_error for something else, or for another version of the format. */
TrialMessage ReadTrialMessage(distributed::Bytes const& bytes);

/** @brief The contents of an Order. */
distributed::Bytes OrderContents(TrialOrder const& order);
TrialOrder ReadTrialOrder(distributed::Bytes const& contents);
/** @brief The contents of a Done. */
distributed::Bytes ScoreContents(editor::TuneSeedScore const& score);
editor::TuneSeedScore ReadTrialScore(distributed::Bytes const& contents);

} // namespace ppokit::tools
