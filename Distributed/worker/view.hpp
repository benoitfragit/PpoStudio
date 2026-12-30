// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Distributed/worker/view.hpp
 * @brief What the user of a worker reads, in a window or in a terminal: the texts and when they change.
 */
#pragma once

#include "worker/service.hpp"

#include <cstdint>
#include <string>

namespace ppokit::distributed::worker {

struct View final
{
    std::string name;
    std::string code;
    std::string state;
    /** @brief What does not work, and what to do; empty when all is well. */
    std::string problem;
    /** @brief 0 for no question. */
    std::uint64_t questionNumber = 0;
    std::string question;
    bool helping = false;

    bool operator==(View const& other) const;
    bool operator!=(View const& other) const { return !(*this == other); }
};

View MakeView(ServiceState const& state);

/** @brief The decision of the two buttons and of the box "Always allow this project from this computer". */
Decision Decide(bool allow, bool always) noexcept;

/** @brief What a person typed under a question: y, a or n, or the whole word. */
std::optional<Decision> ParseDecision(std::string const& typed);

inline constexpr char AlwaysText[] = "Always allow this project from this computer";
inline constexpr char NewCodeWarning[] = "Every main computer will have to be given the new code. Draw one?";
inline constexpr char CloseWarning[] = "This computer is helping another one. Close anyway?";

} // namespace ppokit::distributed::worker
