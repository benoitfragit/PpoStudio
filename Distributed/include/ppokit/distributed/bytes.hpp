// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Distributed/include/ppokit/distributed/bytes.hpp
 * @brief The bytes of a message between two programs.
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace ppokit::distributed {

using Bytes = std::vector<std::uint8_t>;

/** @brief The longest message a program may send or receive: checked before any memory is asked for. */
inline constexpr std::size_t MaximumProgramMessage = std::size_t{256} << 20U;

} // namespace ppokit::distributed
