// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Distributed/host/this_computer.hpp
 * @brief What this computer is: its name, its processor, its memory, and the program that asks.
 */
#pragma once

#include "ppokit/distributed/computers.hpp"

#include <cstdint>
#include <string>

namespace ppokit::distributed::host {

/** @brief The name its owner gave it, or "This computer". */
std::string ComputerName();

/** @brief "linux-x64", "windows-x86"...: the system and the size of this program, not of the processor. */
std::string Variant();

/** @brief The version of PPOStudio this program comes with. */
std::string Version();

/** @brief The logical processors, at least one. */
std::size_t Processors() noexcept;

/** @brief Memory that a program can still ask for, in bytes; 0 when the system does not say. */
std::uint64_t FreeMemory() noexcept;

/** @brief Everything but the identity, with the name of the system and every processor. */
ComputerDescription Describe();

/** @brief `name` as a program of this system: with .exe on Windows. */
std::string ProgramFile(std::string const& name);

} // namespace ppokit::distributed::host
