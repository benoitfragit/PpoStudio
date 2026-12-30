// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Distributed/worker/options.hpp
 * @brief The command line of ppokit-worker.
 */
#pragma once

#include <cstddef>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace ppokit::distributed::worker {

struct Options final
{
    bool help = false;
    bool version = false;
    /** @brief On Windows; elsewhere there is only the terminal. */
    bool window = true;
    /** @brief --allow-project always. */
    bool allowAll = false;
    bool newCode = false;
    std::string address;
    std::string name;
    std::optional<std::size_t> threads;
    /** @brief Where it keeps its identity, its code and the projects; the folder of the user when empty. */
    std::filesystem::path folder;
};

/** @throws std::invalid_argument naming the option that is wrong. */
Options ParseOptions(std::vector<std::string> const& arguments);

extern char const* const Usage;

} // namespace ppokit::distributed::worker
