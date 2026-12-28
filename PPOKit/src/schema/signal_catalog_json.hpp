// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file src/schema/signal_catalog_json.hpp
 * @brief The description of signals inside a larger document (the copy compute.json keeps).
 */
#pragma once

#include "json_validation.hpp"

#include "ppokit/schema/signal_catalog.hpp"

namespace ppokit::schema::detail {

/** @brief Reads the object at `path` as "ppokit.signals/1". */
SignalCatalog ReadSignalCatalog(Json const& root, std::string const& path, ErrorReporter const& errors);

/** @brief A size written in a file, from 1 to `largest`, read through json_count.hpp. */
std::size_t RequireCount(Json const& value, std::string const& path, std::size_t largest, ErrorReporter const& errors);

} // namespace ppokit::schema::detail
