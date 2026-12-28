// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file PPOKit/engine/ppokit/schema/signal_catalog.hpp
 * @brief The signals a game describes: the JSON text "ppokit.signals/1" of its library (docs/reference/signals.md).
 */
#pragma once

#include "ppokit/schema/task_schema.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace ppokit::schema {

/** @brief What a signal holds. The kinds "set", "image", "series" and "text" are reserved, and refused by name. */
enum class SignalKind : std::uint8_t
{
    Number,
    Vector,
    Flag,
    Category
};

/** @brief The word of a kind in the description. */
char const* SignalKindName(SignalKind kind) noexcept;

struct SignalSpec final
{
    /** @brief Identifiers separated by dots, such as "flight.airspeed". */
    std::string name;
    SignalKind kind = SignalKind::Number;
    /** @brief Values of one row: more than one for a vector alone. */
    std::size_t size = 1;
    std::string unit;
    std::string help;
    /** @brief The values of a vector, when they have names; those of a category, always. */
    std::vector<std::string> names;

    /** @brief The same signal for what reads it: everything but the help. */
    bool SameAs(SignalSpec const& other) const noexcept;
};

struct SignalCatalog final
{
    /** @brief In the order of the library, which is that of its buffers. */
    std::vector<SignalSpec> signals;
    /** @brief begin_step changes the signals. They are read after it in any case. */
    bool beginStep = false;

    /** @brief The signal of this name, or null. */
    SignalSpec const* Find(std::string_view name) const noexcept;
};

/**
 * @brief Reads a description; an empty text is a library without signals.
 * @param sourceName What to call the text in the messages.
 * @throws SchemaError with the path of the faulty key.
 */
SignalCatalog ParseSignalCatalog(std::string_view text, std::string_view sourceName);

} // namespace ppokit::schema
