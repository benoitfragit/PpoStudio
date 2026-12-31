// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The field that searches a list: the same everywhere, known by its magnifying glass.
 */
#pragma once

#include <cstddef>

namespace ppokit::studio {

/**
 * @brief Draws a search field.
 * @param id ImGui identifier of the field ("##find-value").
 * @param hint What it searches, shown while it is empty ("Search blocks...").
 * @param text The text typed, ended by a zero.
 * @param size Size of `text`, the zero included.
 * @param width Width of the field, in pixels; 0 for the width left.
 * @return True on the frames where the text changes.
 */
bool SearchField(char const* id, char const* hint, char* text, std::size_t size, float width = 0.F);

} // namespace ppokit::studio
