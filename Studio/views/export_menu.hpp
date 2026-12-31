// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The two actions of the Evaluation page that write an agent for another program, or read one.
 */
#pragma once

#include "page_header.hpp"

#include "ppokit/editor/export_session.hpp"

#include <imgui.h>

#include <optional>

namespace ppokit::studio {

/** @brief "Export", for a header: FormatMenu then asks which format. */
ViewAction ExportViewAction(ViewAction::Place place = ViewAction::Place::Header);

/** @brief "Import ONNX", behind the "..." of a header. */
ViewAction ImportViewAction();

/** @brief Where FormatMenu drew its entries last, in screen coordinates: the tests click there. */
struct FormatSpots final
{
    ImVec2 c99;
    ImVec2 onnx;
};

/**
 * @brief The formats an agent is exported to, a small menu under "Export".
 * @param open True on the frame "Export" was clicked.
 * @param button Middle of that button.
 * @return The export of the format chosen in this frame.
 */
std::optional<editor::ExportAction> FormatMenu(bool open, ImVec2 button, FormatSpots* spots = nullptr);

} // namespace ppokit::studio
