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

#include <cstddef>
#include <optional>

namespace ppokit::studio {

/** @brief The agent that "Export" writes, and those its arrow offers. */
struct ExportOffer final
{
    editor::ExportSource source = editor::ExportSource::Latest;
    bool best = false;
    bool latest = false;
};

/** @brief "Export BEST" or "Export LATEST", for a header: DrawExportMenus then asks which format, or which agent. */
ViewAction ExportViewAction(ExportOffer const& offer);

/** @brief "Import ONNX", behind the "..." of a header. */
ViewAction ImportViewAction();

/** @brief Where DrawExportMenus drew its entries last, in screen coordinates: the tests click there. */
struct ExportSpots final
{
    ImVec2 c99;
    ImVec2 onnx;
    ImVec2 best;
    ImVec2 latest;
};

/** @brief What was chosen in the two menus in this frame. */
struct ExportAnswer final
{
    /** @brief The export of the format chosen. */
    std::optional<editor::ExportAction> format;
    /** @brief The agent chosen behind the arrow. */
    std::optional<editor::ExportSource> agent;
};

/**
 * @brief The two small menus under "Export": the formats under the button, the agents under its arrow.
 * @param index Position of ExportViewAction in the header just drawn.
 * @param clicked True on the frame the button itself was clicked.
 */
ExportAnswer DrawExportMenus(ExportOffer const& offer, std::size_t index, bool clicked, ExportSpots* spots = nullptr);

} // namespace ppokit::studio
