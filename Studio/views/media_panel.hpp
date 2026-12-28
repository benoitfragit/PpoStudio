// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Studio/views/media_panel.hpp
 * @brief Settings offered on a plain observation input, before the blocks are drawn.
 */
#pragma once

#include "ppokit/editor/media_input.hpp"

#include <functional>

namespace ppokit::studio {

class MediaPanel final
{
public:
    /** @brief Returns true after an insertion attempt. An error from insert keeps the settings open. */
    bool Draw(schema::ObservationGroup const& group, editor::Network network,
        std::function<std::string(editor::MediaInput const&)> const& insert);

private:
    editor::MediaInput settings_;
    std::string refusal_;
};

} // namespace ppokit::studio
