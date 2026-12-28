// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Studio/views/media_panel.hpp
 * @brief Settings offered on a plain observation input, before the blocks are drawn.
 */
#pragma once

#include "ppokit/editor/media_input.hpp"

namespace ppokit::studio {

class MediaPanel final
{
public:
    /** @brief Returns true only when the user asks to insert the blocks. */
    bool Draw(schema::ObservationGroup const& group);
    editor::MediaInput const& Settings() const noexcept { return settings_; }

private:
    editor::MediaInput settings_;
};

} // namespace ppokit::studio
