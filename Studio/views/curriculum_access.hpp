// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief What the forms of the page Curriculum may change in the curriculum file.
 */
#pragma once

#include "scenario_view.hpp"

#include <string>
#include <utility>

namespace ppokit::studio {

/** @brief Editing rights of the curriculum file: the values the page accepts, checked before they enter the draft. */
class CurriculumAccess final : public SettingsFormAccess
{
public:
    explicit CurriculumAccess(ScenarioView& view) noexcept : view_(view) {}
    bool CanEdit(std::string const& pointer) const override { return view_.CanEditExternal(pointer); }
    bool TakesDecimals(std::string const& pointer) const override { return view_.TakesDecimals(pointer); }
    void Set(std::string const& pointer, editor::SettingsJson value) override { view_.SetExternalScalar(pointer, std::move(value)); }

private:
    ScenarioView& view_;
};

} // namespace ppokit::studio
