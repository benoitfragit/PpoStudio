// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Progress > Settings used: the settings the run started with, read only.
 */
#include "training_dashboard_view.hpp"

#include "help_tooltip.hpp"
#include "studio_theme.hpp"
#include "view_layout.hpp"

#include "ppokit/core/dqn_settings.hpp"
#include "ppokit/core/imitation_settings.hpp"
#include "ppokit/core/sac_settings.hpp"
#include "ppokit/editor/algorithm_catalog.hpp"
#include "ppokit/editor/ppo_help.hpp"

#include <imgui.h>

#include <algorithm>
#include <cstdio>
#include <string>
#include <string_view>

namespace ppokit::studio {
namespace {

/** @brief The settings of the algorithm of a run, with their help. */
struct SettingsOfRun final
{
    core::PpoParameterSpec const* specs = core::PpoParameterSpecs.data();
    std::size_t count = core::PpoParameterCount;
    /** @brief The algorithm when it is not PPO: it has its own names of choices and its own help. */
    editor::AlgorithmEntry const* own = nullptr;
};

/** @brief Each algorithm but PPO is known here by a setting it alone has. */
SettingsOfRun SettingsOf(runtime::NamedValues const& settings)
{
    auto const has = [&settings](std::string_view name) {
        return std::any_of(settings.begin(), settings.end(), [&](auto const& setting) { return setting.first == name; });
    };
    char const* const algorithm = has(core::SpecOf(core::ImitationParameter::ValidationEvery).name) ? "imitation"
        : has(core::SpecOf(core::SacParameter::RandomSteps).name) ? "sac"
        : has(core::SpecOf(core::DqnParameter::ReplaySteps).name) ? "dqn" : nullptr;
    if (algorithm == nullptr) return {};
    auto const& catalog = editor::AlgorithmCatalog();
    auto const entry = std::find_if(catalog.begin(), catalog.end(),
        [&](editor::AlgorithmEntry const& one) { return std::string_view(one.name) == algorithm; });
    return entry != catalog.end() ? SettingsOfRun{entry->specs, entry->count, &*entry} : SettingsOfRun{};
}

void DrawUsedSetting(SettingsOfRun const& run, std::string const& name, double value)
{
    auto const* const end = run.specs + run.count;
    auto const* const spec = std::find_if(run.specs, end, [&](auto const& one) { return name == one.name; });
    editor::HelpEntry const* const help = run.own != nullptr && spec != end
        ? &run.own->help()[static_cast<std::size_t>(spec - run.specs)]
        : editor::FindHelp(name);
    ImGui::PushID(name.c_str());
    BeginSettingRow(help != nullptr ? help->title : name.c_str());
    if (help != nullptr) HelpTooltip(*help);
    SettingExplanation(help != nullptr ? help->what : nullptr);
    char text[32];
    std::snprintf(text, sizeof(text), "%g", value);
    char const* const choice = spec != end ? core::ChoiceName(*spec, value) : nullptr;
    ImGui::AlignTextToFramePadding();
    MonoText(choice != nullptr ? choice : text, ImGui::GetStyleColorVec4(ImGuiCol_Text));
    SettingState(SettingMark::None);
    ImGui::PopID();
}

} // namespace

void TrainingDashboardView::DrawSettings()
{
    BeginCard("settings-used", "Settings used", "as at the start of this run", "Read only. A change made since applies from the next Train on.");
    if (BeginSettings("run-settings"))
    {
        SettingsOfRun const run = SettingsOf(log_->header.settings);
        for (auto const& [name, value] : log_->header.settings) DrawUsedSetting(run, name, value);
        EndSettings();
    }
    EndCard();
}

} // namespace ppokit::studio
