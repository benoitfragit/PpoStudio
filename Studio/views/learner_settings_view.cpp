// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The learner settings of a program that keeps them itself, read only.
 */
#include "scenario_view.hpp"

#include "studio_theme.hpp"

#include <imgui.h>

#include <filesystem>
#include <optional>
#include <string>

namespace ppokit::studio {
namespace {

using Json = nlohmann::ordered_json;

constexpr char CopyPath[] = "Copy the path";

} // namespace

void ScenarioView::DrawLearnerSettings() const
{
    bool const own = !project_.learnerSettings.empty();
    std::optional<std::filesystem::path> const source = own ? project_.root / project_.learnerSettings : project_.SettingsFile();
    if (!source) return;
    std::string const place = source->lexically_normal().string();
    BeginCard("learner-settings", "Learner settings", "read only", "The program of the project keeps them in its own file: change them there.");
    ImVec2 const content = ImGui::GetCursorScreenPos();
    CardTitleEnd(ImGui::CalcTextSize(CopyPath));
    CopyLink(CopyPath, place);
    ImGui::SetCursorScreenPos(content);
    MutedWrapped(place.c_str());
    std::string const& error = own ? learnerError_ : scenarioError_;
    if (!error.empty()) ImGui::TextWrapped("%s", error.c_str());
    else if (own) DrawSettingsForm(learnerSettings_, Json::json_pointer{}, nullptr);
    else if (scenario_.contains("training")) DrawSettingsForm(scenario_.at("training"), Json::json_pointer("/training"), nullptr);
    else MutedWrapped("No training section is declared in this configuration.");
    EndCard();
}

} // namespace ppokit::studio
