// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#include "training_dashboard_view.hpp"

#include "studio_theme.hpp"
#include "view_layout.hpp"

#include "ppokit/runtime/team_diagnostics.hpp"

#include <algorithm>
#include <initializer_list>
#include <string>

namespace ppokit::studio {
namespace {
using runtime::TeamReport;

bool Table(char const* id, std::initializer_list<char const*> columns, std::size_t rows)
{
    auto const height = ImGui::GetTextLineHeightWithSpacing() + 2.F * ImGui::GetStyle().CellPadding.y;
    auto const flags = ImGuiTableFlags_BordersInnerH | ImGuiTableFlags_SizingFixedFit
        | ImGuiTableFlags_ScrollX | ImGuiTableFlags_ScrollY | ImGuiTableFlags_RowBg;
    if (!ImGui::BeginTable(id, static_cast<int>(columns.size()), flags,
            ImVec2(-1.F, height * static_cast<float>(std::min<std::size_t>(rows, 7) + 2)))) return false;
    ImGui::TableSetupScrollFreeze(1, 1);
    for (auto const* label : columns) ImGui::TableSetupColumn(label);
    ImGui::TableHeadersRow();
    return true;
}

void Mean(double sum, double count)
{
    ImGui::TableNextColumn();
    if (count > 0.) ImGui::Text("%.4g", sum / count);
    else ImGui::TextDisabled("-");
}

void Slots(TeamReport const& report)
{
    double total = 0.;
    std::size_t rows = 0;
    for (auto const& slot : report.slots)
    {
        total += slot.absoluteReward;
        rows += slot.heads.size();
    }
    if (Table("agents", {"Slot", "Identity", "Role", "Active / present", "Reward", "Share %", "Value", "GAE"},
            report.slots.size()))
    {
        for (std::size_t i = 0; i < report.slots.size(); ++i)
        {
            auto const& slot = report.slots[i];
            ImGui::TableNextColumn();
            ImGui::Text("%zu", i);
            ImGui::TableNextColumn();
            ImGui::TextUnformatted(slot.identity.empty() ? "-" : slot.identity.c_str());
            ImGui::TableNextColumn();
            ImGui::TextUnformatted(slot.role.empty() ? "-" : slot.role.c_str());
            ImGui::TableNextColumn();
            ImGui::Text("%zu / %zu", slot.active, slot.members);
            Mean(slot.reward, static_cast<double>(slot.members));
            Mean(100. * slot.reward, total);
            Mean(slot.value, static_cast<double>(slot.members));
            Mean(slot.advantage, static_cast<double>(slot.active));
        }
        ImGui::EndTable();
    }
    MutedWrapped("Reward and value average all present steps. GAE averages active steps before normalization. "
                 "Share divides signed reward by total absolute reward. Shared rewards can hide individual effects.");
    if (!ImGui::CollapsingHeader("Action heads by slot")) return;
    if (Table("choices", {"Slot", "Action", "Active", "Entropy (nats)", "Eligible", "Saturated %"}, rows))
    {
        for (std::size_t i = 0; i < report.slots.size(); ++i)
        {
            for (auto const& head : report.slots[i].heads)
            {
                ImGui::TableNextColumn();
                ImGui::Text("%zu", i);
                ImGui::TableNextColumn();
                ImGui::TextUnformatted(head.name.c_str());
                ImGui::TableNextColumn();
                ImGui::Text("%zu", head.active);
                Mean(head.entropy, static_cast<double>(head.active));
                ImGui::TableNextColumn();
                ImGui::Text("%zu", head.eligible);
                Mean(100. * static_cast<double>(head.saturated), static_cast<double>(head.eligible));
            }
        }
        ImGui::EndTable();
    }
    MutedWrapped("Saturation means a clipped sample, |tanh| >= 0.99 or a choice with probability >= 0.99. "
                 "Forced choices and unbounded actions are excluded. Gaussian entropy is measured before mapping.");
}

void Roles(TeamReport const& report)
{
    if (!report.gradientNote.empty()) MutedWrapped(report.gradientNote.c_str());
    if (report.roles.empty()) return;
    if (Table("roles", {"Role", "Active / present", "Reward", "GAE", "Batch rows", "Gradient norm"}, report.roles.size()))
    {
        for (auto const& role : report.roles)
        {
            std::size_t active = 0, members = 0;
            double reward = 0., advantage = 0.;
            for (auto const& slot : report.slots)
            {
                if (slot.role != role.name) continue;
                active += slot.active;
                members += slot.members;
                reward += slot.reward;
                advantage += slot.advantage;
            }
            ImGui::TableNextColumn();
            ImGui::TextUnformatted(role.name.c_str());
            ImGui::TableNextColumn();
            ImGui::Text("%zu / %zu", active, members);
            Mean(reward, static_cast<double>(members));
            Mean(advantage, static_cast<double>(active));
            ImGui::TableNextColumn();
            ImGui::Text("%zu", role.rows);
            ImGui::TableNextColumn();
            if (role.norm) ImGui::Text("%.4g", *role.norm);
            else ImGui::TextDisabled("-");
        }
        ImGui::EndTable();
    }
    if (!report.gradientNote.empty()) return;
    MutedWrapped("Shared actor gradients before clipping, first accepted minibatch only. Negative cosine means "
                 "opposing directions in this sample. Check other updates before drawing conclusions.");
    for (auto const& pair : report.pairs)
    {
        auto const* a = report.roles[pair.first].name.c_str();
        auto const* b = report.roles[pair.second].name.c_str();
        if (!pair.cosine) ImGui::TextWrapped("%s / %s   cosine unavailable (missing or zero gradient)", a, b);
        else if (*pair.cosine < 0.)
        {
            ImGui::PushStyleColor(ImGuiCol_Text, HealthColor(editor::Health::Watch));
            ImGui::TextWrapped("Conflict   %s / %s   cosine %.4g", a, b, *pair.cosine);
            ImGui::PopStyleColor();
        }
        else ImGui::TextWrapped("%s / %s   cosine %.4g", a, b, *pair.cosine);
    }
}
} // namespace

bool TrainingDashboardView::DrawTeamDiagnostics()
{
    auto const& updates = log_->updates;
    auto const latest = std::find_if(updates.rbegin(), updates.rend(), [](auto const& row) { return bool(row.team); });
    if (latest == updates.rend()) return false;
    if (!ImGui::CollapsingHeader("MAPPO diagnostics", ImGuiTreeNodeFlags_DefaultOpen)) return true;
    auto selected = latest;
    if (teamSample_)
    {
        selected = std::find_if(latest, updates.rend(), [&](auto const& row) { return row.update == teamSample_ && row.team; });
        if (selected == updates.rend()) { selected = latest; teamSample_ = 0; }
    }
    auto const label = std::string(teamSample_ ? "Update " : "Latest sample at update ") + std::to_string(selected->update);
    ImGui::SetNextItemWidth(std::min(ImGui::GetContentRegionAvail().x, 20.F * ImGui::GetFontSize()));
    if (ImGui::BeginCombo("##team-sample", label.c_str()))
    {
        if (ImGui::Selectable("Follow latest sample", !teamSample_)) teamSample_ = 0;
        for (auto it = latest; it != updates.rend(); ++it)
        {
            if (!it->team) continue;
            auto const name = "Update " + std::to_string(it->update);
            if (ImGui::Selectable(name.c_str(), it->update == teamSample_)) teamSample_ = it->update;
        }
        ImGui::EndCombo();
    }
    Slots(*selected->team);
    Roles(*selected->team);
    ImGui::Spacing();
    return true;
}
} // namespace ppokit::studio
