// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Progress > Probes, for a team: what each agent does and earns at a sampled update, and what the roles pull towards.
 */
#include "training_dashboard_view.hpp"

#include "studio_theme.hpp"
#include "view_layout.hpp"

#include "ppokit/editor/number_text.hpp"
#include "ppokit/runtime/team_diagnostics.hpp"

#include <algorithm>
#include <string>
#include <utility>
#include <vector>

namespace ppokit::studio {
namespace {
using runtime::TeamReport;

/** @brief Rows shown at once: a table with more scrolls. */
constexpr std::size_t VisibleRows = 8;

/** @brief A column: its plain name, and what is measured under it. */
struct Column final
{
    char const* name;
    char const* meaning = nullptr;
};

bool Table(char const* id, std::vector<Column> const& columns, std::size_t rows)
{
    float const height = ImGui::GetTextLineHeight() + 2.F * ImGui::GetStyle().CellPadding.y;
    bool const scrolls = rows > VisibleRows;
    ImGuiTableFlags const flags = ImGuiTableFlags_BordersInnerH | ImGuiTableFlags_SizingStretchProp
        | (scrolls ? ImGuiTableFlags_ScrollY : ImGuiTableFlags_None);
    ImVec2 const size(0.F, scrolls ? height * static_cast<float>(VisibleRows + 1) : 0.F);
    if (!ImGui::BeginTable(id, static_cast<int>(columns.size()), flags, size)) return false;
    ImGui::TableSetupScrollFreeze(0, 1);
    for (Column const& column : columns) ImGui::TableSetupColumn(column.name);
    ImGui::TableNextRow(ImGuiTableRowFlags_Headers);
    ImGui::PushStyleColor(ImGuiCol_Text, FaintText);
    for (Column const& column : columns)
    {
        ImGui::TableNextColumn();
        ImGui::TableHeader(column.name);
        if (column.meaning != nullptr) ItemTooltip(column.meaning);
    }
    ImGui::PopStyleColor();
    return true;
}

void Mean(double sum, double count, char const* unit = "")
{
    ImGui::TableNextColumn();
    if (count > 0.) ImGui::Text("%.4g%s", sum / count, unit);
    else ImGui::TextDisabled("-");
}

/** @brief Width of the choice of a sample, in font sizes. */
constexpr float SampleWidthInEms = 15.F;

void DrawAgents(TeamReport const& report)
{
    double total = 0.;
    for (auto const& slot : report.slots) total += slot.absoluteReward;
    bool const named = std::any_of(report.slots.begin(), report.slots.end(), [](auto const& slot) { return !slot.identity.empty(); });
    bool const roles = std::any_of(report.slots.begin(), report.slots.end(), [](auto const& slot) { return !slot.role.empty(); });
    std::vector<Column> columns{{"Agent", "Its place in the team."}};
    if (named) columns.push_back({"Name"});
    if (roles) columns.push_back({"Role"});
    columns.insert(columns.end(), {{"Active steps", "Steps where it acts / steps where it is present."}, {"Reward", "Mean per step where it is present."},
        {"Share", "Its reward over the absolute rewards of the team."}, {"Critic value", "The return that the critic expects, on average."},
        {"Advantage", "GAE: how much better than expected its actions did, before normalization."}});
    if (!Table("agents", columns, report.slots.size())) return;
    for (std::size_t i = 0; i < report.slots.size(); ++i)
    {
        auto const& slot = report.slots[i];
        ImGui::TableNextColumn();
        ImGui::Text("%zu", i);
        for (auto const& [shown, text] : {std::pair(named, &slot.identity), std::pair(roles, &slot.role)})
        {
            if (!shown) continue;
            ImGui::TableNextColumn();
            ImGui::TextUnformatted(text->empty() ? "-" : text->c_str());
        }
        ImGui::TableNextColumn();
        ImGui::Text("%zu / %zu", slot.active, slot.members);
        Mean(slot.reward, static_cast<double>(slot.members));
        Mean(100. * slot.reward, total, " %");
        Mean(slot.value, static_cast<double>(slot.members));
        Mean(slot.advantage, static_cast<double>(slot.active));
    }
    ImGui::EndTable();
}

void DrawActions(TeamReport const& report)
{
    std::size_t rows = 0;
    for (auto const& slot : report.slots) rows += slot.heads.size();
    if (!Table("choices", {{"Agent"}, {"Action"}, {"Active steps"},
            {"Variety", "Entropy, in nats: 0 for an agent that always does the same."}, {"Free choices", "Choices that were neither forced nor unbounded."},
            {"Saturated", "A clipped sample, |tanh| or a probability of 0.99 or more."}}, rows)) return;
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
            Mean(100. * static_cast<double>(head.saturated), static_cast<double>(head.eligible), " %");
        }
    }
    ImGui::EndTable();
}

void DrawRoleTable(TeamReport const& report)
{
    if (!Table("roles", {{"Role"}, {"Active steps", "Steps where it acts / steps where it is present."}, {"Reward", "Mean per step."},
            {"Advantage", "GAE: how much better than expected its actions did, before normalization."}, {"Batch rows", "Steps of the role in the minibatch."},
            {"Gradient size", "Norm of what the role asks of the shared actor, before clipping."}}, report.roles.size())) return;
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

/** @brief Each pair of roles: whether their gradients pull the shared policy the same way. */
void DrawRolePairs(TeamReport const& report)
{
    for (auto const& pair : report.pairs)
    {
        std::string const names = report.roles[pair.first].name + " / " + report.roles[pair.second].name;
        if (!pair.cosine) StatusLine(editor::Health::Unknown, names.c_str(), "cosine unavailable: a gradient is missing or zero");
        else
        {
            bool const conflict = *pair.cosine < 0.;
            std::string const cosine = (conflict ? "Conflict: cosine " : "cosine ") + editor::GeneralText(*pair.cosine, 4);
            StatusLine(conflict ? editor::Health::Watch : editor::Health::Good, names.c_str(), cosine.c_str());
        }
    }
}

void DrawRoles(TeamReport const& report)
{
    if (report.roles.empty() && report.gradientNote.empty()) return;
    BeginCard("roles", "Roles", nullptr,
        "Gradients of the shared actor before clipping, on the first accepted minibatch. A negative cosine means that two roles pull the "
        "policy in opposite directions in this sample: check other updates before you conclude.");
    if (!report.gradientNote.empty()) MutedWrapped(report.gradientNote.c_str());
    if (!report.roles.empty()) DrawRoleTable(report);
    if (report.gradientNote.empty()) DrawRolePairs(report);
    EndCard();
}
} // namespace

bool TrainingDashboardView::DrawTeamDiagnostics()
{
    auto const& updates = log_->updates;
    auto const latest = std::find_if(updates.rbegin(), updates.rend(), [](auto const& row) { return bool(row.team); });
    if (latest == updates.rend()) return false;
    auto selected = latest;
    if (teamSample_)
    {
        selected = std::find_if(latest, updates.rend(), [&](auto const& row) { return row.update == teamSample_ && row.team; });
        if (selected == updates.rend()) { selected = latest; teamSample_ = 0; }
    }
    BeginCard("agents", "Agents of the team", nullptr,
        "Reward and value average all present steps. GAE averages active steps before normalization. Share divides signed reward by total "
        "absolute reward. Shared rewards can hide individual effects.");
    ImVec2 const content = ImGui::GetCursorScreenPos();
    float const width = std::min(ImGui::GetContentRegionAvail().x * 0.5F, SampleWidthInEms * ImGui::GetFontSize());
    CardTitleEnd(ImVec2(width, ImGui::GetFrameHeight()));
    ImGui::SetNextItemWidth(width);
    auto const label = (teamSample_ ? "Update " : "Latest: update ") + std::to_string(selected->update);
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
    ItemTooltip("The update whose sample is shown.");
    ImGui::SetCursorScreenPos(content);
    DrawAgents(*selected->team);
    EndCard();
    DrawRoles(*selected->team);
    if (!FoldLine("Actions of each agent", nullptr, teamActionsShown_)) return true;
    BeginCard("actions");
    DrawActions(*selected->team);
    EndCard();
    return true;
}
} // namespace ppokit::studio
