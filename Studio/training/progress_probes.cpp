// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Progress > Probes: what the blocks of the networks put out and how they learn, and the diagnostics of a team.
 */
#include "training_dashboard_view.hpp"

#include "plot_curve.hpp"
#include "studio_theme.hpp"
#include "view_layout.hpp"

#include "ppokit/editor/number_text.hpp"
#include "ppokit/editor/ppo_help.hpp"

#include <imgui.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <string>

namespace ppokit::studio {
namespace {

/** @brief Digits a sampled value is written with. */
constexpr int ValueDigits = 5;

/** @brief Name of a network of the probes as a choice: "actor" reads "Actor". */
std::string Capitalised(std::string text)
{
    if (!text.empty())
    {
        text[0] = static_cast<char>(std::toupper(static_cast<unsigned char>(text[0])));
    }
    return text;
}

/** @brief What one block put out at a probed update, without averaging across networks or filling gaps. */
void DrawBlockValues(runtime::ProbeRecord const& record)
{
    auto const number = [](double value) { return std::isfinite(value) ? editor::GeneralText(value, ValueDigits) : std::string("missing"); };
    if (!ImGui::BeginTable("probe-values", 5, ImGuiTableFlags_BordersInnerH | ImGuiTableFlags_SizingStretchProp)) return;
    ImGui::TableSetupColumn("Block", ImGuiTableColumnFlags_WidthStretch, 1.6F);
    ImGui::TableSetupColumn("Outputs", ImGuiTableColumnFlags_WidthStretch, 1.F);
    ImGui::TableSetupColumn("Mean / SD", ImGuiTableColumnFlags_WidthStretch, 1.4F);
    ImGui::TableSetupColumn("Range", ImGuiTableColumnFlags_WidthStretch, 1.6F);
    ImGui::TableSetupColumn("Gradient", ImGuiTableColumnFlags_WidthStretch, 1.F);
    ImGui::PushStyleColor(ImGuiCol_Text, FaintText);
    ImGui::TableHeadersRow();
    ImGui::PopStyleColor();
    for (runtime::BlockProbe const& block : record.blocks)
    {
        ImGui::TableNextColumn();
        ImGui::TextWrapped("%s", block.block.c_str());
        ItemTooltip(("Block of type " + block.type).c_str());
        ImGui::TableNextColumn();
        if (block.samples == 0)
        {
            MutedWrapped("No output samples");
            ImGui::TableNextColumn();
            ImGui::TableNextColumn();
        }
        else
        {
            ImGui::TextWrapped("%zu values", block.samples);
            ImGui::TableNextColumn();
            ImGui::TextWrapped("%s / %s", number(block.mean).c_str(), number(block.deviation).c_str());
            ItemTooltip("SD: the standard deviation of the outputs.");
            ImGui::TableNextColumn();
            ImGui::TextWrapped("%s to %s", number(block.minimum).c_str(), number(block.maximum).c_str());
        }
        ImGui::TableNextColumn();
        if (block.hasGradient) ImGui::TextWrapped("%s", number(block.gradientNorm).c_str());
        else MutedWrapped("Not recorded");
        ItemTooltip("Mean L2 norm of the recorded gradients of the block.");
    }
    ImGui::EndTable();
}

} // namespace

void TrainingDashboardView::DrawProbes()
{
    bool const team = DrawTeamDiagnostics();
    std::vector<std::string> const networks = editor::ProbeNetworks(*log_);
    if (networks.empty())
    {
        if (!team) DrawNoProbes();
        return;
    }
    probeNetwork_ = std::min(probeNetwork_, networks.size() - 1);
    std::string const& network = networks[probeNetwork_];
    auto const latest = std::find_if(log_->probes.rbegin(), log_->probes.rend(),
        [&](runtime::ProbeRecord const& record) { return record.network == network; });
    std::string const when = latest != log_->probes.rend() ? "last sampled at update " + std::to_string(latest->update) : std::string();
    BeginCard("blocks", "Blocks of the network", when.c_str(),
        "What each block of the network puts out, sampled now and then during the training: a block that saturates or stops learning shows here.");
    DrawProbeChoices(networks);
    if (latest != log_->probes.rend()) DrawProbeRemarks(*latest);
    DrawProbePlot(network);
    EndCard();
    if (latest == log_->probes.rend() || !FoldLine("Values of each block", nullptr, blockValuesShown_)) return;
    BeginCard("block-values");
    DrawBlockValues(*latest);
    EndCard();
}

void TrainingDashboardView::DrawNoProbes()
{
    double const every = runtime::ValueOf(log_->header.settings, "probe_every").value_or(0.0);
    BeginCard("no-probes");
    if (every > 0.0)
        EmptyState(StudioIcon::Network, "No measurement of the blocks yet", ("This run measures every " + editor::GeneralText(every, ValueDigits) + " updates.").c_str());
    // A setting of the training for a team, a launch setting for one agent.
    else if (EmptyState(StudioIcon::Network, "This run does not measure its blocks",
                 team_ ? "Turn on \"Probe the network blocks\", then train again." : "Turn on Probes in Launch settings, then train again.",
                 {team_ ? "Open the settings" : nullptr, "Training > Settings, in the advanced ones.", EmptyAction::Look::Link, true}))
        settingRequest_ = "probe_every";
    EndCard();
}

void TrainingDashboardView::DrawProbeChoices(std::vector<std::string> const& networks)
{
    std::vector<Segment> choices;
    for (std::string const& network : networks)
        choices.push_back({Capitalised(network), "The network whose blocks are shown.", !editor::CheckProbes(*log_, network).empty()});
    std::vector<Segment> statistics;
    std::size_t chosen = 0;
    for (editor::ProbeStatistic const statistic : editor::ProbeStatistics)
    {
        editor::HelpEntry const* const help = editor::FindHelp(editor::ProbeStatisticName(statistic));
        if (statistic == probeStatistic_) chosen = statistics.size();
        statistics.push_back({help->title, std::string(help->what) + "\n" + help->typical + "\n" + help->advice, false});
    }
    if (std::optional<std::size_t> const clicked = Segments("network", choices, probeNetwork_)) probeNetwork_ = *clicked;
    ContinueLine(SegmentsWidth(statistics), ImGui::GetFontSize());
    if (std::optional<std::size_t> const clicked = Segments("statistic", statistics, chosen)) probeStatistic_ = editor::ProbeStatistics[*clicked];
}

void TrainingDashboardView::DrawProbeRemarks(runtime::ProbeRecord const& record)
{
    auto const checked = std::count_if(record.blocks.begin(), record.blocks.end(),
        [](runtime::BlockProbe const& block) { return block.samples != 0 && block.hasGradient; });
    if (checked == 0)
    {
        StatusLine(editor::Health::Unknown, "No sampled blocks with parameters.");
        return;
    }
    std::string const coverage = std::to_string(checked) + " of " + editor::CountText(record.blocks.size(), "block") + " checked";
    std::vector<editor::ProbeRemark> const remarks = editor::CheckProbes(*log_, record.network);
    if (remarks.empty()) StatusLine(editor::Health::Unknown, "No threshold crossed.", coverage.c_str());
    for (editor::ProbeRemark const& remark : remarks) StatusLine(editor::Health::Watch, remark.message.c_str());
}

void TrainingDashboardView::DrawProbePlot(std::string const& network)
{
    // Gradient sizes span orders of magnitude: a vanishing block must stay visible.
    bool const logarithmic = probeStatistic_ == editor::ProbeStatistic::GradientNorm;
    if (!BeginCurvePlot("##probes", {CurvesHeightInEms, true, logarithmic})) return;
    for (std::string const& block : editor::ProbeBlocks(*log_, network))
    {
        // Preserve gaps and keep isolated observations visible on either side.
        PlotCurve(block.c_str(), editor::ProbeSeries(*log_, network, block, probeStatistic_), ImPlotLineFlags_None,
            ImPlotMarker_Circle, logarithmic);
    }
    EndCurvePlot();
}

} // namespace ppokit::studio
