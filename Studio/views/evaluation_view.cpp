// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file studio/evaluation_view.cpp
 * @brief Drawing of the evaluation suites editor and of their campaigns.
 */
#include "evaluation_view.hpp"

#include "ppokit/artifacts/sha256.hpp"
#include "ppokit/editor/program_failure.hpp"
#include "page_keys.hpp"
#include "plot_curve.hpp"
#include "studio_theme.hpp"
#include "view_layout.hpp"

#include <imgui.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <initializer_list>
#include <limits>
#include <set>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace ppokit::studio {
namespace {

/** @brief A suite name: letters, digits and '_', as the suite file requires. */
constexpr std::size_t NameCapacity = 64;
/** @brief Campaigns of the journal shown for a suite until "Show all", most recent first. */
constexpr std::size_t ShownCampaigns = 5;

void ExplainTerminationRate(std::string const& metric)
{
    if (metric == "success_rate")
        ItemTooltip("Share of the episodes that ended before the time limit, lost ones included.");
}

/** @brief File change marker used to avoid reading the policy or its manifest in every frame. */
std::filesystem::file_time_type FileTime(std::filesystem::path const& file) noexcept
{
    if (file.empty()) return std::filesystem::file_time_type::min();
    std::error_code error;
    return std::filesystem::last_write_time(file, error);
}

/**
 * A match may come from an earlier training. Name both policies instead of claiming it is the current one.
 * @param passed Whether the conditions of the suite were met; nothing when it has none.
 * @param played Update of the agent, left as it is when it is not recorded.
 */
std::string MatchSummary(std::filesystem::path const& file, std::string const& suite, std::optional<bool>& passed, std::uint64_t& played)
{
    std::ifstream input(file);
    if (!input) throw std::runtime_error("Check that the match file is readable.");
    auto const report = nlohmann::json::parse(input);
    if (report.at("suite") != suite) throw std::runtime_error("The match belongs to another suite.");
    auto const& episodes = report.at("episodes");
    if (!episodes.is_array() || episodes.empty()) throw std::runtime_error("The match contains no episodes.");
    auto const& opponent = report.at("opponent");
    auto remaining = static_cast<std::uint64_t>(episodes.size());
    auto count = [&](char const* name, char const* singular) {
        auto const& value = opponent.at(name);
        if (!value.is_number_unsigned() || value.get<std::uint64_t>() > remaining)
            throw std::runtime_error("The match scores disagree with the episode count.");
        auto const games = value.get<std::uint64_t>();
        remaining -= games;
        return std::to_string(games) + " " + (games == 1 ? singular : name);
    };
    auto const wins = count("wins", "win");
    auto const draws = count("draws", "draw");
    auto const losses = count("losses", "loss");
    if (remaining) throw std::runtime_error("Some episodes have no outcome.");
    auto digest = [](nlohmann::json const& value) {
        auto const text = value.get<std::string>();
        if (text.size() != 64 || text.find_first_not_of("0123456789abcdef") != std::string::npos)
            throw std::runtime_error("A policy identifier is invalid.");
        return text;
    };
    auto const agent = digest(report.at("policy_sha256"));
    auto const rival = digest(opponent.at("sha256"));
    std::string const pairing = agent == rival ? "Same policy on both sides (" + agent.substr(0, 10) + ")"
        : "Agent " + agent.substr(0, 10) + " vs " + rival.substr(0, 10);
    std::string const update = report.contains("update") && report.at("update").is_number_unsigned()
        ? " at update " + report.at("update").dump() : std::string();
    if (!update.empty()) played = report.at("update").get<std::uint64_t>();
    if (report.contains("gates") && !report.at("gates").empty()) passed = report.at("passed").get<bool>();
    return wins + ", " + draws + ", " + losses + update + ". " + pairing;
}

/** @brief Width of the name of a rule, in font sizes. */
constexpr float RuleNameInEms = 8.F;

/** @brief The text of a value: "n/a" for NaN (a metric that never applied). */
std::string ValueText(double value)
{
    if (!std::isfinite(value))
    {
        return "n/a";
    }
    char text[32];
    std::snprintf(text, sizeof(text), "%.4g", value);
    return text;
}

/** @brief Display only: the evaluator stores and compares rates as fractions. A target reads as its file gives it. */
std::string MetricText(std::string const& metric, double value, std::vector<schema::EpisodeMetric> const& metrics)
{
    if (!std::isfinite(value)) return "n/a";
    if (editor::IsRateMetric(metric)) return ValueText(value * 100.) + " %";
    if (metric == "mean_length") return ValueText(value) + " steps";
    for (auto const& item : metrics)
        if (!item.unit.empty() && item.name + ".mean" == metric) return ValueText(value) + " " + item.unit;
    return ValueText(value);
}

/** @brief What was measured: a rate in whole percents, as on the other pages, with decimals only to tell it from its target. */
std::string ScoreText(std::string const& metric, double value, std::vector<schema::EpisodeMetric> const& metrics,
    double target = std::numeric_limits<double>::quiet_NaN())
{
    if (!std::isfinite(value) || !editor::IsRateMetric(metric)) return MetricText(metric, value, metrics);
    // 1 above the target, -1 below, 0 when they read the same.
    auto const side = [target](double percent) {
        double const gap = percent - target * 100.;
        return std::abs(gap) < 1e-6 ? 0 : (gap > 0. ? 1 : -1);
    };
    constexpr int MostDecimals = 4;
    int decimals = 0;
    double shown = std::round(value * 100.);
    for (double scale = 10.; std::isfinite(target) && side(shown) != side(value * 100.) && decimals < MostDecimals; scale *= 10.)
    {
        shown = std::round(value * 100. * scale) / scale;
        ++decimals;
    }
    char text[32];
    std::snprintf(text, sizeof(text), "%.*f %%", decimals, shown);
    return text;
}

std::string MetricLabel(std::string const& name, std::vector<schema::EpisodeMetric> const& metrics)
{
    if (name == "success_rate") return "Termination rate, including losses";
    if (name == "truncation_rate") return "Truncation rate";
    if (name == "mean_length") return "Mean episode length";
    if (name == "mean_return") return "Return per episode";
    for (auto const& metric : metrics)
        if (metric.name + (metric.kind == schema::MetricKind::Flag ? ".rate" : ".mean") == name) return metric.label;
    return {};
}

/** @brief One choice per recorded metric. Conditions take precedence over duplicate aggregates. */
struct CampaignMetric final
{
    std::string const& name;
    double value;
    runtime::EvaluationGate const* gate;
};

std::vector<CampaignMetric> CampaignMetrics(runtime::EvaluationRecord const& record)
{
    std::vector<CampaignMetric> choices;
    std::set<std::string_view> names;
    choices.reserve(record.gates.size() + record.metrics.size());
    for (auto const& gate : record.gates)
        if (names.insert(gate.metric).second) choices.push_back({gate.metric, gate.value, &gate});
    for (auto const& item : record.metrics)
        if (names.insert(item.first).second) choices.push_back({item.first, item.second, nullptr});
    return choices;
}

std::string Shortfall(std::string const& metric, bool atLeast, double threshold, double value,
    std::vector<schema::EpisodeMetric> const& metrics)
{
    if (!std::isfinite(value)) return metric + " n/a";
    return metric + (atLeast ? " below " : " above ") + MetricText(metric, threshold, metrics);
}

/** @brief "passed", or the first condition that failed in plain words. */
std::string CampaignResult(runtime::EvaluationRecord const& campaign, std::vector<schema::EpisodeMetric> const& metrics)
{
    if (campaign.passed)
    {
        return campaign.gates.empty() ? "No pass conditions" : "passed";
    }
    std::string reason;
    std::size_t others = 0;
    for (runtime::EvaluationGate const& gate : campaign.gates)
    {
        if (gate.passed)
        {
            continue;
        }
        if (reason.empty())
        {
            reason = Shortfall(gate.metric, gate.comparison == ">=", gate.threshold, gate.value, metrics);
        }
        else
        {
            ++others;
        }
    }
    if (reason.empty())
    {
        return "failed";
    }
    return "failed: " + reason + (others == 0 ? "" : " (+" + std::to_string(others) + " more)");
}

/** @brief A numeric target alone says nothing about which episodes failed. */
std::string ReportResult(eval::EvaluationReport const& report, bool hasFlags,
    std::vector<schema::EpisodeMetric> const& metrics)
{
    if (report.gates.empty()) return "No pass conditions";
    if (report.Passed())
    {
        return "passed";
    }
    for (auto const& gate : report.gates)
    {
        if (!gate.passed)
        {
            return (hasFlags ? "failed: " : "")
                + Shortfall(gate.gate.metric, gate.gate.comparison == eval::Comparison::GreaterOrEqual,
                    gate.gate.threshold, gate.value, metrics);
        }
    }
    return "failed";
}

editor::Health PassHealth(bool passed)
{
    return passed ? editor::Health::Good : editor::Health::Watch;
}

/** @brief Never plot an earlier target under the latest campaign's rules. */
bool SameConditions(std::vector<runtime::EvaluationGate> const& a, std::vector<runtime::EvaluationGate> const& b)
{
    return std::equal(a.begin(), a.end(), b.begin(), b.end(), [](auto const& left, auto const& right) {
        return left.metric == right.metric && left.comparison == right.comparison && left.threshold == right.threshold;
    });
}

editor::Series TrainingHistory(std::vector<runtime::EvaluationRecord const*> const& campaigns, CampaignMetric const& metric)
{
    if (!ImPlot::GetCurrentContext() || campaigns.size() < 2) return {};
    auto const& latest = *campaigns.front();
    double const scale = editor::IsRateMetric(metric.name) ? 100. : 1.;
    editor::Series history;
    std::size_t measured = 0;
    // Keep the summary cheap on long runs. The full journal remains available in the table.
    constexpr std::size_t limit = 128;
    for (auto const* campaign : campaigns)
    {
        double const update = static_cast<double>(campaign->update);
        if (history.updates.size() == limit || (!history.updates.empty() && update >= history.updates.back())
            || campaign->episodes != latest.episodes || !SameConditions(campaign->gates, latest.gates)
            || !SameConditions(campaign->goal, latest.goal)) break;
        double value = std::numeric_limits<double>::quiet_NaN();
        if (metric.gate)
        {
            for (auto const& item : campaign->gates)
                if (item.metric == metric.name) { value = item.value; break; }
        }
        else
        {
            for (auto const& item : campaign->metrics)
                if (item.first == metric.name) { value = item.second; break; }
        }
        history.updates.push_back(update);
        value *= scale;
        if (std::isfinite(value)) ++measured;
        else value = std::numeric_limits<double>::quiet_NaN();
        history.values.push_back(value);
    }
    if (measured < 2) return {};
    std::reverse(history.updates.begin(), history.updates.end());
    std::reverse(history.values.begin(), history.values.end());
    return history;
}

/** @brief Swaps elements `index` and `index + offset` when both exist. */
template<typename Item>
void Move(std::vector<Item>& items, std::size_t index, int offset)
{
    std::size_t const other = index + static_cast<std::size_t>(offset);
    if (offset < 0 && index == 0)
    {
        return;
    }
    if (other < items.size())
    {
        std::swap(items[index], items[other]);
    }
}

/** @brief Middle of the item just drawn. */
ImVec2 ItemCenter()
{
    ImVec2 const minimum = ImGui::GetItemRectMin();
    ImVec2 const maximum = ImGui::GetItemRectMax();
    return ImVec2((minimum.x + maximum.x) * 0.5F, (minimum.y + maximum.y) * 0.5F);
}

/** @brief Opens the rules of a suite: a row each, what it is about on the left. Closed by ImGui::EndTable. */
bool BeginRules()
{
    bool const stacked = ImGui::GetContentRegionAvail().x < 30.F * ImGui::GetFontSize();
    if (!ImGui::BeginTable("rules", stacked ? 1 : 2, ImGuiTableFlags_BordersInnerH | ImGuiTableFlags_SizingFixedFit))
    {
        return false;
    }
    if (!stacked) ImGui::TableSetupColumn("Rule", ImGuiTableColumnFlags_WidthFixed, ImGui::GetFontSize() * RuleNameInEms);
    ImGui::TableSetupColumn("Values", ImGuiTableColumnFlags_WidthStretch);
    return true;
}

/** @brief Starts the row of a rule and leaves the cursor where its values are drawn. */
void RuleLabel(char const* label)
{
    ImGui::TableNextRow();
    ImGui::TableNextColumn();
    ImGui::AlignTextToFramePadding();
    ImGui::TextColored(MutedText, "%s", label);
    ImGui::TableNextColumn();
}

/** @brief True when the next item of `width` still fits on the line of the last one. */
bool FitsOnTheLine(float width)
{
    float const lineEnd = ImGui::GetCursorScreenPos().x + ImGui::GetContentRegionAvail().x;
    return ImGui::GetItemRectMax().x + ImGui::GetStyle().ItemSpacing.x + width <= lineEnd;
}

float ControlWidth(char const* label)
{
    return ImGui::CalcTextSize(label).x + 2.F * ImGui::GetStyle().FramePadding.x;
}

} // namespace

EvaluationView::EvaluationView(std::filesystem::path folder, std::filesystem::path checkpoints,
    std::vector<schema::EpisodeMetric> metrics, std::vector<schema::PolicyReference> const& references)
    : document_(std::move(folder), std::move(metrics)), checkpoints_(std::move(checkpoints))
{
    for (auto const& ref : references)
        if (ref.role == "HISTORICAL_BEST") historicalBest_ = ref;
    // Opens on the suite that follows the training, else on the first one.
    std::vector<editor::EditableSuite> const& suites = document_.Suites();
    for (std::size_t index = suites.size(); index-- > 0;)
        if (suites[index].duringTraining) selected_ = index;
}

bool EvaluationView::Save()
{
    if (!editingAllowed_)
    {
        status_ = "Stop the active run before saving evaluation suites.";
        statusIsError_ = true;
        return false;
    }
    std::string error;
    bool const saved = document_.Save(error);
    statusIsError_ = !saved;
    status_ = saved ? "Suites saved." : error;
    return saved;
}

void EvaluationView::Revert()
{
    if (!editingAllowed_)
    {
        status_ = "Stop the active run before reverting evaluation suites.";
        statusIsError_ = true;
        return;
    }
    try
    {
        document_.Revert();
    }
    catch (std::exception const& error)
    {
        status_ = "Cannot reload: " + editor::PlainReason(error.what());
        statusIsError_ = true;
        return;
    }
    bool const settings = settingsShown_;
    RefreshResults();
    settingsShown_ = settings;
    selected_ = std::min(selected_, document_.Suites().empty() ? 0 : document_.Suites().size() - 1);
    status_ = "Reloaded from the files.";
    statusIsError_ = false;
}

void EvaluationView::RefreshResults() noexcept
{
    settingsShown_ = false;
    bestSuite_.clear();
    evaluationFile_.clear();
    matchFile_.clear();
}

bool EvaluationView::TakeMetricsRequest() noexcept
{
    return std::exchange(metricsAsked_, false);
}

std::optional<std::size_t> EvaluationView::TakeWatchRequest() noexcept
{
    return std::exchange(watchRequest_, std::nullopt);
}

std::string const& EvaluationView::SavedDigest() const noexcept
{
    static std::string const empty;
    return savedEvaluation_ ? savedEvaluation_->digest : empty;
}

std::optional<editor::ExportAction> EvaluationView::TakeExportRequest() noexcept
{
    return std::exchange(exportAsked_, std::nullopt);
}

std::string EvaluationView::SelectedSuite() const
{
    return selected_ < document_.Suites().size() ? document_.Suites()[selected_].name : std::string();
}

void EvaluationView::SelectSuite(std::string const& name) noexcept
{
    std::vector<editor::EditableSuite> const& suites = document_.Suites();
    auto const suite = std::find_if(suites.begin(), suites.end(),
        [&name](editor::EditableSuite const& candidate) { return candidate.name == name; });
    if (suite != suites.end())
    {
        historyMetric_.clear();
        selected_ = static_cast<std::size_t>(suite - suites.begin());
    }
}

bool EvaluationView::Draw(runtime::RunLog const* journal, bool canEvaluate, std::string const& whyNot)
{
    hotspots_ = {};
    bool evaluate = false;
    bool const save = editingAllowed_ && SavePressed();
    if (BeginViewColumn("evaluation"))
    {
        evaluate = DrawHeader(canEvaluate, whyNot);
        if (auto const action = DrawExportButtons(&hotspots_)) exportAsked_ = action;
        ImGui::Separator();
        DrawSuiteTabs();
        if (document_.Suites().empty())
        {
            MutedWrapped("No test yet. \"+ Add suite\" creates one: how many games to play, and what to reach.");
        }
        else
        {
            selected_ = std::min(selected_, document_.Suites().size() - 1);
            editor::EditableSuite& suite = document_.Suite(selected_);
            auto const& style = ImGui::GetStyle();
            float const tabs = ControlWidth("Results") + ControlWidth("Suite settings") + style.ItemSpacing.x;
            if (FitsOnTheLine(tabs))
                ImGui::SameLine(ImGui::GetCursorPosX() + ImGui::GetContentRegionAvail().x - tabs);
            if (ToggleChip("Results", !settingsShown_, "Review the recorded results for this suite."))
                settingsShown_ = false;
            hotspots_.results = ItemCenter();
            ContinueLine(ControlWidth("Suite settings"));
            if (ToggleChip("Suite settings", settingsShown_, "Choose the episodes, pass conditions and BEST criteria."))
                settingsShown_ = true;
            hotspots_.settings = ItemCenter();
            ImGui::Separator();
            DrawVerdict();
            if (settingsShown_)
            {
                ImGui::BeginDisabled(!editingAllowed_);
                DrawRules(suite);
                ImGui::EndDisabled();
            }
            else DrawResults(suite, journal, whyNot);
            ApplySuiteChange();
        }
    }
    EndViewColumn();
    if (save && document_.Dirty()) Save();
    return evaluate;
}

bool EvaluationView::DrawHeader(bool canEvaluate, std::string const& whyNot)
{
    std::string note;
    bool const dirty = document_.Dirty();
    if (!editingAllowed_)
    {
        note = ReadOnlyWhileRunning;
    }
    else if (dirty)
    {
        note = "Unsaved changes";
    }
    else if (!statusIsError_)
    {
        note = status_;
    }
    bool const changed = editingAllowed_ && dirty;
    std::string const help = "Play this suite " + (opponent_.empty() ? "with the trained agent" : "against " + opponent_)
        + ". Unsaved changes are saved first.";
    std::initializer_list<ViewAction> const actions{
        {"Evaluate now",
            whyNot.empty() ? help.c_str() : whyNot.c_str(),
            canEvaluate && !document_.Suites().empty()},
        {"Revert", "Drop the unsaved changes and read the files again.", changed},
        {"Save", "Write the suites (Ctrl+S); a suite ppokit-run would refuse is not saved.", changed, true}};
    float width = ImGui::CalcTextSize(note.c_str()).x;
    for (auto const& button : actions) width += ControlWidth(button.label) + ImGui::GetStyle().ItemSpacing.x;
    bool const wrap = !note.empty() && width > ImGui::GetContentRegionAvail().x;
    auto const action = ViewHeader("Evaluation",
        "Plays the trained agent on games it never trained on, and checks what it reaches.",
        actions, note.empty() || wrap ? nullptr : note.c_str());
    if (wrap) MutedWrapped(note.c_str());
    if (action == std::optional<std::size_t>(1))
    {
        Revert();
    }
    else if (action == std::optional<std::size_t>(2))
    {
        Save();
    }
    if (statusIsError_ && !status_.empty())
    {
        StatusLine(editor::Health::Watch, "The suites were not saved.", status_.c_str());
    }
    return action == std::optional<std::size_t>(0);
}

void EvaluationView::DrawSuiteTabs()
{
    ImGuiStyle const& style = ImGui::GetStyle();
    for (std::size_t index = 0; index < document_.Suites().size(); ++index)
    {
        editor::EditableSuite const& suite = document_.Suites()[index];
        std::string const label = suite.name + "###suite-" + std::to_string(index);
        float const width = ImGui::CalcTextSize(suite.name.c_str()).x + style.FramePadding.x * 2.F;
        if (index > 0 && FitsOnTheLine(width))
        {
            ImGui::SameLine();
        }
        std::string const help = suite.duringTraining
            ? "Runs during training, every " + std::to_string(suite.everyUpdates) + " updates, and on demand."
            : "Runs on demand only (Evaluate now).";
        if (ToggleChip(label.c_str(), index == selected_, help.c_str()))
        {
            historyMetric_.clear();
            selected_ = index;
        }
    }
    char const* const add = "+ Add suite";
    if (!document_.Suites().empty() && FitsOnTheLine(ImGui::CalcTextSize(add).x + style.FramePadding.x * 2.F))
    {
        ImGui::SameLine();
    }
    ImGui::BeginDisabled(!editingAllowed_);
    if (ImGui::Button(add))
    {
        selected_ = document_.Add();
        settingsShown_ = true;
        historyMetric_.clear();
    }
    hotspots_.addSuite = ItemCenter();
    ImGui::EndDisabled();
    ItemTooltip("Ten seeds, one episode each. Choose what an agent must reach to pass.");
}

std::optional<editor::ExportAction> EvaluationView::DrawExportButtons(Hotspots* hotspots)
{
    using Action = editor::ExportAction;
    std::optional<Action> selected;
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted("Policy");
    ContinueLine(ImGui::CalcTextSize("Export").x + ImGui::GetStyle().FramePadding.x * 2.F);
    if (ImGui::Button("Export")) ImGui::OpenPopup("export-format");
    if (hotspots) hotspots->exportMenu = ItemCenter();
    ItemTooltip("Save a trained actor as C99 or ONNX.");
    ImGui::SetNextWindowPos({ImGui::GetItemRectMin().x, ImGui::GetItemRectMax().y}, ImGuiCond_Appearing);
    if (ImGui::BeginPopup("export-format"))
    {
        if (ImGui::MenuItem("C99")) selected = Action::ExportC99;
        if (hotspots) hotspots->exportC99 = ItemCenter();
        ItemTooltip("Save the actor, its C test and a memory and computation report.");
        if (ImGui::MenuItem("ONNX")) selected = Action::ExportOnnx;
        if (hotspots) hotspots->exportOnnx = ItemCenter();
        ItemTooltip("Save an ONNX model for inference.");
        ImGui::EndPopup();
    }
    ContinueLine(ImGui::CalcTextSize("Import ONNX").x + ImGui::GetStyle().FramePadding.x * 2.F);
    if (ImGui::Button("Import ONNX")) selected = Action::ImportOnnx;
    if (hotspots) hotspots->importOnnx = ItemCenter();
    ItemTooltip("Check an ONNX model against this project and save a separate PPOKit policy.");
    return selected;
}

void EvaluationView::DrawResults(editor::EditableSuite const& suite, runtime::RunLog const* journal, std::string const& whyNot)
{
    auto const file = eval::EvaluationReportPath(checkpoints_, suite.name);
    if (file.empty())
    {
        MutedWrapped("The results are filed under the name of the suite: give it a valid name first.");
        return;
    }
    std::vector<runtime::EvaluationRecord const*> campaigns;
    if (journal != nullptr)
    {
        for (auto record = journal->evaluations.rbegin(); record != journal->evaluations.rend(); ++record)
        {
            if (record->suite == suite.name)
            {
                campaigns.push_back(&*record);
            }
        }
    }
    if (document_.Dirty()) MutedWrapped("Recorded results use the conditions in effect when the agent was tested.");
    RefreshBest(suite.name);
    RefreshMatch(suite.name);
    std::uint64_t const newest = campaigns.empty() ? 0 : campaigns.front()->update;
    // "Evaluate now" plays this match when an opponent is chosen: its result then comes first.
    bool const matchFirst = match_.update >= newest && matchTime_ > FileTime(file);
    if (matchFirst) DrawFixedOpponent();
    DrawSavedEvaluation(file, suite.name, newest);
    if (!campaigns.empty()) DrawTrainingSummary(campaigns);
    DrawBest(suite);
    if (!matchFirst) DrawFixedOpponent();
    if (campaigns.empty())
    {
        if (match_.summary.empty() && matchError_.empty() && !savedEvaluation_ && evaluationError_.empty() && bestError_.empty()
            && !best_ && !(historicalBest_ && historicalBest_->suite == suite.name))
            StatusLine(editor::Health::Unknown, "Not played yet.",
                whyNot.empty() ? "Choose Evaluate now to run this suite." : whyNot.c_str());
    }
    else
    {
        DrawCampaigns(campaigns);
    }
    if (ImGui::TextLink("Read the results again")) RefreshResults();
}

void EvaluationView::RefreshMatch(std::string const& suite)
{
    auto const file = checkpoints_ / ("match_" + suite + ".json");
    std::error_code error;
    auto const time = std::filesystem::last_write_time(file, error);
    if (file != matchFile_ || time != matchTime_)
    {
        matchFile_ = file;
        matchTime_ = time;
        matchError_.clear();
        match_ = {};
        if (!error)
        {
            try { match_.summary = MatchSummary(file, suite, match_.passed, match_.update); }
            catch (std::exception const& failure) { matchError_ = failure.what(); }
        }
        else if (error != std::errc::no_such_file_or_directory) matchError_ = error.message();
    }
}

void EvaluationView::DrawFixedOpponent()
{
    if (!match_.summary.empty())
        StatusLine(match_.passed ? PassHealth(*match_.passed) : editor::Health::Unknown,
            !match_.passed ? "Fixed opponent" : *match_.passed ? "Fixed opponent: passed" : "Fixed opponent: conditions not met",
            match_.summary.c_str());
    else if (!matchError_.empty())
        StatusLine(editor::Health::Watch, "The last match cannot be read. Evaluate again.", matchError_.c_str());
}

void EvaluationView::DrawTrainingSummary(std::vector<runtime::EvaluationRecord const*> const& campaigns)
{
    auto const& latest = *campaigns.front();
    auto const& metrics = document_.Metrics();
    auto const& gates = latest.gates;
    auto const detail = "update " + std::to_string(latest.update) + " \xC2\xB7 " + std::to_string(latest.episodes) + " episodes";
    auto const verdict = "During training: " + CampaignResult(latest, metrics);
    StatusLine(gates.empty() ? editor::Health::Unknown : PassHealth(latest.passed), verdict.c_str(), detail.c_str());

    // Default to the first missed condition. Measurement-only campaigns have no target.
    auto const choices = CampaignMetrics(latest);
    if (choices.empty()) return;
    std::size_t selected = 0;
    for (std::size_t i = 0; i < choices.size(); ++i)
    {
        if (choices[i].name == historyMetric_) { selected = i; break; }
        if (choices[i].gate && !choices[i].gate->passed && (!choices[selected].gate || choices[selected].gate->passed))
            selected = i;
    }
    if (choices.size() > 1)
    {
        ImGui::SetNextItemWidth(std::min(ImGui::GetContentRegionAvail().x, 18.F * ImGui::GetFontSize()));
        if (ImGui::BeginCombo("##history-metric", choices[selected].name.c_str()))
        {
            for (std::size_t i = 0; i < choices.size(); ++i)
            {
                if (ImGui::Selectable(choices[i].name.c_str(), i == selected))
                {
                    selected = i;
                    historyMetric_ = choices[i].name;
                }
                if (!choices[i].gate && !hotspots_.firstMeasurement.y) hotspots_.firstMeasurement = ItemCenter();
            }
            ImGui::EndCombo();
        }
        else hotspots_.metricSelector = ItemCenter();
    }
    else ImGui::TextWrapped("%s", choices[selected].name.c_str());
    auto const& metric = choices[selected].name;
    ExplainTerminationRate(metric);
    auto const label = MetricLabel(metric, metrics);
    if (!label.empty() && label != metric && FitsOnTheLine(ImGui::CalcTextSize(label.c_str()).x))
    {
        ImGui::SameLine();
        ImGui::AlignTextToFramePadding();
        MutedWrapped(label.c_str());
    }
    auto const* gate = choices[selected].gate;
    double const value = choices[selected].value;
    editor::Series const history = TrainingHistory(campaigns, choices[selected]);
    bool const chart = !history.values.empty();
    bool const sideBySide = chart && ImGui::GetContentRegionAvail().x >= 38.F * ImGui::GetFontSize();
    if (sideBySide)
    {
        if (!ImGui::BeginTable("training-summary", 2, ImGuiTableFlags_BordersInnerV)) return;
        ImGui::TableSetupColumn("Result", ImGuiTableColumnFlags_WidthStretch, 1.F);
        ImGui::TableSetupColumn("History", ImGuiTableColumnFlags_WidthStretch, 1.8F);
        ImGui::TableNextColumn();
    }
    ImGui::PushTextWrapPos(0.F);
    TitleText((gate ? ScoreText(metric, value, metrics, gate->threshold) : ScoreText(metric, value, metrics)).c_str(), 1.8F);
    ImGui::PopTextWrapPos();
    if (gate)
    {
        auto const color = HealthColor(PassHealth(gate->passed));
        ImGui::PushStyleColor(ImGuiCol_Text, color);
        ImGui::TextWrapped("Target %s %s", gate->comparison.c_str(), MetricText(metric, gate->threshold, metrics).c_str());
        ImGui::PopStyleColor();
    }
    if (!latest.goal.empty())
        MutedWrapped(latest.goalReached ? "Training goal reached" : "Training goal not yet reached");
    if (sideBySide) ImGui::TableNextColumn();
    if (chart)
    {
        MutedWrapped("Training history");
        ItemTooltip("Most recent campaigns with the same conditions and episode count. Training stages can vary.");
        if (ImPlot::BeginPlot("##training-history", ImVec2(-1.F, ImGui::GetFontSize() * 8.F),
                ImPlotFlags_NoLegend | ImPlotFlags_NoMenus))
        {
            ImPlot::SetupAxes("update", nullptr, ImPlotAxisFlags_AutoFit, ImPlotAxisFlags_AutoFit);
            bool const rate = editor::IsRateMetric(metric);
            if (rate) ImPlot::SetupAxisFormat(ImAxis_Y1, "%.4g %%");
            if (gate && std::isfinite(gate->threshold))
            {
                double const threshold = gate->threshold * (rate ? 100. : 1.);
                double const bounds[] = {history.updates.front(), history.updates.back()};
                double const levels[] = {threshold, threshold};
                ImPlot::SetNextLineStyle(HealthColor(PassHealth(gate->passed)));
                ImPlot::PlotLine("Target", bounds, levels, 2);
            }
            ImPlot::SetNextLineStyle(PrimaryAccent);
            PlotCurve("Observed", history, ImPlotLineFlags_None, ImPlotMarker_Circle);
            ImPlot::EndPlot();
        }
    }
    if (sideBySide) ImGui::EndTable();
}

void EvaluationView::DrawCampaigns(std::vector<runtime::EvaluationRecord const*> const& campaigns)
{
    bool const anyGoal = std::any_of(campaigns.begin(), campaigns.end(),
        [](runtime::EvaluationRecord const* campaign) { return !campaign->goal.empty(); });
    // Keep each record's own targets, including older campaigns with different gates.
    SectionHeader("Training campaigns", "latest first");
    if (ImGui::BeginTable("evaluation-campaigns", anyGoal ? 4 : 3, ImGuiTableFlags_BordersInnerH))
    {
        ImGui::TableSetupColumn("Campaign", ImGuiTableColumnFlags_WidthStretch, 1.2F);
        ImGui::TableSetupColumn("Conditions", ImGuiTableColumnFlags_WidthStretch, 2.5F);
        if (anyGoal) ImGui::TableSetupColumn("Goal", ImGuiTableColumnFlags_WidthStretch, 0.9F);
        ImGui::TableSetupColumn("Result", ImGuiTableColumnFlags_WidthStretch, 2.F);
        ImGui::PushStyleColor(ImGuiCol_Text, MutedText);
        ImGui::TableHeadersRow();
        ImGui::PopStyleColor();
        std::size_t const shown = allCampaignsShown_ ? campaigns.size() : std::min(campaigns.size(), ShownCampaigns);
        for (std::size_t row = 0; row < shown; ++row)
        {
            DrawCampaignRow(*campaigns[row], anyGoal);
        }
        ImGui::EndTable();
    }
    if (campaigns.size() <= ShownCampaigns)
    {
        return;
    }
    std::string const label = allCampaignsShown_
        ? std::string("Show the latest campaigns only###all-campaigns")
        : "Show all " + std::to_string(campaigns.size()) + " campaigns###all-campaigns";
    if (ImGui::TextLink(label.c_str()))
    {
        allCampaignsShown_ = !allCampaignsShown_;
    }
    ContinueLine(ImGui::CalcTextSize("Read the results again").x);
}

void EvaluationView::DrawCampaignRow(runtime::EvaluationRecord const& campaign, bool withGoal)
{
    ImGui::TableNextRow();
    ImGui::TableNextColumn();
    ImGui::TextWrapped("update %s", std::to_string(campaign.update).c_str());
    if (best_ && best_->update == campaign.update)
    {
        ContinueLine(ImGui::CalcTextSize("BEST").x);
        ImGui::TextColored(PrimaryAccent, "BEST");
        ItemTooltip("The policy of this update is the BEST of the suite.");
    }
    else if (campaign.promoted)
    {
        ContinueLine(ImGui::CalcTextSize("was BEST").x);
        ImGui::TextColored(FaintText, "was BEST");
        ItemTooltip("This campaign made its policy the BEST; a later one replaced it.");
    }
    ImGui::TableNextColumn();
    for (runtime::EvaluationGate const& gate : campaign.gates)
    {
        ImGui::PushStyleColor(ImGuiCol_Text, gate.passed ? ImGui::GetStyleColorVec4(ImGuiCol_Text) : HealthColor(editor::Health::Watch));
        ImGui::TextWrapped("%s  %s  (%s %s)", gate.metric.c_str(),
            ScoreText(gate.metric, gate.value, document_.Metrics(), gate.threshold).c_str(), gate.comparison.c_str(),
            MetricText(gate.metric, gate.threshold, document_.Metrics()).c_str());
        ImGui::PopStyleColor();
        ExplainTerminationRate(gate.metric);
    }
    if (withGoal)
    {
        ImGui::TableNextColumn();
        if (!campaign.goal.empty())
        {
            ImGui::PushStyleColor(ImGuiCol_Text, campaign.goalReached ? HealthColor(editor::Health::Good) : MutedText);
            ImGui::TextWrapped("%s", campaign.goalReached ? "reached" : "not yet");
            ImGui::PopStyleColor();
        }
    }
    ImGui::TableNextColumn();
    ImGui::PushStyleColor(ImGuiCol_Text, campaign.gates.empty() ? MutedText : HealthColor(PassHealth(campaign.passed)));
    ImGui::TextWrapped("%s", CampaignResult(campaign, document_.Metrics()).c_str());
    ImGui::PopStyleColor();
}

void EvaluationView::DrawRules(editor::EditableSuite& suite)
{
    if (!BeginRules())
    {
        return;
    }
    RuleLabel("Play");
    DrawCampaign(suite);
    RuleLabel("Pass if");
    DrawGates(suite);
    RuleLabel("During training");
    DrawTraining(suite);
    RuleLabel("Keep as BEST");
    DrawRanking(suite);
    RuleLabel("Name");
    char name[NameCapacity];
    std::snprintf(name, sizeof(name), "%s", suite.name.c_str());
    ImGui::SetNextItemWidth(std::min(ImGui::GetFontSize() * 14.F, ImGui::GetContentRegionAvail().x));
    if (ImGui::InputText("##suite-name", name, sizeof(name)))
    {
        suite.name = name;
    }
    ItemTooltip("The file is eval/<name>.json; letters, digits and '_'.");
    ContinueLine(ControlWidth("Duplicate"));
    // Applied by Draw at the end of the frame: the suite is still being drawn.
    if (ImGui::Button("Duplicate")) suiteChange_ = SuiteChange::Duplicate;
    ItemTooltip("A copy of this suite, under a free name.");
    ContinueLine(ControlWidth("Remove"));
    if (ImGui::Button("Remove")) suiteChange_ = SuiteChange::Remove;
    ItemTooltip("Remove this suite; its file is deleted at the next Save.");
    ImGui::EndTable();
}

void EvaluationView::ApplySuiteChange()
{
    if (suiteChange_ != SuiteChange::None) historyMetric_.clear();
    if (suiteChange_ == SuiteChange::Duplicate)
    {
        selected_ = document_.Duplicate(selected_);
    }
    else if (suiteChange_ == SuiteChange::Remove)
    {
        document_.Remove(selected_);
        selected_ = selected_ == 0 ? 0 : selected_ - 1;
    }
    suiteChange_ = SuiteChange::None;
}

void EvaluationView::DrawVerdict()
{
    std::string const problem = document_.Problem(selected_);
    if (!problem.empty())
    {
        StatusLine(editor::Health::Watch, "This suite cannot run.", problem.c_str());
        ImGui::Spacing();
    }
}

void EvaluationView::DrawCampaign(editor::EditableSuite& suite)
{
    FillInSentence sentence;
    if (!suite.seedList.empty())
    {
        std::string const listed = "the " + std::to_string(suite.seedList.size()) + " seeds listed in the file,";
        sentence.Text(listed.c_str());
    }
    else
    {
        int count = static_cast<int>(suite.seedCount);
        if (sentence.Whole("##seeds", count, 4.F))
        {
            suite.seedCount = static_cast<std::size_t>(std::max(count, 1));
        }
        ItemTooltip("Number of seeds: the environment is created once per seed.");
        sentence.Text("seeds from");
        int first = static_cast<int>(std::min<std::uint32_t>(suite.firstSeed, INT32_MAX));
        if (sentence.Whole("##first-seed", first, 6.F))
        {
            suite.firstSeed = static_cast<std::uint32_t>(std::max(first, 0));
        }
        ItemTooltip("Seeds training never uses: the episodes are new to the policy.");
        sentence.Text(",");
    }
    int episodes = static_cast<int>(suite.episodesPerSeed);
    if (sentence.Whole("##episodes", episodes, 3.5F))
    {
        suite.episodesPerSeed = static_cast<std::size_t>(std::max(episodes, 1));
    }
    ItemTooltip("Episodes per seed. The environment is created once per seed; each episode knows its place in the "
                "campaign, so the starts can be spread over it.");
    std::string const total = "game(s) each: " + std::to_string(suite.Seeds().size() * suite.episodesPerSeed) + " in all.";
    sentence.Text(total.c_str());
    if (!suite.seedList.empty() && sentence.Link("Use a range"))
    {
        suite.firstSeed = suite.seedList.front();
        suite.seedCount = suite.seedList.size();
        suite.seedList.clear();
    }
    if (!suite.seedList.empty())
    {
        ItemTooltip("Replace the list by consecutive seeds from its first one.");
    }
}

void EvaluationView::DrawConditions(FillInSentence& sentence, char const* id, std::vector<editor::EditableGate>& conditions,
    bool afterOthers)
{
    static char const* const Comparisons[] = {"is at least", "is at most"};
    std::vector<std::string> const& names = document_.MetricNames();
    std::vector<char const*> labels;
    labels.reserve(names.size());
    for (std::string const& name : names)
    {
        labels.push_back(name.c_str());
    }
    ImGui::PushID(id);
    std::size_t removed = conditions.size();
    for (std::size_t index = 0; index < conditions.size(); ++index)
    {
        editor::EditableGate& gate = conditions[index];
        ImGui::PushID(static_cast<int>(index));
        if (index > 0 || afterOthers)
        {
            sentence.Text("and");
        }
        // A metric the task no longer has shows an empty selector; the status line above names it.
        int metric = static_cast<int>(std::find(names.begin(), names.end(), gate.metric) - names.begin());
        metric = metric == static_cast<int>(names.size()) ? -1 : metric;
        if (sentence.Choice("##metric", metric, labels.data(), static_cast<int>(labels.size()), 11.F))
        {
            gate.metric = names[static_cast<std::size_t>(metric)];
        }
        ExplainTerminationRate(gate.metric);
        int comparison = gate.atLeast ? 0 : 1;
        if (sentence.Choice("##comparison", comparison, Comparisons, 2, 7.5F))
        {
            gate.atLeast = comparison == 0;
        }
        sentence.Number("##threshold", gate.threshold, "%.4g", 5.F);
        if (editor::IsRateMetric(gate.metric))
        {
            ItemTooltip("Enter a fraction between 0 and 1, for example 0.8 for 80 %.");
            sentence.Text(("(" + MetricText(gate.metric, gate.threshold, document_.Metrics()) + ")").c_str());
        }
        if (sentence.Button("x"))
        {
            removed = index;
        }
        ItemTooltip("Remove this condition");
        ImGui::PopID();
    }
    if (removed < conditions.size())
    {
        conditions.erase(conditions.begin() + static_cast<std::ptrdiff_t>(removed));
    }
    // A metric takes one condition: the link offers one that has none yet, and goes when they all have.
    auto const free = std::find_if(names.rbegin(), names.rend(), [&conditions](std::string const& name) {
        return std::none_of(conditions.begin(), conditions.end(),
            [&name](editor::EditableGate const& gate) { return gate.metric == name; });
    });
    if (free != names.rend())
    {
        if (sentence.Link("+ condition"))
        {
            conditions.push_back({*free, true, 0.9});
        }
        ItemTooltip("m.rate: share of episodes where the flag m is set; m.mean: mean of m over the "
                    "episodes where it applies.");
    }
    ImGui::PopID();
}

void EvaluationView::DrawGates(editor::EditableSuite& suite)
{
    FillInSentence sentence;
    if (suite.gates.empty())
    {
        sentence.Text("Always: it only measures.");
    }
    DrawConditions(sentence, "gates", suite.gates, false);
    if (sentence.Link("Metrics"))
    {
        metricsAsked_ = true;
    }
    ItemTooltip("What the conditions can use. The environment library measures them at the end of each episode: "
                "to judge something else, add a metric to task.json and compute it in the library.");
    // A task with flags of its own can say what a success is: this one passes an agent that loses.
    if (document_.HasFlag() && std::any_of(suite.gates.begin(), suite.gates.end(),
            [](editor::EditableGate const& gate) { return gate.metric == "success_rate"; }))
    {
        MutedWrapped("success_rate also counts a lost game as a success.");
    }
}

void EvaluationView::DrawTraining(editor::EditableSuite& suite)
{
    FillInSentence sentence;
    sentence.Checkbox("Run it every", suite.duringTraining);
    ItemTooltip("A campaign every N updates and after the last one, on the policy just saved. "
                "Unchecked, the suite runs on demand only.");
    if (!suite.duringTraining)
    {
        sentence.Text("N updates.");
        return;
    }
    int every = static_cast<int>(suite.everyUpdates);
    if (sentence.Whole("##every", every, 4.F))
    {
        suite.everyUpdates = static_cast<std::size_t>(std::max(every, 1));
    }
    sentence.Text("updates.");
    FillInSentence goal;
    goal.Text("Goal reached when it passes");
    ItemTooltip("Only a training started with --until-passed, or a curriculum that waits for this test, stops there. "
                "The others go on to their last update.");
    DrawConditions(goal, "goal", suite.goal, true);
}

void EvaluationView::DrawRanking(editor::EditableSuite& suite)
{
    FillInSentence sentence;
    if (suite.ranking.empty())
    {
        sentence.Text("Never.");
    }
    else
    {
        sentence.Text("When it passes and is better on:");
        std::string order;
        for (editor::EditableRank const& rank : suite.ranking)
        {
            order += (order.empty() ? "" : " \xC2\xB7 ") + rank.metric + (rank.higher ? " \xE2\x86\x91" : " \xE2\x86\x93");
        }
        PushMonoFont();
        sentence.Text(order.c_str());
        PopMonoFont();
    }
    if (sentence.Link(rankingShown_ ? "Done###change-ranking" : "Change###change-ranking"))
    {
        rankingShown_ = !rankingShown_;
    }
    ItemTooltip("A passing campaign replaces the BEST when it wins on the first criterion that differs. "
                "An arrow up prefers higher values, an arrow down lower ones.");
    if (!rankingShown_)
    {
        return;
    }
    std::size_t removed = suite.ranking.size();
    for (std::size_t index = 0; index < suite.ranking.size(); ++index)
    {
        editor::EditableRank& rank = suite.ranking[index];
        ImGui::PushID(static_cast<int>(index) + 1000);
        ImGui::AlignTextToFramePadding();
        ImGui::TextColored(MutedText, "%zu.", index + 1);
        ContinueLine(ImGui::GetFontSize() * 12.F);
        MetricCombo("##metric", rank.metric);
        ExplainTerminationRate(rank.metric);
        ContinueLine(ImGui::GetFontSize() * 6.F);
        ImGui::SetNextItemWidth(ImGui::GetFontSize() * 6.F);
        if (ImGui::BeginCombo("##prefer", rank.higher ? "higher" : "lower"))
        {
            if (ImGui::Selectable("higher", rank.higher))
            {
                rank.higher = true;
            }
            if (ImGui::Selectable("lower", !rank.higher))
            {
                rank.higher = false;
            }
            ImGui::EndCombo();
        }
        ContinueLine(ControlWidth("Up"));
        if (ImGui::Button("Up"))
        {
            Move(suite.ranking, index, -1);
        }
        ContinueLine(ControlWidth("Down"));
        if (ImGui::Button("Down"))
        {
            Move(suite.ranking, index, 1);
        }
        ContinueLine(ControlWidth("Remove"));
        if (ImGui::Button("Remove"))
        {
            removed = index;
        }
        ImGui::PopID();
    }
    if (removed < suite.ranking.size())
    {
        suite.ranking.erase(suite.ranking.begin() + static_cast<std::ptrdiff_t>(removed));
    }
    if (ImGui::Button("Add a criterion"))
    {
        suite.ranking.push_back({"mean_return", true});
    }
}

bool EvaluationView::MetricCombo(char const* id, std::string& metric) const
{
    bool changed = false;
    ImGui::SetNextItemWidth(ImGui::GetFontSize() * 12.F);
    if (ImGui::BeginCombo(id, metric.c_str()))
    {
        for (std::string const& name : document_.MetricNames())
        {
            if (ImGui::Selectable(name.c_str(), name == metric))
            {
                metric = name;
                changed = true;
            }
        }
        ImGui::EndCombo();
    }
    return changed;
}

void EvaluationView::SetProject(std::vector<std::filesystem::path> latest)
{
    latestFiles_ = std::move(latest);
    originTimes_.clear();
}

EvaluationView::EvaluatedAgent EvaluationView::OriginOf(eval::SavedEvaluation const& result) const
{
    bool const latest = result.policyRole == "LATEST";
    if ((!latest && result.policyRole != "BEST") || latestFiles_.empty()) return EvaluatedAgent::Unknown;
    if (result.report.policySha256.empty()) return EvaluatedAgent::NotRecorded;
    std::vector<std::filesystem::path> files = latest ? latestFiles_ : std::vector<std::filesystem::path>{};
    bool unread = false;
    // A suite that keeps no BEST plays the one of another suite.
    for (editor::EditableSuite const& suite : document_.Suites())
    {
        if (latest) break;
        try
        {
            if (auto const best = eval::ReadBest(checkpoints_, suite.name)) files.push_back(best->policy);
        }
        catch (std::exception const&) { unread = true; }
    }
    for (std::filesystem::path const& file : files)
    {
        if (!std::filesystem::exists(file)) continue;
        try
        {
            if (artifacts::Sha256OfFile(file) == result.report.policySha256) return EvaluatedAgent::Current;
        }
        catch (std::exception const&) { unread = true; }
    }
    // A suite renamed or removed on the page, but not saved, still owns its BEST on disk.
    return unread || document_.Dirty() ? EvaluatedAgent::Unknown : EvaluatedAgent::Former;
}

void EvaluationView::RefreshOrigin()
{
    std::vector<std::filesystem::file_time_type> times{evaluationTime_, FileTime(bestFile_)};
    for (std::filesystem::path const& file : latestFiles_) times.push_back(FileTime(file));
    for (editor::EditableSuite const& suite : document_.Suites())
        times.push_back(FileTime(eval::BestManifest(checkpoints_, suite.name)));
    // A file held by another program keeps its time: what is unknown is looked at again a little later.
    bool const retry = origin_ == EvaluatedAgent::Unknown && ImGui::GetTime() >= originRetryAt_;
    if (times == originTimes_ && !retry) return;
    origin_ = OriginOf(savedEvaluation_->saved);
    originTimes_ = std::move(times);
    originRetryAt_ = ImGui::GetTime() + 5.;
}

void EvaluationView::DrawSavedEvaluation(std::filesystem::path const& file, std::string const& suite, std::uint64_t newest)
{
    std::error_code error;
    auto const time = std::filesystem::last_write_time(file, error);
    if (evaluationFile_ != file || evaluationTime_ != time)
    {
        evaluationFile_ = file;
        evaluationTime_ = time;
        savedEvaluation_.reset();
        watchRequest_.reset();
        episodeDetails_ = false;
        originTimes_.clear();
        evaluationError_.clear();
        if (!error)
        {
            try
            {
                auto result = editor::ReadEvaluationEpisodes(file, document_.Metrics());
                if (result.saved.report.suite != suite)
                    throw std::runtime_error(file.string() + " belongs to suite " + result.saved.report.suite);
                savedEvaluation_ = std::move(result);
            }
            catch (std::exception const& failure) { evaluationError_ = editor::PlainReason(failure.what()); }
        }
        else if (error != std::errc::no_such_file_or_directory) evaluationError_ = file.string() + ": " + error.message();
    }
    if (!evaluationError_.empty())
    {
        StatusLine(editor::Health::Watch, "Cannot read this report. Evaluate again.", evaluationError_.c_str());
    }
    if (!savedEvaluation_) return;
    auto const& result = savedEvaluation_->saved;
    // The agent has trained and was tested again since: the campaigns under it say how it does now.
    if (result.policyRole == "LATEST" && result.update && *result.update < newest) return;
    std::string detail = result.policyRole;
    if (result.update) detail += (detail.empty() ? "" : " \xC2\xB7 ") + ("update " + std::to_string(*result.update));
    detail += (detail.empty() ? "" : " \xC2\xB7 ") + std::to_string(result.episodeCount) + " episodes \xC2\xB7 return per episode "
        + ValueText(result.report.meanReturn);
    if (result.report.curriculum) detail += " \xC2\xB7 stage " + result.report.curriculum->name;
    RefreshOrigin();
    if (origin_ == EvaluatedAgent::NotRecorded) detail += " \xC2\xB7 which agent is not recorded";
    bool const former = origin_ == EvaluatedAgent::Former;
    auto const& metrics = document_.Metrics();
    StatusLine(former || result.report.gates.empty() ? editor::Health::Unknown
                                                     : (result.report.Passed() ? editor::Health::Good : editor::Health::Watch),
        ((former ? "Former agent, evaluate again: " : "Last evaluation on demand: ")
            + ReportResult(result.report, savedEvaluation_->hasFlags, metrics)).c_str(),
        detail.c_str());
    for (auto const& gate : result.report.gates)
    {
        auto const& name = gate.gate.metric;
        std::string const target = name + "  " + (gate.gate.comparison == eval::Comparison::GreaterOrEqual ? ">= " : "<= ")
            + MetricText(name, gate.gate.threshold, metrics);
        ImGui::PushStyleColor(ImGuiCol_Text, former ? MutedText : HealthColor(gate.passed ? editor::Health::Good : editor::Health::Watch));
        TitleText(ScoreText(name, gate.value, metrics, gate.gate.threshold).c_str(), result.report.gates.size() == 1 ? 1.65F : 1.F);
        ImGui::PopStyleColor();
        ContinueLine(ImGui::CalcTextSize(target.c_str()).x);
        ImGui::TextWrapped("%s", target.c_str());
        ExplainTerminationRate(name);
    }
    DrawEpisodes(watchAvailable_ && !former && !result.report.policySha256.empty());
    ImGui::Spacing();
}

void EvaluationView::DrawEpisodes(bool canWatch)
{
    auto const& list = *savedEvaluation_;
    if (list.hasFlags && !list.assessed) MutedWrapped("No yes/no results were recorded.");
    if (list.rows.empty()) return;
    ImGui::AlignTextToFramePadding();
    if (list.hasFlags) ImGui::Text("%zu failed out of %zu", list.failed, list.assessed);
    else ImGui::TextUnformatted("Lowest scores");
    ImGui::SameLine();
    if (ToggleChip("Details", episodeDetails_, "Show the seed, score and number of steps."))
        episodeDetails_ = !episodeDetails_;

    float const height = static_cast<float>(std::min(list.rows.size(), ShownCampaigns)) * ImGui::GetFrameHeightWithSpacing();
    if (ImGui::BeginChild("episodes", ImVec2(0.F, height)))
    {
        ImGuiListClipper clipper;
        clipper.Begin(static_cast<int>(list.rows.size()));
        while (clipper.Step())
        {
            for (int i = clipper.DisplayStart; i < clipper.DisplayEnd; ++i)
            {
                auto const& row = list.rows[static_cast<std::size_t>(i)];
                if (canWatch)
                {
                    ImGui::PushID(i);
                    ImGui::BeginDisabled(!editingAllowed_);
                    if (ImGui::Button("Watch")) watchRequest_ = row.index;
                    if (!i) hotspots_.firstWatch = ItemCenter();
                    ImGui::EndDisabled();
                    ImGui::PopID();
                    ImGui::SameLine();
                }
                ImGui::AlignTextToFramePadding();
                ImGui::Text("Episode %zu  %s", row.index + 1, row.reason.c_str());
                if (episodeDetails_)
                {
                    auto const& episode = list.saved.report.episodes[row.index];
                    ImGui::SameLine();
                    ImGui::TextColored(MutedText, "seed %u   score %s   %zu steps", episode.seed,
                        ValueText(episode.episodeReturn).c_str(), episode.length);
                }
            }
        }
    }
    ImGui::EndChild();
}

void EvaluationView::RefreshBest(std::string const& suite)
{
    auto const time = FileTime(eval::BestManifest(checkpoints_, suite));
    bool const hasHistorical = historicalBest_ && historicalBest_->suite == suite;
    if (suite == bestSuite_ && time == bestTime_ && FileTime(bestFile_) == bestFileTime_)
    {
        return;
    }
    if (suite != bestSuite_) bestFile_.clear();
    bestSuite_ = suite;
    bestTime_ = time;
    bestError_.clear();
    try
    {
        best_ = eval::ReadBest(checkpoints_, suite);
        if (best_) bestFile_ = best_->policy;
        else if (hasHistorical)
        {
            bestFile_ = historicalBest_->file;
            if (artifacts::Sha256OfFile(bestFile_) != historicalBest_->sha256)
                throw std::runtime_error(bestFile_.string() + ": HISTORICAL_BEST SHA-256 differs");
        }
        else bestFile_.clear();
    }
    catch (std::exception const& failure)
    {
        best_.reset();
        bestError_ = failure.what();
    }
    bestFileTime_ = FileTime(bestFile_);
}

void EvaluationView::DrawBest(editor::EditableSuite const& rules)
{
    std::string const& suite = rules.name;
    if (!bestError_.empty())
    {
        StatusLine(editor::Health::Watch, "The BEST policy cannot be used.", bestError_.c_str());
        return;
    }
    if (!best_)
    {
        if (historicalBest_ && historicalBest_->suite == suite)
        {
            std::string line = "Packaged BEST  " + historicalBest_->role;
            if (historicalBest_->sourceUpdate) line += "  update " + std::to_string(*historicalBest_->sourceUpdate);
            ImGui::TextUnformatted(line.c_str());
            MutedWrapped(historicalBest_->file.string().c_str());
        }
        return;
    }
    // The metrics the suite judges on; the others are in the tooltip.
    auto const judged = [&rules](std::string const& metric) {
        return std::any_of(rules.gates.begin(), rules.gates.end(), [&](editor::EditableGate const& gate) { return gate.metric == metric; })
            || std::any_of(rules.ranking.begin(), rules.ranking.end(), [&](editor::EditableRank const& rank) { return rank.metric == metric; });
    };
    std::string values = "update " + std::to_string(best_->update);
    std::string all = "termination rate " + ScoreText("success_rate", best_->report.successRate, document_.Metrics());
    if (judged("success_rate"))
    {
        values += " \xC2\xB7 " + all;
    }
    std::string const meanReturn = "return per episode " + ValueText(best_->report.meanReturn);
    if (judged("mean_return"))
    {
        values += " \xC2\xB7 " + meanReturn;
    }
    all += "\n" + meanReturn;
    for (eval::NamedValue const& aggregate : best_->report.aggregates)
    {
        std::string const value = aggregate.name + " " + ScoreText(aggregate.name, aggregate.value, document_.Metrics());
        if (judged(aggregate.name))
        {
            values += " \xC2\xB7 " + value;
        }
        all += "\n" + value;
    }
    ImGui::TextColored(PrimaryAccent, "BEST");
    ImGui::SameLine();
    PushMonoFont();
    ImGui::TextWrapped("%s", values.c_str());
    PopMonoFont();
    std::string const detail = all + "\n\nTermination rate (success_rate) includes both successes and failures.\n"
        + best_->policy.string();
    ItemTooltip(detail.c_str());
}

} // namespace ppokit::studio
