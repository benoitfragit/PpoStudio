// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Drawing of the settings of a suite (documented in the header).
 */
#include "suite_settings.hpp"

#include "evaluation_text.hpp"
#include "studio_theme.hpp"
#include "view_layout.hpp"

#include "ppokit/eval/evaluation.hpp"

#include <imgui.h>

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <utility>

namespace ppokit::studio {
namespace {

/** @brief A suite name: letters, digits and '_', as the suite file requires. */
constexpr std::size_t NameCapacity = 64;
/** @brief Width of the names of the settings and of the name of the suite, in font sizes. */
constexpr float LabelInEms = 8.F;
constexpr float NameInEms = 15.F;
/** @brief Widths of the fields of a condition, in font sizes: the metric takes what is left, within bounds. */
constexpr float ComparisonInEms = 6.4F;
constexpr float ThresholdInEms = 4.3F;
constexpr float SmallestMetricInEms = 7.F;
constexpr float WidestMetricInEms = 14.F;
/** @brief Room between two settings, in font sizes. */
constexpr float SettingGapInEms = 0.35F;
/** @brief Below this width the names stand above their values, in font sizes: a condition and its bin need the whole line. */
constexpr float SideBySideInEms = 34.F;

/** @brief Starts a line of the settings: its name, its "?", then the cursor where its value is drawn. */
void Label(char const* label, char const* help = nullptr)
{
    ImGui::TableNextRow();
    ImGui::TableNextColumn();
    ImGui::AlignTextToFramePadding();
    ImGui::TextColored(MutedText, "%s", label);
    if (help != nullptr) HelpMark(help);
    if (ImGui::TableGetColumnCount() > 1) ImGui::TableNextColumn();
}

/** @brief Room before the next setting: its own lines stay close to each other. */
void NextSetting()
{
    ImGui::TableNextRow();
    ImGui::TableNextColumn();
    ImGui::Dummy(ImVec2(0.F, ImGui::GetFontSize() * SettingGapInEms));
}

/** @brief Room of the percents of a threshold, or of the two arrows of a criterion. */
float AfterThresholdWidth()
{
    return 2.F * ImGui::GetFrameHeight() + ImGui::GetStyle().ItemSpacing.x;
}

/** @brief Width of the choice of a metric: the bins of all the lines are then under each other. */
float MetricWidth()
{
    float const em = ImGui::GetFontSize();
    float const others = em * (ComparisonInEms + ThresholdInEms) + AfterThresholdWidth() + ImGui::GetFrameHeight()
        + 4.F * ImGui::GetStyle().ItemSpacing.x;
    return std::clamp(ImGui::GetContentRegionAvail().x - others, em * SmallestMetricInEms, em * WidestMetricInEms);
}

/** @brief The name of a suite as some disks know its file: without the case of its letters. */
std::string FileKey(std::string name)
{
    std::transform(name.begin(), name.end(), name.begin(), [](unsigned char letter) { return static_cast<char>(std::tolower(letter)); });
    return name;
}

} // namespace

bool SuiteSettings::Draw(std::size_t index)
{
    metricsAsked_ = false;
    hotspots_ = {};
    BeginCard("suite-settings");
    bool const sideBySide = ImGui::GetContentRegionAvail().x >= SideBySideInEms * ImGui::GetFontSize();
    if (ImGui::BeginTable("settings", sideBySide ? 2 : 1, ImGuiTableFlags_SizingFixedFit))
    {
        if (sideBySide) ImGui::TableSetupColumn("Setting", ImGuiTableColumnFlags_WidthFixed, ImGui::GetFontSize() * LabelInEms);
        ImGui::TableSetupColumn("Value", ImGuiTableColumnFlags_WidthStretch);
        editor::EditableSuite& suite = document_.Suite(index);
        DrawName(index);
        NextSetting();
        DrawEpisodes(suite);
        NextSetting();
        DrawGates(suite);
        NextSetting();
        DrawTraining(suite);
        NextSetting();
        DrawBest(suite);
        ImGui::EndTable();
    }
    // The last line of the card: what appears here pushes nothing.
    std::string const problem = NameProblem(index).empty() ? document_.Problem(index) : std::string();
    if (!problem.empty()) StatusLine(editor::Health::Watch, "This suite cannot run.", problem.c_str());
    EndCard();
    return metricsAsked_;
}

std::string SuiteSettings::NameProblem(std::size_t suite) const
{
    std::string const& name = document_.Suites()[suite].name;
    // The results of a suite are filed under its name: the same rule for both.
    if (eval::EvaluationReportPath({}, name).empty()) return name.empty() ? "Give it a name" : "Letters, digits and _ only";
    for (std::size_t other = 0; other < document_.Suites().size(); ++other)
        if (other != suite && FileKey(document_.Suites()[other].name) == FileKey(name)) return "Another suite has this name";
    return {};
}

std::string SuiteSettings::Problem(std::size_t suite) const
{
    std::string const name = NameProblem(suite);
    return name.empty() ? document_.Problem(suite) : name;
}

void SuiteSettings::DrawName(std::size_t index)
{
    Label("Name");
    editor::EditableSuite& suite = document_.Suite(index);
    char name[NameCapacity];
    std::snprintf(name, sizeof(name), "%s", suite.name.c_str());
    ImGui::SetNextItemWidth(std::min(ImGui::GetFontSize() * NameInEms, ImGui::GetContentRegionAvail().x));
    if (ImGui::InputText("##suite-name", name, sizeof(name))) suite.name = name;
    hotspots_.name = ItemCenter();
    ItemTooltip("Letters, digits and _. Its file is eval/<name>.json.");
    std::string const problem = NameProblem(index);
    if (problem.empty()) return;
    ImGui::SameLine();
    ImGui::AlignTextToFramePadding();
    TrimmedText(problem.c_str(), ImGui::GetContentRegionAvail().x, HealthColor(editor::Health::Watch));
}

void SuiteSettings::DrawEpisodes(editor::EditableSuite& suite) const
{
    Label("Play");
    FillInSentence sentence;
    if (!suite.seedList.empty())
    {
        sentence.Text(("the " + std::to_string(suite.seedList.size()) + " seeds listed in the file,").c_str());
    }
    else
    {
        int count = static_cast<int>(suite.seedCount);
        if (sentence.Whole("##seeds", count, 4.F)) suite.seedCount = static_cast<std::size_t>(std::max(count, 1));
        ItemTooltip("Number of seeds: the environment is created once per seed.");
        sentence.Text("seeds from");
        int first = static_cast<int>(std::min<std::uint32_t>(suite.firstSeed, INT32_MAX));
        if (sentence.Whole("##first-seed", first, 6.F)) suite.firstSeed = static_cast<std::uint32_t>(std::max(first, 0));
        ItemTooltip("Seeds training never uses: the episodes are new to the agent.");
        sentence.Text(",");
    }
    int episodes = static_cast<int>(suite.episodesPerSeed);
    if (sentence.Whole("##episodes", episodes, 3.5F)) suite.episodesPerSeed = static_cast<std::size_t>(std::max(episodes, 1));
    ItemTooltip("Episodes per seed. The environment is created once per seed; each episode knows its place in the "
                "evaluation, so the starts can be spread over it.");
    std::string const total = std::string(episodes == 1 ? "episode" : "episodes") + " each: "
        + std::to_string(suite.Seeds().size() * suite.episodesPerSeed) + " in all.";
    sentence.Text(total.c_str());
    if (suite.seedList.empty()) return;
    if (sentence.Link("Use a range"))
    {
        suite.firstSeed = suite.seedList.front();
        suite.seedCount = suite.seedList.size();
        suite.seedList.clear();
    }
    ItemTooltip("Replace the list by consecutive seeds from its first one.");
}

void SuiteSettings::MetricChoice(std::string& metric, float width) const
{
    ImGui::SetNextItemWidth(width);
    // A metric the task no longer has is still named here; the last line of the card says what is wrong with it.
    if (ImGui::BeginCombo("##metric", metric.c_str()))
    {
        for (std::string const& name : document_.MetricNames())
        {
            if (ImGui::Selectable(name.c_str(), name == metric)) metric = name;
            ItemTooltip(MetricHelp(name).c_str());
        }
        ImGui::EndCombo();
    }
    ItemTooltip(MetricHelp(metric).c_str());
}

bool SuiteSettings::DrawCondition(editor::EditableGate& condition, bool first)
{
    static char const* const Comparisons[] = {"is at least", "is at most"};
    float const em = ImGui::GetFontSize();
    MetricChoice(condition.metric, MetricWidth());
    ImGui::SameLine();
    int comparison = condition.atLeast ? 0 : 1;
    ImGui::SetNextItemWidth(em * ComparisonInEms);
    if (ImGui::Combo("##comparison", &comparison, Comparisons, 2)) condition.atLeast = comparison == 0;
    ImGui::SameLine();
    ImGui::SetNextItemWidth(em * ThresholdInEms);
    PushMonoFont();
    NumberField("##threshold", condition.threshold, "%.4g");
    PopMonoFont();
    bool const rate = editor::IsRateMetric(condition.metric);
    if (rate) ItemTooltip("A fraction between 0 and 1: 0.8 for 80 %.");
    ImGui::SameLine();
    // The percents have a room of their own: the bin does not move while the number is typed.
    ImVec2 const after = ImGui::GetCursorScreenPos();
    ImGui::AlignTextToFramePadding();
    ImGui::TextColored(FaintText, "%s", rate ? MetricText(condition.metric, condition.threshold, document_.Metrics()).c_str() : "");
    ImGui::SameLine();
    ImGui::SetCursorScreenPos(ImVec2(after.x + AfterThresholdWidth() + ImGui::GetStyle().ItemSpacing.x, after.y));
    bool const removed = IconButton("remove", StudioIcon::Remove, "Remove this condition");
    if (first && hotspots_.removeCondition.x == 0.F) hotspots_.removeCondition = ItemCenter();
    return removed;
}

void SuiteSettings::DrawConditions(char const* label, std::vector<editor::EditableGate>& conditions)
{
    ImGui::PushID(label);
    std::size_t removed = conditions.size();
    for (std::size_t index = 0; index < conditions.size(); ++index)
    {
        ImGui::PushID(static_cast<int>(index));
        if (index > 0) Label("and");
        if (DrawCondition(conditions[index], index == 0)) removed = index;
        ImGui::PopID();
    }
    if (removed < conditions.size()) conditions.erase(conditions.begin() + static_cast<std::ptrdiff_t>(removed));
    // A metric takes one condition: the link offers one that has none yet, and goes when they all have.
    std::vector<std::string> const& names = document_.MetricNames();
    auto const free = std::find_if(names.rbegin(), names.rend(), [&conditions](std::string const& name) {
        return std::none_of(conditions.begin(), conditions.end(), [&name](editor::EditableGate const& gate) { return gate.metric == name; });
    });
    if (free != names.rend())
    {
        ImGui::AlignTextToFramePadding();
        if (ImGui::TextLink("+ Add a condition")) conditions.push_back({*free, true, 0.9});
        if (hotspots_.addCondition.x == 0.F) hotspots_.addCondition = ItemCenter();
        ItemTooltip("m.rate: share of the episodes where the task says yes to m; m.mean: mean of m over the episodes where it applies.");
    }
    ImGui::PopID();
}

void SuiteSettings::DrawGates(editor::EditableSuite& suite)
{
    Label("Pass if");
    if (suite.gates.empty())
    {
        ImGui::AlignTextToFramePadding();
        ImGui::TextUnformatted("Always: it only measures.");
    }
    DrawConditions("Pass if", suite.gates);
    ContinueLine(ImGui::CalcTextSize("Metrics").x, ImGui::GetFontSize());
    if (ImGui::TextLink("Metrics")) metricsAsked_ = true;
    ItemTooltip("What the conditions can use. The environment library measures them at the end of each episode: "
                "to judge something else, add a metric to task.json and compute it in the library.");
    // A task with flags of its own can say what a success is: this one passes an agent that loses.
    if (document_.HasFlag() && std::any_of(suite.gates.begin(), suite.gates.end(),
            [](editor::EditableGate const& gate) { return gate.metric == "success_rate"; }))
        MutedWrapped("success_rate also counts a lost game as a success.");
}

void SuiteSettings::DrawTraining(editor::EditableSuite& suite)
{
    Label("During training");
    FillInSentence sentence;
    sentence.Checkbox("Run it every", suite.duringTraining);
    hotspots_.duringTraining = ImVec2(ImGui::GetItemRectMin().x + ImGui::GetFrameHeight() * 0.5F, ItemCenter().y);
    ItemTooltip("On the agent just saved, every N updates and after the last one. Unchecked, the suite runs on demand only.");
    ImGui::BeginDisabled(!suite.duringTraining);
    int every = static_cast<int>(suite.everyUpdates);
    if (sentence.Whole("##every", every, 4.F)) suite.everyUpdates = static_cast<std::size_t>(std::max(every, 1));
    sentence.Text("updates.");
    ImGui::EndDisabled();
    if (!suite.duringTraining) return;
    Label("Training goal", "Only a training started with --until-passed, or a curriculum that waits for this suite, stops there. "
                           "The others go on to their last update.");
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted("Reached when this suite passes.");
    if (!suite.goal.empty()) Label("and");
    DrawConditions("Training goal", suite.goal);
}

void SuiteSettings::DrawCriterion(std::vector<editor::EditableRank>& ranking, std::size_t index, std::size_t& removed)
{
    editor::EditableRank& rank = ranking[index];
    MetricChoice(rank.metric, MetricWidth());
    ImGui::SameLine();
    static char const* const Preferences[] = {"highest first", "lowest first"};
    int preference = rank.higher ? 0 : 1;
    // As wide as the comparison and the threshold of a condition.
    ImGui::SetNextItemWidth(ImGui::GetFontSize() * (ComparisonInEms + ThresholdInEms) + ImGui::GetStyle().ItemSpacing.x);
    if (ImGui::Combo("##prefer", &preference, Preferences, 2)) rank.higher = preference == 0;
    ImGui::SameLine();
    if (IconButton("up", StudioIcon::Up, "Compare on it earlier", index > 0)) std::swap(ranking[index], ranking[index - 1]);
    ImGui::SameLine();
    if (IconButton("down", StudioIcon::Unfolded, "Compare on it later", index + 1 < ranking.size())) std::swap(ranking[index], ranking[index + 1]);
    ImGui::SameLine();
    if (IconButton("remove", StudioIcon::Remove, "Remove this criterion")) removed = index;
}

void SuiteSettings::DrawBest(editor::EditableSuite& suite)
{
    Label("Keep as BEST");
    bool keep = !suite.ranking.empty();
    if (ImGui::Checkbox("the best agent that passes during the training", &keep))
    {
        suite.ranking.clear();
        // Which one is the best: the metric of the first condition, until another is chosen.
        if (keep && !suite.gates.empty()) suite.ranking.push_back({suite.gates.front().metric, suite.gates.front().atLeast});
        else if (keep) suite.ranking.push_back({"mean_return", true});
    }
    hotspots_.keepBest = ImVec2(ImGui::GetItemRectMin().x + ImGui::GetFrameHeight() * 0.5F, ItemCenter().y);
    ItemTooltip("An agent that passes takes the place of the BEST when it wins on the first of these metrics where they differ. "
                "Play and Evaluate can use it.");
    if (suite.ranking.empty()) return;
    ImGui::PushID("ranking");
    std::size_t removed = suite.ranking.size();
    for (std::size_t index = 0; index < suite.ranking.size(); ++index)
    {
        ImGui::PushID(static_cast<int>(index));
        Label(index == 0 ? "compared on" : "then on");
        DrawCriterion(suite.ranking, index, removed);
        ImGui::PopID();
    }
    if (removed < suite.ranking.size()) suite.ranking.erase(suite.ranking.begin() + static_cast<std::ptrdiff_t>(removed));
    ImGui::AlignTextToFramePadding();
    if (ImGui::TextLink("+ Add a criterion")) suite.ranking.push_back({"mean_return", true});
    ItemTooltip("Decides between two agents that are equal on the ones above.");
    ImGui::PopID();
}

} // namespace ppokit::studio
