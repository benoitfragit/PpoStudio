// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Reading and drawing of the results of a suite (documented in the header).
 */
#include "evaluation_results.hpp"

#include "evaluation_text.hpp"
#include "overview_view.hpp"
#include "plot_curve.hpp"
#include "studio_theme.hpp"
#include "view_layout.hpp"

#include "ppokit/artifacts/sha256.hpp"
#include "ppokit/editor/number_text.hpp"
#include "ppokit/editor/program_failure.hpp"

#include <imgui.h>
#include <implot.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <set>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace ppokit::studio {
namespace {

/** @brief Campaigns of the journal shown for a suite until "Show all", most recent first. */
constexpr std::size_t ShownCampaigns = 5;
/** @brief Episodes listed until "Show all", and the most that are in sight once all are listed: the rest scrolls. */
constexpr std::size_t ShownEpisodes = 3;
constexpr std::size_t EpisodesInSight = 12;
/** @brief Widest list of the episodes and of the metrics, in font sizes: the eye does not cross an empty line. */
constexpr float ListWidthInEms = 44.F;
/** @brief Height of the curve and width of the choice of its metric, in font sizes. */
constexpr float CurveHeightInEms = 6.5F;
constexpr float MetricChoiceInEms = 15.F;
/** @brief Share of the range of a curve left free on each side: its target is not on the frame. */
constexpr ImVec2 CurveMargin{0.01F, 0.12F};
/** @brief Between the parts of a caption ("update 100 · today 14:12"). */
constexpr char Dot[] = " \xC2\xB7 ";

/** @brief File change marker used to avoid reading the policy or its manifest in every frame. */
std::filesystem::file_time_type FileTime(std::filesystem::path const& file) noexcept
{
    if (file.empty()) return std::filesystem::file_time_type::min();
    std::error_code error;
    return std::filesystem::last_write_time(file, error);
}

/** @brief Adds a part to a caption, after a dot when it is not the first. */
void AddPart(std::string& caption, std::string const& part)
{
    if (!part.empty()) caption += (caption.empty() ? "" : Dot) + part;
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

/** @brief "passed", or the first condition that failed in plain words. */
std::string CampaignResult(runtime::EvaluationRecord const& campaign, std::vector<schema::EpisodeMetric> const& metrics)
{
    if (campaign.passed) return campaign.gates.empty() ? "No pass conditions" : "passed";
    std::string reason;
    std::size_t others = 0;
    for (runtime::EvaluationGate const& gate : campaign.gates)
    {
        if (gate.passed) continue;
        if (reason.empty()) reason = Shortfall(gate.metric, gate.comparison == ">=", gate.threshold, gate.value, metrics);
        else ++others;
    }
    if (reason.empty()) return "failed";
    return "failed: " + reason + (others == 0 ? "" : " (+" + std::to_string(others) + " more)");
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

/** @brief The word at the right end of the title of a card, after a dot of its color. */
void TitleVerdict(std::string const& word, editor::Health health)
{
    constexpr float DotInEms = 0.42F;
    ImVec2 const content = ImGui::GetCursorScreenPos();
    float const em = ImGui::GetFontSize();
    ImU32 const color = ImGui::GetColorU32(HealthColor(health));
    CardTitleEnd(ImGui::CalcTextSize(word.c_str()));
    ImVec2 const corner = ImGui::GetCursorScreenPos();
    ImGui::PushStyleColor(ImGuiCol_Text, color);
    ImGui::TextUnformatted(word.c_str());
    ImGui::PopStyleColor();
    ImGui::GetWindowDrawList()->AddCircleFilled(ImVec2(corner.x - em * DotInEms * 1.6F, corner.y + ImGui::GetTextLineHeight() * 0.5F),
        em * DotInEms * 0.5F, color);
    ImGui::SetCursorScreenPos(content);
}

/** @brief A suite that gave nothing yet. @return True when "Evaluate now" was clicked. */
bool DrawNothingYet(bool canEvaluate, std::string const& whyNot)
{
    BeginCard("results");
    bool const clicked = EmptyState(StudioIcon::Verdict, "Not evaluated yet", whyNot.empty() ? nullptr : whyNot.c_str(),
        {canEvaluate ? "Evaluate now" : nullptr, "Plays this suite with the trained agent."});
    EndCard();
    return clicked;
}

/** @brief The rows of a list that is no wider than what the eye follows. Closed by ImGui::EndTable. */
bool BeginList(char const* id, int columns, float height = 0.F)
{
    float const width = std::min(ImGui::GetContentRegionAvail().x, ImGui::GetFontSize() * ListWidthInEms);
    return ImGui::BeginTable(id, columns, ImGuiTableFlags_SizingStretchProp | (height > 0.F ? ImGuiTableFlags_ScrollY : ImGuiTableFlags_None),
        ImVec2(width, height));
}

} // namespace

EvaluationResults::EvaluationResults(editor::EvaluationDocument const& document, std::filesystem::path checkpoints,
    std::vector<schema::PolicyReference> const& references)
    : document_(document), checkpoints_(std::move(checkpoints))
{
    for (auto const& ref : references)
        if (ref.role == "HISTORICAL_BEST") historicalBest_ = ref;
}

void EvaluationResults::Refresh() noexcept
{
    bestSuite_.clear();
    evaluationFile_.clear();
    matchFile_.clear();
}

void EvaluationResults::ForgetChoices() noexcept
{
    historyMetric_.clear();
    allEpisodesShown_ = false;
    allCampaignsShown_ = false;
}

std::optional<std::size_t> EvaluationResults::TakeWatchRequest() noexcept
{
    return std::exchange(watchRequest_, std::nullopt);
}

std::string const& EvaluationResults::SavedDigest() const noexcept
{
    static std::string const empty;
    return savedEvaluation_ ? savedEvaluation_->digest : empty;
}

void EvaluationResults::SetProject(std::vector<std::filesystem::path> latest)
{
    latestFiles_ = std::move(latest);
    originTimes_.clear();
}

bool EvaluationResults::Draw(editor::EditableSuite const& suite, runtime::RunLog const* journal, bool canEvaluate,
    std::string const& whyNot)
{
    hotspots_ = {};
    auto const file = eval::EvaluationReportPath(checkpoints_, suite.name);
    if (file.empty())
    {
        BeginCard("results");
        EmptyState(StudioIcon::Verdict, "This suite needs a valid name first", "Its results are filed under it.");
        EndCard();
        return false;
    }
    Campaigns campaigns;
    if (journal != nullptr)
        for (auto record = journal->evaluations.rbegin(); record != journal->evaluations.rend(); ++record)
            if (record->suite == suite.name) campaigns.push_back(&*record);
    RefreshEvaluation(file, suite.name);
    RefreshBest(suite.name);
    RefreshMatch(suite.name);
    std::uint64_t const newest = campaigns.empty() ? 0 : campaigns.front()->update;
    // The agent may have trained and been tested again since: that test says how it does now.
    bool const onDemand = savedEvaluation_
        && !(savedEvaluation_->saved.policyRole == "LATEST" && savedEvaluation_->saved.update && *savedEvaluation_->saved.update < newest);
    if (onDemand) RefreshOrigin();
    bool const match = !match_.scores.empty() || !matchError_.empty();
    // "Evaluate now" plays this match when an opponent is chosen: its result then comes first.
    bool const matchFirst = match && match_.update >= newest && matchTime_ > FileTime(file);
    if (matchFirst) DrawMatch();
    bool evaluate = false;
    if (onDemand) DrawLast(ResultOnDemand());
    else if (!campaigns.empty() || !evaluationError_.empty()) DrawLast(campaigns.empty() ? LastResult{} : ResultOf(*campaigns.front()));
    else if (!match) evaluate = DrawNothingYet(canEvaluate, whyNot);
    if (onDemand) DrawEpisodes(origin_ == EvaluatedAgent::Former);
    if (!campaigns.empty()) DrawTraining(campaigns, suite);
    if (match && !matchFirst) DrawMatch();
    DrawBest(suite, !campaigns.empty());
    return evaluate;
}

EvaluationResults::EvaluatedAgent EvaluationResults::OriginOf(eval::SavedEvaluation const& result) const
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

void EvaluationResults::RefreshOrigin()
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

void EvaluationResults::RefreshEvaluation(std::filesystem::path const& file, std::string const& suite)
{
    std::error_code error;
    auto const time = std::filesystem::last_write_time(file, error);
    if (evaluationFile_ == file && evaluationTime_ == time) return;
    evaluationFile_ = file;
    evaluationTime_ = time;
    savedEvaluation_.reset();
    watchRequest_.reset();
    originTimes_.clear();
    evaluationError_.clear();
    if (error)
    {
        if (error != std::errc::no_such_file_or_directory) evaluationError_ = file.string() + ": " + error.message();
        return;
    }
    try
    {
        auto result = editor::ReadEvaluationEpisodes(file, document_.Metrics());
        if (result.saved.report.suite != suite)
            throw std::runtime_error(file.string() + " belongs to suite " + result.saved.report.suite);
        std::set<std::size_t> listed;
        for (editor::EpisodeRow const& row : result.rows) listed.insert(row.index);
        otherEpisodes_.clear();
        for (std::size_t index = 0; index < result.saved.report.episodes.size(); ++index)
            if (listed.count(index) == 0) otherEpisodes_.push_back(index);
        savedEvaluation_ = std::move(result);
    }
    catch (std::exception const& failure) { evaluationError_ = editor::PlainReason(failure.what()); }
}

EvaluationResults::LastResult EvaluationResults::ResultOnDemand() const
{
    editor::EvaluationEpisodes const& list = *savedEvaluation_;
    eval::EvaluationReport const& report = list.saved.report;
    LastResult last;
    for (auto const& gate : report.gates)
        last.measures.push_back({gate.gate.metric, gate.value, true, gate.gate.comparison == eval::Comparison::GreaterOrEqual,
            gate.gate.threshold, gate.passed});
    auto const add = [&last](std::string const& metric, double value) {
        if (std::none_of(last.measures.begin(), last.measures.end(), [&](Measure const& other) { return other.metric == metric; }))
            last.measures.push_back({metric, value});
    };
    for (eval::NamedValue const& aggregate : report.aggregates) add(aggregate.name, aggregate.value);
    for (char const* const builtIn : {"success_rate", "truncation_rate", "mean_length"}) add(builtIn, report.Metric(builtIn));
    last.episodes = list.saved.episodeCount;
    last.assessed = list.assessed;
    if (list.hasFlags && list.assessed > 0) last.episodesPassed = list.assessed - list.failed;
    last.meanReturn = report.meanReturn;
    if (!report.episodes.empty())
    {
        auto const [lowest, highest] = std::minmax_element(report.episodes.begin(), report.episodes.end(),
            [](eval::EpisodeResult const& a, eval::EpisodeResult const& b) { return a.episodeReturn < b.episodeReturn; });
        last.returns = "from " + ValueText(lowest->episodeReturn) + " to " + ValueText(highest->episodeReturn);
    }
    last.agent = list.saved.policyRole;
    last.former = origin_ == EvaluatedAgent::Former;
    if (list.saved.update) AddPart(last.agentNote, "update " + std::to_string(*list.saved.update));
    AddPart(last.agentNote, WhenText(evaluationTime_));
    if (report.curriculum) AddPart(last.agentNote, "stage " + report.curriculum->name);
    if (origin_ == EvaluatedAgent::NotRecorded) AddPart(last.agentNote, "which agent is not recorded");
    return last;
}

EvaluationResults::LastResult EvaluationResults::ResultOf(runtime::EvaluationRecord const& campaign)
{
    LastResult last;
    for (CampaignMetric const& metric : CampaignMetrics(campaign))
    {
        if (metric.gate)
            last.measures.push_back({metric.name, metric.value, true, metric.gate->comparison == ">=", metric.gate->threshold, metric.gate->passed});
        else if (metric.name == "mean_return") last.meanReturn = metric.value;
        else last.measures.push_back({metric.name, metric.value});
    }
    last.episodes = campaign.episodes;
    last.agent = "Update " + std::to_string(campaign.update);
    last.agentNote = "during the training";
    if (!campaign.goal.empty()) AddPart(last.agentNote, campaign.goalReached ? "goal reached" : "goal not reached");
    return last;
}

void EvaluationResults::DrawGoal(Measure const& goal, bool former) const
{
    auto const& metrics = document_.Metrics();
    std::string const target = std::string("target: ") + (goal.atLeast ? "at least " : "at most ") + MetricText(goal.metric, goal.threshold, metrics);
    DrawFigure({MetricTitle(goal.metric, metrics), ScoreText(goal.metric, goal.value, metrics, goal.threshold), target,
        former ? editor::Health::Unknown : PassHealth(goal.passed),
        MetricHelp(goal.metric) + "\nThe target is the one the suite had when it was tested."});
}

void EvaluationResults::DrawLast(LastResult const& last)
{
    BeginCard("last-evaluation", "Last evaluation");
    if (!evaluationError_.empty())
        StatusLine(editor::Health::Watch, "Cannot read this report. Evaluate again.", evaluationError_.c_str());
    if (last.agentNote.empty())
    {
        EndCard();
        return;
    }
    std::size_t const asked = static_cast<std::size_t>(std::count_if(last.measures.begin(), last.measures.end(), [](Measure const& one) { return one.judged; }));
    std::size_t const missed = static_cast<std::size_t>(std::count_if(last.measures.begin(), last.measures.end(), [](Measure const& one) { return one.judged && !one.passed; }));
    std::string const verdict = asked == 0 ? "No pass conditions" : missed == 0 ? "Passed"
        : asked == 1 ? "Failed" : "Failed: " + std::to_string(missed) + " of " + std::to_string(asked) + " conditions";
    TitleVerdict(last.former ? "Former agent: " + verdict : verdict,
        last.former || asked == 0 ? editor::Health::Unknown : PassHealth(missed == 0));
    BeginFigures("last-figures", asked == 0 ? 3 : 4);
    if (asked != 0)
    {
        auto const first = std::find_if(last.measures.begin(), last.measures.end(), [](Measure const& one) { return one.judged && !one.passed; });
        DrawGoal(first != last.measures.end() ? *first : last.measures.front(), last.former);
    }
    if (last.episodesPassed)
    {
        std::size_t const failed = last.assessed - *last.episodesPassed;
        DrawFigure({"Episodes passed", std::to_string(*last.episodesPassed) + " of " + std::to_string(last.assessed),
            failed == 0 ? "none failed" : std::to_string(failed) + " failed"});
    }
    else DrawFigure({"Episodes", std::to_string(last.episodes), ""});
    DrawFigure({"Return per episode", last.meanReturn ? ValueText(*last.meanReturn) : "\xE2\x80\x94", last.returns, editor::Health::Unknown,
        "The mean of what the agent earned in each episode."});
    DrawFigure({"Agent", last.agent.empty() ? "Not recorded" : last.agent, last.agentNote, editor::Health::Unknown,
        last.former ? "The project has another agent now: evaluate again." : ""});
    EndFigures();
    if (last.measures.size() > (asked == 0 ? 0 : 1)
        && FoldLine("Every metric###every-metric", std::to_string(last.measures.size()).c_str(), metricsShown_)) DrawMeasures(last.measures);
    EndCard();
}

void EvaluationResults::DrawMeasures(std::vector<Measure> const& measures) const
{
    auto const& metrics = document_.Metrics();
    if (!BeginList("measures", 3)) return;
    for (Measure const& measure : measures)
    {
        ImGui::TableNextRow();
        ImGui::TableNextColumn();
        ImGui::TextUnformatted(MetricTitle(measure.metric, metrics).c_str());
        ItemTooltip(MetricHelp(measure.metric).c_str());
        ImGui::TableNextColumn();
        ImGui::TextUnformatted((measure.judged ? ScoreText(measure.metric, measure.value, metrics, measure.threshold)
                                               : ScoreText(measure.metric, measure.value, metrics)).c_str());
        ImGui::TableNextColumn();
        if (!measure.judged) continue;
        ImGui::PushStyleColor(ImGuiCol_Text, HealthColor(PassHealth(measure.passed)));
        ImGui::TextUnformatted(((measure.atLeast ? "at least " : "at most ") + MetricText(measure.metric, measure.threshold, metrics)).c_str());
        ImGui::PopStyleColor();
    }
    ImGui::EndTable();
}

void EvaluationResults::DrawEpisodes(bool former)
{
    editor::EvaluationEpisodes const& list = *savedEvaluation_;
    std::size_t const count = list.saved.report.episodes.size();
    if (count == 0) return;
    std::string const subtitle = !list.hasFlags ? "lowest returns first" : list.assessed == 0 ? "no yes/no result recorded"
        : list.failed == 0 ? "all passed" : std::to_string(list.failed) + " failed out of " + std::to_string(list.assessed);
    BeginCard("episodes", "Episodes", subtitle.c_str());
    if (count > ShownEpisodes)
    {
        std::string const link = allEpisodesShown_ ? "Show the first ones###all-episodes" : "Show all " + std::to_string(count) + "###all-episodes";
        ImVec2 const content = ImGui::GetCursorScreenPos();
        CardTitleEnd(ImGui::CalcTextSize(link.c_str(), VisibleEnd(link.c_str())));
        if (ImGui::TextLink(link.c_str())) allEpisodesShown_ = !allEpisodesShown_;
        ImGui::SetCursorScreenPos(content);
    }
    bool const canWatch = watchAvailable_ && !former && !list.saved.report.policySha256.empty();
    std::size_t const rows = allEpisodesShown_ ? count : std::min(count, ShownEpisodes);
    float const rowHeight = ImGui::GetFrameHeight();
    // The buttons already keep the rows apart.
    ImGui::PushStyleVarY(ImGuiStyleVar_CellPadding, 0.F);
    if (BeginList("episode-rows", canWatch ? 6 : 5, rows > EpisodesInSight ? rowHeight * static_cast<float>(EpisodesInSight) : 0.F))
    {
        if (canWatch) ImGui::TableSetupColumn("Watch", ImGuiTableColumnFlags_WidthFixed, ImGui::GetFrameHeight());
        for (auto const& [name, weight] : {std::pair{"Episode", 6.F}, std::pair{"Result", 14.F}, std::pair{"Return", 6.F}, std::pair{"Steps", 6.F}, std::pair{"Seed", 6.F}})
            ImGui::TableSetupColumn(name, ImGuiTableColumnFlags_WidthStretch, weight);
        ImGuiListClipper clipper;
        clipper.Begin(static_cast<int>(rows), rowHeight);
        while (clipper.Step())
            for (int row = clipper.DisplayStart; row < clipper.DisplayEnd; ++row)
            {
                // The rows of the report are the ones to look at; the others follow in the order they were played.
                auto const position = static_cast<std::size_t>(row);
                bool const listed = position < list.rows.size();
                DrawEpisode(listed ? list.rows[position].index : otherEpisodes_[position - list.rows.size()],
                    listed ? list.rows[position].reason : list.completeFlags ? "passed" : "", row == 0, canWatch);
            }
        ImGui::EndTable();
    }
    ImGui::PopStyleVar();
    EndCard();
}

void EvaluationResults::DrawEpisode(std::size_t index, std::string const& reason, bool first, bool canWatch)
{
    eval::EpisodeResult const& episode = savedEvaluation_->saved.report.episodes[index];
    ImGui::TableNextRow();
    ImGui::PushID(static_cast<int>(index));
    if (canWatch)
    {
        ImGui::TableNextColumn();
        if (IconButton("watch", StudioIcon::Train, editingAllowed_ ? "Watch this episode" : "Watch this episode: stop the program that runs first.", editingAllowed_))
            watchRequest_ = index;
        if (first) hotspots_.firstWatch = ItemCenter();
    }
    auto const cell = [](std::string const& text, ImVec4 color) {
        ImGui::TableNextColumn();
        ImGui::AlignTextToFramePadding();
        TrimmedText(text.c_str(), ImGui::GetContentRegionAvail().x, color);
    };
    ImVec4 const body = ImGui::GetStyleColorVec4(ImGuiCol_Text);
    cell("Episode " + std::to_string(index + 1), body);
    cell(reason, reason == "passed" ? MutedText : body);
    cell("return " + ValueText(episode.episodeReturn), MutedText);
    cell(editor::CountText(episode.length, "step"), MutedText);
    cell("seed " + std::to_string(episode.seed), FaintText);
    ImGui::PopID();
}

void EvaluationResults::DrawTraining(Campaigns const& campaigns, editor::EditableSuite const& rules)
{
    auto const& latest = *campaigns.front();
    auto const& metrics = document_.Metrics();
    auto const choices = CampaignMetrics(latest);
    // The first missed condition until another metric is chosen. A suite that only measures has no target.
    std::size_t selected = 0;
    for (std::size_t i = 0; i < choices.size(); ++i)
    {
        if (choices[i].name == historyMetric_) { selected = i; break; }
        if (choices[i].gate && !choices[i].gate->passed && (!choices[selected].gate || choices[selected].gate->passed)) selected = i;
    }
    runtime::EvaluationGate const* const gate = choices.empty() ? nullptr : choices[selected].gate;
    std::string const target = gate == nullptr ? std::string()
        : std::string("target: ") + (gate->comparison == ">=" ? "at least " : "at most ") + MetricText(gate->metric, gate->threshold, metrics);
    BeginCard("training", "During training", target.c_str(), "The evaluations the training runs by itself, with the conditions the suite had then.");
    if (choices.size() > 1)
    {
        ImVec2 const content = ImGui::GetCursorScreenPos();
        float const width = std::min(ImGui::GetContentRegionAvail().x * 0.5F, MetricChoiceInEms * ImGui::GetFontSize());
        CardTitleEnd(ImVec2(width, ImGui::GetFrameHeight()));
        ImGui::SetNextItemWidth(width);
        if (ImGui::BeginCombo("##history-metric", MetricTitle(choices[selected].name, metrics).c_str()))
        {
            for (std::size_t i = 0; i < choices.size(); ++i)
            {
                if (ImGui::Selectable((MetricTitle(choices[i].name, metrics) + "###" + choices[i].name).c_str(), i == selected))
                {
                    selected = i;
                    historyMetric_ = choices[i].name;
                }
                ItemTooltip(MetricHelp(choices[i].name).c_str());
                if (!choices[i].gate && hotspots_.firstMeasurement.y == 0.F) hotspots_.firstMeasurement = ItemCenter();
            }
            ImGui::EndCombo();
        }
        else hotspots_.metricSelector = ItemCenter();
        ItemTooltip(MetricHelp(choices[selected].name).c_str());
        ImGui::SetCursorScreenPos(content);
    }
    if (!choices.empty()) DrawCurve(choices[selected].name, choices[selected].value, choices[selected].gate, campaigns);
    bool const every = FoldLine("Every evaluation###campaigns", std::to_string(campaigns.size()).c_str(), campaignsShown_);
    if (best_ && bestError_.empty()) DrawBestLine(rules);
    if (every) DrawCampaigns(campaigns);
    EndCard();
}

void EvaluationResults::DrawCurve(std::string const& name, double value, runtime::EvaluationGate const* gate, Campaigns const& campaigns)
{
    auto const& metrics = document_.Metrics();
    editor::Series const history = TrainingHistory(campaigns, CampaignMetric{name, value, gate});
    if (history.values.empty())
    {
        BeginFigures("training-figure", 1);
        DrawFigure({MetricTitle(name, metrics), gate ? ScoreText(name, value, metrics, gate->threshold) : ScoreText(name, value, metrics),
            "update " + std::to_string(campaigns.front()->update), gate ? PassHealth(gate->passed) : editor::Health::Unknown, MetricHelp(name)});
        EndFigures();
        return;
    }
    constexpr ImPlotFlags Flags = ImPlotFlags_NoLegend | ImPlotFlags_NoMenus | ImPlotFlags_NoBoxSelect | ImPlotFlags_NoMouseText;
    ImPlot::PushStyleVar(ImPlotStyleVar_FitPadding, CurveMargin);
    if (!ImPlot::BeginPlot("##training-history", ImVec2(-1.F, ImGui::GetFontSize() * CurveHeightInEms), Flags))
    {
        ImPlot::PopStyleVar();
        return;
    }
    ImPlot::SetupAxes(nullptr, nullptr, ImPlotAxisFlags_AutoFit, ImPlotAxisFlags_AutoFit);
    bool const rate = editor::IsRateMetric(name);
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
    ImPlot::PopStyleVar();
    hotspots_.curve = ItemCenter();
    ItemTooltip("One point per evaluation, update after update, with the same conditions and as many episodes. The stage of a curriculum can change along the way.");
}

void EvaluationResults::DrawCampaigns(Campaigns const& campaigns)
{
    bool const anyGoal = std::any_of(campaigns.begin(), campaigns.end(),
        [](runtime::EvaluationRecord const* campaign) { return !campaign->goal.empty(); });
    // Each evaluation keeps its own targets: the older ones may have had others.
    if (ImGui::BeginTable("evaluation-campaigns", anyGoal ? 4 : 3, ImGuiTableFlags_BordersInnerH))
    {
        ImGui::TableSetupColumn("Evaluation", ImGuiTableColumnFlags_WidthStretch, 1.2F);
        ImGui::TableSetupColumn("Conditions", ImGuiTableColumnFlags_WidthStretch, 2.5F);
        if (anyGoal) ImGui::TableSetupColumn("Training goal", ImGuiTableColumnFlags_WidthStretch, 0.9F);
        ImGui::TableSetupColumn("Result", ImGuiTableColumnFlags_WidthStretch, 2.F);
        ImGui::PushStyleColor(ImGuiCol_Text, MutedText);
        ImGui::TableHeadersRow();
        ImGui::PopStyleColor();
        std::size_t const shown = allCampaignsShown_ ? campaigns.size() : std::min(campaigns.size(), ShownCampaigns);
        for (std::size_t row = 0; row < shown; ++row) DrawCampaignRow(*campaigns[row], anyGoal);
        ImGui::EndTable();
    }
    if (campaigns.size() <= ShownCampaigns) return;
    std::string const label = allCampaignsShown_ ? std::string("Show the latest ones only###all-campaigns")
        : "Show all " + std::to_string(campaigns.size()) + " evaluations###all-campaigns";
    if (ImGui::TextLink(label.c_str())) allCampaignsShown_ = !allCampaignsShown_;
}

void EvaluationResults::DrawCampaignRow(runtime::EvaluationRecord const& campaign, bool withGoal)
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
        ItemTooltip("This evaluation made its policy the BEST; a later one replaced it.");
    }
    ImGui::TableNextColumn();
    for (runtime::EvaluationGate const& gate : campaign.gates)
    {
        ImGui::PushStyleColor(ImGuiCol_Text, gate.passed ? ImGui::GetStyleColorVec4(ImGuiCol_Text) : HealthColor(editor::Health::Watch));
        ImGui::TextWrapped("%s  %s  (%s %s)", gate.metric.c_str(),
            ScoreText(gate.metric, gate.value, document_.Metrics(), gate.threshold).c_str(), gate.comparison.c_str(),
            MetricText(gate.metric, gate.threshold, document_.Metrics()).c_str());
        ImGui::PopStyleColor();
        ItemTooltip(MetricHelp(gate.metric).c_str());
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

EvaluationResults::Match EvaluationResults::ReadMatch(std::filesystem::path const& file, std::string const& suite)
{
    std::ifstream input(file);
    if (!input) throw std::runtime_error("Check that the match file is readable.");
    auto const report = nlohmann::json::parse(input);
    if (report.at("suite") != suite) throw std::runtime_error("The match belongs to another suite.");
    auto const& episodes = report.at("episodes");
    if (!episodes.is_array() || episodes.empty()) throw std::runtime_error("The match contains no episodes.");
    auto const& opponent = report.at("opponent");
    auto remaining = static_cast<std::uint64_t>(episodes.size());
    auto const count = [&](char const* name) {
        auto const& value = opponent.at(name);
        if (!value.is_number_unsigned() || value.get<std::uint64_t>() > remaining)
            throw std::runtime_error("The match scores disagree with the episode count.");
        remaining -= value.get<std::uint64_t>();
        return std::to_string(value.get<std::uint64_t>());
    };
    Match match;
    std::string const wins = count("wins"), draws = count("draws"), losses = count("losses");
    if (remaining) throw std::runtime_error("Some episodes have no outcome.");
    match.scores = wins + " / " + draws + " / " + losses;
    auto const digest = [](nlohmann::json const& value) {
        auto const text = value.get<std::string>();
        if (text.size() != 64 || text.find_first_not_of("0123456789abcdef") != std::string::npos)
            throw std::runtime_error("A policy identifier is invalid.");
        return text.substr(0, 10);
    };
    match.agent = digest(report.at("policy_sha256"));
    match.opponent = digest(opponent.at("sha256"));
    if (report.contains("update") && report.at("update").is_number_unsigned()) match.update = report.at("update").get<std::uint64_t>();
    if (report.contains("gates") && !report.at("gates").empty()) match.passed = report.at("passed").get<bool>();
    return match;
}

void EvaluationResults::RefreshMatch(std::string const& suite)
{
    auto const file = checkpoints_ / ("match_" + suite + ".json");
    std::error_code error;
    auto const time = std::filesystem::last_write_time(file, error);
    if (file == matchFile_ && time == matchTime_) return;
    matchFile_ = file;
    matchTime_ = time;
    matchError_.clear();
    match_ = {};
    if (!error)
    {
        try { match_ = ReadMatch(file, suite); }
        catch (std::exception const& failure) { matchError_ = failure.what(); }
    }
    else if (error != std::errc::no_such_file_or_directory) matchError_ = error.message();
}

void EvaluationResults::DrawMatch() const
{
    BeginCard("match", "Fixed opponent", nullptr, "The last match against the opponent chosen in Launch settings.");
    if (!matchError_.empty())
    {
        StatusLine(editor::Health::Watch, "The last match cannot be read. Evaluate again.", matchError_.c_str());
        EndCard();
        return;
    }
    if (match_.passed) TitleVerdict(*match_.passed ? "Passed" : "Failed", PassHealth(*match_.passed));
    BeginFigures("match-figures", 3);
    DrawFigure({"Wins / draws / losses", match_.scores, ""});
    // Neither policy may still be the one of the project: their identifiers say which ones played.
    DrawFigure({"Agent", match_.update > 0 ? "Update " + std::to_string(match_.update) : match_.agent, match_.update > 0 ? match_.agent : ""});
    DrawFigure({"Opponent", match_.opponent, match_.agent == match_.opponent ? "same policy as the agent" : ""});
    EndFigures();
    EndCard();
}

void EvaluationResults::RefreshBest(std::string const& suite)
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

void EvaluationResults::DrawBest(editor::EditableSuite const& rules, bool inTraining) const
{
    if (!bestError_.empty())
    {
        BeginCard("best", "BEST");
        StatusLine(editor::Health::Watch, "The BEST policy cannot be used.", bestError_.c_str());
        EndCard();
        return;
    }
    if (!best_)
    {
        if (!historicalBest_ || historicalBest_->suite != rules.name) return;
        std::string note = historicalBest_->role;
        if (historicalBest_->sourceUpdate) AddPart(note, "update " + std::to_string(*historicalBest_->sourceUpdate));
        BeginCard("best", "Packaged BEST", note.c_str(), historicalBest_->file.string().c_str());
        EndCard();
        return;
    }
    // Beside the evaluations of the training, which promoted it, when there are some.
    if (inTraining) return;
    BestText const text = DescribeBest(rules);
    BeginCard("best", "BEST", text.note.c_str(), text.help.c_str());
    EndCard();
}

EvaluationResults::BestText EvaluationResults::DescribeBest(editor::EditableSuite const& rules) const
{
    // The metrics the suite judges on; the others are in the tooltip.
    auto const judged = [&rules](std::string const& metric) {
        return std::any_of(rules.gates.begin(), rules.gates.end(), [&](editor::EditableGate const& gate) { return gate.metric == metric; })
            || std::any_of(rules.ranking.begin(), rules.ranking.end(), [&](editor::EditableRank const& rank) { return rank.metric == metric; });
    };
    BestText best;
    best.note = "update " + std::to_string(best_->update);
    std::string all;
    auto const add = [&](std::string const& metric, std::string const& text) {
        if (judged(metric)) AddPart(best.note, text);
        all += text + "\n";
    };
    add("success_rate", "termination rate " + ScoreText("success_rate", best_->report.successRate, document_.Metrics()));
    add("mean_return", "return per episode " + ValueText(best_->report.meanReturn));
    for (eval::NamedValue const& aggregate : best_->report.aggregates)
        add(aggregate.name, aggregate.name + " " + ScoreText(aggregate.name, aggregate.value, document_.Metrics()));
    best.help = "The agent that did best in the evaluations of the training.\n" + all
        + "Termination rate (success_rate) includes both successes and failures.\n" + best_->policy.string();
    return best;
}

void EvaluationResults::DrawBestLine(editor::EditableSuite const& rules) const
{
    BestText const text = DescribeBest(rules);
    float const gap = ImGui::GetStyle().ItemInnerSpacing.x;
    float const width = ImGui::CalcTextSize("BEST").x + gap + ImGui::CalcTextSize(text.note.c_str()).x;
    // At the right end of the line of the fold; under it when the page is narrow.
    ContinueLine(width, ImGui::GetFontSize() * 2.F);
    ImGui::SetCursorPosX(ImGui::GetCursorPosX() + std::max(0.F, ImGui::GetContentRegionAvail().x - width));
    ImGui::BeginGroup();
    ImGui::AlignTextToFramePadding();
    TrimmedText("BEST", ImGui::GetContentRegionAvail().x, PrimaryAccent);
    ImGui::SameLine(0.F, gap);
    ImGui::AlignTextToFramePadding();
    TrimmedText(text.note.c_str(), ImGui::GetContentRegionAvail().x, MutedText);
    ImGui::EndGroup();
    ItemTooltip(text.help.c_str());
}

} // namespace ppokit::studio
