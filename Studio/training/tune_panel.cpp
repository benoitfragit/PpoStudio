// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Implementation of "Find good settings" (tune_panel.hpp).
 */
#include "tune_panel.hpp"

#include "studio_icons.hpp"
#include "studio_theme.hpp"
#include "view_layout.hpp"

#include "ppokit/editor/number_text.hpp"
#include "ppokit/editor/seed_trial.hpp"
#include "ppokit/editor/settings_layout.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <map>
#include <sstream>
#include <system_error>
#include <utility>

namespace ppokit::studio {
namespace {

namespace fs = std::filesystem;

/** @brief Longest progress bar of a search or of a trial, in font sizes. */
constexpr float ProgressBarWidthInEms = 28.F;
/** @brief Characters of the last console line shown under the progress. */
constexpr std::size_t ConsoleLineCapacity = 110;
/** @brief Significant digits of a margin in a sentence. */
constexpr int MarginDigits = 2;
/** @brief Columns of the leaderboard beside one per rung: rank, candidate, changes. */
constexpr int FixedColumns = 3;
constexpr char CurrentSettings[] = "your current settings";

constexpr char SearchLabel[] = "Find good settings";
constexpr char ApplyLabel[] = "Apply these settings";
constexpr char WhatItDoes[] =
    "Trains about fifteen variations of these settings (learning rates, exploration, clip, epochs, "
    "minibatch, horizon, lambda) for a short time, keeps the best third twice, and ranks the finalists on "
    "your evaluation suite. It costs about five short trainings. Your settings change only when you click Apply.";

/** @brief Date of a file as a number; 0 when it does not exist. */
long long FileDate(fs::path const& file)
{
    std::error_code error;
    fs::file_time_type const time = fs::last_write_time(file, error);
    return error ? 0 : static_cast<long long>(time.time_since_epoch().count());
}

/** @brief The verdict of the summary file; unknown when it does not exist or does not say. */
TuneVerdict ReadTuneVerdict(fs::path const& summary)
{
    std::ifstream stream(summary, std::ios::binary);
    std::ostringstream text;
    text << stream.rdbuf();
    return ParseTuneVerdict(text.str());
}

TuneRow RowOf(editor::TuneDocument const& document, editor::TuneEntry const& entry)
{
    TuneRow row;
    row.rank = entry.rank == 0 ? std::string("-") : std::to_string(entry.rank);
    row.name = entry.candidate.name;
    row.intent = entry.candidate.intent;
    for (std::size_t rung = 0; rung < document.rungUpdates.size(); ++rung)
    {
        row.scores.push_back(rung < entry.rungs.size() ? editor::TuneScoreText(entry.rungs[rung]) : std::string("-"));
    }
    row.changes = editor::TuneChangesLine(entry.candidate.changes);
    row.winner = !document.winner.empty() && entry.candidate.name == document.winner;
    row.current = entry.candidate.name == editor::TuneBaselineName;
    return row;
}

std::string SeedText(editor::TuneSeedScore const& result)
{
    if (result.stoppedAt) return "stopped at update " + std::to_string(*result.stoppedAt);
    std::string text = result.score ? editor::GeneralText(*result.score, 8) : "failed";
    if (result.curriculumCompletedAt)
    {
        text += " (curriculum completed at update " + std::to_string(*result.curriculumCompletedAt) + ")";
    }
    return text;
}

/** @brief Pair the last rung by seed, never by file order. Do not silently drop failed runs. */
std::vector<std::string> CompareSeeds(editor::TuneDocument const& document)
{
    if (!document.complete || !document.problem.empty() || document.challenger.empty()
        || document.challenger == editor::TuneBaselineName || document.seeds.size() < 2
        || document.rungUpdates.empty() || document.rungsDone != document.rungUpdates.size()
        || document.budgetUpdates == 0 || document.rungUpdates.back() != document.budgetUpdates)
    {
        return {};
    }
    auto const* current = editor::TuneBaseline(document);
    auto const* other = editor::FindTuneEntry(document, document.challenger);
    using Scores = std::map<std::uint64_t, editor::TuneSeedScore const*>;
    auto index = [&](editor::TuneEntry const* entry, Scores& scores) {
        if (!entry || entry->rungs.size() != document.rungUpdates.size()) return false;
        auto const sameName = [&](editor::TuneEntry const& candidate) {
            return candidate.candidate.name == entry->candidate.name;
        };
        if (std::count_if(document.candidates.begin(), document.candidates.end(), sameName) != 1) return false;
        auto const& last = entry->rungs.back();
        if (last.rung != document.rungUpdates.size() || last.updates != document.budgetUpdates
            || last.seeds.size() != document.seeds.size()) return false;
        for (auto const& result : last.seeds)
        {
            if ((result.score && !std::isfinite(*result.score))
                || (result.stoppedAt && (result.score || result.curriculumCompletedAt || *result.stoppedAt >= last.updates))
                || (result.curriculumCompletedAt && *result.curriculumCompletedAt >= last.updates)
                || !scores.emplace(result.seed, &result).second)
            {
                return false;
            }
        }
        return true;
    };
    Scores baseline;
    Scores challenger;
    if (!index(current, baseline) || !index(other, challenger)) return {};
    std::vector<std::string> lines;
    lines.reserve(document.seeds.size() + 1);
    std::size_t paired = 0;
    lines.push_back(document.suite + " / " + document.rankBy
        + (document.higherIsBetter ? " (higher is better)" : " (lower is better)")
        + " / budget: " + std::to_string(document.budgetUpdates) + " updates");
    for (auto seed : document.seeds)
    {
        auto const left = baseline.find(seed);
        auto const right = challenger.find(seed);
        if (left == baseline.end() || right == challenger.end()) return {};
        if (left->second->score && right->second->score) ++paired;
        lines.push_back("Seed " + std::to_string(seed) + "   current: " + SeedText(*left->second)
            + "   " + document.challenger + ": " + SeedText(*right->second));
        baseline.erase(left); // Each requested seed must match exactly once.
    }
    lines.front() += " / both scored: " + std::to_string(paired) + " of " + std::to_string(document.seeds.size());
    return lines;
}

/** @brief The score of an entry at the last rung it reached; nothing without an evaluated one. */
std::optional<double> LastScore(editor::TuneEntry const* entry)
{
    if (entry == nullptr || entry->rungs.empty() || entry->rungs.back().evaluated == 0)
    {
        return std::nullopt;
    }
    return entry->rungs.back().mean;
}

/** @brief Whether a winner's lead over the current settings is clear (see TuneClearMargin). */
bool ClearLead(double margin, std::optional<double> baseline)
{
    double const scale = baseline ? std::abs(*baseline) * TuneClearShare : 0.0;
    return margin >= std::max(TuneClearMargin, scale);
}

/** @brief A winner offered for Apply, said with the confidence the verdict allows. */
void DescribeWinner(editor::TuneDocument const& document, TuneVerdict const& verdict, TuneModel& model)
{
    std::string const ranked = "Ranked by " + document.rankBy + " on suite '" + document.suite + "'.";
    std::optional<double> const baseline = LastScore(editor::TuneBaseline(document));
    if (verdict.margin && !ClearLead(*verdict.margin, baseline))
    {
        model.state = TuneModel::State::NoClearWinner;
        model.headline = "No clear winner: the search was too short to tell the candidates from your settings.";
        model.detail = "'" + document.winner + "' came first by only " + editor::GeneralText(*verdict.margin, MarginDigits)
            + " of " + document.rankBy + ". Keep your settings, or search again with more updates. " + ranked;
        return;
    }
    model.state = TuneModel::State::WinnerReady;
    model.detail = verdict.margin ? ranked + " Nothing is changed until you apply."
                                  : ranked + " The search does not say by how much it beats your settings: a short "
                                             "search can crown noise, so compare the scores above before applying.";
    model.changes = editor::DescribeTuneChanges(editor::TuneWinner(document)->candidate.changes);
    model.canApply = true;
    model.clearLead = verdict.margin.has_value();
}

/** @brief The headline and the detail of a document no search is running on. */
void DescribeAtRest(editor::TuneDocument const& document, TuneVerdict const& verdict, TuneModel& model)
{
    model.headline = editor::DescribeTuneOutcome(document);
    if (!document.problem.empty())
    {
        model.state = TuneModel::State::Unfinished;
        model.headline = "The last search does not read.";
        model.detail = document.problem + " Search again to replace it.";
    }
    else if (!document.complete)
    {
        model.state = TuneModel::State::Unfinished;
        model.detail = "It was stopped before its end: there is no winner. Search again to get one.";
    }
    else if (editor::TuneWinner(document) == nullptr)
    {
        model.state = TuneModel::State::NoWinner;
        model.detail = "The Console of that search says why.";
    }
    else if (!editor::TuneWinnerDiffers(document) || verdict.winnerIsCurrent.value_or(false))
    {
        model.state = TuneModel::State::CurrentWon;
        model.detail = "Ranked by " + document.rankBy + " on suite '" + document.suite + "'.";
    }
    else
    {
        DescribeWinner(document, verdict, model);
    }
}

} // namespace

TuneVerdict ParseTuneVerdict(std::string const& summaryText)
{
    TuneVerdict verdict;
    nlohmann::json const json = nlohmann::json::parse(summaryText, nullptr, false);
    if (!json.is_object())
    {
        return verdict;
    }
    // The fields may stand at the top of the summary or in its "winner" object.
    auto const winner = json.find("winner");
    bool const nested = winner != json.end() && winner->is_object();
    for (nlohmann::json const* const place : {&json, nested ? &*winner : &json})
    {
        auto const current = place->find("winner_is_current");
        if (current != place->end() && current->is_boolean())
        {
            verdict.winnerIsCurrent = current->get<bool>();
        }
        // ppokit-run tune writes the winner's lead as "difference" ("margin" is the lead it needed);
        // a summary without "difference" gives its lead as "margin".
        auto const difference = place->find("difference");
        auto const lead = difference != place->end() ? difference : place->find("margin");
        if (lead != place->end() && lead->is_number() && std::isfinite(lead->get<double>()))
        {
            verdict.margin = lead->get<double>();
        }
    }
    return verdict;
}

TuneModel BuildTuneModel(editor::TuneDocument const& document, bool searching, TuneVerdict const& verdict)
{
    TuneModel model;
    if (document.present && document.problem.empty())
    {
        for (std::uint64_t const updates : document.rungUpdates)
        {
            model.columns.push_back(editor::CountText(updates, "update"));
        }
        for (editor::TuneEntry const& entry : document.candidates)
        {
            model.rows.push_back(RowOf(document, entry));
        }
    }
    if (searching)
    {
        model.state = TuneModel::State::Searching;
        model.headline = "Searching for good settings.";
        model.detail = "Stop, in the top bar, ends the search; your settings stay as they are.";
        return model;
    }
    if (!document.present)
    {
        model.state = TuneModel::State::NotSearched;
        model.headline = "Not searched yet.";
        return model;
    }
    DescribeAtRest(document, verdict, model);
    if (model.state == TuneModel::State::CurrentWon || model.state == TuneModel::State::WinnerReady
        || model.state == TuneModel::State::NoClearWinner)
    {
        model.seedComparison = CompareSeeds(document);
        model.inconsistentSeedSummary = !document.challenger.empty() && document.seeds.size() >= 2
            && model.seedComparison.empty();
    }
    return model;
}

std::vector<std::string> TuneArguments(fs::path const& project, std::size_t parallel, std::uint64_t budgetUpdates)
{
    std::vector<std::string> arguments{"tune", "--project", project.u8string(), "--parallel",
        std::to_string(std::max<std::size_t>(1, parallel))};
    if (budgetUpdates != editor::DefaultTuneBudgetUpdates)
    {
        arguments.insert(arguments.end(), {"--budget-updates", std::to_string(budgetUpdates)});
    }
    return arguments;
}

std::string DescribeTuneProgress(editor::TuneProgress const& progress)
{
    if (progress.rung == 0)
    {
        return "Searching: the program is starting.";
    }
    return "Searching: rung " + std::to_string(progress.rung) + " of " + std::to_string(progress.rungs) + ", run "
        + std::to_string(std::min(progress.done + 1, progress.total)) + " of " + std::to_string(progress.total) + ".";
}

ToolProgress ReadToolProgress(TuneContext const& context)
{
    static std::vector<std::string> const nothing;
    std::vector<std::string> const& console = context.console != nullptr ? *context.console : nothing;
    if (context.tryingChange)
    {
        editor::SeedTrialProgress const trial = editor::ParseSeedTrialProgress(console);
        if (trial.total == 0) return {"Trying: the program is starting.", 0.F};
        return {"Trying: " + std::to_string(trial.done) + " of " + std::to_string(trial.total) + " trainings done.",
            static_cast<float>(trial.done) / static_cast<float>(trial.total)};
    }
    editor::TuneProgress const search = editor::ParseTuneProgress(console);
    return {DescribeTuneProgress(search), static_cast<float>(search.Fraction())};
}

void DrawToolProgress(TuneContext const& context)
{
    ToolProgress const progress = ReadToolProgress(context);
    ImGui::BeginGroup();
    StatusLine(editor::Health::Good, progress.text.c_str());
    ThinBar(progress.fraction, std::min(ImGui::GetFontSize() * ProgressBarWidthInEms, ImGui::GetContentRegionAvail().x));
    ImGui::EndGroup();
    ItemTooltip("Stop, in the top bar, ends it. Your settings stay as they are.");
    // Its line is there before the program says anything: what is under it does not move.
    std::string const last = context.console != nullptr && !context.console->empty()
        ? editor::ShortenText(context.console->back(), ConsoleLineCapacity) : std::string(" ");
    MonoText(last.c_str(), FaintText);
}

TunePanel::TunePanel(fs::path checkpoints) : checkpoints_(std::move(checkpoints)) {}

void TunePanel::ReadWhenChanged(bool searching)
{
    long long const stamp = FileDate(editor::TuneSummaryPath(checkpoints_));
    if (read_ && stamp == stamp_ && searching == searching_)
    {
        return;
    }
    stamp_ = stamp;
    searching_ = searching;
    read_ = true;
    document_ = editor::ReadTuneDocument(checkpoints_);
    if (!searching && document_.complete && document_.challenger != expandedChallenger_)
    {
        expandedChallenger_.clear();
    }
    verdict_ = ReadTuneVerdict(editor::TuneSummaryPath(checkpoints_));
    model_ = BuildTuneModel(document_, searching, verdict_);
}

float TunePanel::ButtonWidth()
{
    return IconLabelButtonWidth(SearchLabel);
}

bool TunePanel::DrawButton(TuneContext const& context)
{
    hotspots_ = Hotspots{};
    if (context.searching || context.tryingChange) return false;
    char const* blocked = nullptr;
    if (!context.runner) blocked = "The search is made by ppokit-run: this project trains with its own program.";
    else if (!context.hasSuite) blocked = "Add an evaluation suite first (Evaluation page): it is what ranks the candidates.";
    else if (!context.idle) blocked = "A program is running: the search can start when it has ended.";
    bool const clicked = IconLabelButton(SearchLabel, StudioIcon::Search, blocked != nullptr ? blocked : WhatItDoes, blocked == nullptr);
    hotspots_.search = ItemCenter();
    return clicked;
}

std::optional<TuneAction> TunePanel::Draw(TuneContext const& context)
{
    ReadWhenChanged(context.searching);
    if (context.searching)
    {
        DrawToolProgress(context);
    }
    else if (model_.state == TuneModel::State::NotSearched)
    {
        return std::nullopt;
    }
    else
    {
        bool const fine = model_.state == TuneModel::State::WinnerReady || model_.state == TuneModel::State::CurrentWon
            || model_.state == TuneModel::State::NoClearWinner;
        StatusLine(fine ? editor::Health::Good : editor::Health::Watch, model_.headline.c_str(), model_.detail.c_str());
    }
    bool const apply = DrawWinner(context);
    DrawLeaderboard();
    DrawSeeds();
    return apply ? std::optional<TuneAction>(TuneAction::Apply) : std::nullopt;
}

void TunePanel::DrawSeeds()
{
    if (model_.inconsistentSeedSummary)
    {
        MutedWrapped("Cannot compare scores by seed: inconsistent summary.");
        return;
    }
    if (model_.seedComparison.empty()) return;
    bool open = !expandedChallenger_.empty();
    bool const before = open;
    FoldLine("Scores by seed###tune_seed_comparison", nullptr, open);
    hotspots_.compare = ItemCenter();
    if (open != before) expandedChallenger_ = open ? document_.challenger : std::string{};
    if (!open) return;
    MutedWrapped("Only seeds with scores for both finalists can be compared.");
    for (std::string const& line : model_.seedComparison) ImGui::TextWrapped("%s", line.c_str());
}

bool TunePanel::DrawWinner(TuneContext const& context)
{
    if (context.searching || !model_.canApply)
    {
        return false;
    }
    for (std::string const& line : model_.changes)
    {
        ImGui::Bullet();
        ImGui::TextWrapped("%s", line.c_str());
    }
    bool clicked = false;
    ImGui::BeginDisabled(!context.idle);
    // A lead the search does not quantify is offered, not recommended.
    if (model_.clearLead ? AccentButton(ApplyLabel) : ImGui::Button(ApplyLabel))
    {
        clicked = true;
    }
    ImGui::EndDisabled();
    hotspots_.apply = ItemCenter();
    ItemTooltip("Writes these values into training.json. The former file is kept beside it as "
                "training.json.before-tune.");
    ImGui::Spacing();
    return clicked;
}

namespace {

/** @brief Fix widths on the first frame so wrapping the last cell never moves the links on the next. */
struct LeaderboardWidths final
{
    float rank = ImGui::CalcTextSize("Rank").x;
    float candidate = ImGui::CalcTextSize("Candidate").x;
    std::array<float, editor::TuneRungCount> scores{};

    bool Fit(TuneModel const& model, std::size_t shown)
    {
        if (model.columns.size() > scores.size()) return false;
        for (std::size_t i = 0; i < model.columns.size(); ++i)
        {
            scores[i] = ImGui::CalcTextSize(model.columns[i].c_str()).x;
        }
        PushMonoFont();
        for (std::size_t index = 0; index < shown; ++index)
        {
            TuneRow const& row = model.rows[index];
            rank = std::max(rank, ImGui::CalcTextSize(row.rank.c_str()).x);
            candidate = std::max(candidate, ImGui::CalcTextSize(row.name.c_str()).x);
            for (std::size_t i = 0; i < row.scores.size(); ++i)
            {
                scores[i] = std::max(scores[i], ImGui::CalcTextSize(row.scores[i].c_str()).x);
            }
        }
        float required = rank + candidate + ImGui::CalcTextSize(CurrentSettings).x;
        PopMonoFont();
        for (float score : scores) required += score;
        required += 2.F * ImGui::GetStyle().CellPadding.x * static_cast<float>(model.columns.size() + 2);
        return required <= ImGui::GetContentRegionAvail().x;
    }
};

void StackedScores(TuneRow const& row, std::vector<std::string> const& columns, ImVec4 color)
{
    PushMonoFont();
    ImGui::PushTextWrapPos();
    ImGui::TextColored(color, "%s  %s", row.rank.c_str(), row.name.c_str());
    ItemTooltip(row.intent.c_str());
    float const right = ImGui::GetCursorScreenPos().x + ImGui::GetContentRegionAvail().x;
    for (std::size_t i = 0; i < columns.size(); ++i)
    {
        char const* label = columns[i].c_str();
        char const* score = row.scores[i].c_str();
        float const width = ImGui::CalcTextSize(label).x + ImGui::CalcTextSize(": ").x + ImGui::CalcTextSize(score).x;
        if (i != 0 && ImGui::GetItemRectMax().x + ImGui::GetStyle().ItemSpacing.x + width <= right)
        {
            ImGui::SameLine();
        }
        ImGui::TextColored(color, "%s: %s", label, score);
    }
    ImGui::PopTextWrapPos();
    PopMonoFont();
}

} // namespace

namespace {

/** @brief The columns of the leaderboard, and their titles over the first rows. */
void SetUpLeaderboard(TuneModel const& model, LeaderboardWidths const& widths, bool titles)
{
    ImGui::TableSetupColumn("Rank", ImGuiTableColumnFlags_WidthFixed, widths.rank);
    ImGui::TableSetupColumn("Candidate", ImGuiTableColumnFlags_WidthFixed, widths.candidate);
    for (std::size_t i = 0; i < model.columns.size(); ++i)
        ImGui::TableSetupColumn(model.columns[i].c_str(), ImGuiTableColumnFlags_WidthFixed, widths.scores[i]);
    ImGui::TableSetupColumn("Changes", ImGuiTableColumnFlags_WidthStretch);
    if (!titles) return;
    ImGui::PushStyleColor(ImGuiCol_Text, MutedText);
    ImGui::PushStyleColor(ImGuiCol_TableHeaderBg, IM_COL32_BLACK_TRANS);
    ImGui::TableHeadersRow();
    ImGui::PopStyleColor(2);
}

/** @brief The rank, the name and the scores of a candidate, a cell each. */
void DrawScores(TuneRow const& row, ImVec4 color)
{
    MonoText(row.rank.c_str(), color);
    ImGui::TableNextColumn();
    MonoText(row.name.c_str(), color);
    ItemTooltip(row.intent.c_str());
    for (std::string const& score : row.scores)
    {
        ImGui::TableNextColumn();
        MonoText(score.c_str(), color);
    }
    ImGui::TableNextColumn();
}

/** @brief The candidates from `first` to `last`, a line each; one under the other where the columns do not fit. */
void DrawCandidates(char const* id, TuneModel const& model, LeaderboardWidths const& widths, bool stacked, std::size_t first, std::size_t last)
{
    int const columns = stacked ? 1 : FixedColumns + static_cast<int>(model.columns.size());
    if (!ImGui::BeginTable(id, columns, ImGuiTableFlags_BordersInnerH | ImGuiTableFlags_SizingFixedFit)) return;
    if (stacked) ImGui::TableSetupColumn("Results", ImGuiTableColumnFlags_WidthStretch);
    else SetUpLeaderboard(model, widths, first == 0);
    for (std::size_t index = first; index < last; ++index)
    {
        TuneRow const& row = model.rows[index];
        ImVec4 const color = row.winner ? HealthColor(editor::Health::Good) : ImGui::GetStyleColorVec4(ImGuiCol_Text);
        ImGui::TableNextRow();
        ImGui::TableNextColumn();
        if (stacked) StackedScores(row, model.columns, color);
        else DrawScores(row, color);
        ImGui::PushTextWrapPos();
        MonoText(row.current ? CurrentSettings : row.changes.c_str(), FaintText);
        ImGui::PopTextWrapPos();
    }
    ImGui::EndTable();
}

} // namespace

void TunePanel::DrawLeaderboard()
{
    std::size_t const count = model_.rows.size();
    if (count == 0) return;
    std::size_t const best = std::min(count, TuneRowsShown);
    LeaderboardWidths widths;
    // Measured on every candidate: the columns stay where they are when the others are shown.
    bool const stacked = !widths.Fit(model_, count);
    DrawCandidates("tune-leaderboard", model_, widths, stacked, 0, best);
    if (count == best) return;
    if (FoldLine("Other candidates###tune-others", std::to_string(count - best).c_str(), allShown_))
        DrawCandidates("tune-other-candidates", model_, widths, stacked, best, count);
}

} // namespace ppokit::studio
