// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief "Find good settings" on the Training page, run headless: what the section shows
 *        before a search, while it runs and after it (a winner, the current settings best,
 *        a search stopped before its end), its two buttons, and the page without the section.
 */
#include "train_settings_view.hpp"

#include <imgui.h>
#include <imgui_internal.h>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace fs = std::filesystem;
using namespace ppokit;
using core::PpoParameter;
using studio::TuneAction;
using studio::TuneModel;

int failures = 0;

void Check(bool condition, std::string const& description)
{
    if (!condition)
    {
        std::cerr << "FAILED: " << description << '\n';
        ++failures;
    }
}

bool Has(std::string const& text, char const* part)
{
    return text.find(part) != std::string::npos;
}

void WriteText(fs::path const& file, std::string const& text)
{
    fs::create_directories(file.parent_path());
    std::ofstream(file, std::ios::binary) << text;
}

editor::TuneRungResult Ranked(std::size_t rung, std::uint64_t updates, double score, std::size_t rank, bool kept)
{
    editor::TuneRungResult result;
    result.rung = rung;
    result.updates = updates;
    // Two seeds that agree: one seed alone leaves the noise unmeasured, and the current settings would stay.
    result.seeds = {{1, score, score}, {2, score, score}};
    result.rank = rank;
    result.kept = kept;
    editor::SummarizeTuneRung(result);
    return result;
}

editor::TuneEntry Entry(std::string name, std::vector<editor::TuneChange> changes, std::vector<editor::TuneRungResult> rungs)
{
    editor::TuneEntry entry;
    entry.candidate.name = std::move(name);
    entry.candidate.intent = "what " + entry.candidate.name + " tries";
    entry.candidate.changes = std::move(changes);
    entry.rungs = std::move(rungs);
    return entry;
}

/** @brief A search of seven candidates on two rungs; `lr_high` wins unless `currentWins`. */
editor::TuneDocument Search(bool currentWins, bool complete)
{
    editor::TuneDocument document;
    document.present = true;
    document.suite = "validation";
    document.rankBy = "success_rate";
    document.budgetUpdates = 6;
    document.seeds = {1, 2};
    document.rungUpdates = {2, 6};
    document.rungsDone = complete ? 2 : 1;
    document.complete = complete;
    document.candidates.push_back(Entry("current", {}, {Ranked(1, 2, 0.25, 2, true)}));
    document.candidates.push_back(Entry("lr_high",
        {{PpoParameter::ActorLearningRate, 0.0003, 0.0009}, {PpoParameter::CriticLearningRate, 0.0003, 0.0009}},
        {Ranked(1, 2, 0.5, 1, true)}));
    if (complete)
    {
        document.candidates[0].rungs.push_back(Ranked(2, 6, currentWins ? 0.9 : 0.5, currentWins ? 1 : 2, false));
        document.candidates[1].rungs.push_back(Ranked(2, 6, 0.75, currentWins ? 2 : 1, false));
    }
    char const* const others[] = {"epochs_low", "epochs_high", "clip_low", "clip_high", "lambda_low"};
    std::size_t rank = 3;
    for (char const* name : others)
    {
        document.candidates.push_back(Entry(name, {{PpoParameter::Epochs, 4.0, 2.0}}, {Ranked(1, 2, 0.125, rank++, false)}));
    }
    editor::RankTuneDocument(document);
    return document;
}

/** @brief The Training page with its section, the context it is drawn with and what it asked. */
struct Page final
{
    studio::TrainSettingsView view;
    studio::TuneContext context;
    std::optional<TuneAction> asked;

    Page(fs::path const& training, fs::path const& checkpoints) : view(training) { view.ShowTune(checkpoints); }
};

/** @brief Draws one frame of the page; returns its text, as ImGui logs it. */
std::string Frame(Page& page)
{
    ImGui::NewFrame();
    ImGui::SetNextWindowPos(ImVec2(0.F, 0.F));
    ImGui::SetNextWindowSize(ImGui::GetIO().DisplaySize);
    ImGui::Begin("training", nullptr, ImGuiWindowFlags_NoDecoration);
    ImGui::LogToBuffer(2);
    if (std::optional<TuneAction> const action = page.view.Draw(page.context))
    {
        page.asked = action;
    }
    std::string const text = ImGui::GetCurrentContext()->LogBuffer.c_str();
    ImGui::LogFinish();
    ImGui::End();
    ImGui::Render();
    return text;
}

/** @brief A few frames: what just opened or changed its size is at its place. @return The text of the last one. */
std::string Settle(Page& page)
{
    for (int frame = 0; frame < 4; ++frame) Frame(page);
    return Frame(page);
}

/** @brief The text of the page with the pointer at rest at `point`: its tooltip included. */
std::string Hover(Page& page, ImVec2 point)
{
    ImGui::GetIO().AddMousePosEvent(point.x, point.y);
    // Longer than the delay of a tooltip.
    for (int frame = 0; frame < 60; ++frame) Frame(page);
    std::string const text = Frame(page);
    ImGui::GetIO().AddMousePosEvent(-1.F, -1.F);
    Frame(page);
    return text;
}

/** @brief A left click at `point`: the pointer moves, presses, then releases. */
void Click(Page& page, ImVec2 point)
{
    ImGuiIO& io = ImGui::GetIO();
    io.AddMousePosEvent(point.x, point.y);
    Frame(page);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    Frame(page);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    Frame(page);
    io.AddMousePosEvent(-1.F, -1.F);
    Frame(page);
}

bool Drawn(ImVec2 point)
{
    return point.x != 0.F || point.y != 0.F;
}

void SeedComparison()
{
    auto document = Search(false, true);
    document.higherIsBetter = false;
    auto& other = document.candidates.front().rungs.back();
    auto& current = document.candidates[1].rungs.back();
    Check(document.candidates.front().candidate.name == "lr_high", "fixture has a challenger first");
    other.seeds[0].score.reset();
    other.seeds[0].stoppedAt = 3;
    current.seeds[1].curriculumCompletedAt = 4;
    std::reverse(other.seeds.begin(), other.seeds.end());
    auto const lines = studio::BuildTuneModel(document, false).seedComparison;
    Check(lines.size() == 3 && Has(lines[0], "validation / success_rate (lower is better)")
            && Has(lines[0], "both scored: 1 of 2")
            && Has(lines[1], "Seed 1   current: 0.5   lr_high: stopped at update 3")
            && Has(lines[2], "Seed 2   current: 0.5 (curriculum completed at update 4)   lr_high: 0.75"),
        "the final scores follow seed IDs and show different stopping points");
    other.seeds[1].stoppedAt.reset();
    current.seeds[1].score.reset();
    auto const failed = studio::BuildTuneModel(document, false).seedComparison;
    Check(failed.size() == 3 && Has(failed[1], "lr_high: failed")
            && Has(failed[2], "current: failed (curriculum completed at update 4)"),
        "failed evaluations retain the curriculum completion point");
    auto hidden = [&]() { return studio::BuildTuneModel(document, false).seedComparison.empty(); };
    Check(studio::BuildTuneModel(document, true).seedComparison.empty(), "no previous comparison during search");
    other.seeds[1].seed = 2;
    Check(hidden(), "duplicate result IDs are ambiguous");
    other.seeds[1].seed = 3;
    Check(hidden(), "different seeds cannot be paired");
    other.seeds[1].seed = 1;
    document.seeds[0] = 2;
    Check(hidden(), "duplicate requested seeds cannot count twice");
    document.seeds[0] = 1;
    other.seeds[1].score = 0.75;
    other.seeds[1].stoppedAt = 3;
    Check(hidden(), "a stopped run cannot also have a score");
    other.seeds[1].stoppedAt.reset();
    other.seeds[1].curriculumCompletedAt = 7;
    Check(hidden(), "completion after the budget is inconsistent");
    other.seeds[1].curriculumCompletedAt.reset();
    other.updates = 2;
    Check(hidden(), "different budgets cannot be paired");
    other.updates = 6;
    document.candidates.push_back(document.candidates.front());
    Check(hidden(), "a duplicated challenger name is ambiguous");
    document.candidates.pop_back();
    auto& rungs = document.candidates.front().rungs;
    rungs.erase(rungs.begin());
    Check(hidden(), "a missing rung is not a complete search");
}

void Models()
{
    TuneModel const none = studio::BuildTuneModel(editor::TuneDocument{}, false);
    Check(none.state == TuneModel::State::NotSearched && none.rows.empty() && !none.canApply,
        "before a search there is nothing to show");

    TuneModel const winner = studio::BuildTuneModel(Search(false, true), false);
    Check(winner.state == TuneModel::State::WinnerReady && winner.canApply && Has(winner.headline, "Winner: lr_high"),
        "a winner is named and can be applied: " + winner.headline);
    Check(winner.changes.size() == 2 && Has(winner.changes[0], "0.0003 -> 0.0009") && Has(winner.changes[0], "3x larger")
            && !Has(winner.changes[0], "actor_learning_rate"),
        "its changes are in plain words, with the help text of each setting");
    Check(winner.columns == std::vector<std::string>({"2 updates", "6 updates"}), "one score column per rung");
    Check(winner.rows.size() == 7 && winner.rows[0].name == "lr_high" && winner.rows[0].winner && winner.rows[0].rank == "1"
            && winner.rows[0].scores == std::vector<std::string>({"0.5", "0.75"}),
        "the leaderboard starts with the winner and its score at each rung");
    Check(winner.rows[1].current && !winner.rows[1].winner && winner.rows[2].scores.back() == "-",
        "the current settings are marked, a candidate eliminated early has no later score");
    editor::TuneDocument failing = Search(false, true);
    editor::TuneRungResult& first = failing.candidates.back().rungs.front();
    first.seeds = {{1, 0.125, 0.125}, {2, std::nullopt, 0.0}};
    editor::SummarizeTuneRung(first);
    Check(studio::BuildTuneModel(failing, false).rows.back().scores.front() == "0.125 (1 failed)",
        "a score over fewer seeds than the search ran says how many failed");

    // The verdict of the search: a lead within the margin is no winner; an unknown margin is said with caution.
    Check(!Has(winner.detail, "does not say by how much") || winner.canApply,
        "without a verdict the winner stays applicable");
    Check(Has(winner.detail, "does not say by how much") && !winner.clearLead,
        "a summary without margin is phrased cautiously, Apply not highlighted: " + winner.detail);
    studio::TuneVerdict narrow;
    narrow.winnerIsCurrent = false;
    narrow.margin = 1.0 / 128.0;
    TuneModel const noise = studio::BuildTuneModel(Search(false, true), false, narrow);
    Check(noise.state == TuneModel::State::NoClearWinner && !noise.canApply && noise.changes.empty()
            && Has(noise.headline, "No clear winner") && Has(noise.detail, "lr_high"),
        "a lead of one episode in 128 is not offered: " + noise.headline + " " + noise.detail);
    studio::TuneVerdict clear;
    clear.winnerIsCurrent = false;
    clear.margin = 0.25;
    TuneModel const clearWinner = studio::BuildTuneModel(Search(false, true), false, clear);
    Check(clearWinner.state == TuneModel::State::WinnerReady && clearWinner.canApply && clearWinner.clearLead
            && !Has(clearWinner.detail, "does not say by how much"),
        "a clear lead is offered without caution: " + clearWinner.detail);
    studio::TuneVerdict currentVerdict;
    currentVerdict.winnerIsCurrent = true;
    Check(studio::BuildTuneModel(Search(false, true), false, currentVerdict).state == TuneModel::State::CurrentWon,
        "the search saying the current settings won is believed");
    studio::TuneVerdict const parsed = studio::ParseTuneVerdict(R"({"schema": "ppokit.tune/1", "winner_is_current": false, "difference": 0.05, "margin": 1e-06})");
    Check(parsed.winnerIsCurrent == std::optional<bool>(false) && parsed.margin == std::optional<double>(0.05),
        "the verdict is read from summary.json");
    studio::TuneVerdict const nested = studio::ParseTuneVerdict(
        R"({"schema": "ppokit.tune/1", "winner": {"name": "lr_high", "winner_is_current": false, "margin": 0.25}})");
    Check(nested.winnerIsCurrent == std::optional<bool>(false) && nested.margin == std::optional<double>(0.25),
        "the verdict is also read from the winner object");
    studio::TuneVerdict const older = studio::ParseTuneVerdict(R"({"schema": "ppokit.tune/1"})");
    Check(!older.winnerIsCurrent && !older.margin && !studio::ParseTuneVerdict("not json").margin,
        "an older summary, or no summary, gives an unknown verdict");

    TuneModel const current = studio::BuildTuneModel(Search(true, true), false);
    Check(current.state == TuneModel::State::CurrentWon && !current.canApply && current.changes.empty()
            && Has(current.headline, "nothing to change"),
        "when the current settings are the best there is nothing to apply: " + current.headline);

    TuneModel const stopped = studio::BuildTuneModel(Search(false, false), false);
    Check(stopped.state == TuneModel::State::Unfinished && !stopped.canApply && !stopped.rows.empty(),
        "a search stopped before its end has no winner, its first scores stay shown");

    TuneModel const searching = studio::BuildTuneModel(Search(false, false), true);
    Check(searching.state == TuneModel::State::Searching && !searching.canApply, "a running search offers no Apply");

    editor::TuneDocument damaged;
    damaged.present = true;
    damaged.problem = "summary.json is not a ppokit.tune/1 file.";
    TuneModel const unreadable = studio::BuildTuneModel(damaged, false);
    Check(unreadable.state == TuneModel::State::Unfinished && Has(unreadable.detail, "not a ppokit.tune/1"),
        "a summary that does not read is said, with the reason");

    Check(studio::TuneArguments("/p", 0) == std::vector<std::string>({"tune", "--project", "/p", "--parallel", "1"}),
        "the search is ppokit-run tune on the project, at least one training at a time");
    Check(studio::TuneArguments("/p", 3, 9)
            == std::vector<std::string>({"tune", "--project", "/p", "--parallel", "3", "--budget-updates", "9"}),
        "another budget is passed on");
    editor::TuneProgress progress;
    Check(Has(studio::DescribeTuneProgress(progress), "starting"), "before the first rung the program is starting");
    progress.rung = 2;
    progress.rungs = 3;
    progress.done = 3;
    progress.total = 10;
    Check(studio::DescribeTuneProgress(progress) == "Searching: rung 2 of 3, run 4 of 10.", "the progress in one sentence");
}

void Section(fs::path const& folder)
{
    fs::path const training = folder / "training.json";
    fs::path const checkpoints = folder / "checkpoints";
    WriteText(training, R"({ "schema": "ppokit.train/1", "ppo": { "epochs": 4 } })");

    {
        // Drawn as before, the page has no section.
        studio::TrainSettingsView plain(training);
        ImGui::NewFrame();
        ImGui::Begin("plain", nullptr, ImGuiWindowFlags_NoDecoration);
        ImGui::LogToBuffer(2);
        plain.Draw();
        std::string const text = ImGui::GetCurrentContext()->LogBuffer.c_str();
        ImGui::LogFinish();
        ImGui::End();
        ImGui::Render();
        Check(!Has(text, "Find good settings") && plain.Tune() == nullptr, "without ShowTune the page is as it was");
    }

    Page page(training, checkpoints);
    Frame(page);
    std::string text = Frame(page);
    Check(text.find("Learning rate") < text.find("Find good settings") && Has(text, "Find good settings")
            && !Has(text, "Trains about fifteen variations"),
        "the search is one button, under the settings: " + text);
    Check(Has(Hover(page, page.view.Tune()->LastHotspots().search), "Trains about fifteen variations"),
        "its tooltip says what the search does");
    Check(Drawn(page.view.Tune()->LastHotspots().search) && !Drawn(page.view.Tune()->LastHotspots().apply),
        "before a search there is one button");
    Click(page, page.view.Tune()->LastHotspots().search);
    Check(page.asked == std::optional<TuneAction>(TuneAction::Search), "the button asks for a search");

    // Without a suite nothing ranks: the button is dimmed and says why.
    page.asked.reset();
    page.context.hasSuite = false;
    text = Hover(page, page.view.Tune()->LastHotspots().search);
    Click(page, page.view.Tune()->LastHotspots().search);
    Check(!page.asked && Has(text, "Add an evaluation suite first"), "without a suite the search is not offered: " + text);
    page.context.hasSuite = true;
    page.context.runner = false;
    Click(page, page.view.Tune()->LastHotspots().search);
    Check(!page.asked && Has(Hover(page, page.view.Tune()->LastHotspots().search), "trains with its own program"), "nor for a project ppokit-run does not train");
    page.context.runner = true;

    // While the search runs: the progress read from its console, no button, the settings read-only.
    std::vector<std::string> const console{editor::TuneRungLine(1, 2, 7, 7, 2), editor::TuneRunLine(3, 7, "clip_low", 1, 0.125)};
    page.context.searching = true;
    page.context.idle = false;
    page.context.console = &console;
    page.view.SetEditingAllowed(false);
    text = Frame(page);
    Check(page.view.Tune()->Model().state == TuneModel::State::Searching && Has(text, "Searching: rung 1 of 2, run 4 of 7.")
            && Has(text, "clip_low seed 1: 0.125"),
        "a running search shows how far it is and its last line: " + text);
    Check(!Drawn(page.view.Tune()->LastHotspots().search) && !Drawn(page.view.Tune()->LastHotspots().apply),
        "no button while the search runs");

    // The search ended with a winner.
    WriteText(editor::TuneSummaryPath(checkpoints), editor::TuneSummaryText(Search(false, true)));
    page.context = studio::TuneContext{};
    page.view.SetEditingAllowed(true);
    page.view.Tune()->Refresh();
    text = Settle(page);
    Check(page.view.Tune()->Model().state == TuneModel::State::WinnerReady && Has(text, "Winner: lr_high")
            && Has(text, "3x larger") && Has(text, "Apply these settings") && Has(text, "your current settings"),
        "the winner, its changes in plain words and the leaderboard are shown: " + text);
    Check(Has(text, "Other candidates 2") && !Has(text, "lambda_low"), "the leaderboard shows the best first");
    Check(Has(text, "Scores by seed") && !Has(text, "Seed 1   current:"), "comparison starts closed");
    Click(page, page.view.Tune()->LastHotspots().compare);
    page.view.Tune()->Refresh();
    Check(!page.asked && Has(Frame(page), "Seed 1   current: 0.5   lr_high: 0.75"),
        "an open comparison survives a refresh without launching or applying");
    Click(page, page.view.Tune()->LastHotspots().compare);
    Check(!page.asked && !Has(Frame(page), "Seed 1   current:"), "closing hides scores");
    page.view.Tune()->SetAllShown(true);
    Check(Has(Frame(page), "lambda_low"), "and every candidate on request");
    Click(page, page.view.Tune()->LastHotspots().apply);
    Check(page.asked == std::optional<TuneAction>(TuneAction::Apply), "Apply asks the owner to apply the winner");
    page.asked.reset();
    Click(page, page.view.Tune()->LastHotspots().search);
    Check(page.asked == std::optional<TuneAction>(TuneAction::Search), "searching again stays possible");
    page.asked.reset();
    page.context.idle = false;
    Click(page, page.view.Tune()->LastHotspots().apply);
    Check(!page.asked, "nothing is applied while a program runs");
    page.context.idle = true;

    // A real summary with equal failure counts but disjoint evaluated seeds.
    auto disjoint = Search(false, true);
    for (std::size_t i = 0; i < 2; ++i)
    {
        auto& last = disjoint.candidates[i].rungs.back();
        last.seeds[i].score.reset();
        editor::SummarizeTuneRung(last);
    }
    editor::RankTuneDocument(disjoint);
    WriteText(editor::TuneSummaryPath(checkpoints), editor::TuneSummaryText(disjoint));
    page.view.Tune()->Refresh();
    text = Frame(page);
    Check(Has(text, "did not evaluate the same valid seeds") && !page.view.Tune()->Model().canApply
            && !Drawn(page.view.Tune()->LastHotspots().apply),
        "a new summary keeps the guard against comparing disjoint evaluations");
    Click(page, page.view.Tune()->LastHotspots().compare);
    text = Frame(page);
    Check(Has(text, "Only seeds with scores for both finalists can be compared."), "the panel explains paired scores");
    Check(Has(text, "both scored: 0 of 2") && Has(text, "Seed 1   current: 0.5   lr_high: failed")
            && Has(text, "Seed 2   current: failed   lr_high: 0.75")
            && !page.asked, "both unmatched outcomes remain visible without applying a winner");

    // A running search may publish several intermediate summaries without a challenger.
    page.context.searching = true;
    WriteText(editor::TuneSummaryPath(checkpoints), editor::TuneSummaryText(Search(false, false)));
    page.view.Tune()->Refresh();
    Check(!Has(Frame(page), "Seed 1   current:"), "no stale comparison during a search");
    page.context.searching = false;

    // The current settings won: nothing to apply.
    WriteText(editor::TuneSummaryPath(checkpoints), editor::TuneSummaryText(Search(true, true)));
    page.view.Tune()->Refresh();
    text = Frame(page);
    Check(page.view.Tune()->Model().state == TuneModel::State::CurrentWon && Has(text, "nothing to change")
            && !Drawn(page.view.Tune()->LastHotspots().apply) && Has(text, "Seed 1   current: 0.9   lr_high: 0.75"),
        "the same challenger stays expanded with updated scores and no Apply button: " + text);

    auto changed = Search(true, true);
    changed.challenger = "lr_low";
    changed.candidates[1].candidate.name = changed.challenger;
    WriteText(editor::TuneSummaryPath(checkpoints), editor::TuneSummaryText(changed));
    page.view.Tune()->Refresh();
    text = Frame(page);
    Check(Has(text, "Scores by seed") && !Has(text, "Seed 1   current:"), "a new challenger starts closed");

    auto legacy = changed;
    legacy.challenger.clear();
    WriteText(editor::TuneSummaryPath(checkpoints), editor::TuneSummaryText(legacy));
    page.view.Tune()->Refresh();
    text = Frame(page);
    Check(!Has(text, "inconsistent summary") && !Drawn(page.view.Tune()->LastHotspots().compare),
        "a legacy summary without a challenger needs no warning");

    changed.seeds = {1, 1};
    WriteText(editor::TuneSummaryPath(checkpoints), editor::TuneSummaryText(changed));
    page.view.Tune()->Refresh();
    text = Frame(page);
    Check(Has(text, "inconsistent summary") && !Drawn(page.view.Tune()->LastHotspots().compare),
        "duplicate seeds explain why comparison is unavailable");
}

void LeaderboardWidths(fs::path const& folder)
{
    auto const checkpoints = folder / "checkpoints";
    Page page(folder / "training.json", checkpoints);
    auto document = Search(true, true);
    auto draw = [&](float width) {
        ImGui::GetIO().DisplaySize.x = width;
        Frame(page);
        return Frame(page);
    };
    WriteText(editor::TuneSummaryPath(checkpoints), editor::TuneSummaryText(document));
    auto const wide = draw(1400.F);
    auto const narrow = draw(320.F);
    Check(Has(narrow, "2 updates: 0.5") && Has(narrow, "6 updates: 0.75")
            && Has(narrow, "critic_learning_rate 0.0003 -> 0.0009"),
        "each score keeps its own budget when the leaderboard stacks");
    for (float width : {320.F, 480.F, 1050.F})
    {
        auto const closed = draw(width);
        Check(Has(closed, "Scores by seed") && !Has(closed, "Seed 1   current:"),
            "resizing keeps the comparison closed");
        Click(page, page.view.Tune()->LastHotspots().compare);
        Check(!page.asked && Has(Frame(page), "Seed 1   current: 0.9   lr_high: 0.75"),
            "its line opens the same comparison after resizing");
        Click(page, page.view.Tune()->LastHotspots().compare);
        auto const afterClose = Frame(page);
        Check(!page.asked && Has(afterClose, "Scores by seed") && !Has(afterClose, "Seed 1   current:"),
            "its line closes the comparison");
    }

    auto resizeOpenComparison = [&](float fromWidth, float toWidth) {
        std::string const resize = std::to_string(static_cast<int>(fromWidth)) + " to "
            + std::to_string(static_cast<int>(toWidth));
        draw(fromWidth);
        Click(page, page.view.Tune()->LastHotspots().compare);
        Check(Has(Frame(page), "Seed 1   current:"), "the comparison is open before resizing from " + resize);

        auto const afterResize = draw(toWidth);
        Check(!page.asked && Has(afterResize, "both scored: 2 of 2")
                && Has(afterResize, "Seed 1   current: 0.9   lr_high: 0.75")
                && Has(afterResize, "Seed 2   current: 0.9   lr_high: 0.75"),
            "the comparison keeps both scores when resizing from " + resize);
        Click(page, page.view.Tune()->LastHotspots().compare);
        auto const afterClose = Frame(page);
        Check(!page.asked && Has(afterClose, "Scores by seed") && !Has(afterClose, "both scored: 2 of 2")
                && !Has(afterClose, "Seed 1   current:") && !Has(afterClose, "Seed 2   current:"),
            "the comparison closes on click after resizing from " + resize);
    };
    resizeOpenComparison(320.F, 1050.F);
    resizeOpenComparison(1050.F, 320.F);

    draw(640.F);
    float const longChanges = page.view.Tune()->LastHotspots().compare.y;
    document.candidates[1].candidate.changes.pop_back();
    WriteText(editor::TuneSummaryPath(checkpoints), editor::TuneSummaryText(document));
    page.view.Tune()->Refresh();
    draw(640.F);
    Check(longChanges > page.view.Tune()->LastHotspots().compare.y, "long changes wrap onto another line");
    Check(Has(wide, "Changes") && Has(draw(1400.F), "Changes"), "the column headers return after resizing");
}

/** @brief Whether the pointer finds the progress of a search or of a trial in the window: its tooltip says how to end it. */
bool ProgressInView(Page& page)
{
    for (float y = 8.F; y < ImGui::GetIO().DisplaySize.y; y += 8.F)
        if (Has(Hover(page, ImVec2(40.F, y)), "in the top bar, ends it.")) return true;
    return false;
}

/** @brief On a page with no room left the form of a trial opens in view, its button included, and so is its progress; the page then scrolls as before. */
void TrialOpensInView(fs::path const& folder)
{
    fs::path const training = folder / "trial_in_view" / "training.json";
    WriteText(training, R"({ "schema": "ppokit.train/1" })");
    Page page(training, folder / "trial_in_view" / "checkpoints");
    page.context.suites = {"validation", "confirmation"};
    page.view.SetAdvancedShown(true);
    ImGuiIO& io = ImGui::GetIO();
    ImVec2 const previousSize = std::exchange(io.DisplaySize, ImVec2(1000.F, 400.F));
    auto const scroll = [&](float lines) {
        io.AddMousePosEvent(io.DisplaySize.x * 0.5F, 200.F);
        Frame(page);
        io.AddMouseWheelEvent(0.F, lines);
        for (int frame = 0; frame < 5; ++frame) Frame(page);
    };
    Settle(page);
    // The button that opens the form is at the end of the page.
    scroll(-200.F);
    ImVec2 const open = page.view.Trial()->LastHotspots().open;
    Check(open.y > 0.F && open.y < io.DisplaySize.y, "the button is in sight at the end of the page: " + std::to_string(open.y));
    Click(page, open);
    for (int frame = 0; frame < 3; ++frame) Frame(page);
    ImVec2 const start = page.view.Trial()->LastHotspots().start;
    Check(start.y > 0.F && start.y + ImGui::GetFrameHeight() < io.DisplaySize.y,
        "the button that starts the trial is at " + std::to_string(start.y) + " of " + std::to_string(io.DisplaySize.y));
    page.asked.reset();
    Click(page, start);
    Check(page.asked == std::optional<TuneAction>(TuneAction::TryChange), "it starts the trial");

    // The page stays at its end while the trial runs: that is where its progress is.
    std::vector<std::string> const console{"Sweep: 16 runs (2 settings", "  done  current__base__seed1"};
    page.context.tryingChange = true;
    page.context.idle = false;
    page.context.console = &console;
    page.view.SetEditingAllowed(false);
    Frame(page);
    Check(ProgressInView(page), "the progress is in sight where the trial was started");
    scroll(200.F);
    std::string const top = Frame(page);
    Check(Has(top.substr(0, top.find("Main settings")), "1 of 16 trainings done"), "and the header says it at the top of the page: " + top);
    page.context = studio::TuneContext{};
    page.context.suites = {"validation"};
    page.view.SetEditingAllowed(true);
    Settle(page);
    Check(page.view.Trial()->LastHotspots().open.y > open.y, "the page scrolls back to its top");
    io.AddMousePosEvent(-1.F, -1.F);
    io.DisplaySize = previousSize;
    Frame(page);
}

/** @brief "Try one change on several seeds": its fields, what it asks, its verdict and "Use". */
void OneChange(fs::path const& folder)
{
    fs::path const training = folder / "trial" / "training.json";
    fs::path const checkpoints = folder / "trial" / "checkpoints";
    WriteText(training, R"({ "schema": "ppokit.train/1", "ppo": { "actor_learning_rate": 0.0003 } })");
    Page page(training, checkpoints);
    page.context.suites = {"validation", "confirmation"};
    page.context.idleSettings = {PpoParameter::ActorLearningRate};
    Frame(page);
    Click(page, page.view.Trial()->LastHotspots().open);
    Check(page.view.Trial()->Trial().parameter != PpoParameter::ActorLearningRate
            && page.view.Trial()->Trial().parameter != PpoParameter::RolloutSteps,
        "a setting that changes nothing in the project is not offered");
    Settle(page);
    Click(page, page.view.Trial()->LastHotspots().cancel);
    page.context.idleSettings.clear();
    page.view.ShowTune(checkpoints);
    Frame(page);
    std::string text = Frame(page);
    Check(Has(text, "[ Try a change... ]") && !Has(text, "another seed can say the opposite")
            && !Has(text, "Value to try"),
        "the trial is one button: " + text);
    Check(Has(Hover(page, page.view.Trial()->LastHotspots().open), "another seed can say the opposite"),
        "its tooltip says what it is for");
    Click(page, page.view.Trial()->LastHotspots().open);
    text = Frame(page);
    Check(Has(text, "Value to try") && Has(text, "now 0.0003")
            && Has(text, "Try it on 8 seeds") && Has(text, "16 trainings of 150 updates"),
        "opened, it gives the current value and the cost: " + text);
    Click(page, page.view.Trial()->LastHotspots().cancel);
    text = Frame(page);
    Check(Has(text, "[ Try a change... ]") && !Has(text, "Value to try"), "Cancel closes it again: " + text);
    Click(page, page.view.Trial()->LastHotspots().open);
    text = Frame(page);
    Click(page, page.view.Trial()->LastHotspots().start);
    editor::SeedTrial const& asked = page.view.Trial()->Trial();
    Check(page.asked == std::optional<TuneAction>(TuneAction::TryChange) && asked.current == 0.0003
            && asked.tried != asked.current && asked.suite == "validation",
        "the button asks for the trial, scored on the validation suite");

    Check(!Has(text, "how soon it"), "a suite that does not run during training cannot time a training");
    page.context.speedSuites = {{"validation", 10}};
    editor::SeedTrial speed = asked;
    speed.speed = true;
    page.view.Trial()->SetTrial(speed);
    text = Frame(page);
    Check(Has(text, "how soon it passes") && page.view.Trial()->Trial().speed, "one that does can: " + text);
    speed.updates = 5;
    page.view.Trial()->SetTrial(speed);
    Frame(page);
    Check(Has(Frame(page), "runs every 10 updates"), "too few updates to run the suite are refused with the reason");
    speed.updates = editor::DefaultSeedTrialUpdates;
    speed.suite = "confirmation";
    page.view.Trial()->SetTrial(speed);
    Frame(page);
    Check(!page.view.Trial()->Trial().speed, "another suite goes back to the score at the end");
    speed.suite = "validation";
    speed.speed = false;
    page.view.Trial()->SetTrial(speed);
    Frame(page);

    page.asked.reset();
    editor::SeedTrial few = asked;
    few.seeds = 3;
    page.view.Trial()->SetTrial(few);
    text = Frame(page);
    Click(page, page.view.Trial()->LastHotspots().start);
    Check(!page.asked && Has(text, "cannot tell a difference from luck"), "too few seeds are refused with the reason: " + text);
    Click(page, page.view.Trial()->LastHotspots().cancel);

    std::vector<std::string> const console{"Sweep: 16 runs (2 settings", "  done  current__base__seed1"};
    page.context.tryingChange = true;
    page.context.idle = false;
    page.context.console = &console;
    Check(Has(Frame(page), "1 of 16 trainings done"), "a running trial shows how far it is");
    page.context.tryingChange = false;
    page.context.idle = true;
    page.context.console = nullptr;

    editor::SeedTrial done = asked;
    done.tried = 0.0009;
    done.seeds = editor::DefaultSeedTrialSeeds;
    fs::path const spec = editor::NextSeedTrialPath(checkpoints);
    WriteText(spec, editor::SeedTrialSpec(done));
    WriteText(spec.parent_path() / "trial-1.sweep" / "summary.json",
        R"({"rank_by": "success.rate", "configurations": [], "reference": {"comparisons": [{"better": 8, "worse": 0, "equal": 0,
            "median_difference": 0.2, "adjusted_p_value": 0.0078, "verdict": "better"}]}})");
    page.view.Trial()->Refresh();
    text = Frame(page);
    Check(Has(text, "Learning rate 0.0009 is better than 0.0003.") && Has(text, "Use 0.0009"),
        "the verdict comes with the value to use: " + text);
    page.asked.reset();
    page.view.Trial()->SetTrial(few);
    Frame(page);
    Click(page, page.view.Trial()->LastHotspots().cancel);
    Click(page, page.view.Trial()->LastHotspots().confirm);
    Check(Has(text, "Confirm on 8 new seeds") && page.asked == std::optional<TuneAction>(TuneAction::TryChange)
            && page.view.Trial()->Trial().firstSeed == 9 && page.view.Trial()->Trial().tried == 0.0009
            && page.view.Trial()->Trial().seeds == 8,
        "a gain is confirmed with the same comparison on new seeds, whatever the fields say: " + text);
    page.asked.reset();
    Click(page, page.view.Trial()->LastHotspots().open);
    Frame(page);
    Click(page, page.view.Trial()->LastHotspots().start);
    Check(page.asked == std::optional<TuneAction>(TuneAction::TryChange) && page.view.Trial()->Trial().firstSeed == 9,
        "a new trial takes new seeds too");
    page.asked.reset();
    page.context.unsaved = true;
    text = Frame(page);
    Click(page, page.view.Trial()->LastHotspots().confirm);
    Check(!page.asked && Has(text, "Save or revert your changes first"), "unsaved changes would not repeat the trial: " + text);
    page.context.unsaved = false;
    text = Frame(page);
    Click(page, page.view.Trial()->LastHotspots().use);
    Check(page.view.Document().Values()[PpoParameter::ActorLearningRate] == 0.0009 && page.view.Dirty(),
        "Use puts the value in the page, unsaved");
    text = Frame(page);
    Check(!Has(text, "Use 0.0009") && Has(text, "To confirm, set Learning rate back to 0.0003 and save"),
        "a value in use is not offered again, and the way to confirm it is said: " + text);
}

int Run()
{
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.DisplaySize = ImVec2(1400.F, 2400.F);
    io.DeltaTime = 1.F / 60.F;
    io.IniFilename = nullptr;
    unsigned char* pixels = nullptr;
    int width = 0;
    int height = 0;
    io.Fonts->GetTexDataAsRGBA32(&pixels, &width, &height);

    fs::path const folder = fs::temp_directory_path() / "ppokit_tune_panel";
    std::error_code ignored;
    fs::remove_all(folder, ignored);
    fs::create_directories(folder);
    Models();
    SeedComparison();
    Section(folder);
    LeaderboardWidths(folder);
    OneChange(folder);
    TrialOpensInView(folder);
    fs::remove_all(folder, ignored);
    ImGui::DestroyContext();
    if (failures != 0)
    {
        std::cerr << failures << " tune panel check(s) failed\n";
        return 1;
    }
    std::cout << "PPOKit studio tune panel tests passed\n";
    return 0;
}

} // namespace

int main()
{
    try
    {
        return Run();
    }
    catch (std::exception const& error)
    {
        std::cerr << "FAILED: " << error.what() << '\n';
        return 1;
    }
}
