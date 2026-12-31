// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief "Find good settings", one of the two tools of the card "Find better settings": a button that starts
 *        `ppokit-run tune`, how far the search is, its leaderboard, what the winner changes
 *        in plain words, and "Apply".
 * @details It reads the file the search writes (checkpoints/tune/summary.json,
 * ppokit/editor/tune_document.hpp) and asks its owner to start the search or to apply the
 * winner: it starts no program and writes no file itself. What it shows for a document is
 * built by BuildTuneModel, which the tests check without drawing. Nothing changes in
 * training.json until the user clicks Apply. Drawing needs a current ImGui context, nothing else.
 */
#pragma once

#include "ppokit/editor/tune_document.hpp"

#include <imgui.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace ppokit::studio {

/** @brief Candidates the leaderboard shows before "Other candidates". */
inline constexpr std::size_t TuneRowsShown = 5;

/** @brief One line of the leaderboard. */
struct TuneRow final
{
    /** @brief "1", or "-" before any result. */
    std::string rank;
    std::string name;
    /** @brief What the candidate tries ("Larger learning steps..."). */
    std::string intent;
    /** @brief Its score at each rung of the search; "-" for a rung it did not reach. */
    std::vector<std::string> scores;
    /** @brief What it changes, on one line. */
    std::string changes;
    bool winner = false;
    /** @brief True for the current settings. */
    bool current = false;
};

/** @brief What the section shows for the summary of a project. */
struct TuneModel final
{
    enum class State
    {
        /** @brief No search yet: the section says what the button does. */
        NotSearched,
        /** @brief A search is running. */
        Searching,
        /** @brief A summary that does not read, or a search that was stopped before its end. */
        Unfinished,
        /** @brief The search ended and nothing could be evaluated. */
        NoWinner,
        /** @brief The current settings are the best found: nothing to apply. */
        CurrentWon,
        /** @brief A candidate came first, by less than TuneClearMargin: too close to tell from noise, not offered. */
        NoClearWinner,
        /** @brief A candidate won: its changes are shown and can be applied. */
        WinnerReady,
    };
    State state = State::NotSearched;
    /** @brief The state in one sentence. */
    std::string headline;
    /** @brief What to do about it, or what it rests on. */
    std::string detail;
    /** @brief Titles of the score columns ("10 updates"). */
    std::vector<std::string> columns;
    /** @brief The leaderboard, best first. */
    std::vector<TuneRow> rows;
    /** @brief Final scores aligned by training seed, empty without a comparable pair of finalists. */
    std::vector<std::string> seedComparison;
    bool inconsistentSeedSummary = false;
    /** @brief What the winner changes, one setting per line, in plain words (WinnerReady only). */
    std::vector<std::string> changes;
    /** @brief Whether "Apply" is offered. */
    bool canApply = false;
    /** @brief Whether the search says the winner leads clearly: only then is Apply the highlighted action. */
    bool clearLead = false;
};

/**
 * @brief Smallest lead of a winner over the current settings, in units of the ranking metric,
 *        that the section calls clear: 0.1 is ten points of a success rate. Against a larger
 *        score, TuneClearShare of it is asked instead.
 */
inline constexpr double TuneClearMargin = 0.1;
inline constexpr double TuneClearShare = 0.1;

/**
 * @brief What the search itself concluded, when its summary says it (fields
 *        `winner_is_current` and `margin` of summary.json, at its top or in its "winner"
 *        object); unknown for an older summary.
 */
struct TuneVerdict final
{
    /** @brief Whether the current settings won. */
    std::optional<bool> winnerIsCurrent;
    /** @brief How much the winner beats the current settings by, on the ranking metric ("difference" of the summary). */
    std::optional<double> margin;
};

/** @brief The verdict of a summary.json text; unknown fields for a text without them (or not JSON). */
TuneVerdict ParseTuneVerdict(std::string const& summaryText);

/**
 * @brief Builds what the section shows.
 * @param document The summary read from the checkpoints folder.
 * @param searching Whether a search is running now.
 * @param verdict What the search concluded, when the summary says it. A winner that beats
 *        the current settings by less than TuneClearMargin is not offered; with no margin
 *        known, Apply is offered with a word of caution.
 */
TuneModel BuildTuneModel(editor::TuneDocument const& document, bool searching, TuneVerdict const& verdict = {});

/**
 * @brief The arguments of `ppokit-run tune` for a project.
 * @param project Folder of the project.
 * @param parallel Trainings run at the same time, at least 1.
 * @param budgetUpdates Updates the finalists train for; the default of the command is not written.
 * @return "tune --project DIR --parallel P [--budget-updates N]".
 */
std::vector<std::string> TuneArguments(std::filesystem::path const& project, std::size_t parallel,
    std::uint64_t budgetUpdates = editor::DefaultTuneBudgetUpdates);

/** @brief The search in progress in one sentence ("Searching: rung 2 of 3, run 4 of 10."). */
std::string DescribeTuneProgress(editor::TuneProgress const& progress);

/** @brief What the owner of the section knows and the section does not. */
struct TuneContext final
{
    /** @brief Whether ppokit-run trains the project: it alone searches. */
    bool runner = true;
    /** @brief Whether the project has an evaluation suite: it ranks the candidates. */
    bool hasSuite = true;
    /** @brief Suites of the project that can score a trial, the one that validates trainings first. */
    std::vector<std::string> suites;
    /** @brief With their interval in updates, those that can tell how soon a training passes: they run during training and
               have a gate. None with a curriculum: the suite is then played at the stage being learned. */
    std::map<std::string, std::uint64_t> speedSuites;
    /** @brief Settings that change nothing in this project: no Gaussian action, no memory... */
    std::vector<core::PpoParameter> idleSettings;
    /** @brief Whether a trial of one change is running ("Try one change on several seeds"). */
    bool tryingChange = false;
    /** @brief Whether a search may start, or a winner be applied, now (nothing else runs). */
    bool idle = true;
    /** @brief Whether some page has changes that are not saved: a trial would save them first. */
    bool unsaved = false;
    /** @brief Whether a search is running. */
    bool searching = false;
    /** @brief Console lines of the search or trial in progress, oldest first; null without one. */
    std::vector<std::string> const* console = nullptr;
};

/** @brief How far the search or the trial in progress is. */
struct ToolProgress final
{
    /** @brief In one sentence. */
    std::string text;
    /** @brief Share done, from 0 to 1. */
    float fraction = 0.F;
};

/** @brief Reads it in the Console lines of the context. */
ToolProgress ReadToolProgress(TuneContext const& context);

/** @brief Draws it: the sentence, a bar and the last line of the Console. */
void DrawToolProgress(TuneContext const& context);

/** @brief What the section asks its owner to do. */
enum class TuneAction
{
    /** @brief Start `ppokit-run tune`. */
    Search,
    /** @brief Write the winner into training.json (editor::ApplyTuneWinner). */
    Apply,
    /** @brief Start the trial set up in the section "Try one change on several seeds". */
    TryChange,
};

class TunePanel final
{
public:
    /** @param checkpoints The checkpoints folder of the project; it may not exist yet. */
    explicit TunePanel(std::filesystem::path checkpoints);

    /** @brief Draws the button of the search, first of all; nothing while a program of the card runs. @return True when clicked. */
    bool DrawButton(TuneContext const& context);
    static float ButtonWidth();
    /**
     * @brief Draws the search in progress, or what the last one found.
     * @return What the user asked for in this frame, if anything.
     */
    std::optional<TuneAction> Draw(TuneContext const& context);

    /** @brief Reads the summary again at the next Draw (a search just ended, the winner was applied). */
    void Refresh() noexcept { read_ = false; }
    /** @brief Whether there is only the button: no search runs and none left a result (as of the last Draw). */
    bool AtRest() const noexcept { return model_.state == TuneModel::State::NotSearched; }

    /** @brief What the last Draw showed. */
    TuneModel const& Model() const noexcept { return model_; }
    /** @brief Shows every candidate, or the first TuneRowsShown only, as "Other candidates" does. */
    void SetAllShown(bool shown) noexcept { allShown_ = shown; }

    /** @brief Where the last frame drew its buttons, in screen coordinates: the tests click there. */
    struct Hotspots final
    {
        /** @brief "Find good settings", "Apply" and "Scores by seed"; (0, 0) when not drawn. */
        ImVec2 search;
        ImVec2 apply;
        ImVec2 compare;
    };
    Hotspots const& LastHotspots() const noexcept { return hotspots_; }

private:
    /** @brief Reads the summary again when the file changed since the last read. */
    void ReadWhenChanged(bool searching);
    /** @brief What the winner changes and "Apply"; true when clicked. */
    bool DrawWinner(TuneContext const& context);
    void DrawLeaderboard();
    /** @brief The scores of the two finalists, seed by seed, behind their line. */
    void DrawSeeds();

    std::filesystem::path checkpoints_;
    editor::TuneDocument document_;
    TuneVerdict verdict_;
    TuneModel model_;
    /** @brief Date of the summary at the last read, and whether a search ran then. */
    long long stamp_ = 0;
    bool searching_ = false;
    bool read_ = false;
    bool allShown_ = false;
    std::string expandedChallenger_;
    Hotspots hotspots_;
};

} // namespace ppokit::studio
