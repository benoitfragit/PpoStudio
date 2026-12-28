// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file include/ppokit/editor/tune_document.hpp
 * @brief "Find good settings": the search `ppokit-run tune` makes around the training.json of
 *        a project, the file it leaves (`checkpoints/tune/summary.json`, schema
 *        `ppokit.tune/1`) and the one way its winner is written into training.json.
 * @details Everything here is pure and has no GUI: the command line runs the trainings, the
 * Studio draws the document, the tests check both.
 *
 * The search space (DefaultTuneCandidates) is small and curated: the current settings, named
 * `current`, and candidates that each change one thing around them:
 *
 * | candidate | what changes |
 * |---|---|
 * | `lr_low`, `lr_high` | actor and critic learning rates x 0.3 and x 3 |
 * | `entropy_low`, `entropy_high` | entropy coefficient x 0.3 and x 3 (0.001 and 0.01 from 0) |
 * | `clip_low`, `clip_high` | clip x 0.5 and x 1.5, kept in [0.05, 0.5] |
 * | `epochs_low`, `epochs_high` | epochs halved and doubled, kept in [1, 30] |
 * | `minibatch_low`, `minibatch_high` | minibatch halved and doubled, from 8 (and the sequence length) to the rollout |
 * | `gamma_short`, `gamma_long` | horizon 1 / (1 - gamma) divided and multiplied by 3, gamma in [0.8, 0.9997] |
 * | `lambda_low`, `lambda_high` | 1 - lambda doubled and halved, lambda in [0.8, 0.99] |
 *
 * Values are rounded to three significant digits. A candidate that changes nothing (a value
 * already at its bound) or that the schema of training.json refuses is left out, so every
 * candidate trains.
 *
 * Successive halving (TuneRungUpdates, TuneKept): every candidate trains to a short budget,
 * the best third continues to three times as many updates, and again, up to the budget; the
 * last rung ranks the finalists. The current settings always continue to the last rung, so
 * the winner is compared with them at the same budget. Candidates are ranked as `ppokit-run
 * sweep` ranks (RankTune): fewer failed seeds first (a seed fails when its training or its
 * evaluation does not give a score: a crash, a divergence, no report), then the mean over the
 * evaluated seeds of one metric of an evaluation suite, the mean return breaking ties. A
 * failed seed thus counts against its candidate: the mean of the seeds that did run never
 * hides it.
 *
 * A challenger replaces the current settings when, at the last rung, it has fewer failed
 * seeds than them, or as many, scores for the same seeds, and a lead of more than the noise
 * of the seeds (TuneMargin): otherwise the current settings stay and the winner is `current` (nothing to
 * apply), even if a challenger ranks first by a hair. A training that stops before the updates
 * of its rung for another reason than a completed curriculum (a time limit) is a failed seed
 * (TuneSeedScore::stoppedAt); one whose curriculum completed is evaluated where it stopped,
 * like any run (TuneSeedScore::curriculumCompletedAt).
 *
 * The summary records digests of what the candidates were measured on (TuneInputs), and
 * ApplyTuneWinner refuses a winner whose inputs changed since.
 *
 * @code
 * editor::TuneDocument const document = editor::ReadTuneDocument(project.Checkpoints());
 * if (editor::TuneEntry const* winner = editor::TuneWinner(document))
 * {
 *     for (std::string const& line : editor::DescribeTuneChanges(winner->changes)) { ... }
 *     editor::ApplyTuneWinner(project);   // never automatic
 * }
 * @endcode
 */
#pragma once

#include "ppokit/core/ppo_parameter_specs.hpp"
#include "ppokit/schema/project.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace ppokit::editor {

/** @brief Schema of checkpoints/tune/summary.json. */
inline constexpr char TuneSchema[] = "ppokit.tune/1";
/** @brief Folder of a search in the checkpoints folder, and its summary file. */
inline constexpr char TuneFolderName[] = "tune";
inline constexpr char TuneSummaryName[] = "summary.json";
/**
 * @brief Appended to training.json for the copy ApplyTuneWinner keeps of the former settings;
 *        the copies of later applies add "-2", "-3"... (TuneBackupPath), so the first, the
 *        settings from before any search, is never replaced.
 */
inline constexpr char TuneBackupSuffix[] = ".before-tune";
/** @brief Name of the candidate that changes nothing: the settings of training.json. */
inline constexpr char TuneBaselineName[] = "current";
/** @brief Updates the finalists train for when --budget-updates is not given. */
inline constexpr std::uint64_t DefaultTuneBudgetUpdates = 90;
/** @brief Seeds per candidate when --seeds is not given. */
inline constexpr std::size_t DefaultTuneSeeds = 2;
/**
 * @brief Fewest seeds per candidate a search accepts: two, the fewest whose spread can be
 *        measured. With one, TuneMargin has no noise to weigh a lead against, and no
 *        challenger could ever replace the current settings.
 */
inline constexpr std::size_t MinimumTuneSeeds = 2;
/** @brief Smallest lead a challenger needs over the current settings, whatever the seeds (TuneMargin). */
inline constexpr double TuneMinimumMargin = 1e-6;
/**
 * @brief Chance, over the whole search, that noise alone names a winner (TuneSelectionFactor):
 *        one search in twenty, when the scores of the seeds spread normally around each
 *        candidate's own mean.
 */
inline constexpr double TuneFalseWinnerRate = 0.05;
/** @brief Folder of the base snapshot of a search in its tune folder: the project copied once, which every run copies. */
inline constexpr char TuneBaseFolderName[] = "base";
/** @brief Rungs of the halving, and what divides the candidates and multiplies the updates between two. */
inline constexpr std::size_t TuneRungCount = 3;
inline constexpr std::size_t TuneReduction = 3;
/** @brief How the survivors of a rung reach the next: the same run, resumed (`train --resume`). */
inline constexpr char TuneContinuation[] = "resume";

/** @brief One setting a candidate changes. */
struct TuneChange final
{
    core::PpoParameter parameter = core::PpoParameter::Gamma;
    /** @brief Its value in training.json when the search ran, and the candidate's. */
    double from = 0.0;
    double to = 0.0;
};

/** @brief One point of the search space. */
struct TuneCandidate final
{
    /** @brief Short name, also the name of its folder ("lr_high"). */
    std::string name;
    /** @brief What it tries, in plain words ("Larger learning steps"). */
    std::string intent;
    /** @brief Empty for the current settings. */
    std::vector<TuneChange> changes;
};

/**
 * @brief The default search around the settings of a training.json; see the file comment.
 * @param trainingText Text of training.json.
 * @param sourceName Name of the file in error messages.
 * @return `current` first, then the candidates that change something and are valid.
 * @throws schema::SchemaError when the file itself is not valid.
 */
std::vector<TuneCandidate> DefaultTuneCandidates(std::string_view trainingText, std::string_view sourceName);

/** @brief The values a candidate sets in the "ppo" section, as the text of a JSON object ("{}" for none). */
std::string TuneSettingsJson(TuneCandidate const& candidate);

/**
 * @brief The text of training.json with the changes applied; the other keys and sections are kept.
 * @throws schema::SchemaError when the result is not a valid training.json; std::runtime_error
 *         when the text is not JSON.
 */
std::string ApplyTuneChanges(std::string_view trainingText, std::vector<TuneChange> const& changes,
    std::string_view sourceName);

/**
 * @brief Updates each rung trains to, counted from the start of the training: increasing,
 *        the last one equal to `budget` (about budget / 9, budget / 3, budget).
 * @param budget Updates of the finalists, at least 1; fewer than TuneRungCount gives as many rungs.
 */
std::vector<std::uint64_t> TuneRungUpdates(std::uint64_t budget);

/** @brief Candidates of a rung of `candidates` that continue: the best third, rounded up, at least one. */
std::size_t TuneKept(std::size_t candidates) noexcept;

/** @brief What one seed of a candidate scored at a rung. */
struct TuneSeedScore final
{
    std::uint64_t seed = 0;
    /** @brief The ranking metric; nothing when the run failed or was not evaluated. */
    std::optional<double> score;
    /** @brief Mean return of the same evaluation (0 without one): the tie-break. */
    double meanReturn = 0.0;
    /**
     * @brief The update the training stopped at when it ended before the updates of its rung
     *        with exit code 0 and its curriculum did not complete (a time limit: the run's or
     *        a stage's max_seconds): then `score` is empty, a failed seed, and summary.json
     *        gives "stopped_at" (absent otherwise).
     */
    std::optional<std::uint64_t> stoppedAt;
    /**
     * @brief The update at which the curriculum of the training completed, when that ended it
     *        before the updates of its rung: the run is evaluated there and scored like any
     *        other, and summary.json gives "curriculum_completed_at" (absent otherwise).
     */
    std::optional<std::uint64_t> curriculumCompletedAt;
};

/** @brief A candidate at one rung. */
struct TuneRungResult final
{
    /** @brief Position of the rung, from 1, and the updates it trained to. */
    std::size_t rung = 0;
    std::uint64_t updates = 0;
    std::vector<TuneSeedScore> seeds;
    /**
     * @brief Mean of the scores over the evaluated seeds (0 without one), and how many there
     *        were; the others failed (TuneFailedSeeds), which RankTune counts first.
     */
    double mean = 0.0;
    std::size_t evaluated = 0;
    double meanReturn = 0.0;
    /** @brief Rank among the candidates of the rung, from 1. */
    std::size_t rank = 0;
    /** @brief Whether the candidate continued to the next rung (false at the last one). */
    bool kept = false;
};

/** @brief Fills mean, evaluated and meanReturn of a rung result from its seeds. */
void SummarizeTuneRung(TuneRungResult& result) noexcept;

/** @brief Seeds of a rung result that failed: those without a score. */
std::size_t TuneFailedSeeds(TuneRungResult const& result) noexcept;

/**
 * @brief Ranks the results of one rung, best first; `ppokit-run sweep` ranks its
 *        configurations with it too.
 * @param results One summarized result per candidate.
 * @param higherIsBetter Direction of the ranking metric.
 * @return Positions in `results`: evaluated candidates first, then fewer failed seeds
 *         (TuneFailedSeeds), then by mean score, then by mean return (higher first), then in
 *         the order given.
 */
std::vector<std::size_t> RankTune(std::vector<TuneRungResult> const& results, bool higherIsBetter);

/**
 * @brief The value a Student t variable with `freedom` degrees of freedom exceeds with
 *        probability `tail`: the one-sided quantile of a difference measured against a spread
 *        that was itself estimated from `freedom` degrees of freedom.
 * @details Computed from the regularized incomplete beta function (a continued fraction) by
 * bisection, with the standard library's lgamma, exp and log: platforms agree to about 1e-12,
 * far below what a margin needs. It tends to the normal
 * quantile as `freedom` grows (1.645 for a tail of 0.05).
 * @param tail Probability, in (0, 0.5).
 * @param freedom Degrees of freedom, at least 1.
 * @throws std::invalid_argument outside those ranges.
 */
double UpperStudentQuantile(double tail, std::size_t freedom);

/**
 * @brief How many standard errors the best of `challengers` must lead by: the one-sided
 *        Student t quantile of TuneFalseWinnerRate / challengers (a Bonferroni correction) at
 *        the `freedom` degrees of freedom of the pooled seed spread.
 * @details The best of many challengers measured on the same seeds looks better than it is;
 * the factor grows with their number, and with fewer degrees of freedom, because a spread
 * measured on few seeds may be much smaller than the true one: 6.6 for 14 challengers and 3
 * degrees of freedom (the default search), 2.7 when the spread is known well.
 * @param challengers Candidates other than the current settings; 0 counts as 1.
 * @param freedom Degrees of freedom of the spread, at least 1.
 */
double TuneSelectionFactor(std::size_t challengers, std::size_t freedom);

/**
 * @brief The smallest step of a ranking metric on a suite of `episodes` episodes: one episode,
 *        1 / episodes, for a rate (`success_rate`, `truncation_rate`, a task's `m.rate`);
 *        nothing for a mean, which has no step.
 */
std::optional<double> TuneMetricResolution(std::string_view metric, std::size_t episodes);

/** @brief Digests of what a search measured its candidates on (summary.json "inputs"); empty: the file is absent. */
struct TuneInputs final
{
    /** @brief SHA-256 of training.json without the settings the candidates change, as canonical JSON. */
    std::string training;
    /** @brief SHA-256 of task.json and of network.json, as canonical JSON. */
    std::string task;
    std::string network;
    /** @brief Identity of the ranking suite as ppokit-run plays it (eval::SuiteSha256). */
    std::string suite;
    /**
     * @brief SHA-256 of project.json and of the curriculum file it names (externalCurriculum),
     *        as canonical JSON, and of the bytes of the environment library it loads; empty
     *        when there is no such file. Nothing in summaries written before them, which are
     *        then not compared.
     */
    std::optional<std::string> project;
    std::optional<std::string> curriculum;
    std::optional<std::string> environment;
    /** @brief SHA-256 of the compute.json it names, as canonical JSON; nothing when it computes nothing. */
    std::optional<std::string> compute;
};

/** @brief A candidate and everything it scored. */
struct TuneEntry final
{
    TuneCandidate candidate;
    /** @brief The rungs it took part in, in order. */
    std::vector<TuneRungResult> rungs;
    /** @brief Final rank, from 1: by last rung reached, then by rank at that rung; 0 before any result. */
    std::size_t rank = 0;
};

/** @brief checkpoints/tune/summary.json as the Studio and `tune --apply` read it. */
struct TuneDocument final
{
    /** @brief False when the project has no summary: nothing was searched yet. */
    bool present = false;
    /** @brief Why a summary that is there does not read, in plain words; empty otherwise. */
    std::string problem;
    /** @brief Suite and metric that rank, and the direction of the metric. */
    std::string suite;
    std::string rankBy;
    bool higherIsBetter = true;
    /** @brief TuneMetricResolution of the ranking metric on the suite; nothing for a mean. */
    std::optional<double> resolution;
    /** @brief What the candidates were measured on (TuneInputsOf); nothing in summaries written before it. */
    std::optional<TuneInputs> inputs;
    std::uint64_t budgetUpdates = 0;
    std::vector<std::uint64_t> seeds;
    /** @brief Updates of each rung (TuneRungUpdates). */
    std::vector<std::uint64_t> rungUpdates;
    /** @brief Rungs whose results are in the document. */
    std::size_t rungsDone = 0;
    /** @brief True once the last rung is ranked: the winner is final. */
    bool complete = false;
    /** @brief Candidates, best first once ranked. */
    std::vector<TuneEntry> candidates;
    /**
     * @brief Name of the settings the search recommends: the best finalist when it is the
     *        current settings or leads them by more than `margin`, else `current`; empty until
     *        complete, or when nothing could be evaluated.
     */
    std::string winner;
    /** @brief Best finalist other than the current settings, compared with them; empty when none was. */
    std::string challenger;
    /**
     * @brief Its lead over the current settings at the last rung (positive: better), and the
     *        lead it needed (TuneMargin): `margin` is empty when the noise could not be measured.
     */
    std::optional<double> difference;
    std::optional<double> margin;
};

/**
 * @brief The lead the best challenger needs over the current settings at the last rung of a
 *        complete search.
 * @details Every finalist played the same seeds on the same suite, so the spread of the seeds
 * is pooled over all of them (the sample variance of each around its own mean, summed and
 * divided by the degrees of freedom). The margin is TuneSelectionFactor(candidates - 1) times
 * the standard error of the difference, pooled deviation x sqrt(1 / n1 + 1 / n2) over the
 * evaluated seeds of the two, the factor taken at the degrees of freedom of the pooled
 * deviation, and at least the resolution of the metric (one episode of the suite for a rate)
 * and TuneMinimumMargin.
 * @return Nothing when the spread cannot be measured: no finalist has two evaluated seeds.
 */
std::optional<double> TuneMargin(TuneDocument const& document, TuneRungResult const& challenger,
    TuneRungResult const& current);

/**
 * @brief Digests of the inputs of a search on `project` (TuneInputs): training.json without
 *        the settings any candidate of `document` changes, task.json, network.json,
 *        project.json, the curriculum file, the environment library, and the suite of eval/
 *        named `document.suite`.
 * @details JSON files are read as canonical JSON (keys sorted, no spaces), so that a file only
 * formatted again keeps its digest; a file that is not JSON is digested as it is. The suite
 * is identified as it is played (eval::SuiteSha256), the library by its bytes.
 * @param knownPrograms The libraries the build registered, where the environment library may
 *        be found (schema::FindLibrary).
 * @throws std::runtime_error, schema::SchemaError when task.json or the suite cannot be read.
 */
TuneInputs TuneInputsOf(schema::Project const& project, TuneDocument const& document,
    std::vector<std::filesystem::path> const& knownPrograms);

/** @brief <checkpoints>/tune and <checkpoints>/tune/summary.json. */
std::filesystem::path TuneFolder(std::filesystem::path const& checkpoints);
std::filesystem::path TuneSummaryPath(std::filesystem::path const& checkpoints);

/**
 * @brief Sorts the candidates by final rank and names the winner when the search is complete.
 * @details A candidate that reached a later rung ranks before one eliminated earlier; within
 * the same last rung, the rank of that rung decides. The best finalist other than the current
 * settings (`challenger`) wins when it failed fewer seeds than them at the last rung; with as
 * many failed seeds, only with the same evaluated seeds and a lead beyond TuneMargin
 * (`difference` and `margin` say by how much; noise that cannot be measured is never beaten);
 * with more, never. Else the current settings win. `difference` and `margin` stay empty
 * when the failed seeds decided or the evaluated seeds differ.
 */
void RankTuneDocument(TuneDocument& document);

/**
 * @brief The document as the text of summary.json (ppokit.tune/1): the same document gives the same text.
 * @details Besides the candidates and "winner", the top level carries "winner_is_current"
 * (true when the search recommends keeping the current settings: nothing to apply),
 * "margin" and "difference" (the lead the best challenger needed and had; null when it was
 * not compared on its score) and "challenger" (its name, or null), and "rank_order", the keys
 * of RankTune: `["failed", "mean", "mean_return"]`. Each rung of a candidate carries
 * "failed", its failed seeds. Both are new in ppokit.tune/1 and optional when reading: the
 * failed seeds follow from the scores, a null score being a failed seed. Also optional when
 * reading: "resolution" (the step of the metric, or null), "inputs" (TuneInputs as
 * "training_sha256", "task_sha256", "network_sha256", "suite_sha256" and, optional within it,
 * "project_sha256", "curriculum_sha256", "environment_sha256") and, on a score, "stopped_at"
 * and "curriculum_completed_at".
 */
std::string TuneSummaryText(TuneDocument const& document);

/** @brief Reads the text of a summary; a text that is not one gives `problem`. */
TuneDocument ParseTuneDocument(std::string_view text);

/** @brief Reads the summary of a project; a missing file is not an error (`present` is false). */
TuneDocument ReadTuneDocument(std::filesystem::path const& checkpoints);

/** @brief The winner of a complete search, the current settings, or a candidate by name; null when absent. */
TuneEntry const* TuneWinner(TuneDocument const& document);
TuneEntry const* TuneBaseline(TuneDocument const& document);
TuneEntry const* FindTuneEntry(TuneDocument const& document, std::string_view name);

/** @brief Whether the winner changes something: false when the current settings won (or nobody did). */
bool TuneWinnerDiffers(TuneDocument const& document);

/**
 * @brief The score of a candidate at a rung as the leaderboard shows it: its mean, followed by
 *        the seeds that failed ("0.75 (1 failed)"), or "failed" when none was evaluated.
 */
std::string TuneScoreText(TuneRungResult const& result);

/** @brief The changes of a candidate on one line ("clip 0.2 -> 0.1"); "(no change)" for the current settings. */
std::string TuneChangesLine(std::vector<TuneChange> const& changes);

/**
 * @brief The leaderboard as text, best first: rank, candidate, the score at each rung, what it changes.
 * @return Several lines ending with a line feed; one sentence when there is nothing to show.
 */
std::string FormatTuneLeaderboard(TuneDocument const& document);

/** @brief The result in one or two sentences: who won, with what score against the current settings. */
std::string DescribeTuneOutcome(TuneDocument const& document);

/**
 * @brief Each change in plain words, with the title and the meaning of the setting
 *        (ppokit/editor/ppo_help.hpp): "Actor learning rate: 0.0003 -> 0.0009 (3x larger). Adam
 *        step size of the policy network."
 */
std::vector<std::string> DescribeTuneChanges(std::vector<TuneChange> const& changes);

/** @brief How far a running search is, read from the lines `ppokit-run tune` prints. */
struct TuneProgress final
{
    /** @brief Rung in progress, from 1, and their number; 0 before the first. */
    std::size_t rung = 0;
    std::size_t rungs = 0;
    /** @brief Runs of the rung that ended, and its runs. */
    std::size_t done = 0;
    std::size_t total = 0;

    /** @brief Share of the whole search done, from 0 to 1 (each rung counts the same). */
    double Fraction() const noexcept;
};

/** @brief The line `ppokit-run tune` prints when a rung starts ("Rung 1/3: 15 candidates ..."). */
std::string TuneRungLine(std::size_t rung, std::size_t rungs, std::size_t candidates, std::size_t runs,
    std::uint64_t updates);
/** @brief The line it prints when a run ends ("  run 3/15 lr_high seed 1: 0.75"). */
std::string TuneRunLine(std::size_t done, std::size_t total, std::string const& candidate, std::uint64_t seed,
    std::optional<double> score);

/** @brief Reads the progress from console lines, oldest first; lines of anything else are skipped. */
TuneProgress ParseTuneProgress(std::vector<std::string> const& lines);

/**
 * @brief Where the next copy of training.json goes: training.json.before-tune when there is
 *        none yet, else the first free training.json.before-tune-2, -3...
 */
std::filesystem::path TuneBackupPath(std::filesystem::path const& training);

/** @brief What ApplyTuneWinner did. */
struct TuneApplied final
{
    std::string winner;
    std::vector<TuneChange> changes;
    /** @brief The copy of the former training.json. */
    std::filesystem::path backup;
};

/**
 * @brief Writes the settings of the winner into training.json: the one code path of
 *        `ppokit-run tune --apply` and of the Studio's Apply button.
 * @details The former file is first copied beside it (TuneBackupPath: an older copy is never
 * replaced), then training.json is replaced atomically, written as the Studio writes
 * it: only the changed values of "ppo" differ, the other keys and sections are kept. Nothing
 * is written when it refuses. A summary with "inputs" is applied only to the project it was
 * measured on: the same digests (TuneInputsOf), and every setting the candidates change still
 * at the value they started from. A summary written before the digests checks only the
 * values the winner changes.
 * @param project The project; training.json and checkpoints/tune/summary.json are its own.
 * @param knownPrograms The libraries the build registered (TuneInputsOf).
 * @throws std::runtime_error in plain words: no search yet, a search that did not finish,
 *         the current settings won or stay (nothing to apply), a file that changed since the
 *         search (named), or a training.json whose values are no longer those the search
 *         started from.
 */
TuneApplied ApplyTuneWinner(schema::Project const& project, std::vector<std::filesystem::path> const& knownPrograms);

} // namespace ppokit::editor
