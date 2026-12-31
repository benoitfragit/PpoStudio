// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The Overview answers one question: where does my project stand?
 * @details First the agent: "Last training", with the curve of the mean episode reward when this
 * computer has the journal of the training; "Trained" when the project came with its model but
 * without that journal; "Not trained yet" otherwise. A trained agent has three figures (BEST,
 * LATEST, the last evaluation) and, with a curriculum, the stage it stands at. A project whose
 * libraries are not built says "Not built yet" there, with the lines to copy into a terminal
 * and one Copy button.
 *
 * Then the project: one line per part (environment, task, network, evaluation), with the fact
 * that sums it up; its name opens the page of the part.
 *
 * Last, a link opens "How it learns": the steps of one PPO update drawn as boxes
 * (collect, advantages, policy, critic, repeat) with the numbers of the project; hovering a box
 * explains it, clicking it keeps its explanation under the boxes. A team (MAPPO) project adds
 * what MAPPO changes and a small diagram: the agents feed one shared policy, the team state
 * feeds the centralized critic.
 *
 * The figures are built by the functions below from what the project folder holds; drawing
 * needs current ImGui and ImPlot contexts.
 */
#pragma once

#include "ppokit/editor/learning_guide.hpp"
#include "ppokit/editor/run_health.hpp"
#include "ppokit/editor/run_series.hpp"
#include "ppokit/editor/train_start.hpp"
#include "ppokit/eval/best_store.hpp"
#include "ppokit/runtime/run_log.hpp"

#include <nlohmann/json.hpp>

#include <cstddef>
#include <ctime>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace ppokit::studio {

/** @brief One figure of the Overview: a value, and a line that says what it means. */
struct OverviewFigure final
{
    /** @brief The figure ("0.95", "4210", "passed"), or a dash when there is none yet. */
    std::string value;
    /** @brief What the figure means ("termination rate · update 4200", "Train resumes here"). */
    std::string note;
    /** @brief Color of the figure: a test that passed or failed. */
    editor::Health health = editor::Health::Unknown;
};

/** @brief Where the curriculum of the project stands, on one line. */
struct OverviewCurriculum final
{
    /** @brief "Stage 3 of 6: downwind"; "Completed: all 6 stages passed" once the last stage is passed. */
    std::string stage;
    /** @brief Share of the last episodes that succeeded (0 to 1), when the curriculum counts them. */
    std::optional<float> progress;
    /** @brief The same share and the one that promotes ("78 % / 92 %"); empty without them. */
    std::string figures;
};

/** @brief "How it learns": the steps of an update with the numbers of the project, and the MAPPO diagram of a team. */
struct OverviewGuide final
{
    /** @brief The steps of one update, in order (editor::LearningPipeline). */
    std::vector<editor::GuideBox> pipeline;
    /** @brief One update in one sentence with the project's numbers; empty when they are unknown. */
    std::string updateSentence;
    /** @brief Name of the algorithm ("PPO"). */
    std::string algorithm;
    /** @brief Where the numbers come from ("Numbers from training.json."); empty for none. */
    std::string source;
    /** @brief Agents of a team (MAPPO) project; 0 for a single agent. */
    std::size_t teamAgents = 0;
    /** @brief Boxes of the team diagram: agents, shared policy, team state, centralized critic. */
    std::vector<editor::GuideBox> team;
    /** @brief What MAPPO changes, in a few sentences; empty for a single agent. */
    std::string teamSummary;
};

/** @brief One part of the project, on one line: its name opens its page. */
struct OverviewPart final
{
    /** @brief Name of the page ("Environment"). */
    std::string name;
    /** @brief What sums it up ("sees 373 values, controls 4"). */
    std::string fact;
    /** @brief True when something is to do about it (a library not built): the line has an amber dot. */
    bool attention = false;
};

/** @brief What the Overview shows. */
struct OverviewModel final
{
    /** @brief True when the project has a trained model, or the journal of a training. */
    bool trained = false;
    /** @brief True when the journal of the last training is on this computer: the curve and its date are drawn. */
    bool journal = false;
    /** @brief The parts of the project, in the order of the menu. */
    std::vector<OverviewPart> parts;
    /**
     * @brief True while a library of the project is not built yet. The Overview then says "Not
     *        built yet" before anything about training, and links to the README.md, which has the
     *        commands: the Studio builds nothing and shows no command.
     */
    bool notBuilt = false;
    /** @brief Whether the project has a README.md to open; without one its libraries are made another way. */
    bool readme = false;
    /** @brief True while the network cannot train: it comes before the first training. */
    bool networkUnfinished = false;
    /** @brief When the last training wrote its journal ("today 06:10"). */
    std::string when;
    /** @brief How long the training ran ("2 h 04 min"). */
    std::string duration;
    /** @brief Mean episode return, update by update. */
    editor::Series meanReturn;
    /** @brief What that curve shows: the agreement with the teacher for imitation, which plays no episode. */
    char const* curveTitle = "Return per episode";
    OverviewFigure best;
    OverviewFigure latest;
    OverviewFigure evaluation;
    /** @brief Absent for a project without curriculum, or with its curriculum switched off. */
    std::optional<OverviewCurriculum> curriculum;
    /** @brief "How it learns", behind its link. */
    OverviewGuide guide;
};

/** @brief What the Overview keeps between two frames: the model is rebuilt every second. */
struct OverviewState final
{
    /** @brief Whether "How it learns" is open. */
    bool guideShown = false;
    /** @brief The step whose explanation is shown under the boxes, in OverviewGuide::pipeline. */
    std::size_t step = 0;
};

/**
 * @brief "How it learns" for a project.
 * @param numbers The settings quoted (training.json, else the journal).
 * @param teamAgents Agents of a team (MAPPO) project, 0 for a single agent: only a team gets the diagram.
 * @param source Where the numbers come from, said under the boxes; empty for nothing.
 */
OverviewGuide GuideOf(editor::LearningNumbers const& numbers, std::size_t teamAgents, std::string source);

/** @brief The guide of an algorithm with a replay memory (DQN, SAC), whose settings are `values`. */
OverviewGuide GuideOf(editor::AlgorithmEntry const& algorithm, std::vector<double> const& values, std::string source);

/**
 * @brief When a file was written, for a reader: "today 06:10", "yesterday 18:42", else the
 *        date and the time ("2026-11-30 09:15"). Local time.
 * @param written When the file was written.
 * @param now The current time.
 */
std::string WhenText(std::time_t written, std::time_t now);

/** @brief The same for the date of a file, seen from now. */
std::string WhenText(std::filesystem::file_time_type written);

/**
 * @brief The BEST figure: the value of the metric that ranks the BEST, and its update.
 * @param best The BEST of the suite, if a campaign promoted one.
 * @param rankedBy First metric of the suite's ranking; if absent, show the fraction of terminated episodes.
 */
OverviewFigure BestFigure(std::optional<eval::BestRecord> const& best, std::string const& rankedBy);

/**
 * @brief The BEST figure of a project that has none, saying how one comes.
 * @param bestSuites Suites of eval/ that keep a BEST (they rank by some criteria).
 * @param lastEvaluation The last evaluation of the training, if one ran: a pass of a suite
 *        that keeps no BEST promotes nothing, and the figure says so.
 */
OverviewFigure NoBestFigure(std::vector<std::string> const& bestSuites,
    std::optional<runtime::EvaluationRecord> const& lastEvaluation);

/** @brief Where the bar and the figures of the curriculum line go, after the name of the stage. */
struct CurriculumRow final
{
    /** @brief Width of the progress bar, in pixels; 0 when the line has no room for one. */
    float bar = 0.F;
    /** @brief The figures do not fit after the stage: they go on a line of their own. */
    bool figuresBelow = false;
};

/**
 * @brief Lays out the end of the curriculum line: the figures ("7 % / 60 %") are never cut.
 * @param room Width left after the name of the stage, in pixels.
 * @param figuresWidth Width of the figures, in the font they are drawn with.
 * @param spacing Space between two items of a line.
 * @param fontSize Size of the font, in pixels: the bar is sized in ems.
 */
CurriculumRow LayOutCurriculumRow(float room, float figuresWidth, float spacing, float fontSize);

/**
 * @brief The LATEST figure: the update of the training checkpoint, and what Train does with it.
 * @param checkpoint The checkpoint on disk, if there is one.
 * @param start What the launch settings ask of it.
 * @param curriculumCompleted The next Train would continue a curriculum whose stages are all passed.
 * @param training Whether a training goes on: it writes this checkpoint.
 */
OverviewFigure LatestFigure(std::optional<editor::TrainCheckpoint> const& checkpoint, editor::TrainStart start,
    bool curriculumCompleted = false, bool training = false);

/** @brief The last evaluation of the run: "passed" or "failed", its suite and its update. */
OverviewFigure EvaluationFigure(runtime::RunLog const& log);

/**
 * @brief The curriculum line, from the status ppokit-run publishes ("ppokit.curriculum-status/1").
 * @return Nothing when `status` is not such a document.
 */
std::optional<OverviewCurriculum> CurriculumLine(nlohmann::ordered_json const& status);

/** @brief What was clicked on the Overview in a frame. */
struct OverviewClick final
{
    /** @brief "Open progress". */
    bool run = false;
    /** @brief "How to build it": the README.md of the project. */
    bool readme = false;
    /** @brief "Draw the network first". */
    bool network = false;
    /** @brief The name of a part, by its position in OverviewModel::parts. */
    std::optional<std::size_t> part;
};

/**
 * @brief Draws the Overview in the current ImGui window.
 * @param model What to show.
 * @param state Whether "How it learns" is open and which step it explains; changed by clicks.
 * @return The links clicked in this frame.
 */
OverviewClick DrawOverview(OverviewModel const& model, OverviewState& state);

} // namespace ppokit::studio
