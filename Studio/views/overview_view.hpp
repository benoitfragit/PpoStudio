/**
 * @file studio/overview_view.hpp
 * @brief The Overview answers one question: where does my project stand?
 * @details One block, "Last training": when it ran and for how long, the curve of the mean
 * episode reward, then three figures (BEST, LATEST, the last evaluation) and, only for a
 * project that has a curriculum, one line saying the stage it stands at. A project that was
 * never trained says so in one line ("Build, then Train", with the build commands when its
 * libraries are not built yet) and shows "How it learns" open, with the numbers of training.json.
 *
 * Under the block, a link opens "How it learns": the steps of one PPO update drawn as boxes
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
};

/** @brief Where the curriculum of the project stands, on one line. */
struct OverviewCurriculum final
{
    /** @brief "stage 3 / 6 · downwind", followed by "· completed" once the last stage is passed. */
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
    /** @brief Where the numbers come from ("Numbers from training.json."); empty for none. */
    std::string source;
    /** @brief Agents of a team (MAPPO) project; 0 for a single agent. */
    std::size_t teamAgents = 0;
    /** @brief Boxes of the team diagram: agents, shared policy, team state, centralized critic. */
    std::vector<editor::GuideBox> team;
    /** @brief What MAPPO changes, in a few sentences; empty for a single agent. */
    std::string teamSummary;
};

/** @brief What the Overview shows. */
struct OverviewModel final
{
    /** @brief False for a project that was never trained: only the next step and the guide are drawn. */
    bool trained = false;
    /** @brief "Build the project first: ..." when its libraries are not built yet (BuildFirstText); else empty. */
    std::string buildHint;
    /** @brief When the last training wrote its journal ("today 06:10"). */
    std::string when;
    /** @brief How long the training ran ("2 h 04 min"). */
    std::string duration;
    /** @brief Mean episode return, update by update. */
    editor::Series meanReturn;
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

/**
 * @brief When a file was written, for a reader: "today 06:10", "yesterday 18:42", else the
 *        date and the time ("2026-11-30 09:15"). Local time.
 * @param written When the file was written.
 * @param now The current time.
 */
std::string WhenText(std::time_t written, std::time_t now);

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

/**
 * @brief What to do before Train when the libraries of a project are not built yet.
 * @param missing Libraries not found, by the names project.json and network.json give them.
 * @param project Name of the project folder.
 * @param prefix Where PPOStudio is installed (it holds lib/cmake/PPOStudio); empty when unknown.
 * @param cmakeProject Whether the folder has a CMakeLists.txt (C++ sources to build).
 * @return "Build the project first: ..." with the commands; empty when nothing is missing.
 */
std::string BuildFirstText(std::vector<std::string> const& missing, std::string const& project,
    std::filesystem::path const& prefix, bool cmakeProject);

/**
 * @brief The LATEST figure: the update of the training checkpoint, and what Train does with it.
 * @param checkpoint The checkpoint on disk, if there is one.
 * @param start What the launch settings ask of it.
 */
OverviewFigure LatestFigure(std::optional<editor::TrainCheckpoint> const& checkpoint, editor::TrainStart start);

/** @brief The last evaluation of the run: "passed" or "failed", its suite and its update. */
OverviewFigure EvaluationFigure(runtime::RunLog const& log);

/**
 * @brief The curriculum line, from the status ppokit-run publishes ("ppokit.curriculum-status/1").
 * @return Nothing when `status` is not such a document.
 */
std::optional<OverviewCurriculum> CurriculumLine(nlohmann::ordered_json const& status);

/**
 * @brief Draws the Overview in the current ImGui window; for a project never trained, what
 *        to do first and "How it learns".
 * @param model What to show.
 * @param state Whether "How it learns" is open and which step it explains; changed by clicks.
 * @return True when "Open run" was clicked.
 */
bool DrawOverview(OverviewModel const& model, OverviewState& state);

} // namespace ppokit::studio
