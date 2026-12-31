// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief What an evaluation suite gave, a card per subject.
 * @details "Last evaluation" has the newest result, asked for or run by the training: what it measured against its
 * target, the episodes passed, the return and the agent. "Episodes" lists the failed ones first, each with a button to
 * watch it. "During training" draws the metric chosen, evaluation after evaluation, with its target. The BEST of the
 * suite and the last match against a fixed opponent have a card when there is one. A suite that gave nothing yet says so,
 * with the button that plays it.
 *
 * Reads the files `ppokit-run` wrote in the checkpoints folder, again only once they changed. ImPlot adds the curve when
 * present; the rest works with ImGui alone.
 */
#pragma once

#include "ppokit/editor/evaluation_document.hpp"
#include "ppokit/editor/evaluation_episodes.hpp"
#include "ppokit/editor/run_health.hpp"
#include "ppokit/eval/best_store.hpp"
#include "ppokit/runtime/run_log.hpp"
#include "ppokit/schema/policy_reference.hpp"

#include <imgui.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace ppokit::studio {

class EvaluationResults final
{
public:
    /**
     * @param document The suites and the metrics of the task; it outlives this object.
     * @param checkpoints The checkpoints folder, where the reports and the BEST manifests are.
     * @param references Archived actors supplied by the project catalog.
     */
    EvaluationResults(editor::EvaluationDocument const& document, std::filesystem::path checkpoints,
        std::vector<schema::PolicyReference> const& references);

    /**
     * @brief Draws the results of a suite.
     * @param journal The campaigns of the run (null without one).
     * @param canEvaluate Whether the suite can be played now.
     * @param whyNot What to do first when it cannot ("Train first.").
     * @return True when the button of a suite never played was clicked: the caller starts the evaluation.
     */
    bool Draw(editor::EditableSuite const& suite, runtime::RunLog const* journal, bool canEvaluate, std::string const& whyNot);

    /** @brief Rereads the last completed evaluation and the verified BEST on the next frame. */
    void Refresh() noexcept;
    /** @brief Forgets what was chosen for the suite shown before: the next one starts on the metric that matters. */
    void ForgetChoices() noexcept;
    /** @brief What an evaluation on demand is compared with: the files of the LATEST agent. */
    void SetProject(std::vector<std::filesystem::path> latest);
    /** @brief Whether an episode can be watched, and whether that may start now. */
    void SetWatchAvailable(bool available) noexcept { watchAvailable_ = available; }
    void SetEditingAllowed(bool allowed) noexcept { editingAllowed_ = allowed; }
    /** @brief Lists every episode, or the first ones only, as the link under them does. */
    void SetAllEpisodesShown(bool shown) noexcept { allEpisodesShown_ = shown; }
    /** @brief Opens the list of the evaluations of the training; with `all`, the oldest ones too. */
    void SetCampaignsShown(bool shown, bool all) noexcept { campaignsShown_ = shown; allCampaignsShown_ = all; }
    /** @brief Opens the metrics behind the figures. */
    void SetMetricsShown(bool shown) noexcept { metricsShown_ = shown; }
    /** @brief The original zero-based episode asked for, once, also when the rows are sorted. */
    std::optional<std::size_t> TakeWatchRequest() noexcept;
    /** @brief True when the result shown is the one of an agent the project no longer has: evaluating again is worth it. */
    bool OfFormerAgent() const noexcept { return savedEvaluation_ && origin_ == EvaluatedAgent::Former; }
    eval::SavedEvaluation const* SavedResult() const noexcept { return savedEvaluation_ ? &savedEvaluation_->saved : nullptr; }
    std::string const& SavedDigest() const noexcept;

    /** @brief Where the last frame drew its controls, in screen coordinates: the tests click there. */
    struct Hotspots final
    {
        ImVec2 metricSelector;
        ImVec2 firstMeasurement;
        ImVec2 firstWatch;
        /** @brief The curve of the training; (0, 0) while one evaluation has nothing to be compared with. */
        ImVec2 curve;
    };
    Hotspots const& LastHotspots() const noexcept { return hotspots_; }

private:
    /** @brief A metric measured, with its target when the suite asks for one. */
    struct Measure final
    {
        std::string metric;
        double value = 0.;
        bool judged = false;
        bool atLeast = true;
        double threshold = 0.;
        bool passed = true;
    };
    /** @brief The newest result of the suite, whatever ran it. */
    struct LastResult final
    {
        std::vector<Measure> measures;
        std::size_t episodes = 0;
        /** @brief Episodes that met the yes/no conditions, out of `assessed`; nothing when none is recorded. */
        std::optional<std::size_t> episodesPassed;
        std::size_t assessed = 0;
        std::optional<double> meanReturn;
        /** @brief Lowest and highest return of an episode ("from -1 to 5"). */
        std::string returns;
        std::string agent;
        /** @brief Its update, and when it was evaluated. */
        std::string agentNote;
        bool former = false;
    };
    /** @brief The last match of a suite against a fixed opponent. */
    struct Match final
    {
        /** @brief Wins, draws and losses ("3 / 1 / 0"); empty without a match. */
        std::string scores;
        std::string agent;
        std::string opponent;
        /** @brief Whether every condition was met; nothing when the suite has none. */
        std::optional<bool> passed;
        /** @brief Update of the agent that played; 0 when it is not recorded. */
        std::uint64_t update = 0;
    };
    /** @brief Whether the agent of the evaluation on demand is still the one of the project. */
    enum class EvaluatedAgent
    {
        Current,
        /** @brief Another training, or more training, took its place. */
        Former,
        /** @brief A report without the digest of its policy. */
        NotRecorded,
        /** @brief An archived or hand-picked policy: nothing to compare it with. */
        Unknown,
    };
    using Campaigns = std::vector<runtime::EvaluationRecord const*>;

    /** @brief Reads a match file: both policies are named, for it may come from an earlier training. */
    static Match ReadMatch(std::filesystem::path const& file, std::string const& suite);
    /** @brief Reads the last evaluation on demand again when its file changed. */
    void RefreshEvaluation(std::filesystem::path const& file, std::string const& suite);
    /** @brief Reads the last match of the suite again when its file changed. */
    void RefreshMatch(std::string const& suite);
    /** @brief Rereads the BEST manifest of `suite` when it is another suite or the file changed. */
    void RefreshBest(std::string const& suite);
    /** @brief Compares the evaluated policy with the ones of the project, only after a file changed. */
    void RefreshOrigin();
    /** @brief Hashes the policies of the project that `result` may have played: LATEST, or every BEST. */
    EvaluatedAgent OriginOf(eval::SavedEvaluation const& result) const;

    LastResult ResultOnDemand() const;
    static LastResult ResultOf(runtime::EvaluationRecord const& campaign);
    void DrawLast(LastResult const& last);
    /** @brief The figure of the condition that matters: the first one missed, else the first one. */
    void DrawGoal(Measure const& goal, bool former) const;
    void DrawMeasures(std::vector<Measure> const& measures) const;
    void DrawEpisodes(bool former);
    void DrawEpisode(std::size_t index, std::string const& reason, bool first, bool canWatch);
    /** @brief The curve of one metric over the evaluations of the training, and their list. */
    void DrawTraining(Campaigns const& campaigns, editor::EditableSuite const& rules);
    /** @brief The curve of a metric with its target; its last value while there is no curve to draw. */
    void DrawCurve(std::string const& name, double value, runtime::EvaluationGate const* gate, Campaigns const& campaigns);
    /** @brief The table of campaigns, the latest ones or all of them. */
    void DrawCampaigns(Campaigns const& campaigns);
    /** @brief One campaign: its update, the value of each condition, its goal, its result. */
    void DrawCampaignRow(runtime::EvaluationRecord const& campaign, bool withGoal);
    /** @brief Match scores are independent of ordinary evaluation and BEST selection. */
    void DrawMatch() const;
    /** @brief The BEST in a few words, and what its tooltip says. */
    struct BestText final
    {
        std::string note;
        std::string help;
    };
    /** @brief The BEST of a suite, with the metrics the suite judges on. */
    BestText DescribeBest(editor::EditableSuite const& rules) const;
    /** @brief The BEST beside the evaluations of the training that promoted it. */
    void DrawBestLine(editor::EditableSuite const& rules) const;
    /**
     * @brief The card of a BEST that no training shown promoted, or that cannot be used.
     * @param inTraining Whether the card of the training is there: it then has the line of the BEST.
     */
    void DrawBest(editor::EditableSuite const& rules, bool inTraining) const;

    editor::EvaluationDocument const& document_;
    std::filesystem::path checkpoints_;
    std::string historyMetric_;
    bool allEpisodesShown_ = false;
    bool campaignsShown_ = false;
    bool allCampaignsShown_ = false;
    bool metricsShown_ = false;
    bool editingAllowed_ = true;
    bool watchAvailable_ = false;
    std::optional<std::size_t> watchRequest_;
    Hotspots hotspots_;
    /** @brief The BEST manifest last read, its suite and its date: not reread every frame. */
    std::string bestSuite_;
    std::filesystem::file_time_type bestTime_{};
    std::optional<eval::BestRecord> best_;
    std::string bestError_;
    std::optional<schema::PolicyReference> historicalBest_;
    std::filesystem::path bestFile_;
    std::filesystem::file_time_type bestFileTime_{};
    std::filesystem::path evaluationFile_;
    std::filesystem::file_time_type evaluationTime_{};
    std::optional<editor::EvaluationEpisodes> savedEvaluation_;
    /** @brief The episodes that are not in its rows: the ones with nothing to say, in the order they were played. */
    std::vector<std::size_t> otherEpisodes_;
    std::string evaluationError_;
    std::filesystem::path matchFile_;
    std::filesystem::file_time_type matchTime_{};
    Match match_;
    std::string matchError_;
    std::vector<std::filesystem::path> latestFiles_;
    /** @brief What the origin was read from, so that a policy is hashed again only once it changed. */
    std::vector<std::filesystem::file_time_type> originTimes_;
    EvaluatedAgent origin_ = EvaluatedAgent::Unknown;
    double originRetryAt_ = 0.;
};

} // namespace ppokit::studio
