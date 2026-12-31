// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file studio/evaluation_view.hpp
 * @brief ImGui editor of the evaluation suites of a project (eval/<suite>.json), and their results.
 * @details One column, from top to bottom:
 * - the header: "Evaluate now", Revert and Save;
 * - one tab per suite, and "+ Add suite";
 * - Results: on-demand evaluation, training history with recorded conditions and BEST.
 *   ImPlot adds a curve when present. The table works with ImGui alone.
 * - Suite settings: the scenarios played (seeds, episodes per seed),
 *   the conditions for a campaign to pass (a metric among the built-in ones and the episode
 *   metrics of task.json, "is at least" or "is at most", a threshold), whether a campaign
 *   runs every N updates during training and the further conditions for the training to be
 *   finished, then the ordered criteria that decide whether a passing campaign replaces the
 *   BEST. A status line says whether ppokit-run would accept the suite (its parser's own
 *   message).
 * Save writes the suites; a suite training would refuse is never saved.
 *
 * Needs a current ImGui context, nothing else (the tests run it headless).
 */
#pragma once

#include "view_layout.hpp"

#include "ppokit/editor/evaluation_document.hpp"
#include "ppokit/editor/evaluation_episodes.hpp"
#include "ppokit/editor/export_session.hpp"
#include "ppokit/eval/best_store.hpp"
#include "ppokit/runtime/run_log.hpp"
#include "ppokit/schema/policy_reference.hpp"

#include <imgui.h>

#include <cstddef>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace ppokit::studio {

class EvaluationView final
{
public:
    /**
     * @param folder The eval/ folder of the project (created by the first save).
     * @param checkpoints The checkpoints folder, where the BEST manifests are.
     * @param metrics Episode metrics of the task.
     * @param references Archived actors supplied by the project catalog.
     * @throws schema::SchemaError for a suite file that does not read.
     */
    EvaluationView(std::filesystem::path folder, std::filesystem::path checkpoints,
        std::vector<schema::EpisodeMetric> metrics, std::vector<schema::PolicyReference> const& references = {});

    /**
     * @brief Draws the page.
     * @param journal The campaigns of the run (null without one).
     * @param canEvaluate Whether "Evaluate now" may start an evaluation.
     * @param whyNot What the dimmed "Evaluate now" says instead of its help ("Train first."); empty for its help.
     * @return True when "Evaluate now" was clicked: the caller starts the evaluation.
     */
    bool Draw(runtime::RunLog const* journal, bool canEvaluate, std::string const& whyNot = {});

    /** @brief True once after "Metrics" was clicked: the caller shows the metrics of the task. */
    bool TakeMetricsRequest() noexcept;
    /** @brief Ask to watch the original zero-based episode, also when the rows are sorted. */
    void SetWatchAvailable(bool available) noexcept { watchAvailable_ = available; }
    std::optional<std::size_t> TakeWatchRequest() noexcept;
    eval::SavedEvaluation const* SavedResult() const noexcept { return savedEvaluation_ ? &savedEvaluation_->saved : nullptr; }
    std::string const& SavedDigest() const noexcept;
    void OfferRecording(std::string reason);
    bool TakeRecordingRequest() noexcept;
    /** @brief The project owns the export dialog independently of suite changes. */
    std::optional<editor::ExportAction> TakeExportRequest() noexcept;
    /** @brief Name of the suite shown, which "Evaluate now" plays; empty without a suite. */
    std::string SelectedSuite() const;
    /** @brief Shows the suite of this name, if there is one. */
    void SelectSuite(std::string const& name) noexcept;

    editor::EvaluationDocument& Document() noexcept { return document_; }
    editor::EvaluationDocument const& Document() const noexcept { return document_; }
    bool Dirty() const { return document_.Dirty(); }
    /** @brief Whether another program changed the suite files since this page read or wrote them. */
    bool ChangedOnDisk() const { return document_.ChangedOnDisk(); }
    /**
     * @brief What an evaluation on demand is compared with.
     * @param latest The files of the LATEST agent: its policy, and the checkpoint that holds it too.
     */
    void SetProject(std::vector<std::filesystem::path> latest);
    /** @brief The policy the launch settings make "Evaluate now" play against; empty without one. */
    void SetOpponent(std::string opponent) { opponent_ = std::move(opponent); }
    /** @brief Temporarily blocks suite mutations and persistence while a run is active. */
    void SetEditingAllowed(bool allowed) noexcept { editingAllowed_ = allowed; }
    /** @brief Writes the suites; on failure the message is shown and false returned. */
    bool Save();
    void Revert();
    /** @brief Reread the last completed evaluation and the verified BEST on the next frame. */
    void RefreshResults() noexcept;
    std::string const& Status() const noexcept { return status_; }
    /** @brief Shows every campaign of the journal, or the latest ones only. */
    void SetAllCampaignsShown(bool shown) noexcept { allCampaignsShown_ = shown; }
    /** @brief Shows or hides the editor of the BEST criteria, as the link "Change" does. */
    void SetRankingShown(bool shown) noexcept { rankingShown_ = shown; }

    /** @brief Where the last frame drew its controls, in screen coordinates: the tests click there. */
    struct Hotspots final
    {
        /** @brief The button "+ Add suite". */
        ImVec2 addSuite;
        ImVec2 results;
        ImVec2 settings;
        ImVec2 metricSelector;
        ImVec2 firstMeasurement;
        ImVec2 firstWatch;
        ImVec2 record;
        ImVec2 exportMenu;
        ImVec2 exportC99;
        ImVec2 exportOnnx;
        ImVec2 importOnnx;
    };
    /** @brief Also available when the project's evaluation suites cannot be read. */
    static std::optional<editor::ExportAction> DrawExportButtons(Hotspots* hotspots = nullptr);
    Hotspots const& LastHotspots() const noexcept { return hotspots_; }

private:
    /** @brief Title, purpose, Evaluate now, Revert and Save; true when "Evaluate now" was clicked. */
    bool DrawHeader(bool canEvaluate, std::string const& whyNot);
    /** @brief One tab per suite, then "+ Add suite". */
    void DrawSuiteTabs();
    /** @brief The BEST, the last evaluation on demand and the campaigns of the journal, latest first. */
    void DrawResults(editor::EditableSuite const& suite, runtime::RunLog const* journal, std::string const& whyNot);
    /** @brief Reads the last match of the suite again when its file changed. */
    void RefreshMatch(std::string const& suite);
    /** @brief Match scores are independent of ordinary evaluation and BEST selection. */
    void DrawFixedOpponent();
    /** @brief Latest recorded value and optional curve, independently of edits to the suite. */
    void DrawTrainingSummary(std::vector<runtime::EvaluationRecord const*> const& campaigns);
    /** @brief The table of campaigns, the latest ones or all of them. */
    void DrawCampaigns(std::vector<runtime::EvaluationRecord const*> const& campaigns);
    /** @brief One campaign: its update, the value of each condition, its goal, its result. */
    void DrawCampaignRow(runtime::EvaluationRecord const& campaign, bool withGoal);
    /** @brief The rules of a suite, a row each, then its name with Duplicate and Remove. */
    void DrawRules(editor::EditableSuite& suite);
    /** @brief Duplicates or removes the suite shown, as asked while it was drawn. */
    void ApplySuiteChange();
    void DrawCampaign(editor::EditableSuite& suite);
    /**
     * @brief Conditions in the flow of a sentence: metric, comparison, threshold, "x", then "+ condition".
     * @param afterOthers True when the sentence already states a condition: the first one here follows an "and".
     */
    void DrawConditions(FillInSentence& sentence, char const* id, std::vector<editor::EditableGate>& conditions,
        bool afterOthers);
    void DrawGates(editor::EditableSuite& suite);
    void DrawTraining(editor::EditableSuite& suite);
    void DrawRanking(editor::EditableSuite& suite);
    void DrawVerdict();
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
    /** @brief Compares the evaluated policy with the ones of the project, only after a file changed. */
    void RefreshOrigin();
    /** @brief Hashes the policies of the project that `result` may have played: LATEST, or every BEST. */
    EvaluatedAgent OriginOf(eval::SavedEvaluation const& result) const;
    /** @brief Display the last on-demand report, reading its file only after a change. */
    void DrawSavedEvaluation(std::filesystem::path const& file, std::string const& suite, std::uint64_t newest);
    void DrawEpisodes(bool canWatch);
    /** @brief The BEST of a suite, with the metrics the suite judges on. */
    void DrawBest(editor::EditableSuite const& rules);
    /** @brief Rereads the BEST manifest of `suite` when it is another suite or the file changed. */
    void RefreshBest(std::string const& suite);
    /** @brief A combo of the metric names; true when changed. */
    bool MetricCombo(char const* id, std::string& metric) const;

    /** @brief What a button of the suite shown asked for in this frame. */
    enum class SuiteChange
    {
        None,
        Duplicate,
        Remove,
    };

    editor::EvaluationDocument document_;
    SuiteChange suiteChange_ = SuiteChange::None;
    bool metricsAsked_ = false;
    std::optional<editor::ExportAction> exportAsked_;
    std::filesystem::path checkpoints_;
    std::size_t selected_ = 0;
    std::string status_;
    bool statusIsError_ = false;
    bool editingAllowed_ = true;
    bool settingsShown_ = false;
    std::string historyMetric_;
    bool allCampaignsShown_ = false;
    bool rankingShown_ = false;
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
    bool watchAvailable_ = false;
    std::optional<std::size_t> watchRequest_;
    bool recordingRequested_ = false;
    std::string recordingReason_;
    bool episodeDetails_ = false;
    std::string evaluationError_;
    std::filesystem::path matchFile_;
    std::filesystem::file_time_type matchTime_{};
    /** @brief The last match of a suite against a fixed opponent. */
    struct Match final
    {
        /** @brief The scores and the two policies; empty without a match. */
        std::string summary;
        /** @brief Whether every condition was met; nothing when the suite has none. */
        std::optional<bool> passed;
        /** @brief Update of the agent that played; 0 when it is not recorded. */
        std::uint64_t update = 0;
    };
    Match match_;
    std::string matchError_;
    std::string opponent_;
    std::vector<std::filesystem::path> latestFiles_;
    /** @brief What the origin was read from, so that a policy is hashed again only once it changed. */
    std::vector<std::filesystem::file_time_type> originTimes_;
    EvaluatedAgent origin_ = EvaluatedAgent::Unknown;
    double originRetryAt_ = 0.;
};

} // namespace ppokit::studio
