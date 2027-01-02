// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The Evaluation page: the suites of a project (eval/<suite>.json), what they gave and their settings.
 * @details From top to bottom:
 * - the header: the tabs "Results" and "Suite settings", then "Evaluate now" and "Export"; Revert and Save while there is
 *   something to save, the rare actions behind "...";
 * - the suites side by side, and "+" to add one;
 * - the results of the suite chosen (evaluation_results.hpp) or its settings (suite_settings.hpp).
 * Save writes the suites; a suite training would refuse is never saved: its settings say why.
 *
 * Needs a current ImGui context, nothing else (the tests run it headless).
 */
#pragma once

#include "evaluation_results.hpp"
#include "export_menu.hpp"
#include "suite_settings.hpp"
#include "view_layout.hpp"

#include "ppokit/editor/evaluation_document.hpp"
#include "ppokit/editor/export_session.hpp"
#include "ppokit/runtime/run_log.hpp"
#include "ppokit/schema/policy_reference.hpp"

#include <imgui.h>

#include <cstddef>
#include <filesystem>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace ppokit::studio {

/** @brief What the Evaluation page is for: the "?" of its header. */
inline constexpr char EvaluationPurpose[] = "Plays the trained agent on episodes it never trained on, and checks what it reaches.";

/**
 * @brief The names of the suites as the page shows them: without the name of the project when they all begin with it.
 * @param names The suites ("pong_validation", "pong_confirmation").
 * @param project Name of the project ("Pong").
 * @return "validation", "confirmation"; the names as they are when one of them has another beginning.
 */
std::vector<std::string> ShortSuiteNames(std::vector<std::string> names, std::string const& project);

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
    // Its parts edit and read the document it holds: it stays where it was made.
    EvaluationView(EvaluationView const&) = delete;
    EvaluationView& operator=(EvaluationView const&) = delete;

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
    void SetWatchAvailable(bool available) noexcept { results_.SetWatchAvailable(available); }
    std::optional<std::size_t> TakeWatchRequest() noexcept { return results_.TakeWatchRequest(); }
    eval::SavedEvaluation const* SavedResult() const noexcept { return results_.SavedResult(); }
    std::string const& SavedDigest() const noexcept { return results_.SavedDigest(); }
    /** @brief The project owns the export dialog independently of suite changes. */
    std::optional<editor::ExportAction> TakeExportRequest() noexcept;
    /** @brief The agent "Export" writes, and those its arrow offers. */
    void SetExportOffer(ExportOffer const& offer) noexcept { exportOffer_ = offer; }
    /** @brief The agent chosen behind the arrow of "Export", once: the project keeps it. */
    std::optional<editor::ExportSource> TakeExportChoice() noexcept;
    /** @brief Name of the suite shown, which "Evaluate now" plays; empty without a suite. */
    std::string SelectedSuite() const;
    /** @brief Shows the suite of this name, if there is one. */
    void SelectSuite(std::string const& name) noexcept;
    /** @brief Shows the settings of the suites, or their results, as the tabs do. */
    void ShowSettings(bool shown) noexcept { settingsShown_ = shown; }

    editor::EvaluationDocument& Document() noexcept { return document_; }
    editor::EvaluationDocument const& Document() const noexcept { return document_; }
    bool Dirty() const { return document_.Dirty(); }
    /** @brief Whether another program changed the suite files since this page read or wrote them. */
    bool ChangedOnDisk() const { return document_.ChangedOnDisk(); }
    /**
     * @brief What the page knows of its project.
     * @param latest What an evaluation on demand is compared with: the files of the LATEST agent, its policy and the
     *        checkpoint that holds it too.
     * @param name Name of the project: the suites that all begin with it are shown without it.
     */
    void SetProject(std::vector<std::filesystem::path> latest, std::string name = {});
    /** @brief The policy the launch settings make "Evaluate now" play against; empty without one. */
    void SetOpponent(std::string opponent) { opponent_ = std::move(opponent); }
    /** @brief Temporarily blocks suite mutations and persistence while a run is active. */
    void SetEditingAllowed(bool allowed) noexcept { editingAllowed_ = allowed; }
    /** @brief Writes the suites. On failure it returns false: the message is shown, or the settings of the suite refused. */
    bool Save();
    void Revert();
    /** @brief Shows the results, reread on the next frame: an evaluation just ended. */
    void RefreshResults() noexcept;
    std::string const& Status() const noexcept { return status_; }
    /** @brief The results of the suite shown: what is folded there. */
    EvaluationResults& Results() noexcept { return results_; }

    /** @brief Where the last frame drew its controls, in screen coordinates: the tests click there. */
    struct Hotspots final
    {
        /** @brief The "+" beside the suites, or the button of a page without one. */
        ImVec2 addSuite;
        ImVec2 results;
        ImVec2 settings;
        ImVec2 evaluate;
        /** @brief Revert and Save; (0, 0) without a change. */
        ImVec2 revert;
        ImVec2 save;
        ImVec2 metricSelector;
        ImVec2 firstMeasurement;
        ImVec2 firstWatch;
        ImVec2 exportMenu;
        /** @brief The arrow of "Export". */
        ImVec2 exportArrow;
        /** @brief The formats under "Export", and the agents under its arrow; (0, 0) while these menus are closed. */
        ImVec2 exportC99;
        ImVec2 exportOnnx;
        ImVec2 exportBest;
        ImVec2 exportLatest;
        /** @brief The "..." with the rare actions. */
        ImVec2 more;
        SuiteSettings::Hotspots suite;
    };
    Hotspots const& LastHotspots() const noexcept { return hotspots_; }

private:
    /** @brief Tabs and actions; true when "Evaluate now" was clicked. */
    bool DrawHeader(bool canEvaluate, std::string const& whyNot);
    /** @brief The suites, "+", and why the last Save or Revert was refused at the end of the same line. */
    void DrawSuites();
    void DrawNoSuite();
    /** @brief What the page shows of the suite chosen. @return True when "Evaluate now" was clicked there. */
    bool DrawSuite(runtime::RunLog const* journal, bool canEvaluate, std::string const& whyNot);
    /** @brief Shows a suite; what was chosen for the results of the one shown before is forgotten. */
    void Choose(std::size_t suite) noexcept;
    void AddSuite();
    void RemoveSuite();
    /** @brief The first suite that cannot be saved, if any. */
    std::optional<std::size_t> Refused() const;

    editor::EvaluationDocument document_;
    EvaluationResults results_;
    SuiteSettings settings_;
    bool metricsAsked_ = false;
    std::optional<editor::ExportAction> exportAsked_;
    ExportOffer exportOffer_;
    std::optional<editor::ExportSource> exportChosen_;
    std::size_t selected_ = 0;
    std::string projectName_;
    std::string opponent_;
    std::string status_;
    /** @brief What the page says of the last Save or Revert when it was refused; empty when it was done. */
    std::string refusal_;
    /** @brief That refusal is one of Save: it is said as long as there is something to save. */
    bool saveRefused_ = false;
    bool editingAllowed_ = true;
    bool settingsShown_ = false;
    Hotspots hotspots_;
};

} // namespace ppokit::studio
