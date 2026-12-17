/**
 * @file include/ppokit/runtime/curriculum.hpp
 * @brief The curriculum of a project: stages from easy to hard, run by ppokit-run.
 * @details A project declares one curriculum file (project.json "externalCurriculum"):
 *
 * @code{.json}
 * {
 *   "schema": "ppokit.curriculum/1",
 *   "id": "reach-distance",
 *   "stages": [
 *     { "name": "near", "payload": { "start_distance": [0.2, 0.5] },
 *       "promotion": { "source": "episode", "metric": "success", "window": 50, "threshold": 0.8 } },
 *     { "name": "far", "payload": { "start_distance": [0.5, 1.5] },
 *       "promotion": { "source": "episode", "metric": "success", "window": 50, "threshold": 0.8 } }
 *   ]
 * }
 * @endcode
 * The payload of a stage is what the environment sets for it (apply_curriculum_stage of the
 * environment ABI); the engine never reads it. A stage is promoted by a window of training
 * episodes (PromotionWindow: once a window of episodes is complete, the stage is promoted if
 * their success rate reaches the threshold, and a new empty window starts either way), by an
 * evaluation suite or by a budget of updates. `"auto_advance": false` keeps a stage: the last
 * stage of a curriculum that must go on training (the full task) uses it.
 *
 * Rehearsals: training is cut into blocks of `block_updates` updates, and a stage's
 * `"rehearsal_weights"` (stage name -> number of blocks, its own name included) shares those
 * blocks between it and earlier stages by a smooth weighted round robin. `"rehearsal_clock"`
 * says where the blocks are counted from: `"stage"` (default) restarts the cycle at each
 * promotion, so a stage promoted within a few blocks never reaches the rehearsals placed late
 * in its cycle; `"run"` counts from the start of the run, so the cycle goes on across
 * promotions and every rehearsal keeps its share however fast the stages pass.
 */
#pragma once

#include "ppokit/runtime/promotion_window.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace ppokit::runtime {

/** @brief Event that can validate a curriculum stage. */
enum class PromotionSource : std::uint8_t
{
    Episode,
    Evaluation,
    Updates,
};

/** @brief Project-neutral promotion criterion owned by the common curriculum engine. */
struct PromotionCriterion final
{
    PromotionSource source = PromotionSource::Episode;
    std::size_t window = 1;
    double threshold = 1.0;
    std::uint64_t updates = 0;
    std::string suite;
    std::string metric;
};

/** @brief One common stage; payload is interpreted only by the environment adapter. */
struct OrchestrationStage final
{
    std::string name;
    std::string payload = "{}";
    PromotionCriterion promotion;
    bool autoAdvance = true;
    double maximumSeconds = 0.0;
    /** @brief Optional smooth weighted-round-robin shares, indexed by plan stage. */
    std::vector<std::uint32_t> rehearsalWeights;
};

/** @brief Where the rehearsal schedule counts its blocks from. */
enum class RehearsalClock : std::uint8_t
{
    /** @brief From the start of the current stage: every promotion restarts the cycle (historical). */
    Stage,
    /** @brief From update 0 of the run: the cycle goes on across promotions. */
    Run,
};

/** @brief Ordered stages plus deterministic rehearsal scheduling. */
struct OrchestrationPlan final
{
    std::string id;
    std::vector<OrchestrationStage> stages;
    std::size_t rehearsalEveryBlocks = 0;
    std::uint64_t blockUpdates = 20;
    std::uint64_t primaryUpdates = 0;
    std::uint64_t priorUpdates = 0;
    /**
     * @brief Clock of every rehearsal schedule ("rehearsal_clock" of curriculum.json).
     * @details With Stage, a stage promoted within its first blocks never reaches the
     *          rehearsals that come late in its cycle. With Run, each stage still uses its own
     *          weights, but the position in the cycle follows the run's update counter.
     */
    RehearsalClock rehearsalClock = RehearsalClock::Stage;
};

/** @brief Result of a curriculum event, including the reason shown by CLI and Studio. */
struct CurriculumDecision final
{
    bool changed = false;
    bool completed = false;
    std::string reason;
};

/**
 * @brief Single state machine used by episode, evaluation and update-budget curricula.
 * @details It owns promotion, rehearsal selection, reasons and exact persistence. A project
 *          adapter only applies StagePayload() and reports domain outcomes.
 */
class CurriculumEngine final
{
public:
    /** @throws std::invalid_argument for an invalid plan. */
    explicit CurriculumEngine(OrchestrationPlan plan);

    std::size_t Stage() const noexcept { return stage_; }
    std::size_t ActiveStage() const noexcept { return activeStage_; }
    std::size_t Stages() const noexcept { return plan_.stages.size(); }
    std::string const& StageName() const noexcept { return plan_.stages[stage_].name; }
    std::string const& ActiveStageName() const noexcept { return plan_.stages[activeStage_].name; }
    std::string const& StagePayload() const noexcept { return plan_.stages[activeStage_].payload; }
    std::string const& Payload(std::size_t stage) const { return plan_.stages.at(stage).payload; }
    PromotionCriterion const& Criterion() const noexcept { return plan_.stages[stage_].promotion; }
    double MaximumSeconds() const noexcept { return plan_.stages[stage_].maximumSeconds; }
    bool AtFinalStage() const noexcept { return stage_ + 1 == plan_.stages.size(); }
    bool Completed() const noexcept { return completed_; }
    std::size_t WindowEpisodes() const noexcept { return window_.Episodes(); }
    std::size_t WindowSuccesses() const noexcept { return window_.Successes(); }
    std::uint64_t StageStartUpdate() const noexcept { return stageStartUpdate_; }
    std::string const& LastReason() const noexcept { return lastReason_; }
    std::string const& LastEvaluation() const noexcept { return lastEvaluation_; }

    /** @brief Records an eligible or ignored training episode. */
    CurriculumDecision RecordEpisode(bool eligible, bool success);
    /** @brief Records an optimizer boundary and selects the next deterministic rehearsal block. */
    CurriculumDecision RecordUpdate(std::uint64_t update);
    /** @brief Records an independent evaluation campaign and its named aggregates. */
    CurriculumDecision RecordEvaluation(std::string const& suite,
        std::vector<std::pair<std::string, double>> const& metrics, bool passed);

    /**
     * @brief Starts at an exact stage/window/update state.
     * @param skippedUpdates Updates of the run trained without the curriculum (SkipUpdates):
     *        the Run rehearsal clock does not count them.
     */
    void Restore(std::size_t stage, std::size_t episodes, std::size_t successes,
        std::uint64_t stageStartUpdate = 0, std::uint64_t lastUpdate = 0, bool completed = false,
        std::uint64_t skippedUpdates = 0);
    /**
     * @brief Continues after `updates` updates were trained without the curriculum (it was
     *        switched off): they count for no stage, neither for an update budget nor for the
     *        rehearsal schedule, and the stage, its window and its active rehearsal are kept.
     */
    void SkipUpdates(std::uint64_t updates) noexcept
    {
        stageStartUpdate_ += updates;
        lastUpdate_ += updates;
        skippedUpdates_ += updates;
    }
    std::optional<std::size_t> StageIndex(std::string const& name) const;
    /** @brief Versioned state used in the publication generation. */
    std::string StateJson() const;
    /** @brief Restores StateJson and rejects a state belonging to another plan. */
    void RestoreJson(std::string const& state);
    /** @brief Human-readable, versioned snapshot consumed by the Studio. */
    std::string StatusJson() const;

private:
    CurriculumDecision Promote(std::string reason);
    void SelectActiveStage(std::uint64_t update);
    std::uint64_t Fingerprint() const;

    OrchestrationPlan plan_;
    std::size_t stage_ = 0;
    std::size_t activeStage_ = 0;
    PromotionWindow window_;
    std::uint64_t stageStartUpdate_ = 0;
    std::uint64_t lastUpdate_ = 0;
    /** @brief Updates trained while the curriculum was switched off, kept out of the Run clock. */
    std::uint64_t skippedUpdates_ = 0;
    bool completed_ = false;
    std::string lastReason_ = "Curriculum has not received a result yet.";
    std::string lastEvaluation_;
};

/**
 * @brief Loads the canonical curriculum schema and the two historical Blue formats.
 * @param path Configuration file (`ppokit.curriculum/1`, adaptive gates v2, or V2/V3 quotas).
 */
OrchestrationPlan LoadOrchestrationPlan(std::filesystem::path const& path);

} // namespace ppokit::runtime
