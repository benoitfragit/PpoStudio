// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file src/runtime/curriculum.cpp
 * @brief The curriculum engine: promotion, rehearsal, persistence, and the curriculum file formats.
 */
#include "ppokit/runtime/curriculum.hpp"
#include "ppokit/runtime/curriculum_draft.hpp"

#include "ppokit/schema/json_count.hpp"

#include "../schema/json_validation.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>
#include <locale>
#include <nlohmann/json.hpp>
#include <set>
#include <sstream>
#include <stdexcept>
#include <system_error>
#include <utility>

namespace ppokit::runtime {
namespace {

using Json = nlohmann::ordered_json;
using schema::detail::ChildPath;
using schema::detail::CountOf;
using schema::detail::ErrorReporter;
using schema::detail::RequireString;

std::string SourceName(PromotionSource source)
{
    switch (source)
    {
    case PromotionSource::Episode: return "episode";
    case PromotionSource::Evaluation: return "evaluation";
    case PromotionSource::Updates: return "updates";
    }
    return "unknown";
}

/** @brief Locale-independent round-trip representation used by plan fingerprints. */
std::string ExactDouble(double value)
{
    std::ostringstream text;
    text.imbue(std::locale::classic());
    text << std::setprecision(std::numeric_limits<double>::max_digits10) << value;
    return text.str();
}

PromotionSource ReadSource(std::string const& source, std::string const& path, ErrorReporter const& errors)
{
    if (source == "episode") return PromotionSource::Episode;
    if (source == "evaluation") return PromotionSource::Evaluation;
    if (source == "updates") return PromotionSource::Updates;
    errors.Fail(path, "unknown promotion source '" + source + "' (expected episode, evaluation or updates)");
}

double MetricValue(std::vector<std::pair<std::string, double>> const& metrics, std::string const& name,
    bool passed)
{
    if (name.empty()) return passed ? 1.0 : 0.0;
    auto const found = std::find_if(metrics.begin(), metrics.end(), [&](auto const& value) { return value.first == name; });
    if (found == metrics.end())
        throw std::invalid_argument("PPOKit curriculum: evaluation has no metric '" + name + "'");
    return found->second;
}

std::uint64_t HashText(std::uint64_t hash, std::string const& text) noexcept
{
    constexpr std::uint64_t prime = 1099511628211ULL;
    for (unsigned char value : text)
    {
        hash ^= value;
        hash *= prime;
    }
    return hash;
}

void ValidatePlan(OrchestrationPlan const& plan)
{
    if (plan.stages.empty()) throw std::invalid_argument("PPOKit curriculum: at least one stage is required");
    for (std::size_t index = 0; index < plan.stages.size(); ++index)
    {
        OrchestrationStage const& stage = plan.stages[index];
        if (stage.name.empty()) throw std::invalid_argument("PPOKit curriculum: a stage name is empty");
        auto const duplicate = std::find_if(plan.stages.begin(), plan.stages.begin() + index,
            [&](OrchestrationStage const& other) { return other.name == stage.name; });
        if (duplicate != plan.stages.begin() + index)
            throw std::invalid_argument("PPOKit curriculum: duplicate stage '" + stage.name + "'");
        PromotionCriterion const& criterion = stage.promotion;
        if (criterion.source == PromotionSource::Updates && criterion.updates == 0)
            throw std::invalid_argument("PPOKit curriculum: stage '" + stage.name + "' has no update budget");
        if (criterion.source == PromotionSource::Episode
            && (criterion.window == 0 || !std::isfinite(criterion.threshold)
                || criterion.threshold < 0.0 || criterion.threshold > 1.0))
            throw std::invalid_argument("PPOKit curriculum: invalid episode criterion of stage '" + stage.name + "'");
        if (criterion.source == PromotionSource::Evaluation
            && (!std::isfinite(criterion.threshold) || criterion.threshold < 0.0))
            throw std::invalid_argument("PPOKit curriculum: invalid evaluation criterion of stage '" + stage.name + "'");
        if (!Json::parse(stage.payload, nullptr, false).is_object())
            throw std::invalid_argument("PPOKit curriculum: payload of stage '" + stage.name + "' is not an object");
        if (!std::isfinite(stage.maximumSeconds) || stage.maximumSeconds < 0.0)
            throw std::invalid_argument("PPOKit curriculum: invalid time budget of stage '" + stage.name + "'");
        if (!stage.rehearsalWeights.empty())
        {
            if (stage.rehearsalWeights.size() != index + 1 || stage.rehearsalWeights.back() == 0)
                throw std::invalid_argument("PPOKit curriculum: invalid rehearsal weights of stage '" + stage.name + "'");
            if (plan.blockUpdates == 0)
                throw std::invalid_argument("PPOKit curriculum: weighted rehearsals require a nonzero block size");
        }
    }
    if ((plan.primaryUpdates == 0) != (plan.priorUpdates == 0))
        throw std::invalid_argument("PPOKit curriculum: primary and prior rehearsal quotas must be set together");
    if (plan.primaryUpdates > std::numeric_limits<std::uint64_t>::max() - plan.priorUpdates)
        throw std::invalid_argument("PPOKit curriculum: the primary and prior rehearsal quotas are too large");
    if (plan.rehearsalEveryBlocks != 0 && plan.blockUpdates == 0)
        throw std::invalid_argument("PPOKit curriculum: a rehearsal block size cannot be zero");
}

/**
 * @brief The "rehearsal_weights" of stage `index` of a curriculum file, indexed by plan stage.
 * @details Every value is checked before it is converted: a whole number of blocks from 0 to
 *          4294967295 (a negative, fractional, too large or non-numeric value is refused, not
 *          wrapped or truncated). Every name must be an earlier stage or the stage itself, whose
 *          own weight must be at least 1. An earlier stage left out rehearses 0 blocks.
 * @param names Names of every stage of the file, in order.
 * @throws std::invalid_argument naming the stage, the key and the faulty value.
 */
std::vector<std::uint32_t> ReadRehearsalWeights(Json const& weights, std::vector<std::string> const& names,
    std::size_t index)
{
    std::string const where = "PPOKit curriculum: rehearsal_weights of stage '" + names[index] + "'";
    if (!weights.is_object()) throw std::invalid_argument(where + " must be an object");
    std::vector<std::uint32_t> result(index + 1, 0);
    for (auto const& [name, value] : weights.items())
    {
        std::string const entry = where + ": \"" + name + "\": " + value.dump();
        bool const whole = value.is_number_unsigned()
            || (value.is_number_integer() && value.get<std::int64_t>() >= 0);
        if (!whole || value.get<std::uint64_t>() > std::numeric_limits<std::uint32_t>::max())
            throw std::invalid_argument(entry + " is not a whole number of blocks from 0 to "
                + std::to_string(std::numeric_limits<std::uint32_t>::max()));
        auto const stage = name == names[index] ? names.begin() + static_cast<std::ptrdiff_t>(index)
                                                : std::find(names.begin(), names.end(), name);
        if (stage == names.end())
            throw std::invalid_argument(entry + " names no stage of the curriculum");
        std::size_t const position = static_cast<std::size_t>(stage - names.begin());
        if (position > index)
            throw std::invalid_argument(entry + " names a later stage: a stage rehearses only the stages before it");
        result[position] = static_cast<std::uint32_t>(value.get<std::uint64_t>());
    }
    if (result.back() == 0)
        throw std::invalid_argument(where + " must give the stage itself at least one block (\"" + names[index]
            + "\": 1 or more)");
    return result;
}

/**
 * @brief The whole number `key` of `object`, `fallback` when absent.
 * @details 50.0 is the whole number 50; a negative, fractional, too large or non-numeric value is
 *          refused, not wrapped or truncated.
 */
template<typename Count>
Count ReadCount(Json const& object, char const* key, Count fallback, std::string const& path, ErrorReporter const& errors)
{
    if (!object.contains(key)) return fallback;
    Json const& value = object.at(key);
    // Above 2^53 a double no longer tells two whole numbers apart.
    constexpr double largestExact = 9007199254740992.0;
    double const number = value.is_number_float() ? value.get<double>() : 0.0;
    bool const whole = value.is_number_unsigned() || (value.is_number_integer() && value.get<std::int64_t>() >= 0)
        || (value.is_number_float() && number >= 0.0 && number <= largestExact && std::floor(number) == number);
    std::uint64_t const count = !whole ? 0
        : value.is_number_float() ? static_cast<std::uint64_t>(number) : value.get<std::uint64_t>();
    if (!whole || count > std::numeric_limits<Count>::max())
        errors.Fail(ChildPath(path, key), "expected a whole number of 0 or more, got " + value.dump());
    return static_cast<Count>(count);
}

/** @brief The finite number `key` of `object`, 0 or more; `fallback` when absent. */
double ReadNonNegative(Json const& object, char const* key, double fallback, std::string const& path,
    ErrorReporter const& errors)
{
    if (!object.contains(key)) return fallback;
    double const number = schema::detail::RequireFiniteNumber(object.at(key), ChildPath(path, key), errors);
    if (number < 0.0) errors.Fail(ChildPath(path, key), "expected a number of 0 or more, got " + object.at(key).dump());
    return number;
}

bool ReadBool(Json const& object, char const* key, bool fallback, std::string const& path, ErrorReporter const& errors)
{
    if (!object.contains(key)) return fallback;
    if (!object.at(key).is_boolean()) errors.Fail(ChildPath(path, key), "expected true or false");
    return object.at(key).get<bool>();
}

std::string ReadText(Json const& object, char const* key, std::string const& fallback, std::string const& path,
    ErrorReporter const& errors)
{
    return object.contains(key) ? RequireString(object.at(key), ChildPath(path, key), errors) : fallback;
}

/** @brief The member `key` of `object`, which must have it. */
Json const& RequireMember(Json const& object, char const* key, std::string const& path, ErrorReporter const& errors)
{
    if (!object.contains(key)) errors.Fail(ChildPath(path, key), "missing required key");
    return object.at(key);
}

/** @brief The list of stages under `key`, each one an object named by its text `nameKey`. */
Json const& RequireStages(Json const& root, char const* key, char const* nameKey, ErrorReporter const& errors)
{
    Json const& stages = RequireMember(root, key, "", errors);
    if (!stages.is_array()) errors.Fail(key, "expected a list of stages");
    for (std::size_t index = 0; index < stages.size(); ++index)
    {
        std::string const path = std::string(key) + "[" + std::to_string(index) + "]";
        schema::detail::RequireObject(stages[index], path, errors);
        RequireString(RequireMember(stages[index], nameKey, path, errors), ChildPath(path, nameKey), errors);
    }
    return stages;
}

/** @brief Refuses a key of a `ppokit.curriculum/1` file that nothing reads, but for a description. */
void RequireStageKeys(Json const& object, std::set<std::string> known, std::string const& path,
    ErrorReporter const& errors)
{
    for (auto const& item : object.items())
    {
        // What describes the file to its readers: "description", "$schema", "_note"...
        static std::set<std::string> const notes{"author", "comment", "description", "label", "note", "notes", "title", "version"};
        if (notes.count(item.key()) != 0 || item.key().rfind('_', 0) == 0 || item.key().rfind('$', 0) == 0) known.insert(item.key());
    }
    schema::detail::RequireKnownKeys(object, known, path, errors);
}

/** @brief One stage of a `ppokit.curriculum/1` file. @param names Every stage name of the file, in order. */
OrchestrationStage ReadStage(Json const& value, std::vector<std::string> const& names, std::size_t index,
    ErrorReporter const& errors)
{
    std::string const path = "stage '" + names[index] + "'";
    RequireStageKeys(value, {"name", "payload", "promotion", "auto_advance", "max_seconds", "rehearsal_weights"}, path, errors);
    OrchestrationStage stage;
    stage.name = names[index];
    stage.payload = value.value("payload", Json::object()).dump();
    std::string const promotionPath = ChildPath(path, "promotion");
    Json const& promotion = RequireMember(value, "promotion", path, errors);
    schema::detail::RequireObject(promotion, promotionPath, errors);
    RequireStageKeys(promotion, {"source", "metric", "suite", "window", "threshold", "updates"}, promotionPath, errors);
    PromotionCriterion& criterion = stage.promotion;
    std::string const sourcePath = ChildPath(promotionPath, "source");
    criterion.source = ReadSource(
        RequireString(RequireMember(promotion, "source", promotionPath, errors), sourcePath, errors), sourcePath, errors);
    criterion.window = ReadCount(promotion, "window", std::size_t{1}, promotionPath, errors);
    criterion.threshold = ReadNonNegative(promotion, "threshold", 1.0, promotionPath, errors);
    criterion.updates = ReadCount(promotion, "updates", std::uint64_t{}, promotionPath, errors);
    criterion.suite = ReadText(promotion, "suite", {}, promotionPath, errors);
    criterion.metric = ReadText(promotion, "metric", {}, promotionPath, errors);
    stage.autoAdvance = ReadBool(value, "auto_advance", true, path, errors);
    stage.maximumSeconds = ReadNonNegative(value, "max_seconds", 0.0, path, errors);
    if (value.contains("rehearsal_weights"))
        stage.rehearsalWeights = ReadRehearsalWeights(value.at("rehearsal_weights"), names, index);
    return stage;
}

/** @brief A `ppokit.curriculum/1` file. */
OrchestrationPlan ReadCommonPlan(Json const& root, std::string const& defaultId, ErrorReporter const& errors)
{
    RequireStageKeys(root, {"schema", "id", "stages", "block_updates", "rehearsal_every_blocks", "rehearsal_clock"}, "", errors);
    OrchestrationPlan plan;
    plan.id = ReadText(root, "id", defaultId, "", errors);
    plan.rehearsalEveryBlocks = ReadCount(root, "rehearsal_every_blocks", std::size_t{}, "", errors);
    plan.blockUpdates = ReadCount(root, "block_updates", std::uint64_t{20}, "", errors);
    std::string clock = "stage";
    if (root.contains("rehearsal_clock"))
    {
        if (!root.at("rehearsal_clock").is_string())
            throw std::invalid_argument("PPOKit curriculum: rehearsal_clock must be a string, 'stage' or 'run'");
        clock = root.at("rehearsal_clock").get<std::string>();
    }
    if (clock == "run")
        plan.rehearsalClock = RehearsalClock::Run;
    else if (clock != "stage")
        throw std::invalid_argument("PPOKit curriculum: rehearsal_clock is 'stage' or 'run', not '" + clock + "'");
    // The names first: a rehearsal weight names an earlier stage, never a later one or none.
    Json const& stages = RequireStages(root, "stages", "name", errors);
    std::vector<std::string> names;
    for (Json const& value : stages) names.push_back(value.at("name").get<std::string>());
    for (std::size_t index = 0; index < stages.size(); ++index)
        plan.stages.push_back(ReadStage(stages[index], names, index, errors));
    return plan;
}

/** @brief What the environment reads of a stage in both historical formats. */
std::string HistoricalPayload(Json const& stage, std::string const& path, ErrorReporter const& errors)
{
    return Json{{"blue", RequireMember(stage, "blue", path, errors)}, {"red", RequireMember(stage, "red", path, errors)},
        {"hostileZones", RequireMember(stage, "hostileZones", path, errors)}}.dump();
}

/** @brief The historical adaptive gates (v2); its other keys belong to the tools that wrote it. */
OrchestrationPlan ReadGates(Json const& root, ErrorReporter const& errors)
{
    OrchestrationPlan plan;
    plan.id = ReadText(root, "contractId", "adaptive-gates", "", errors);
    plan.rehearsalEveryBlocks = ReadCount(root, "rehearsalEveryBlocks", std::size_t{}, "", errors);
    for (Json const& gate : RequireStages(root, "gates", "id", errors))
    {
        OrchestrationStage stage;
        stage.name = gate.at("id").get<std::string>();
        std::string const path = "gate '" + stage.name + "'";
        stage.payload = HistoricalPayload(gate, path, errors);
        stage.promotion.source = PromotionSource::Evaluation;
        stage.promotion.suite = "validation";
        stage.promotion.metric = "mission_success.rate";
        RequireMember(gate, "thresholdPercent", path, errors);
        stage.promotion.threshold = ReadNonNegative(gate, "thresholdPercent", 0.0, path, errors) / 100.0;
        stage.autoAdvance = ReadBool(gate, "autoAdvance", true, path, errors);
        stage.maximumSeconds = ReadNonNegative(gate, "maxSeconds", 0.0, path, errors);
        plan.stages.push_back(std::move(stage));
    }
    return plan;
}

/** @brief The historical update quotas (V2, V3); its other keys belong to the tools that wrote it. */
OrchestrationPlan ReadQuotas(Json const& root, ErrorReporter const& errors)
{
    OrchestrationPlan plan;
    plan.id = "blue-quota-v" + std::to_string(ReadCount(root, "formatVersion", std::uint32_t{}, "", errors));
    if (root.contains("rehearsal"))
    {
        Json const& rehearsal = root.at("rehearsal");
        schema::detail::RequireObject(rehearsal, "rehearsal", errors);
        for (char const* key : {"primaryUpdates", "priorUpdates"}) RequireMember(rehearsal, key, "rehearsal", errors);
        plan.primaryUpdates = ReadCount(rehearsal, "primaryUpdates", std::uint64_t{}, "rehearsal", errors);
        plan.priorUpdates = ReadCount(rehearsal, "priorUpdates", std::uint64_t{}, "rehearsal", errors);
    }
    for (Json const& value : RequireStages(root, "stages", "id", errors))
    {
        OrchestrationStage stage;
        stage.name = value.at("id").get<std::string>();
        std::string const path = "stage '" + stage.name + "'";
        stage.payload = HistoricalPayload(value, path, errors);
        stage.promotion.source = PromotionSource::Updates;
        RequireMember(value, "updates", path, errors);
        stage.promotion.updates = ReadCount(value, "updates", std::uint64_t{}, path, errors);
        plan.stages.push_back(std::move(stage));
    }
    return plan;
}

/**
 * @brief The count `key` of a saved state.
 * @throws std::invalid_argument for a number that is no count: the state is refused as that of another plan is.
 */
template <typename Count>
Count SavedCount(Json const& state, char const* key)
{
    Json const& value = state.at(key);
    try
    {
        return CountOf<Count>(value);
    }
    catch (Json::type_error const&)
    {
        if (!value.is_number()) throw;
        throw std::invalid_argument(std::string("PPOKit curriculum: saved ") + key + " is not a count");
    }
}

} // namespace

CurriculumEngine::CurriculumEngine(OrchestrationPlan plan) : plan_(std::move(plan))
{
    ValidatePlan(plan_);
}

CurriculumDecision CurriculumEngine::Promote(std::string reason)
{
    lastReason_ = std::move(reason);
    window_.Clear();
    if (AtFinalStage())
    {
        completed_ = true;
        SelectActiveStage(lastUpdate_);
        return {false, true, lastReason_};
    }
    ++stage_;
    stageStartUpdate_ = lastUpdate_;
    // The rehearsal schedule of the new stage applies at once, by the rule Restore applies: a
    // state saved right after the promotion resumes as it was, and a run that goes on trains
    // what a resumed one would.
    SelectActiveStage(lastUpdate_);
    return {true, false, lastReason_};
}

CurriculumDecision CurriculumEngine::RecordEpisode(bool eligible, bool success)
{
    return RecordEpisode(activeStage_, eligible, success);
}

CurriculumDecision CurriculumEngine::RecordEpisode(std::size_t playedStage, bool eligible, bool success)
{
    if (playedStage >= plan_.stages.size())
        throw std::invalid_argument("PPOKit curriculum: an episode was played at a stage absent from the plan");
    if (completed_ || Criterion().source != PromotionSource::Episode)
        return {false, completed_, lastReason_};
    if (playedStage != stage_)
    {
        // A rehearsal episode trains, but says nothing of the stage being learned. The reason is
        // returned, not kept: the status keeps telling where the promotion window stands.
        return {false, false, "Episode of rehearsal stage '" + plan_.stages[playedStage].name
            + "' ignored: only episodes of stage '" + StageName() + "' count for its promotion."};
    }
    if (!eligible)
    {
        lastReason_ = "Episode ignored by the stage eligibility rule.";
        return {false, false, lastReason_};
    }
    PromotionCriterion const criterion = Criterion();
    std::size_t const decisionEpisodes = window_.Episodes() + 1;
    std::size_t const decisionSuccesses = window_.Successes() + (success ? 1 : 0);
    bool const promoted = window_.Record(success, criterion.window, criterion.threshold);
    if (promoted)
    {
        std::ostringstream reason;
        reason.imbue(std::locale::classic());
        if (plan_.stages[stage_].autoAdvance)
        {
            reason << "Promoted after " << criterion.window << " eligible episodes at or above "
                   << criterion.threshold * 100.0 << "% success.";
            return Promote(reason.str());
        }
        reason << "Maintained after " << decisionSuccesses << "/" << decisionEpisodes
               << " successes: automatic promotion is disabled.";
        lastReason_ = reason.str();
        return {false, false, lastReason_};
    }
    std::ostringstream reason;
    reason.imbue(std::locale::classic());
    if (decisionEpisodes == criterion.window)
        reason << "Maintained after a completed window: " << decisionSuccesses << "/" << decisionEpisodes;
    else
        reason << "Maintained: " << window_.Successes() << "/" << window_.Episodes();
    reason << " successes; validation requires " << criterion.threshold * 100.0 << "% over "
           << criterion.window << " episodes.";
    lastReason_ = reason.str();
    return {false, false, lastReason_};
}

void CurriculumEngine::SelectActiveStage(std::uint64_t update)
{
    // A completed curriculum keeps its final stage: nothing is learned any more to rehearse for.
    activeStage_ = completed_ ? stage_ : ScheduledStage(update);
}

std::size_t CurriculumEngine::ScheduledStage(std::uint64_t update) const
{
    if (stage_ == 0) return 0;
    // The position in the rehearsal cycle: the updates since the stage started, or since the
    // run started; the updates trained without the curriculum are in neither.
    std::uint64_t const start = plan_.rehearsalClock == RehearsalClock::Run ? skippedUpdates_ : stageStartUpdate_;
    std::uint64_t const offset = update >= start ? update - start : 0;
    std::vector<std::uint32_t> const& weights = plan_.stages[stage_].rehearsalWeights;
    if (!weights.empty())
    {
        std::uint64_t const block = offset / plan_.blockUpdates;
        std::uint64_t total = 0;
        for (std::uint32_t const weight : weights) total += weight;
        std::vector<std::int64_t> credit(weights.size(), 0);
        std::size_t selected = stage_;
        for (std::uint64_t position = 0; position <= block % total; ++position)
        {
            selected = 0;
            for (std::size_t index = 0; index < weights.size(); ++index)
            {
                credit[index] += weights[index];
                if (credit[index] > credit[selected]) selected = index;
            }
            credit[selected] -= static_cast<std::int64_t>(total);
        }
        return selected;
    }
    if (plan_.primaryUpdates != 0 && plan_.priorUpdates != 0)
    {
        std::uint64_t const cycle = plan_.primaryUpdates + plan_.priorUpdates;
        std::uint64_t const cycleIndex = offset / cycle;
        if (offset % cycle >= plan_.primaryUpdates) return static_cast<std::size_t>(cycleIndex % stage_);
        return stage_;
    }
    if (plan_.rehearsalEveryBlocks != 0 && plan_.blockUpdates != 0)
    {
        std::uint64_t const block = offset / plan_.blockUpdates;
        if ((block + 1) % plan_.rehearsalEveryBlocks == 0)
            return static_cast<std::size_t>((block / plan_.rehearsalEveryBlocks) % stage_);
    }
    return stage_;
}

CurriculumDecision CurriculumEngine::RecordUpdate(std::uint64_t update)
{
    if (update < lastUpdate_)
        throw std::invalid_argument("PPOKit curriculum: update counter moved backwards");
    lastUpdate_ = update;
    if (!completed_ && Criterion().source == PromotionSource::Updates
        && update - stageStartUpdate_ >= Criterion().updates && plan_.stages[stage_].autoAdvance)
    {
        std::string const reason = "Promoted after the configured budget of "
            + std::to_string(Criterion().updates) + " updates.";
        return Promote(reason);
    }
    SelectActiveStage(update);
    if (!completed_ && Criterion().source == PromotionSource::Updates)
    {
        lastReason_ = "Maintained: " + std::to_string(update - stageStartUpdate_) + "/"
            + std::to_string(Criterion().updates) + " stage updates completed.";
    }
    return {false, completed_, lastReason_};
}

CurriculumDecision CurriculumEngine::RecordEvaluation(std::string const& suite,
    std::vector<std::pair<std::string, double>> const& metrics, bool passed)
{
    if (completed_ || Criterion().source != PromotionSource::Evaluation)
        return {false, completed_, lastReason_};
    if (!Criterion().suite.empty() && Criterion().suite != suite)
    {
        lastReason_ = "Maintained: evaluation '" + suite + "' is not the criterion suite '" + Criterion().suite + "'.";
        return {false, false, lastReason_};
    }
    double const value = MetricValue(metrics, Criterion().metric, passed);
    std::ostringstream evaluation;
    evaluation.imbue(std::locale::classic());
    evaluation << suite << ": " << (Criterion().metric.empty() ? "passed" : Criterion().metric)
               << "=" << value << ", required=" << Criterion().threshold;
    lastEvaluation_ = evaluation.str();
    if (value >= Criterion().threshold && plan_.stages[stage_].autoAdvance)
        return Promote("Promoted by independent evaluation: " + lastEvaluation_ + ".");
    lastReason_ = "Maintained after independent evaluation: " + lastEvaluation_ + ".";
    return {false, false, lastReason_};
}

void CurriculumEngine::Restore(std::size_t stage, std::size_t episodes, std::size_t successes,
    std::uint64_t stageStartUpdate, std::uint64_t lastUpdate, bool completed, std::uint64_t skippedUpdates)
{
    if (stage >= plan_.stages.size()) throw std::invalid_argument("PPOKit curriculum: saved stage is out of range");
    if (stageStartUpdate > lastUpdate) throw std::invalid_argument("PPOKit curriculum: stage starts after last update");
    if (skippedUpdates > lastUpdate)
        throw std::invalid_argument("PPOKit curriculum: more updates skipped than trained");
    if (completed && stage + 1 != plan_.stages.size())
        throw std::invalid_argument("PPOKit curriculum: only the final stage can be completed");
    PromotionCriterion const& criterion = plan_.stages[stage].promotion;
    if ((completed || criterion.source != PromotionSource::Episode) && (episodes != 0 || successes != 0))
        throw std::invalid_argument("PPOKit curriculum: saved stage cannot have an episode window");
    if (criterion.source == PromotionSource::Episode && episodes >= criterion.window)
        throw std::invalid_argument("PPOKit curriculum: saved episode window already reached its decision boundary");
    // It checks its own numbers: before any change.
    window_.Restore(episodes, successes);
    stage_ = stage;
    stageStartUpdate_ = stageStartUpdate;
    lastUpdate_ = lastUpdate;
    skippedUpdates_ = skippedUpdates;
    completed_ = completed;
    SelectActiveStage(lastUpdate_);
}

bool CurriculumEngine::LegacyActiveStage(std::string const& saved) const
{
    // What PPOStudio 0.4.0 and earlier published, and only that, resumes on the active stage the
    // rule gives now; any other mismatch is still refused.
    if (completed_)
    {
        // A completion decided by an update budget or an episode: the next RecordUpdate went on
        // with the rehearsal schedule (an evaluation left the final stage, which the rule keeps).
        return plan_.stages[stage_].promotion.source != PromotionSource::Evaluation
            && saved == plan_.stages[ScheduledStage(lastUpdate_)].name;
    }
    // A promotion by evaluation: its state was published at once, with the new stage active.
    // A promotion by update budget selected the schedule before any publication, and one by
    // episode was published only after the next update had selected it.
    return stage_ != 0 && plan_.stages[stage_ - 1].promotion.source == PromotionSource::Evaluation
        && stageStartUpdate_ == lastUpdate_ && saved == StageName();
}

std::optional<std::size_t> CurriculumEngine::StageIndex(std::string const& name) const
{
    for (std::size_t index = 0; index < plan_.stages.size(); ++index)
        if (plan_.stages[index].name == name) return index;
    return std::nullopt;
}

std::uint64_t CurriculumEngine::Fingerprint() const
{
    std::uint64_t hash = 1469598103934665603ULL;
    auto field = [&hash](std::string const& value) {
        hash = HashText(hash, std::to_string(value.size()));
        hash = HashText(hash, ":");
        hash = HashText(hash, value);
    };
    field(plan_.id);
    field(std::to_string(plan_.rehearsalEveryBlocks));
    field(std::to_string(plan_.blockUpdates));
    field(std::to_string(plan_.primaryUpdates));
    field(std::to_string(plan_.priorUpdates));
    // Only a non-default clock enters the fingerprint: the states saved before it still resume.
    if (plan_.rehearsalClock == RehearsalClock::Run) field("rehearsal_clock=run");
    for (OrchestrationStage const& stage : plan_.stages)
    {
        field(stage.name);
        field(stage.payload);
        field(SourceName(stage.promotion.source));
        field(stage.promotion.metric);
        field(stage.promotion.suite);
        field(std::to_string(stage.promotion.window));
        field(ExactDouble(stage.promotion.threshold));
        field(std::to_string(stage.promotion.updates));
        field(stage.autoAdvance ? "1" : "0");
        field(ExactDouble(stage.maximumSeconds));
        for (std::uint32_t const weight : stage.rehearsalWeights)
            field(std::to_string(weight));
    }
    return hash;
}

std::string CurriculumEngine::StateJson() const
{
    Json state{{"schema", "ppokit.curriculum-state/2"}, {"plan", Fingerprint()},
        {"stage", StageName()}, {"active_stage", ActiveStageName()}, {"stage_start_update", stageStartUpdate_},
        {"last_update", lastUpdate_}, {"episodes", WindowEpisodes()}, {"successes", WindowSuccesses()},
        {"completed", completed_}, {"reason", lastReason_}, {"evaluation", lastEvaluation_}};
    // Only the Run clock reads the skipped updates: a Stage clock state stays as it always was.
    if (plan_.rehearsalClock == RehearsalClock::Run) state["skipped_updates"] = skippedUpdates_;
    return state.dump();
}

void CurriculumEngine::RestoreJson(std::string const& text)
{
    Json const state = Json::parse(text);
    if (!state.is_object() || state.value("schema", std::string()) != "ppokit.curriculum-state/2")
        throw std::invalid_argument("PPOKit curriculum: not a curriculum state v2");
    if (SavedCount<std::uint64_t>(state, "plan") != Fingerprint())
        throw std::invalid_argument("PPOKit curriculum: saved state belongs to another curriculum plan");
    auto const stage = StageIndex(state.at("stage").get<std::string>());
    if (!stage) throw std::invalid_argument("PPOKit curriculum: saved stage is absent from the plan");
    // Everything is read and checked on a copy: a refused state leaves the running engine as it was.
    CurriculumEngine restored(*this);
    restored.Restore(*stage, SavedCount<std::size_t>(state, "episodes"), SavedCount<std::size_t>(state, "successes"),
        SavedCount<std::uint64_t>(state, "stage_start_update"), SavedCount<std::uint64_t>(state, "last_update"),
        state.at("completed").get<bool>(), state.contains("skipped_updates") ? SavedCount<std::uint64_t>(state, "skipped_updates") : 0);
    std::string const savedActive = state.at("active_stage").get<std::string>();
    if (savedActive != restored.ActiveStageName() && !restored.LegacyActiveStage(savedActive))
        throw std::invalid_argument("PPOKit curriculum: saved active rehearsal stage is inconsistent");
    restored.lastReason_ = state.value("reason", std::string{});
    restored.lastEvaluation_ = state.value("evaluation", std::string{});
    *this = std::move(restored);
}

std::string CurriculumEngine::StatusJson() const
{
    PromotionCriterion const& criterion = Criterion();
    Json criteria{{"source", SourceName(criterion.source)}, {"threshold", criterion.threshold},
        {"window", criterion.window}, {"updates", criterion.updates}, {"suite", criterion.suite},
        {"metric", criterion.metric}, {"auto_advance", plan_.stages[stage_].autoAdvance},
        {"max_seconds", plan_.stages[stage_].maximumSeconds}};
    Json const status{{"schema", "ppokit.curriculum-status/1"}, {"plan", plan_.id}, {"stage", StageName()},
        {"active_stage", ActiveStageName()}, {"index", stage_}, {"count", plan_.stages.size()},
        {"completed", completed_}, {"window", {{"episodes", WindowEpisodes()}, {"successes", WindowSuccesses()}}},
        {"updates", {{"stage_start", stageStartUpdate_}, {"last", lastUpdate_}}}, {"criterion", criteria},
        {"last_evaluation", lastEvaluation_}, {"reason", lastReason_}};
    return status.dump(2) + '\n';
}

OrchestrationPlan ParseCurriculumDraft(Json const& document)
{
    if (!document.is_object() || document.value("schema", "") != "ppokit.curriculum/1")
        throw std::invalid_argument("Expected a ppokit.curriculum/1 document");
    auto plan = ReadCommonPlan(document, "curriculum", ErrorReporter("curriculum"));
    ValidatePlan(plan);
    return plan;
}

OrchestrationPlan LoadOrchestrationPlan(std::filesystem::path const& path)
{
    std::error_code error;
    if (!std::filesystem::is_regular_file(path, error))
        throw std::runtime_error("PPOKit curriculum: cannot open '" + path.string() + "'");
    Json const root = schema::detail::ParseRootObject(schema::detail::ReadTextFile(path), ErrorReporter(path.string()));
    ErrorReporter const errors(path.string());
    OrchestrationPlan plan;
    if (ReadText(root, "schema", {}, "", errors) == "ppokit.curriculum/1")
        plan = ReadCommonPlan(root, path.stem().string(), errors);
    else if (root.contains("gates"))
        plan = ReadGates(root, errors);
    else if (root.contains("stages") && root.contains("totalUpdates"))
        plan = ReadQuotas(root, errors);
    else
        throw std::invalid_argument("PPOKit curriculum: unsupported configuration '" + path.string() + "'");
    ValidatePlan(plan);
    return plan;
}

} // namespace ppokit::runtime
