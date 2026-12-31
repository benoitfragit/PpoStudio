// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Run journal (metrics.jsonl): what a training run reports, update after update.
 * @details One JSON object per line (`ppokit.run/1`), appended and flushed as soon as it
 * is known, so that a crash loses nothing and the studio can follow a run while it
 * trains. Three events:
 *
 * - `start`: task name, reward channels (name, label, weight) and hyper-parameters;
 * - `update`: update number, elapsed time, steps and episodes, PPO statistics and the
 *   per-channel reward summary of the window (RewardLedger);
 * - `weights`: a change of reward weights and the update from which it applies;
 * - `probes`: what the probes measured on the blocks of a network during an update
 *   (ppokit/graph/probes.hpp), when they are on;
 * - `evaluation`: a campaign of an evaluation suite (eval/) run during training: its
 *   metrics, its gates, whether it passed and whether its policy became the BEST.
 *
 * The reader ignores an incomplete last line (the run is writing it) and reports any
 * other malformed line with its number.
 */
#pragma once

#include "ppokit/core/ppo_settings.hpp"
#include "ppokit/runtime/probe_record.hpp"
#include "ppokit/runtime/reward_ledger.hpp"
#include "ppokit/runtime/team_ppo_settings.hpp"
#include "ppokit/schema/train_schema.hpp"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ppokit::runtime {

struct TeamReport; // team_diagnostics.hpp

/** @brief Named value of a PPO statistic or a hyper-parameter, in stable order. */
using NamedValues = std::vector<std::pair<std::string, double>>;

/** @brief The value called `name`, or nothing when there is none. */
std::optional<double> ValueOf(NamedValues const& values, std::string_view name);

/** @brief A reward channel as the journal records it. */
struct RunChannel final
{
    std::string name;
    std::string label;
    double weight = 1.0;
};

/** @brief The `start` event. */
struct RunHeader final
{
    std::string task;
    std::vector<RunChannel> channels;
    NamedValues settings;
};

/** @brief One `update` event. */
struct UpdateRecord final
{
    std::uint64_t update = 0;
    double elapsedSeconds = 0.0;
    NamedValues ppo;
    RewardSummary rewards;
    /**
     * @brief Wall-clock measures of the update ("timing": decide, environment, record,
     *        collection and update seconds, environment steps per second). Like elapsed_s they
     *        depend on the machine: a journal compared between runs leaves them out.
     */
    NamedValues timing;
    /** @brief Curriculum stage the update trained in ("stage"; empty without curriculum). */
    std::string stage;
    /** Optional shared-actor sample, only in measured updates. */
    std::shared_ptr<TeamReport const> team{};
    /**
     * @brief What happened to the computers that share the training since the last update ("computers"; usually nothing):
     *        sentences for the user. The environments then started new episodes.
     */
    std::vector<std::string> computers{};
};

/** @brief One `weights` event: the new weights apply from update `fromUpdate`. */
struct WeightChange final
{
    std::uint64_t fromUpdate = 0;
    std::vector<double> previous;
    std::vector<double> weights;
};

/** @brief A gate of an `evaluation` event. */
struct EvaluationGate final
{
    std::string metric;
    /** @brief ">=" or "<=". */
    std::string comparison;
    double threshold = 0.0;
    double value = 0.0;
    bool passed = false;
};

/** @brief One `evaluation` event: a campaign of a suite on the policy of update `update`. */
struct EvaluationRecord final
{
    std::uint64_t update = 0;
    std::string suite;
    std::size_t episodes = 0;
    bool passed = false;
    /** @brief The policy became the suite's BEST. */
    bool promoted = false;
    /** @brief Passed, and the suite's goal holds (the training may end). */
    bool goalReached = false;
    /** @brief Built-in metrics then the aggregates of the episode metrics (stopped.rate...). */
    NamedValues metrics;
    std::vector<EvaluationGate> gates;
    /** @brief The suite's goal conditions; empty without a goal. */
    std::vector<EvaluationGate> goal;
};

/** @brief A whole journal, as read back. */
struct RunLog final
{
    RunHeader header;
    std::vector<UpdateRecord> updates;
    std::vector<WeightChange> weightChanges;
    std::vector<ProbeRecord> probes;
    std::vector<EvaluationRecord> evaluations;
};

/** @brief Stable names of the single-agent PPO statistics (policy_loss, approx_kl...). */
NamedValues PpoMetrics(core::UpdateStatistics const& statistics);
/** @brief Stable names of the hosted MAPPO statistics, the same names plus the team ones. */
NamedValues PpoMetrics(TeamUpdateStatistics const& statistics);
/** @brief Names of the DQN statistics: PPO's where they mean the same, and those of its own. */
NamedValues DqnMetrics(core::UpdateStatistics const& statistics);
/**
 * @brief Names of the SAC statistics: those of DQN where they mean the same, and those of its own.
 * @details The losses are 0 for an update that only filled the replay memory.
 */
NamedValues SacMetrics(core::UpdateStatistics const& statistics);
/**
 * @brief Names of the statistics of the learning by imitation.
 * @details `agreement` is measured on the episodes kept aside: 1 when the copy always does what the teacher did, 0 when
 * it does no better than the average command of the teacher.
 */
NamedValues ImitationMetrics(core::UpdateStatistics const& statistics);
/** @brief The statistics of the algorithm the plan names, for one agent. */
NamedValues UpdateMetrics(schema::TrainingPlan const& plan, core::UpdateStatistics const& statistics);
/** @brief A team update's optimizer diagnostics, under the names a single agent's update uses. */
NamedValues OptimizerMetrics(double actorGradientNorm, double criticGradientNorm, double actorLearningRate,
    double criticLearningRate);
/** @brief The PPO hyper-parameters as journal settings (gamma, lambda, clip...). */
NamedValues PpoSettingsValues(core::PpoSettings const& settings);
NamedValues PpoSettingsValues(TeamPpoSettings const& settings);
/** @brief The parameters of the algorithm the plan names, for one agent. */
NamedValues SettingsValues(schema::TrainingPlan const& plan);

/** @brief A journal set aside by a resume that could not continue it. */
struct KeptJournal final
{
    /** @brief Where it is now, complete: `<name>.kept-<n><extension>`, a name that was free. */
    std::filesystem::path file;
    /** @brief Why it is not continued. */
    std::string reason;
};

/**
 * @brief Appends events to a journal file.
 * @details Each event opens the file, appends its line and closes it: the line is on disk
 * when the call returns, and the file is never held open between updates.
 */
class RunLogWriter final
{
public:
    /**
     * @brief Creates (or truncates) the journal and writes the `start` event.
     * @throws std::runtime_error when the file cannot be written.
     */
    RunLogWriter(std::filesystem::path path, RunHeader const& header);

    /**
     * @brief Continues the journal of a run resumed from update `resumedUpdates`.
     * @details When the file holds a journal of the same task and channels, its history up
     * to that update is kept (events after it described a future the checkpoint never
     * reached) and a `weights` event is added if the weights differ; otherwise a new
     * journal starts and the former one is kept beside it (Kept). The kept header then says
     * how many environments the resumed run steps (setting "environments", absent for one); its other settings stay those of the
     * run that started the journal. When events are dropped or that number changes, the
     * kept history is rewritten atomically before appending. The training time of the kept
     * history is added to the elapsed time of every new update, so the journal holds the
     * total training time of the run.
     * @param path Journal file.
     * @param header Header of the resumed run.
     * @param resumedUpdates Update of the checkpoint the run resumes from.
     * @param ledger Optional newly started ledger. Its cumulative channels continue from
     * the exact saved update, or are unknown if that update's journal entry is unavailable.
     */
    static RunLogWriter Resume(std::filesystem::path path, RunHeader const& header, std::uint64_t resumedUpdates,
        RewardLedger* ledger = nullptr);

    /** @brief Appends an update; `record.elapsedSeconds` counts from the start of this session. */
    void WriteUpdate(UpdateRecord const& record);
    void WriteWeights(WeightChange const& change);
    void WriteProbes(ProbeRecord const& record);
    void WriteEvaluation(EvaluationRecord const& record);

    std::filesystem::path const& Path() const noexcept { return path_; }
    /** @brief The former journal that Resume could not continue, if there was one. */
    std::optional<KeptJournal> const& Kept() const noexcept { return kept_; }

private:
    /** @brief Appends to a journal already holding a start event. */
    RunLogWriter(std::filesystem::path path, std::vector<std::string> channelNames);
    void WriteLine(std::string const& line);

    std::filesystem::path path_;
    /** @brief Channel names of the header, keys of the reward summaries. */
    std::vector<std::string> channelNames_;
    /** @brief Training time of the history a resumed journal keeps, added to new updates. */
    double elapsedOffset_ = 0.0;
    std::optional<KeptJournal> kept_;
};

/**
 * @brief Parses a journal.
 * @throws schema::SchemaError naming the line of a malformed event (except an incomplete
 *         last line, which is ignored).
 */
RunLog ParseRunLog(std::string_view text, std::string_view sourceName);

/** @brief Reads and parses a journal file. */
RunLog LoadRunLog(std::filesystem::path const& path);

/** @brief The reward weights in force after update `update` of a journal: those of its start, then each change. */
std::vector<double> WeightsAfter(RunLog const& log, std::uint64_t update);

} // namespace ppokit::runtime
