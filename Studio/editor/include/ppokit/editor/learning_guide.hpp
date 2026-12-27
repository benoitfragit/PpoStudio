// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file include/ppokit/editor/learning_guide.hpp
 * @brief "How it learns" and "Where the time goes": the texts the studio shows to explain PPO
 *        and MAPPO with the numbers of the project, and the time shares of a run.
 * @details No GUI. The Overview draws the steps of one PPO update as boxes (collect, advantages,
 * policy update, critic update, repeat), each with a caption and an explanation in plain words
 * that quotes the project's own settings; a team (MAPPO) project adds a small diagram of the
 * shared actor and the centralized critic. The run dashboard splits the wall-clock time of the
 * updates (the "timing" block of the journal) into parts and says, in one sentence, what would
 * make the training faster.
 *
 * @code
 * LearningNumbers const numbers = NumbersOf(document.Values());
 * for (GuideBox const& box : LearningPipeline(numbers, IsTeamProject(task.maximumAgents, task.critic.has_value(), nullptr)))
 * {
 *     // box.title, box.caption in the box; box.explanation on hover.
 * }
 * if (std::optional<TimeShares> const last = TimeSharesOf(log.updates.back()))
 * {
 *     std::string const hint = SpeedHint(*last);
 * }
 * @endcode
 */
#pragma once

#include "ppokit/core/ppo_parameters.hpp"
#include "ppokit/editor/algorithm_catalog.hpp"
#include "ppokit/editor/ppo_help.hpp"
#include "ppokit/editor/run_series.hpp"
#include "ppokit/runtime/run_log.hpp"

#include <nlohmann/json.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace ppokit::editor {

/** @brief The settings the guide quotes; a value the source does not give is absent. */
struct LearningNumbers final
{
    /** @brief Environment steps collected per update, all environments together. */
    std::optional<std::size_t> rolloutSteps;
    /** @brief Environments that share the rollout. */
    std::optional<std::size_t> environments;
    /** @brief Passes over the rollout per update. */
    std::optional<std::size_t> epochs;
    /** @brief Samples per optimizer step. */
    std::optional<std::size_t> minibatch;
    std::optional<double> clip;
    std::optional<double> gamma;
    std::optional<double> lambda;
    /** @brief KL budget of a minibatch; 0 when the guard is off. */
    std::optional<double> targetKl;
};

/** @brief The numbers of a training.json, as the Training view holds them. */
LearningNumbers NumbersOf(core::PpoParameterValues const& values);

/**
 * @brief The numbers a run journal recorded in its start event (gamma, lambda, clip, epochs,
 *        minibatch, target_kl); the journal does not record the rollout nor the environments.
 */
LearningNumbers NumbersOf(runtime::RunLog const& log);

/** @brief One box of a diagram: its name, a short caption under it, and what it does. */
struct GuideBox final
{
    /** @brief Name in the box ("Collect experience"). */
    std::string title;
    /** @brief One short line under the name, with a number of the project when there is one ("2048 steps"). */
    std::string caption;
    /** @brief A few sentences in plain words, shown on hover. */
    std::string explanation;
};

/**
 * @brief Whether a project trains a team with MAPPO: several agents, a critic input in the
 *        task, and (when the network graph is known) a "team_critic" section.
 * @param maximumAgents Largest number of agents of a step (task.json agents.max).
 * @param criticInput True when the task declares a "critic" input (the team state).
 * @param teamCritic The "team_critic" section of network.json (null when absent), or null
 *        when the network is not a graph the studio reads (a compiled network).
 */
bool IsTeamProject(std::size_t maximumAgents, bool criticInput, nlohmann::ordered_json const* teamCritic);

/**
 * @brief The steps of one PPO update, in order: collect experience, compute advantages
 *        (GAE), update the policy (clipped), update the critic, repeat.
 * @param numbers Settings quoted in captions and explanations; an absent value is not quoted.
 * @param team True words the steps for a team: every teammate's steps feed the same policy.
 * @return Five boxes.
 */
std::vector<GuideBox> LearningPipeline(LearningNumbers const& numbers, bool team);

/**
 * @brief The steps of one update of an algorithm with a replay memory, DQN or SAC, in order: collect experience,
 *        remember it, update the networks that judge, then the policy (SAC), repeat. For imitation: the teacher shows,
 *        the agent answers, the difference is corrected, the copy is checked.
 * @param algorithm An entry of AlgorithmCatalog.
 * @param values Its settings, in the order of its `specs`.
 */
std::vector<GuideBox> ReplayPipeline(AlgorithmEntry const& algorithm, std::vector<double> const& values);

/** @brief One update of such an algorithm in one sentence, with the project's numbers. */
std::string ReplaySentence(AlgorithmEntry const& algorithm, std::vector<double> const& values);

/**
 * @brief One sentence that sums an update up with the project's numbers ("Each update collects
 *        2048 steps, then makes 4 passes over them in minibatches of 64: 128 optimizer steps.").
 * @details The count rounds up: the last minibatch of a pass is trained on even when partial.
 * @param numbers Rollout, epochs and minibatch of the project.
 * @param team True for a team (MAPPO): the rows of an update are one per teammate that acted,
 *        which the settings do not give, so the sentence leaves the count of optimizer steps out.
 * @return Empty when the rollout, the epochs or the minibatch is unknown.
 */
std::string UpdateSentence(LearningNumbers const& numbers, bool team = false);

/**
 * @brief The boxes of the team diagram, in drawing order: the agents, the shared actor, the
 *        team state, the centralized critic.
 * @param agents Largest number of agents of a step.
 */
std::vector<GuideBox> TeamDiagram(std::size_t agents);

/** @brief What MAPPO changes, in a few sentences: one shared policy, one centralized critic, only the policy at play time. */
std::string TeamSummary(std::size_t agents);

/** @brief A part of the wall-clock time of an update. */
enum class TimePart : std::uint8_t
{
    /** @brief The policy choosing actions during collection. */
    Decide,
    /** @brief The environments stepping. */
    Environment,
    /** @brief Recording the steps (a team learner also optimizes there). */
    Record,
    /** @brief The rest of the collection: curriculum, observers, viewer. */
    OtherCollection,
    /** @brief The optimization of the update. */
    Update,
};

/** @brief Number of TimePart values. */
inline constexpr std::size_t TimePartCount = 5;

/** @brief Every part, in drawing order. */
inline constexpr std::array<TimePart, TimePartCount> TimeParts{TimePart::Decide, TimePart::Environment,
    TimePart::Record, TimePart::OtherCollection, TimePart::Update};

/** @brief Name of a part for a reader ("Environment"). */
char const* TimePartLabel(TimePart part) noexcept;

/**
 * @brief Journal name of a part ("environment_seconds"); the rest of the collection is not
 *        journaled on its own and gives the collection time it is taken from.
 */
char const* TimePartMetric(TimePart part) noexcept;

/**
 * @brief The help of a part of the time, for a tooltip or a table.
 * @param part A part of the time of an update.
 * @return The help entry of its journal metric; for the rest of the collection, which has
 *         no metric, an entry of its own. Null only when the help has no entry for the metric.
 */
HelpEntry const* TimePartHelp(TimePart part) noexcept;

/** @brief Seconds of each part of one update, or of a run. */
struct TimeShares final
{
    /** @brief Seconds per part, indexed as TimeParts. */
    std::array<double, TimePartCount> seconds{};

    /** @brief Seconds of one part. */
    double Seconds(TimePart part) const noexcept { return seconds[static_cast<std::size_t>(part)]; }
    /** @brief Sum of the parts. */
    double Total() const noexcept;
    /** @brief Share of one part, from 0 to 1 (0 when the total is 0). */
    double Share(TimePart part) const noexcept;
    /** @brief The part with the largest share. */
    TimePart Largest() const noexcept;
};

/**
 * @brief The time of one update, from its "timing" block.
 * @return Nothing when the update has no timing, or a total that is not positive and finite.
 */
std::optional<TimeShares> TimeSharesOf(runtime::UpdateRecord const& update);

/**
 * @brief The time of the whole run: the seconds of every update that has a timing, summed.
 * @return Nothing when no update has one.
 */
std::optional<TimeShares> RunTimeShares(runtime::RunLog const& log);

/** @brief Environment steps per second, update by update (the updates without timing are left out). */
Series StepsPerSecondSeries(runtime::RunLog const& log);

/** @brief A share as a whole percentage ("62 %"). */
std::string ShareText(double share);

/** @brief Which learner a journal comes from, for the advice that differs between them. */
enum class LearnerKind
{
    /** @brief Not known: the advice covers both. */
    Unknown,
    SingleAgent,
    /** @brief A team (MAPPO) learner, which optimizes while it records the last step. */
    Team,
    /** @brief DQN or SAC: an update makes a chosen number of gradient steps on a replay memory. */
    Replay,
    /** @brief Imitation: it learns from files and steps no environment. */
    Copy,
};

/**
 * @brief The learner of a journal: a team update journals its learnable rows ("learnable_rows"), one with a replay
 *        memory its mean action value ("action_value_mean").
 */
LearnerKind LearnerOf(runtime::RunLog const& log);

/**
 * @brief What would make the training faster, in one or two sentences, from where the time goes:
 *        the environments (more collection threads and environments), the update (fewer epochs,
 *        larger minibatches), the decisions, the record or the rest of the collection; or that
 *        no part dominates.
 * @param learner The learner of the run: the advice on the record differs between a team and a single agent.
 */
std::string SpeedHint(TimeShares const& shares, LearnerKind learner = LearnerKind::Unknown);

} // namespace ppokit::editor
