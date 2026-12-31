// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief "Is my run going well?": a few health cards read from a run journal.
 * @details Each card is one quantity of the latest updates (episode return, explained
 * variance, policy change, clipping, skipped actor steps), its trend over the last ten
 * updates and a verdict in plain words. The thresholds are rules of thumb that say where
 * to look, not proofs: only an evaluation on independent seeds says a policy learned.
 * A last card, "Numerical stability", appears only when the run diverges: a PPO statistic
 * that is not finite at the latest update, or a value loss that grew a thousandfold.
 * No GUI: the studio draws the cards, the tests check the verdicts.
 */
#pragma once

#include "ppokit/runtime/run_log.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace ppokit::editor {

/** @brief Verdict of a card. */
enum class Health : std::uint8_t
{
    Good,
    Watch,
    Problem,
    /** @brief Too few updates or inconclusive evidence. */
    Unknown,
};

/** @brief Direction of a quantity over the last ten updates. */
enum class Trend : std::uint8_t
{
    Up,
    Flat,
    Down,
    Unknown,
};

struct HealthCard final
{
    /** @brief Short title, e.g. "Return per episode". */
    std::string title;
    /** @brief Latest value, formatted for display. */
    std::string value;
    Trend trend = Trend::Unknown;
    Health health = Health::Unknown;
    /** @brief What it means, in one sentence. */
    std::string message;
    /** @brief Journal metric behind the card (help entry), empty for the episode return. */
    std::string metric;
    /** @brief The journal has not reached the minimum update count for this comparison. */
    bool tooEarly = false;
    /**
     * @brief On the episode return: the curriculum stage the last update trained in, or the one being learned
     *        when rehearsals of former stages interrupt it; empty for a run without curriculum, which no
     *        sentence then mentions.
     */
    std::string stage;
    /** @brief On the episode return: it moved, but no more than it does from update to update (trend is then Flat). */
    bool withinNoise = false;
};

/** @brief Updates averaged for the latest value, and distance of the trend comparison. */
inline constexpr std::size_t HealthWindow = 5;
inline constexpr std::size_t TrendDistance = 10;

/**
 * @brief The cards of a run, in display order; quantities the run does not journal have no
 *        card, and the stability card is there only for a run that diverges.
 * @details The return rises or falls only when it moves by more than the noise of the update means. With
 * rehearsals it is the return of the stage being learned: the updates of the others are left out.
 */
std::vector<HealthCard> RunHealth(runtime::RunLog const& log);

/** @brief Falling return and negative recent mean explained variance on aligned windows.
 *  @param log The journal used to compute cards.
 *  @param cards The unmodified result of RunHealth(log).
 */
bool HasComparableCriticDrop(runtime::RunLog const& log, std::vector<HealthCard> const& cards);

/** @brief "45 s", "12 min", "3 h 05", "2 d 4 h". */
std::string FormatDuration(double seconds);

/** @brief The worst verdict of `cards` (Good for none). */
Health OverallHealth(std::vector<HealthCard> const& cards) noexcept;

/** @brief The whole run in one line: how it goes, and what the cards say about it. */
struct RunSummary final
{
    Health health = Health::Unknown;
    /** @brief "Going well.", "Stable.", "No clear trend yet.", "Worth a look: policy change.", "Needs attention: critic fit.", "Too early to say." */
    std::string headline;
    /** @brief One or two sentences: what holds, or what to look at first. */
    std::string sentence;
};

/**
 * @brief Sums the cards of a run up in one line.
 * @param cards The cards of RunHealth.
 * @return Green when every card is, "Going well." only while the return rises; amber with the titles of the
 *         cards to look at otherwise; no color while the return has no trend: "too early", "inconclusive", or it
 *         only varies from update to update.
 */
RunSummary SummariseRun(std::vector<HealthCard> const& cards);

/**
 * @brief The test a training ended short of, and how far: "'pong_validation' at 40 % of 95 %".
 * @details Reads the campaigns played on the last update of the journal: a training ends on
 * one for each suite it runs, so an older campaign belongs to another run or to a suite since
 * taken off the training. A campaign falls short when a condition does not hold, or the
 * further conditions of its goal; the first such condition is quoted, with its metric when
 * the suite has several ("... (stopped.rate)"). A rate reads as a percentage, a limit not to
 * exceed as "at 30 %, over the limit of 10 %". Numbers are written whole when they are
 * ("95 %"), never with an exponent, and a value short of its threshold never reads as
 * reaching it ("94.96 % of 95 %", not "95 % of 95 %").
 * @param log The journal of the run.
 * @param suite The suite the training had to pass (train --until-passed): only its campaign
 *        is read. Empty for every suite of that last evaluation, in their order.
 * @return Empty when those campaigns passed, or when the last update was not evaluated.
 */
std::string GoalShortfall(runtime::RunLog const& log, std::string const& suite = {});

/** @brief Where a run stands on its goal, for the figures of its page: one condition of its last test. */
struct GoalStanding final
{
    /** @brief The metric in plain words, those of Evaluation for one that is built in: "Termination rate". */
    std::string name;
    /** @brief Its value, and what it has to be: "56 %" and "goal 95 %", or "goal at most 10 %". */
    std::string value;
    std::string target;
    /** @brief Every condition of the test held. */
    bool reached = false;
    /** @brief The suite of the test, and the update it was played on. */
    std::string suite;
    std::uint64_t update = 0;
};

/**
 * @brief The standing of the last test: the first condition that does not hold, else the first one.
 * @param suite The suite whose test is read, once it has one; empty for those of the last update tested.
 * @return Nothing before the first test, or when no test has a condition.
 */
std::optional<GoalStanding> StandingOnGoal(runtime::RunLog const& log, std::string const& suite = {});

/** @brief What a training is for: what ends it once it is reached. */
struct RunGoal final
{
    /** @brief The suite it stops at when it passes (train --until-passed); empty, or never tested, every suite counts. */
    std::string suite;
    /** @brief The last stage of its curriculum is passed: training longer trains nothing more. */
    bool curriculumCompleted = false;
};

/**
 * @brief Sums up a run that no longer trains: SummariseRun, except that the goal comes first: a run that
 *        ended short of its tests says "Goal not reached.", one that passed them says "Goal reached.".
 * @details What the checks found follows the goal in the sentence ("... Worth a look: critic
 * fit."); a run whose checks are green says what to do: train longer while the return was
 * rising, else read the reasons the Learning assistant gives when it gives some, and check
 * the rewards when it gives none (the assistant then only sends back to the evaluations),
 * or train longer when the return varies too much to tell. When the assistant cannot judge the
 * last updates, its reason is given (WhyNotJudged).
 * @param cards The cards of RunHealth.
 * @param log The journal the cards were read from.
 * @param assistantHasLeads Whether LearningAssistant found something for this journal.
 * @param goal What the run was for. With its curriculum completed, the advice is to change it. In a stage of a
 *        curriculum that has others, only the suite the run stops at is its goal.
 */
RunSummary SummariseEndedRun(std::vector<HealthCard> const& cards, runtime::RunLog const& log, bool assistantHasLeads,
    RunGoal const& goal = {});

/** @brief One statistic behind a learning question: its latest value and what it means. */
struct LearningFigure final
{
    /** @brief Journal metric ("approx_kl"): the key of its curve and of its help entry. */
    std::string metric;
    /** @brief The value with its meaning: "0.009 · within target 0.02". */
    std::string text;
    /** @brief A level the curve is compared with (the target KL, zero for the critic), if any. */
    std::optional<double> reference;
    /** @brief Name of that level on the curve ("target KL"). */
    std::string referenceLabel;
};

/** @brief One question a training statistic answers, with its verdict. */
struct LearningQuestion final
{
    /** @brief "Is the policy changing at a safe pace?" */
    std::string question;
    /** @brief The technical name of what answers it: "approximate KL, clip fraction". */
    std::string technical;
    Health health = Health::Unknown;
    /** @brief The answer first: "Within target.", "Too large: lower the learning rate." */
    std::string verdict;
    /** @brief PPO parameter the verdict says to change ("actor_learning_rate"); empty when there is none. */
    std::string setting;
    /** @brief The statistics of the journal behind the answer, in display order. */
    std::vector<LearningFigure> figures;
    /** @brief The journal has not reached the minimum update count for this comparison. */
    bool tooEarly = false;
};

/**
 * @brief The questions the PPO statistics of a run answer, at most three: the pace of the
 *        policy (approximate KL, clip fraction), exploration (entropy) and the critic
 *        (explained variance, value loss). For SAC: exploration (temperature, entropy) and the critics (their
 *        loss, their action values against what the rewards can add up to); no verdict of PPO.
 * @details Same rules of thumb as the cards: values are means over the last HealthWindow
 * updates, trends compare with TrendDistance updates earlier.
 * @param log A run journal.
 * @return The questions whose statistics the run journals, in display order.
 */
std::vector<LearningQuestion> LearningQuestions(runtime::RunLog const& log);

} // namespace ppokit::editor
