// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Health cards of a run journal: latest values, trends and plain-word verdicts.
 */
#include "ppokit/editor/run_health.hpp"

#include "ppokit/editor/evaluation_document.hpp"

#include "ppokit/editor/number_text.hpp"
#include "ppokit/editor/run_assistant.hpp"

#include "learned_stage.hpp"
#include "learning_plateau.hpp"
#include "sac_journal.hpp"

#include "ppokit/core/imitation_settings.hpp"
#include "ppokit/editor/imitation_progress.hpp"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <limits>
#include <optional>
#include <string_view>
#include <utility>

namespace ppokit::editor {
namespace {

/** @brief Relative change below which a trend is flat. */
constexpr double FlatShare = 0.05;
/** @brief Threshold for a low share of explained target variance. */
constexpr double LearningCritic = 0.3;
/** @brief Clip fraction above which updates are mostly clipped. */
constexpr double HighClipFraction = 0.3;
/** @brief Approximate KL considered large when the run has no target. */
constexpr double DefaultKlLimit = 0.05;
/** @brief Smallest scale a relative change is measured against, so that two zeros compare as flat. */
constexpr double SmallestTrendScale = 1e-9;
/** @brief Significant digits of a value shown on a card or in a figure. */
constexpr int ShownDigits = 3;
/** @brief A share as a percentage. */
constexpr double Percent = 100.0;
/** @brief What stands for a value that is not finite: "nan" and "inf" never reach the reader. */
constexpr char NotANumber[] = "not a number";
/**
 * @brief Episodes each window of the return must count before a fall is said, three per update
 *        of the window: with one or two episodes per update (Pong), the mean of an update is
 *        noise, not a trend.
 */
constexpr std::size_t MinimumTrendEpisodes = 3 * HealthWindow;
/** @brief Standard errors a fall of the return must exceed to be a fall rather than noise. */
constexpr double SignificantFall = 2.0;
/**
 * @brief The same for a rise.
 * @details A return that only varies then rises by chance less than one time out of ten (one out of two without
 *          this test), however many episodes an update ends. Two standard errors would halve that, but hide two out
 *          of three of the slow rises of a short run: 30 to 70 % of games won in 30 updates of 10 episodes.
 */
constexpr double SignificantRise = 1.5;
/** @brief Share of the actor steps of the recent updates the KL guard may skip before it is worth a look. */
constexpr double MeaningfulSkipShare = 0.1;

/** @brief Values of one quantity per update, in update order (only the updates that have it). */
template<typename Read>
std::vector<double> Collect(runtime::RunLog const& log, Read read)
{
    std::vector<double> values;
    for (runtime::UpdateRecord const& update : log.updates)
    {
        if (std::optional<double> const value = read(update))
        {
            values.push_back(*value);
        }
    }
    return values;
}

/** @brief Mean of `count` values ending `fromEnd` values before the last one. */
std::optional<double> WindowMean(std::vector<double> const& values, std::size_t fromEnd, std::size_t count)
{
    if (values.size() < fromEnd + 1)
    {
        return std::nullopt;
    }
    std::size_t const end = values.size() - fromEnd;
    std::size_t const begin = end > count ? end - count : 0;
    double sum = 0.0;
    for (std::size_t index = begin; index < end; ++index)
    {
        sum += values[index];
    }
    return sum / static_cast<double>(end - begin);
}

Trend CompareMeans(double recent, double earlier)
{
    double const scale = std::max({std::abs(recent), std::abs(earlier), SmallestTrendScale});
    double const change = (recent - earlier) / scale;
    if (change > FlatShare)
    {
        return Trend::Up;
    }
    if (change < -FlatShare)
    {
        return Trend::Down;
    }
    return Trend::Flat;
}

Trend TrendOf(std::vector<double> const& values)
{
    std::optional<double> const recent = WindowMean(values, 0, HealthWindow);
    std::optional<double> const earlier = WindowMean(values, TrendDistance, HealthWindow);
    return recent && earlier ? CompareMeans(*recent, *earlier) : Trend::Unknown;
}

/** @brief A value with three significant digits, the same under every locale; never "nan" nor "inf". */
std::string Format(double value)
{
    return std::isfinite(value) ? GeneralText(value, ShownDigits) : std::string(NotANumber);
}

/** @brief A share as a whole percentage ("12 %"); never "nan" nor "inf". */
std::string WholePercent(double share)
{
    return std::isfinite(share) ? RoundedPercent(share) : std::string(NotANumber);
}

/** @brief "10 updates": the distance of the trend comparison, in words. */
std::string TrendSpan()
{
    return std::to_string(TrendDistance) + " updates";
}

/** @brief The curriculum stage the last update trained in; empty for a run without curriculum. */
std::string TrainedStage(runtime::RunLog const& log)
{
    return log.updates.empty() ? std::string() : log.updates.back().stage;
}

/**
 * @brief Whether the curriculum changed stage within the updates a trend compares (its two
 *        windows and what lies between them). Never true for a run without curriculum.
 */
bool StageChanged(runtime::RunLog const& log)
{
    std::size_t const span = std::min(log.updates.size(), HealthWindow + TrendDistance);
    auto const first = log.updates.end() - static_cast<std::ptrdiff_t>(span);
    return std::any_of(first, log.updates.end(),
        [&first](runtime::UpdateRecord const& update) { return update.stage != first->stage; });
}

/**
 * @brief Why the returns of the two windows of a trend do not compare: the reward weights changed between
 *        them. Empty when they do.
 */
std::string WeightsChanged(runtime::RunLog const& log)
{
    // The windows count the updates that ended episodes, as Returns does.
    std::size_t compared = HealthWindow + TrendDistance;
    auto first = log.updates.rbegin();
    for (auto update = log.updates.rbegin(); update != log.updates.rend() && compared != 0; ++update)
    {
        if (update->rewards.episodes == 0) continue;
        first = update;
        --compared;
    }
    for (auto change = log.weightChanges.rbegin(); change != log.weightChanges.rend(); ++change)
    {
        if (change->fromUpdate > first->update && change->fromUpdate <= log.updates.back().update && change->weights != change->previous)
        {
            return "The reward weights changed at update " + std::to_string(change->fromUpdate)
                + ": the returns before and after do not compare.";
        }
    }
    return {};
}

/** @brief A card for a quantity whose latest value is not finite: always a problem. */
bool RejectNonFinite(HealthCard& card, double value)
{
    if (std::isfinite(value))
    {
        return false;
    }
    card.value = NotANumber;
    card.health = Health::Problem;
    card.message = "The run produced a non-finite value: training has diverged. Restart from the last good "
                   "checkpoint with a lower learning rate.";
    return true;
}

/** @brief Returns per update, for the updates that ended episodes. */
std::vector<double> Returns(runtime::RunLog const& log)
{
    return Collect(log, [](runtime::UpdateRecord const& update) {
        return update.rewards.episodes > 0 ? std::optional<double>(update.rewards.episodeReturnMean) : std::nullopt;
    });
}

/** @brief Episodes ended per update, for the same updates as Returns. */
std::vector<double> EpisodeCounts(runtime::RunLog const& log)
{
    return Collect(log, [](runtime::UpdateRecord const& update) {
        return update.rewards.episodes > 0 ? std::optional<double>(static_cast<double>(update.rewards.episodes))
                                           : std::nullopt;
    });
}

/** @brief Sum of `count` values ending `fromEnd` values before the last one (0 when there are none). */
double WindowSum(std::vector<double> const& values, std::size_t fromEnd, std::size_t count)
{
    std::optional<double> const mean = WindowMean(values, fromEnd, count);
    if (!mean)
    {
        return 0.0;
    }
    std::size_t const end = values.size() - fromEnd;
    return *mean * static_cast<double>(std::min(end, count));
}

/** @brief Squared standard error of the mean of a window (0 for fewer than two values). */
double WindowSquaredError(std::vector<double> const& values, std::size_t fromEnd, std::size_t count)
{
    std::optional<double> const mean = WindowMean(values, fromEnd, count);
    std::size_t const end = values.size() - std::min(values.size(), fromEnd);
    std::size_t const begin = end > count ? end - count : 0;
    std::size_t const size = end - begin;
    if (!mean || size < 2)
    {
        return 0.0;
    }
    double squares = 0.0;
    for (std::size_t index = begin; index < end; ++index)
    {
        squares += (values[index] - *mean) * (values[index] - *mean);
    }
    double const variance = squares / static_cast<double>(size - 1);
    return variance / static_cast<double>(size);
}

/** @brief Whether a change is more than `errors` standard errors, given its squared standard error. */
bool IsClear(double change, double squaredError, double errors)
{
    return change > errors * std::sqrt(squaredError);
}

/**
 * @brief Whether a fall of the return is real: each window counts MinimumTrendEpisodes, and
 *        the drop exceeds SignificantFall standard errors of the update means.
 */
bool SignificantReturnFall(std::vector<double> const& returns, std::vector<double> const& episodes)
{
    if (WindowSum(episodes, 0, HealthWindow) < static_cast<double>(MinimumTrendEpisodes)
        || WindowSum(episodes, TrendDistance, HealthWindow) < static_cast<double>(MinimumTrendEpisodes))
    {
        return false;
    }
    double const drop = *WindowMean(returns, TrendDistance, HealthWindow) - *WindowMean(returns, 0, HealthWindow);
    return IsClear(drop, WindowSquaredError(returns, 0, HealthWindow) + WindowSquaredError(returns, TrendDistance, HealthWindow),
        SignificantFall);
}

/** @brief Whether a rise of the return is real: more than the spread of the update means explains. */
bool SignificantReturnRise(std::vector<double> const& returns)
{
    double const gain = *WindowMean(returns, 0, HealthWindow) - *WindowMean(returns, TrendDistance, HealthWindow);
    return IsClear(gain, WindowSquaredError(returns, 0, HealthWindow) + WindowSquaredError(returns, TrendDistance, HealthWindow),
        SignificantRise);
}

/** @brief A missing measurement in an older journal is not a young run. */
bool TooEarlyForTrend(runtime::RunLog const& log)
{
    return log.updates.size() < HealthWindow + TrendDistance
        && log.updates.back().update < HealthWindow + TrendDistance;
}

HealthCard ReturnCard(runtime::RunLog const& journal)
{
    // The returns of a rehearsed stage do not compare with those of the stage being learned.
    std::optional<LearnedStage> const learned = WithoutRehearsals(journal);
    runtime::RunLog const& log = learned ? learned->log : journal;
    HealthCard card;
    card.title = "Return per episode";
    card.stage = TrainedStage(log);
    std::string const ofStage = learned ? " of stage '" + card.stage + "'" : "";
    std::string const span = TrendSpan() + ofStage;
    std::vector<double> const returns = Returns(log);
    std::optional<double> const recent = WindowMean(returns, 0, HealthWindow);
    bool const recentEpisodes = std::any_of(
        log.updates.end() - static_cast<std::ptrdiff_t>(std::min(log.updates.size(), HealthWindow)),
        log.updates.end(), [](runtime::UpdateRecord const& update) { return update.rewards.episodes > 0; });
    if (!recent || !recentEpisodes)
    {
        card.value = "-";
        card.health = Health::Watch;
        card.message = "No episode ended in the last updates: episodes may be longer than a rollout, or the "
                       "task never ends them.";
        return card;
    }
    card.value = Format(*recent);
    if (RejectNonFinite(card, *recent))
    {
        return card;
    }
    card.trend = returns.size() >= HealthWindow + TrendDistance ? TrendOf(returns) : Trend::Unknown;
    bool const clearFall = card.trend == Trend::Down && SignificantReturnFall(returns, EpisodeCounts(log));
    if (card.trend != Trend::Unknown && !clearFall)
    {
        // A clear fall is worth a look whatever its cause; a rise or a plateau across such a change says nothing.
        std::string other = WeightsChanged(log);
        if (other.empty() && card.trend == Trend::Up && StageChanged(log))
        {
            other = "The curriculum changed stage (now '" + card.stage + "'): the returns before and after do not compare.";
        }
        if (!other.empty())
        {
            card.trend = Trend::Unknown;
            card.message = other;
            return card;
        }
    }
    bool const dip = card.trend == Trend::Down && !clearFall;
    if (dip || (card.trend == Trend::Up && !SignificantReturnRise(returns)))
    {
        // Few episodes per update, or a change within the spread of the update means: neither a fall nor a rise.
        card.trend = Trend::Flat;
        card.withinNoise = true;
        card.health = Health::Good;
        card.message = std::string("Varies from update to update, with no clear ") + (dip ? "fall" : "rise") + " over the last "
            + span + ": too few episodes per update, or a " + (dip ? "dip" : "rise") + " within the noise.";
        return card;
    }
    switch (card.trend)
    {
    case Trend::Up:
        card.health = Health::Good;
        card.message = "Rising over the last " + span + ".";
        break;
    case Trend::Flat:
        card.health = Health::Good;
        // A curriculum is named only for a run that has one, with the stage it trains.
        card.message = "Stable over the last " + TrendSpan()
            + (card.stage.empty() ? ": a plateau." : ", at stage '" + card.stage + "' of the curriculum.");
        break;
    case Trend::Down:
        card.health = Health::Watch;
        card.message = "Falling over the last " + span + ": "
            + (StageChanged(log) ? "the curriculum changed stage (now '" + card.stage + "'), " : "")
            + "a weight change, or updates that are too large"
            // Only the learners that measure it have that card.
            + (runtime::ValueOf(log.updates.back().ppo, "approx_kl") ? " (see the policy change)." : ".");
        break;
    case Trend::Unknown:
        card.health = Health::Unknown;
        card.tooEarly = learned ? log.updates.size() < HealthWindow + TrendDistance : TooEarlyForTrend(log);
        card.message = card.tooEarly
            ? "Needs about " + std::to_string(HealthWindow + TrendDistance) + " updates" + ofStage + " to show a trend."
            : "The journal has too little return history to show a trend.";
        break;
    }
    return card;
}

std::vector<double> Metric(runtime::RunLog const& log, std::string const& name)
{
    return Collect(log, [&](runtime::UpdateRecord const& update) { return runtime::ValueOf(update.ppo, name); });
}

/** @brief Share the same interpretation in the dashboard and report.
 * A constant prediction bias cancels in the residual variance. The statistic
 * alone cannot diagnose the cause of a poor fit or prescribe a learning rate.
 * @param verdict A HealthCard, or a LearningQuestion.
 */
template<typename Verdict>
void DescribeCriticFit(double explained, bool young, Verdict& verdict, std::string& message)
{
    if (explained >= LearningCritic)
    {
        verdict.health = Health::Good;
        message = "It tracks some variation. Check for a consistent offset.";
    }
    else if (young)
    {
        // Every critic starts there.
        verdict.health = Health::Unknown;
        verdict.tooEarly = true;
        message = "Too early to judge: a critic needs about " + std::to_string(HealthWindow + TrendDistance) + " updates.";
    }
    else if (explained < 0.0)
    {
        verdict.health = Health::Problem;
        message = "Worse than a constant. Check target scale and value loss.";
    }
    else
    {
        verdict.health = Health::Watch;
        message = "Little variation explained. Check whether targets vary.";
    }
}

/**
 * @brief Whether the journal is of DQN, which trains no critic, or of SAC, whose critics judge actions from a
 * replay memory: the verdicts on the critic of PPO do not apply to either.
 */
bool TrainsNoCritic(runtime::RunLog const& log)
{
    if (IsSacJournal(log))
    {
        return true;
    }
    if (log.updates.empty())
    {
        return false;
    }
    auto const& last = log.updates.back().ppo;
    return std::any_of(last.begin(), last.end(), [](auto const& metric) { return metric.first == "exploration"; });
}

std::optional<HealthCard> ExplainedVarianceCard(runtime::RunLog const& log)
{
    if (TrainsNoCritic(log))
    {
        return std::nullopt;
    }
    std::vector<double> const values = Metric(log, "explained_variance");
    std::optional<double> const recent = WindowMean(values, 0, HealthWindow);
    if (!recent)
    {
        return std::nullopt;
    }
    HealthCard card;
    card.title = "Critic fit";
    card.metric = "explained_variance";
    card.value = Format(*recent);
    if (RejectNonFinite(card, *recent))
    {
        return card;
    }
    card.trend = TrendOf(values);
    DescribeCriticFit(*recent, TooEarlyForTrend(log), card, card.message);
    return card;
}

std::optional<HealthCard> PolicyChangeCard(runtime::RunLog const& log)
{
    if (IsSacJournal(log))
    {
        return std::nullopt;
    }
    // Owned learners journal the mean KL, Flight its largest minibatch KL.
    std::string name = "approx_kl";
    std::vector<double> values = Metric(log, name);
    if (values.empty())
    {
        name = "max_approx_kl";
        values = Metric(log, name);
    }
    std::optional<double> const recent = WindowMean(values, 0, HealthWindow);
    if (!recent)
    {
        return std::nullopt;
    }
    HealthCard card;
    card.title = "Policy change";
    card.metric = name;
    card.value = Format(*recent);
    if (RejectNonFinite(card, *recent))
    {
        return card;
    }
    card.trend = TrendOf(values);
    double const target = runtime::ValueOf(log.header.settings, "target_kl").value_or(0.0);
    double const limit = target > 0.0 ? target : DefaultKlLimit;
    std::string const reference = target > 0.0 ? "the target KL (" + Format(target) + ")" : "0.05";
    if (*recent > 2.0 * limit)
    {
        card.health = Health::Problem;
        card.message = "Updates move the policy far more than " + reference + ": lower the learning rate or the epochs.";
    }
    else if (*recent > limit)
    {
        card.health = Health::Watch;
        card.message = "Updates move the policy a little more than " + reference + ".";
    }
    else if (*recent < SmallKlShare * target)
    {
        // Whether so little is too little depends on the tests: the Learning assistant says it of a run that is stuck.
        card.health = Health::Good;
        card.message = "Below " + reference + ".";
    }
    else
    {
        card.health = Health::Good;
        card.message = "Updates move the policy by a healthy amount (below " + reference + ").";
    }
    return card;
}

std::optional<HealthCard> ClipCard(runtime::RunLog const& log)
{
    if (IsSacJournal(log))
    {
        return std::nullopt;
    }
    std::vector<double> const values = Metric(log, "clip_fraction");
    std::optional<double> const recent = WindowMean(values, 0, HealthWindow);
    if (!recent)
    {
        return std::nullopt;
    }
    HealthCard card;
    card.title = "Clipped samples";
    card.metric = "clip_fraction";
    card.value = WholePercent(*recent);
    if (RejectNonFinite(card, *recent))
    {
        return card;
    }
    card.trend = TrendOf(values);
    if (*recent > HighClipFraction)
    {
        card.health = Health::Watch;
        card.message = "Many samples hit the clip range: the policy outruns its data. Lower the learning rate or "
                       "the epochs.";
    }
    else
    {
        card.health = Health::Good;
        card.message = "Few samples hit the clip range.";
    }
    return card;
}

/** @brief A setting of the journal header, or nothing. */
std::optional<double> HeaderSetting(runtime::RunLog const& log, std::string const& name)
{
    return runtime::ValueOf(log.header.settings, name);
}

/**
 * @brief Actor optimizer steps of the last update: epochs times the minibatches of its rows,
 *        when the journal says both (a team update journals its learnable rows).
 */
std::optional<double> ActorStepsPerUpdate(runtime::RunLog const& log)
{
    std::optional<double> const epochs = HeaderSetting(log, "epochs");
    std::optional<double> const minibatch = HeaderSetting(log, "minibatch");
    std::optional<double> const rows = runtime::ValueOf(log.updates.back().ppo, "learnable_rows");
    if (!epochs || !minibatch || !rows || *minibatch <= 0.0 || *epochs <= 0.0 || *rows <= 0.0)
    {
        return std::nullopt;
    }
    return *epochs * std::ceil(*rows / *minibatch);
}

/** @brief Updates of the last HealthWindow that skipped at least one actor step, and how many were looked at. */
std::pair<std::size_t, std::size_t> UpdatesWithSkips(std::vector<double> const& values)
{
    std::size_t const looked = std::min(values.size(), HealthWindow);
    std::size_t skipping = 0;
    for (std::size_t index = values.size() - looked; index < values.size(); ++index)
    {
        skipping += values[index] > 0.0 ? 1 : 0;
    }
    return {skipping, looked};
}

std::optional<HealthCard> SkipCard(runtime::RunLog const& log)
{
    if (IsSacJournal(log))
    {
        return std::nullopt;
    }
    std::vector<double> const values = Metric(log, "actor_kl_skips");
    if (values.empty())
    {
        return std::nullopt;
    }
    HealthCard card;
    card.title = "Skipped actor steps";
    card.metric = "actor_kl_skips";
    double const last = values.back();
    card.value = Format(last);
    if (RejectNonFinite(card, last))
    {
        return card;
    }
    card.trend = TrendOf(values);
    double const recent = *WindowMean(values, 0, HealthWindow);
    std::optional<double> const steps = ActorStepsPerUpdate(log);
    auto const [skipping, looked] = UpdatesWithSkips(values);
    // With the steps known, the share skipped decides; without, only skips at every recent update do.
    bool const meaningful = steps ? recent >= MeaningfulSkipShare * *steps : skipping == looked && looked > 0;
    if (meaningful)
    {
        card.health = Health::Watch;
        card.message = steps ? "The KL guard skipped " + WholePercent(recent / *steps) + " of the actor steps over the "
                                   "last updates: the policy tries to move too far."
                             : "The KL guard skipped actor steps at every one of the last updates: the policy tries "
                               "to move too far.";
    }
    else if (recent > 0.0)
    {
        card.health = Health::Good;
        card.message = "The KL guard skipped a few actor steps lately: normal at the end of an update, nothing to change.";
    }
    else
    {
        card.health = Health::Good;
        card.message = "No actor step skipped by the KL guard in the last update.";
    }
    return card;
}

/** @brief Whether the run learns its temperature (SAC, "temperature": "automatic"). */
bool LearnsTemperature(runtime::RunLog const& log)
{
    return runtime::ValueOf(log.header.settings, "temperature").value_or(1.0) != 0.0;
}

/** @brief A learned temperature held at one end over the whole recent window; 0 when it is not. */
int TemperatureExtreme(runtime::RunLog const& log)
{
    std::vector<double> const values = Metric(log, "temperature");
    if (!LearnsTemperature(log) || values.size() < HealthWindow)
    {
        return 0;
    }
    auto const recent = std::minmax_element(values.end() - static_cast<std::ptrdiff_t>(HealthWindow), values.end());
    // 0 is not a temperature (it is exp of its logarithm): a learner that has not stepped yet says nothing.
    if (*recent.first > 0.0 && *recent.second <= VanishedTemperature) return -1;
    return *recent.first >= OverwhelmingTemperature ? 1 : 0;
}

std::optional<HealthCard> TemperatureCard(runtime::RunLog const& log)
{
    std::vector<double> const values = Metric(log, "temperature");
    if (!IsSacJournal(log) || values.empty())
    {
        return std::nullopt;
    }
    HealthCard card;
    card.title = "Temperature";
    card.metric = "temperature";
    card.value = Format(values.back());
    if (RejectNonFinite(card, values.back()))
    {
        return card;
    }
    card.trend = TrendOf(values);
    int const extreme = TemperatureExtreme(log);
    card.health = extreme == 0 ? Health::Good : Health::Watch;
    card.message = extreme < 0
        ? "Held near zero: the agent no longer explores. Raise entropy_per_action if the return stalls."
        : extreme > 0 ? "Very large: the entropy outweighs the rewards. Check entropy_per_action and the reward scale."
        : LearnsTemperature(log) ? "Learned: it weighs exploration against the reward."
                                 : "Fixed by the settings.";
    return card;
}

std::optional<HealthCard> ActionValueCard(runtime::RunLog const& log)
{
    std::vector<double> const values = Metric(log, "action_value_mean");
    std::optional<double> const recent = WindowMean(values, 0, HealthWindow);
    if (!IsSacJournal(log) || !recent)
    {
        return std::nullopt;
    }
    HealthCard card;
    card.title = "Action values";
    card.metric = "action_value_mean";
    card.value = Format(*recent);
    if (RejectNonFinite(card, *recent))
    {
        return card;
    }
    card.trend = TrendOf(values);
    std::optional<ValueBound> const bound = ActionValueBound(log);
    if (!bound)
    {
        card.health = Health::Unknown;
        card.message = "The journal has no reward statistics to compare them with.";
    }
    else if (BeyondTheRewards(*recent, *bound))
    {
        card.health = card.trend == Trend::Up ? Health::Problem : Health::Watch;
        card.message = "Far above what the rewards can add up to (about " + Format(bound->reachable)
            + "): the critics diverge. Lower critic_learning_rate or target_rate.";
    }
    else
    {
        card.health = Health::Good;
        card.message = "Within what the rewards can add up to.";
    }
    return card;
}

/** @brief Growth of the value loss over TrendDistance updates above which it is said to explode. */
constexpr double ExplodingValueLoss = 1000.0;
/**
 * @brief Smallest earlier value loss a growth is measured from.
 * @details Under it the critic had nearly nothing to predict yet (sparse rewards: a loss of 0
 * until the first reward), and any first reward is a "thousandfold" growth that says nothing.
 */
constexpr double MeaningfulValueLoss = 1e-3;

/** @brief Whether an update before the last one journaled a finite value of the statistic `name`. */
bool WasFiniteBefore(runtime::RunLog const& log, std::string const& name)
{
    for (std::size_t index = 0; index + 1 < log.updates.size(); ++index)
    {
        std::optional<double> const value = runtime::ValueOf(log.updates[index].ppo, name);
        if (value && std::isfinite(*value))
        {
            return true;
        }
    }
    return false;
}

/**
 * @brief The PPO statistics that stopped being finite at the last update, by journal name.
 * @details The journal writes null for a value that is not finite. The learners of PPOKit
 * refuse an update whose loss is not finite, so a null is not a normal value; but a learner
 * behind the network ABI may leave a statistic it does not compute as NaN from the first
 * update on. A statistic that was never finite is therefore "not reported", not a divergence.
 */
std::vector<std::string> LostStatistics(runtime::RunLog const& log)
{
    std::vector<std::string> names;
    for (auto const& [name, value] : log.updates.back().ppo)
    {
        if (!std::isfinite(value) && WasFiniteBefore(log, name))
        {
            names.push_back(name);
        }
    }
    return names;
}

/** @brief "policy_loss, value_loss". */
std::string NameList(std::vector<std::string> const& names)
{
    std::string list;
    for (std::string const& name : names)
    {
        list += (list.empty() ? "" : ", ") + name;
    }
    return list;
}

/** @brief A card when a statistic that was finite is no longer at the latest update: the training diverged. */
std::optional<HealthCard> NonFiniteCard(runtime::RunLog const& log)
{
    std::vector<std::string> const names = LostStatistics(log);
    if (names.empty())
    {
        return std::nullopt;
    }
    HealthCard card;
    card.title = "Numerical stability";
    card.metric = names.front();
    card.value = NotANumber;
    card.health = Health::Problem;
    card.message = NameList(names) + (names.size() == 1 ? " is" : " are") + " not finite at update "
        + std::to_string(log.updates.back().update) + ": training has diverged. Restart from the last good "
        "checkpoint with a lower learning rate, or a gradient norm limit (max_gradient_norm 0.5).";
    return card;
}

/** @brief A card when the value loss grew explosively over the last updates, from a level that meant something. */
std::optional<HealthCard> ExplodingValueLossCard(runtime::RunLog const& log)
{
    if (IsSacJournal(log))
    {
        return std::nullopt;
    }
    std::vector<double> const values = Metric(log, "value_loss");
    std::optional<double> const recent = WindowMean(values, 0, HealthWindow);
    std::optional<double> const earlier = WindowMean(values, TrendDistance, HealthWindow);
    if (!recent || !earlier || !std::isfinite(*recent) || !std::isfinite(*earlier)
        || std::abs(*earlier) < MeaningfulValueLoss || *recent <= ExplodingValueLoss * std::abs(*earlier))
    {
        return std::nullopt;
    }
    HealthCard card;
    card.title = "Numerical stability";
    card.metric = "value_loss";
    card.value = Format(*recent);
    card.trend = Trend::Up;
    card.health = Health::Watch;
    card.message = "The value loss grew more than a thousandfold in " + TrendSpan() + ": the rewards changed scale ("
        + (StageChanged(log) ? "the curriculum changed stage, " : "")
        + (TrainsNoCritic(log)
                ? "a weight change) or the action values run away. If the return falls too, set loss to squared, lower the "
                  "learning rate or raise target_every."
                : "a weight change) or the critic is diverging. If the return falls too, lower the critic learning rate or "
                  "turn value normalization on.");
    return card;
}

/** @brief "rising over the last 10 updates", or that it is too early for a trend. */
std::string TrendWords(Trend trend)
{
    switch (trend)
    {
    case Trend::Up:
        return "rising over the last " + TrendSpan();
    case Trend::Flat:
        return "steady over the last " + TrendSpan();
    case Trend::Down:
        return "falling over the last " + TrendSpan();
    case Trend::Unknown:
        break;
    }
    return "too early for a trend";
}

/** @brief A question whose statistic is not finite: training has diverged, whatever the question. */
void SayDiverged(LearningQuestion& question)
{
    question.health = Health::Problem;
    question.verdict = "Diverged: restart from the last good checkpoint with a lower learning rate.";
    question.setting = "actor_learning_rate";
}

/** @brief A value and its trend in one word: two figures of SAC stand side by side. */
std::string ShortFigure(std::vector<double> const& values)
{
    if (!std::isfinite(values.back())) return NotANumber;
    Trend const trend = TrendOf(values);
    char const* const word = trend == Trend::Up ? " \xC2\xB7 rising" : trend == Trend::Down ? " \xC2\xB7 falling"
        : trend == Trend::Flat ? " \xC2\xB7 steady" : "";
    return Format(values.back()) + word;
}

/** @brief The exploration of SAC: its temperature, and the entropy it holds. */
std::optional<LearningQuestion> SacExplorationQuestion(runtime::RunLog const& log)
{
    std::optional<HealthCard> const card = TemperatureCard(log);
    std::vector<double> const temperatures = Metric(log, "temperature");
    std::vector<double> const entropies = Metric(log, "entropy");
    if (!card || entropies.empty())
    {
        return std::nullopt;
    }
    LearningQuestion question;
    question.question = "Is it still exploring?";
    question.technical = "temperature, entropy";
    question.health = card->health;
    question.verdict = card->message;
    for (auto const& [name, values] : {std::pair{"temperature", &temperatures}, std::pair{"entropy", &entropies}})
    {
        LearningFigure figure;
        figure.metric = name;
        figure.text = ShortFigure(*values);
        question.figures.push_back(std::move(figure));
    }
    if (card->health == Health::Problem)
    {
        SayDiverged(question);
        question.setting = "learning_rate";
    }
    return question;
}

/** @brief The critics of SAC: their loss, and whether their action values stay within reach of the rewards. */
std::optional<LearningQuestion> SacCriticQuestion(runtime::RunLog const& log)
{
    std::optional<HealthCard> const card = ActionValueCard(log);
    if (!card)
    {
        return std::nullopt;
    }
    LearningQuestion question;
    question.question = "Do the critics stay within reach of the rewards?";
    question.technical = "critic loss, mean action value";
    question.health = card->health;
    question.verdict = card->message;
    std::optional<ValueBound> const bound = ActionValueBound(log);
    for (char const* name : {"critic_loss", "action_value_mean"})
    {
        std::vector<double> const values = Metric(log, name);
        if (values.empty()) continue;
        LearningFigure figure;
        figure.metric = name;
        figure.text = ShortFigure(values);
        // The bound helps when the values come near it; far above them it would only flatten their curve.
        if (bound && std::string_view(name) == "action_value_mean" && std::abs(values.back()) > 0.25 * bound->reachable)
        {
            figure.reference = bound->reachable;
            figure.referenceLabel = "rewards allow";
        }
        question.figures.push_back(std::move(figure));
    }
    if (card->health != Health::Good && card->health != Health::Unknown) question.setting = "critic_learning_rate";
    return question;
}

std::optional<LearningQuestion> PaceQuestion(runtime::RunLog const& log)
{
    if (IsSacJournal(log))
    {
        return std::nullopt;
    }
    std::string klName = "approx_kl";
    std::vector<double> klValues = Metric(log, klName);
    if (klValues.empty())
    {
        klName = "max_approx_kl";
        klValues = Metric(log, klName);
    }
    std::optional<double> const kl = WindowMean(klValues, 0, HealthWindow);
    std::optional<double> const clip = WindowMean(Metric(log, "clip_fraction"), 0, HealthWindow);
    if (!kl && !clip)
    {
        return std::nullopt;
    }
    LearningQuestion question;
    question.question = "Is the policy changing at a safe pace?";
    question.technical = kl && clip ? "approximate KL, clip fraction" : kl ? "approximate KL" : "clip fraction";
    double const target = runtime::ValueOf(log.header.settings, "target_kl").value_or(0.0);
    double const limit = target > 0.0 ? target : DefaultKlLimit;
    char const* const limitName = target > 0.0 ? "target " : "the usual limit ";
    if (kl)
    {
        LearningFigure figure;
        figure.metric = klName;
        figure.text = std::isfinite(*kl)
            ? Format(*kl) + " \xC2\xB7 " + (*kl <= limit ? "within " : "above ") + limitName + Format(limit)
            : std::string(NotANumber);
        figure.reference = limit;
        figure.referenceLabel = target > 0.0 ? "target KL" : "usual limit";
        question.figures.push_back(std::move(figure));
    }
    if (clip)
    {
        std::string const limitText = WholePercent(HighClipFraction);
        LearningFigure figure;
        figure.metric = "clip_fraction";
        figure.text = std::isfinite(*clip)
            ? WholePercent(*clip) + " \xC2\xB7 " + (*clip <= HighClipFraction ? "under " : "above ") + limitText
            : std::string(NotANumber);
        figure.reference = HighClipFraction;
        figure.referenceLabel = limitText;
        question.figures.push_back(std::move(figure));
    }
    bool const finite = (!kl || std::isfinite(*kl)) && (!clip || std::isfinite(*clip));
    if (!finite)
    {
        SayDiverged(question);
    }
    else if (kl && *kl > 2.0 * limit)
    {
        question.health = Health::Problem;
        question.verdict = "Too large: lower the learning rate.";
        question.setting = "actor_learning_rate";
    }
    else if (kl && *kl > limit)
    {
        question.health = Health::Watch;
        question.verdict = "A little large: lower the learning rate if it lasts.";
        question.setting = "actor_learning_rate";
    }
    else if (clip && *clip > HighClipFraction)
    {
        question.health = Health::Watch;
        question.verdict = "Many samples are clipped: lower the learning rate.";
        question.setting = "actor_learning_rate";
    }
    else
    {
        question.health = Health::Good;
        question.verdict = !kl ? "Few samples are clipped." : target > 0.0 ? "Within target." : "Within the usual limit.";
    }
    return question;
}

// A display threshold in nats, independent of the action type. Gaussian differential
// entropy can be zero or negative even when actions vary.
constexpr double NearZeroEntropy = 0.01;

struct ExplorationWindow final
{
    double entropy = 0.0;
    std::optional<double> episodeReturn;
    /** @brief Squared standard error of episodeReturn, from the spread of the update means. */
    double returnError = 0.0;
};

/** @brief That error for the updates [begin, end), each one weighing its episodes; 0 for fewer than two. */
double PooledSquaredError(runtime::RunLog const& log, std::size_t begin, std::size_t end, double pooled, double episodes)
{
    double squares = 0.0;
    double updates = 0.0;
    for (auto index = begin; index < end; ++index)
    {
        auto const& rewards = log.updates[index].rewards;
        if (rewards.episodes == 0) continue;
        double const share = static_cast<double>(rewards.episodes) / episodes;
        squares += share * share * (rewards.episodeReturnMean - pooled) * (rewards.episodeReturnMean - pooled);
        ++updates;
    }
    return updates < 2.0 ? 0.0 : squares * updates / (updates - 1.0);
}

/** @brief Compare complete, consecutive raw update windows, not two independently filtered lists. */
std::optional<ExplorationWindow> MeasureExplorationWindow(runtime::RunLog const& log, std::size_t fromEnd)
{
    if (log.updates.size() < fromEnd + HealthWindow || log.updates.back().update < fromEnd + HealthWindow - 1)
    {
        return std::nullopt;
    }
    auto const end = log.updates.size() - fromEnd;
    auto const begin = end - HealthWindow;
    auto const firstUpdate = log.updates.back().update - fromEnd - (HealthWindow - 1);
    double entropy = 0.0;
    double episodes = 0.0;
    double totalReturn = 0.0;
    for (auto index = begin; index < end; ++index)
    {
        auto const& update = log.updates[index];
        auto const sample = runtime::ValueOf(update.ppo, "entropy");
        // A MAPPO update without an actor sample can report zero as a placeholder.
        auto const rows = runtime::ValueOf(update.ppo, "learnable_rows");
        if (update.update != firstUpdate + (index - begin) || !sample || !std::isfinite(*sample)
            || (rows && (!std::isfinite(*rows) || *rows <= 0.0)))
        {
            return std::nullopt;
        }
        entropy += *sample;
        if (update.rewards.episodes > 0)
        {
            double const count = static_cast<double>(update.rewards.episodes);
            episodes += count;
            totalReturn += count * update.rewards.episodeReturnMean;
        }
    }
    if (!std::isfinite(entropy))
    {
        return std::nullopt;
    }
    ExplorationWindow window;
    window.entropy = entropy / static_cast<double>(HealthWindow);
    if (episodes >= static_cast<double>(MinimumTrendEpisodes) && std::isfinite(totalReturn))
    {
        window.episodeReturn = totalReturn / episodes;
        window.returnError = PooledSquaredError(log, begin, end, *window.episodeReturn, episodes);
    }
    return window;
}

/** @brief Both windows must fit the journal and its update numbering. */
bool ComparableWindows(runtime::RunLog const& log)
{
    auto const last = log.updates.back().update;
    auto const first = last - (TrendDistance + HealthWindow - 1);
    bool const changedWeights = std::any_of(log.weightChanges.begin(), log.weightChanges.end(), [&](auto const& change) {
        return change.fromUpdate >= first && change.fromUpdate <= last;
    });
    auto const& stage = log.updates.back().stage;
    auto const begin = log.updates.size() - (TrendDistance + HealthWindow);
    // A duplicate immediately before the first compared update is also ambiguous.
    bool comparable = !changedWeights && (begin == 0 || log.updates[begin - 1].update < first);
    // The middle updates need no entropy samples, but a missing row may hide a regime change.
    for (auto index = begin; index < log.updates.size() && comparable; ++index)
    {
        auto const& update = log.updates[index];
        comparable = update.update == first + (index - begin) && update.stage == stage;
    }
    return comparable;
}

std::optional<LearningQuestion> ExplorationQuestion(runtime::RunLog const& log)
{
    if (IsSacJournal(log))
    {
        return SacExplorationQuestion(log);
    }
    std::vector<double> const values = Metric(log, "entropy");
    std::optional<double> const entropy = WindowMean(values, 0, HealthWindow);
    if (!entropy)
    {
        return std::nullopt;
    }
    LearningQuestion question;
    question.question = "Is it still exploring?";
    question.technical = "entropy";
    auto const recent = MeasureExplorationWindow(log, 0);
    auto const earlier = MeasureExplorationWindow(log, TrendDistance);
    Trend const trend = recent && earlier && ComparableWindows(log)
        ? CompareMeans(recent->entropy, earlier->entropy) : Trend::Unknown;
    LearningFigure figure;
    figure.metric = "entropy";
    question.tooEarly = trend == Trend::Unknown && TooEarlyForTrend(log);
    auto const trendText = trend == Trend::Unknown && !question.tooEarly ? "inconclusive trend" : TrendWords(trend);
    figure.text = std::isfinite(*entropy) ? Format(*entropy) + " \xC2\xB7 " + trendText : std::string(NotANumber);
    question.figures.push_back(std::move(figure));
    if (!std::isfinite(*entropy))
    {
        SayDiverged(question);
        return question;
    }
    bool const nearZero = trend != Trend::Unknown && std::abs(recent->entropy) <= NearZeroEntropy;
    switch (trend)
    {
    case Trend::Up:
    case Trend::Flat:
        if (nearZero)
        {
            question.verdict = "Mean entropy is near zero.";
            break;
        }
        question.verdict = trend == Trend::Up
            ? "Mean entropy rose. Check sampled actions to assess exploration."
            : "Average policy entropy changed little. This alone cannot confirm exploration. Check sampled actions.";
        break;
    case Trend::Down:
    {
        if (!recent->episodeReturn || !earlier->episodeReturn)
        {
            question.health = Health::Unknown;
            question.verdict = "Lower entropy, but not enough comparable returns per episode in the same update windows.";
        }
        else if (CompareMeans(*recent->episodeReturn, *earlier->episodeReturn) == Trend::Up
            && IsClear(*recent->episodeReturn - *earlier->episodeReturn, recent->returnError + earlier->returnError, SignificantRise))
        {
            question.health = nearZero ? Health::Unknown : Health::Good;
            question.verdict = "Lower entropy, while the observed return per episode rises.";
        }
        else
        {
            question.health = Health::Watch;
            question.verdict = "Lower entropy and no clear rise in return per episode. Check an independent evaluation.";
        }
        break;
    }
    case Trend::Unknown:
        question.health = Health::Unknown;
        question.verdict = question.tooEarly
            ? "Too early. Compare entropy after " + std::to_string(HealthWindow + TrendDistance) + " updates."
            : "Not enough comparable entropy data over the two update windows.";
        break;
    }
    if (nearZero)
    {
        question.verdict += " Check legal actions for discrete policies or action deviation for continuous policies.";
    }
    return question;
}

std::optional<LearningQuestion> CriticQuestion(runtime::RunLog const& log)
{
    if (IsSacJournal(log))
    {
        return SacCriticQuestion(log);
    }
    if (TrainsNoCritic(log))
    {
        return std::nullopt;
    }
    std::optional<double> const explained = WindowMean(Metric(log, "explained_variance"), 0, HealthWindow);
    std::vector<double> const losses = Metric(log, "value_loss");
    std::optional<double> const loss = WindowMean(losses, 0, HealthWindow);
    if (!explained && !loss)
    {
        return std::nullopt;
    }
    LearningQuestion question;
    question.question = "Does the critic track changes in its targets?";
    question.technical = explained && loss ? "explained variance, value loss" : explained ? "explained variance" : "value loss";
    if (explained)
    {
        LearningFigure figure;
        figure.metric = "explained_variance";
        std::string const share = WholePercent(*explained) + " of target variance";
        figure.text = std::isfinite(*explained)
            ? Format(*explained) + " \xC2\xB7 " + (*explained < 0.0 ? "worse than a constant" : share)
            : std::string(NotANumber);
        figure.reference = 0.0;
        figure.referenceLabel = "zero";
        question.figures.push_back(std::move(figure));
    }
    if (loss)
    {
        LearningFigure figure;
        figure.metric = "value_loss";
        figure.text = std::isfinite(*loss) ? Format(*loss) + " \xC2\xB7 " + TrendWords(TrendOf(losses)) : std::string(NotANumber);
        question.figures.push_back(std::move(figure));
    }
    bool const finite = (!explained || std::isfinite(*explained)) && (!loss || std::isfinite(*loss));
    if (!finite)
    {
        SayDiverged(question);
    }
    else if (!explained)
    {
        question.health = Health::Unknown;
        question.verdict = "Explained variance is unavailable. Follow the value loss.";
    }
    else
    {
        DescribeCriticFit(*explained, TooEarlyForTrend(log), question, question.verdict);
    }
    return question;
}

constexpr char const* AgreementMetric = "agreement";
/** @brief Agreement from which a copy is said to decide like its teacher. */
constexpr double GoodAgreement = 0.9;
/** @brief The loss on the episodes kept aside, against the other, from which the copy is said to learn by heart. */
constexpr double ByHeart = 2.0;
/** @brief The same for the likelihood loss, as a difference. */
constexpr double ByHeartNats = 1.0;

/** @brief Whether the copy follows its teacher where it did not learn, and what to do when it does not. */
HealthCard AgreementCard(runtime::RunLog const& log)
{
    std::vector<double> const agreements = Metric(log, AgreementMetric);
    double const recent = WindowMean(agreements, 0, HealthWindow).value_or(std::numeric_limits<double>::quiet_NaN());
    HealthCard card;
    card.title = "Agreement with the teacher";
    card.metric = AgreementMetric;
    card.value = Format(recent);
    if (RejectNonFinite(card, recent)) return card;
    card.trend = TrendOf(agreements);
    // Without an episode kept aside there is no such loss, and the agreement was measured on what it learned from.
    bool const checked = runtime::ValueOf(log.updates.back().ppo, "validation_loss").has_value();
    double const learned = WindowMean(Metric(log, "imitation_loss"), 0, HealthWindow).value_or(0.0);
    double const kept = WindowMean(Metric(log, "validation_loss"), 0, HealthWindow).value_or(0.0);
    // The likelihood loss can be negative: there a gap says it, one nat for a command e times less likely.
    bool const likelihood = runtime::ValueOf(log.header.settings, "loss").value_or(0.0) == static_cast<double>(core::ImitationLoss::Likelihood);
    bool const byHeart = checked && (likelihood ? kept - learned > ByHeartNats : learned > 0.0 && kept > ByHeart * learned);
    if (recent >= GoodAgreement)
    {
        card.health = checked ? Health::Good : Health::Watch;
        card.message = checked ? "It decides like its teacher, also on episodes it did not learn from."
                               : "It follows its teacher on the episodes it learned from. No other was kept aside to check: "
                                 "record several episodes.";
    }
    else if (log.updates.size() < HealthWindow + TrendDistance || card.trend == Trend::Up)
    {
        card.health = Health::Unknown;
        card.tooEarly = true;
        card.message = card.trend == Trend::Up ? "It still comes closer to its teacher."
            : "Needs about " + std::to_string(HealthWindow + TrendDistance) + " updates to show a trend.";
    }
    else if (byHeart)
    {
        card.health = Health::Watch;
        card.message = "It follows its teacher on the episodes it learned from, less on the others: record more demonstrations.";
    }
    else
    {
        card.health = Health::Watch;
        card.message = "Its decisions still differ from those of its teacher. The agent may not see everything the teacher "
                       "uses (Observations of the task), or the network is too small.";
    }
    return card;
}

/** @brief The question of a copy: does it decide like its teacher? */
std::vector<LearningQuestion> CopyQuestions(runtime::RunLog const& log)
{
    std::vector<LearningQuestion> questions;
    if (log.updates.empty()) return questions;
    HealthCard const card = AgreementCard(log);
    LearningQuestion question;
    question.question = "Does it decide like its teacher?";
    question.technical = "agreement, loss while learning, loss on the episodes kept aside";
    question.health = card.health;
    question.verdict = card.message;
    question.tooEarly = card.tooEarly;
    for (char const* const name : {AgreementMetric, "imitation_loss", "validation_loss"})
    {
        std::vector<double> const values = Metric(log, name);
        if (values.empty()) continue;
        LearningFigure figure;
        figure.metric = name;
        figure.text = ShortFigure(values);
        question.figures.push_back(std::move(figure));
    }
    if (card.health == Health::Problem)
    {
        SayDiverged(question);
        question.setting = "learning_rate";
    }
    questions.push_back(std::move(question));
    return questions;
}

/** @brief "policy change, clipped samples": the titles of the cards with this verdict, in lower case. */
std::string TitlesWith(std::vector<HealthCard> const& cards, Health health)
{
    std::string titles;
    for (HealthCard const& card : cards)
    {
        if (card.health != health)
        {
            continue;
        }
        std::string title = card.title;
        if (!title.empty())
        {
            title[0] = static_cast<char>(std::tolower(static_cast<unsigned char>(title[0])));
        }
        titles += (titles.empty() ? "" : ", ") + title;
    }
    return titles;
}

/** @brief A SAC training that still fills its replay memory: its last update made no gradient step. */
bool FillsItsMemory(runtime::RunLog const& log)
{
    if (!IsSacJournal(log)) return false;
    auto const& last = log.updates.back().ppo;
    return runtime::ValueOf(last, "critic_loss") == 0.0 && runtime::ValueOf(last, "action_value_mean") == 0.0;
}

} // namespace

std::vector<HealthCard> RunHealth(runtime::RunLog const& log)
{
    std::vector<HealthCard> cards;
    if (log.updates.empty())
    {
        return cards;
    }
    if (IsImitationJournal(log))
    {
        // It plays nothing: no return, no exploration, no critic. A diverged run says so first.
        if (auto const lost = NonFiniteCard(log)) cards.push_back(*lost);
        cards.push_back(AgreementCard(log));
        return cards;
    }
    cards.push_back(ReturnCard(log));
    if (FillsItsMemory(log))
    {
        // Whatever the return does, nothing has been learned: a trend would be chance.
        cards.front().health = Health::Unknown;
        cards.front().trend = Trend::Unknown;
        cards.front().tooEarly = true;
        cards.front().message = "The agent does not learn yet: it plays to fill its replay memory.";
        return cards;
    }
    for (auto const& card : {ExplainedVarianceCard(log), PolicyChangeCard(log), ClipCard(log), SkipCard(log),
             TemperatureCard(log), ActionValueCard(log)})
    {
        if (card)
        {
            cards.push_back(*card);
        }
    }
    // Only a run that diverges, or is about to, has a stability card: a non-finite value says more than an explosion.
    std::optional<HealthCard> stability = NonFiniteCard(log);
    if (!stability)
    {
        stability = ExplodingValueLossCard(log);
    }
    if (stability)
    {
        cards.push_back(*stability);
    }
    return cards;
}

bool HasComparableCriticDrop(runtime::RunLog const& log, std::vector<HealthCard> const& cards)
{
    constexpr auto span = HealthWindow + TrendDistance;
    if (cards.empty() || cards.front().trend != Trend::Down || log.updates.size() < span
        || log.updates.back().update < span - 1 || !ComparableWindows(log))
    {
        return false;
    }
    // ReturnCard skips rows without episodes. Require the exact same comparison period here.
    double sum = 0.0;
    for (auto index = log.updates.size() - span; index < log.updates.size(); ++index)
    {
        auto const& update = log.updates[index];
        if (update.rewards.episodes == 0 || !std::isfinite(update.rewards.episodeReturnMean))
        {
            return false;
        }
        if (index >= log.updates.size() - HealthWindow)
        {
            auto const fit = runtime::ValueOf(update.ppo, "explained_variance");
            if (!fit || !std::isfinite(*fit) || *fit > 1.0)
            {
                return false;
            }
            sum += *fit;
        }
    }
    double const mean = sum / static_cast<double>(HealthWindow);
    return std::isfinite(mean) && mean < 0.0;
}

std::string FormatDuration(double seconds)
{
    char text[32];
    if (!std::isfinite(seconds) || seconds < 0.0)
    {
        return "-";
    }
    auto const total = static_cast<long long>(seconds + 0.5);
    if (total < 60)
    {
        std::snprintf(text, sizeof text, "%lld s", total);
    }
    else if (total < 3600)
    {
        std::snprintf(text, sizeof text, "%lld min", total / 60);
    }
    else if (total < 86400)
    {
        std::snprintf(text, sizeof text, "%lld h %02lld", total / 3600, (total % 3600) / 60);
    }
    else
    {
        std::snprintf(text, sizeof text, "%lld d %lld h", total / 86400, (total % 86400) / 3600);
    }
    return text;
}

Health OverallHealth(std::vector<HealthCard> const& cards) noexcept
{
    Health overall = Health::Good;
    for (HealthCard const& card : cards)
    {
        if (card.health == Health::Problem)
        {
            return Health::Problem;
        }
        if (card.health == Health::Watch)
        {
            overall = Health::Watch;
        }
    }
    return overall;
}

RunSummary SummariseRun(std::vector<HealthCard> const& cards)
{
    RunSummary summary;
    if (cards.empty())
    {
        summary.headline = "Too early to say.";
        summary.sentence = "The run has not finished an update yet.";
        return summary;
    }
    Health const overall = OverallHealth(cards);
    if (overall != Health::Good)
    {
        // The first card of the worst verdict says what to look at first.
        auto const worst = std::find_if(cards.begin(), cards.end(),
            [overall](HealthCard const& card) { return card.health == overall; });
        summary.health = overall;
        summary.headline = std::string(overall == Health::Problem ? "Needs attention: " : "Worth a look: ")
            + TitlesWith(cards, overall) + ".";
        summary.sentence = worst->message;
        return summary;
    }
    // The return is the first card: without its trend nothing says yet that the run learns.
    HealthCard const& first = cards.front();
    if (first.health == Health::Unknown)
    {
        summary.headline = first.tooEarly ? "Too early to say." : "Inconclusive.";
        summary.sentence = first.message;
        return summary;
    }
    if (first.withinNoise)
    {
        // Nothing is wrong, and nothing says either that the agent gets better.
        summary.headline = "No clear trend yet.";
        summary.sentence = "The return varies from update to update; the learning is healthy.";
        return summary;
    }
    summary.health = Health::Good;
    summary.headline = "Going well.";
    if (first.metric == AgreementMetric)
    {
        summary.sentence = first.message;
    }
    else if (first.trend == Trend::Up)
    {
        summary.sentence = "The return keeps rising and the learning is healthy. Nothing to change.";
    }
    else
    {
        // A plateau may be the best return there is, or far from it: the tests say which.
        summary.headline = "Stable.";
        summary.sentence = first.stage.empty() ? "The return is stable and the learning is healthy: a plateau."
            : "The return is stable at stage '" + first.stage + "' of the curriculum and the learning is healthy.";
    }
    return summary;
}

namespace {

/** @brief Most decimals a value of a condition is written with. */
constexpr int MostDecimals = 9;
/** @brief Significant digits of the value of a condition, and of its threshold (written as it was typed). */
constexpr int ConditionDigits = 4;
constexpr int ThresholdDigits = 6;
/** @brief Decimals tried, beyond the usual ones, before a value that rounds to its threshold is cut instead. */
constexpr int FurtherDecimals = 2;

/** @brief Whether a condition compares a share: its values then read as percentages. */
bool IsShare(runtime::EvaluationGate const& condition)
{
    auto const within = [](double value) { return !std::isfinite(value) || (value >= 0.0 && value <= 1.0); };
    return IsRateMetric(condition.metric) && within(condition.value) && within(condition.threshold);
}

/** @brief A number with at most `decimals` decimals, whole when it is and never with an exponent: "95", "94.6", "12000". */
std::string PlainNumber(double value, int decimals)
{
    std::string text = FixedText(value, decimals);
    if (text.find('.') != std::string::npos)
    {
        text.erase(text.find_last_not_of('0') + 1);
        if (text.back() == '.') text.pop_back();
    }
    return text == "-0" ? std::string("0") : text;
}

/** @brief The decimals that show `digits` significant digits of `value`: none for a large number. */
int DecimalsFor(double value, int digits)
{
    if (value == 0.0 || !std::isfinite(value))
    {
        return 0;
    }
    int const magnitude = static_cast<int>(std::floor(std::log10(std::abs(value))));
    return std::clamp(digits - 1 - magnitude, 0, MostDecimals);
}

/** @brief The number a text of PlainNumber reads as, whatever the locale. */
double Shown(std::string const& text)
{
    double value = 0.0;
    std::from_chars(text.data(), text.data() + text.size(), value);
    return value;
}

/**
 * @brief The value of a condition that does not hold, written so that it never reads as holding.
 * @details Rounded as usual when that is still on the wrong side of the threshold as shown;
 *          else with one or two more decimals; else cut instead of rounded (94.9999 % is
 *          "94.9 %" of 95 %, never "95 %").
 * @param value The value, in the unit shown (a percentage for a share).
 * @param threshold The threshold, in the same unit.
 * @param atLeast True for ">=": the value is under its threshold. False for "<=": it is over.
 * @param decimals The decimals a value is usually written with.
 */
std::string ShortValue(double value, double threshold, bool atLeast, int decimals)
{
    // Compared as shown: what the reader sees is two texts.
    double const shownThreshold = Shown(PlainNumber(threshold, DecimalsFor(threshold, ThresholdDigits)));
    auto const stillShort = [&](std::string const& text) {
        return atLeast ? Shown(text) < shownThreshold : Shown(text) > shownThreshold;
    };
    bool const really = atLeast ? value < threshold : value > threshold;
    std::string const usual = PlainNumber(value, decimals);
    if (!really || !std::isfinite(threshold) || stillShort(usual))
    {
        return usual;
    }
    for (int more = 1; more <= FurtherDecimals && decimals + more <= MostDecimals; ++more)
    {
        if (std::string text = PlainNumber(value, decimals + more); stillShort(text)) return text;
    }
    for (int kept = std::min(decimals + 1, MostDecimals); kept <= MostDecimals; ++kept)
    {
        double const scale = std::pow(10.0, kept);
        double const cut = (atLeast ? std::floor(value * scale) : std::ceil(value * scale)) / scale;
        if (std::string text = PlainNumber(cut, kept); stillShort(text)) return text;
    }
    return usual;
}

/** @brief The value and the threshold of a condition, as texts with their unit. */
struct ConditionTexts final
{
    std::string value;
    std::string limit;
    /** @brief The threshold is a least value; else it is not to be exceeded. */
    bool atLeast = true;
};

ConditionTexts TextsOf(runtime::EvaluationGate const& condition)
{
    bool const share = IsShare(condition);
    double const scale = share ? Percent : 1.0;
    char const* const unit = share ? " %" : "";
    bool const atLeast = condition.comparison == ">=";
    double const threshold = condition.threshold * scale;
    double const measured = condition.value * scale;
    // A metric that never applied is not a number to show.
    std::string const limit = std::isfinite(threshold) ? PlainNumber(threshold, DecimalsFor(threshold, ThresholdDigits)) + unit
                                                      : std::string("n/a");
    std::string const value = std::isfinite(measured)
        ? ShortValue(measured, threshold, atLeast, share ? 0 : DecimalsFor(measured, ConditionDigits)) + unit : std::string("n/a");
    return {value, limit, atLeast};
}

/** @brief "at 40 % of 95 %", "at 30 %, over the limit of 10 %": how far a condition that does not hold is. */
std::string Distance(runtime::EvaluationGate const& condition)
{
    ConditionTexts const texts = TextsOf(condition);
    return texts.atLeast ? "at " + texts.value + " of " + texts.limit : "at " + texts.value + ", over the limit of " + texts.limit;
}

/** @brief A metric in plain words: "crash.rate" reads "Crash", "mean_length" reads "Mean episode length". */
std::string PlainMetric(std::string name)
{
    if (std::string_view const builtIn = BuiltInMetricTitle(name); !builtIn.empty()) return std::string(builtIn);
    for (std::string_view const ending : {".rate", "_rate", ".mean", "_mean"})
    {
        if (name.size() > ending.size() && name.compare(name.size() - ending.size(), ending.size(), ending) == 0)
        {
            name.erase(name.size() - ending.size());
            break;
        }
    }
    for (char& letter : name)
        if (letter == '_' || letter == '.') letter = ' ';
    if (!name.empty() && name[0] >= 'a' && name[0] <= 'z') name[0] = static_cast<char>(name[0] - 'a' + 'A');
    return name;
}

bool Reached(runtime::EvaluationRecord const& campaign)
{
    return campaign.passed && (campaign.goal.empty() || campaign.goalReached);
}

/** @brief Whether `suite` names a goal this journal holds no test of: it is the one of another run, and says nothing of this one. */
bool NeverTested(runtime::RunLog const& log, std::string const& suite)
{
    return !suite.empty() && std::none_of(log.evaluations.begin(), log.evaluations.end(),
        [&suite](runtime::EvaluationRecord const& campaign) { return campaign.suite == suite; });
}

/** @brief How far `campaign` is from passing with its goal; empty when it does. */
std::string ShortfallOf(runtime::EvaluationRecord const& campaign)
{
    if (Reached(campaign))
    {
        return {};
    }
    std::string const name = "'" + campaign.suite + "'";
    std::size_t const conditions = campaign.gates.size() + campaign.goal.size();
    for (std::vector<runtime::EvaluationGate> const* group : {&campaign.gates, &campaign.goal})
    {
        for (runtime::EvaluationGate const& condition : *group)
        {
            if (!condition.passed)
            {
                return name + " " + Distance(condition) + (conditions > 1 ? " (" + condition.metric + ")" : std::string());
            }
        }
    }
    return name + " did not pass";
}

} // namespace

std::string GoalShortfall(runtime::RunLog const& log, std::string const& suite)
{
    if (log.evaluations.empty() || log.updates.empty())
    {
        return {};
    }
    // A training ends on a campaign of each suite it runs: an older one is of another run, or of a suite since taken off.
    std::uint64_t const last = log.updates.back().update;
    for (runtime::EvaluationRecord const& campaign : log.evaluations)
    {
        if (campaign.update != last || (!suite.empty() && campaign.suite != suite))
        {
            continue;
        }
        if (std::string shortfall = ShortfallOf(campaign); !shortfall.empty())
        {
            return shortfall;
        }
    }
    return {};
}

std::optional<GoalStanding> StandingOnGoal(runtime::RunLog const& log, std::string const& suite)
{
    if (NeverTested(log, suite)) return StandingOnGoal(log);
    auto const asked = [&suite](runtime::EvaluationRecord const& campaign) { return suite.empty() || campaign.suite == suite; };
    auto const latest = std::find_if(log.evaluations.rbegin(), log.evaluations.rend(), asked);
    if (latest == log.evaluations.rend())
    {
        return std::nullopt;
    }
    // The tests of one update belong together: the one that is missed is the one to read.
    std::uint64_t const last = latest->update;
    runtime::EvaluationRecord const* read = nullptr;
    for (runtime::EvaluationRecord const& campaign : log.evaluations)
    {
        if (campaign.update != last || !asked(campaign) || campaign.gates.size() + campaign.goal.size() == 0) continue;
        if (read == nullptr || (Reached(*read) && !Reached(campaign))) read = &campaign;
    }
    if (read == nullptr)
    {
        return std::nullopt;
    }
    std::vector<runtime::EvaluationGate> conditions = read->gates;
    conditions.insert(conditions.end(), read->goal.begin(), read->goal.end());
    auto const missed = std::find_if(conditions.begin(), conditions.end(), [](runtime::EvaluationGate const& condition) { return !condition.passed; });
    runtime::EvaluationGate const& condition = missed != conditions.end() ? *missed : conditions.front();
    ConditionTexts const texts = TextsOf(condition);
    return GoalStanding{PlainMetric(condition.metric), texts.value, (texts.atLeast ? "goal " : "goal at most ") + texts.limit,
        Reached(*read), read->suite, last};
}

RunSummary SummariseEndedRun(std::vector<HealthCard> const& cards, runtime::RunLog const& log, bool assistantHasLeads,
    RunGoal const& goal)
{
    if (NeverTested(log, goal.suite)) return SummariseEndedRun(cards, log, assistantHasLeads, {{}, goal.curriculumCompleted});
    RunSummary summary = SummariseRun(cards);
    bool const curriculumCompleted = goal.curriculumCompleted;
    std::string const shortfall = GoalShortfall(log, goal.suite);
    if (shortfall.empty())
    {
        std::optional<GoalStanding> const test = StandingOnGoal(log, goal.suite);
        if (!test || !test->reached || log.updates.empty() || test->update != log.updates.back().update) return summary;
        // Passed in a stage of a curriculum that has others: the goal is at its end, unless this suite is the one that ends the run.
        if (goal.suite.empty() && !log.updates.back().stage.empty() && !curriculumCompleted) return summary;
        // The goal is what the run was for: reached, how the return moves no longer matters. What the checks found still does.
        bool const diagnosed = OverallHealth(cards) != Health::Good;
        summary.sentence = "'" + test->suite + "' passed at the last update." + (diagnosed ? " " + summary.headline : std::string());
        summary.headline = "Goal reached.";
        summary.health = Health::Good;
        return summary;
    }
    // The goal is what the run was for: missed, it is said first, and what the checks found follows.
    bool const green = OverallHealth(cards) == Health::Good && cards.front().health == Health::Good;
    if (!green)
    {
        // A card to look at is named, and keeps its detail; a run too short for a trend says what it needs.
        bool const diagnosed = OverallHealth(cards) != Health::Good;
        summary.sentence = shortfall + ". " + (diagnosed ? summary.headline : summary.sentence);
    }
    else if (cards.front().metric == AgreementMetric)
    {
        summary.sentence = shortfall + ", though the copy decides like its teacher: the teacher itself may not reach it.";
    }
    else if (cards.front().trend == Trend::Up)
    {
        summary.sentence = shortfall + ". The return was still rising: "
            + (curriculumCompleted ? "add a stage to the curriculum, or switch it off, to train longer." : "train longer.");
    }
    else if (std::string const reason = assistantHasLeads || curriculumCompleted ? std::string() : WhyNotJudged(log); !reason.empty())
    {
        // The assistant says the same: nothing in these updates tells why the return does not rise.
        summary.sentence = shortfall + ". " + reason;
    }
    else
    {
        // Without a lead the assistant only sends back to the evaluations: the next thing to check is said here.
        bool const unclear = cards.front().withinNoise;
        summary.sentence = shortfall + (unclear ? ", and the return has no clear rise: " : ", and the return no longer rises: ")
            + (assistantHasLeads ? "the Learning assistant gives possible reasons."
                    : std::string(unclear && !curriculumCompleted ? "train longer, or " : "") + "check that the rewards pay for the goal.");
    }
    summary.health = summary.health == Health::Problem ? Health::Problem : Health::Watch;
    summary.headline = "Goal not reached.";
    return summary;
}

std::vector<LearningQuestion> LearningQuestions(runtime::RunLog const& log)
{
    std::vector<LearningQuestion> questions;
    if (IsImitationJournal(log)) return CopyQuestions(log);
    // Nothing is learned yet: there is nothing to judge.
    if (FillsItsMemory(log)) return questions;
    for (auto const& question : {PaceQuestion(log), ExplorationQuestion(log), CriticQuestion(log)})
    {
        if (question)
        {
            questions.push_back(*question);
        }
    }
    return questions;
}

} // namespace ppokit::editor
