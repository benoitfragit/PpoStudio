// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#include "ppokit/editor/run_assistant.hpp"

#include "ppokit/editor/number_text.hpp"
#include "ppokit/editor/probe_series.hpp"
#include "ppokit/editor/run_compare.hpp"

#include "learned_stage.hpp"
#include "learning_plateau.hpp"
#include "sac_journal.hpp"

#include "ppokit/editor/imitation_progress.hpp"

#include <algorithm>
#include <cmath>
#include <set>

namespace ppokit::editor {
namespace {
constexpr auto Span = HealthWindow + TrendDistance;
/** @brief Explained variance up to which the critic does no better than a constant. */
constexpr double UselessFit = .01;
/** @brief Share of the first action deviation that counts as narrow. */
constexpr double NarrowedSpread = .5;
/** @brief Fall of a continuous entropy, summed over the action dimensions, that counts as narrow. */
constexpr double NarrowedNats = 1;

std::optional<double> Sample(runtime::NamedValues const& values, std::string const& name)
{
    std::optional<double> sample;
    for (auto const& [key, value] : values)
    {
        if (key != name) continue;
        if (sample || !std::isfinite(value)) return {};
        sample = value;
    }
    return sample;
}

struct Window final
{
    std::string range;
    double mean = 0;
    double pooled = 0;
};

Window Returns(runtime::UpdateRecord const* first)
{
    Window result;
    result.range = std::to_string(first->update) + "-" + std::to_string(first[HealthWindow - 1].update);
    double episodes = 0;
    for (std::size_t i = 0; i < HealthWindow; ++i)
    {
        auto const& rewards = first[i].rewards;
        result.mean += rewards.episodeReturnMean;
        result.pooled += rewards.episodeReturnMean * static_cast<double>(rewards.episodes);
        episodes += static_cast<double>(rewards.episodes);
    }
    result.mean /= HealthWindow;
    result.pooled /= episodes;
    return result;
}

/** @brief Whether the last updates can be compared. With rehearsals left out, WithoutRehearsals saw to the missing ones. */
bool Complete(runtime::RunLog const& log, bool rehearsed)
{
    if (log.updates.size() < Span) return false;
    auto const first = log.updates.end() - Span;
    std::uint64_t previous = 0;
    for (auto const& row : log.updates)
    {
        if (row.update <= previous) return false;
        previous = row.update;
    }
    if (!rehearsed && log.updates.back().update - first->update != Span - 1) return false;
    std::vector<double> weights;
    std::set<std::string> names;
    for (auto const& channel : log.header.channels)
    {
        if (!names.insert(channel.name).second || !std::isfinite(channel.weight)) return false;
        weights.push_back(channel.weight);
    }
    previous = 0;
    for (auto const& change : log.weightChanges)
    {
        if (change.fromUpdate <= previous || change.previous != weights || change.weights.size() != weights.size()
            || (change.fromUpdate >= first->update && change.fromUpdate <= log.updates.back().update)) return false;
        for (auto weight : change.weights)
            if (!std::isfinite(weight)) return false;
        previous = change.fromUpdate;
        weights = change.weights;
    }
    for (auto it = first; it != log.updates.end(); ++it)
    {
        auto const& rewards = it->rewards;
        if (!rewards.steps || !rewards.episodes || !std::isfinite(rewards.episodeReturnMean)) return false;
        for (auto const& channel : rewards.channels)
            if (channel.nonFinite || !std::isfinite(channel.stepMean) || !std::isfinite(channel.episodeMean)
                || !std::isfinite(channel.weightedStepMean)) return false;
        std::set<std::string> metrics;
        for (auto const& [name, value] : it->ppo)
            if (!metrics.insert(name).second || !std::isfinite(value)
                || ((name == "learnable_rows" || name == "critic_rows") && value <= 0)) return false;
    }
    return true;
}

/** @brief A channel that costs the same at every step (a time penalty) only tells how long episodes last. */
std::vector<bool> TimePenalties(runtime::RunLog const& log)
{
    std::vector<bool> penalty(log.header.channels.size(), true);
    for (auto it = log.updates.end() - Span; it != log.updates.end(); ++it)
        for (std::size_t i = 0; i < penalty.size(); ++i)
        {
            if (i >= it->rewards.channels.size()) return std::vector<bool>(penalty.size());
            auto const& channel = it->rewards.channels[i];
            penalty[i] = penalty[i] && channel.stepMinimum == channel.stepMaximum && channel.stepMaximum < 0
                && channel.activeShare == 1;
        }
    return penalty;
}

/**
 * @brief The proof that rewards are rare, or empty.
 * @param stalled Admits other returns than zero: a stuck gate then tells rare feedback from a solved task.
 */
std::string Sparse(runtime::RunLog const& log, bool stalled)
{
    if (log.header.channels.empty()) return {};
    auto const penalty = stalled ? TimePenalties(log) : std::vector<bool>(log.header.channels.size());
    std::string excluded;
    for (std::size_t i = 0; i < penalty.size(); ++i)
        if (penalty[i]) excluded += (excluded.empty() ? "" : ", ") + log.header.channels[i].name;
    if (std::all_of(penalty.begin(), penalty.end(), [](bool skipped) { return skipped; })) return {};
    for (auto it = log.updates.end() - Span; it != log.updates.end(); ++it)
    {
        auto const& rewards = it->rewards;
        if (!rewards.analyzed || rewards.channels.size() != log.header.channels.size()
            || (!stalled && rewards.episodeReturnMean != 0) || rewards.steps < 100) return {};
        // The sum bounds the fraction of steps with any active channel, even without joint counts.
        double bound = 0;
        for (std::size_t i = 0; i < rewards.channels.size(); ++i)
        {
            if (penalty[i]) continue;
            auto const& channel = rewards.channels[i];
            if (!(channel.activeShare >= 0 && channel.activeShare <= .01)) return {};
            bound += channel.activeShare;
        }
        if (bound > .01) return {};
    }
    return (excluded.empty() ? "Weighted channels" : "Apart from the constant penalty " + excluded + ", weighted channels")
        + std::string(" together active on at most 1% of steps per update across all 15 updates. ");
}

std::string Show(double value) { return GeneralText(value, 6); }

/** @brief One statistic over the first and last HealthWindow updates of the journal. */
struct Extremes final
{
    double first = 0;
    double recent = 0;
    double recentMaximum = 0;
    double recentMinimum = 0;
};

/** @brief Nothing when an update lacks a finite sample. `recent` points to the last HealthWindow updates judged. */
std::optional<Extremes> SinceStart(runtime::RunLog const& log, runtime::UpdateRecord const* recent, std::string const& name)
{
    Extremes result;
    for (std::size_t i = 0; i < HealthWindow; ++i)
    {
        auto const old = Sample(log.updates[i].ppo, name);
        auto const now = Sample(recent[i].ppo, name);
        if (!old || !now) return {};
        result.first += *old / HealthWindow;
        result.recent += *now / HealthWindow;
        result.recentMaximum = i ? std::max(result.recentMaximum, *now) : *now;
        result.recentMinimum = i ? std::min(result.recentMinimum, *now) : *now;
    }
    return result;
}

/**
 * @brief How far the action distribution narrowed since the journal began, or empty.
 * @details The spread is read directly when it is journaled (teams). Otherwise only a
 * negative entropy proves continuous actions: an entropy of categories has a floor at zero.
 */
std::string Narrowed(runtime::RunLog const& log, runtime::UpdateRecord const* recent)
{
    auto const change = [&](std::string const& what, Extremes const& values, std::string const& unit) {
        return what + " " + Show(values.first) + unit + " over updates " + std::to_string(log.updates.front().update)
            + "-" + std::to_string(log.updates[HealthWindow - 1].update) + ", " + Show(values.recent) + unit
            + " over updates " + std::to_string(recent->update) + "-" + std::to_string(recent[HealthWindow - 1].update) + ".";
    };
    auto const spread = SinceStart(log, recent, "action_std_mean");
    if (spread && spread->recentMinimum > 0)
        return spread->recentMaximum <= NarrowedSpread * spread->first
            ? change("Mean action deviation", *spread, "") : "";
    auto const entropy = SinceStart(log, recent, "entropy");
    if (!entropy) return {};
    bool const continuous = entropy->recentMaximum < 0 && entropy->first - entropy->recentMaximum >= NarrowedNats;
    bool const categories = entropy->first >= .1 && entropy->recentMinimum >= 0 && entropy->recentMaximum <= .01;
    return continuous || categories ? change("Entropy", *entropy, " nats") : "";
}

/** @brief Every update of the window satisfies `accept`, for a statistic each one journals. */
template<typename Accept>
bool Throughout(runtime::UpdateRecord const* first, std::string const& name, Accept accept)
{
    return std::all_of(first, first + Span, [&](auto const& row) {
        auto const value = Sample(row.ppo, name);
        return value && accept(*value);
    });
}

double WindowMean(runtime::UpdateRecord const* first, std::string const& name)
{
    double sum = 0;
    for (std::size_t i = 0; i < Span; ++i) sum += Sample(first[i].ppo, name).value_or(0);
    return sum / Span;
}

/** @brief Leads only a proved plateau supports. `evidence` states the returns and the stuck gate. */
void PlateauLeads(runtime::RunLog const& log, runtime::UpdateRecord const* first, std::string const& evidence,
    std::vector<std::string>& findings)
{
    // Exactly zero means targets without variation, which says nothing about the critic.
    bool const critic = Sample(first->ppo, "clip_fraction").has_value(); // DQN trains none
    if (critic && Throughout(first, "explained_variance", [](double fit) { return fit <= UselessFit && fit != 0; }))
        findings.push_back("Critic explains nothing." + evidence + "Explained variance at most " + Show(UselessFit)
            + " at each of the 15 updates, mean " + Show(WindowMean(first, "explained_variance"))
            + ". Test: vary only the critic rate, both up and down, in paired restarts, and check the scale of the "
              "returns. An unchanged score with a better fit weakens this lead.");
    // The entropy of SAC is held by its temperature: an entropy bonus is no setting of it.
    if (auto const narrowed = IsSacJournal(log) ? std::string() : Narrowed(log, first + TrendDistance); !narrowed.empty())
        findings.push_back("Narrow action distribution may limit exploration." + evidence + narrowed
            + " A run that succeeds narrows too. Test: restart from the same checkpoint with a higher entropy "
              "coefficient or minimum deviation, on paired seeds. No gain on held-out seeds weakens this lead.");
    auto const target = Sample(log.header.settings, "target_kl");
    if (target && *target > 0
        && Throughout(first, "approx_kl", [&](double kl) { return kl >= 0 && kl < SmallKlShare * *target; })
        && Throughout(first, "clip_fraction", [](double clip) { return clip >= 0 && clip < .01; })
        && Throughout(first, "effective_actor_learning_rate", [](double rate) { return rate > 0; }))
        findings.push_back("Actor updates may be too small." + evidence + "Mean KL " + Show(WindowMean(first, "approx_kl"))
            + " (target " + Show(*target) + "), clip fraction below 0.01 at each of the 15 updates, last rate "
            + Show(*Sample(first[Span - 1].ppo, "effective_actor_learning_rate"))
            + ". Test: raise only the actor rate in paired restarts. A larger KL without a better score on held-out "
              "seeds weakens this lead.");
}

bool InvalidMeasurement(runtime::BlockProbe const& block)
{
    return block.hasGradient && block.samples != 0
        && (!std::isfinite(block.mean) || !std::isfinite(block.minimum) || !std::isfinite(block.maximum)
            || !std::isfinite(block.deviation) || block.deviation < 0 || !std::isfinite(block.gradientNorm)
            || block.gradientNorm < 0 || !(block.deadShare >= 0 && block.deadShare <= 1)
            || !(block.saturatedShare >= 0 && block.saturatedShare <= 1));
}

} // namespace

runtime::ProbeRecord const* RecentCriticProbe(runtime::RunLog const& log, std::vector<HealthCard> const& cards)
{
    if (log.probes.empty() || !HasComparableCriticDrop(log, cards))
    {
        return {};
    }
    auto const probe = std::find_if(log.probes.rbegin(), log.probes.rend(),
        [](auto const& record) { return record.network == "critic"; });
    auto const last = log.updates.back().update;
    if (probe == log.probes.rend() || probe->update > last || last - probe->update >= HealthWindow
        || std::any_of(probe->blocks.begin(), probe->blocks.end(), InvalidMeasurement))
    {
        return {};
    }
    std::uint64_t previous = 0;
    for (auto const& record : log.probes)
    {
        if (record.network != "critic") continue;
        if (record.update <= previous) return nullptr;
        previous = record.update;
    }
    std::set<std::string> blocks;
    for (auto const& block : probe->blocks)
        if (!blocks.insert(block.block).second) return nullptr;
    return &*probe;
}

std::vector<std::string> LearningAssistant(runtime::RunLog const& log, std::vector<HealthCard> const& cards,
    std::vector<LearningQuestion> const& questions)
{
    // With rehearsals, the updates of the stage being learned are the ones that compare.
    auto const learned = WithoutRehearsals(log);
    auto const& judged = learned ? learned->log : log;
    if (cards.empty() || !Complete(judged, learned.has_value())) return {};
    auto const* first = judged.updates.data() + (judged.updates.size() - Span);
    auto const* recent = first + TrendDistance;
    auto const before = Returns(first);
    auto const after = Returns(recent);
    if (!std::isfinite(before.mean) || !std::isfinite(after.mean)
        || !std::isfinite(before.pooled) || !std::isfinite(after.pooled)) return {};
    bool const falling = cards.front().trend == Trend::Down && before.pooled > after.pooled;
    auto evidence = " Mean update return " + (learned ? "at stage '" + first->stage + "' " : "") + before.range + " = " + Show(before.mean)
        + ", " + after.range + " = " + Show(after.mean) + ". ";
    std::size_t transitions = 0;
    std::size_t boundary = 0;
    for (std::size_t i = 1; i < Span; ++i)
        if (first[i].stage != first[i - 1].stage)
        {
            ++transitions;
            boundary = i;
        }
    if (transitions)
    {
        if (!falling || transitions != 1 || boundary < HealthWindow || boundary > TrendDistance
            || first->stage.empty() || recent->stage.empty()) return {};
        return {"Curriculum step may be too hard. " + first->stage + " to " + recent->stage
            + " at update " + std::to_string(first[boundary].update) + "." + evidence
            + "Scores across stages may use different scales. Test: evaluate the same frozen policy on both stages "
              "with paired seeds and a common success criterion. Similar success weakens this hypothesis."};
    }

    // A flat return alone may be a finished run: only a suite that keeps failing makes it a plateau.
    auto const stalled = cards.front().trend != Trend::Flat ? std::nullopt
        : StalledGate(log, learned ? std::optional(learned->since) : std::nullopt);
    if (stalled) evidence += *stalled + " ";
    std::vector<std::string> findings;
    if (falling || stalled)
    {
        if (auto const* probe = IsSacJournal(log) ? nullptr : RecentCriticProbe(log, cards))
        {
            double fit = 0;
            for (std::size_t i = 0; i < HealthWindow; ++i) fit += *Sample(recent[i].ppo, "explained_variance");
            for (auto const& block : probe->blocks)
            {
                if (!HasSaturatedOutputs(block)) continue;
                findings.push_back("Critic saturation may impair fit." + evidence + "Recent mean explained variance "
                    + Show(fit / HealthWindow) + ". Probe update " + std::to_string(probe->update) + ". "
                    + block.block + " share at |x| >= 0.99: " + Show(block.saturatedShare)
                    + ". Test: compare that block on fixed inputs across checkpoints. "
                      "Normal spread with persistent poor fit weakens this lead.");
                break;
            }
        }
        auto const target = Sample(log.header.settings, "target_kl");
        bool pace = target && *target > 0 && std::any_of(questions.begin(), questions.end(), [](auto const& q) {
            return q.setting == "actor_learning_rate" && q.health == Health::Problem;
        });
        double minKl = 0, minClip = 0, rate = 0;
        for (std::size_t i = 0; pace && i < HealthWindow; ++i)
        {
            auto const& values = recent[i].ppo;
            double const kl = Sample(values, "approx_kl").value_or(0);
            double const clip = Sample(values, "clip_fraction").value_or(0);
            double const lr = Sample(values, "effective_actor_learning_rate").value_or(0);
            if (!i) rate = lr;
            pace = kl > 2 * *target && clip > .3 && clip <= 1 && lr > 0 && lr == rate;
            minKl = i ? std::min(minKl, kl) : kl;
            minClip = i ? std::min(minClip, clip) : clip;
        }
        if (pace)
            findings.push_back("Learning rate may be too high." + evidence + "Recent rate " + Show(rate)
                + ", minimum KL " + Show(minKl) + " (target " + Show(*target) + "), minimum clip fraction "
                + Show(minClip) + ". Test: lower only the actor rate in paired restarts. Look for lower KL "
                  "and recovery on held-out seeds. Check advantage outliers if neither improves.");
    }
    // Rehearsals leave that question without an answer: what follows reads the updates of the stage alone.
    bool collapse = !IsSacJournal(log) && (learned || std::any_of(questions.begin(), questions.end(), [](auto const& q) {
        return q.technical == "entropy" && q.health == Health::Watch;
    }));
    // MAPPO journals zero for categorical-only policies. Differential entropy has no zero floor.
    for (std::size_t i = 0; collapse && i < Span; ++i)
        if (Sample(first[i].ppo, "action_std_mean").value_or(0) != 0) collapse = false;
    for (std::size_t i = 0; collapse && i < HealthWindow; ++i)
    {
        auto const old = Sample(first[i].ppo, "entropy");
        auto const now = Sample(recent[i].ppo, "entropy");
        collapse = old && now && *old >= .1 && *now >= 0 && *now <= .01;
    }
    if (collapse && !stalled && (falling || (before.pooled == 0 && after.pooled == 0)))
        findings.push_back("Entropy collapse may limit exploration." + evidence
            + "Every earlier entropy >= 0.1 nat, every recent entropy in [0, 0.01]. "
              "Test: compare sampled actions on fixed observations. Check legal actions and Gaussian spread. "
              "Diverse samples weaken this lead.");
    if (stalled) PlateauLeads(log, first, evidence, findings);
    if (auto const rare = Sparse(judged, stalled.has_value()); !rare.empty())
        findings.push_back("Sparse reward may leave little feedback." + evidence
            + rare + "Test: replay a known success and a failure. Check raw events, weights and returned rewards. "
              "Frequent distinct feedback weakens this lead.");
    return findings;
}

namespace {

/**
 * @brief Why an absence of findings says nothing about this run, or empty when its last updates were screened.
 * @param log The updates judged: without the rehearsals when `ofStage` (" of stage 'fast'") names the stage being learned.
 */
std::string WhyNotJudged(runtime::RunLog const& log, std::string const& ofStage)
{
    std::string const span = std::to_string(Span);
    if (log.updates.size() < Span)
        return "It needs " + span + " updates" + ofStage + " and this run has " + std::to_string(log.updates.size()) + ": train longer.";
    auto const first = log.updates.end() - Span;
    if (std::any_of(first, log.updates.end(), [](auto const& row) { return row.rewards.episodes == 0; }))
        return "No episode ended during some of the last " + span + " updates: train longer, or make the episodes "
               "shorter than an update.";
    if (std::any_of(first, log.updates.end(), [](auto const& row) { return Sample(row.ppo, "learnable_rows") == 0.0; }))
        return "No agent could act during some of the last " + span + " updates: train longer.";
    if (std::any_of(log.weightChanges.begin(), log.weightChanges.end(),
            [&](auto const& change) { return change.fromUpdate >= first->update; }))
        return "The reward weights changed during the last " + span + " updates: train longer with these weights.";
    if (!Complete(log, !ofStage.empty()))
        return "Some values of the last " + span + " updates are missing or not finite. Training may have diverged: read "
               "the health verdicts, then try a lower learning rate from an earlier checkpoint.";
    if (std::any_of(first, log.updates.end(), [&](auto const& row) { return row.stage != first->stage; }))
        return "The curriculum stage changed during the last " + span + " updates: train longer.";
    return {};
}

/** @brief The stage being learned when rehearsals interrupt it, as the sentences name it: " of stage 'fast'". */
std::string OfStage(std::optional<LearnedStage> const& learned)
{
    return learned ? " of stage '" + learned->log.updates.back().stage + "'" : std::string{};
}

} // namespace

std::string WhyNotJudged(runtime::RunLog const& log)
{
    auto const learned = WithoutRehearsals(log);
    return WhyNotJudged(learned ? learned->log : log, OfStage(learned));
}

std::vector<std::string> AssistantText(runtime::RunLog const& log, std::vector<std::string> const& findings,
    RunComparison const* reference, std::string const& xray)
{
    if (IsImitationJournal(log))
    {
        std::vector<std::string> copy;
        if (!xray.empty()) copy.push_back(xray);
        return copy;
    }
    std::vector<std::string> lines{"Learning assistant"};
    if (auto const reason = findings.empty() ? WhyNotJudged(log) : std::string{}; !reason.empty())
        lines.push_back("Cannot judge this run yet. " + reason);
    else if (findings.empty())
        lines.push_back("No known problem pattern in the last " + std::to_string(Span) + " updates" + OfStage(WithoutRehearsals(log))
            + ". This does not prove that "
            "learning goes well: check the evaluation results.");
    else
        lines.emplace_back("Possible reasons why learning is not progressing. A pattern is not a proof: run the test "
                           "given with each one before changing a setting.");
    for (std::size_t i = 0; i < findings.size(); ++i)
        lines.push_back(std::to_string(i + 1) + ". " + findings[i]);
    if (reference && !reference->messages.empty())
        lines.push_back("Reference comparison: " + reference->messages.front());
    if (!xray.empty()) lines.push_back(xray);
    return lines;
}

} // namespace ppokit::editor
