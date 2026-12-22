#include "ppokit/editor/run_assistant.hpp"

#include "ppokit/editor/number_text.hpp"
#include "ppokit/editor/probe_series.hpp"
#include "ppokit/editor/run_compare.hpp"

#include <algorithm>
#include <cmath>
#include <set>

namespace ppokit::editor {
namespace {
constexpr auto Span = HealthWindow + TrendDistance;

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

bool Complete(runtime::RunLog const& log)
{
    if (log.updates.size() < Span) return false;
    auto const first = log.updates.end() - Span;
    std::uint64_t previous = 0;
    for (auto const& row : log.updates)
    {
        if (row.update <= previous) return false;
        previous = row.update;
    }
    if (log.updates.back().update - first->update != Span - 1) return false;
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

bool Sparse(runtime::RunLog const& log)
{
    if (log.header.channels.empty()) return false;
    for (auto it = log.updates.end() - Span; it != log.updates.end(); ++it)
    {
        auto const& rewards = it->rewards;
        if (!rewards.analyzed || rewards.channels.size() != log.header.channels.size()
            || rewards.episodeReturnMean != 0 || rewards.steps < 100) return false;
        // The sum bounds the fraction of steps with any active channel, even without joint counts.
        double bound = 0;
        for (auto const& channel : rewards.channels)
        {
            if (!(channel.activeShare >= 0 && channel.activeShare <= .01)) return false;
            bound += channel.activeShare;
        }
        if (bound > .01) return false;
    }
    return true;
}

std::string Show(double value) { return GeneralText(value, 6); }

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
    if (cards.empty() || !Complete(log)) return {};
    auto const* first = log.updates.data() + (log.updates.size() - Span);
    auto const* recent = first + TrendDistance;
    auto const before = Returns(first);
    auto const after = Returns(recent);
    if (!std::isfinite(before.mean) || !std::isfinite(after.mean)
        || !std::isfinite(before.pooled) || !std::isfinite(after.pooled)) return {};
    bool const falling = cards.front().trend == Trend::Down && before.pooled > after.pooled;
    auto const evidence = " Mean update return " + before.range + " = " + Show(before.mean)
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

    std::vector<std::string> findings;
    if (falling)
    {
        if (auto const* probe = RecentCriticProbe(log, cards))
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
            findings.push_back("Actor learning rate may be too high." + evidence + "Recent rate " + Show(rate)
                + ", minimum KL " + Show(minKl) + " (target " + Show(*target) + "), minimum clip fraction "
                + Show(minClip) + ". Test: lower only the actor rate in paired restarts. Look for lower KL "
                  "and recovery on held-out seeds. Check advantage outliers if neither improves.");
    }
    bool collapse = std::any_of(questions.begin(), questions.end(), [](auto const& q) {
        return q.technical == "entropy" && q.health == Health::Watch;
    });
    // MAPPO journals zero for categorical-only policies. Differential entropy has no zero floor.
    for (std::size_t i = 0; collapse && i < Span; ++i)
        if (Sample(first[i].ppo, "action_std_mean").value_or(0) != 0) collapse = false;
    for (std::size_t i = 0; collapse && i < HealthWindow; ++i)
    {
        auto const old = Sample(first[i].ppo, "entropy");
        auto const now = Sample(recent[i].ppo, "entropy");
        collapse = old && now && *old >= .1 && *now >= 0 && *now <= .01;
    }
    if (collapse && (falling || (before.pooled == 0 && after.pooled == 0)))
        findings.push_back("Entropy collapse may limit exploration." + evidence
            + "Every earlier entropy >= 0.1 nat, every recent entropy in [0, 0.01]. "
              "Test: compare sampled actions on fixed observations. Check legal actions and Gaussian spread. "
              "Diverse samples weaken this lead.");
    if (Sparse(log))
        findings.push_back("Sparse reward may leave little feedback." + evidence
            + "Weighted channels together active on at most 1% of steps per update across all 15 updates. "
              "Test: replay a known success and a failure. Check raw events, weights and returned rewards. "
              "Frequent distinct feedback weakens this lead.");
    return findings;
}

std::vector<std::string> AssistantText(std::vector<std::string> const& findings, RunComparison const* reference,
    std::string const& xray)
{
    std::vector<std::string> lines{"Why isn't learning progressing?", "Correlation does not establish a cause."};
    if (findings.empty()) lines.emplace_back("Undetermined. No supported hypothesis in this window.");
    for (std::size_t i = 0; i < findings.size(); ++i)
        lines.push_back(std::to_string(i + 1) + ". " + findings[i]);
    if (reference && !reference->messages.empty())
        lines.push_back("Reference comparison: " + reference->messages.front());
    if (!xray.empty()) lines.push_back(xray);
    return lines;
}

} // namespace ppokit::editor
