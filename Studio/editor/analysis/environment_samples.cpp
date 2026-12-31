// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#include "ppokit/editor/environment_samples.hpp"

#include <algorithm>
#include <cmath>

namespace ppokit::editor {
namespace {

// One quiet episode or one move against a wall says little about a game.
constexpr std::size_t MinimumEpisodes = 4;
constexpr std::size_t MinimumTrials = 4;
constexpr float LargeMagnitude = 1000.F;

std::string Name(schema::ObservationGroup const& group, std::size_t index)
{
    if (group.featureNames.empty()) return group.name + "[" + std::to_string(index) + "]";
    std::string const& field = group.featureNames[index % group.features];
    if (!group.isSet) return field;
    return group.name + "[" + std::to_string(index / group.features) + "]." + field;
}

} // namespace

PlayRows::PlayRows(schema::TaskSchema const& task, std::size_t worldSize)
    : observation(task.maximumAgents * task.observation.size), available(task.maximumAgents),
      world(task.maximumAgents * worldSize), rewards(task.maximumAgents),
      channels(task.maximumAgents * task.rewards.size())
{
}

EnvironmentSamples::EnvironmentSamples(schema::TaskSchema const& task)
    : task_(task), observations_(task.observation.size), unchanged_(task.actionSize), effective_(task.actionSize)
{
}

bool EnvironmentSamples::CompareEpisode(std::size_t episode) const
{
    // At most 12 pairs per component. Short games get several trials on their very first move.
    return !unstable_ && (episode < 2 * MinimumEpisodes || (episode / 24 < task_.actionSize
        && std::find(effective_.begin(), effective_.end(), false) != effective_.end()));
}

void EnvironmentSamples::BeginEpisode(std::size_t episode)
{
    episode_ = episode;
    changed_.reset();
}

std::size_t EnvironmentSamples::FirstSeat() const
{
    return episode_ / 2 / task_.actionSize % task_.maximumAgents;
}

bool EnvironmentSamples::TryChange(std::size_t step, std::size_t axis) const
{
    if (changed_ || episode_ % 2 == 0 || effective_[axis] || (episode_ / 2) % task_.actionSize != axis) return false;
    std::size_t const trial = episode_ / 2 / task_.actionSize;
    return step >= (trial < MinimumTrials ? 0 : trial - MinimumTrials + 1);
}

void EnvironmentSamples::Problem(std::string const& signal)
{
    failed_ = true;
    if (std::none_of(report_.findings.begin(), report_.findings.end(),
            [&](EnvironmentFinding const& issue) { return issue.problem && issue.signal == signal; }))
        report_.findings.push_back({true, signal, "Not a finite number. Check how the game calculates it."});
}

bool EnvironmentSamples::Observe(PlayRows const& rows, PlayRows const* other,
    std::vector<std::uint8_t> const* acting, bool differentEnd)
{
    std::string difference;
    if (acting) ++report_.steps;
    for (std::size_t agent = 0; agent < task_.maximumAgents; ++agent)
    {
        if (other && rows.available[agent] != other->available[agent]) difference = "Agent presence";
        if (rows.available[agent] || (other && other->available[agent]))
        {
            for (auto const& group : task_.observation.groups)
            {
                for (std::size_t i = 0; i < group.Size(); ++i)
                {
                    std::size_t const index = group.offset + i;
                    std::size_t const slot = agent * task_.observation.size + index;
                    float const value = rows.observation[slot];
                    if (other && other->available[agent] && !std::isfinite(other->observation[slot])) Problem(Name(group, i));
                    if (!rows.available[agent]) continue;
                    if (!std::isfinite(value)) Problem(Name(group, i));
                    if (other && other->available[agent])
                    {
                        if (difference.empty() && other->observation[slot] != value) difference = Name(group, i);
                    }
                    Range& range = observations_[index];
                    if (!range.seen) range.first = value;
                    range.seen = true;
                    range.varies |= value != range.first;
                    range.large |= std::abs(value) > LargeMagnitude;
                }
            }
        }
        // Step pays the agents that acted, including one lost on this very step.
        if (!acting || !(*acting)[agent]) continue;
        bool brokenChannel = false;
        for (std::size_t i = 0; i < task_.rewards.size(); ++i)
        {
            std::size_t const slot = agent * task_.rewards.size() + i;
            if (!std::isfinite(rows.channels[slot]) || (other && !std::isfinite(other->channels[slot])))
            {
                Problem(task_.rewards[i].name);
                brokenChannel = true;
            }
            if (other && difference.empty() && rows.channels[slot] != other->channels[slot])
                difference = task_.rewards[i].name;
        }
        if (!brokenChannel && (!std::isfinite(rows.rewards[agent]) || (other && !std::isfinite(other->rewards[agent]))))
            Problem("Total reward");
        if (other && difference.empty() && rows.rewards[agent] != other->rewards[agent]) difference = "Total reward";
    }
    if (failed_ || !other) return false;
    if (differentEnd && difference.empty()) difference = "Episode end";
    if (difference.empty()) return true;
    if (changed_) effective_[*changed_] = true;
    else
    {
        unstable_ = true;
        report_.findings.push_back({false, difference, "Different with the same seed and actions. Check the game's random choices."});
    }
    return false;
}

void EnvironmentSamples::FinishEpisode()
{
    if (changed_ && !effective_[*changed_]) ++unchanged_[*changed_];
}

EnvironmentReport EnvironmentSamples::Result(RewardProbe const& probe)
{
    report_.episodes = probe.episodes;
    if (failed_) return report_;
    report_.insufficient = probe.episodes < MinimumEpisodes;
    if (report_.insufficient) return report_;
    for (auto const& group : task_.observation.groups)
    {
        auto const& normalization = group.normalization;
        for (std::size_t i = 0; i < group.Size(); ++i)
        {
            Range const& range = observations_[group.offset + i];
            if (!range.seen) continue;
            // A member of a set that is there in every game: its presence flag has no reason to change.
            bool const alwaysThere = group.maskFeature && i % group.features == *group.maskFeature && range.first == 1.F;
            if (!range.varies && !alwaysThere)
                report_.findings.push_back({false, Name(group, i), "Never changed. Check where the game updates it."});
            if (range.large && (normalization.mode == core::ObservationNormalization::None
                || (!normalization.excluded.empty() && normalization.excluded[i % group.features])))
                report_.findings.push_back({false, Name(group, i), "Very large. Check the units or normalize this observation."});
        }
    }
    if (!unstable_)
    {
        for (auto const& group : task_.actions)
        {
            for (std::size_t i = 0; i < group.Size(); ++i)
            {
                std::size_t const axis = group.offset + i;
                if (effective_[axis]) continue;
                if (unchanged_[axis] < MinimumTrials) report_.insufficient = true;
                else report_.findings.push_back({false, group.componentNames[i],
                    "No effect in these games. Check where the game uses this action."});
            }
        }
    }
    for (RewardSample const& sample : probe.channels)
        if (!sample.given) report_.findings.push_back({false, sample.name, "Never received. Check when the game gives it."});
    return report_;
}

} // namespace ppokit::editor
