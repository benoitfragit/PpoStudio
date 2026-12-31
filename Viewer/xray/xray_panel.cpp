// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file viewer/xray_panel.cpp
 * @brief The model of the decision X-ray panel: rows and curves, no graphics library.
 */
#include "xray_panel.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <stdexcept>

namespace ppokit::viewer {

namespace {

/** @brief A Bernoulli decision is one above this probability, as a recorded action is read. */
constexpr float DecidedAbove = 0.5F;
/** @brief Smallest scale of the signed bars: values within [-1, 1] keep their size on screen. */
constexpr double UnitScale = 1.0;

std::string Number(double value)
{
    char text[32];
    std::snprintf(text, sizeof(text), "%+.4g", value);
    return text;
}

std::string Share(double probability)
{
    char text[32];
    std::snprintf(text, sizeof(text), "%.1f %%", 100.0 * probability);
    return text;
}

/** @brief Largest magnitude of `count` values, at least UnitScale. */
double ScaleOf(float const* values, std::size_t count) noexcept
{
    double scale = UnitScale;
    for (std::size_t index = 0; index < count; ++index)
    {
        scale = std::max(scale, std::abs(static_cast<double>(values[index])));
    }
    return scale;
}

XrayPanelRow SignedRow(std::string label, double value, double scale)
{
    XrayPanelRow row;
    row.label = std::move(label);
    row.value = Number(value);
    row.bar = XrayBar::Signed;
    row.fraction = static_cast<float>(std::clamp(value / scale, -1.0, 1.0));
    return row;
}

/** @brief Label of value `index` of a group: its feature name, with the element for a set. */
std::string FeatureLabel(view::XrayGroup const& group, std::size_t index, bool showCoordinate)
{
    if (showCoordinate && group.capacity == 1)
    {
        std::string const coordinate = "[" + std::to_string(group.offset + index) + "]";
        return group.featureNames.empty() ? coordinate : coordinate + " " + group.featureNames[index];
    }
    std::size_t const feature = index % group.features;
    std::string const name =
        group.featureNames.empty() ? "[" + std::to_string(feature) + "]" : group.featureNames[feature];
    if (group.capacity == 1)
    {
        return name;
    }
    return std::to_string(index / group.features) + "." + name;
}

/** @brief One section per group of an input row, each value a signed bar. */
void AddGroups(std::vector<view::XrayGroup> const& groups, float const* values, char const* prefix,
    std::vector<XrayPanelSection>& sections, bool showCoordinates = false)
{
    for (view::XrayGroup const& group : groups)
    {
        XrayPanelSection section;
        section.title = prefix + group.name;
        float const* const first = values + group.offset;
        double const scale = ScaleOf(first, group.Size());
        for (std::size_t index = 0; index < group.Size(); ++index)
        {
            section.rows.push_back(SignedRow(FeatureLabel(group, index, showCoordinates), first[index], scale));
        }
        sections.push_back(std::move(section));
    }
}

void AddGaussians(view::Xray const& xray, float const* row, XrayPanelSection& section)
{
    view::XrayLayout const& layout = xray.layout;
    for (std::size_t component = 0; component < layout.gaussianSize; ++component)
    {
        double const mean = row[layout.GaussianMean() + component];
        double const deviation = std::exp(static_cast<double>(row[layout.GaussianLogStd() + component]));
        XrayPanelRow line = SignedRow(xray.header.action[xray.header.heads.gaussianAxes[component]], mean,
            std::max(UnitScale, std::abs(mean)));
        line.value = Number(mean) + " +/- " + Number(deviation).substr(1);
        section.rows.push_back(std::move(line));
    }
}

void AddBernoullis(view::Xray const& xray, float const* row, XrayPanelSection& section)
{
    view::XrayLayout const& layout = xray.layout;
    for (std::size_t component = 0; component < layout.bernoulliSize; ++component)
    {
        std::size_t const axis = xray.header.heads.bernoulliAxes[component];
        double const probability = 1.0 / (1.0 + std::exp(-static_cast<double>(row[layout.BernoulliLogit() + component])));
        XrayPanelRow line;
        line.label = "P(" + xray.header.action[axis] + ")";
        line.value = Share(probability);
        line.bar = XrayBar::Share;
        line.fraction = static_cast<float>(probability);
        line.chosen = row[layout.Action() + axis] > DecidedAbove;
        section.rows.push_back(std::move(line));
    }
}

void AddCategoricals(view::Xray const& xray, float const* row, XrayPanelSection& section)
{
    view::XrayLayout const& layout = xray.layout;
    std::vector<std::size_t> const offsets = view::XrayLayout::LogitOffsets(xray.header.heads);
    for (std::size_t component = 0; component < offsets.size(); ++component)
    {
        view::XrayCategorical const& categorical = xray.header.heads.categorical[component];
        float const* const mask =
            categorical.maskOffset ? row + view::XrayLayout::Observation + *categorical.maskOffset : nullptr;
        std::vector<double> const probabilities = view::CategoricalProbabilities(
            row + layout.CategoricalLogit() + offsets[component], mask, categorical.categories);
        float const taken = row[layout.Action() + categorical.axis];
        for (std::size_t category = 0; category < categorical.categories; ++category)
        {
            XrayPanelRow line;
            line.label = xray.header.action[categorical.axis] + " = " + std::to_string(category);
            line.value = Share(probabilities[category]);
            line.bar = XrayBar::Share;
            line.fraction = static_cast<float>(probabilities[category]);
            line.chosen = taken == static_cast<float>(category);
            section.rows.push_back(std::move(line));
        }
    }
}

XrayPanelSection DistributionOf(view::Xray const& xray, float const* row)
{
    XrayPanelSection section;
    section.title = XrayDistributionTitle;
    AddGaussians(xray, row, section);
    AddBernoullis(xray, row, section);
    AddCategoricals(xray, row, section);
    return section;
}

/**
 * @brief Recorded category's logit minus the largest other allowed logit.
 * A zero gap means a tie. This measures the scores only, since X-ray v1 does not
 * record whether the task enabled each individual action component.
 */
std::optional<double> LogitGap(float const* logits, float const* mask, std::size_t count, float taken)
{
    std::optional<double> chosen;
    std::optional<double> rival;
    for (std::size_t index = 0; index < count; ++index)
    {
        if (mask && !std::isfinite(mask[index])) return std::nullopt;
        if (mask && mask[index] <= 0.5F) continue; // Same eligibility as view::CategoricalProbabilities.
        if (!std::isfinite(logits[index])) return std::nullopt;
        if (taken == static_cast<float>(index))
        {
            chosen = logits[index];
        }
        else if (!rival || logits[index] > *rival)
        {
            rival = logits[index];
        }
    }
    if (!chosen || !rival || *chosen < *rival) return std::nullopt;
    return *chosen == *rival ? 0.0 : *chosen - *rival;
}

XrayPanelSection ActionOf(view::Xray const& xray, float const* row)
{
    XrayPanelSection section;
    section.title = XrayActionTitle;
    float const* const action = row + xray.layout.Action();
    double const scale = ScaleOf(action, xray.layout.actionSize);
    for (std::size_t axis = 0; axis < xray.layout.actionSize; ++axis)
    {
        section.rows.push_back(SignedRow(xray.header.action[axis], action[axis], scale));
    }
    if (xray.header.verified)
    {
        float const* logits = row + xray.layout.CategoricalLogit();
        for (auto const& head : xray.header.heads.categorical)
        {
            float const* const mask =
                head.maskOffset ? row + view::XrayLayout::Observation + *head.maskOffset : nullptr;
            if (auto const gap = LogitGap(logits, mask, head.categories, action[head.axis]))
            {
                // Keep the distribution bars at their original common scale.
                char detail[32];
                std::snprintf(detail, sizeof(detail), "  logit gap %.3g", *gap);
                section.rows[head.axis].value += detail;
            }
            logits += head.categories;
        }
    }
    return section;
}

XrayPanelSection ValueOf(view::Xray const& xray, float const* row)
{
    XrayPanelSection section;
    section.title = XrayValueTitle;
    XrayPanelRow line;
    line.label = "V(s)";
    line.value = Number(row[xray.layout.Value()]);
    section.rows.push_back(std::move(line));
    return section;
}

/** @brief The reward of the step and each channel, on one scale. */
XrayPanelSection RewardOf(view::Xray const& xray, float const* row)
{
    view::XrayLayout const& layout = xray.layout;
    XrayPanelSection section;
    section.title = XrayRewardTitle;
    // Reward and channels follow one another in a row: one scale for the total and its parts.
    double const scale = ScaleOf(row + layout.Reward(), 1 + layout.rewardChannels);
    section.rows.push_back(SignedRow("total", row[layout.Reward()], scale));
    for (std::size_t channel = 0; channel < layout.rewardChannels; ++channel)
    {
        section.rows.push_back(SignedRow(xray.header.rewardChannels[channel], row[layout.Channels() + channel], scale));
    }
    return section;
}

std::vector<float> ToPoints(std::vector<double> const& values)
{
    return std::vector<float>(values.begin(), values.end());
}

/** @brief V, return-to-go and advantage of an agent over an episode, one point per frame. */
std::vector<XrayPanelCurve> CurvesOf(view::Xray const& xray, std::size_t episode, std::size_t agent)
{
    view::XraySeries const series = view::XraySeriesOf(xray, episode, agent);
    double const future = series.terminated ? 0.0 : series.finalValue;
    std::vector<XrayPanelCurve> curves;
    if (xray.header.hasValue)
    {
        XrayPanelCurve value{XrayValueCurve, ToPoints(series.values)};
        value.points.push_back(static_cast<float>(future));
        curves.push_back(std::move(value));
    }
    XrayPanelCurve returns{XrayReturnCurve, ToPoints(view::ReturnsToGo(series, xray.header.gamma))};
    returns.points.push_back(static_cast<float>(future));
    curves.push_back(std::move(returns));
    if (xray.header.hasValue)
    {
        curves.push_back({XrayAdvantageCurve,
            ToPoints(view::Advantages(series, xray.header.gamma, xray.header.lambda))});
    }
    return curves;
}

std::vector<std::string> NotesOf(view::Xray const& xray, bool available, bool terminal)
{
    std::vector<std::string> notes;
    notes.push_back(xray.header.verified ? "verified: shadow action = action taken"
                                         : "NOT verified: distributions may be off");
    notes.push_back("Replay / trace pairing not verified");
    if (!xray.header.hasValue)
    {
        notes.push_back("no value: no matching training artifact");
    }
    if (xray.header.recurrent)
    {
        notes.push_back("networks with memory: X-ray v1 limits");
    }
    if (terminal)
    {
        notes.push_back("last state of the episode: no decision");
    }
    else if (!available)
    {
        notes.push_back("the agent is absent at this step");
    }
    return notes;
}

} // namespace

std::optional<std::size_t> FindXrayEpisode(view::Xray const& xray, std::uint32_t episode)
{
    for (std::size_t index = 0; index < xray.episodes.size(); ++index)
    {
        if (xray.episodes[index].episode == episode)
        {
            return index;
        }
    }
    return std::nullopt;
}

XrayPanelModel BuildXrayPanel(view::Xray const& xray, std::size_t episode, std::size_t step, std::size_t agent)
{
    if (episode >= xray.episodes.size() || step >= xray.episodes[episode].count || agent >= xray.layout.agents)
    {
        throw std::out_of_range("X-ray panel: episode " + std::to_string(episode) + ", step " + std::to_string(step)
            + " or agent " + std::to_string(agent) + " is not in the file");
    }
    std::size_t const recordIndex = xray.episodes[episode].first + step;
    view::XrayRecord const& record = xray.records[recordIndex];
    float const* const row = record.Row(xray.layout, agent);
    XrayPanelModel model;
    model.available = row[view::XrayLayout::Available] != 0.F;
    model.terminal = record.terminal;
    model.notes = NotesOf(xray, model.available, model.terminal);
    model.cursor = step;
    bool const decided = model.available && !model.terminal;
    // xray-shift uses zero-based file and observation indices. A terminal row counts in the file.
    auto const& categorical = xray.header.heads.categorical;
    bool const showIndices = !model.terminal && row[view::XrayLayout::Available] == 1.F && xray.header.verified
        && xray.header.update.has_value() && !xray.header.policySha256.empty() && !xray.header.recurrent
        && xray.layout.agents == 1 && xray.layout.actionSize == 1 && categorical.size() == 1
        && !categorical.front().maskOffset;
    model.title = "episode " + std::to_string(record.episode + 1) + "  step " + std::to_string(record.step);
    model.title += showIndices ? "  record " + std::to_string(recordIndex)
                               : "  agent " + std::to_string(agent + 1) + " of " + std::to_string(xray.layout.agents);
    if (decided)
    {
        model.sections.push_back(DistributionOf(xray, row));
        model.sections.push_back(ActionOf(xray, row));
    }
    if (xray.header.hasValue && !model.terminal)
    {
        model.sections.push_back(ValueOf(xray, row));
    }
    if (!model.terminal)
    {
        model.sections.push_back(RewardOf(xray, row));
    }
    AddGroups(xray.header.observationGroups, row + view::XrayLayout::Observation, XrayObservationPrefix,
        model.sections, showIndices);
    if (xray.header.hasCriticInput && !model.terminal)
    {
        AddGroups(xray.header.criticGroups, row + xray.layout.CriticInput(), XrayCriticPrefix, model.sections);
    }
    model.curves = CurvesOf(xray, episode, agent);
    return model;
}

XrayOverlay::XrayOverlay(std::string const& file, std::string const& replay)
{
    if (!file.empty())
    {
        xray_ = view::ReadXray(std::filesystem::path(file));
        // A file named on the command line is shown at once; one found beside the replay waits for X.
        visible_ = true;
    }
    else if (!replay.empty())
    {
        Switch(replay);
    }
}

void XrayOverlay::Switch(std::string const& replay)
{
    xray_.reset();
    modelValid_ = false;
    agent_ = 0;
    try
    {
        std::filesystem::path const path = view::XrayPathFor(replay);
        if (std::filesystem::exists(path)) xray_ = view::ReadXray(path);
    }
    catch (std::exception const& error)
    {
        std::cerr << "ppokit-viewer: no X-ray for " << replay << ": " << error.what() << '\n';
    }
}

} // namespace ppokit::viewer
