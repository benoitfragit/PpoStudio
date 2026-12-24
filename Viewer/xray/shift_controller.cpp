// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/** @file shift_controller.cpp
 * @brief Keep the recorded decision immutable while a worker evaluates a bounded input change.
 */
#include "shift_controller.hpp"

#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <unordered_set>
#include <utility>

namespace ppokit::viewer {
namespace {

tools::XrayShiftResult MeasureInput(ShiftOptions const& options, view::XrayHeader const& header,
    view::XrayRecord const& record, float delta)
{
    return tools::MeasureProjectShift(std::filesystem::path(options.project), options.policy,
        header, record, options.coordinate, delta, options.lower, options.upper);
}

// Prefer short labels, but keep distinct float inputs distinguishable.
std::string InputPair(float before, float after)
{
    auto format = [](float value, int precision) {
        char buffer[32];
        auto const end = std::to_chars(buffer, buffer + sizeof(buffer), value, std::chars_format::general, precision);
        return std::string(buffer, end.ptr);
    };
    auto const a = format(before, 6);
    auto const b = format(after, 6);
    if (a != b) return a + " -> " + b;
    constexpr int full = std::numeric_limits<float>::max_digits10;
    return format(before, full) + " -> " + format(after, full);
}

/** @brief The changed input as the panel lists it: its index, then its name when the recording has one. */
std::string InputLabel(view::XrayHeader const& header, std::size_t coordinate)
{
    std::string const index = "[" + std::to_string(coordinate) + "]";
    for (view::XrayGroup const& group : header.observationGroups)
    {
        if (coordinate < group.offset || coordinate - group.offset >= group.Size() || group.featureNames.empty()) continue;
        return index + " " + group.featureNames.at((coordinate - group.offset) % group.features);
    }
    return "input " + index;
}

XrayPanelSection Comparison(std::string const& input, tools::XrayShiftResult const& result)
{
    XrayPanelSection section{"input shift   F7 -   F8 +   R reset", {}};
    char text[80];
    section.rows.push_back({input, InputPair(result.before, result.after)});
    section.rows.push_back({"action", std::to_string(result.originalAction) + " -> " + std::to_string(result.shiftedAction)});
    for (std::size_t i = 0; i < result.originalProbabilities.size(); ++i)
    {
        auto const probability = result.shiftedProbabilities.at(i);
        std::snprintf(text, sizeof(text), "%.2f%% -> %.2f%%", 100. * result.originalProbabilities[i], 100. * probability);
        section.rows.push_back({"P(" + std::to_string(i) + ")", text, XrayBar::Share,
            static_cast<float>(probability), result.shiftedAction == i});
    }
    return section;
}

} // namespace

void ValidateShiftReplay(view::Xray const& xray, std::vector<view::ReplayFrame> const& frames,
    ShiftOptions const& options)
{
    auto const& header = xray.header;
    auto const layout = view::XrayLayoutOf(header);
    if (!header.verified || !header.update || header.policySha256.empty() || header.recurrent
        || layout.agents != 1 || layout.actionSize != 1 || header.heads.categorical.size() != 1
        || header.heads.categorical.front().maskOffset || options.coordinate >= layout.observationSize)
        throw std::invalid_argument("shift needs a verified feed-forward single-agent categorical X-ray and a valid coordinate");
    if (frames.empty() || frames.size() != xray.records.size())
        throw std::invalid_argument("shift: replay and X-ray frame counts differ");

    // FindXrayEpisode resolves a single episode by ID. Repeated IDs would make the panel ambiguous.
    std::unordered_set<std::uint32_t> episodes;
    for (std::size_t i = 0; i < frames.size(); ++i)
    {
        auto const& record = xray.records[i];
        if (record.episode != frames[i].episode || record.step != frames[i].step
            || record.rows.size() != layout.RecordFloats()
            || (record.step == 0 && !episodes.insert(record.episode).second))
            throw std::invalid_argument("shift: ambiguous or mismatched replay and X-ray at frame " + std::to_string(i));
    }
}

ShiftController::ShiftController(ShiftOptions options, Measure measure)
    : options_(std::move(options)), measure_(measure ? std::move(measure) : MeasureInput)
{
}

void ShiftController::Reset()
{
    discard_ = Busy();
    steps_ = 0;
    panel_ = {"input shift   F7 -   F8 +   R reset", {}};
}

XrayPanelSection const* ShiftController::Update(view::Xray const& xray, std::size_t index, bool active, ShiftKey key)
{
    if (!active || index_ != index || key == ShiftKey::Reset)
    {
        if (index_ || active) Reset();
        index_ = active ? std::optional<std::size_t>(index) : std::nullopt;
    }
    try
    {
        // Never replace a live async future: destruction could wait for the worker.
        if (Busy() && pending_.wait_for(std::chrono::seconds(0)) == std::future_status::ready)
        {
            // A discarded exception must not consume a key meant for the current frame.
            if (discard_) pending_ = {};
            else panel_ = Comparison(InputLabel(xray.header, options_.coordinate), pending_.get());
        }
        if (!active) return nullptr;
        auto const& record = xray.records.at(index);
        if (record.terminal || record.rows.at(view::XrayLayout::Available) != 1.F)
        {
            panel_.title = "input shift   no decision";
            return &panel_;
        }
        if (Busy()) return &panel_;
        if (key == ShiftKey::Increase || key == ShiftKey::Decrease)
        {
            auto const next = static_cast<long long>(steps_) + (key == ShiftKey::Increase ? 1 : -1);
            if (next == 0)
            {
                Reset();
                return &panel_;
            }
            float const delta = static_cast<float>(next) * options_.delta;
            float const before = record.rows.at(view::XrayLayout::Observation + options_.coordinate);
            float const after = before + delta;
            if (next > std::numeric_limits<int>::max() || next < std::numeric_limits<int>::min()
                || !std::isfinite(after) || after < options_.lower || after > options_.upper || after == before)
            {
                panel_ = {"input shift   limit reached   R reset", {}};
                return &panel_;
            }
            discard_ = false;
            pending_ = std::async(std::launch::async, measure_, options_, xray.header, record, delta);
            steps_ = static_cast<int>(next);
            panel_ = {"input shift   computing...   R reset", {}};
        }
    }
    catch (std::exception const& error)
    {
        if (!discard_)
        {
            std::cerr << "ppokit-viewer: " << error.what() << '\n';
            steps_ = 0;
            panel_ = {"shift unavailable   see console", {}};
        }
    }
    return active ? &panel_ : nullptr;
}

} // namespace ppokit::viewer
