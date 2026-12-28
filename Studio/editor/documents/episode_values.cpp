// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file src/editor/episode_values.cpp
 * @brief Implementation of ppokit/editor/episode_values.hpp.
 */
#include "ppokit/editor/episode_values.hpp"

#include "ppokit/editor/observation_graph.hpp"
#include "ppokit/schema/compute_schema.hpp"

#include <algorithm>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <utility>

namespace ppokit::editor {
namespace {

constexpr double Nothing = std::numeric_limits<double>::quiet_NaN();

ValueSection SectionOf(compute::ValueKind kind) noexcept
{
    switch (kind)
    {
    case compute::ValueKind::Signal:
        return ValueSection::Signal;
    case compute::ValueKind::Observation:
        return ValueSection::Block;
    case compute::ValueKind::Command:
        return ValueSection::CommandBlock;
    case compute::ValueKind::Reward:
        break;
    }
    return ValueSection::RewardBlock;
}

/** @brief The names of a group, or "2.speed" for the third entity of a set. */
std::vector<std::string> NamesOf(view::XrayGroup const& group)
{
    if (group.capacity == 1) return group.featureNames;
    std::vector<std::string> names;
    for (std::size_t entity = 0; entity < group.capacity; ++entity)
        for (std::size_t feature = 0; feature < group.features; ++feature)
            names.push_back(std::to_string(entity) + "." + (group.featureNames.empty() ? std::to_string(feature) : group.featureNames[feature]));
    return names;
}

} // namespace

std::string RecordedColumn::Label(std::size_t value) const
{
    if (size == 1 && names.empty()) return name;
    return name + "." + (value < names.size() ? names[value] : std::to_string(value));
}

EpisodeRecording::EpisodeRecording(std::filesystem::path const& replay) : replay_(replay)
{
    view::XrayReader xray(view::XrayPathFor(replay));
    agents_ = xray.Layout().agents;
    view::XrayRecord record;
    for (std::size_t index = 0; index < xray.Records(); ++index)
    {
        xray.Read(index, record);
        if (record.step == 0) episodes_.push_back({record.episode, index, 0});
        if (episodes_.empty() || record.episode != episodes_.back().number || record.step != index - episodes_.back().first)
            throw std::runtime_error("the X-ray of this replay is damaged at record " + std::to_string(index));
        episodes_.back().steps = record.step;
    }
    if (episodes_.empty()) throw std::runtime_error("the X-ray of this replay holds no episode");

    std::optional<view::ValueTraceReader> const trace = OpenTrace(xray.Records());
    signals_ = trace.has_value();
    auto const add = [&](std::initializer_list<compute::ValueKind> kinds) {
        if (!trace) return;
        for (compute::ValueColumn const& column : trace->Columns())
            if (std::find(kinds.begin(), kinds.end(), column.kind) != kinds.end())
                Add(SectionOf(column.kind), column.name, column.size, column.names, column.unit);
    };
    add({compute::ValueKind::Signal, compute::ValueKind::Observation});
    view::XrayHeader const& header = xray.Header();
    for (view::XrayGroup const& group : header.observationGroups) Add(ValueSection::Input, group.name, group.Size(), NamesOf(group));
    for (std::string const& action : header.action) Add(ValueSection::Action, action, 1);
    add({compute::ValueKind::Command});
    if (header.hasValue) Add(ValueSection::Critic, "V(s)", 1);
    Add(ValueSection::Reward, "Total", 1);
    for (std::string const& channel : header.rewardChannels) Add(ValueSection::Reward, channel, 1);
    add({compute::ValueKind::Reward});
}

std::optional<view::ValueTraceReader> EpisodeRecording::OpenTrace(std::size_t records)
{
    std::filesystem::path const file = view::ValueTracePathFor(replay_);
    std::optional<view::ValueTraceReader> trace;
    std::error_code error;
    if (!std::filesystem::exists(file, error)) return trace;
    try
    {
        trace.emplace(file);
        if (trace->Records() != records) throw std::runtime_error("they are not those of this replay");
    }
    catch (std::exception const& failure)
    {
        trace.reset();
        problem_ = std::string("The signals cannot be read: ") + failure.what() + ".";
    }
    return trace;
}

void EpisodeRecording::Add(ValueSection section, std::string name, std::size_t size, std::vector<std::string> names, std::string unit)
{
    columns_.push_back({section, std::move(name), std::move(names), std::move(unit), size_, size});
    size_ += size;
}

RecordedColumn const* EpisodeRecording::Find(ValueSection section, std::string const& name) const noexcept
{
    auto const found = std::find_if(columns_.begin(), columns_.end(),
        [&](RecordedColumn const& column) { return column.section == section && column.name == name; });
    return found == columns_.end() ? nullptr : &*found;
}

EpisodeValues EpisodeRecording::Read(std::size_t episode, std::size_t agent) const
{
    RecordedEpisode const& chosen = episodes_.at(episode);
    view::XrayReader xray(view::XrayPathFor(replay_));
    std::optional<view::ValueTraceReader> trace;
    if (signals_) trace.emplace(view::ValueTracePathFor(replay_));
    view::XrayLayout const& layout = xray.Layout();
    if (agent >= layout.agents) throw std::out_of_range("the recording has no agent " + std::to_string(agent));
    EpisodeValues rows;
    view::XrayRecord record;
    view::ValueTraceRecord traced;
    for (std::size_t step = 0; step <= chosen.steps; ++step)
    {
        xray.Read(chosen.first + step, record);
        std::vector<double> row;
        row.reserve(size_);
        auto const recorded = [&](std::initializer_list<compute::ValueKind> kinds) {
            std::size_t at = 0;
            if (!trace) return;
            for (compute::ValueColumn const& column : trace->Columns())
            {
                if (std::find(kinds.begin(), kinds.end(), column.kind) != kinds.end())
                    row.insert(row.end(), traced.row.begin() + static_cast<std::ptrdiff_t>(at), traced.row.begin() + static_cast<std::ptrdiff_t>(at + column.size));
                at += column.size;
            }
        };
        if (trace)
        {
            trace->Read(chosen.first + step, traced);
            if (traced.episode != record.episode || traced.step != record.step) throw std::runtime_error("the signals are not those of this replay");
        }
        recorded({compute::ValueKind::Signal, compute::ValueKind::Observation});
        float const* const values = record.Row(layout, agent);
        bool const present = values[view::XrayLayout::Available] > 0.F;
        bool const acts = present && !record.terminal;
        auto const add = [&row](float const* from, std::size_t count, bool known) {
            for (std::size_t value = 0; value < count; ++value) row.push_back(known ? static_cast<double>(from[value]) : Nothing);
        };
        add(values + view::XrayLayout::Observation, layout.observationSize, present);
        add(values + layout.Action(), layout.actionSize, acts);
        recorded({compute::ValueKind::Command});
        // V of the last state is only known after a time limit.
        if (xray.Header().hasValue) add(values + layout.Value(), 1, present && (!record.terminal || record.end == PPOKIT_STEP_TRUNCATED));
        add(values + layout.Reward(), 1 + layout.rewardChannels, acts);
        recorded({compute::ValueKind::Reward});
        if (row.size() != size_) throw std::runtime_error("the recording was written again");
        rows.push_back(std::move(row));
    }
    return rows;
}

void DrawingValues::Follow(std::string const& compute, schema::TaskSchema const& game)
{
    if (compute == text_) return;
    text_ = compute;
    problem_.clear();
    values_.reset();
    groups_.clear();
    places_.clear();
    policies_.clear();
    if (compute.empty()) return;
    try
    {
        schema::ComputeSchema const schema = schema::ParseCompute(compute, "compute.json", game);
        values_.emplace(schema);
        std::size_t place = 0;
        for (compute::ValueColumn const& column : values_->Columns())
        {
            if (column.kind == compute::ValueKind::Observation) places_.push_back(place);
            place += column.size;
        }
        groups_ = schema.groups;
        for (schema::ComputeBlock const& block : schema.blocks)
            if (block.policy) policies_.emplace_back(block.name, block.size);
    }
    catch (std::exception const&)
    {
        // The page already says which block, and why.
        problem_ = "No values while the drawing is not finished.";
    }
}

std::map<std::string, std::vector<double>> DrawingValues::At(EpisodeRecording const& recording, std::vector<double> const& row,
    std::string& problem) const
{
    problem = problem_;
    std::map<std::string, std::vector<double>> drawn;
    auto const recorded = [&row](RecordedColumn const& column) {
        auto const first = row.begin() + static_cast<std::ptrdiff_t>(column.first);
        return std::vector<double>(first, first + static_cast<std::ptrdiff_t>(column.size));
    };
    if (!values_)
    {
        if (!problem_.empty()) return drawn;
        for (RecordedColumn const& column : recording.Columns())
            if (column.section == ValueSection::Input) drawn[GroupNode(column.name)] = recorded(column);
        return drawn;
    }
    std::vector<double> signals;
    for (compute::ValueColumn const& wanted : values_->Columns())
    {
        if (wanted.kind != compute::ValueKind::Signal) break;
        RecordedColumn const* const column = recording.Find(ValueSection::Signal, wanted.name);
        if (column == nullptr || column->size != wanted.size)
        {
            problem = recording.HasSignals() ? "The recording does not hold the signal '" + wanted.name + "'. Build timeline again."
                                             : "This recording holds no signals. Build timeline again.";
            return drawn;
        }
        std::vector<double> const values = recorded(*column);
        signals.insert(signals.end(), values.begin(), values.end());
    }
    std::vector<double> computed(values_->Size());
    std::vector<double> policies;
    for (auto const& [name, size] : policies_)
    {
        // Running it again would take its memory: what it gave then is what the recording says.
        RecordedColumn const* const column = recording.Find(ValueSection::Block, name);
        std::vector<double> const values = column != nullptr && column->size == size ? recorded(*column) : std::vector<double>(size, Nothing);
        policies.insert(policies.end(), values.begin(), values.end());
    }
    values_->Observe(signals, computed.data(), policies);
    std::size_t block = 0;
    for (compute::ValueColumn const& column : values_->Columns())
    {
        if (column.kind != compute::ValueKind::Observation) continue;
        auto const first = computed.begin() + static_cast<std::ptrdiff_t>(places_[block++]);
        drawn[column.name] = std::vector<double>(first, first + static_cast<std::ptrdiff_t>(column.size));
    }
    for (schema::ComputeGroup const& group : groups_)
    {
        std::vector<double>& values = drawn[GroupNode(group.name)];
        if (!group.native)
        {
            for (std::size_t entity = 0; entity < (group.entities ? group.capacity : 1); ++entity)
                for (schema::ComputeField const& field : group.fields)
                    values.push_back(static_cast<double>(static_cast<float>(computed[places_[field.block] + entity])));
        }
        else if (RecordedColumn const* const column = recording.Find(ValueSection::Input, group.name))
        {
            values = recorded(*column);
        }
    }
    return drawn;
}

} // namespace ppokit::editor
