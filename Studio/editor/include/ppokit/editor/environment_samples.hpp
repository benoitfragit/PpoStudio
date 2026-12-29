// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#pragma once

#include "ppokit/editor/environment_check.hpp"
#include "ppokit/editor/reward_estimate.hpp"
#include "ppokit/schema/task_schema.hpp"

#include <cstdint>

namespace ppokit::editor {

/** @brief The outputs of reset, begin_step and step, one row per seat. */
struct PlayRows final
{
    PlayRows(schema::TaskSchema const& task, std::size_t worldSize);
    std::vector<float> observation;
    std::vector<std::uint8_t> available;
    std::vector<float> world;
    std::vector<double> rewards;
    std::vector<double> channels;

    float* World() noexcept { return world.empty() ? nullptr : world.data(); }
};

/** @brief Compare two games in lockstep. Only the original game contributes statistics. */
class EnvironmentSamples final
{
public:
    explicit EnvironmentSamples(schema::TaskSchema const& task);

    /** @brief Try each axis at different times. Each pair starts with a full unmodified episode. */
    bool CompareEpisode(std::size_t episode) const;
    void BeginEpisode(std::size_t episode);
    std::size_t FirstSeat() const;
    bool TryChange(std::size_t step, std::size_t axis) const;
    void Changed(std::size_t axis) { changed_ = axis; }
    /** @brief Stop comparing at the first difference. Later actions might no longer be legal in both games. */
    bool Observe(PlayRows const& rows, PlayRows const* other, std::vector<std::uint8_t> const* acting = nullptr,
        bool differentEnd = false);
    bool Failed() const noexcept { return failed_; }
    void FinishEpisode();
    EnvironmentReport Result(RewardProbe const& probe);

private:
    struct Range final
    {
        float first = 0;
        bool seen = false;
        bool varies = false;
        bool large = false;
    };
    void Problem(std::string const& signal);
    schema::TaskSchema const& task_;
    EnvironmentReport report_;
    std::vector<Range> observations_;
    std::vector<std::size_t> unchanged_;
    std::vector<bool> effective_;
    std::optional<std::size_t> changed_;
    std::size_t episode_ = 0;
    bool unstable_ = false;
    bool failed_ = false;
};

} // namespace ppokit::editor
