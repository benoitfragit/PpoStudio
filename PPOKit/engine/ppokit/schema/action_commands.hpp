// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file PPOKit/engine/ppokit/schema/action_commands.hpp
 * @brief From the action a policy gives to the command its environment receives (task.json "map").
 * @details A learner and its policy files only know the value u their distribution draws. With "clip" and
 * "none" the environment receives u, and clips it itself. With "tanh" the program that plays the policy
 * gives the environment the command
 *
 *     lower + (upper - lower) * (tanh(u) + 1) / 2
 *
 * and keeps u for the learner. The exported C computes the same operations, in float and in this order.
 */
#pragma once

#include "ppokit/schema/task_schema.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace ppokit::schema {

/** @brief The command of "map": "tanh" for the latent value `latent`; the bounds are never exceeded. */
inline float TanhCommand(float latent, float lower, float upper) noexcept
{
    return std::clamp(lower + (upper - lower) * (0.5F * (std::tanh(latent) + 1.F)), lower, upper);
}

/** @brief The commands of the actions of a task, for the programs that step an environment. */
class ActionCommands final
{
public:
    /** @brief For actions that all go to the environment as they are. */
    ActionCommands() = default;
    explicit ActionCommands(TaskSchema const& task) : actionSize_(task.actionSize)
    {
        for (ActionGroup const& group : task.actions)
        {
            if (group.head != ActionHead::Gaussian || group.mapping != ActionMapping::Tanh) continue;
            for (std::size_t axis = group.offset; axis < group.offset + group.Size(); ++axis)
            {
                mapped_.push_back({axis, static_cast<float>(group.lowerBound), static_cast<float>(group.upperBound)});
            }
        }
    }

    /** @brief False when the environment receives the actions as they are. */
    bool Needed() const noexcept { return !mapped_.empty(); }

    /** @brief Replaces the latent values of the mapped components of one action vector by their commands. */
    void Apply(float* action) const noexcept
    {
        for (Mapped const& mapped : mapped_)
        {
            action[mapped.axis] = TanhCommand(action[mapped.axis], mapped.lower, mapped.upper);
        }
    }

    /**
     * @brief The commands of `agents` action vectors.
     * @param buffer Storage for them; used, and grown once, only when a component is mapped.
     * @return `actions` itself when nothing is mapped, else the buffer.
     */
    float const* Of(float const* actions, std::size_t agents, std::vector<float>& buffer) const
    {
        if (!Needed()) return actions;
        buffer.assign(actions, actions + agents * actionSize_);
        for (std::size_t agent = 0; agent < agents; ++agent) Apply(buffer.data() + agent * actionSize_);
        return buffer.data();
    }

private:
    struct Mapped final
    {
        std::size_t axis;
        float lower;
        float upper;
    };

    std::size_t actionSize_ = 0;
    std::vector<Mapped> mapped_;
};

} // namespace ppokit::schema
