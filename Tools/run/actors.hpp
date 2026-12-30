// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Tools/run/actors.hpp
 * @brief Who decides when an episode is played without learning: a saved policy, or the teacher of the game.
 */
#pragma once

#include "run_setup.hpp"
#include "step_signals.hpp"
#include "ppokit/demonstrations/demonstrations.hpp"
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <memory>
#include <string>

namespace ppokit::tools {

/** @brief Deterministic actions of a saved policy, for a single agent or a team. */
class Actor
{
public:
    virtual ~Actor() = default;
    /** @brief Actions of the present agents of `signals.current` into `signals.action`. */
    virtual void Act(StepSignals& signals) = 0;
    /** @brief An episode starts: a policy with a memory (a gru block) forgets the previous one. */
    virtual void StartEpisode() = 0;
    /** @brief The environment of the episodes that follow, for an actor that is part of it. */
    virtual void Enter(environment::Environment& /*environment*/, StepSignals& /*signals*/) {}
};

class SingleActor final : public Actor
{
public:
    SingleActor(RunSetupNetwork const& network, std::filesystem::path const& project, std::filesystem::path const& policyFile)
        : policy_(network, project, policyFile)
    {
    }
    void Act(StepSignals& signals) override { policy_.Act(signals.current.data(), signals.action.data(), true); }
    void StartEpisode() override { policy_.StartEpisode(); }

private:
    network::Policy policy_;
};

class TeamActor final : public Actor
{
public:
    TeamActor(RunSetupNetwork const& network, std::filesystem::path const& project, std::filesystem::path const& policyFile)
        : policy_(network, project, policyFile)
    {
    }
    void Act(StepSignals& signals) override
    {
        policy_.Act(signals.current.data(), signals.currentAvailable.data(), signals.action.data());
    }
    void StartEpisode() override { policy_.StartEpisode(); }

private:
    network::TeamPolicy policy_;
};

/** @brief The teacher of the environment being played. */
class TeacherActor final : public Actor
{
public:
    explicit TeacherActor(schema::TaskSchema const& task) : task_(task) {}

    void Act(StepSignals& signals) override
    {
        environment_->Teacher(signals.action.data());
        // Said here, before the game plays it and before a recording replaces a good one.
        demonstrations::RequirePlayable(task_, signals.current.data(), signals.action.data());
        // The game receives what a policy could send, which is also what a recording holds.
        for (schema::ActionGroup const& group : task_.actions)
        {
            if (group.head != schema::ActionHead::Gaussian || group.mapping == schema::ActionMapping::None) continue;
            for (std::size_t axis = group.offset; axis < group.offset + group.Size(); ++axis)
            {
                float& command = signals.action[axis];
                if (std::isfinite(command))
                    command = std::clamp(command, static_cast<float>(group.lowerBound), static_cast<float>(group.upperBound));
            }
        }
    }
    void StartEpisode() override {}
    void Enter(environment::Environment& environment, StepSignals& signals) override
    {
        environment_ = &environment;
        signals.TakeCommands();
    }

private:
    schema::TaskSchema const& task_;
    environment::Environment* environment_ = nullptr;
};

/** @brief Open the actor and verify that its file still matches the selected generation. */
std::unique_ptr<Actor> OpenActor(RunSetup const& setup, std::filesystem::path const& file, std::string const& digest);

} // namespace ppokit::tools
