// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file PPOKit/engine/ppokit/compute/policy_actor.hpp
 * @brief A frozen, single-agent actor with one private episode state.
 */
#pragma once

#include <filesystem>
#include <map>
#include <memory>
#include <string>

namespace ppokit::schema { struct TaskSchema; }

namespace ppokit::compute {

class PolicyActor final
{
public:
    /** @brief Reads only the files of the pinned model in this folder. */
    PolicyActor(std::filesystem::path const& folder, std::map<std::string, std::string> const& expectedPins);
    /** @brief Another game with the same weights and a fresh memory, without reopening the files. */
    PolicyActor(PolicyActor const& other);
    PolicyActor& operator=(PolicyActor const&) = delete;
    ~PolicyActor();

    schema::TaskSchema const& Task() const noexcept;
    void Reset() noexcept;
    /** @brief Decide on the effective observation without committing recurrent state. */
    void Decide(float const* observation, float* actions);
    /** @brief Accept the last decision after the entire observation has been validated. */
    void Advance() noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ppokit::compute
