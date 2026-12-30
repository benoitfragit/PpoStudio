// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file PPOKit/engine/ppokit/graph/environment_random.hpp
 * @brief One generator per environment for the actions (training.json "random": "per_environment").
 * @details The generator of a learner normally draws the actions of every environment in turn: what one
 * environment plays depends on all the others. With a generator of its own, an environment plays
 * the same actions whoever plays it and whatever is played beside it, which is what lets several
 * collectors, on several threads or computers, share a rollout (ppokit/collection/collector.hpp).
 *
 * The generator of environment e starts from (seed, e, update the generators were made at). It is
 * neither the generator of the learner nor the one a game makes of the same seed: the numbers go
 * through std::seed_seq with a word of their own, so neighbouring seeds and environments give
 * unrelated streams, the same on every platform.
 *
 * A learner without the key holds an empty set: nothing is allocated and its own generator draws.
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <random>
#include <utility>
#include <vector>

namespace ppokit::graph {

/** @brief The generator of environment `environment` of a training of seed `seed`, made at update `update`. */
inline std::mt19937 EnvironmentGenerator(std::uint64_t seed, std::uint64_t update, std::size_t environment)
{
    constexpr std::uint32_t Purpose = 0x41435453U; // "ACTS": apart from every other use of the seed.
    constexpr unsigned Half = 32U;
    auto const low = [](std::uint64_t value) { return static_cast<std::uint32_t>(value & 0xFFFFFFFFU); };
    auto const index = static_cast<std::uint64_t>(environment);
    std::seed_seq mixed{Purpose, low(seed), low(seed >> Half), low(index), low(index >> Half), low(update),
        low(update >> Half)};
    return std::mt19937(mixed);
}

/** @brief The generators of the environments of a learner, and what they were at its last completed update. */
class EnvironmentGenerators final
{
public:
    /** @brief True once Derive made them: the environments then draw from them. */
    bool Enabled() const noexcept { return !engines_.empty(); }
    std::size_t Size() const noexcept { return engines_.size(); }
    std::mt19937& operator[](std::size_t environment) noexcept { return engines_[environment]; }
    std::mt19937 const& operator[](std::size_t environment) const noexcept { return engines_[environment]; }

    /** @brief New generators for `environments` environments (EnvironmentGenerator). */
    void Derive(std::uint64_t seed, std::uint64_t update, std::size_t environments)
    {
        Restore({}, seed, update, environments);
    }

    /**
     * @brief The generators of a checkpoint. An environment it does not hold (saved without the key,
     *        or with fewer environments) takes a new one, made at `update`.
     */
    void Restore(std::vector<std::mt19937> saved, std::uint64_t seed, std::uint64_t update, std::size_t environments)
    {
        while (saved.size() < environments)
        {
            saved.push_back(EnvironmentGenerator(seed, update, saved.size()));
        }
        saved.resize(environments);
        std::vector<std::mt19937> kept = saved;
        engines_ = std::move(saved);
        atLastUpdate_ = std::move(kept);
    }

    /** @brief An update completed: a checkpoint written after a later failure holds the present states. */
    void MarkUpdate() noexcept
    {
        for (std::size_t environment = 0; environment < engines_.size(); ++environment)
        {
            atLastUpdate_[environment] = engines_[environment];
        }
    }

    std::vector<std::mt19937> const& Current() const noexcept { return engines_; }
    /** @brief The generators as the last completed update, or the construction, or the checkpoint, left them. */
    std::vector<std::mt19937> const& AtLastUpdate() const noexcept { return atLastUpdate_; }

private:
    std::vector<std::mt19937> engines_;
    std::vector<std::mt19937> atLastUpdate_;
};

} // namespace ppokit::graph
