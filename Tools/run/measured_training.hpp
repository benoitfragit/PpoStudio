// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Tools/run/measured_training.hpp
 * @brief A training whose rollouts are merged, to time its updates: `bench`, `bench --computers` and `computers estimate`.
 */
#pragma once

#include "collection.hpp"
#include "collection_training.hpp"
#include "run_setup.hpp"
#include "trainee.hpp"
#include "ppokit/runtime/observers.hpp"
#include "ppokit/runtime/reward_ledger.hpp"
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>

namespace ppokit::tools {

/** @brief The training that is measured. */
struct MeasuredProject final
{
    RunSetup const& setup;
    /** @brief A new learner of `setup`: the measure trains it. */
    Trainee& trainee;
    std::uint64_t seed = 0;
    /** @brief The first stage of its curriculum, if it runs one. */
    std::optional<StageToPlay> stage;
    /** @brief Of this computer, for the collection. */
    std::size_t threads = 1;
};

/** @brief One update that was timed. */
struct TimedUpdate final
{
    /** @brief `collection`: until the rollout is merged and read. */
    CollectionTimes times;
    PpokitUpdateStatistics statistics{};

    double Seconds() const { return std::chrono::duration<double>(times.collection + times.update).count(); }
};

/**
 * @brief New environments played through the code of `train` (MergedRollouts), for the learner of the project.
 * @details Without journal, evaluation, self-play pool nor save: nothing is written into the project.
 */
class MeasuredTraining final
{
public:
    /**
     * @param helpers May be null.
     * @param stopping Read between two steps; may be empty.
     */
    MeasuredTraining(MeasuredProject const& project, RolloutHelpers* helpers, std::function<bool()> stopping);

    /** @throws RunStopped once `stopping`. */
    TimedUpdate Update();
    /** @brief Who did what in the last update. */
    UpdateWork const& Work() const noexcept { return rollouts_.Work(); }
    bool IsHere(PlayerWork const& work) const noexcept { return rollouts_.IsHere(work); }
    /** @brief Threads of this program that play. */
    std::size_t Threads() const { return rollouts_.Threads(); }

private:
    MeasuredProject const& project_;
    std::function<bool()> stopping_;
    MergedRollouts rollouts_;
    runtime::RewardLedger ledger_;
    std::unique_ptr<runtime::ObserverSet> observers_;
    std::size_t observed_ = 0;
};

} // namespace ppokit::tools
