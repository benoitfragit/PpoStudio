// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The snapshots and the segments of the MAPPO learner of a team (graph::TeamGraphLearner).
 * @details As agent_exchange.hpp, for teams. What the learner can compute again does not travel:
 *
 *     snapshot: actor and statistics of the observations (no critic: a team is valued by the update);
 *               then per environment its generator, whether its next step starts an episode, the
 *               members of the episode that goes on and the state of the actor of each agent
 *     segment:  per environment whether its first step starts an episode; then for each step, for each
 *               environment: end, whether the next input of the critic follows, what each agent is
 *               (Presence), and the rows of the members; then per environment its generator and the states
 *
 * An absent agent takes one byte. The centralized input of the critic is not sent: the learner
 * builds it, with the code of the collector (graph::TeamCriticBuilder), from the actor block of
 * each living agent. The input after a step is that of the step that follows, and is only
 * sent where it is not, bit for bit: at the end of an episode, at the last step, and wherever
 * the host showed another state than the one it then acted on.
 */
#pragma once

#include "ppokit/collection/collection.hpp"
#include "ppokit/collection/message.hpp"
#include "ppokit/graph/team_graph_learner.hpp"
#include "ppokit/runtime/team_rollout.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace ppokit::collection {

/** @brief Reads and fills a team learner, which outlives it. */
class TeamExchange final : public RolloutSharing
{
public:
    /**
     * @param learner Draws per environment (TeamGraphLearner::DrawPerEnvironment).
     * @param identity Of the task and of the networks.
     */
    TeamExchange(graph::TeamGraphLearner& learner, artifacts::ArtifactIdentity const& identity);

    std::string_view Snapshot(std::size_t first, std::size_t count) override;

    /** @brief The collector's side of Snapshot: the learner is ready to play. All or nothing. */
    void Load(std::string_view snapshot);

    /** @brief The collector is about to act: remembers, at the first step, which environments start an episode. */
    void BeforeAct();

    /** @brief The collector observed a step: the agents alive after it, which the input of the critic does not tell one by one. */
    void AfterObserve();

    /** @brief The collector's side of Merge: the full rollout of the snapshot loaded. */
    void WriteSegment(std::string& bytes) const;

    void Merge(std::vector<std::string_view> const& segments) override;

private:
    using Rollout = runtime::TeamRollout<float>;
    using Row = Rollout::Row;

    /** @brief What an agent is at a step, as the messages hold it. */
    enum class Presence : std::uint8_t
    {
        Absent = 0,
        Destroyed = 1,
        Active = 2,
        /** @brief Active, and its actor block is its observation: the values are sent once. */
        ActiveAsObserved = 3,
    };

    std::size_t Environments() const noexcept { return learner_.environments_; }
    std::size_t Capacity() const noexcept { return learner_.capacity_; }
    std::size_t Steps() const noexcept { return learner_.trainer_.TeamSteps(); }
    std::size_t Width() const noexcept { return learner_.featureWidth_; }
    /** @brief Steps of a sequence of an actor with memory; 1 without, where it has no effect. */
    std::size_t SequenceLength() const noexcept { return std::max<std::size_t>(1, learner_.sequenceLength_); }
    /** @brief Training needs each sequence start. The normalization KL also needs every intermediate state. */
    bool SendsState(std::size_t step) const noexcept
    {
        return learner_.stateSize_ != 0 && (step % SequenceLength() == 0 || learner_.ObservationStatistics().Running());
    }

    /** @brief What the learner expects of a segment, and says of itself in a snapshot. */
    Header LearnerHeader();

    void WritePolicy(ByteWriter& out);
    float* StatesOf(std::vector<float>& states, std::size_t environment) const noexcept;
    void WriteStates(ByteWriter& out, std::size_t environment) const;

    /** @brief The actor block of an agent, which its row of the input of the critic holds. */
    float const* Features(std::vector<float> const& critic) const noexcept;

    Presence PresenceOf(Row const& row) const noexcept;
    void WriteStep(ByteWriter& out, std::size_t step, std::size_t environment) const;

    /** @brief The agents alive after the step and their actor blocks. */
    void WriteNext(ByteWriter& out, std::size_t step, std::size_t environment) const;

    Row const* RowsOf(std::size_t step, std::size_t environment) const noexcept;
    float const* RolloutState(std::size_t step, std::size_t row) const noexcept;

    /** @brief Whether the input of the critic after `step` is not that of the step that follows, bit for bit. */
    bool SendsNext(std::size_t step, std::size_t environment) const noexcept;

    /**
     * @brief The steps of every segment, in the order of a rollout. members_ and starts_ are then those after it.
     * @param rollout Filled with them; null to check them only.
     */
    void ReadSteps(std::vector<Message>& segments, Rollout* rollout);

    void ReadStep(ByteReader& in, std::size_t step, std::size_t environment, Rollout* rollout);

    /** @brief What each agent is at the step: the members of an episode are those present at its first step. */
    void ReadPresence(ByteReader& in, std::size_t environment);

    /** @brief The row of an agent, its critic inputs aside, its actor block into `features` and the state it started from into state_. */
    void ReadRow(ByteReader& in, std::size_t step, Presence presence, Row& row, float* features);

    /** @brief What WriteNext wrote: the living members after the step, in alive_, and their actor blocks. */
    void ReadNext(ByteReader& in, std::size_t environment);

    /** @brief The input of the critic of the team in alive_ and features_, into critics_. */
    void BuildCritics(std::size_t environment);

    /** @brief Copies critics_ to the members' rows of a step, as its input or as the one after it. */
    void KeepCritics(Rollout& rollout, std::size_t step, std::size_t environment, bool next);

    graph::TeamGraphLearner& learner_;
    std::uint64_t networks_;
    /** @brief Of the snapshot being played (Load). */
    Header played_;
    /** @brief Per agent row: the members of the episode and the living ones, at the step being read. */
    std::vector<bool> members_;
    std::vector<bool> alive_;
    /**
     * @brief Per environment, whether it starts an episode: at the first step of the rollout for a
     *        collector (BeforeAct), at the step being read for a learner that merges.
     */
    std::vector<bool> starts_;
    /** @brief Per environment: the input after the last step read is the one of the step to come. */
    std::vector<bool> pending_;
    std::vector<Presence> presence_;
    /** @brief Of a collector: per row of the rollout, whether the agent lives after the step. */
    std::vector<bool> nextAlive_;
    /** @brief The actor blocks and the inputs of the critic of the team being read, and a state. */
    std::vector<float> features_;
    std::vector<float> critics_;
    std::vector<float> state_;
    Row row_;
    /** @brief Storage kept from one message to the next. */
    std::string message_;
    std::string policy_;
};

} // namespace ppokit::collection
