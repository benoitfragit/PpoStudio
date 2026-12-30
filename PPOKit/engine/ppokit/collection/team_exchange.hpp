// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file PPOKit/engine/ppokit/collection/team_exchange.hpp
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
#include <cstring>
#include <random>
#include <stdexcept>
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
    TeamExchange(graph::TeamGraphLearner& learner, artifacts::ArtifactIdentity const& identity)
        : learner_(learner), networks_(NetworkDigest(identity, SequenceLength(), learner.capacity_)),
          members_(learner.rows_, false), alive_(learner.rows_, false), starts_(learner.environments_, false),
          pending_(learner.environments_, false), presence_(learner.capacity_, Presence::Absent),
          features_(learner.capacity_ * learner.featureWidth_), critics_(learner.capacity_ * learner.criticSize_),
          state_(learner.stateSize_)
    {
        row_.observation.resize(learner.observationSize_);
        row_.action.resize(learner.actionSize_);
    }

    std::string_view Snapshot(std::size_t first, std::size_t count) override
    {
        learner_.RequireBoundary("share a rollout");
        Header const header = LearnerHeader();
        ByteWriter out(message_);
        WriteSnapshotHeader(out, header, first, count);
        WritePolicy(out);
        for (std::size_t environment = first; environment < first + count; ++environment)
        {
            WriteGenerator(out, learner_.EnvironmentRandom()[environment]);
            bool const starts = learner_.episodeStarts_[environment];
            out.U8(starts ? 1 : 0);
            for (std::size_t row = environment * Capacity(); row < (environment + 1) * Capacity(); ++row)
            {
                out.U8(!starts && learner_.members_[row] ? 1 : 0);
            }
            WriteStates(out, environment);
        }
        Seal(out);
        return message_;
    }

    /** @brief The collector's side of Snapshot: the learner is ready to play. All or nothing. */
    void Load(std::string_view snapshot)
    {
        Message message = Open(snapshot, Kind::Snapshot);
        Reading("snapshot", [&] {
            RequirePlayable(message.header, networks_, Steps(), Environments());
            ByteReader& in = message.body;
            std::vector<graph::Parameter*> const parameters = learner_.models_.Actor().Parameters();
            std::vector<std::vector<float>> values = ReadParameters(in, parameters);
            std::vector<core::RunningMoments> const observations =
                ReadMoments(in, learner_.ObservationStatistics().Moments().size());
            std::vector<std::mt19937> generators;
            std::vector<bool> starts;
            std::vector<bool> members;
            std::vector<float> states(learner_.actorState_.size());
            for (std::size_t environment = 0; environment < Environments(); ++environment)
            {
                generators.push_back(ReadGenerator(in));
                starts.push_back(ReadFlag(in));
                bool any = false;
                for (std::size_t agent = 0; agent < Capacity(); ++agent)
                {
                    members.push_back(ReadFlag(in));
                    any = any || members.back();
                }
                if (any == starts.back())
                {
                    throw std::runtime_error("an episode that goes on without any agent, or starts with some");
                }
                in.Floats(StatesOf(states, environment), Capacity() * learner_.stateSize_);
            }
            in.RequireEnd();

            for (std::size_t index = 0; index < parameters.size(); ++index)
            {
                parameters[index]->value.swap(values[index]);
            }
            if (!observations.empty())
            {
                learner_.models_.RestoreObservationStatistics(observations);
            }
            for (std::size_t environment = 0; environment < Environments(); ++environment)
            {
                learner_.random_.Environments()[environment] = generators[environment];
            }
            learner_.episodeStarts_ = starts;
            learner_.members_ = members;
            std::copy(states.begin(), states.end(), learner_.actorState_.begin());
            learner_.updates_ = message.header.updates;
            learner_.trainer_.ClearRollout();
            nextAlive_.resize(Steps() * learner_.rows_);
            played_ = message.header;
        });
    }

    /** @brief The collector is about to act: remembers, at the first step, which environments start an episode. */
    void BeforeAct()
    {
        if (learner_.trainer_.CollectedTeamSteps() == 0)
        {
            starts_ = learner_.episodeStarts_;
        }
    }

    /** @brief The collector observed a step: the agents alive after it, which the input of the critic does not tell one by one. */
    void AfterObserve()
    {
        std::copy(learner_.alive_.begin(), learner_.alive_.end(),
            nextAlive_.begin() + static_cast<std::ptrdiff_t>((learner_.trainer_.CollectedTeamSteps() - 1) * learner_.rows_));
    }

    /** @brief The collector's side of Merge: the full rollout of the snapshot loaded. */
    void WriteSegment(std::string& bytes) const
    {
        Header header = played_;
        header.kind = Kind::Segment;
        ByteWriter out(bytes);
        WriteHeader(out, header);
        for (bool const starts : starts_)
        {
            out.U8(starts ? 1 : 0);
        }
        for (std::size_t step = 0; step < Steps(); ++step)
        {
            for (std::size_t environment = 0; environment < Environments(); ++environment)
            {
                WriteStep(out, step, environment);
            }
        }
        for (std::size_t environment = 0; environment < Environments(); ++environment)
        {
            WriteGenerator(out, learner_.EnvironmentRandom()[environment]);
            WriteStates(out, environment);
        }
        Seal(out);
    }

    void Merge(std::vector<std::string_view> const& segments) override
    {
        learner_.RequireBoundary("share a rollout");
        std::vector<Message> opened = OpenSegments(segments, LearnerHeader());
        // Read twice: a first time to refuse, a second one to keep.
        std::vector<Message> checked = opened;
        std::vector<std::mt19937> generators;
        std::vector<float> states(learner_.actorState_.size());
        Reading("segment", [&] {
            ReadSteps(checked, nullptr);
            for (Message& message : checked)
            {
                for (std::size_t index = 0; index < message.header.count; ++index)
                {
                    generators.push_back(ReadGenerator(message.body));
                    message.body.Floats(StatesOf(states, message.header.first + index), Capacity() * learner_.stateSize_);
                }
                message.body.RequireEnd();
            }
        });
        try
        {
            ReadSteps(opened, &learner_.trainer_.RolloutToFill());
        }
        catch (...)
        {
            learner_.trainer_.ClearRollout();
            throw;
        }
        for (std::size_t environment = 0; environment < Environments(); ++environment)
        {
            learner_.random_.Environments()[environment] = generators[environment];
        }
        std::copy(states.begin(), states.end(), learner_.actorState_.begin());
        learner_.members_ = members_;
        learner_.episodeStarts_ = starts_;
    }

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
    bool SendsState(std::size_t step) const noexcept { return learner_.stateSize_ != 0 && step % SequenceLength() == 0; }

    /** @brief What the learner expects of a segment, and says of itself in a snapshot. */
    Header LearnerHeader()
    {
        ByteWriter out(policy_);
        WritePolicy(out);
        Header header;
        header.networks = networks_;
        header.updates = learner_.updates_;
        header.policy = Digest(policy_.data(), policy_.size());
        header.environments = Count32(Environments());
        header.steps = Count32(Steps());
        return header;
    }

    void WritePolicy(ByteWriter& out)
    {
        WriteParameters(out, learner_.models_.Actor().Parameters());
        WriteMoments(out, learner_.ObservationStatistics().Moments());
    }

    float* StatesOf(std::vector<float>& states, std::size_t environment) const noexcept
    {
        return states.data() + environment * Capacity() * learner_.stateSize_;
    }

    void WriteStates(ByteWriter& out, std::size_t environment) const
    {
        std::size_t const values = Capacity() * learner_.stateSize_;
        out.Floats(learner_.actorState_.data() + environment * values, values);
    }

    /** @brief The actor block of an agent, which its row of the input of the critic holds. */
    float const* Features(std::vector<float> const& critic) const noexcept
    {
        return critic.data() + learner_.critics_.OwnOffset();
    }

    Presence PresenceOf(Row const& row) const noexcept
    {
        if (!row.member)
        {
            return Presence::Absent;
        }
        if (!row.learnable)
        {
            return Presence::Destroyed;
        }
        bool const same = Width() == row.observation.size()
            && std::memcmp(Features(row.critic), row.observation.data(), Width() * sizeof(float)) == 0;
        return same ? Presence::ActiveAsObserved : Presence::Active;
    }

    void WriteStep(ByteWriter& out, std::size_t step, std::size_t environment) const
    {
        Row const* const rows = RowsOf(step, environment);
        bool const sendsNext = SendsNext(step, environment);
        WriteEnd(out, rows[0].end);
        out.U8(sendsNext ? 1 : 0);
        for (std::size_t agent = 0; agent < Capacity(); ++agent)
        {
            out.U8(static_cast<std::uint8_t>(PresenceOf(rows[agent])));
        }
        for (std::size_t agent = 0; agent < Capacity(); ++agent)
        {
            Row const& row = rows[agent];
            Presence const presence = PresenceOf(row);
            if (presence == Presence::Absent)
            {
                continue;
            }
            out.F32(row.reward);
            if (SendsState(step))
            {
                out.Floats(RolloutState(step, environment * Capacity() + agent), learner_.stateSize_);
            }
            if (presence == Presence::Destroyed)
            {
                continue;
            }
            out.F32(row.logProbability);
            out.Floats(row.action.data(), row.action.size());
            out.Floats(row.observation.data(), row.observation.size());
            if (presence == Presence::Active)
            {
                out.Floats(Features(row.critic), Width());
            }
        }
        if (sendsNext)
        {
            WriteNext(out, step, environment);
        }
    }

    /** @brief The agents alive after the step and their actor blocks. */
    void WriteNext(ByteWriter& out, std::size_t step, std::size_t environment) const
    {
        Row const* const rows = RowsOf(step, environment);
        for (std::size_t agent = 0; agent < Capacity(); ++agent)
        {
            bool const alive = nextAlive_[step * learner_.rows_ + environment * Capacity() + agent];
            out.U8(alive ? 1 : 0);
            if (alive)
            {
                out.Floats(Features(rows[agent].nextCritic), Width());
            }
        }
    }

    Row const* RowsOf(std::size_t step, std::size_t environment) const noexcept
    {
        return &learner_.Rollout()[step * learner_.rows_ + environment * Capacity()];
    }

    float const* RolloutState(std::size_t step, std::size_t row) const noexcept
    {
        return learner_.rolloutStates_.data() + (step * learner_.rows_ + row) * learner_.stateSize_;
    }

    /** @brief Whether the input of the critic after `step` is not that of the step that follows, bit for bit. */
    bool SendsNext(std::size_t step, std::size_t environment) const noexcept
    {
        Row const* const rows = RowsOf(step, environment);
        if (step + 1 == Steps() || runtime::EndsEpisode(rows[0].end))
        {
            return true;
        }
        Row const* const following = RowsOf(step + 1, environment);
        for (std::size_t agent = 0; agent < Capacity(); ++agent)
        {
            if (rows[agent].member
                && std::memcmp(rows[agent].nextCritic.data(), following[agent].critic.data(), learner_.criticSize_ * sizeof(float)) != 0)
            {
                return true;
            }
        }
        return false;
    }

    /**
     * @brief The steps of every segment, in the order of a rollout. members_ and starts_ are then those after it.
     * @param rollout Filled with them; null to check them only.
     */
    void ReadSteps(std::vector<Message>& segments, Rollout* rollout)
    {
        members_ = learner_.members_;
        for (Message& segment : segments)
        {
            for (std::size_t environment = segment.header.first; environment < segment.header.first + segment.header.count; ++environment)
            {
                starts_[environment] = ReadFlag(segment.body);
                if (learner_.episodeStarts_[environment] && !starts_[environment])
                {
                    throw std::runtime_error("environment " + std::to_string(environment) + " goes on with an episode the learner does not have");
                }
                pending_[environment] = false;
            }
        }
        for (std::size_t step = 0; step < Steps(); ++step)
        {
            for (Message& segment : segments)
            {
                for (std::size_t index = 0; index < segment.header.count; ++index)
                {
                    ReadStep(segment.body, step, segment.header.first + index, rollout);
                }
            }
            if (rollout != nullptr)
            {
                rollout->EndTeamStep();
            }
        }
    }

    void ReadStep(ByteReader& in, std::size_t step, std::size_t environment, Rollout* rollout)
    {
        runtime::StepEnd const end = ReadEnd(in);
        bool const sendsNext = ReadFlag(in);
        if (!sendsNext && (step + 1 == Steps() || runtime::EndsEpisode(end)))
        {
            throw std::runtime_error("an episode or a rollout ends without its last state");
        }
        ReadPresence(in, environment);
        std::size_t const first = environment * Capacity();
        for (std::size_t agent = 0; agent < Capacity(); ++agent)
        {
            // Without a rollout every row lands in the same one, read and forgotten.
            Row& row = rollout != nullptr ? rollout->Current(first + agent) : row_;
            ReadRow(in, step, presence_[agent], row, features_.data() + agent * Width());
            if (rollout != nullptr)
            {
                std::copy(state_.begin(), state_.end(), learner_.rolloutStates_.begin()
                    + static_cast<std::ptrdiff_t>((step * learner_.rows_ + first + agent) * state_.size()));
            }
            row.end = end;
        }
        if (rollout != nullptr)
        {
            BuildCritics(environment);
            KeepCritics(*rollout, step, environment, false);
            if (pending_[environment])
            {
                KeepCritics(*rollout, step - 1, environment, true);
            }
        }
        if (sendsNext)
        {
            ReadNext(in, environment);
            if (rollout != nullptr)
            {
                BuildCritics(environment);
                KeepCritics(*rollout, step, environment, true);
            }
        }
        pending_[environment] = !sendsNext;
        starts_[environment] = runtime::EndsEpisode(end);
    }

    /** @brief What each agent is at the step: the members of an episode are those present at its first step. */
    void ReadPresence(ByteReader& in, std::size_t environment)
    {
        bool any = false;
        for (std::size_t agent = 0; agent < Capacity(); ++agent)
        {
            std::uint8_t const value = in.U8();
            if (value > static_cast<std::uint8_t>(Presence::ActiveAsObserved))
            {
                throw std::runtime_error("an agent neither present nor absent");
            }
            presence_[agent] = static_cast<Presence>(value);
            bool const member = presence_[agent] != Presence::Absent;
            bool const destroyed = presence_[agent] == Presence::Destroyed;
            std::size_t const row = environment * Capacity() + agent;
            if (starts_[environment] ? destroyed : member != members_[row])
            {
                throw std::runtime_error("agent " + std::to_string(agent) + " of environment " + std::to_string(environment)
                    + " joins or leaves an episode that goes on");
            }
            if (presence_[agent] == Presence::ActiveAsObserved && Width() != learner_.observationSize_)
            {
                throw std::runtime_error("an actor block that cannot be the observation");
            }
            members_[row] = member;
            alive_[row] = member && !destroyed;
            any = any || member;
        }
        if (!any)
        {
            throw std::runtime_error("environment " + std::to_string(environment) + " plays without any agent");
        }
    }

    /** @brief The row of an agent, its critic inputs aside, its actor block into `features` and the state it started from into state_. */
    void ReadRow(ByteReader& in, std::size_t step, Presence presence, Row& row, float* features)
    {
        row.member = presence != Presence::Absent;
        row.learnable = row.member && presence != Presence::Destroyed;
        row.reward = row.member ? in.F32() : 0.F;
        row.logProbability = 0.F;
        std::fill(state_.begin(), state_.end(), 0.F);
        if (row.member && SendsState(step))
        {
            in.Floats(state_.data(), state_.size());
        }
        if (!row.learnable)
        {
            std::fill(row.action.begin(), row.action.end(), 0.F);
            std::fill(row.observation.begin(), row.observation.end(), 0.F);
            return;
        }
        row.logProbability = in.F32();
        in.Floats(row.action.data(), row.action.size());
        in.Floats(row.observation.data(), row.observation.size());
        if (!learner_.trainer_.Distribution().CanGive(row.action.data(), row.observation.data()))
        {
            throw std::runtime_error("an action the policy cannot give");
        }
        if (presence == Presence::Active)
        {
            in.Floats(features, Width());
        }
        else
        {
            std::copy(row.observation.begin(), row.observation.end(), features);
        }
    }

    /** @brief What WriteNext wrote: the living members after the step, in alive_, and their actor blocks. */
    void ReadNext(ByteReader& in, std::size_t environment)
    {
        for (std::size_t agent = 0; agent < Capacity(); ++agent)
        {
            std::size_t const row = environment * Capacity() + agent;
            alive_[row] = ReadFlag(in);
            if (alive_[row] && !members_[row])
            {
                throw std::runtime_error("an agent appears during an episode");
            }
            if (alive_[row])
            {
                in.Floats(features_.data() + agent * Width(), Width());
            }
        }
    }

    /** @brief The input of the critic of the team in alive_ and features_, into critics_. */
    void BuildCritics(std::size_t environment)
    {
        learner_.critics_.Build(features_.data(), members_, alive_, critics_.data(), environment * Capacity());
    }

    /** @brief Copies critics_ to the members' rows of a step, as its input or as the one after it. */
    void KeepCritics(Rollout& rollout, std::size_t step, std::size_t environment, bool next)
    {
        std::size_t const size = learner_.criticSize_;
        for (std::size_t agent = 0; agent < Capacity(); ++agent)
        {
            Row& row = rollout.At(step, environment * Capacity() + agent);
            if (row.member)
            {
                std::copy_n(critics_.data() + agent * size, size, (next ? row.nextCritic : row.critic).begin());
            }
        }
    }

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
