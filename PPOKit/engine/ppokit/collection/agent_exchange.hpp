// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file PPOKit/engine/ppokit/collection/agent_exchange.hpp
 * @brief The snapshots and the segments of the PPO learner of one agent (graph::GraphLearnerCore).
 * @details The learner that writes snapshots and the one that plays them are the same class, built
 * from the same project for another number of environments: this file only moves state between them.
 *
 *     snapshot: actor, critic (without the blocks it shares), statistics of the observations and of the values;
 *               then per environment its generator, the state of the actor and that of the critic
 *     segment:  for each step, for each environment: end, observation, action, log-probability, reward, value,
 *               next value, and the states the step started from where an update reads them;
 *               then per environment its generator and its states after the rollout
 *
 * The critic travels because a single agent values its states while it plays.
 */
#pragma once

#include "ppokit/collection/collection.hpp"
#include "ppokit/collection/message.hpp"
#include "ppokit/graph/graph_learner.hpp"
#include "ppokit/runtime/rollout.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ppokit::collection {

/** @brief Reads and fills a learner and its rollout, both of which outlive it. */
class AgentExchange final : public RolloutSharing
{
public:
    /**
     * @param learner Draws per environment (GraphLearnerCore::DrawPerEnvironment), its storage reserved.
     * @param buffer Its rollout, one stream per environment.
     * @param identity Of the task and of the networks.
     */
    AgentExchange(graph::GraphLearnerCore& learner, runtime::DynamicRolloutBuffer& buffer,
        artifacts::ArtifactIdentity const& identity)
        : learner_(learner), buffer_(buffer), networks_(NetworkDigest(identity, learner.recurrent_ ? learner.sequenceLength_ : 1, 1))
    {
    }

    std::string_view Snapshot(std::size_t first, std::size_t count) override
    {
        RequireBoundary();
        Header const header = LearnerHeader();
        ByteWriter out(message_);
        WriteSnapshotHeader(out, header, first, count);
        WritePolicy(out);
        for (std::size_t environment = first; environment < first + count; ++environment)
        {
            WriteEnvironment(out, environment);
        }
        Seal(out);
        return message_;
    }

    /** @brief The collector's side of Snapshot: the learner and its rollout are ready to play. All or nothing. */
    void Load(std::string_view snapshot)
    {
        Message message = Open(snapshot, Kind::Snapshot);
        Reading("snapshot", [&] {
            RequirePlayable(message.header, networks_, Steps(), Environments());
            ByteReader& in = message.body;
            std::vector<graph::Parameter*> const parameters = CollectionParameters();
            std::vector<std::vector<float>> values = ReadParameters(in, parameters);
            std::vector<core::RunningMoments> const observations = ReadMoments(in, learner_.observationNormalizer_.Moments().size());
            std::vector<core::RunningMoments> const targets = ReadMoments(in, learner_.valueNormalizer_.Enabled() ? 1 : 0);
            Environment environments = ReadEnvironments(in, Environments());
            in.RequireEnd();

            for (std::size_t index = 0; index < parameters.size(); ++index)
            {
                parameters[index]->value.swap(values[index]);
            }
            learner_.CopySharedValues();
            if (!observations.empty())
            {
                learner_.observationNormalizer_.Restore(observations);
            }
            if (!targets.empty())
            {
                learner_.valueNormalizer_.Restore(targets.front());
            }
            Apply(0, std::move(environments));
            learner_.ForgetKeptValues();
            learner_.updates_ = message.header.updates;
            learner_.recordedSteps_ = 0;
            buffer_.Clear();
            played_ = message.header;
        });
    }

    /** @brief The collector's side of Merge: the full rollout of the snapshot loaded. */
    void WriteSegment(std::string& bytes) const
    {
        Header header = played_;
        header.kind = Kind::Segment;
        ByteWriter out(bytes);
        WriteHeader(out, header);
        for (std::size_t index = 0; index < buffer_.Size(); ++index)
        {
            WriteStep(out, index);
        }
        for (std::size_t environment = 0; environment < Environments(); ++environment)
        {
            WriteEnvironment(out, environment);
        }
        Seal(out);
    }

    void Merge(std::vector<std::string_view> const& segments) override
    {
        RequireBoundary();
        std::vector<Message> opened = OpenSegments(segments, LearnerHeader());
        // Read twice: a first time to refuse, a second one to keep.
        std::vector<Message> checked = opened;
        std::vector<Environment> after;
        Reading("segment", [&] {
            ReadSteps(checked, false);
            for (Message& message : checked)
            {
                after.push_back(ReadEnvironments(message.body, message.header.count));
                message.body.RequireEnd();
            }
        });
        try
        {
            ReadSteps(opened, true);
        }
        catch (...)
        {
            learner_.recordedSteps_ = 0;
            buffer_.Clear();
            throw;
        }
        for (std::size_t index = 0; index < opened.size(); ++index)
        {
            Apply(opened[index].header.first, std::move(after[index]));
        }
        learner_.ForgetKeptValues();
    }

private:
    /** @brief What some environments go on from: their generators, and the states of both networks. */
    struct Environment final
    {
        std::vector<std::mt19937> generators;
        std::vector<float> actorStates;
        std::vector<float> criticStates;
    };

    std::size_t Environments() const noexcept { return buffer_.Streams(); }
    std::size_t Steps() const noexcept { return buffer_.Capacity() / buffer_.Streams(); }

    void RequireBoundary() const
    {
        if (buffer_.Size() != 0)
        {
            throw std::logic_error("PPOKit collection: a rollout is shared from an update boundary (an empty rollout)");
        }
    }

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

    /** @brief The actor, then the critic without its copies of the actor's blocks: one Adam trains the same list. */
    std::vector<graph::Parameter*> CollectionParameters() { return learner_.JointParameters(); }

    void WritePolicy(ByteWriter& out)
    {
        WriteParameters(out, CollectionParameters());
        WriteMoments(out, learner_.observationNormalizer_.Moments());
        if (learner_.valueNormalizer_.Enabled())
        {
            WriteMoments(out, {learner_.valueNormalizer_.Moments()});
        }
    }

    void WriteEnvironment(ByteWriter& out, std::size_t environment) const
    {
        WriteGenerator(out, learner_.environmentRandom_[environment]);
        out.Floats(learner_.actorState_.data() + environment * learner_.actorStateSize_, learner_.actorStateSize_);
        out.Floats(learner_.criticState_.data() + environment * learner_.criticStateSize_, learner_.criticStateSize_);
    }

    Environment ReadEnvironments(ByteReader& in, std::size_t count) const
    {
        Environment read;
        read.actorStates.resize(count * learner_.actorStateSize_);
        read.criticStates.resize(count * learner_.criticStateSize_);
        for (std::size_t environment = 0; environment < count; ++environment)
        {
            read.generators.push_back(ReadGenerator(in));
            in.Floats(read.actorStates.data() + environment * learner_.actorStateSize_, learner_.actorStateSize_);
            in.Floats(read.criticStates.data() + environment * learner_.criticStateSize_, learner_.criticStateSize_);
        }
        return read;
    }

    void Apply(std::size_t first, Environment read) noexcept
    {
        for (std::size_t index = 0; index < read.generators.size(); ++index)
        {
            learner_.environmentRandom_[first + index] = read.generators[index];
        }
        std::copy(read.actorStates.begin(), read.actorStates.end(), learner_.actorState_.begin() + Offset(first, learner_.actorStateSize_));
        std::copy(read.criticStates.begin(), read.criticStates.end(),
            learner_.criticState_.begin() + Offset(first, learner_.criticStateSize_));
    }

    static std::ptrdiff_t Offset(std::size_t row, std::size_t width) noexcept { return static_cast<std::ptrdiff_t>(row * width); }

    /**
     * @brief Whether an update reads the state of the actor (of the critic) at `step`: the first
     *        step of a sequence; with running statistics of the observations every state of the
     *        actor. The states an episode starts from are zeros, which nobody sends.
     */
    bool SendsActorState(std::size_t step) const noexcept
    {
        return learner_.actorStateSize_ != 0 && (SendsCriticState(step) || learner_.observationNormalizer_.Running());
    }
    bool SendsCriticState(std::size_t step) const noexcept { return step % learner_.sequenceLength_ == 0; }

    void WriteStep(ByteWriter& out, std::size_t index) const
    {
        runtime::DynamicTransition const& row = buffer_[index];
        std::size_t const step = index / Environments();
        WriteEnd(out, row.end);
        out.Floats(row.observation.data(), row.observation.size());
        out.Floats(row.action.data(), row.action.size());
        out.F64(row.logProbability);
        out.F64(row.reward);
        out.F64(row.value);
        out.F64(row.nextValue);
        if (SendsActorState(step))
        {
            out.Floats(learner_.rolloutActorStates_.data() + index * learner_.actorStateSize_, learner_.actorStateSize_);
        }
        if (SendsCriticState(step))
        {
            out.Floats(learner_.rolloutCriticStates_.data() + index * learner_.criticStateSize_, learner_.criticStateSize_);
        }
    }

    /**
     * @brief The steps of every segment, in the order of a rollout: step after step, environment after environment.
     * @param keep Fills the rollout; without it the steps are only checked.
     */
    void ReadSteps(std::vector<Message>& segments, bool keep)
    {
        row_.observation.resize(learner_.observationSize_);
        row_.action.resize(learner_.actionSize_);
        actorState_.resize(learner_.actorStateSize_);
        criticState_.resize(learner_.criticStateSize_);
        std::size_t index = 0;
        for (std::size_t step = 0; step < Steps(); ++step)
        {
            for (Message& segment : segments)
            {
                for (std::size_t environment = 0; environment < segment.header.count; ++environment, ++index)
                {
                    ReadStep(segment.body, step);
                    if (keep)
                    {
                        Keep(index);
                    }
                }
            }
        }
    }

    /** @brief One step into row_ and the states it started from. */
    void ReadStep(ByteReader& in, std::size_t step)
    {
        row_.end = ReadEnd(in);
        in.Floats(row_.observation.data(), row_.observation.size());
        in.Floats(row_.action.data(), row_.action.size());
        row_.logProbability = in.F64();
        row_.reward = in.F64();
        row_.value = in.F64();
        row_.nextValue = in.F64();
        if (!learner_.distribution_.CanGive(row_.action.data(), row_.observation.data()))
        {
            throw std::runtime_error("an action the policy cannot give");
        }
        std::fill(actorState_.begin(), actorState_.end(), 0.F);
        std::fill(criticState_.begin(), criticState_.end(), 0.F);
        if (SendsActorState(step))
        {
            in.Floats(actorState_.data(), actorState_.size());
        }
        if (SendsCriticState(step))
        {
            in.Floats(criticState_.data(), criticState_.size());
        }
    }

    /** @brief Appends row_ to the rollout, where it is row `index`. */
    void Keep(std::size_t index)
    {
        buffer_.Append(row_, index % Environments());
        std::copy(actorState_.begin(), actorState_.end(), learner_.rolloutActorStates_.begin() + Offset(index, actorState_.size()));
        std::copy(criticState_.begin(), criticState_.end(), learner_.rolloutCriticStates_.begin() + Offset(index, criticState_.size()));
        learner_.recordedSteps_ += learner_.recurrent_ ? 1 : 0;
    }

    graph::GraphLearnerCore& learner_;
    runtime::DynamicRolloutBuffer& buffer_;
    std::uint64_t networks_;
    /** @brief Of the snapshot being played (Load). */
    Header played_;
    /** @brief Storage kept from one message to the next. */
    std::string message_;
    std::string policy_;
    runtime::DynamicTransition row_;
    std::vector<float> actorState_;
    std::vector<float> criticState_;
};

} // namespace ppokit::collection
