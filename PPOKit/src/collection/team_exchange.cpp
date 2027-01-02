// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Writing and reading the snapshots and the segments of a team.
 */
#include "ppokit/collection/team_exchange.hpp"

#include "ppokit/runtime/step_end.hpp"

#include <cstring>
#include <random>
#include <stdexcept>

namespace ppokit::collection {

TeamExchange::TeamExchange(graph::TeamGraphLearner& learner, artifacts::ArtifactIdentity const& identity)
    : learner_(learner), networks_(NetworkDigest(identity, SequenceLength(), learner.capacity_)),
      members_(learner.rows_, false), alive_(learner.rows_, false), starts_(learner.environments_, false),
      pending_(learner.environments_, false), presence_(learner.capacity_, Presence::Absent),
      features_(learner.capacity_ * learner.featureWidth_), critics_(learner.capacity_ * learner.criticSize_),
      state_(learner.stateSize_)
{
    row_.observation.resize(learner.observationSize_);
    row_.action.resize(learner.actionSize_);
}

std::string_view TeamExchange::Snapshot(std::size_t first, std::size_t count)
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

void TeamExchange::Load(std::string_view snapshot)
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

void TeamExchange::BeforeAct()
{
    if (learner_.trainer_.CollectedTeamSteps() == 0)
    {
        starts_ = learner_.episodeStarts_;
    }
}

void TeamExchange::AfterObserve()
{
    std::copy(learner_.alive_.begin(), learner_.alive_.end(),
        nextAlive_.begin() + static_cast<std::ptrdiff_t>((learner_.trainer_.CollectedTeamSteps() - 1) * learner_.rows_));
}

void TeamExchange::WriteSegment(std::string& bytes) const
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

void TeamExchange::Merge(std::vector<std::string_view> const& segments)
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

Header TeamExchange::LearnerHeader()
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

void TeamExchange::WritePolicy(ByteWriter& out)
{
    WriteParameters(out, learner_.models_.Actor().Parameters());
    WriteMoments(out, learner_.ObservationStatistics().Moments());
}

float* TeamExchange::StatesOf(std::vector<float>& states, std::size_t environment) const noexcept
{
    return states.data() + environment * Capacity() * learner_.stateSize_;
}

void TeamExchange::WriteStates(ByteWriter& out, std::size_t environment) const
{
    std::size_t const values = Capacity() * learner_.stateSize_;
    out.Floats(learner_.actorState_.data() + environment * values, values);
}

float const* TeamExchange::Features(std::vector<float> const& critic) const noexcept
{
    return critic.data() + learner_.critics_.OwnOffset();
}

TeamExchange::Presence TeamExchange::PresenceOf(Row const& row) const noexcept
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

void TeamExchange::WriteStep(ByteWriter& out, std::size_t step, std::size_t environment) const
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

void TeamExchange::WriteNext(ByteWriter& out, std::size_t step, std::size_t environment) const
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

TeamExchange::Row const* TeamExchange::RowsOf(std::size_t step, std::size_t environment) const noexcept
{
    return &learner_.Rollout()[step * learner_.rows_ + environment * Capacity()];
}

float const* TeamExchange::RolloutState(std::size_t step, std::size_t row) const noexcept
{
    return learner_.rolloutStates_.data() + (step * learner_.rows_ + row) * learner_.stateSize_;
}

bool TeamExchange::SendsNext(std::size_t step, std::size_t environment) const noexcept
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

void TeamExchange::ReadSteps(std::vector<Message>& segments, Rollout* rollout)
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
            // A collector may have restarted this environment independently. Only the
            // validated second pass commits the reset. The critic lives on the learner.
            if (rollout != nullptr && starts_[environment])
                learner_.trainer_.ClearCriticMemory(environment * Capacity(), Capacity());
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

void TeamExchange::ReadStep(ByteReader& in, std::size_t step, std::size_t environment, Rollout* rollout)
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

void TeamExchange::ReadPresence(ByteReader& in, std::size_t environment)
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

void TeamExchange::ReadRow(ByteReader& in, std::size_t step, Presence presence, Row& row, float* features)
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

void TeamExchange::ReadNext(ByteReader& in, std::size_t environment)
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

void TeamExchange::BuildCritics(std::size_t environment)
{
    learner_.critics_.Build(features_.data(), members_, alive_, critics_.data(), environment * Capacity());
}

void TeamExchange::KeepCritics(Rollout& rollout, std::size_t step, std::size_t environment, bool next)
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

} // namespace ppokit::collection
