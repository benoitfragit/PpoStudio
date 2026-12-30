// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file PPOKit/engine/ppokit/collection/collection.hpp
 * @brief A rollout played by others than its learner: the two sides, for one agent and for a team.
 * @details The learner writes a snapshot for each collector (RolloutSharing::Snapshot), each
 * collector plays its environments (Collector) and gives a segment, the learner takes them
 * all (RolloutSharing::Merge) and is then, bit for bit, the learner that played every
 * environment itself: its usual update follows. The bytes are those of ppokit/collection/message.hpp.
 *
 * It rests on two properties. Each environment draws its actions from its own generator
 * (training.json "random": "per_environment"), and the networks give a row the same values
 * whatever the other rows of the pass.
 */
#pragma once

#include "ppokit/collection/byte_stream.hpp"
#include "ppokit/runtime/step_end.hpp"

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace ppokit::collection {

/** @brief The learner's side. Both calls are for an update boundary: no step collected, none pending. */
class RolloutSharing
{
public:
    RolloutSharing() = default;
    RolloutSharing(RolloutSharing const&) = delete;
    RolloutSharing& operator=(RolloutSharing const&) = delete;
    virtual ~RolloutSharing() = default;

    /**
     * @brief What a collector needs to play environments `first` to `first + count - 1` of the next rollout.
     * @return Bytes valid until the next call.
     * @throws std::logic_error during a rollout, std::invalid_argument for environments the learner does not have.
     */
    virtual std::string_view Snapshot(std::size_t first, std::size_t count) = 0;

    /**
     * @brief Takes the segments that hold together every environment once, in any order: the rollout is then full.
     * @throws std::logic_error during a rollout; std::runtime_error, the learner unchanged, for a segment that is
     *         damaged, of other networks or of another policy, and for an environment missing or given twice.
     */
    virtual void Merge(std::vector<std::string_view> const& segments) = 0;
};

/**
 * @brief The collector's side: it plays some environments of a rollout, and learns nothing.
 * @details Load a snapshot, then Act and Observe until Full, then Segment. Each environment has
 * one buffer per argument (ppokit/network/network_abi.h). The memories and the teams of episodes
 * that go on come with the snapshot. This class holds the order of the calls, those that
 * implement it the networks. Playing allocates nothing.
 */
class Collector
{
public:
    Collector() = default;
    Collector(Collector const&) = delete;
    Collector& operator=(Collector const&) = delete;
    virtual ~Collector() = default;

    /** @brief Environments it plays together. */
    virtual std::size_t Environments() const noexcept = 0;

    /**
     * @brief Starts a collection; the one in progress is forgotten.
     * @throws std::runtime_error for damaged bytes, other networks or another number of
     *         environments: nothing changed, and the collection in progress may go on.
     */
    void Load(std::string_view snapshot)
    {
        LoadSnapshot(snapshot);
        phase_ = Phase::Loaded;
    }

    /** @brief The environments were reset: each starts an episode. @throws std::logic_error unless a snapshot was just loaded. */
    void RestartEpisode()
    {
        Require(phase_ == Phase::Loaded, "restarting the episodes comes after a snapshot, before its first step");
        StartEpisodes();
    }

    /**
     * @brief Samples the actions of every environment.
     * @details When it throws, as when Observe does, the collection is over: load a snapshot.
     */
    void Act(float const* const* observations, std::uint8_t const* const* available, float* const* actions)
    {
        Require(phase_ == Phase::Loaded || phase_ == Phase::Playing, "acting comes after a snapshot or an observed step, and before "
                                                                     "the collection is full");
        phase_ = Phase::Failed;
        Decide(observations, available, actions);
        phase_ = Phase::Pending;
    }

    /** @brief Records the step every environment made. */
    void Observe(float const* const* observations, std::uint8_t const* const* available,
        double const* const* rewards, runtime::StepEnd const* ends)
    {
        Require(phase_ == Phase::Pending, "observing a step comes after acting");
        phase_ = Phase::Failed;
        bool const full = Record(observations, available, rewards, ends);
        phase_ = full ? Phase::Full : Phase::Playing;
    }

    /** @brief Every environment played its steps. */
    bool Full() const noexcept { return phase_ == Phase::Full; }

    /** @brief The steps collected, for the learner. @return Bytes valid until the next call. @throws std::logic_error before Full. */
    std::string_view Segment()
    {
        Require(Full(), "a segment comes when every step is collected");
        WriteSegment(segment_);
        return segment_;
    }

protected:
    /** @brief Load, all or nothing. */
    virtual void LoadSnapshot(std::string_view snapshot) = 0;
    virtual void StartEpisodes() = 0;
    virtual void Decide(float const* const* observations, std::uint8_t const* const* available, float* const* actions) = 0;
    /** @return True when the rollout is full. */
    virtual bool Record(float const* const* observations, std::uint8_t const* const* available,
        double const* const* rewards, runtime::StepEnd const* ends) = 0;
    /** @param out Replaced by the segment; its storage is kept from one collection to the next. */
    virtual void WriteSegment(std::string& out) = 0;

private:
    enum class Phase
    {
        /** @brief Nothing to play: no snapshot yet, or the collection failed. */
        Failed,
        Loaded,
        /** @brief Acted: the step is awaited. */
        Pending,
        Playing,
        Full,
    };

    static void Require(bool allowed, char const* rule)
    {
        if (!allowed)
        {
            throw std::logic_error(std::string("PPOKit collector: ") + rule);
        }
    }

    Phase phase_ = Phase::Failed;
    std::string segment_;
};

/** @brief How a step ended, as the messages hold it. */
inline void WriteEnd(ByteWriter& out, runtime::StepEnd end)
{
    out.U8(end == runtime::StepEnd::Running ? 0 : end == runtime::StepEnd::Terminated ? 1 : 2);
}

inline runtime::StepEnd ReadEnd(ByteReader& in)
{
    switch (in.U8())
    {
    case 0:
        return runtime::StepEnd::Running;
    case 1:
        return runtime::StepEnd::Terminated;
    case 2:
        return runtime::StepEnd::Truncated;
    default:
        throw std::runtime_error("an unknown end of step");
    }
}

/** @brief A yes or no. @throws std::runtime_error for anything else. */
inline bool ReadFlag(ByteReader& in)
{
    std::uint8_t const value = in.U8();
    if (value > 1)
    {
        throw std::runtime_error("neither yes nor no");
    }
    return value == 1;
}

/** @brief Runs `body` on the message named `name`, which its errors then name. */
template<typename Body>
void Reading(char const* name, Body&& body)
{
    try
    {
        body();
    }
    catch (std::runtime_error const& failure)
    {
        throw std::runtime_error(std::string(name) + ": " + failure.what());
    }
}

} // namespace ppokit::collection
