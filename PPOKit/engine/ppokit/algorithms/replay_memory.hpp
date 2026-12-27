// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file PPOKit/engine/ppokit/algorithms/replay_memory.hpp
 * @brief The steps DQN and SAC learn from again, long after they were collected.
 */
#pragma once

#include "ppokit/algorithms/algorithm.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ppokit::algorithms {

/**
 * @brief The last steps collected, the oldest replaced first.
 * @details The observation after a step is most often the one the next step starts from: it is
 * kept once for both, which halves the memory a project with images needs.
 */
class ReplayMemory final
{
public:
    /** @param actionSize Values of an action; 1 for the number of a choice. */
    ReplayMemory(std::size_t capacity, std::size_t observationSize, std::size_t environments, std::size_t actionSize = 1)
        : capacity_(capacity), observationSize_(observationSize), actionSize_(actionSize), last_(environments, None)
    {
    }

    std::size_t Size() const noexcept { return steps_.size(); }
    /** @brief Observations held in memory. */
    std::size_t Frames() const noexcept { return frames_.size() - free_.size(); }

    /** @brief Add for a choice, kept as the number it is in task.json (exact in a float: at most 2^24 choices). */
    void Add(std::size_t environment, float const* observation, std::size_t action, float reward, float const* next)
    {
        float const chosen = static_cast<float>(action);
        Add(environment, observation, &chosen, reward, next);
    }

    /**
     * @param action The values of the action.
     * @param next Observation after the step; null when the step terminated its episode.
     */
    void Add(std::size_t environment, float const* observation, float const* action, float reward, float const* next)
    {
        Step step;
        step.reward = reward;
        std::size_t const last = last_[environment];
        bool const continues = last != None && std::equal(frames_[last].begin(), frames_[last].end(), observation);
        step.observation = continues ? last : Keep(observation);
        ++users_[step.observation];
        if (next != nullptr)
        {
            step.following = Keep(next);
            ++users_[step.following];
            ++users_[step.following];
        }
        if (last != None) Release(last);
        last_[environment] = step.following;
        if (Size() < capacity_)
        {
            steps_.push_back(step);
            actions_.insert(actions_.end(), action, action + actionSize_);
            return;
        }
        std::copy_n(action, actionSize_, &actions_[oldest_ * actionSize_]);
        std::swap(steps_[oldest_], step);
        oldest_ = (oldest_ + 1) % capacity_;
        Release(step.observation);
        if (step.following != None) Release(step.following);
    }

    void Clear() noexcept
    {
        steps_.clear();
        actions_.clear();
        frames_.clear();
        users_.clear();
        free_.clear();
        std::fill(last_.begin(), last_.end(), None);
        oldest_ = 0;
    }

    float const* Observation(std::size_t step) const noexcept { return frames_[steps_[step].observation].data(); }
    /** @brief The observation after the step; null when the step terminated its episode. */
    float const* Following(std::size_t step) const noexcept
    {
        std::size_t const frame = steps_[step].following;
        return frame != None ? frames_[frame].data() : nullptr;
    }
    /** @brief The values of the action of the step. */
    float const* Values(std::size_t step) const noexcept { return &actions_[step * actionSize_]; }
    /** @brief The choice of the step. */
    std::size_t Action(std::size_t step) const noexcept { return static_cast<std::size_t>(*Values(step)); }
    float Reward(std::size_t step) const noexcept { return steps_[step].reward; }

private:
    static constexpr std::size_t None = std::numeric_limits<std::size_t>::max();

    struct Step final
    {
        std::size_t observation = None;
        std::size_t following = None;
        float reward = 0.F;
    };

    std::size_t Keep(float const* observation)
    {
        if (free_.empty())
        {
            frames_.emplace_back(observation, observation + observationSize_);
            users_.push_back(0);
            return frames_.size() - 1;
        }
        std::size_t const frame = free_.back();
        free_.pop_back();
        std::copy_n(observation, observationSize_, frames_[frame].begin());
        return frame;
    }

    void Release(std::size_t frame)
    {
        if (--users_[frame] == 0) free_.push_back(frame);
    }

    std::size_t capacity_;
    std::size_t observationSize_;
    std::size_t actionSize_;
    std::size_t oldest_ = 0;
    std::vector<Step> steps_;
    /** @brief The action of every step, one after the other. */
    std::vector<float> actions_;
    std::vector<std::vector<float>> frames_;
    /** @brief Per frame: the steps that read it, and the environment it is the last observation of. */
    std::vector<std::uint8_t> users_;
    std::vector<std::size_t> free_;
    /** @brief Per environment: the observation after its last step. */
    std::vector<std::size_t> last_;
};

/** @brief The collection of an algorithm with a replay memory: SingleAgentAlgorithm::Value and Append, and their checks. */
class ReplayCollection final
{
public:
    /** @param name The algorithm, for the messages. */
    ReplayCollection(char const* name, std::size_t stepsPerUpdate, std::size_t capacity, std::size_t observationSize,
        std::size_t environments, std::size_t actionSize = 1)
        : name_(std::string("PPOKit ") + name + ": "), stepsPerUpdate_(stepsPerUpdate), observationSize_(observationSize),
          memory_(capacity, observationSize, environments, actionSize), pending_(environments)
    {
        for (Following& following : pending_) following.observation.assign(observationSize, 0.F);
    }

    ReplayMemory const& Memory() const noexcept { return memory_; }
    /** @brief For steps lived elsewhere, before the first Append. */
    ReplayMemory& Memory() noexcept { return memory_; }
    std::size_t Environments() const noexcept { return pending_.size(); }
    std::size_t Collected() const noexcept { return collected_; }

    void RequireEnvironment(std::size_t environment) const
    {
        if (environment >= pending_.size())
            throw std::out_of_range(name_ + "environment " + std::to_string(environment) + " of "
                + std::to_string(pending_.size()));
    }

    /** @brief `observation`, once checked. */
    float const* Checked(float const* observation) const
    {
        if (!std::all_of(observation, observation + observationSize_, [](float value) { return std::isfinite(value); }))
            throw std::invalid_argument(name_ + "non-finite observation");
        return observation;
    }

    /** @brief Keeps the observation the step of `environment` led to, for its Append. */
    void Follow(float const* observation, std::size_t environment)
    {
        RequireEnvironment(environment);
        std::copy_n(Checked(observation), observationSize_, pending_[environment].observation.begin());
        pending_[environment].known = true;
    }

    /** @param action What the memory keeps for the action of the step. */
    void Append(AlgorithmStep const& step, float const* action, std::size_t environment)
    {
        RequireEnvironment(environment);
        if (collected_ == stepsPerUpdate_) throw std::logic_error(name_ + "the collected steps wait for an update");
        bool const terminated = step.end == runtime::StepEnd::Terminated;
        Following& following = pending_[environment];
        if (!terminated && !following.known)
            throw std::logic_error(name_ + "a step that does not terminate needs Value on the observation after it");
        float const reward = static_cast<float>(step.reward);
        if (!std::isfinite(reward)) throw std::invalid_argument(name_ + "non-finite reward");
        memory_.Add(environment, Checked(step.observation), action, reward,
            terminated ? nullptr : following.observation.data());
        following.known = false;
        ++collected_;
    }

    /** @brief The collected steps were learned from: the next collection starts. The memory keeps them. */
    void Restart() noexcept { collected_ = 0; }

    void StartEpisodes() noexcept
    {
        for (Following& following : pending_) following.known = false;
    }

    /** @brief Forgets every step, for a training that resumes from a file. */
    void Clear() noexcept
    {
        memory_.Clear();
        collected_ = 0;
        StartEpisodes();
    }

private:
    /** @brief What the last step of an environment led to, until its Append. */
    struct Following final
    {
        std::vector<float> observation;
        bool known = false;
    };

    std::string name_;
    std::size_t stepsPerUpdate_;
    std::size_t observationSize_;
    ReplayMemory memory_;
    std::vector<Following> pending_;
    std::size_t collected_ = 0;
};

} // namespace ppokit::algorithms
