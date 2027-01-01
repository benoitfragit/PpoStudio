// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief An aircraft whose speed limits move during the episode: the environment of tests/fixtures/dynamic_range.
 * @details The throttle accelerates the aircraft, and the agent is paid to stay in the middle of its limits. They
 * rise and close in from step to step, as with the altitude and the load of a real aircraft, and each episode draws
 * another aircraft. The observation holds the speed and its two limits in m/s, as they are.
 *
 * The file wrong-limits.fixture of the project holds the number of a step: from that step of the run on, the minimum
 * is written above the maximum, as by a simulator with a fault.
 */
#include "ppokit/environment/sdk.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <random>

namespace {

constexpr std::size_t ObservationSize = 3;
constexpr std::size_t ActionSize = 1;
constexpr std::size_t Channels = 1;
constexpr unsigned EpisodeSteps = 64;

class SpeedRangeEnvironment final
{
public:
    static constexpr std::size_t MetricCount = 1;
    static constexpr bool ParallelInstances = true;

    SpeedRangeEnvironment(std::filesystem::path const& project, std::uint64_t seed)
        : random_(static_cast<std::uint32_t>(seed))
    {
        std::ifstream(project / "wrong-limits.fixture") >> wrongFromStep_;
    }

    void Reset(float* observation, float* world)
    {
        static_cast<void>(world);
        std::uniform_real_distribution<double> share(0.0, 1.0);
        slowest_ = 40.0 + 110.0 * share(random_);
        width_ = 60.0 + 90.0 * share(random_);
        phase_ = 6.0 * share(random_);
        step_ = 0;
        inside_ = 0;
        speed_ = Minimum() + (Maximum() - Minimum()) * share(random_);
        Write(observation);
    }

    void ResetEvaluation(std::uint32_t seed, std::uint32_t episode, std::uint32_t /*episodes*/, float* observation,
        float* world)
    {
        random_.seed(seed + episode);
        Reset(observation, world);
    }

    ppokit::runtime::StepEnd Step(float const* action, float* observation, float* /*world*/, double* rewardChannels)
    {
        ++step_;
        ++steps_;
        speed_ += 8.0 * static_cast<double>(action[0]);
        double const centered = 2.0 * (speed_ - Minimum()) / (Maximum() - Minimum()) - 1.0;
        if (std::abs(centered) <= 1.0) ++inside_;
        rewardChannels[0] = -weight_ * std::min(centered * centered, 4.0);
        // The last observation of an episode is read too (the value of a truncated episode): its limits are valid.
        Write(observation);
        return step_ == EpisodeSteps ? ppokit::runtime::StepEnd::Truncated : ppokit::runtime::StepEnd::Running;
    }

    void EpisodeMetrics(double* metrics) const { metrics[0] = static_cast<double>(inside_) / EpisodeSteps; }

    void SetWeights(double const* weights) { weight_ = weights[0]; }
    void Weights(double* weights) const { weights[0] = weight_; }

private:
    double Minimum() const { return slowest_ + 20.0 * std::sin(phase_ + 0.1 * step_); }
    double Maximum() const { return Minimum() + width_ * (1.0 - 0.3 * std::sin(phase_ + 0.07 * step_)); }

    void Write(float* observation) const
    {
        bool const wrong = wrongFromStep_ != 0 && steps_ >= wrongFromStep_;
        observation[0] = static_cast<float>(speed_);
        observation[1] = static_cast<float>(wrong ? Maximum() : Minimum());
        observation[2] = static_cast<float>(wrong ? Minimum() : Maximum());
    }

    std::mt19937 random_;
    double slowest_ = 0.0;
    double width_ = 1.0;
    double phase_ = 0.0;
    double speed_ = 0.0;
    double weight_ = 1.0;
    unsigned step_ = 0;
    unsigned inside_ = 0;
    /** @brief Steps made by this environment, and the one from which its limits are wrong (0: never). */
    unsigned long long steps_ = 0;
    unsigned long long wrongFromStep_ = 0;
};

} // namespace

PPOKIT_ENVIRONMENT(SpeedRangeEnvironment, "speed_range", ObservationSize, ActionSize, Channels, 0)
