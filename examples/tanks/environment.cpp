// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file environment.cpp
 * @brief The quadruple-tank plant: two pumps fill four tanks, the agent holds the two lower levels on their set points.
 * @details task.json declares the same values in the same order; plant.hpp holds the physics. One decision every
 * 15 s, 132 decisions per episode. Everything random comes from the seed, and none of it depends on the actions.
 */
#include "tanks_layout.hpp"
#include "pid.hpp"

#include "ppokit/environment/sdk.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <random>

namespace {

using Layout = tanks::TaskLayout;
using ppokit::runtime::StepEnd;

constexpr int Targets = 4;                                  // set-point pairs of an episode
constexpr std::size_t WorldHead = 24;
constexpr std::size_t WorldSize = WorldHead + 4 * (plant::EpisodeSteps + 1);

class Tanks final
{
public:
    static constexpr std::size_t MetricCount = 3;           // level_error_cm, overflows, pump_energy_wh
    static constexpr bool ParallelInstances = true;         // no state is shared between two games

    Tanks(std::filesystem::path const& /*project*/, std::uint64_t seed)
        : seeds_(seed), weights_(Layout::Reward::DefaultWeights)
    {
    }

    // Training: each episode takes the next seed of the environment's own stream.
    void Reset(float* observation, float* world) { Start(seeds_(), observation, world); }

    // Evaluation: the episode depends on the suite's seed and its place alone, not on what was played before.
    void ResetEvaluation(std::uint32_t seed, std::uint32_t episode, std::uint32_t /*episodes*/, float* observation,
        float* world)
    {
        std::seed_seq sequence{seed, episode, 0x74616E6BU};
        std::array<std::uint32_t, 2> words{};
        sequence.generate(words.begin(), words.end());
        Start((static_cast<std::uint64_t>(words[0]) << 32U) | words[1], observation, world);
    }

    StepEnd Step(float const* action, float* observation, float* world, double* rewards)
    {
        std::array<double, 2> const previous = volts_;
        for (int pump = 0; pump < 2; ++pump)
        {
            double const a = std::clamp(static_cast<double>(action[pump]), -1.0, 1.0);
            volts_[pump] = 0.5 * plant::MaximumVoltage * (a + 1.0);
        }
        unsigned spilled = 0;
        for (int substep = 0; substep < plant::Substeps; ++substep)
        {
            spilled |= plant::Integrate(levels_, gain_[0] * plant::Gain1 * volts_[0], gain_[1] * plant::Gain2 * volts_[1]);
        }
        int newSpills = 0;
        int spillingNow = 0;
        for (unsigned tank = 0; tank < 4; ++tank)
        {
            bool const now = (spilled >> tank) & 1U;
            spillingNow += now ? 1 : 0;
            newSpills += now && !((spilling_ >> tank) & 1U) ? 1 : 0;
        }
        spilling_ = spilled;
        overflows_ += newSpills;
        for (double const v : volts_)
        {
            double const share = v / plant::MaximumVoltage;
            energy_ += plant::PumpWatts * share * share * share * plant::DecisionSeconds / 3600.0;
        }

        double const error = 0.5 * (std::abs(SetPoint(0) - levels_[0]) + std::abs(SetPoint(1) - levels_[1]));
        errorSum_ += error;
        ++steps_;
        rewards[0] = weights_[0] * (-error / RewardScale);
        rewards[1] = weights_[1] * -0.5 * (std::abs(volts_[0] - previous[0]) + std::abs(volts_[1] - previous[1]))
            / (0.5 * plant::MaximumVoltage);
        rewards[2] = weights_[2] * -static_cast<double>(spillingNow);
        Record();

        // Wear: the gain of each pump only goes down, at its own pace.
        for (int pump = 0; pump < 2; ++pump)
        {
            gain_[pump] = std::max(MinimumGain, gain_[pump] - wear_[pump] * (0.5 + Uniform()));
        }
        while (target_ + 1 < Targets && steps_ >= changes_[target_ + 1]) ++target_;
        Measure();
        Observe(observation, world);
        std::copy_n(observation, observed_.size(), observed_.begin());
        return steps_ == plant::EpisodeSteps ? StepEnd::Truncated : StepEnd::Running;
    }

    void EpisodeMetrics(double* metrics) const
    {
        metrics[0] = 100.0 * errorSum_ / std::max(steps_, 1);
        metrics[1] = static_cast<double>(overflows_);
        metrics[2] = energy_;
    }

    // The PID of pi_controller.cpp, for an agent that learns by copying it. It reads what the agent reads.
    void Teacher(float* action) { teacher_.Decide(observed_.data(), action); }

    /** @brief What the game knows, in its own units: Studio can draw an observation from it. */
    static void Describe(ppokit::signals::Catalog& signals)
    {
        signals.Vector("levels", 4, "m").Names({"tank_1", "tank_2", "tank_3", "tank_4"}).Help("As the transmitters read them, noise included");
        signals.Vector("set_points", 2, "m").Names({"tank_1", "tank_2"});
        signals.Vector("integral", 2, "m s").Names({"tank_1", "tank_2"}).Help("Running sum of the errors, limited");
        signals.Vector("pumps", 2, "V").Names({"pump_1", "pump_2"});
    }

    void Write(ppokit::signals::Writer& out) const
    {
        double const setPoints[]{SetPoint(0), SetPoint(1)};
        out.Vector("levels", measured_.data(), measured_.size());
        out.Vector("set_points", setPoints, 2);
        out.Vector("integral", integral_.data(), integral_.size());
        out.Vector("pumps", volts_.data(), volts_.size());
    }

    void SetWeights(double const* weights) { std::copy_n(weights, weights_.size(), weights_.begin()); }
    void Weights(double* weights) const { std::copy(weights_.begin(), weights_.end(), weights); }

private:
    static constexpr double RewardScale = 0.05;             // m of mean error for a reward of -1
    static constexpr double LowestRest = 3.0;               // V: set points are levels at rest under
    static constexpr double HighestRest = 8.0;              // V: voltages of this range, so a worn pump reaches them
    static constexpr double SensorNoise = 0.003;            // m, standard deviation of a level transmitter
    static constexpr double MinimumGain = 0.80;
    static constexpr double IntegralLimit = 3.0;            // m s

    // Portable draws: std::uniform_real_distribution differs from one standard library to the next.
    double Uniform() { return static_cast<double>(random_() >> 11U) * (1.0 / 9007199254740992.0); }
    double Uniform(double low, double high) { return low + (high - low) * Uniform(); }
    double Normal()
    {
        double const radius = std::sqrt(-2.0 * std::log(1.0 - Uniform()));
        return radius * std::cos(6.283185307179586 * Uniform());
    }

    double SetPoint(int tank) const { return setPoints_[target_][tank]; }

    void Start(std::uint64_t seed, float* observation, float* world)
    {
        random_.seed(seed);
        // The plant was at rest at some operating point, more or less.
        for (double& v : volts_) v = Uniform(LowestRest, HighestRest);
        levels_ = plant::Rest(volts_[0], volts_[1]);
        for (double& level : levels_) level = std::min(level * Uniform(0.85, 1.15), plant::TankHeight);
        for (int target = 0; target < Targets; ++target)
        {
            double const v1 = Uniform(LowestRest, HighestRest);
            double const v2 = Uniform(LowestRest, HighestRest);
            auto const rest = plant::Rest(v1, v2);
            setPoints_[target] = {rest[0], rest[1]};
            // A new target every 495 s, give or take about 100 s.
            changes_[target] = target == 0 ? 0 : 33 * target - 7 + static_cast<int>(Uniform(0.0, 14.0));
        }
        for (int pump = 0; pump < 2; ++pump)
        {
            gain_[pump] = Uniform(0.88, 1.0);
            wear_[pump] = Uniform(0.0, 3.0e-4);             // per decision: up to 6 % over an episode
        }
        integral_ = {0.0, 0.0};
        errorSum_ = 0.0;
        energy_ = 0.0;
        overflows_ = 0;
        spilling_ = 0;
        steps_ = 0;
        target_ = 0;
        history_.fill(0.0F);
        Record();
        Measure();
        Observe(observation, world);
        std::copy_n(observation, observed_.size(), observed_.begin());
        teacher_.Start(observed_.data());
    }

    void Record()
    {
        float* const sample = history_.data() + 4 * steps_;
        sample[0] = static_cast<float>(levels_[0]);
        sample[1] = static_cast<float>(levels_[1]);
        sample[2] = static_cast<float>(SetPoint(0));
        sample[3] = static_cast<float>(SetPoint(1));
    }

    // What the level transmitters read, and the running integral of the error that they show.
    void Measure()
    {
        for (int tank = 0; tank < 4; ++tank)
        {
            measured_[tank] = std::clamp(levels_[tank] + SensorNoise * Normal(), 0.0, plant::TankHeight);
        }
        if (steps_ == 0) return;
        for (int tank = 0; tank < 2; ++tank)
        {
            integral_[tank] = std::clamp(integral_[tank] + (SetPoint(tank) - measured_[tank]) * plant::DecisionSeconds,
                -IntegralLimit, IntegralLimit);
        }
    }

    // What the agent sees, brought near [-1, 1]. No level is known except through its transmitter,
    // and the wear of the pumps is not seen at all.
    void Observe(float* observation, float* world) const
    {
        static_assert(Layout::Observation::Size == 12, "task.json and environment.cpp differ");
        for (int tank = 0; tank < 4; ++tank) observation[tank] = static_cast<float>((measured_[tank] - 0.15) / 0.15);
        for (int tank = 0; tank < 2; ++tank)
        {
            observation[4 + tank] = static_cast<float>((SetPoint(tank) - 0.15) / 0.15);
            observation[6 + tank] = static_cast<float>(std::clamp((SetPoint(tank) - measured_[tank]) / 0.05, -3.0, 3.0));
            observation[8 + tank] = static_cast<float>(integral_[tank]);
            observation[10 + tank] = static_cast<float>(volts_[tank] / (0.5 * plant::MaximumVoltage) - 1.0);
        }

        if (world == nullptr) return;
        std::array<double, WorldHead> const head{static_cast<double>(steps_), levels_[0], levels_[1], levels_[2],
            levels_[3], measured_[0], measured_[1], measured_[2], measured_[3], SetPoint(0), SetPoint(1), volts_[0],
            volts_[1], gain_[0], gain_[1], static_cast<double>(spilling_ & 1U), static_cast<double>((spilling_ >> 1U) & 1U),
            static_cast<double>((spilling_ >> 2U) & 1U), static_cast<double>((spilling_ >> 3U) & 1U),
            static_cast<double>(overflows_), energy_, 100.0 * errorSum_ / std::max(steps_, 1), 0.0, 0.0};
        for (std::size_t i = 0; i < WorldHead; ++i) world[i] = static_cast<float>(head[i]);
        std::copy(history_.begin(), history_.end(), world + WorldHead);
    }

    std::mt19937_64 seeds_;
    std::mt19937_64 random_;
    std::array<double, Layout::Reward::Count> weights_;
    plant::Levels levels_{};
    plant::Levels measured_{};
    std::array<std::array<double, 2>, Targets> setPoints_{};
    std::array<int, Targets> changes_{};
    std::array<double, 2> volts_{};
    std::array<double, 2> gain_{};
    std::array<double, 2> wear_{};
    std::array<double, 2> integral_{};
    std::array<float, 4 * (plant::EpisodeSteps + 1)> history_{};
    std::array<float, Layout::Observation::Size> observed_{};   // what the teacher reads
    plant::Controller teacher_{plant::BestPid};
    double errorSum_ = 0.0;
    double energy_ = 0.0;
    int overflows_ = 0;
    unsigned spilling_ = 0;
    int steps_ = 0;
    int target_ = 0;
};

} // namespace

PPOKIT_ENVIRONMENT(Tanks, "tanks", Layout::Observation::Size, Layout::Action::Size, Layout::Reward::Count, WorldSize)
