// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file tests/support/environments/beacon_environment.cpp
 * @brief A cart that joins a beacon. It writes its observation, and describes the values it is made of: what
 *        tests/fixtures/computed/compute.json computes must be the same bits (computed_project_tests.cpp).
 *        With PPOKIT_BEACON_QUIET it is the game that writes no observation: it only describes its values.
 */
#include "ppokit/environment/sdk.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <random>

namespace {

constexpr double Track = 3.0;
constexpr double FastestSpeed = 0.7;
constexpr int EpisodeSteps = 24;
#if defined(PPOKIT_BEACON_QUIET)
constexpr std::size_t ObservationSize = 0;
constexpr std::size_t RewardCount = 0;
#else
constexpr std::size_t ObservationSize = 3;
constexpr std::size_t RewardCount = 1;
#endif

class Beacon final
{
public:
    static constexpr bool ParallelInstances = true;

    Beacon(std::filesystem::path const& /*project*/, std::uint64_t seed) : random_(static_cast<std::uint32_t>(seed)) {}

    static void Describe(ppokit::signals::Catalog& signals)
    {
        signals.Vector("place", 2, "m").Names({"cart", "beacon"});
        signals.Number("speed", "m/s");
        signals.Flag("near");
    }

    void Write(ppokit::signals::Writer& out) const
    {
        double const place[]{cart_, beacon_};
        out.Vector("place", place, 2);
        out.Number("speed", speed_);
        out.Flag("near", std::abs(beacon_ - cart_) < 0.5);
    }

    void Reset(float* observation, float* /*world*/)
    {
        // The standard distributions differ from one library to another: the raw draw does not.
        auto const draw = [this] { return Track * (static_cast<double>(random_()) / 4294967295.0 * 2.0 - 1.0); };
        cart_ = draw();
        beacon_ = draw();
        speed_ = 0.0;
        step_ = 0;
        Observe(observation);
    }

#if defined(PPOKIT_BEACON_QUIET)
    ppokit::runtime::StepEnd Step(float const* action, float* observation, float* /*world*/)
    {
        return Move(action, observation);
    }
#else
    ppokit::runtime::StepEnd Step(float const* action, float* observation, float* /*world*/, double* channels)
    {
        auto const end = Move(action, observation);
        channels[0] = -weight_ * std::abs(beacon_ - cart_);
        return end;
    }

    void SetWeights(double const* weights) { weight_ = weights[0]; }
    void Weights(double* weights) const { weights[0] = weight_; }
#endif

private:
    ppokit::runtime::StepEnd Move(float const* action, float* observation)
    {
        speed_ = std::clamp(speed_ + 0.2 * static_cast<double>(action[0]), -FastestSpeed, FastestSpeed);
        cart_ += speed_;
        ++step_;
        Observe(observation);
        if (std::abs(cart_) > 2.0 * Track) return ppokit::runtime::StepEnd::Terminated;
        return step_ == EpisodeSteps ? ppokit::runtime::StepEnd::Truncated : ppokit::runtime::StepEnd::Running;
    }

    void Observe(float* observation) const
    {
        if constexpr (ObservationSize == 0) return;
        observation[0] = static_cast<float>(static_cast<double>(step_) / EpisodeSteps);
        observation[1] = static_cast<float>((beacon_ - cart_) / Track);
        observation[2] = static_cast<float>(std::sin(speed_));
    }

    std::mt19937 random_;
    double cart_ = 0.0;
    double beacon_ = 0.0;
    double speed_ = 0.0;
    [[maybe_unused]] double weight_ = 1.0;
    int step_ = 0;
};

} // namespace

PPOKIT_ENVIRONMENT(Beacon, "beacon", ObservationSize, 1, RewardCount, 0)
