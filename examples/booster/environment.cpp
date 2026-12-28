// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file environment.cpp
 * @brief The booster: it falls flat, turns upright, brakes, and must stop between the arms of a tower.
 * @details The whole game is this class. task.json declares the same values, in the same order.
 * A game, not a model of a real vehicle: every number below was chosen to make it fun and short.
 */
#include "booster_layout.hpp"

#include "ppokit/environment/sdk.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <random>
#include <stdexcept>
#include <string>

namespace {

using Layout = booster::TaskLayout;
using ppokit::runtime::StepEnd;

constexpr std::size_t WorldSize = 11;

class Booster final
{
public:
    static constexpr std::size_t MetricCount = 4;   // caught, side_error, contact_speed, fuel_left
    static constexpr bool ParallelInstances = true; // two games share nothing

    Booster(std::filesystem::path const& /*project*/, std::uint64_t seed)
        : seeds_(seed), weights_(Layout::Reward::DefaultWeights)
    {
    }

    /** @brief A flight of the training: a new start each time. */
    void Reset(float* /*observation*/, float* world) { Start(seeds_(), world); }

    /** @brief A flight of an exam: its start depends on the seed and on its place, on nothing else. */
    void ResetEvaluation(std::uint32_t seed, std::uint32_t episode, std::uint32_t /*episodes*/, float* /*observation*/, float* world)
    {
        Start(1000003ULL * seed + episode, world);
    }

    /** @brief One decision, 0.2 s of flight: move the booster, give the rewards, say if it is over. */
    StepEnd Step(float const* action, float* /*observation*/, float* world, double* rewards)
    {
        double const motor = 0.95 * static_cast<double>(static_cast<int>(action[0])); // times its weight: 0, 0.95 or 1.9
        double const steer = 18.0 * static_cast<double>(static_cast<int>(action[1]) - 1); // -18, 0 or 18 degrees/s2
        for (int i = 0; i < 10 && height_ > 0.0; ++i)
        {
            if (height_ > Ignition) // The long fall: the motor is locked and the flaps hold it flat.
            {
                Move(0.0, 0.8 * (std::copysign(90.0, tilt_) - tilt_) - 1.2 * tiltRate_);
            }
            else
            {
                Move(fuel_ > 0.0 ? motor : 0.0, steer);
            }
        }
        ++steps_;

        bool const arrived = height_ <= 0.0;
        bool const hitTower = side_ > 20.0 && height_ < 75.0;
        bool const lost = std::abs(side_) > 150.0 || height_ > 1100.0 || std::abs(tilt_) > 125.0;
        bool const over = arrived || hitTower || lost;
        caught_ = arrived && std::abs(side_) <= 1.5 && std::abs(sideSpeed_) <= 1.5 && std::abs(speed_) <= 2.5
            && std::abs(tilt_) <= 5.0 && std::abs(tiltRate_) <= 6.0;
        end_ = caught_ ? 1.0 : (over ? -1.0 : 0.0);

        double const harm = 0.5 * std::abs(side_) + std::abs(sideSpeed_) + std::abs(speed_) + 0.3 * std::abs(tilt_)
            + 0.25 * std::abs(tiltRate_);
        rewards[0] = weights_[0] * (caught_ ? 8.0 : 0.0);
        rewards[1] = weights_[1] * (over && !caught_ ? -2.0 - std::min(12.0, 0.5 * harm) : 0.0);
        rewards[2] = weights_[2] * Path();

        Show(world);
        if (over) return StepEnd::Terminated;
        return steps_ == StepLimit ? StepEnd::Truncated : StepEnd::Running;
    }

    void EpisodeMetrics(double* metrics) const
    {
        metrics[0] = caught_ ? 1.0 : 0.0;
        metrics[1] = std::abs(side_);
        metrics[2] = std::abs(speed_);
        metrics[3] = 100.0 * fuel_ / Tank;
    }

    /** @brief What the game knows, in its own units. compute.json makes what the agent sees from it: draw it in Studio. */
    static void Describe(ppokit::signals::Catalog& signals)
    {
        signals.Vector("position", 2, "m").Names({"side", "height"}).Help("From the middle of the arms");
        signals.Vector("speed", 2, "m/s").Names({"side", "vertical"}).Help("Vertical: negative when it falls");
        signals.Number("tilt", "degrees").Help("From upright, positive to the right");
        signals.Number("tilt_rate", "degrees/s");
        signals.Number("thrust").Help("Times its weight");
        signals.Number("fuel", "s").Help("Seconds of motor left, at a thrust equal to the weight");
    }

    void Write(ppokit::signals::Writer& out) const
    {
        double const position[]{side_, height_};
        double const speed[]{sideSpeed_, speed_};
        out.Vector("position", position, 2);
        out.Vector("speed", speed, 2);
        out.Number("tilt", tilt_);
        out.Number("tilt_rate", tiltRate_);
        out.Number("thrust", thrust_);
        out.Number("fuel", fuel_);
    }

    void SetWeights(double const* weights) { std::copy_n(weights, weights_.size(), weights_.begin()); }
    void Weights(double* weights) const { std::copy(weights_.begin(), weights_.end(), weights); }

    /** @brief A stage of curriculum.json: from how far the booster starts. */
    void ApplyCurriculumStage(std::string const& name, std::string const& payload)
    {
        std::string const start = nlohmann::json::parse(payload).value("start", "");
        if (start != "arms" && start != "turn" && start != "flip" && start != "fall")
        {
            throw std::invalid_argument("stage " + name + ": start must be \"arms\", \"turn\", \"flip\" or \"fall\"");
        }
        start_ = start;
    }

private:
    static constexpr double Gravity = 9.81;
    static constexpr double Slice = 0.02;       // s, ten slices for one decision
    static constexpr double Degree = 0.017453292519943295;
    static constexpr double Tank = 30.0;        // enough to hold its own weight for 30 s
    static constexpr double Ignition = 550.0;   // m above the arms: higher up, the motor is locked and the flaps hold it flat
    static constexpr int StepLimit = 250;       // 50 s

    /** @brief The physics: gravity, one motor along the body, the air, and the wind the agent does not see. */
    void Move(double asked, double turn)
    {
        double const sine = std::sin(tilt_ * Degree);
        double const cosine = std::cos(tilt_ * Degree);
        // The air brakes a flat body nine times more than an upright one, and the wind pushes it sideways.
        double const across = 0.000254 + 0.002054 * sine * sine;
        double const along = 0.000254 + 0.002054 * cosine * cosine;
        double const wind = wind_ - sideSpeed_;
        double const sidePush = Gravity * thrust_ * sine + along * wind * std::abs(wind);
        double const push = Gravity * (thrust_ * cosine - 1.0) - across * speed_ * std::abs(speed_);
        double const turning = turn - 0.12 * tiltRate_;

        double time = Slice;
        bool const arrives = height_ + time * (speed_ + 0.5 * time * push) <= 0.0;
        if (arrives) // Stop at the very moment it reaches the arms.
        {
            time = 2.0 * height_ / (std::sqrt(speed_ * speed_ - 2.0 * push * height_) - speed_);
        }
        side_ += time * (sideSpeed_ + 0.5 * time * sidePush);
        height_ = arrives ? 0.0 : height_ + time * (speed_ + 0.5 * time * push);
        sideSpeed_ += time * sidePush;
        speed_ += time * push;
        tilt_ += time * (tiltRate_ + 0.5 * time * turning);
        tiltRate_ += time * turning;
        thrust_ += (asked - thrust_) * (1.0 - std::exp(-time / 0.16)); // The motor takes a moment to answer.
        fuel_ = std::max(0.0, fuel_ - time * thrust_);
        time_ += time;
    }

    /**
     * @brief How close the flight is to a good approach. It guides the training only: the agent never sees it.
     * @details Lean towards the arms, and slow down a little more at each metre.
     */
    double Path() const
    {
        if (height_ > Ignition) return 0.0;
        double const wantedSideSpeed = std::clamp(-0.25 * side_, -8.0, 8.0);
        double const lean = std::clamp(6.0 * (wantedSideSpeed - sideSpeed_), -12.0, 12.0);
        double const turnError = tiltRate_ + std::clamp(1.35 * (tilt_ - lean), -31.0, 31.0);
        double const wantedSpeed = -std::sqrt(9.0 * std::max(height_, 0.0) + 1.0);
        return 0.1 - 0.012 * std::abs(turnError) - 0.02 * std::abs(speed_ - wantedSpeed)
            - 0.02 * std::min(std::abs(sideSpeed_ - wantedSideSpeed), 10.0) - 0.004 * std::min(std::abs(side_), 40.0);
    }

    // Portable draws: std::uniform_real_distribution differs from one standard library to the next.
    double Between(double low, double high)
    {
        return low + (high - low) * static_cast<double>(random_() >> 11U) * (1.0 / 9007199254740992.0);
    }

    void Start(std::uint64_t seed, float* world)
    {
        random_.seed(seed);
        double const way = Between(-1.0, 1.0) < 0.0 ? -1.0 : 1.0;
        if (start_ == "arms") // Upright, just above the arms.
        {
            side_ = Between(-6.0, 6.0);
            height_ = Between(35.0, 80.0);
            speed_ = Between(-18.0, -10.0);
            tilt_ = Between(-5.0, 5.0);
            thrust_ = 1.0;
        }
        else if (start_ == "turn") // Leaning, to be set upright.
        {
            side_ = Between(-20.0, 20.0);
            height_ = Between(180.0, 260.0);
            speed_ = Between(-38.0, -28.0);
            tilt_ = way * Between(15.0, 50.0);
            thrust_ = 0.0;
        }
        else // Flat, motor off: around the height of the flip, or the whole flight.
        {
            side_ = Between(-40.0, 40.0);
            height_ = start_ == "flip" ? Between(Ignition - 50.0, Ignition + 50.0) : Between(850.0, 1000.0);
            speed_ = Between(-64.0, -56.0);
            tilt_ = way * Between(80.0, 95.0);
            thrust_ = 0.0;
        }
        sideSpeed_ = Between(-2.0, 2.0);
        tiltRate_ = Between(-2.0, 2.0);
        wind_ = Between(-8.0, 8.0);
        steps_ = 0;
        fuel_ = Tank;
        time_ = 0.0;
        end_ = 0.0;
        caught_ = false;
        Show(world);
    }

    /** @brief What the agent sees, brought near [-1, 1]; and what the picture shows. */
    void Show(float* world) const
    {
        if (world == nullptr) return; // Nobody watches.
        std::array<double, WorldSize> const shown{
            side_, height_, sideSpeed_, speed_, tilt_, tiltRate_, thrust_, wind_, end_, time_, fuel_ / Tank};
        std::transform(shown.begin(), shown.end(), world, [](double value) { return static_cast<float>(value); });
    }

    std::mt19937_64 seeds_;
    std::mt19937_64 random_;
    std::array<double, Layout::Reward::Count> weights_;
    std::string start_ = "fall";
    double side_ = 0.0;      // m, from the middle of the arms; the tower is on the right
    double height_ = 0.0;    // m, above the arms
    double sideSpeed_ = 0.0; // m/s
    double speed_ = 0.0;     // m/s, negative when it falls
    double tilt_ = 0.0;      // degrees from upright, positive to the right
    double tiltRate_ = 0.0;  // degrees/s
    double thrust_ = 0.0;    // times its weight
    double wind_ = 0.0;      // m/s, constant during a flight
    double fuel_ = Tank;     // seconds of motor left, at a thrust equal to the weight
    double time_ = 0.0;      // s
    double end_ = 0.0;       // 1 caught, -1 lost, 0 in flight
    int steps_ = 0;
    bool caught_ = false;
};

} // namespace

// Exports the class: its task's name and sizes.
PPOKIT_ENVIRONMENT(Booster, "booster", Layout::Observation::Size, Layout::Action::Size, Layout::Reward::Count, WorldSize)
