// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file tests/support/environments/shoal_environment.cpp
 * @brief Boats that go home among rocks: a team that writes its observation and its rewards, and describes the values
 *        they are made of. What tests/fixtures/computed_team/compute.json makes of them must be the same bits
 *        (computed_team_tests.cpp). With PPOKIT_SHOAL_QUIET it is the game that writes neither.
 * @details One to three boats start. A boat that touches a rock is lost, with the rock,
 * and comes back between two steps. The curriculum stage "newcomer" lets the last boat join; one named after a fault makes
 * its Write do it.
 */
#include "ppokit/environment/sdk.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <random>
#include <string>

namespace {

constexpr std::size_t Boats = 4;
constexpr std::size_t Rocks = 5;
constexpr int EpisodeSteps = 25;
constexpr int NewcomerStep = 6;
constexpr int AwaySteps = 4;
constexpr double Sea = 4.0;
constexpr double Speed = 0.5;
constexpr double RockRadius = 0.45;
constexpr double CrowdRadius = 1.5;

constexpr std::size_t MateSize = 4;
constexpr std::size_t RockSize = 5;
constexpr std::size_t DangerSize = 6;
#if defined(PPOKIT_SHOAL_QUIET)
constexpr std::size_t ObservationSize = 0;
constexpr std::size_t RewardCount = 0;
#else
constexpr std::size_t ObservationSize = 3 + (Boats - 1) * MateSize + Rocks * RockSize + DangerSize;
constexpr std::size_t RewardCount = 4;
#endif

struct Boat final
{
    double x = 0.0;
    double y = 0.0;
    bool present = false;
    bool lost = false;
    int lostAt = 0;
};

struct Rock final
{
    double x = 0.0;
    double y = 0.0;
    double drift = 0.0;
    bool afloat = false;
};

class Shoal final
{
public:
    static constexpr std::size_t Agents = Boats;
    static constexpr bool ParallelInstances = true;

    Shoal(std::filesystem::path const& /*project*/, std::uint64_t seed) : random_(static_cast<std::uint32_t>(seed)) {}

    static void Describe(ppokit::signals::Catalog& signals)
    {
        signals.Number("clock").Team().Help("The part of the episode that is played");
        signals.Vector("place", 2, "km").Names({"x", "y"});
        signals.Flag("lost");
        signals.Set("mates", Boats - 1, {"x", "y"});
        signals.Set("rocks", Rocks, {"x", "y", "drift"}).Team();
    }

    void WriteTeam(ppokit::signals::Writer& out) const
    {
        if (stage_ != "forgets_the_team") out.Number("clock", Clock());
        if (stage_ == "mistakes_an_agent_for_the_team") out.Flag("lost", false);
        if (stage_ == "forgets_a_set") return;
        auto rocks = out.Set("rocks");
        for (Rock const& rock : rocks_)
            if (rock.afloat) rocks.Add({rock.x, stage_ == "breaks_a_rock" ? std::sqrt(-1.0) : rock.y, rock.drift});
        if (stage_ == "crowds")
            for (std::size_t more = 0; more <= Rocks; ++more) rocks.Add({0.0, 0.0, 0.0});
    }

    void Write(std::size_t agent, ppokit::signals::Writer& out) const
    {
        Boat const& boat = boats_[agent];
        double const place[]{stage_ == "breaks" && agent == 1 ? std::numeric_limits<double>::quiet_NaN() : boat.x, boat.y};
        out.Vector("place", place, 2);
        if (stage_ != "forgets_an_agent" || agent != 0) out.Flag("lost", boat.lost);
        if (stage_ == "mistakes_the_team_for_an_agent") out.Number("clock", 0.0);
        auto mates = out.Set("mates");
        if (stage_ == "shortens") mates.Add({0.0});
        if (stage_ == "goes_back") mates.At(1, {0.0, 0.0});
        std::size_t mate = 0;
        for (std::size_t other = 0; other < Boats; ++other)
        {
            if (other == agent) continue;
            if (boats_[other].present || stage_ == "goes_back") mates.At(mate, {boats_[other].x, boats_[other].y});
            ++mate;
        }
    }

    void ApplyCurriculumStage(std::string const& name, std::string const& /*payload*/) { stage_ = name; }

    void Reset(float* observations, std::uint8_t* available, float* /*world*/)
    {
        step_ = 0;
        std::size_t const first = 1 + random_() % (Boats - 1);
        for (std::size_t agent = 0; agent < Boats; ++agent)
        {
            boats_[agent] = {};
            if (agent < first) Launch(boats_[agent]);
        }
        std::size_t const afloat = random_() % (Rocks + 1);
        for (std::size_t rock = 0; rock < Rocks; ++rock) rocks_[rock] = {Draw(), Draw(), 0.3 * Draw(), rock < afloat};
        Observe(observations, available);
    }

    void ResetEvaluation(std::uint32_t seed, std::uint32_t episode, std::uint32_t /*episodes*/, float* observations,
        std::uint8_t* available, float* world)
    {
        random_.seed(seed + episode);
        Reset(observations, available, world);
    }

    void BeginStep(float* observations, std::uint8_t* available, float* /*world*/)
    {
        for (Boat& boat : boats_)
            if (boat.lost && step_ - boat.lostAt >= AwaySteps) Launch(boat);
        Observe(observations, available);
    }

#if defined(PPOKIT_SHOAL_QUIET)
    ppokit::runtime::StepEnd Step(float const* actions, float* observations, std::uint8_t* available, float* /*world*/)
    {
        Move(actions);
        Observe(observations, available);
        return End();
    }
#else
    ppokit::runtime::StepEnd Step(float const* actions, float* observations, std::uint8_t* available, float* /*world*/,
        double* rewards, double* channels)
    {
        std::array<Boat, Boats> const before = boats_;
        Move(actions);
        Observe(observations, available);
        for (std::size_t agent = 0; agent < Boats; ++agent)
        {
            double* const row = channels + agent * RewardCount;
            std::fill_n(row, RewardCount, 0.0);
            rewards[agent] = 0.0;
            if (!before[agent].present) continue;
            Boat const& boat = boats_[agent];
            row[0] = weights_[0] * (FromHome(before[agent]) - FromHome(boat));
            row[1] = weights_[1] * (boat.lost ? -1.0 : 0.0);
            double crowd = 0.0;
            for (std::size_t other = 0; other < Boats; ++other)
                if (other != agent && boats_[other].present) crowd += Between(boat, boats_[other]) < CrowdRadius ? 1.0 : 0.0;
            row[2] = weights_[2] * crowd;
            double const push = std::clamp(static_cast<double>(actions[agent * 2]), -1.0, 1.0);
            double const turn = std::clamp(static_cast<double>(actions[agent * 2 + 1]), -1.0, 1.0);
            row[3] = weights_[3] * (push * push + turn * turn);
            for (std::size_t channel = 0; channel < RewardCount; ++channel) rewards[agent] += row[channel];
            // Many games add their rewards in simple precision.
            if (stage_ == "adds_in_float")
            {
                float total = 0.F;
                for (std::size_t channel = 0; channel < RewardCount; ++channel) total += static_cast<float>(row[channel]);
                rewards[agent] = static_cast<double>(total);
            }
        }
        return End();
    }

    void SetWeights(double const* weights) { std::copy_n(weights, RewardCount, weights_.begin()); }
    void Weights(double* weights) const { std::copy_n(weights_.begin(), RewardCount, weights); }
#endif

private:
    /** @brief The standard distributions differ from one library to another: the raw draw does not. */
    double Draw() { return Sea * (static_cast<double>(random_()) / 4294967295.0 * 2.0 - 1.0); }
    void Launch(Boat& boat) { boat = {Draw(), Draw(), true, false, 0}; }
    double Clock() const { return static_cast<double>(step_) / EpisodeSteps; }
    static double FromHome(Boat const& boat) { return std::sqrt(boat.x * boat.x + boat.y * boat.y); }
    static double Length(double x, double y) { return std::sqrt(x * x + y * y); }
    static double Between(Boat const& from, Boat const& to) { return Length(to.x - from.x, to.y - from.y); }

    void Move(float const* actions)
    {
        ++step_;
        for (std::size_t agent = 0; agent < Boats; ++agent)
        {
            Boat& boat = boats_[agent];
            if (!boat.present) continue;
            boat.x += Speed * std::clamp(static_cast<double>(actions[agent * 2]), -1.0, 1.0);
            boat.y += Speed * std::clamp(static_cast<double>(actions[agent * 2 + 1]), -1.0, 1.0);
            for (Rock& rock : rocks_)
            {
                if (boat.lost || !rock.afloat || Length(rock.x - boat.x, rock.y - boat.y) >= RockRadius) continue;
                rock.afloat = false;
                boat.lost = true;
                boat.present = false;
                boat.lostAt = step_;
            }
        }
        if (stage_ == "newcomer" && step_ == NewcomerStep) Launch(boats_[Boats - 1]);
    }

    ppokit::runtime::StepEnd End() const
    {
        if (std::none_of(boats_.begin(), boats_.end(), [](Boat const& boat) { return boat.present; }))
            return ppokit::runtime::StepEnd::Terminated;
        return step_ == EpisodeSteps ? ppokit::runtime::StepEnd::Truncated : ppokit::runtime::StepEnd::Running;
    }

    void Observe(float* observations, std::uint8_t* available) const
    {
        for (std::size_t agent = 0; agent < Boats; ++agent)
        {
            available[agent] = boats_[agent].present ? 1 : 0;
            if constexpr (ObservationSize != 0) ObserveFrom(agent, observations + agent * ObservationSize);
        }
    }

    /** @brief own, then the mates, each at its own place, then the rocks afloat, one after the other, then the dangers. */
    void ObserveFrom(std::size_t agent, float* row) const
    {
        std::fill_n(row, ObservationSize, 0.F);
        Boat const& boat = boats_[agent];
        if (!boat.present) return;
        row[0] = static_cast<float>(boat.x / Sea);
        row[1] = static_cast<float>(boat.y / Sea);
        row[2] = static_cast<float>(Clock());
        float* to = row + 3;
        double mates = 0.0;
        double sumOfX = 0.0;
        for (std::size_t other = 0; other < Boats; ++other)
        {
            if (other == agent) continue;
            if (boats_[other].present)
            {
                double const dx = boats_[other].x - boat.x;
                double const dy = boats_[other].y - boat.y;
                to[0] = static_cast<float>(dx / Sea);
                to[1] = static_cast<float>(dy / Sea);
                to[2] = static_cast<float>(Length(dx, dy));
                to[3] = 1.F;
                mates += 1.0;
                sumOfX += dx;
            }
            to += MateSize;
        }
        double nearest = std::numeric_limits<double>::infinity();
        double nearestY = 0.0;
        double widest = -std::numeric_limits<double>::infinity();
        double drifts = 0.0;
        bool any = false;
        for (Rock const& rock : rocks_)
        {
            if (!rock.afloat) continue;
            any = true;
            double const dx = rock.x - boat.x;
            double const dy = rock.y - boat.y;
            double const gap = Length(dx, dy);
            to[0] = 1.F;
            to[1] = static_cast<float>(dx);
            to[2] = static_cast<float>(dy);
            to[3] = gap < 1.0 ? 1.F : 0.F;
            to[4] = std::tanh(static_cast<float>(rock.drift) * 2.F);
            to += RockSize;
            if (gap < nearest)
            {
                nearest = gap;
                nearestY = dy;
            }
            widest = std::max(widest, std::abs(dx));
            drifts += rock.drift;
        }
        to = row + ObservationSize - DangerSize;
        to[0] = static_cast<float>(mates);
        to[1] = static_cast<float>(mates > 0.0 ? sumOfX / mates : 0.0);
        to[2] = static_cast<float>(any ? nearest : 9.0);
        to[3] = static_cast<float>(any ? widest : 0.0);
        to[4] = static_cast<float>(drifts);
        to[5] = static_cast<float>(nearestY);
    }

    std::mt19937 random_;
    std::array<Boat, Boats> boats_{};
    std::array<Rock, Rocks> rocks_{};
    [[maybe_unused]] std::array<double, 4> weights_{1.0, 1.0, 1.0, 1.0};
    int step_ = 0;
    std::string stage_;
};

} // namespace

PPOKIT_ENVIRONMENT(Shoal, "shoal", ObservationSize, 2, RewardCount, 0)
