// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file tests/support/environments/signal_game_environment.cpp
 * @brief A game of one agent that describes a signal of each kind (tests/integration/signals_tests.cpp).
 * @details The name of its curriculum stage chooses what its Write does wrong; "sound" does nothing wrong.
 */
#include "ppokit/environment/sdk.hpp"

#include <array>
#include <cstdint>
#include <filesystem>
#include <string>

namespace {

class SignalGame final
{
public:
    SignalGame(std::filesystem::path const& /*project*/, std::uint64_t seed) : step_(static_cast<double>(seed)) {}

    static void Describe(ppokit::signals::Catalog& signals)
    {
        auto& speed = signals.Number("flight.speed", "m/s");
        signals.Vector("flight.velocity", 3, "m/s").Names({"north", "east", "up"}).Help("In the \"local\" horizon\n");
        speed.Help("Air speed");
        signals.Flag("gear_down");
        signals.Category("phase", {"taxi", "climb", "cruise"});
        signals.Number("costly");
    }

    void Write(ppokit::signals::Writer& out) const
    {
        if (fault_ == "forgets" && step_ > 100.0) return;
        out.Number(fault_ == "misspells" ? "flight.sped" : "flight.speed", 0.1 * step_);
        std::array<double, 3> const velocity{step_, -step_, 1.0 / 3.0};
        if (fault_ != "forgets_one") out.Vector("flight.velocity", velocity.data(), fault_ == "shortens" ? 2 : 3);
        if (fault_ == "confuses") out.Number("gear_down", 1.0);
        out.Flag("gear_down", static_cast<int>(step_) % 2 == 0);
        out.Category("phase", fault_ == "invents" ? 3 : static_cast<int>(step_) % 3);
        if (out.Wants("costly")) out.Number("costly", 7.0);
    }

    void ApplyCurriculumStage(std::string const& name, std::string const& /*payload*/) { fault_ = name; }

    void Reset(float* observation, float* /*world*/) { observation[0] = static_cast<float>(step_); }

    ppokit::runtime::StepEnd Step(float const* /*action*/, float* observation, float* /*world*/, double* channels)
    {
        step_ += 1.0;
        observation[0] = static_cast<float>(step_);
        channels[0] = 0.0;
        return ppokit::runtime::StepEnd::Running;
    }

    void SetWeights(double const* weights) { weight_ = weights[0]; }
    void Weights(double* weights) const { weights[0] = weight_; }

private:
    double step_;
    double weight_ = 1.0;
    std::string fault_ = "sound";
};

} // namespace

PPOKIT_ENVIRONMENT(SignalGame, "signal_game", 1, 1, 1, 0)
