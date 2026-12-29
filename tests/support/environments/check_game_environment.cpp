// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/** @brief Small games for ppokit-run check. The second seat is empty and its rows contain NaNs. */
#include "ppokit/environment/sdk.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>

namespace {

class CheckGame final
{
public:
    static constexpr std::size_t Agents = 2;

    CheckGame(std::filesystem::path const& project, std::uint64_t)
    {
        std::ifstream scenario(project / "case.txt");
        if (!(scenario >> fault_)) throw std::runtime_error("missing case.txt");
        if (fault_ == "writes") std::ofstream(project / "game.log") << "hello";
    }

    void Reset(float* observation, std::uint8_t* available, float*)
    {
        if (fault_ == "reset" && step_ != 0) throw std::runtime_error("cannot reset a second time");
        step_ = 0;
        pending_ = 0.F;
        Write(observation, available);
        if (fault_ == "observation") observation[0] = std::numeric_limits<float>::infinity();
    }

    ppokit::runtime::StepEnd Step(float const* action, float* observation, std::uint8_t* available, float*,
        double* rewards, double* channels)
    {
        if (fault_ == "crash") std::_Exit(77); // No result, as in a native crash. Avoid a core dump.
        if (fault_ == "unfinished") std::this_thread::sleep_for(std::chrono::milliseconds(5));
        ++step_;
        Write(observation, available);
        // The effect of steering is only visible one step later.
        observation[0] += pending_;
        pending_ = fault_ == "second" ? action[2] : action[0];
        if (fault_ != "warnings") observation[0] += 2.F * action[1];
        bool const end = step_ == 16 && fault_ != "unfinished";
        channels[0] = weights_[0];
        channels[1] = end && fault_ != "warnings" ? weights_[1] : 0.;
        if (end && fault_ == "reward") channels[1] = std::numeric_limits<double>::quiet_NaN();
        rewards[0] = channels[0] + channels[1];
        rewards[1] = channels[2] = channels[3] = fault_ == "second" ? 0. : std::numeric_limits<double>::quiet_NaN();
        return end ? ppokit::runtime::StepEnd::Terminated : ppokit::runtime::StepEnd::Running;
    }

    void SetWeights(double const* weights) { std::copy_n(weights, weights_.size(), weights_.begin()); }
    void Weights(double* weights) const { std::copy(weights_.begin(), weights_.end(), weights); }

private:
    void Write(float* observation, std::uint8_t* available) const
    {
        // Deliberately shared state in the unstable game. Even identical actions cannot reproduce a run.
        static unsigned serial = 0;
        float const time = static_cast<float>(step_);
        available[0] = 1;
        available[1] = 0;
        observation[0] = time;
        observation[1] = fault_ == "warnings" ? 1.F : time;
        if (fault_ == "unstable") observation[1] = static_cast<float>(++serial % 997);
        observation[2] = fault_ == "warnings" ? -100000.F - time : time;
        observation[3] = 100000.F + time;
        if (fault_ == "second")
        {
            available[1] = 1;
            std::copy_n(observation, 4, observation + 4);
        }
        else std::fill_n(observation + 4, 4, std::numeric_limits<float>::quiet_NaN());
    }

    std::array<double, 2> weights_{1., 1.};
    std::string fault_;
    unsigned step_ = 0;
    float pending_ = 0.F;
};

} // namespace

PPOKIT_ENVIRONMENT(CheckGame, "check_game", 4, 2, 2, 0)
