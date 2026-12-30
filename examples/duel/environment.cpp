// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#include "ppokit/environment/sdk.hpp"
#include "ppokit/environment/opponent.h"
#include <filesystem>
#include <stdexcept>
#include <string_view>

namespace {
/** Eight simultaneous rounds. 1 beats 0, 2 beats 1, 0 beats 2. */
class Duel final
{
public:
    static constexpr std::size_t MetricCount = 1;
    static constexpr bool ParallelInstances = true; // two games share nothing
    Duel(std::filesystem::path const&, std::uint64_t seed) : seed_(seed) {}

    void Reset(float* observation, float*)
    {
        score_ = round_ = 0;
        mine_ = other_ = -1;
        Observe(observation, mine_, other_);
    }

    void Match(PpokitMatchV1& call)
    {
        switch (call.operation)
        {
        case PPOKIT_MATCH_BEGIN:
        {
            if (!call.script) throw std::invalid_argument("missing Duel script name");
            std::string_view const script(call.script);
            seed_ = call.seed;
            if (script.empty()) opponent_ = Opponent::Frozen;
            else if (script == "default") opponent_ = Opponent::Rotating;
            else if (script == "practice")
            {
                // The low base-three digit selects the opening. Use a separate digit
                // so that a repeating opponent can play any of the three moves.
                opponent_ = (seed_ / 3) % 3 == 0 ? Opponent::Repeating : Opponent::Rotating;
            }
            else throw std::invalid_argument("use script default or practice");
            break;
        }
        case PPOKIT_MATCH_OBSERVE:
            call.available[0] = 1;
            Observe(call.observations, other_, mine_);
            break;
        case PPOKIT_MATCH_ACTIONS:
            pending_ = static_cast<int>(call.actions[0]);
            break;
        case PPOKIT_MATCH_RESULT:
            call.result = (score_ > 0) - (score_ < 0);
            break;
        default: throw std::invalid_argument("unknown match request");
        }
    }

    ppokit::runtime::StepEnd Step(float const* action, float* observation, float*, double* channels)
    {
        mine_ = static_cast<int>(action[0]);
        switch (opponent_)
        {
        case Opponent::Frozen: other_ = pending_; break;
        case Opponent::Rotating: other_ = static_cast<int>((seed_ + round_) % 3); break;
        case Opponent::Repeating: other_ = static_cast<int>(seed_ % 3); break;
        }
        int const difference = (mine_ + 3 - other_) % 3;
        int const point = (difference == 1) - (difference == 2);
        score_ += point;
        channels[0] = weight_ * point;
        ++round_;
        Observe(observation, mine_, other_);
        return round_ == Rounds ? ppokit::runtime::StepEnd::Terminated : ppokit::runtime::StepEnd::Running;
    }

    void EpisodeMetrics(double* metrics) const { metrics[0] = score_ > 0 ? 1.0 : 0.0; }
    void Weights(double* weights) const { weights[0] = weight_; }
    void SetWeights(double const* weights) { weight_ = weights[0]; }

private:
    void Observe(float* out, int self, int opponent) const
    {
        out[0] = static_cast<float>(self) * 0.5F;
        out[1] = static_cast<float>(opponent) * 0.5F;
        out[2] = static_cast<float>(round_) / Rounds;
    }

    enum class Opponent { Rotating, Repeating, Frozen };
    static constexpr int Rounds = 8;
    std::uint64_t seed_;
    Opponent opponent_ = Opponent::Rotating;
    int round_ = 0, score_ = 0, mine_ = -1, other_ = -1, pending_ = 0;
    double weight_ = 1;
};
} // namespace

PPOKIT_ENVIRONMENT(Duel, "duel", 3, 1, 1, 0)
PPOKIT_OPPONENT(Duel)
