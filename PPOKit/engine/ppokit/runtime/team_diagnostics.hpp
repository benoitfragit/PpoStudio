// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#pragma once

#include "ppokit/heads/action_distribution.hpp"
#include "ppokit/runtime/team_rollout.hpp"
#include "ppokit/schema/task_schema.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace ppokit::graph { class TeamGraphModels; }

namespace ppokit::runtime {

/** Shared by the launch form and the learner. Empty lists leave the slots unnamed. */
enum class TeamLabelList { Roles, Identities };
std::vector<std::string> ParseTeamLabels(std::string const& text, std::size_t capacity, TeamLabelList list);

/** One sampled update. Sums retain the correct denominators for roles with unequal activity. */
struct TeamReport final
{
    struct Head
    {
        std::string name;
        std::size_t active = 0, eligible = 0, saturated = 0;
        double entropy = 0.;
    };
    struct Slot
    {
        std::string identity, role;
        std::size_t members = 0, active = 0, terminated = 0, truncated = 0;
        double reward = 0., absoluteReward = 0., advantage = 0., value = 0.;
        std::vector<Head> heads;
    };
    struct Role
    {
        std::string name;
        std::size_t rows = 0;
        std::optional<double> norm;
    };
    struct Pair
    {
        std::size_t first, second;
        std::optional<double> cosine;
    };

    std::vector<Slot> slots;
    std::vector<Role> roles;
    std::vector<Pair> pairs;
    std::string gradientNote;
};

/** Optional observer of the shared actor. The training code owns the rows, states and optimizer. */
class TeamDiagnostics final
{
public:
    TeamDiagnostics(schema::TaskSchema const& task, std::uint32_t every, std::string const& roles,
        std::string const& identities, bool builtInActor);
    void Attach(graph::TeamGraphModels& models, std::size_t minibatch, std::size_t capacity);
    bool Due(std::uint64_t completed) const noexcept { return completed % every_ == every_ - 1; }
    void Begin();
    void Decision(std::size_t stream, heads::ActionDistribution<float> const& distribution,
        TeamTransition<float> const& row);
    void Advantages(TeamRollout<float> const& rollout);
    void StartBatch();
    void Row(std::size_t row, std::size_t index, float const* logStd);
    void AcceptedBatch(float const* derivatives);
    TeamReport const& Report() const noexcept { return report_; }

private:
    struct Axis
    {
        schema::ActionMapping mapping;
        double lower, upper;
    };
    TeamReport report_;
    std::uint32_t every_;
    std::vector<Axis> axes_;
    std::vector<std::size_t> slotRole_;
    graph::TeamGraphModels* models_ = nullptr;
    std::vector<std::vector<float> const*> tensors_;
    std::vector<std::vector<float>> gradients_, deviations_;
    std::vector<std::size_t> batchRole_;
    std::vector<float> masked_;
    bool measured_ = false;
};

std::string EncodeTeamReport(TeamReport const& report);
TeamReport DecodeTeamReport(std::string const& text);

} // namespace ppokit::runtime
