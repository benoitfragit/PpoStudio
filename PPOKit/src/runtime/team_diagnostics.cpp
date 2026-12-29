// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#include "ppokit/runtime/team_diagnostics.hpp"

#include "ppokit/graph/team_graph_models.hpp"
#include "team_report_json.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace ppokit::runtime {
std::vector<std::string> ParseTeamLabels(std::string const& text, std::size_t capacity, TeamLabelList list)
{
    if (capacity < 2 || capacity > 256)
        throw std::invalid_argument("MAPPO diagnostics need a team of 2 to 256 agents.");
    if (text.empty()) return std::vector<std::string>(capacity);
    bool const unique = list == TeamLabelList::Identities;
    std::string const field = unique ? "Identities" : "Roles";
    std::size_t distinct = 0;
    std::vector<std::string> labels;
    std::size_t start = 0;
    for (;;)
    {
        auto const end = text.find(',', start);
        auto const label = text.substr(start, end - start);
        if (!ValidTeamLabel(label))
            throw std::invalid_argument(field + " need 1-64 letters, digits, dots, underscores or hyphens"
                " per name. Separate names with commas and no spaces.");
        bool const repeated = std::find(labels.begin(), labels.end(), label) != labels.end();
        if (unique && repeated)
            throw std::invalid_argument("Identities must be unique. Change the repeated name '" + label + "'.");
        if (!unique && !repeated && ++distinct > 16)
            throw std::invalid_argument("Roles can use up to 16 different names. Agents may share a role.");
        labels.push_back(label);
        if (end == std::string::npos || labels.size() > capacity) break;
        start = end + 1;
    }
    if (labels.size() != capacity)
        throw std::invalid_argument(field + " need " + std::to_string(capacity)
            + " names, one per agent. Separate them with commas or leave the field empty.");
    return labels;
}

namespace {
double Dot(std::vector<float> const& a, std::vector<float> const& b)
{
    double sum = 0.;
    for (std::size_t i = 0; i < a.size(); ++i) sum += static_cast<double>(a[i]) * b[i];
    return sum;
}
} // namespace

TeamDiagnostics::TeamDiagnostics(schema::TaskSchema const& task, std::uint32_t every, std::string const& roles,
    std::string const& identities, bool builtInActor) : every_(every)
{
    std::size_t const capacity = task.maximumAgents;
    if (!every || capacity < 2 || capacity > 256 || !task.actionSize || task.actionSize > 4096 / capacity)
        throw std::invalid_argument("MAPPO diagnostics need a positive interval, 2-256 slots and at most 4096 slot-actions");
    auto const names = ParseTeamLabels(identities, capacity, TeamLabelList::Identities);
    auto const assignments = ParseTeamLabels(roles, capacity, TeamLabelList::Roles);
    std::vector<TeamReport::Head> heads;
    for (auto const& group : task.actions)
    {
        for (auto const& name : group.componentNames)
        {
            axes_.push_back({group.mapping, group.lowerBound, group.upperBound});
            heads.push_back({group.name + "." + name});
        }
    }
    if (axes_.size() != task.actionSize) throw std::invalid_argument("Invalid MAPPO action layout");
    for (std::size_t i = 0; i < capacity; ++i)
    {
        TeamReport::Slot slot;
        slot.identity = names[i];
        slot.role = assignments[i];
        slot.heads = heads;
        if (!slot.role.empty())
        {
            std::size_t role = 0;
            while (role < report_.roles.size() && report_.roles[role].name != slot.role) ++role;
            if (role == report_.roles.size()) report_.roles.push_back({slot.role, 0, {}});
            slotRole_.push_back(role);
        }
        report_.slots.push_back(std::move(slot));
    }
    if (roles.empty()) report_.gradientNote = "Supply fixed roles to compare shared gradients.";
    else if (!builtInActor) report_.gradientNote = "An external actor block cannot be replayed safely.";
    for (std::size_t i = 0; i < report_.roles.size(); ++i)
        for (std::size_t j = i + 1; j < report_.roles.size(); ++j)
            report_.pairs.push_back({i, j, {}});
}

void TeamDiagnostics::Attach(graph::TeamGraphModels& models, std::size_t minibatch, std::size_t capacity)
{
    if (models_ || capacity != report_.slots.size() || models.ActionSize() != axes_.size())
        throw std::invalid_argument("MAPPO diagnostics do not match this team");
    if (!report_.gradientNote.empty()) return;
    auto const roles = report_.roles.size();
    auto const gaussian = models.Heads().gaussianAxes.size();
    // Bound the extra float and index buffers before allocating any of them.
    constexpr std::size_t limit = 64 * 1024 * 1024 / sizeof(float);
    auto const width = models.OutputSize();
    auto const indices = sizeof(std::size_t) / sizeof(float);
    if (width > limit - indices || minibatch > limit / (width + indices))
        throw std::length_error("MAPPO gradient sample exceeds 64 MiB. Reduce the minibatch or omit roles.");
    auto const perRole = (limit - minibatch * (width + indices)) / roles;
    std::size_t parameters = 0;
    for (auto const* parameter : models.Actor().Parameters())
    {
        if (parameter->gradient.size() > perRole - parameters)
            throw std::length_error("MAPPO gradient sample exceeds 64 MiB. Reduce the roles or omit them.");
        parameters += parameter->gradient.size();
        tensors_.push_back(&parameter->gradient);
    }
    if (gaussian > perRole - parameters)
        throw std::length_error("MAPPO gradient sample exceeds 64 MiB. Reduce the roles or omit them.");
    batchRole_.resize(minibatch);
    masked_.resize(minibatch * width);
    gradients_.resize(roles);
    deviations_.resize(roles);
    for (auto& gradient : gradients_) gradient.resize(parameters);
    for (auto& deviation : deviations_) deviation.resize(gaussian);
    models_ = &models;
}

void TeamDiagnostics::Begin()
{
    for (auto& slot : report_.slots)
    {
        slot.members = slot.active = slot.terminated = slot.truncated = 0;
        slot.reward = slot.absoluteReward = slot.advantage = slot.value = 0.;
        for (auto& head : slot.heads)
        {
            head.active = head.eligible = head.saturated = 0;
            head.entropy = 0.;
        }
    }
    for (auto& role : report_.roles) { role.rows = 0; role.norm.reset(); }
    for (auto& pair : report_.pairs) pair.cosine.reset();
    measured_ = models_ == nullptr;
}

void TeamDiagnostics::Decision(std::size_t stream, heads::ActionDistribution<float> const& distribution,
    TeamTransition<float> const& row)
{
    auto& heads = report_.slots[stream % report_.slots.size()].heads;
    auto const& layout = distribution.Heads();
    auto const& outputs = distribution.Outputs();
    for (std::size_t i = 0; i < layout.gaussianAxes.size(); ++i)
    {
        auto const axis = layout.gaussianAxes[i];
        if (!distribution.Active(axis)) continue;
        auto& sample = heads[axis];
        ++sample.active;
        sample.entropy += heads::GaussianAxisEntropy(static_cast<double>(outputs.gaussianLogStd[i]));
        auto const& action = axes_[axis];
        if (action.mapping == schema::ActionMapping::None) continue;
        ++sample.eligible;
        auto const u = row.action[axis];
        sample.saturated += action.mapping == schema::ActionMapping::Tanh
            ? std::abs(std::tanh(u)) >= 0.99F : u <= action.lower || u >= action.upper;
    }
    for (std::size_t i = 0; i < layout.bernoulliAxes.size(); ++i)
    {
        auto const axis = layout.bernoulliAxes[i];
        if (!distribution.Active(axis)) continue;
        auto& sample = heads[axis];
        ++sample.active;
        ++sample.eligible;
        double const logit = outputs.bernoulliLogits[i];
        sample.entropy += heads::BernoulliEntropy(logit);
        sample.saturated += heads::Sigmoid(std::abs(logit)) >= 0.99;
    }
    auto const* logits = outputs.categoricalLogits;
    for (auto const& component : layout.categorical)
    {
        if (distribution.Active(component.axis))
        {
            auto& sample = heads[component.axis];
            auto const* mask = component.maskOffset ? row.observation.data() + *component.maskOffset : nullptr;
            auto const distributionOfChoices = heads::NormalizeCategorical(logits, mask, component.categories);
            ++sample.active;
            sample.entropy += heads::CategoricalEntropy(logits, mask, component.categories, distributionOfChoices);
            // A forced choice has entropy zero, but says nothing about saturation.
            if (!mask || std::count_if(mask, mask + component.categories, [](float v) { return v > 0.5F; }) > 1)
            {
                ++sample.eligible;
                sample.saturated += std::exp(-distributionOfChoices.logSum) >= 0.99;
            }
        }
        logits += component.categories;
    }
}

void TeamDiagnostics::Advantages(TeamRollout<float> const& rollout)
{
    for (std::size_t index = 0; index < rollout.Size(); ++index)
    {
        auto const& row = rollout[index];
        if (!row.member) continue;
        auto& slot = report_.slots[index % report_.slots.size()];
        ++slot.members;
        slot.reward += row.reward;
        slot.absoluteReward += std::abs(row.reward);
        slot.value += row.value;
        slot.terminated += row.end == StepEnd::Terminated;
        slot.truncated += row.end == StepEnd::Truncated;
        if (!row.learnable) continue;
        ++slot.active;
        slot.advantage += row.advantage;
    }
}

void TeamDiagnostics::StartBatch()
{
    if (measured_) return;
    std::fill(batchRole_.begin(), batchRole_.end(), report_.roles.size());
    for (auto& deviations : deviations_) std::fill(deviations.begin(), deviations.end(), 0.F);
}

void TeamDiagnostics::Row(std::size_t row, std::size_t index, float const* logStd)
{
    if (measured_) return;
    auto const role = slotRole_[index % slotRole_.size()];
    batchRole_[row] = role;
    auto& deviations = deviations_[role];
    for (std::size_t i = 0; i < deviations.size(); ++i) deviations[i] += logStd[i];
}

void TeamDiagnostics::AcceptedBatch(float const* derivatives)
{
    if (measured_) return;
    measured_ = true;
    auto const width = models_->OutputSize();
    for (std::size_t role = 0; role < report_.roles.size(); ++role)
    {
        auto& result = report_.roles[role];
        std::fill(masked_.begin(), masked_.end(), 0.F);
        for (std::size_t row = 0; row < batchRole_.size(); ++row)
        {
            if (batchRole_[row] != role) continue;
            ++result.rows;
            std::copy_n(derivatives + row * width, width, masked_.data() + row * width);
        }
        if (!result.rows) continue;
        models_->ProbeActorGradient(masked_.data(), deviations_[role].data());
        auto& gradient = gradients_[role];
        auto out = gradient.begin();
        for (auto const* tensor : tensors_) out = std::copy(tensor->begin(), tensor->end(), out);
        double const norm = std::sqrt(Dot(gradient, gradient));
        if (std::isfinite(norm)) result.norm = norm;
    }
    for (auto& pair : report_.pairs)
    {
        double const a = report_.roles[pair.first].norm.value_or(0.);
        double const b = report_.roles[pair.second].norm.value_or(0.);
        if (a > 0. && b > 0.)
            pair.cosine = std::clamp(Dot(gradients_[pair.first], gradients_[pair.second]) / (a * b), -1., 1.);
    }
}
} // namespace ppokit::runtime
