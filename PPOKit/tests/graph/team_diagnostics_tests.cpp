// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#include "ppokit/graph/team_graph_learner.hpp"
#include "ppokit/runtime/team_diagnostics.hpp"
#include "ppokit/runtime/run_log.hpp"

#include <nlohmann/json.hpp>

#include <cmath>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
using namespace ppokit;

void Check(bool ok, char const* message)
{
    if (!ok) throw std::runtime_error(message);
}

double Dot(std::vector<double> const& a, std::vector<double> const& b)
{
    double sum = 0;
    for (std::size_t i = 0; i < a.size(); ++i) sum += a[i] * b[i];
    return sum;
}

// Central differences of a double precision Gaussian objective. The denominator is all
// live rows of the minibatch, including the other role. No engine loss or backward call.
void Oracle()
{
    auto const root = std::filesystem::path(PPOKIT_TEAM_GRAPH_PROJECT);
    auto const task = schema::LoadTaskSchema(root / "task.json");
    auto const graphs = schema::LoadBlockGraph(root / "network.json", task);
    core::PpoSettings settings;
    settings.epochs = 1;
    settings.minibatch = 4;
    settings.entropyCoefficient = 0.013;
    graph::TeamGraphLearner learner(task, graphs, settings, 1);
    graph::TeamGraphLearner reference(task, graphs, settings, 1);
    runtime::TeamDiagnostics sample(task, 1, "left,right,left", "A,B,C", true);
    learner.SetDiagnostics(&sample);

    float const obs[] = {0.6F, -0.5F, -0.2F, 0.3F, 0.F, 0.F};
    std::uint8_t const active[] = {1, 1, 0};
    double const rewards[] = {2., -1., 999.};
    float actions[3]{}, original[3]{};
    learner.Act(obs, active, actions, false);
    reference.Act(obs, active, original, false);
    Check(actions[0] == original[0] && actions[1] == original[1], "observer changed collection");
    learner.Observe(obs, active, rewards, runtime::StepEnd::Terminated);
    reference.Observe(obs, active, rewards, runtime::StepEnd::Terminated);
    auto const& report = sample.Report();
    Check(report.slots[0].terminated == 1 && report.slots[0].truncated == 0
            && std::abs(report.slots[0].advantage + report.slots[0].value - 2.) < 1e-6,
        "raw GAE with no terminal bootstrap");
    auto const encoded = runtime::EncodeTeamReport(report);
    Check(runtime::EncodeTeamReport(runtime::DecodeTeamReport(encoded)) == encoded, "report round trip");
    for (std::string const key : {"pair", "size", "role", "count", "cosine", "order", "duplicate", "identity", "rows", "share"})
    {
        auto broken = nlohmann::json::parse(encoded);
        if (key == "pair") broken["pairs"][0]["second"] = 2;
        if (key == "size") broken["slots"][1]["heads"].push_back(broken["slots"][0]["heads"][0]);
        if (key == "role") broken["slots"][0]["role"] = "missing";
        if (key == "count") broken["slots"][0]["active"] = -1;
        if (key == "cosine") broken["pairs"][0]["cosine"] = 1.01;
        if (key == "order") broken["slots"][0]["heads"][0]["name"] = "other";
        if (key == "duplicate") broken["roles"][1]["name"] = "left";
        if (key == "identity") broken["slots"][1]["identity"] = std::string("B\0C", 3);
        if (key == "rows") broken["roles"][0]["rows"] = 2;
        if (key == "share") broken["slots"][0]["absolute_reward_sum"] = 1.;
        bool refused = false;
        try { (void)runtime::DecodeTeamReport(broken.dump()); }
        catch (std::exception const&) { refused = true; }
        Check(refused, "invalid diagnostic log accepted");
    }
    Check(report.slots[2].members == 0 && report.slots[1].reward == -1., "member accounting");
    Check(report.roles.size() == 2 && report.pairs.size() == 1, "one pair");
    Check(report.roles[0].rows == 1 && report.roles[1].rows == 1, "no padding or absent gradients");

    graph::TeamGraphLearner initial(task, graphs, settings, 1);
    auto& models = initial.Models();
    auto const parameters = models.Actor().Parameters();
    auto const after = learner.Models().Actor().Parameters();
    auto const baseline = reference.Models().Actor().Parameters();
    for (std::size_t i = 0; i < after.size(); ++i)
        Check(after[i]->value == baseline[i]->value, "diagnostics changed Adam");
    std::vector<double> gradient[2];
    for (std::size_t slot = 0; slot < 2; ++slot)
    {
        float const* input = obs + slot * 2;
        auto logDensity = [&] {
            float mean = 0;
            models.ActorMeans(&input, 1, &mean);
            double const delta = double(actions[slot]) - mean;
            double const logStd = models.LogStd(0);
            return -logStd - 0.5 * delta * delta * std::exp(-2 * logStd);
        };
        double const old = logDensity();
        double const advantage = learner.Rollout()[slot].advantage;
        auto loss = [&] {
            double const ratio = std::exp(logDensity() - old);
            Check(std::abs(ratio - 1.) < 0.19, "oracle crosses clipping boundary");
            return -(advantage * ratio + settings.entropyCoefficient * models.LogStd(0)) / 2.;
        };
        for (auto* tensor : parameters)
        {
            for (float& x : tensor->value)
            {
                float const originalValue = x;
                float const high = originalValue + 0.002F, low = originalValue - 0.002F;
                x = high;
                double const plus = loss();
                x = low;
                double const minus = loss();
                x = originalValue;
                gradient[slot].push_back((plus - minus) / (high - low));
            }
        }
        double const norm = std::sqrt(Dot(gradient[slot], gradient[slot]));
        Check(report.roles[slot].norm && std::abs(norm - *report.roles[slot].norm) < 0.0005,
            "shared gradient norm differs from central differences");
    }
    double const cosine = Dot(gradient[0], gradient[1]) /
        std::sqrt(Dot(gradient[0], gradient[0]) * Dot(gradient[1], gradient[1]));
    Check(report.pairs[0].cosine && std::abs(cosine - *report.pairs[0].cosine) < 0.0005,
        "shared cosine differs from central differences");
}

struct OrderedDraws
{
    void Shuffle(std::vector<std::size_t>&) {}
    float Normal(float mean, float) { return mean; }
};

void RejectedMinibatch()
{
    auto const root = std::filesystem::path(PPOKIT_TEAM_GRAPH_PROJECT);
    auto const task = schema::LoadTaskSchema(root / "task.json");
    auto const graphs = schema::LoadBlockGraph(root / "network.json", task);
    core::PpoSettings settings;
    settings.minibatch = 1;
    graph::TeamGraphLearner learner(task, graphs, settings, 1);
    auto& models = learner.Models();
    runtime::TeamPpoSettings train;
    train.minibatch = train.epochs = 1;
    train.targetKl = 0.01F;
    OrderedDraws random;
    runtime::HostedTrainer<graph::TeamGraphModels, OrderedDraws> trainer(models, random, 3, 1, train);
    runtime::TeamDiagnostics sample(task, 1, "left,right,left", {}, true);
    sample.Attach(models, 1, 3);
    sample.Begin();
    trainer.SetDiagnostics(&sample);
    float const input[] = {0.4F, 0.2F};
    float const* observations[] = {input, input, nullptr};
    std::vector<float> critic(models.CriticSize());
    float const* critics[] = {critic.data(), critic.data(), nullptr};
    using runtime::AgentPresence;
    using runtime::StepEnd;
    AgentPresence const presence[] = {AgentPresence::Active, AgentPresence::Active, AgentPresence::Absent};
    StepEnd const ends[] = {StepEnd::Terminated, StepEnd::Terminated, StepEnd::Terminated};
    float const rewards[] = {1.F, -1.F, 0.F};
    float means[3]{}, actions[3]{};
    models.ActorMeans(observations, 2, means);
    means[0] += 10.F; // Force only the first likelihood ratio outside the guard.
    trainer.ChooseActionsFromMeans(observations, means, critics, presence, actions);
    trainer.Observe(critics, rewards, ends);
    auto const& report = sample.Report();
    Check(trainer.LastUpdate().actorKlSkips == 1, "a single rejected batch");
    Check(report.roles[0].rows == 0 && !report.roles[0].norm && report.roles[1].rows == 1
        && report.roles[1].norm && !report.pairs[0].cosine, "sample the first accepted batch only");
}

void MaskedHeads()
{
    schema::TaskSchema task;
    task.maximumAgents = 2;
    task.actionSize = 3;
    task.actions.resize(3);
    task.actions[0].componentNames = {"x"};
    task.actions[0].mapping = schema::ActionMapping::Tanh;
    task.actions[1].componentNames = {"b"};
    task.actions[1].head = schema::ActionHead::Bernoulli;
    task.actions[2].componentNames = {"c"};
    task.actions[2].head = schema::ActionHead::Categorical;
    runtime::TeamDiagnostics sample(task, 2, {}, {}, true);
    Check(!sample.Due(0) && sample.Due(1) && !sample.Due(2), "absolute schedule");
    sample.Begin();
    heads::ActionHeads heads;
    heads.gaussianAxes = {0};
    heads.bernoulliAxes = {1};
    heads.categorical = {{2, 3, 0}};
    heads.activities = {{1, 3, 0., true}};
    ppokit::heads::ActionDistribution<float> distribution(heads, 3, 4);
    float const output[] = {0.F, -20.F, 0.F, 100.F, 0.F};
    float const sigma[] = {0.F};
    runtime::TeamTransition<float> row;
    row.action = {4.F, 0.F, 0.F};
    row.observation = {1.F, 0.F, 1.F, 0.F};
    distribution.Bind(distribution.RowOutputs(output, sigma), row.observation.data());
    sample.Decision(3, distribution, row); // environment 1, slot 1
    row.observation[2] = 0.F;
    row.observation[3] = 1.F;
    distribution.Bind(distribution.RowOutputs(output, sigma), row.observation.data());
    sample.Decision(1, distribution, row);
    auto const& values = sample.Report().slots[1].heads;
    Check(values[0].active == 2 && values[0].saturated == 2
            && std::abs(values[0].entropy - std::log(2. * std::acos(-1.)) - 1.) < 1e-6,
        "Gaussian differential entropy and saturation before action remapping");
    Check(values[1].active == 1 && values[1].saturated == 1, "inactive binary choice ignored");
    Check(values[2].active == 2 && values[2].eligible == 1 && !values[2].saturated
            && std::abs(values[2].entropy - std::log(2.)) < 1e-8,
        "masked logits ignored, forced choice excluded from saturation");
    Check(sample.Report().slots[0].heads[0].active == 0, "independent slots");
    sample.Begin();
    Check(values[0].active == 0, "next sample is empty");
    for (auto const* names : {"missing", "a,a", "a,", "a,,", "a,b,c", "a,b#"})
    {
        bool refused = false;
        try { runtime::TeamDiagnostics invalid(task, 1, {}, names, true); }
        catch (std::invalid_argument const&) { refused = true; }
        Check(refused, "invalid static identities accepted");
    }
}
}

int main()
{
    try { Oracle(); MaskedHeads(); RejectedMinibatch(); }
    catch (std::exception const& error) { std::cerr << error.what() << '\n'; return 1; }
    return 0;
}
