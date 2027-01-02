// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The optional stabilizations of PPOKit (guides/training-stability.md on the website):
 *        running moments, value and observation normalization, KL-adaptive learning rate,
 *        entropy schedules and value clipping, from their mathematics to a PPO and a MAPPO
 *        learner that save and reload them.
 *
 * Every feature is off by default: the bit identity of the historical behaviour is checked
 * against kept models by a check of its own, not here.
 */
#include "ppokit/core/observation_normalizer.hpp"
#include "ppokit/core/ppo_parameters.hpp"
#include "ppokit/core/ppo_schedules.hpp"
#include "ppokit/core/ppo_surrogate.hpp"
#include "ppokit/core/running_moments.hpp"
#include "ppokit/core/value_normalizer.hpp"
#include "ppokit/editor/reward_analyzer.hpp"
#include "ppokit/runtime/potential_shaping.hpp"
#include "ppokit/runtime/reward_ledger.hpp"
#include "ppokit/graph/graph_learner.hpp"
#include "ppokit/graph/team_graph_learner.hpp"
#include "ppokit/schema/block_graph_schema.hpp"
#include "ppokit/schema/task_schema.hpp"
#include "support/corridor_task.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

namespace core = ppokit::core;
namespace fs = std::filesystem;
namespace schema = ppokit::schema;
using Json = nlohmann::ordered_json;

int failures = 0;

void Check(bool condition, std::string const& description)
{
    if (!condition)
    {
        std::cerr << "FAILED: " << description << '\n';
        ++failures;
    }
}

bool Near(double a, double b, double tolerance = 1e-12)
{
    return std::abs(a - b) <= tolerance * std::max(1.0, std::abs(b));
}

std::string Text(fs::path const& path)
{
    std::ifstream in(path, std::ios::binary);
    std::ostringstream text;
    text << in.rdbuf();
    return text.str();
}

/** @brief The message of what `action` throws, empty when it throws nothing. */
template<typename Action>
std::string Refusal(Action&& action)
{
    try
    {
        action();
    }
    catch (std::exception const& error)
    {
        return error.what();
    }
    return {};
}

bool Contains(std::string const& text, std::string const& part) { return text.find(part) != std::string::npos; }

void RunningMomentsMatchTwoPasses()
{
    std::mt19937 rng(3);
    std::normal_distribution<double> normal(1e6, 2.0);
    std::vector<double> values(1000);
    for (double& value : values) value = normal(rng);
    core::RunningMoments all;
    core::RunningMoments first;
    core::RunningMoments second;
    for (std::size_t index = 0; index < values.size(); ++index)
    {
        all.Add(values[index]);
        (index < 300 ? first : second).Add(values[index]);
    }
    double mean = 0.0;
    for (double const value : values) mean += value;
    mean /= static_cast<double>(values.size());
    double variance = 0.0;
    for (double const value : values) variance += (value - mean) * (value - mean);
    variance /= static_cast<double>(values.size());
    Check(Near(all.mean, mean, 1e-12) && Near(all.Variance(), variance, 1e-9),
        "moments: Welford gives the two-pass mean and variance, even far from zero");
    first.Merge(second);
    Check(first.count == all.count && Near(first.mean, all.mean, 1e-12) && Near(first.Variance(), all.Variance(), 1e-9),
        "moments: merging two summaries gives the summary of their union");
    core::RunningMoments one;
    one.Add(4.0);
    Check(one.Variance() == 0.0 && one.Valid(), "moments: one value has no spread");
    core::RunningMoments impossible{2.0, 0.0, -1.0};
    Check(!impossible.Valid(), "moments: a negative spread is impossible");
}

void ValueNormalizerScales()
{
    core::ValueNormalizer off(core::ValueNormalization::None);
    off.Observe(1000.0);
    off.Publish();
    Check(!off.Enabled() && off.Normalize(5.0) == 5.0 && off.Denormalize(5.0) == 5.0,
        "value normalization: none is the identity, whatever was observed");
    core::ValueNormalizer on(core::ValueNormalization::Running);
    Check(on.Normalize(5.0) == 5.0, "value normalization: identity until two targets were published");
    for (double const target : {10.0, 20.0, 30.0}) on.Observe(target);
    Check(on.Normalize(5.0) == 5.0, "value normalization: observed targets wait for Publish");
    on.Publish();
    double const deviation = std::sqrt(200.0 / 3.0 + core::ValueNormalizer::VarianceEpsilon);
    Check(Near(on.Mean(), 20.0) && Near(on.Deviation(), deviation) && Near(on.Normalize(30.0), 10.0 / deviation)
            && Near(on.Denormalize(on.Normalize(12.5)), 12.5),
        "value normalization: (x - mean) / sqrt(var + eps), and back");
    core::ValueNormalizer constant(core::ValueNormalization::Running);
    for (int index = 0; index < 4; ++index) constant.Observe(7.0);
    constant.Publish();
    Check(std::isfinite(constant.Normalize(8.0)) && Near(constant.Denormalize(constant.Normalize(8.0)), 8.0, 1e-9),
        "value normalization: constant targets stay finite (epsilon)");
}

void SchedulesFollowTheirRules()
{
    double const target = 0.01;
    Check(Near(core::AdaptLearningRate(3e-4, 0.03, target, 1e-6, 1e-2), 3e-4 / 1.5),
        "kl_adaptive: above twice the target, the rate is divided by 1.5");
    Check(Near(core::AdaptLearningRate(3e-4, 0.004, target, 1e-6, 1e-2), 3e-4 * 1.5),
        "kl_adaptive: below half the target, the rate is multiplied by 1.5");
    Check(core::AdaptLearningRate(3e-4, 0.01, target, 1e-6, 1e-2) == 3e-4,
        "kl_adaptive: between half and twice the target, the rate is kept");
    Check(core::AdaptLearningRate(1.1e-6, 1.0, target, 1e-6, 1e-2) == 1e-6
            && core::AdaptLearningRate(9e-3, 0.0, target, 1e-6, 1e-2) == 1e-2,
        "kl_adaptive: the rate stays within its bounds");
    using core::EntropySchedule;
    Check(core::ScheduledEntropyCoefficient(EntropySchedule::Constant, 0.01, 0.0, 10, 50) == 0.01,
        "entropy: constant keeps entropy_coefficient");
    Check(core::ScheduledEntropyCoefficient(EntropySchedule::Linear, 0.01, 0.001, 10, 0) == 0.01
            && Near(core::ScheduledEntropyCoefficient(EntropySchedule::Linear, 0.01, 0.001, 10, 5), 0.0055)
            && core::ScheduledEntropyCoefficient(EntropySchedule::Linear, 0.01, 0.001, 10, 99) == 0.001,
        "entropy: linear goes from the initial to the final value, then stays");
    Check(Near(core::ScheduledEntropyCoefficient(EntropySchedule::Exponential, 0.01, 0.0001, 10, 5), 0.001)
            && core::ScheduledEntropyCoefficient(EntropySchedule::Exponential, 0.01, 0.0001, 10, 10) == 0.0001,
        "entropy: exponential decays geometrically to the final value");
    core::PpoSettings settings;
    settings.learningRateSchedule = core::LearningRateSchedule::KlAdaptive;
    Check(Contains(Refusal([&] { core::ValidatePpoSettings(settings); }), "target_kl"),
        "kl_adaptive needs a target_kl");
    settings.targetKl = 0.01;
    Check(Refusal([&] { core::ValidatePpoSettings(settings); }).empty(), "kl_adaptive with a target_kl is valid");
}

void ValueClippingIsPpo2()
{
    auto const free = core::EvaluateValueError(2.0, 1.0, 0.0, 0.0);
    Check(free.loss == 1.0 && free.gradient == 2.0 && !free.clipped, "value clip 0: the plain squared error");
    // Old value 0, clip 0.5: the clipped prediction is 0.5, its error (0.5 - 3)^2 = 6.25 wins over (2 - 3)^2.
    auto const held = core::EvaluateValueError(2.0, 3.0, 0.0, 0.5);
    Check(held.clipped && held.loss == 6.25 && held.gradient == 0.0,
        "value clip: the larger clipped error holds the value, without gradient");
    auto const inside = core::EvaluateValueError(0.25, 3.0, 0.0, 0.5);
    Check(!inside.clipped && inside.gradient == 2.0 * (0.25 - 3.0), "value clip: inside the range, the plain gradient");
    // Values of opposite signs (normalized scale): old + (value - old) may round away from the
    // value, the sample is still inside the range and keeps its gradient.
    bool kept = true;
    for (int a = -50; a <= 50; ++a)
    {
        for (int b = -50; b <= 50; ++b)
        {
            float const value = 0.0137F * static_cast<float>(a);
            float const old = -0.0071F * static_cast<float>(b);
            if (std::abs(value - old) > 0.2F) continue;
            auto const error = core::EvaluateValueError(value, 0.3F, old, 0.2F);
            kept = kept && !error.clipped && error.gradient == 2.0F * (value - 0.3F);
        }
    }
    Check(kept, "value clip: every sample inside the range keeps its gradient (no rounding artefact)");
}

/** @brief A plain group of 2 values, a set of 2 entities x 3 features (presence last), an excluded flag. */
core::ObservationNormalizationSpec SampleSpec()
{
    std::string const task = R"({
      "schema": "ppokit.task/1", "name": "sample",
      "observation": {
        "speed": { "fields": ["airspeed", "climb"], "normalize": { "mode": "fixed", "center": [100, 0], "scale": [50, 5], "clip": 3 } },
        "red": { "set": { "capacity": 2, "fields": ["x", "y", "alive"], "mask": "alive" }, "normalize": "running" },
        "gear": { "fields": ["down"] }
      },
      "actions": { "move": { "head": "gaussian", "names": ["a"] } },
      "rewards": { "R": { "label": "r" } }
    })";
    return schema::ObservationNormalization(schema::ParseTaskSchema(task, "task.json"));
}

void ObservationNormalizerTransforms()
{
    core::ObservationNormalizer normalizer(SampleSpec());
    Check(normalizer.Enabled() && normalizer.Running() && normalizer.Size() == 9 && normalizer.Moments().size() == 2,
        "observation normalization: 2 fixed features, x and y of the set shared by its entities");
    std::array<float, 9> raw{150.F, 100.F, 10.F, 20.F, 1.F, 30.F, 40.F, 0.F, 1.F};
    std::array<float, 9> out{};
    normalizer.Normalize(raw.data(), out.data());
    Check(out[0] == 1.F && out[1] == 3.F, "fixed: (x - center) / scale, clipped to +-clip");
    Check(out[2] == 10.F && out[3] == 20.F && out[4] == 1.F && out[8] == 1.F,
        "running: values pass unchanged (not even clipped) before any statistics; flags and other groups untouched");
    normalizer.Observe(raw.data());
    std::array<float, 9> second{150.F, 100.F, 30.F, 60.F, 1.F, 99.F, 99.F, 0.F, 1.F};
    normalizer.Observe(second.data());
    normalizer.Normalize(raw.data(), out.data());
    Check(out[2] == 10.F, "running: observing changes nothing before Publish (immutable snapshot)");
    normalizer.Publish();
    Check(normalizer.Moments()[0].count == 2.0 && normalizer.Moments()[0].mean == 20.0
            && normalizer.Moments()[1].mean == 40.0,
        "running: only present entities enter the statistics");
    normalizer.Normalize(raw.data(), out.data());
    float const expected = static_cast<float>((10.0 - 20.0) / std::sqrt(100.0 + 1e-8));
    Check(out[2] == expected && out[5] == 30.F && out[6] == 40.F,
        "running: present entities normalized with the shared statistics, absent ones left as they are");
    std::array<float, 9> swapped{150.F, 100.F, 30.F, 40.F, 0.F, 10.F, 20.F, 1.F, 1.F};
    std::array<float, 9> swappedOut{};
    normalizer.Normalize(swapped.data(), swappedOut.data());
    Check(swappedOut[5] == out[2] && swappedOut[6] == out[3],
        "running: an entity is normalized the same in any slot (order of the set preserved)");
    core::ObservationNormalizer restored(SampleSpec());
    restored.Restore(normalizer.Moments());
    std::array<float, 9> again{};
    restored.Normalize(raw.data(), again.data());
    Check(again == out, "running: restored statistics normalize exactly as the saved ones");
    Check(!Refusal([&] { restored.Restore({core::RunningMoments{}}); }).empty(),
        "running: another number of saved statistics is refused");
    Check(!Refusal([&] { restored.Restore({core::RunningMoments{2.0, 0.0, -1.0}, core::RunningMoments{}}); }).empty(),
        "running: impossible saved statistics are refused");
}

std::string TaskWith(std::string const& normalize, std::string const& critic = "")
{
    return R"({ "schema": "ppokit.task/1", "name": "t", "agents": { "min": 1, "max": 2 },
      "observation": { "state": { "fields": ["a", "b"])" + normalize + R"( }, "mask": { "size": 2 } },)" + critic + R"(
      "actions": { "pick": { "head": "categorical", "names": ["p"], "categories": 2, "mask": "mask" } },
      "rewards": { "R": { "label": "r" } } })";
}

void TaskSchemaReadsNormalize()
{
    auto const plain = schema::ParseTaskSchema(TaskWith(""), "task.json");
    auto const none = schema::ParseTaskSchema(TaskWith(R"(, "normalize": "none")"), "task.json");
    auto const running = schema::ParseTaskSchema(TaskWith(R"(, "normalize": "running")"), "task.json");
    auto const clipped = schema::ParseTaskSchema(TaskWith(R"(, "normalize": { "mode": "running", "clip": 5 })"),
        "task.json");
    Check(!schema::NormalizationHash(plain) && !schema::NormalizationHash(none) && !schema::ObservationNormalization(plain).Enabled(),
        "normalize: absent or none records nothing");
    Check(schema::SemanticHash(plain) == schema::SemanticHash(running) && schema::ShapeHash(plain) == schema::ShapeHash(running),
        "normalize: the environment contract and the shapes do not change (no rebuild of the environment)");
    Check(schema::NormalizationHash(running) && schema::NormalizationHash(clipped)
            && *schema::NormalizationHash(running) != *schema::NormalizationHash(clipped),
        "normalize: every setting is part of the model's identity");
    auto const excluded = schema::ParseTaskSchema(
        TaskWith(R"(, "normalize": { "mode": "fixed", "center": 1, "scale": [2, 4], "exclude": ["b"] })"), "task.json");
    core::ObservationNormalizationSpec const spec = schema::ObservationNormalization(excluded);
    Check(spec.features.size() == 1 && spec.featureOf[1] == core::ObservationNormalizationSpec::Raw
            && spec.features[0].center == 1.0 && spec.features[0].scale == 2.0,
        "normalize: one center for all, one scale each, excluded features left raw");
    auto const refused = [](std::string const& text) { return Refusal([&] { schema::ParseTaskSchema(text, "task.json"); }); };
    Check(Contains(refused(TaskWith(R"(, "normalize": "zscore")")), "\"none\", \"fixed\" or \"running\""),
        "normalize: an unknown mode is refused");
    Check(Contains(refused(TaskWith(R"(, "normalize": { "mode": "fixed", "center": 0, "scale": 0 })")), "positive"),
        "normalize: a zero scale is refused");
    Check(Contains(refused(TaskWith(R"(, "normalize": { "mode": "fixed", "center": 0 })")), "\"center\" and \"scale\""),
        "normalize: fixed needs center and scale");
    Check(Contains(refused(TaskWith(R"(, "normalize": { "mode": "running", "exclude": ["c"] })")), "not a feature"),
        "normalize: an unknown excluded feature is refused");
    std::string const maskNormalized = R"({ "schema": "ppokit.task/1", "name": "t",
      "observation": { "state": { "size": 2 }, "mask": { "size": 2, "normalize": "running" } },
      "actions": { "pick": { "head": "categorical", "names": ["p"], "categories": 2, "mask": "mask" } },
      "rewards": { "R": { "label": "r" } } })";
    Check(Contains(refused(maskNormalized), "cannot be normalized"), "normalize: an action-mask group is refused");
    Check(Contains(refused(TaskWith("", R"( "critic": { "all": { "size": 3, "normalize": "running" } },)")),
              "only the actor observation"),
        "normalize: critic groups are refused");
}

fs::path Scratch(std::string const& name)
{
    fs::path const folder = fs::temp_directory_path() / "ppokit_stabilization_tests" / name;
    fs::remove_all(folder);
    fs::create_directories(folder);
    return folder;
}

using CorridorLearner = ppokit::graph::GraphLearner<2, 1>;

/** @brief The corridor task of the learner tests, its state group normalized as `normalize` says. */
schema::TaskSchema CorridorTask(Json const& normalize)
{
    Json task = Json::parse(Text(PPOKIT_CORRIDOR_TASK));
    if (!normalize.is_null()) task["observation"]["state"]["normalize"] = normalize;
    return schema::ParseTaskSchema(task.dump(), "task.json");
}

CorridorLearner Corridor(schema::TaskSchema const& task, core::PpoSettings const& settings)
{
    auto const graphs = schema::LoadBlockGraph(PPOKIT_CORRIDOR_BLOCKS, task);
    return CorridorLearner(schema::BuildGraph(graphs.actor), schema::BuildGraph(graphs.critic),
        schema::MakePolicyLayout(graphs, task), settings);
}

core::PpoSettings StabilizedSettings()
{
    core::PpoSettings settings;
    settings.actorLearningRate = 3e-3;
    settings.criticLearningRate = 3e-3;
    settings.minibatch = 64;
    settings.epochs = 2;
    settings.seed = 11;
    settings.targetKl = 0.01;
    settings.learningRateSchedule = core::LearningRateSchedule::KlAdaptive;
    settings.entropySchedule = core::EntropySchedule::Linear;
    settings.entropyCoefficient = 0.01;
    settings.finalEntropyCoefficient = 0.0;
    settings.entropyScheduleUpdates = 4;
    settings.valueNormalization = core::ValueNormalization::Running;
    settings.valueClip = 0.2;
    return settings;
}

void PpoLearnerTrainsSavesAndReloads()
{
    schema::TaskSchema const task = CorridorTask("running");
    core::PpoSettings const settings = StabilizedSettings();
    CorridorLearner learner = Corridor(task, settings);
    ppokit::tests::CorridorTask environment;
    CorridorLearner::Buffer buffer(256);
    ppokit::runtime::RolloutCollector<ppokit::tests::CorridorTask, CorridorLearner, CorridorLearner::Buffer> collector(
        environment, learner);
    bool finite = true;
    bool ratesInBounds = true;
    double firstShift = -1.0;
    core::UpdateStatistics last;
    for (int update = 0; update < 5; ++update)
    {
        collector.Collect(buffer);
        last = learner.Update(buffer);
        if (update == 0) firstShift = last.normalizationKl;
        finite = finite && std::isfinite(last.policyLoss) && std::isfinite(last.valueLoss)
            && std::isfinite(last.normalizationKl) && last.normalizationKl >= 0.0 && last.actorGradientNorm > 0.0;
        ratesInBounds = ratesInBounds && learner.ActorLearningRate() >= settings.minimumActorLearningRate
            && learner.ActorLearningRate() <= settings.maximumActorLearningRate;
    }
    Check(finite, "PPO: finite losses, gradient norms and policy shift with every stabilization on");
    Check(firstShift > 0.0, "PPO: the first published observation statistics move the policy, and the shift is measured");
    Check(ratesInBounds, "PPO: the KL-adaptive actor rate stays within its bounds");
    Check(last.criticLearningRate == settings.criticLearningRate, "PPO: the actor's KL never changes the critic rate");
    Check(last.entropyCoefficient == 0.0, "PPO: the linear entropy schedule reached its final value");
    Check(learner.ObservationStatistics().Moments()[0].count == 5.0 * 256.0,
        "PPO: every collected observation entered the statistics once");
    Check(learner.ValueStatistics().Moments().count == 5.0 * 256.0, "PPO: every value target entered the statistics");

    auto const graphs = schema::LoadBlockGraph(PPOKIT_CORRIDOR_BLOCKS, task);
    auto const identity = schema::ArtifactIdentityOf(task, graphs, "graph");
    fs::path const folder = Scratch("ppo");
    learner.SaveTraining(folder / "training.ppokit", identity);
    learner.SavePolicy(folder / "policy.ppokit", identity);
    Check(Contains(Text(folder / "policy.ppokit"), "observation_statistics")
            && Contains(Text(folder / "training.ppokit"), "value_statistics")
            && Contains(Text(folder / "training.ppokit"), "actor_learning_rate"),
        "PPO: the statistics and the adapted rate are saved; the policy keeps the observation statistics");
    CorridorLearner resumed = Corridor(task, settings);
    resumed.LoadTraining(folder / "training.ppokit", identity);
    CorridorLearner policy = Corridor(task, settings);
    policy.LoadPolicy(folder / "policy.ppokit", identity);
    bool same = true;
    for (float position = 0.F; position <= 1.F; position += 0.125F)
    {
        std::array<float, 2> const observation{position, 0.25F};
        same = same && resumed.Mean(observation) == learner.Mean(observation)
            && policy.Mean(observation) == learner.Mean(observation) && resumed.Value(observation) == learner.Value(observation);
    }
    Check(same, "PPO: a resumed learner and a loaded policy decide and value bit for bit as the saved one");
    Check(resumed.ActorLearningRate() == learner.ActorLearningRate(), "PPO: the adapted actor rate is restored");

    schema::TaskSchema const raw = CorridorTask(nullptr);
    auto const rawIdentity = schema::ArtifactIdentityOf(raw, graphs, "graph");
    CorridorLearner rawLearner = Corridor(raw, settings);
    Check(Contains(Refusal([&] { rawLearner.LoadPolicy(folder / "policy.ppokit", rawIdentity); }),
              "it reads normalized observations"),
        "PPO: a model that reads normalized observations is refused by a task that no longer normalizes");
    rawLearner.SavePolicy(folder / "raw.ppokit", rawIdentity);
    Check(!Contains(Text(folder / "raw.ppokit"), "observation_statistics") && !Contains(Text(folder / "raw.ppokit"), "normalization_v1"),
        "PPO: without normalization the policy file keeps its historical form");
    Check(Contains(Refusal([&] { policy.LoadPolicy(folder / "raw.ppokit", identity); }), "it reads raw observations"),
        "PPO: a model trained on raw observations is refused by a task that now normalizes");
}

/** @brief A critic that has not learned yet has not moved: its new scale alone must not clip its values. */
void ValueClippingReadsTheScaleOfTheCollection()
{
    core::PpoSettings settings;
    settings.criticLearningRate = 1e-7;
    settings.minibatch = 8;
    settings.epochs = 1;
    settings.valueNormalization = core::ValueNormalization::Running;
    settings.valueClip = 0.2;

    schema::TaskSchema const task = CorridorTask("none");
    CorridorLearner learner = Corridor(task, settings);
    CorridorLearner::Buffer buffer(64);
    for (double const reward : {100.0, 300.0})
    {
        buffer.Clear();
        while (!buffer.Full())
        {
            CorridorLearner::Buffer::Row row;
            row.observation[0] = static_cast<float>(buffer.Size()) / 64.F;
            auto const decision = learner.Decide(row.observation);
            row.action = decision.action;
            row.logProbability = decision.logProbability;
            row.value = decision.value;
            row.reward = reward + static_cast<double>(buffer.Size() % 2);
            row.end = ppokit::runtime::StepEnd::Terminated;
            buffer.Append(row);
        }
        Check(learner.Update(buffer).valueClipFraction == 0.0, "PPO: a critic that did not move is not clipped");
    }

    fs::path const fixture = PPOKIT_TEAM_GRAPH_PROJECT;
    schema::TaskSchema const teamTask = schema::LoadTaskSchema(fixture / "task.json");
    ppokit::graph::TeamGraphLearner team(teamTask, schema::LoadBlockGraph(fixture / "network.json", teamTask), settings, 16);
    std::array<float, 6> observations{};
    std::array<std::uint8_t, 3> const available{1, 1, 1};
    std::array<float, 3> actions{};
    int updates = 0;
    for (std::size_t step = 0; step < 32; ++step)
    {
        for (std::size_t input = 0; input < observations.size(); ++input) observations[input] = static_cast<float>((step + input) % 5) / 5.F;
        team.Act(observations.data(), available.data(), actions.data(), false);
        double const reward = (step < 16 ? 100.0 : 300.0) + static_cast<double>(step % 2);
        std::array<double, 3> const rewards{reward, reward, reward};
        if (!team.Observe(observations.data(), available.data(), rewards.data(), ppokit::runtime::StepEnd::Terminated)) continue;
        ++updates;
        Check(team.LastUpdate().valueClipFraction == 0.F, "MAPPO: a critic that did not move is not clipped");
    }
    Check(updates == 2, "MAPPO: two updates");
}

/** @brief A separate, raw actor gives the states of the collection and, at the new weights,
 *         the two means of each sampled action. Never play the sequence again at those weights. */
void TeamNormalizationUsesCollectedStates(std::string const& memory)
{
    using Learner = ppokit::graph::TeamGraphLearner;
    fs::path const fixture = PPOKIT_TEAM_GRAPH_PROJECT;
    Json taskJson = Json::parse(Text(fixture / "task.json"));
    auto const raw = schema::ParseTaskSchema(taskJson.dump(), "task.json");
    taskJson["observation"]["line"]["normalize"] = {{"mode", "running"}, {"exclude", {"elapsed"}}};
    auto const task = schema::ParseTaskSchema(taskJson.dump(), "task.json");
    Json network = Json::parse(Text(fixture / "network.json"));
    network["actor"]["nodes"]["embed"] = {{"type", memory}, {"width", 4}};
    auto const graphs = schema::ParseBlockGraph(network.dump(), "network.json", task);
    core::PpoSettings settings;
    settings.seed = 11;
    settings.minibatch = 4;
    settings.epochs = 2;
    settings.actorLearningRate = 0.01;
    constexpr std::size_t Steps = 7;
    Learner learner(task, graphs, settings, Steps, 1, 3);
    Learner reference(raw, graphs, settings, Steps, 1, 3);
    std::size_t const size = reference.Models().ActorStateSize();
    std::vector<float> state(size, 0.F);
    std::vector<float> next(size);
    struct Sample final
    {
        std::array<float, 2> observation;
        float action;
        std::vector<float> start;
    };
    std::vector<Sample> samples;
    auto const mean = [&](float const* observation, float const* start) {
        float output = 0.F;
        reference.Models().ActorMeansFromStates(&observation, &start, 1, &output, next.data());
        return output;
    };
    // Two members, the second destroyed after one step, the third absent throughout.
    // The learnable offsets are 2..9, population mean 5.5 and variance 5.25.
    std::array<float, 6> observations{0.F, 0.25F, 2.F, -0.75F, 400.F, 1.F};
    std::array<std::uint8_t, 3> available{1, 1, 0};
    std::array<float, 3> actions{};
    for (std::size_t step = 0; step < Steps; ++step)
    {
        observations[0] = 3.F + static_cast<float>(step);
        learner.Act(observations.data(), available.data(), actions.data(), false);
        Check(learner.ObservationStatistics().Moments().at(0).count == 0.0
                && learner.Means()[0] == mean(observations.data(), state.data()),
            memory + ": raw through the first collection");
        samples.push_back({{observations[0], observations[1]}, actions[0], state});
        if (step == 0) samples.push_back({{observations[2], observations[3]}, actions[1], state});
        state = next;
        available[1] = 0;
        observations[2] = 300.F;
        std::array<double, 3> const rewards{actions[0], 0.25, 0.0};
        learner.Observe(observations.data(), available.data(), rewards.data(), ppokit::runtime::StepEnd::Running);
    }
    auto const& moments = learner.ObservationStatistics().Moments();
    Check(moments.size() == 1 && moments[0].count == 8.0 && Near(moments[0].mean, 5.5)
            && Near(moments[0].Variance(), 5.25), memory + ": only the active agents and the non-excluded field");
    auto const trained = learner.Models().Actor().Parameters();
    auto const copy = reference.Models().Actor().Parameters();
    for (std::size_t i = 0; i < trained.size(); ++i) copy[i]->value = trained[i]->value;
    double const variance = std::exp(2.0 * learner.Models().LogStd(0));
    auto const scaled = [](float offset) { return static_cast<float>((offset - 5.5) / std::sqrt(5.25 + 1e-8)); };
    double shift = 0.0;
    for (Sample const& sample : samples)
    {
        auto normalized = sample.observation;
        normalized[0] = scaled(normalized[0]);
        double const before = static_cast<double>(sample.action) - mean(sample.observation.data(), sample.start.data());
        double const after = static_cast<double>(sample.action) - mean(normalized.data(), sample.start.data());
        double const change = (before * before - after * after) / (2.0 * variance);
        shift += std::expm1(change) - change;
    }
    Check(shift > 0.0 && Near(learner.LastUpdate().normalizationKl, shift / 8.0, 1e-6),
        memory + ": the shift uses the collected hidden and cell states at identical weights");

    auto const identity = schema::ArtifactIdentityOf(task, graphs, "graph");
    fs::path const folder = Scratch("team_" + memory);
    learner.SavePolicy(folder / "policy.ppokit", identity);
    learner.SaveTraining(folder / "training.ppokit", identity);
    Learner policy(task, graphs, settings, Steps, 1, 3);
    Learner resumed(task, graphs, settings, Steps, 1, 3);
    policy.LoadPolicy(folder / "policy.ppokit", identity);
    resumed.LoadTraining(folder / "training.ppokit", identity);
    std::array<float, 3> played{};
    std::array<float, 3> again{};
    for (int step = 0; step < 3; ++step)
    {
        learner.Act(observations.data(), available.data(), actions.data(), true);
        policy.Act(observations.data(), available.data(), played.data(), true);
        resumed.Act(observations.data(), available.data(), again.data(), true);
        Check(actions == played && actions == again && policy.ObservationStatistics().Moments()[0].count == 8.0,
            memory + ": policy and training checkpoint keep frozen moments in play");
    }
    learner.Act(observations.data(), available.data(), actions.data(), false);
    observations[0] = scaled(observations[0]);
    Check(learner.Means()[0] == mean(observations.data(), state.data()),
        memory + ": neither measuring the shift nor evaluation moved the live state");
}

void TeamLearnerTrainsSavesAndReloads()
{
    fs::path const fixture = PPOKIT_TEAM_GRAPH_PROJECT;
    Json taskJson = Json::parse(Text(fixture / "task.json"));
    taskJson["observation"]["line"]["normalize"] = "running";
    schema::TaskSchema const task = schema::ParseTaskSchema(taskJson.dump(), "task.json");
    auto const graphs = schema::LoadBlockGraph(fixture / "network.json", task);
    core::PpoSettings settings;
    settings.seed = 5;
    settings.minibatch = 8;
    settings.epochs = 2;
    settings.entropySchedule = core::EntropySchedule::Exponential;
    settings.entropyCoefficient = 0.01;
    settings.finalEntropyCoefficient = 0.001;
    settings.entropyScheduleUpdates = 2;
    settings.valueNormalization = core::ValueNormalization::Running;
    settings.valueClip = 0.5;
    settings.targetKl = 0.02;
    settings.learningRateSchedule = core::LearningRateSchedule::KlAdaptive;
    constexpr std::size_t Agents = 3;
    constexpr std::size_t Steps = 16;
    ppokit::graph::TeamGraphLearner learner(task, graphs, settings, Steps);
    std::array<float, Agents * 2> observations{};
    std::array<std::uint8_t, Agents> available{1, 1, 0};
    std::array<float, Agents> actions{};
    std::array<double, Agents> rewards{};
    float offset = 3.F;
    std::size_t updates = 0;
    bool finite = true;
    for (std::size_t step = 0; step < 3 * Steps; ++step)
    {
        for (std::size_t agent = 0; agent < Agents; ++agent)
        {
            observations[agent * 2] = offset + static_cast<float>(agent);
            observations[agent * 2 + 1] = static_cast<float>(step % 8) * 10.F;
        }
        learner.Act(observations.data(), available.data(), actions.data(), false);
        offset += 0.25F * actions[0];
        rewards = {-std::abs(offset), -std::abs(offset + 1.F), 0.0};
        bool const ends = step % 8 == 7;
        if (learner.Observe(observations.data(), available.data(), rewards.data(),
                ends ? ppokit::runtime::StepEnd::Truncated : ppokit::runtime::StepEnd::Running))
        {
            ++updates;
            auto const& statistics = learner.LastUpdate();
            finite = finite && std::isfinite(statistics.normalizationKl) && statistics.normalizationKl >= 0.F
                && std::isfinite(statistics.policyLoss) && learner.LastOptimization().actorGradientNorm > 0.0;
        }
    }
    Check(updates == 3 && finite, "MAPPO: three updates with finite losses, gradient norms and policy shift");
    Check(learner.ObservationStatistics().Moments()[0].count == 3.0 * Steps * 2.0,
        "MAPPO: the observations of the available agents entered the statistics once");
    Check(Near(learner.LastUpdate().entropyCoefficient, 0.001, 1e-6), "MAPPO: the exponential entropy schedule ended");
    auto const identity = schema::ArtifactIdentityOf(task, graphs, "graph");
    fs::path const folder = Scratch("team");
    learner.SaveTraining(folder / "training.ppokit", identity);
    learner.SavePolicy(folder / "policy.ppokit", identity);
    ppokit::graph::TeamGraphLearner policy(task, graphs, settings, Steps);
    policy.LoadPolicy(folder / "policy.ppokit", identity);
    ppokit::graph::TeamGraphLearner resumed(task, graphs, settings, Steps);
    resumed.LoadTraining(folder / "training.ppokit", identity);
    std::array<float, Agents> mine{};
    std::array<float, Agents> theirs{};
    std::array<float, Agents> again{};
    learner.Act(observations.data(), available.data(), mine.data(), true);
    policy.Act(observations.data(), available.data(), theirs.data(), true);
    resumed.Act(observations.data(), available.data(), again.data(), true);
    Check(mine == theirs && mine == again, "MAPPO: a loaded policy and a resumed learner act bit for bit as the saved one");
    Check(Contains(Text(folder / "training.ppokit"), "observation_statistics")
            && Contains(Text(folder / "training.ppokit"), "value_statistics"),
        "MAPPO: the training checkpoint holds the observation and value statistics");

    // A resumed run continues its entropy schedule from the saved update count.
    ppokit::graph::TeamGraphLearner continued(task, graphs, settings, Steps);
    continued.LoadTraining(folder / "training.ppokit", identity);
    bool updatedAgain = false;
    for (std::size_t step = 0; step < Steps; ++step)
    {
        continued.Act(observations.data(), available.data(), actions.data(), false);
        rewards = {-1.0, -2.0, 0.0};
        updatedAgain = continued.Observe(observations.data(), available.data(), rewards.data(),
                           step % 8 == 7 ? ppokit::runtime::StepEnd::Truncated : ppokit::runtime::StepEnd::Running)
            || updatedAgain;
    }
    Check(updatedAgain && Near(continued.LastUpdate().entropyCoefficient, 0.001, 1e-6),
        "MAPPO: a resumed run keeps the entropy coefficient of its update count, not the initial one");
}

/** @brief max |W^T W - gain^2 I| (tall) or |W W^T - gain^2 I| (wide) of a rows x columns matrix. */
double OrthogonalityError(std::vector<float> const& weights, std::size_t rows, std::size_t columns, double gain)
{
    bool const wide = rows < columns;
    std::size_t const n = wide ? rows : columns;
    std::size_t const m = wide ? columns : rows;
    double error = 0.0;
    for (std::size_t a = 0; a < n; ++a)
    {
        for (std::size_t b = 0; b < n; ++b)
        {
            double dot = 0.0;
            for (std::size_t k = 0; k < m; ++k)
            {
                double const left = wide ? weights[a * columns + k] : weights[k * columns + a];
                double const right = wide ? weights[b * columns + k] : weights[k * columns + b];
                dot += left * right;
            }
            error = std::max(error, std::abs(dot - (a == b ? gain * gain : 0.0)));
        }
    }
    return error;
}

void OrthogonalInitializationOnlyWhereAsked()
{
    schema::TaskSchema const task = schema::LoadTaskSchema(PPOKIT_CORRIDOR_TASK);
    Json graph = Json::parse(Text(PPOKIT_CORRIDOR_BLOCKS));
    auto const uniform = schema::ParseBlockGraph(graph.dump(), "graph.json", task);
    graph["initialization"] = "orthogonal";
    auto const orthogonal = schema::ParseBlockGraph(graph.dump(), "graph.json", task);
    Check(uniform.actor.initialization == ppokit::graph::Initialization::Uniform
            && orthogonal.critic.initialization == ppokit::graph::Initialization::Orthogonal,
        "initialization: uniform unless graph.json asks for orthogonal");
    Check(schema::ArtifactIdentityOf(task, uniform, "graph").graphHash
            == schema::ArtifactIdentityOf(task, orthogonal, "graph").graphHash,
        "initialization: not part of the model identity (loading replaces every weight)");
    graph["initialization"] = "xavier";
    Check(Contains(Refusal([&] { schema::ParseBlockGraph(graph.dump(), "graph.json", task); }), "\"orthogonal\""),
        "initialization: an unknown name is refused");

    core::PpoSettings settings;
    settings.seed = 4;
    settings.initialLogStd = -0.5;
    auto const build = [&](schema::BlockGraphSchema const& graphs) {
        return CorridorLearner(schema::BuildGraph(graphs.actor), schema::BuildGraph(graphs.critic),
            schema::MakePolicyLayout(graphs, task), settings);
    };
    CorridorLearner learner = build(orthogonal);
    CorridorLearner twin = build(orthogonal);
    std::vector<ppokit::graph::Parameter*> const actor = learner.Actor().Parameters();
    // Actor: mlp 2 -> 16 -> 16 (tanh), Gaussian head 16 -> 1, log-std.
    Check(actor.size() == 7, "initialization: actor tensors as expected");
    Check(OrthogonalityError(actor[0]->value, 16, 2, 5.0 / 3.0) < 1e-5
            && OrthogonalityError(actor[2]->value, 16, 16, 5.0 / 3.0) < 1e-5,
        "initialization: hidden tanh layers orthogonal with gain 5/3");
    Check(OrthogonalityError(actor[4]->value, 1, 16, 0.01) < 1e-7, "initialization: the policy head has gain 0.01");
    bool zeroBiases = true;
    for (std::size_t index : {1U, 3U, 5U})
    {
        for (float const bias : actor[index]->value) zeroBiases = zeroBiases && bias == 0.F;
    }
    Check(zeroBiases, "initialization: zero biases");
    Check(actor[6]->value == std::vector<float>{-0.5F}, "initialization: the log-std keeps initial_log_std");
    std::vector<ppokit::graph::Parameter*> const critic = learner.Critic().Parameters();
    Check(OrthogonalityError(critic[4]->value, 1, 16, 1.0) < 1e-5, "initialization: the value head has gain 1");
    bool same = true;
    std::vector<ppokit::graph::Parameter*> const twinActor = twin.Actor().Parameters();
    for (std::size_t index = 0; index < actor.size(); ++index) same = same && actor[index]->value == twinActor[index]->value;
    Check(same, "initialization: the same seed gives the same orthogonal weights");

    CorridorLearner plain = build(uniform);
    std::vector<ppokit::graph::Parameter*> const plainActor = plain.Actor().Parameters();
    float const bound = 1.F / std::sqrt(16.F);
    bool inBound = true;
    for (float const weight : plainActor[4]->value) inBound = inBound && std::abs(weight) <= bound;
    Check(inBound && plainActor[5]->value[0] != 0.F, "initialization: the default stays uniform, heads and biases included");
}

void LedgerMeasuresEachChannel()
{
    ppokit::runtime::RewardLedger ledger({1.0, 2.0}, 2);
    ledger.SetDiscount(0.5);
    // Stream 0: one episode of two steps; stream 1: one of one step.
    double const first[2] = {1.0, 0.0};
    double const second[2] = {3.0, 1.0};
    double const third[2] = {-1.0, std::nan("")};
    ledger.RecordWeighted(0, first);
    ledger.RecordWeighted(0, second);
    ledger.RecordWeighted(1, third);
    ledger.EndEpisode(0);
    ledger.EndEpisode(1);
    auto const summary = ledger.Summarize();
    auto const& a = summary.channels[0];
    auto const& b = summary.channels[1];
    Check(Near(a.stepMinimum, -1.0) && Near(a.stepMaximum, 3.0) && Near(a.stepVariance, 8.0 / 3.0, 1e-12)
            && Near(a.absoluteStepMean, 5.0 / 3.0) && a.activeShare == 1.0,
        "ledger: extremes, variance, absolute mean and activity of the weighted values");
    Check(b.nonFinite == 1 && Near(b.activeShare, 1.0 / 3.0) && b.stepMinimum == 0.0 && b.stepMaximum == 1.0,
        "ledger: a non-finite value is counted and kept out of the other figures");
    // Discounted sums: stream 0 gives 1 + 0.5 * 3 = 2.5, stream 1 gives -1: mean 0.75.
    Check(Near(a.discountedEpisodeMean, 0.75), "ledger: discounted episode sums with the training gamma");
    // Episode returns 4 + 1 = 5 (stream 0) and -1 + NaN (stream 1, not finite): fewer than two finite.
    Check(a.returnCorrelation == 0.0, "ledger: no correlation from fewer than two finite episodes");
    ppokit::runtime::RewardLedger twoEpisodes({1.0, 1.0}, 1);
    for (double const value : {1.0, 2.0, 3.0})
    {
        double const channels[2] = {value, -value};
        twoEpisodes.RecordWeighted(0, channels, value);
        twoEpisodes.EndEpisode(0);
    }
    auto const correlated = twoEpisodes.Summarize();
    Check(Near(correlated.channels[0].returnCorrelation, 1.0) && Near(correlated.channels[1].returnCorrelation, -1.0),
        "ledger: the correlation of each channel's episode sum with the episode return");
}

void AnalyzerGivesItsVerdicts()
{
    ppokit::runtime::RunLog log;
    for (char const* name : {"Goal", "Bonus", "Time", "Speed", "Noise"})
    {
        log.header.channels.push_back({name, name, 1.0});
    }
    for (std::uint64_t update = 1; update <= 4; ++update)
    {
        ppokit::runtime::UpdateRecord record;
        record.update = update;
        record.stage = update <= 2 ? "easy" : "hard";
        record.rewards.steps = 100;
        record.rewards.episodes = 10;
        ppokit::runtime::ChannelSummary goal;
        goal.weightedStepMean = 2.0;
        goal.absoluteStepMean = 2.0;
        goal.stepMaximum = 2.5;
        goal.stepMinimum = 1.0;
        goal.stepVariance = 0.01;
        goal.activeShare = 1.0;
        goal.returnCorrelation = 0.9;
        ppokit::runtime::ChannelSummary bonus;
        ppokit::runtime::ChannelSummary time;
        time.weightedStepMean = -0.01;
        time.absoluteStepMean = 0.01;
        time.stepMinimum = -0.01;
        time.stepMaximum = -0.01;
        time.activeShare = 1.0;
        ppokit::runtime::ChannelSummary speed;
        speed.weightedStepMean = 0.1;
        speed.absoluteStepMean = 0.1;
        speed.stepMinimum = -0.2;
        speed.stepMaximum = 0.3;
        speed.stepVariance = 0.01;
        speed.activeShare = 0.5;
        speed.returnCorrelation = update <= 2 ? -0.8 : 0.2;
        speed.nonFinite = update == 4 ? 1 : 0;
        ppokit::runtime::ChannelSummary noise;
        noise.weightedStepMean = 0.0;
        noise.absoluteStepMean = 0.2;
        noise.stepMinimum = -3.0;
        noise.stepMaximum = 3.0;
        noise.stepVariance = 4.0;
        noise.activeShare = 0.7;
        record.rewards.channels = {goal, bonus, time, speed, noise};
        log.updates.push_back(record);
    }
    auto const stages = ppokit::editor::AnalyzeRewards(log);
    Check(stages.size() == 2 && stages[0].stage == "easy" && stages[1].firstUpdate == 3 && stages[0].steps == 200,
        "analyzer: one analysis per curriculum stage");
    auto const has = [](ppokit::editor::ChannelAnalysis const& channel, ppokit::editor::RewardVerdict verdict) {
        return std::find(channel.verdicts.begin(), channel.verdicts.end(), verdict) != channel.verdicts.end();
    };
    using ppokit::editor::RewardVerdict;
    auto const& easy = stages[0].channels;
    Check(has(easy[0], RewardVerdict::Dominant) && easy[0].share > 0.8, "analyzer: a channel above 80 % dominates");
    Check(has(easy[1], RewardVerdict::NeverActive), "analyzer: a channel never active");
    Check(has(easy[2], RewardVerdict::Saturated), "analyzer: a constant channel active at every step is saturated");
    Check(has(easy[3], RewardVerdict::Contradictory) && !has(stages[1].channels[3], RewardVerdict::Contradictory),
        "analyzer: contradictory in the stage where its episodes lower the return, not in the other");
    Check(has(stages[1].channels[3], RewardVerdict::NonFinite) && !has(easy[3], RewardVerdict::NonFinite),
        "analyzer: non-finite values reported in their stage");
    Check(has(easy[4], RewardVerdict::HighVariance), "analyzer: a channel with most of the variance and little signal");
    Check(stages[0].channels[0].weight == 1.0 && Near(stages[0].channels[0].stepMean, 2.0),
        "analyzer: weights and contributions of the stage");
    Check(ppokit::editor::AnalyzeRewards(log, 1).size() == 1 && ppokit::editor::AnalyzeRewards(log, 1)[0].firstUpdate == 4,
        "analyzer: --last keeps the last updates");
    std::string const text = ppokit::editor::FormatRewardAnalysis(stages);
    Check(Contains(text, "Updates 1-2, stage 'easy': 200 steps, 20 episodes") && Contains(text, "Goal (dominant)"),
        "analyzer: the text report: " + text);

    // Rehearsals make the stages alternate: each still has one analysis, over all its updates.
    ppokit::runtime::RunLog rehearsed = log;
    for (auto& update : rehearsed.updates) update.stage = update.update % 2 == 1 ? "easy" : "hard";
    auto const alternating = ppokit::editor::AnalyzeRewards(rehearsed);
    Check(alternating.size() == 2 && alternating[0].stage == "easy" && alternating[0].episodes == 20 && alternating[0].lastUpdate == 3
            && alternating[1].firstUpdate == 2 && has(alternating[1].channels[3], RewardVerdict::NonFinite),
        "analyzer: one analysis per stage when they alternate, got " + std::to_string(alternating.size()));
    std::string const interrupted = ppokit::editor::FormatRewardAnalysis(alternating);
    Check(Contains(interrupted, "2 of the updates 1-3, stage 'easy': 200 steps, 20 episodes"),
        "analyzer: the text says that other updates come between: " + interrupted);

    // A journal written before the analyzer: its zeros are not measurements.
    ppokit::runtime::RunLog old = log;
    for (auto& update : old.updates)
    {
        update.rewards.analyzed = update.update == 4;
    }
    auto const oldStages = ppokit::editor::AnalyzeRewards(old);
    Check(oldStages.size() == 2 && oldStages[0].channels.empty() && oldStages[0].unanalyzedUpdates == 2
            && oldStages[1].unanalyzedUpdates == 1 && oldStages[1].channels.size() == 5 && oldStages[1].steps == 100,
        "analyzer: updates journaled before it are left out, and a stage without any gets no verdict");
    Check(Contains(ppokit::editor::FormatRewardAnalysis(oldStages), "journaled before the reward analyzer"),
        "analyzer: the report says which updates it left out");
}

void PotentialShapingTelescopes()
{
    using ppokit::runtime::StepEnd;
    double const gamma = 0.9;
    // Channels: [plain, potential]; 2 agents.
    ppokit::runtime::PotentialShaping shaping({false, true}, 2, gamma);
    Check(shaping.Enabled() && !ppokit::runtime::PotentialShaping({false}, 1, gamma).Enabled(),
        "potential: enabled only with a potential channel");
    std::uint8_t const both[2] = {1, 1};
    std::uint8_t const onlyFirst[2] = {1, 0};
    // Agent 0 reaches potentials 1, 2, 4 then terminates; agent 1 reaches 3 then leaves.
    double const potentials[3] = {1.0, 2.0, 4.0};
    double shapedReturn = 0.0;
    double discount = 1.0;
    for (int step = 0; step < 3; ++step)
    {
        double rewards[2] = {0.5 + potentials[step], 3.0};
        double channels[4] = {0.5, potentials[step], 0.0, 3.0};
        StepEnd const end = step == 2 ? StepEnd::Terminated : StepEnd::Running;
        shaping.Apply(rewards, channels, step == 0 ? both : onlyFirst, step == 0 ? onlyFirst : onlyFirst, end);
        Check(channels[0] == 0.5 && Near(rewards[0] - 0.5, channels[1]),
            "potential: the plain channel is kept, the reward carries F in place of the potential");
        if (step == 0)
        {
            Check(Near(channels[3], -0.0) && Near(rewards[1], 0.0),
                "potential: an agent that leaves ends like a termination (F = 0 - Phi(s) with Phi(s0) = 0)");
        }
        shapedReturn += discount * channels[1];
        discount *= gamma;
    }
    // F0 = 0.9*1 - 0, F1 = 0.9*2 - 1, F2 = 0 - 2 (termination): discounted sum = -Phi(s0) + 0 = 0.
    Check(Near(shapedReturn, 0.0, 1e-12), "potential: the discounted shaping telescopes to -Phi(s0) (taken as 0)");
    double rewards[2] = {7.0, 0.0};
    double channels[4] = {0.0, 7.0, 0.0, 0.0};
    shaping.Apply(rewards, channels, both, both, StepEnd::Truncated);
    Check(Near(channels[1], gamma * 7.0), "potential: a new episode starts from 0; a truncation keeps gamma Phi(s')");
    double again[4] = {0.0, 5.0, 0.0, 0.0};
    double reward[2] = {5.0, 0.0};
    shaping.Apply(reward, again, both, both, StepEnd::Running);
    Check(Near(again[1], gamma * 5.0), "potential: after a truncation the next episode starts from 0 again");
    shaping.Reset();
    double reset[4] = {0.0, 2.0, 0.0, 0.0};
    double resetReward[2] = {2.0, 0.0};
    shaping.Apply(resetReward, reset, both, both, StepEnd::Running);
    Check(Near(reset[1], gamma * 2.0), "potential: Reset forgets the abandoned episodes");
    double bounded[4] = {0.0, 5.0, 0.0, 0.0};
    double clamped[2] = {1.0, 0.0};
    bool refused = false;
    try
    {
        shaping.Apply(clamped, bounded, both, both, StepEnd::Running);
    }
    catch (std::runtime_error const& error)
    {
        refused = Contains(error.what(), "sum of its weighted channels");
    }
    Check(refused, "potential: a reward that is not the sum of its channels (a clamp) is refused");
    auto const task = schema::ParseTaskSchema(R"({ "schema": "ppokit.task/1", "name": "t",
      "observation": { "s": { "size": 1 } }, "actions": { "a": { "head": "gaussian", "names": ["x"] } },
      "rewards": { "Goal": { "label": "goal" }, "Closer": { "label": "closer", "potential": true } } })", "task.json");
    Check(!task.rewards[0].potential && task.rewards[1].potential, "potential: task.json marks the channel");
}

/** @brief A checkpoint without its first line, the header that holds the date. */
std::string Payload(fs::path const& path)
{
    std::string const text = Text(path);
    return text.substr(text.find('\n') + 1);
}

/**
 * @brief A finite reward too large for the statistics of the value targets fails its update:
 *        the learner keeps update N, whose checkpoint is the one of before and loads. The
 *        targets of a team are single precision: one that is finite never overflows them.
 */
void TooLargeRewardsFailTheUpdate()
{
    schema::TaskSchema const task = CorridorTask("running");
    core::PpoSettings settings = StabilizedSettings();
    CorridorLearner learner = Corridor(task, settings);
    ppokit::tests::CorridorTask environment;
    CorridorLearner::Buffer buffer(256);
    ppokit::runtime::RolloutCollector<ppokit::tests::CorridorTask, CorridorLearner, CorridorLearner::Buffer> collector(
        environment, learner);
    collector.Collect(buffer);
    learner.Update(buffer);
    auto const graphs = schema::LoadBlockGraph(PPOKIT_CORRIDOR_BLOCKS, task);
    auto const identity = schema::ArtifactIdentityOf(task, graphs, "graph");
    fs::path const folder = Scratch("large_rewards");
    learner.SaveTraining(folder / "before.ppokit", identity);
    collector.Collect(buffer);
    CorridorLearner::Buffer spiked(256);
    for (std::size_t row = 0; row < buffer.Size(); ++row)
    {
        auto transition = buffer[row];
        if (row == 20) transition.reward = 1e200;
        spiked.Append(transition);
    }
    Check(Contains(Refusal([&] { learner.Update(spiked); }), "statistics of the value targets")
            && learner.UpdateFailed() && learner.Updates() == 1,
        "PPO: a reward too large for the value statistics fails the update");
    learner.SaveTraining(folder / "after.ppokit", identity);
    Check(Payload(folder / "after.ppokit") == Payload(folder / "before.ppokit"),
        "PPO: the checkpoint saved after that failure is the one of the last completed update");
    CorridorLearner resumed = Corridor(task, settings);
    Check(Refusal([&] { resumed.LoadTraining(folder / "after.ppokit", identity); }).empty() && resumed.Updates() == 1,
        "PPO: the checkpoint saved after that failure loads");

    fs::path const fixture = PPOKIT_TEAM_GRAPH_PROJECT;
    schema::TaskSchema const teamTask = schema::LoadTaskSchema(fixture / "task.json");
    auto const teamGraphs = schema::LoadBlockGraph(fixture / "network.json", teamTask);
    auto const teamIdentity = schema::ArtifactIdentityOf(teamTask, teamGraphs, "graph");
    settings.minibatch = 8;
    // static: MSVC refuses a captured local constant as an array size in the lambda below.
    static constexpr std::size_t Agents = 3;
    constexpr std::size_t Steps = 8;
    ppokit::graph::TeamGraphLearner team(teamTask, teamGraphs, settings, Steps);
    std::array<float, Agents * 2> const observations{0.5F, 0.1F, -0.5F, 0.2F, 0.F, 0.F};
    std::array<std::uint8_t, Agents> const available{1, 1, 0};
    std::array<float, Agents> actions{};
    auto const rollout = [&](double reward) {
        for (std::size_t step = 0; step < Steps; ++step)
        {
            team.Act(observations.data(), available.data(), actions.data(), false);
            std::array<double, Agents> const rewards{reward, actions[1], 0.0};
            team.Observe(observations.data(), available.data(), rewards.data(), ppokit::runtime::StepEnd::Running);
        }
    };
    rollout(1.0);
    team.SaveTraining(folder / "team_before.ppokit", teamIdentity);
    Check(Contains(Refusal([&] { rollout(3e38); }), "non-finite advantage or value target") && team.UpdateFailed()
            && team.Updates() == 1,
        "MAPPO: rewards whose return is not finite fail the update");
    team.SaveTraining(folder / "team_after.ppokit", teamIdentity);
    Check(Payload(folder / "team_after.ppokit") == Payload(folder / "team_before.ppokit"),
        "MAPPO: the checkpoint saved after that failure is the one of the last completed update");
}

} // namespace

int main()
{
    RunningMomentsMatchTwoPasses();
    ValueNormalizerScales();
    SchedulesFollowTheirRules();
    ValueClippingIsPpo2();
    ObservationNormalizerTransforms();
    TaskSchemaReadsNormalize();
    PpoLearnerTrainsSavesAndReloads();
    ValueClippingReadsTheScaleOfTheCollection();
    TeamLearnerTrainsSavesAndReloads();
    for (std::string const memory : {"gru", "lstm"})
    {
        auto const error = Refusal([&] { TeamNormalizationUsesCollectedStates(memory); });
        Check(error.empty(), memory + ": running normalization with a team actor: " + error);
    }
    TooLargeRewardsFailTheUpdate();
    OrthogonalInitializationOnlyWhereAsked();
    LedgerMeasuresEachChannel();
    AnalyzerGivesItsVerdicts();
    PotentialShapingTelescopes();
    if (failures != 0)
    {
        std::cerr << failures << " stabilization check(s) failed\n";
        return 1;
    }
    std::cout << "stabilization checks passed\n";
    return 0;
}
