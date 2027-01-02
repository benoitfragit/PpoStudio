// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The decision X-ray probe (xray_probe.hpp) against the network DLL it shadows.
 * @details For PPO (the reach project, the categorical pong project, the switch task with a
 * gru block) and MAPPO (tests/fixtures/team_graph, and team_line_graph with a gru block):
 * the shadow's deterministic action equals the action of ppokit_policy_act /
 * ppokit_team_policy_act bit for bit, the recorded distribution is the one that action comes
 * from, the value equals the learner's own (de-normalized when the critic learns normalized
 * targets), and the read-only accessors the probe relies on change nothing of a training:
 * the checkpoint after N updates is the same with and without calling them.
 */
#include "xray_probe.hpp"
#include "xray_shift.hpp"

#include "ppokit/artifacts/sha256.hpp"
#include "ppokit/component/native_module.hpp"
#include "ppokit/graph/graph_learner.hpp"
#include "ppokit/graph/team_graph_learner.hpp"
#include "ppokit/network/network_library.hpp"
#include "ppokit/schema/block_graph_schema.hpp"
#include "ppokit/schema/project.hpp"
#include "ppokit/schema/task_schema.hpp"
#include "ppokit/schema/train_schema.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

namespace {

using namespace ppokit;

/** @brief Sizes of the trainings of the tests: small rollouts, a few updates. */
constexpr std::size_t RolloutSteps = 32;
constexpr std::size_t Minibatch = 16;
constexpr std::size_t Epochs = 2;
constexpr std::uint64_t Updates = 3;
constexpr std::size_t EpisodeSteps = 6;
constexpr std::size_t TeamCapacity = 3;
constexpr std::size_t TeamObservationSize = 2;
/** @brief Step of an episode from which agent 1 of the team is destroyed; agent 2 never exists. */
constexpr std::size_t DestroyedAt = 3;
constexpr double ProbabilityTolerance = 1e-12;

int failures = 0;

void Check(bool condition, std::string const& description)
{
    if (!condition)
    {
        std::cerr << "FAILED: " << description << '\n';
        ++failures;
    }
}

bool Contains(std::string const& text, std::string const& part)
{
    return text.find(part) != std::string::npos;
}

bool SameBits(float const* left, float const* right, std::size_t count)
{
    return std::memcmp(left, right, count * sizeof(float)) == 0;
}

std::string TextOf(std::filesystem::path const& path)
{
    std::ifstream in(path, std::ios::binary);
    return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

void WriteText(std::filesystem::path const& path, std::string const& text)
{
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out << text;
}

/** @brief A checkpoint without its header line, which holds the time it was written. */
std::string PayloadOf(std::filesystem::path const& path)
{
    std::string const text = TextOf(path);
    return text.substr(text.find('\n') + 1);
}

std::filesystem::path Folder(std::string const& name)
{
    std::filesystem::path const folder = std::filesystem::temp_directory_path() / "ppokit_xray_probe_tests" / name;
    std::filesystem::remove_all(folder);
    std::filesystem::create_directories(folder);
    return folder;
}

/** @brief The files of a project folder, with the small training sizes of these tests. */
struct TestProject final
{
    explicit TestProject(std::filesystem::path const& folder)
        : root(folder), task(schema::LoadTaskSchema(folder / "task.json")),
          graphs(schema::LoadBlockGraph(folder / "network.json", task))
    {
        if (std::filesystem::exists(folder / "training.json"))
        {
            schema::TrainingPlan const plan = schema::LoadTrainingPlan(folder / "training.json");
            settings = plan.ppo.Settings();
            sequenceLength = plan.ppo.SequenceLength();
        }
        settings.minibatch = Minibatch;
        settings.epochs = Epochs;
    }

    tools::XrayProbeSetup Setup(std::filesystem::path const& policy, std::filesystem::path const& training) const
    {
        tools::XrayProbeSetup setup;
        setup.task = &task;
        setup.graphs = &graphs;
        setup.settings = settings;
        setup.sequenceLength = sequenceLength;
        setup.policyFile = policy;
        setup.trainingFile = training;
        return setup;
    }

    artifacts::ArtifactIdentity Identity() const { return schema::ArtifactIdentityOf(task, graphs); }

    std::filesystem::path root;
    schema::TaskSchema task;
    schema::BlockGraphSchema graphs;
    core::PpoSettings settings;
    std::size_t sequenceLength = tools::XrayProbeSetup::DefaultSequenceLength;
};

/** @brief A project folder written for a test: a task file and the text of its networks. */
std::filesystem::path WriteProject(std::string const& name, std::filesystem::path const& taskFile,
    std::string const& networkText)
{
    std::filesystem::path const folder = Folder(name);
    std::filesystem::copy_file(taskFile, folder / "task.json");
    WriteText(folder / "network.json", networkText);
    return folder;
}

graph::GraphLearnerCore MakeSingle(TestProject const& project)
{
    graph::GraphLearnerCore learner(schema::BuildGraph(project.graphs.actor), schema::BuildGraph(project.graphs.critic),
        schema::MakePolicyLayout(project.graphs, project.task), project.settings, project.task.observation.size,
        project.task.actionSize);
    learner.SetSequenceLength(project.sequenceLength);
    learner.ReserveRollout(RolloutSteps);
    return learner;
}

/** @brief Observation of step `step` of the scripted single-agent episodes: bounded, never repeated. */
std::vector<float> ObservationAt(std::size_t step, std::size_t size)
{
    std::vector<float> observation(size);
    for (std::size_t index = 0; index < size; ++index)
    {
        observation[index] = std::sin(0.37F * static_cast<float>(step) + static_cast<float>(index));
    }
    return observation;
}

/** @brief Reads every output the distribution exposes; what a tool that inspects a decision does. */
double ReadDistribution(graph::GraphLearnerCore const& learner)
{
    heads::ActionDistribution<double> const& distribution = learner.Distribution();
    heads::HeadOutputs const& outputs = distribution.Outputs();
    double sum = 0.0;
    for (std::size_t component = 0; component < distribution.GaussianSize(); ++component)
    {
        sum += outputs.gaussianMeans[component] + outputs.gaussianLogStd[component];
    }
    for (std::size_t component = 0; component < distribution.BernoulliSize(); ++component)
    {
        sum += outputs.bernoulliLogits[component];
    }
    for (std::size_t logit = 0; logit < distribution.CategoricalLogits(); ++logit)
    {
        sum += outputs.categoricalLogits[logit];
    }
    return sum;
}

/**
 * @brief Trains a single-agent learner on scripted episodes of EpisodeSteps steps.
 * @param inspect True to read the distribution accessors after every decision.
 * @param rewardOffset Added to every reward: returns far from zero for the value normalization.
 * @return The statistics of each update.
 */
std::vector<core::UpdateStatistics> TrainSingle(graph::GraphLearnerCore& learner, TestProject const& project,
    std::uint64_t updates, bool inspect, double rewardOffset = 0.0)
{
    std::size_t const observationSize = project.task.observation.size;
    runtime::DynamicRolloutBuffer buffer(RolloutSteps, observationSize, project.task.actionSize, 1);
    runtime::DynamicTransition row;
    row.action.resize(project.task.actionSize);
    std::vector<core::UpdateStatistics> statistics;
    std::uint64_t const target = learner.Updates() + updates;
    std::size_t step = 0;
    double inspected = 0.0;
    while (learner.Updates() < target)
    {
        row.observation = ObservationAt(step, observationSize);
        learner.Decide(row.observation.data(), row.action.data(), row.logProbability, row.value);
        if (inspect)
        {
            inspected += ReadDistribution(learner);
        }
        bool const last = step % EpisodeSteps == EpisodeSteps - 1;
        row.reward = rewardOffset + 0.25 * row.observation[0] - 0.1 * row.action[0];
        row.nextValue = learner.Value(ObservationAt(step + 1, observationSize).data());
        row.end = last ? runtime::StepEnd::Truncated : runtime::StepEnd::Running;
        buffer.Append(row, 0);
        if (learner.Recurrent())
        {
            learner.RecordStep(buffer.Size() - 1, 0, row.end);
        }
        if (buffer.Full())
        {
            statistics.push_back(learner.Update(buffer));
        }
        ++step;
    }
    Check(!inspect || std::isfinite(inspected), "accessors: the distribution outputs are readable after a decision");
    return statistics;
}

bool SameStatistics(std::vector<core::UpdateStatistics> const& left, std::vector<core::UpdateStatistics> const& right)
{
    bool same = left.size() == right.size();
    for (std::size_t index = 0; same && index < left.size(); ++index)
    {
        same = left[index].policyLoss == right[index].policyLoss && left[index].valueLoss == right[index].valueLoss
            && left[index].entropy == right[index].entropy && left[index].approximateKl == right[index].approximateKl
            && left[index].explainedVariance == right[index].explainedVariance;
    }
    return same;
}

/** @brief A trained single-agent learner and its two files. */
struct TrainedSingle final
{
    TrainedSingle(TestProject const& project, std::filesystem::path const& folder, double rewardOffset = 0.0)
        : learner(MakeSingle(project)), training(folder / "training.ppokit"), policy(folder / "policy.ppokit")
    {
        statistics = TrainSingle(learner, project, Updates, true, rewardOffset);
        learner.SaveTraining(training, project.Identity());
        learner.SavePolicy(policy, project.Identity());
    }

    graph::GraphLearnerCore learner;
    std::filesystem::path training;
    std::filesystem::path policy;
    std::vector<core::UpdateStatistics> statistics;
};

/** @brief What building a probe throws, or "". */
std::string ProbeError(tools::XrayProbeSetup const& setup)
{
    try
    {
        tools::XrayProbe probe(setup);
    }
    catch (std::exception const& failure)
    {
        return failure.what();
    }
    return "";
}

void BackendsWithAShadow()
{
    Check(tools::XrayBackendSupported(PPOKIT_GRAPH_DYNAMIC_BACKEND) && tools::XrayBackendSupported("graph"),
        "the graph backends have a shadow");
    Check(!tools::XrayBackendSupported("native") && !tools::XrayBackendSupported(""),
        "a native backend has none: X-ray unavailable");
    Check(Contains(ProbeError(tools::XrayProbeSetup{}), "a task and its networks"),
        "a probe without project is refused in words");
}

/** @brief Reading the distribution after every decision leaves the training as it was, bit for bit. */
void SingleAccessorsChangeNothing(TestProject const& project, TrainedSingle const& inspected,
    std::filesystem::path const& folder)
{
    graph::GraphLearnerCore plain = MakeSingle(project);
    std::vector<core::UpdateStatistics> const statistics = TrainSingle(plain, project, Updates, false);
    plain.SaveTraining(folder / "plain.ppokit", project.Identity());
    Check(SameStatistics(statistics, inspected.statistics),
        "PPO accessors: the update statistics are the same with and without reading the distribution");
    Check(PayloadOf(folder / "plain.ppokit") == PayloadOf(inspected.training),
        "PPO accessors: the training checkpoint is the same, byte for byte");
}

/** @brief The reach project: Gaussian actions, the value of the learner, the records of an episode. */
void ShadowOfAGaussianPolicy()
{
    TestProject const project(PPOKIT_REACH_DIR);
    std::filesystem::path const folder = Folder("reach");
    TrainedSingle trained(project, folder);
    SingleAccessorsChangeNothing(project, trained, folder);

    auto const library = network::NetworkLibrary::Open(PPOKIT_SHARED_GRAPH_NETWORK, {}, &project.task);
    network::Policy policy(library, project.root, trained.policy);
    tools::XrayProbe probe(project.Setup(trained.policy, trained.training));
    view::XrayHeader const& header = probe.Header();
    Check(header.hasValue && probe.ValueNote().empty() && !header.recurrent && !header.hasCriticInput
            && header.agentCapacity == 1 && header.update == Updates
            && header.policySha256 == artifacts::Sha256OfFile(trained.policy)
            && header.gamma == project.settings.gamma && header.lambda == project.settings.lambda,
        "PPO probe: the header tells the policy, its update and that the value is recorded");
    Check(header.observationGroups.size() == 2 && header.observationGroups[0].name == "target"
            && header.observationGroups[0].featureNames == std::vector<std::string>({"dx", "dy"})
            && header.observationGroups[1].offset == 2 && header.action == std::vector<std::string>({"vx", "vy"})
            && header.heads.gaussianAxes == std::vector<std::size_t>({0, 1}) && header.rewardChannels.size() == 3
            && header.rewardChannels[2] == "Goal" && header.criticGroups.empty(),
        "PPO probe: the header names the observation groups, actions, heads and reward channels of task.json");

    std::filesystem::path const file = folder / "episode.xray";
    view::XrayWriter writer(file, header);
    probe.RecordTo(&writer);
    view::XrayLayout const layout = probe.Layout();
    std::size_t const observationSize = project.task.observation.size;
    constexpr std::uint32_t Episode = 7;
    bool sameAction = true;
    bool sameMean = true;
    bool sameLogStd = true;
    bool sameValue = true;
    policy.StartEpisode();
    probe.StartEpisode(Episode);
    for (std::size_t step = 0; step < EpisodeSteps; ++step)
    {
        std::vector<float> const observation = ObservationAt(100 + step, observationSize);
        std::array<float, 2> action{};
        policy.Act(observation.data(), action.data(), true);
        probe.Decide(observation.data(), nullptr, action.data());
        float const* const row = probe.Rows();
        sameAction = sameAction && SameBits(probe.ShadowActions(), action.data(), 2);
        sameMean = sameMean && SameBits(row + layout.GaussianMean(), action.data(), 2)
            && SameBits(row + layout.Action(), action.data(), 2)
            && SameBits(row + view::XrayLayout::Observation, observation.data(), observationSize);
        sameLogStd = sameLogStd && row[layout.GaussianLogStd()] == static_cast<float>(trained.learner.LogStd(0))
            && row[layout.GaussianLogStd() + 1] == static_cast<float>(trained.learner.LogStd(1));
        sameValue = sameValue
            && row[layout.Value()] == static_cast<float>(trained.learner.Value(observation.data()));
        double const reward = 0.5 + static_cast<double>(step);
        std::array<double, 3> const channels{reward, -1.0, 0.25};
        bool const last = step + 1 == EpisodeSteps;
        probe.Close(&reward, channels.data(), last ? runtime::StepEnd::Truncated : runtime::StepEnd::Running,
            ObservationAt(101 + step, observationSize).data(), nullptr);
    }
    Check(sameAction, "PPO probe: the shadow's action equals the action of ppokit_policy_act, bit for bit");
    Check(sameMean, "PPO probe: the recorded means are the deterministic action; observation and action are recorded");
    Check(sameLogStd, "PPO probe: the recorded log standard deviations are the learner's");
    Check(sameValue, "PPO probe: the recorded value equals the learner's own value");
    Check(probe.Verified() && probe.Decisions() == EpisodeSteps && probe.Mismatches() == 0 && probe.Finish(),
        "PPO probe: deterministic play is verified");

    view::Xray const xray = view::ReadXray(file);
    std::vector<float> const finalObservation = ObservationAt(100 + EpisodeSteps, observationSize);
    Check(xray.header.verified && xray.records.size() == EpisodeSteps + 1 && xray.episodes.size() == 1
            && xray.episodes[0].episode == Episode && xray.records[EpisodeSteps].terminal
            && xray.records[EpisodeSteps].end == PPOKIT_STEP_TRUNCATED && xray.records[2].end == PPOKIT_STEP_RUNNING,
        "PPO probe: one record per step and a terminal record, as the frames of a replay");
    Check(xray.records[3].rows[layout.Reward()] == 3.5F && xray.records[3].rows[layout.Channels() + 1] == -1.F
            && xray.records[3].rows[layout.Channels() + 2] == 0.25F
            && xray.records[3].rows[view::XrayLayout::Available] == 1.F,
        "PPO probe: the reward and its channels are recorded with the step");
    float const* const terminal = xray.records[EpisodeSteps].rows.data();
    Check(SameBits(terminal + view::XrayLayout::Observation, finalObservation.data(), observationSize)
            && terminal[layout.Value()] == static_cast<float>(trained.learner.Value(finalObservation.data())),
        "PPO probe: the terminal record of a truncated episode holds its last state and its value");

    // A sampled or foreign action is told apart.
    std::vector<float> const observation = ObservationAt(300, observationSize);
    std::array<float, 2> action{};
    policy.Act(observation.data(), action.data(), true);
    action[1] = std::nextafter(action[1], 2.F);
    probe.StartEpisode(Episode + 1);
    probe.Decide(observation.data(), nullptr, action.data());
    Check(!probe.Verified() && probe.Mismatches() == 1, "PPO probe: an action that is not the shadow's is counted");
}

/** @brief Whether the probe of `policy` with `training` records no value, for the other generation, and still acts as the policy. */
bool OtherGeneration(TestProject const& project, std::filesystem::path const& policy,
    std::filesystem::path const& training, std::vector<float> const& observation, std::array<float, 2> const& action)
{
    tools::XrayProbe probe(project.Setup(policy, training));
    probe.StartEpisode(0);
    probe.Decide(observation.data(), nullptr, action.data());
    return !probe.Header().hasValue && probe.ValueNote() == tools::XrayOtherGenerationNote
        && probe.Rows()[probe.Layout().Value()] == 0.F && probe.Verified();
}

/**
 * @brief Training artifacts that hold the very actor of the policy file, beside the critic
 *        and statistics of another update, or of another run at the same update: the actor
 *        does not tell them apart, the generation does.
 */
void OtherGenerationsWithTheSameActor(TestProject const& project, TrainedSingle& trained,
    std::filesystem::path const& folder, std::vector<float> const& observation, std::array<float, 2> const& action)
{
    // Its own later update, with the actor of the policy file put back over it.
    trained.learner.LoadPolicy(trained.policy, project.Identity());
    trained.learner.SaveTraining(folder / "later-critic.ppokit", project.Identity());
    Check(OtherGeneration(project, trained.policy, folder / "later-critic.ppokit", observation, action),
        "PPO probe: the critic of another update beside the same actor gives no value");

    // Another run (another seed) at the same update, with the same actor.
    TestProject otherRun = project;
    otherRun.settings.seed = project.settings.seed + 1;
    graph::GraphLearnerCore other = MakeSingle(otherRun);
    (void)TrainSingle(other, otherRun, Updates, false);
    other.LoadPolicy(trained.policy, project.Identity());
    other.SaveTraining(folder / "other-run.ppokit", project.Identity());
    Check(artifacts::ReadArtifactHeader(folder / "other-run.ppokit").updates
                == artifacts::ReadArtifactHeader(trained.policy).updates
            && OtherGeneration(project, trained.policy, folder / "other-run.ppokit", observation, action),
        "PPO probe: the critic of another run at the same update beside the same actor gives no value");
}

void ValueNeedsAMatchingTrainingArtifact()
{
    TestProject const project(PPOKIT_REACH_DIR);
    std::filesystem::path const folder = Folder("reach_value");
    TrainedSingle trained(project, folder);
    std::vector<float> const observation = ObservationAt(5, project.task.observation.size);
    std::array<float, 2> action{};
    trained.learner.Mean(observation.data(), action.data());

    tools::XrayProbe alone(project.Setup(trained.policy, {}));
    alone.StartEpisode(0);
    alone.Decide(observation.data(), nullptr, action.data());
    Check(!alone.Header().hasValue && Contains(alone.ValueNote(), "no training artifact")
            && alone.Rows()[alone.Layout().Value()] == 0.F && alone.Verified(),
        "PPO probe: a policy artifact alone gives the distribution and no value");

    // One more update: the training artifact is of another generation than the policy file.
    (void)TrainSingle(trained.learner, project, 1, false);
    trained.learner.SaveTraining(folder / "later.ppokit", project.Identity());
    tools::XrayProbe other(project.Setup(trained.policy, folder / "later.ppokit"));
    other.StartEpisode(0);
    other.Decide(observation.data(), nullptr, action.data());
    Check(!other.Header().hasValue && other.ValueNote() == tools::XrayOtherGenerationNote && other.Verified(),
        "PPO probe: a training artifact of another generation gives no value, and the actor stays the policy's");
    OtherGenerationsWithTheSameActor(project, trained, folder, observation, action);

    tools::XrayProbe damaged(project.Setup(trained.policy, folder / "missing.ppokit"));
    Check(!damaged.Header().hasValue && Contains(damaged.ValueNote(), "does not load"),
        "PPO probe: a training artifact that does not load gives no value and the reason");

    bool refused = false;
    try
    {
        tools::XrayProbe probe(project.Setup(trained.policy, {}));
        probe.Decide(observation.data(), nullptr, action.data());
    }
    catch (std::logic_error const&)
    {
        refused = true;
    }
    Check(refused, "PPO probe: a decision outside an episode is refused");
    refused = false;
    try
    {
        double const reward = 0.0;
        alone.Close(&reward, nullptr, runtime::StepEnd::Running);
        alone.Close(&reward, nullptr, runtime::StepEnd::Running);
    }
    catch (std::logic_error const&)
    {
        refused = true;
    }
    Check(refused, "PPO probe: a step is closed once");
}

/** @brief With value normalization the critic outputs normalized values: the probe records returns. */
void NormalizedCriticIsRecordedInReturnUnits()
{
    constexpr double RewardOffset = 5.0;
    TestProject project(PPOKIT_REACH_DIR);
    project.settings.valueNormalization = core::ValueNormalization::Running;
    std::filesystem::path const folder = Folder("reach_normalized");
    TrainedSingle trained(project, folder, RewardOffset);
    core::ValueNormalizer const& statistics = trained.learner.ValueStatistics();
    Check(statistics.Enabled() && statistics.Mean() > 1.0 && statistics.Deviation() != 1.0,
        "value normalization: the critic of the fixture learns normalized targets");
    tools::XrayProbe probe(project.Setup(trained.policy, trained.training));
    std::vector<float> const observation = ObservationAt(11, project.task.observation.size);
    std::array<float, 2> action{};
    trained.learner.Mean(observation.data(), action.data());
    probe.StartEpisode(0);
    probe.Decide(observation.data(), nullptr, action.data());
    float const recorded = probe.Rows()[probe.Layout().Value()];
    double const own = trained.learner.Value(observation.data());
    Check(probe.Header().hasValue && recorded == static_cast<float>(own),
        "value normalization: the recorded value is the learner's de-normalized value");
    // The raw critic output is (V - mean) / deviation: the recorded value is not it.
    Check(std::abs(static_cast<double>(recorded) - statistics.Normalize(own)) > 0.5,
        "value normalization: the recorded value is in the unit of the returns, not the critic's scale");
}

/** @brief Columns chosen in a set, presence dropped, in the actor and the critic: trained, saved, X-rayed. */
void ShadowOfAPolicyThatSelectsColumnsOfASet()
{
    std::filesystem::path const root = Folder("set_columns_project");
    WriteText(root / "task.json", R"({
      "schema": "ppokit.task/1", "name": "columns", "namespace": "ppokit::tests::columns",
      "observation": { "own": { "fields": ["north", "east"] },
                       "tracks": { "set": { "capacity": 4, "features": 5, "mask": "last" } } },
      "actions": { "move": { "head": "gaussian", "names": ["vx", "vy"], "bounds": [-1, 1], "map": "clip" } },
      "rewards": { "Goal": { "label": "Goal" } }
    })");
    WriteText(root / "network.json", R"({
      "schema": "ppokit.graph/2",
      "actor": {
        "nodes": { "own": { "type": "input", "from": "observation.own" },
                   "tracks": { "type": "input", "from": "observation.tracks" },
                   "columns": { "type": "select", "indices": [3, 0] },
                   "encoded": { "type": "entity_encoder", "width": 6, "activation": "tanh" },
                   "pooled": { "type": "masked_pool", "mode": "mean" },
                   "joined": { "type": "concat" },
                   "move": { "type": "gaussian_head" } },
        "edges": [ ["tracks", "columns"], ["columns", "encoded"], ["encoded", "pooled"], ["own", "joined.in1"],
                   ["pooled", "joined.in2"], ["joined", "move"] ]
      },
      "critic": {
        "nodes": { "tracks": { "type": "input", "from": "observation.tracks" },
                   "columns": { "type": "select", "indices": [1] },
                   "pooled": { "type": "masked_pool", "mode": "max" },
                   "value": { "type": "value" } },
        "edges": [ ["tracks", "columns"], ["columns", "pooled"], ["pooled", "value"] ]
      }
    })");
    TestProject const project(root);
    std::filesystem::path const folder = Folder("set_columns");
    TrainedSingle trained(project, folder);

    auto const library = network::NetworkLibrary::Open(PPOKIT_SHARED_GRAPH_NETWORK, {}, &project.task);
    network::Policy policy(library, project.root, trained.policy);
    tools::XrayProbe probe(project.Setup(trained.policy, trained.training));
    policy.StartEpisode();
    probe.StartEpisode(0);
    bool same = probe.Header().hasValue;
    for (std::size_t step = 0; step < EpisodeSteps; ++step)
    {
        std::vector<float> const observation = ObservationAt(40 + step, project.task.observation.size);
        std::array<float, 2> action{};
        policy.Act(observation.data(), action.data(), true);
        probe.Decide(observation.data(), nullptr, action.data());
        same = same && SameBits(probe.ShadowActions(), action.data(), 2)
            && probe.Rows()[probe.Layout().Value()] == static_cast<float>(trained.learner.Value(observation.data()));
        double const reward = 1.0;
        bool const last = step + 1 == EpisodeSteps;
        probe.Close(&reward, &reward, last ? runtime::StepEnd::Truncated : runtime::StepEnd::Running,
            ObservationAt(41 + step, project.task.observation.size).data(), nullptr);
    }
    Check(same && probe.Verified() && probe.Mismatches() == 0,
        "select of a set: the X-ray of a trained policy is verified, with the learner's own values");
}

/** @brief The pong project: a categorical action, probabilities that sum to 1. */
void ShadowOfACategoricalPolicy()
{
    TestProject const project(PPOKIT_PONG_DIR);
    std::filesystem::path const folder = Folder("pong");
    TrainedSingle trained(project, folder);
    SingleAccessorsChangeNothing(project, trained, folder);

    auto const library = network::NetworkLibrary::Open(PPOKIT_SHARED_GRAPH_NETWORK, {}, &project.task);
    network::Policy policy(library, project.root, trained.policy);
    tools::XrayProbe probe(project.Setup(trained.policy, trained.training));
    view::XrayLayout const layout = probe.Layout();
    Check(probe.Header().heads.categorical.size() == 1 && probe.Header().heads.categorical[0].categories == 3
            && layout.categoricalLogits == 3 && layout.gaussianSize == 0 && probe.Header().hasValue,
        "categorical probe: the header describes the categorical head");
    bool sameAction = true;
    bool sumsToOne = true;
    bool mostLikely = true;
    bool sameValue = true;
    probe.StartEpisode(0);
    for (std::size_t step = 0; step < 2 * EpisodeSteps; ++step)
    {
        std::vector<float> const observation = ObservationAt(40 + step, project.task.observation.size);
        float action = -1.F;
        policy.Act(observation.data(), &action, true);
        probe.Decide(observation.data(), nullptr, &action);
        float const* const row = probe.Rows();
        std::vector<double> const probabilities =
            view::CategoricalProbabilities(row + layout.CategoricalLogit(), nullptr, 3);
        double const sum = probabilities[0] + probabilities[1] + probabilities[2];
        std::size_t const best = static_cast<std::size_t>(
            std::max_element(probabilities.begin(), probabilities.end()) - probabilities.begin());
        sameAction = sameAction && SameBits(probe.ShadowActions(), &action, 1);
        sumsToOne = sumsToOne && std::abs(sum - 1.0) < ProbabilityTolerance;
        mostLikely = mostLikely && action == static_cast<float>(best);
        sameValue = sameValue && row[layout.Value()] == static_cast<float>(trained.learner.Value(observation.data()));
        double const reward = 1.0;
        probe.Close(&reward, nullptr, runtime::StepEnd::Running);
    }
    Check(sameAction && probe.Verified(), "categorical probe: the shadow's category equals the DLL's, bit for bit");
    Check(sumsToOne, "categorical probe: the probabilities of the recorded logits sum to 1");
    Check(mostLikely, "categorical probe: the category taken is the most likely one");
    Check(sameValue, "categorical probe: the recorded value equals the learner's own value");
}

/** @brief Independent softmax for the synthetic paddle policy. */
bool PaddleProbabilities(std::vector<double> const& probabilities, double x)
{
    double const left = std::exp(-x);
    double const stay = std::exp(0.5);
    double const right = std::exp(x);
    double const total = left + stay + right;
    return probabilities.size() == 3 && std::abs(probabilities[0] - left / total) < ProbabilityTolerance
        && std::abs(probabilities[1] - stay / total) < ProbabilityTolerance
        && std::abs(probabilities[2] - right / total) < ProbabilityTolerance;
}

/** @brief Replay two actual decisions and reject independently changed copies of the recording. */
void RecordedPaddleShift(tools::XrayProbeSetup const& setup, std::filesystem::path const& file)
{
    auto const digest = artifacts::Sha256OfFile(file);
    auto const policyDigest = artifacts::Sha256OfFile(setup.policyFile);
    auto const recording = view::ReadXray(file);
    auto const paddle = recording.layout.observationSize - 1;
    auto const folder = file.parent_path();
    WriteText(folder / "project.json", R"({"schema":"ppokit.project/1","name":"paddle_shift",
        "program":{"executable":"ppokit-run","train":["train","--project","{project}"]}})");
    auto const snapshot = [&](view::XrayRecord const& decision) {
        return tools::MeasureProjectShift(folder, setup.policyFile.filename(), recording.header, decision,
            paddle, 0.75F, -1.F, 1.F);
    };
    auto const saved = recording.records.front().rows;
    auto const measured = snapshot(recording.records.front());
    Check(measured.originalAction == 1 && measured.shiftedAction == 2
            && PaddleProbabilities(measured.shiftedProbabilities, 0.75) && saved == recording.records.front().rows,
        "shift: the in-memory decision is unchanged and matches the analytical response");
    for (bool truncate : {false, true})
    {
        auto malformed = recording.records.front();
        if (truncate) malformed.rows.clear();
        else malformed.end = 99;
        bool refused = false;
        try { (void)snapshot(malformed); }
        catch (std::invalid_argument const&) { refused = true; }
        Check(refused, "shift: reject malformed snapshots before accessing the observation");
    }
    schema::BlockGraphSchema discrete;
    discrete.actor.blocks.emplace_back();
    discrete.actor.blocks.back().type = schema::BlockType::Embedding;
    auto categoricalInput = setup;
    categoricalInput.graphs = &discrete;
    bool refusedEmbedding = false;
    try { (void)tools::MeasureXrayShift(categoricalInput, file, 0, paddle, 1.F, -1.F, 1.F); }
    catch (std::exception const& error) { refusedEmbedding = std::string(error.what()).find("embedding") != std::string::npos; }
    Check(refusedEmbedding, "shift: reject discrete embedding inputs before constructing a shadow");
    for (float delta : {-0.75F, -0.25F, 0.25F, 0.75F})
    {
        auto const result = tools::MeasureXrayShift(setup, file, 0, paddle, delta, -1.F, 1.F);
        std::size_t const expected = std::abs(delta) < 0.5F ? 1 : (delta > 0.F ? 2 : 0);
        Check(result.policySha256 == policyDigest && result.episode == 7 && result.step == 0
                && result.before == 0.F && result.after == delta
                && result.originalAction == 1 && result.shiftedAction == expected
                && PaddleProbabilities(result.originalProbabilities, 0.0)
                && PaddleProbabilities(result.shiftedProbabilities, delta),
            "recorded shift: both distributions and modes agree with the analytical policy");
    }
    auto const second = tools::MeasureXrayShift(setup, file, 1, paddle, -1.F, -1.F, 1.F);
    Check(second.step == 1 && second.before == 0.75F && second.after == -0.25F
            && second.originalAction == 2 && second.shiftedAction == 1
            && PaddleProbabilities(second.originalProbabilities, 0.75)
            && PaddleProbabilities(second.shiftedProbabilities, -0.25),
        "recorded shift: add the delta to the selected observation, not the first one");
    auto const control = tools::MeasureXrayShift(setup, file, 0, 0, 0.75F, -1.F, 1.F);
    Check(control.originalAction == control.shiftedAction && control.originalProbabilities == control.shiftedProbabilities,
        "recorded shift: an unused ball coordinate does not affect the paddle policy");

    // What a user is offered: the paddle moved from 0 to 0.75 between the two decisions, nothing else did.
    auto const project = schema::LoadProject(folder);
    auto const offered = tools::ReadShiftInputs(project, setup.policyFile, file);
    Check(offered.problem.empty() && offered.inputs.size() == 1
            && offered.inputs[0].coordinate == paddle && offered.inputs[0].lowest == 0.F
            && offered.inputs[0].highest == 0.75F && !offered.inputs[0].whole,
        "shift inputs: only the input that moved, with the values of the decisions: " + offered.problem);
    Check(!tools::ReadShiftInputs(project, setup.policyFile, "missing.xray").problem.empty(),
        "shift inputs: a missing file is a sentence, not a crash");
    WriteText(folder / "cut.xray", "XRAY");
    Check(!tools::ReadShiftInputs(project, setup.policyFile, "cut.xray").problem.empty(), "shift inputs: so is a damaged one");
    Check(tools::ReadShiftInputs(project, file, file).problem.find("another policy") != std::string::npos,
        "shift inputs: a policy that is not the one recorded");
    {
        // Two inputs swapped in the task: same size, other names. Offering them would name the wrong input.
        std::ifstream input(folder / "task.json");
        std::string const task((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
        input.close();
        auto swapped = task;
        auto const x = swapped.find("\"ball_x\"");
        auto const y = swapped.find("\"ball_y\"");
        Check(x != std::string::npos && y != std::string::npos, "shift inputs: the Pong task names ball_x and ball_y");
        swapped.replace(x, 8, "\"ball_y\"").replace(y, 8, "\"ball_x\"");
        WriteText(folder / "task.json", swapped);
        auto const changed = tools::ReadShiftInputs(project, setup.policyFile, file);
        Check(changed.inputs.empty() && changed.problem.find("build the timeline again") != std::string::npos,
            "shift inputs: a task changed since the recording is said: " + changed.problem);
        WriteText(folder / "task.json", task);
    }

    auto reject = [&](std::filesystem::path const& source, std::size_t record, std::size_t coordinate,
                      float delta, char const* reason, float low = -1.F, float high = 1.F) {
        try
        {
            (void)tools::MeasureXrayShift(setup, source, record, coordinate, delta, low, high);
        }
        catch (std::exception const&)
        {
            return;
        }
        Check(false, std::string("recorded shift must reject ") + reason);
    };
    reject(file, 2, paddle, 0.25F, "a terminal row with a valid observation");
    reject(file, 3, paddle, 0.25F, "a missing record");
    reject(file, 0, paddle + 1, 0.25F, "an invalid coordinate");
    reject(file, 0, paddle, 0.F, "a zero delta");
    reject(file, 1, paddle, 1e-10F, "a delta lost to float rounding");
    reject(file, 1, paddle, 0.5F, "a shifted value outside the bounds");
    reject(file, 0, paddle, std::numeric_limits<float>::quiet_NaN(), "a non-finite delta");
    reject(file, 0, paddle, 0.25F, "reversed bounds", 1.F, -1.F);
    reject(file, 1, paddle, -0.5F, "an original value outside bounds", -0.5F, 0.5F);
    reject(file, 0, paddle, 0.25F, "an infinite bound", -1.F, std::numeric_limits<float>::infinity());

    auto altered = [&](auto change, char const* reason) {
        auto copy = recording;
        change(copy);
        auto const path = file.parent_path() / "altered.xray";
        {
            view::XrayWriter writer(path, copy.header);
            for (auto const& row : copy.records)
            {
                Check(writer.Write(row.episode, row.step, row.end, row.terminal, row.rows.data()), "write altered row");
            }
            Check(writer.Finish(copy.header.verified), "finish altered recording");
        }
        if (!copy.header.verified)
        {
            bool refusedBeforeRead = false;
            try { (void)tools::MeasureXrayShift(setup, path, copy.records.size(), paddle, 0.25F, -1.F, 1.F); }
            catch (std::invalid_argument const&) { refusedBeforeRead = true; }
            catch (std::out_of_range const&) {}
            Check(refusedBeforeRead, "shift: reject the header before fetching any record");
        }
        reject(path, 0, paddle, 0.25F, reason);
    };
    altered([](auto& copy) {
        auto& digit = copy.header.policySha256.at(0);
        digit = digit == '0' ? '1' : '0';
    }, "a different policy digest");
    altered([](auto& copy) { copy.header.observationGroups.back().name = "other"; }, "a renamed observation group");
    altered([](auto& copy) { copy.records[0].rows[copy.layout.Action()] = 0.F; }, "a different recorded action");
    altered([](auto& copy) { copy.records[0].rows[copy.layout.CategoricalLogit()] = 0.125F; },
        "a changed logit even when the action still matches");
    altered([](auto& copy) { copy.records[0].rows[view::XrayLayout::Available] = 0.F; }, "an absent agent");
    altered([](auto& copy) { copy.header.verified = false; }, "an unverified recording");
    altered([](auto& copy) { copy.header.update.reset(); }, "a missing update");
    altered([](auto& copy) { copy.header.update = 1; }, "another update of the policy");
    altered([](auto& copy) { copy.header.recurrent = true; }, "a recurrent recording");
    Check(artifacts::Sha256OfFile(file) == digest, "recorded shift leaves the original X-ray file untouched");
}

/** @brief A limit moved past the other one: a sentence that names the input, and a smaller shift still works. */
void ShiftedLimitOfADynamicRange()
{
    auto const source = WriteProject("range_shift", std::filesystem::path(PPOKIT_PONG_DIR) / "task.json", R"({
          "schema": "ppokit.graph/2",
          "actor": {
            "nodes": {
              "x": { "type": "input", "from": "observation.ball" },
              "speed": { "type": "select", "indices": [0] },
              "minimum": { "type": "select", "indices": [1] },
              "maximum": { "type": "select", "indices": [2] },
              "range": { "type": "dynamic_range" },
              "move": { "type": "categorical_head" }
            },
            "edges": [["x", "speed"], ["x", "minimum"], ["x", "maximum"], ["speed", "range.value"],
                      ["minimum", "range.minimum"], ["maximum", "range.maximum"], ["range", "move"]]
          },
          "critic": {
            "nodes": { "x": { "type": "input", "from": "observation.paddle" }, "v": { "type": "value" } },
            "edges": [["x", "v"]]
          }
        })");
    TestProject const project(source);
    auto learner = MakeSingle(project);
    auto const file = project.root / "policy.ppokit";
    learner.SavePolicy(file, project.Identity());
    auto const library = network::NetworkLibrary::Open(PPOKIT_SHARED_GRAPH_NETWORK, {}, &project.task);
    network::Policy policy(library, project.root, file);
    auto const setup = project.Setup(file, {});
    auto const recording = project.root / "range.xray";
    {
        tools::XrayProbe probe(setup);
        view::XrayWriter writer(recording, probe.Header());
        probe.RecordTo(&writer);
        probe.StartEpisode(0);
        std::vector<float> observation(project.task.observation.size, 0.F);
        observation[0] = 0.25F;
        observation[2] = 0.5F;
        float action = -1.F;
        policy.Act(observation.data(), &action, true);
        probe.Decide(observation.data(), nullptr, &action);
        double const reward = 0.0;
        probe.Close(&reward, nullptr, runtime::StepEnd::Terminated, observation.data());
        Check(probe.Finish(), "range shift: write the decision");
    }
    auto const result = tools::MeasureXrayShift(setup, recording, 0, 1, 0.25F, -1.F, 1.F);
    Check(result.after == 0.25F && result.shiftedProbabilities.size() == 3, "range shift: a limit that stays in order is measured");
    std::string reason;
    try { (void)tools::MeasureXrayShift(setup, recording, 0, 1, 0.75F, -1.F, 1.F); }
    catch (std::invalid_argument const& error) { reason = error.what(); }
    Check(reason.find("once input 1 goes from 0") != std::string::npos && reason.find("Choose another shift") != std::string::npos
            && reason.find("'range'") != std::string::npos,
        "range shift: a minimum moved above the maximum is explained: " + reason);
}

/** @brief A synthetic Pong policy with logits (-paddle_x, 0.5, paddle_x).
 * A small shift changes the probabilities even when the deterministic action stays put.
 */
void ControlledPaddleShift()
{
    TestProject const project(WriteProject("paddle_shift", std::filesystem::path(PPOKIT_PONG_DIR) / "task.json",
        R"({
          "schema": "ppokit.graph/2",
          "actor": {
            "nodes": {
              "x": { "type": "input", "from": "observation.paddle" },
              "move": { "type": "categorical_head" }
            },
            "edges": [["x", "move"]]
          },
          "critic": {
            "nodes": {
              "x": { "type": "input", "from": "observation.paddle" },
              "v": { "type": "value" }
            },
            "edges": [["x", "v"]]
          }
        })"));
    auto learner = MakeSingle(project);
    auto const parameters = learner.Actor().Parameters();
    if (project.task.actionSize != 1 || parameters.size() != 2 || parameters[0]->value.size() != 3
        || parameters[1]->value.size() != 3)
    {
        throw std::logic_error("paddle shift: expected one scalar input and three logits");
    }
    parameters[0]->value = {-1.F, 0.F, 1.F};
    parameters[1]->value = {0.F, 0.5F, 0.F};
    auto const file = project.root / "policy.ppokit";
    learner.SavePolicy(file, project.Identity());
    auto const digest = artifacts::Sha256OfFile(file);
    auto const library = network::NetworkLibrary::Open(PPOKIT_SHARED_GRAPH_NETWORK, {}, &project.task);
    network::Policy policy(library, project.root, file);
    tools::XrayProbe baseline(project.Setup(file, {}));
    tools::XrayProbe shifted(project.Setup(file, {}));
    auto const recording = project.root / "paddle.xray";
    view::XrayWriter writer(recording, baseline.Header());
    baseline.RecordTo(&writer);
    baseline.StartEpisode(7);
    shifted.StartEpisode(0);
    std::vector<float> const origin(project.task.observation.size, 0.F);
    float action = -1.F;
    policy.Act(origin.data(), &action, true);
    baseline.Decide(origin.data(), nullptr, &action);
    auto const offset = baseline.Layout().CategoricalLogit();
    std::vector<float> const saved(baseline.Rows(), baseline.Rows() + baseline.Layout().RowFloats());
    double const reward = 0.0;
    for (float x : {0.F, -0.25F, 0.25F, 0.75F, -0.75F, 0.25F, -0.25F, 0.F})
    {
        auto observation = origin;
        observation.back() = x;
        float move = -1.F;
        policy.Act(observation.data(), &move, true);
        shifted.Decide(observation.data(), nullptr, &move);
        auto const probabilities = view::CategoricalProbabilities(shifted.Rows() + offset, nullptr, 3);
        Check(PaddleProbabilities(probabilities, x),
            "paddle shift: the recorded probabilities follow the analytical policy");
        float const expectedMove = std::abs(x) < 0.5F ? 1.F : (x > 0.F ? 2.F : 0.F);
        Check(move == expectedMove, "paddle shift: only the larger shifts change the mode");
        shifted.Close(&reward, nullptr, runtime::StepEnd::Running);
    }
    auto invalid = origin;
    invalid.back() = std::numeric_limits<float>::quiet_NaN();
    bool rejected = false;
    try
    {
        shifted.Decide(invalid.data(), nullptr, &action);
    }
    catch (std::invalid_argument const&)
    {
        rejected = true;
    }
    Check(rejected, "paddle shift: a non-finite observation is rejected");
    Check(action == 1.F && SameBits(saved.data(), baseline.Rows(), saved.size()),
        "paddle shift: probing a copy leaves the pending reference decision unchanged");
    baseline.Close(&reward, nullptr, runtime::StepEnd::Running);
    auto next = origin;
    next.back() = 0.75F;
    policy.Act(next.data(), &action, true);
    baseline.Decide(next.data(), nullptr, &action);
    baseline.Close(&reward, nullptr, runtime::StepEnd::Terminated, origin.data());
    Check(baseline.Finish(), "paddle shift: write the two decisions and their terminal state");
    RecordedPaddleShift(project.Setup(file, {}), recording);
    Check(baseline.Verified() && shifted.Verified() && artifacts::Sha256OfFile(file) == digest,
        "paddle shift: both probes match the DLL and leave the policy unchanged");
}

/** @brief Networks of the switch task with a gru block in the actor, and in the critic when asked. */
std::string SwitchNetworks(bool criticMemory)
{
    std::string const criticMiddle = criticMemory ? R"({ "type": "gru", "width": 5 })"
                                                  : R"({ "type": "dense", "width": 5, "activation": "tanh" })";
    return R"({
      "schema": "ppokit.graph/2",
      "actor": {
        "nodes": {
          "state":  { "type": "input", "from": "observation.state" },
          "seen":   { "type": "dense", "width": 8, "activation": "tanh" },
          "middle": { "type": "gru", "width": 6 },
          "move":   { "type": "gaussian_head" },
          "press":  { "type": "bernoulli_head" }
        },
        "edges": [ ["state", "seen"], ["seen", "middle"], ["middle", "move"], ["middle", "press"] ]
      },
      "critic": {
        "nodes": {
          "state":  { "type": "input", "from": "observation.state" },
          "middle": )" + criticMiddle + R"(,
          "value":  { "type": "value" }
        },
        "edges": [ ["state", "middle"], ["middle", "value"] ]
      }
    })";
}

/** @brief A policy with memory: the shadow follows the episodes with its own memory. */
void ShadowOfAPolicyWithMemory(bool criticMemory)
{
    std::string const name = criticMemory ? "switch_critic_memory" : "switch_actor_memory";
    TestProject const project(WriteProject(name, PPOKIT_SWITCH_TASK, SwitchNetworks(criticMemory)));
    std::filesystem::path const folder = project.root / "files";
    std::filesystem::create_directories(folder);
    TrainedSingle trained(project, folder);

    auto const library = network::NetworkLibrary::Open(PPOKIT_SHARED_GRAPH_NETWORK, {}, &project.task);
    network::Policy policy(library, project.root, trained.policy);
    tools::XrayProbe probe(project.Setup(trained.policy, trained.training));
    view::XrayLayout const layout = probe.Layout();
    Check(probe.Header().recurrent && probe.Header().hasValue == !criticMemory
            && Contains(probe.ValueNote(), criticMemory ? "critic has a memory" : ""),
        name + ": the header flags the memory, and the value only of a critic without one");
    bool sameAction = true;
    bool decisionFollowsLogit = true;
    for (std::uint32_t episode = 0; episode < 2; ++episode)
    {
        policy.StartEpisode();
        probe.StartEpisode(episode);
        for (std::size_t step = 0; step < EpisodeSteps; ++step)
        {
            std::vector<float> const observation = ObservationAt(9 * episode + step, project.task.observation.size);
            std::array<float, 2> action{};
            policy.Act(observation.data(), action.data(), true);
            probe.Decide(observation.data(), nullptr, action.data());
            sameAction = sameAction && SameBits(probe.ShadowActions(), action.data(), 2);
            decisionFollowsLogit = decisionFollowsLogit
                && (action[1] == 1.F) == (probe.Rows()[layout.BernoulliLogit()] > 0.F)
                && SameBits(probe.Rows() + layout.GaussianMean(), action.data(), 1);
            double const reward = 0.0;
            bool const last = step + 1 == EpisodeSteps;
            probe.Close(&reward, nullptr, last ? runtime::StepEnd::Terminated : runtime::StepEnd::Running);
        }
    }
    Check(sameAction && probe.Verified(),
        name + ": the shadow's action equals the DLL's over two episodes, bit for bit");
    Check(decisionFollowsLogit, name + ": the Bernoulli decision follows the recorded logit");
}

/** @brief One step of the scripted team: agents 0 and 1 present, agent 1 destroyed half-way. */
struct TeamStep final
{
    std::array<float, TeamCapacity * TeamObservationSize> observations{};
    std::array<std::uint8_t, TeamCapacity> available{};
};

TeamStep TeamStepOf(std::size_t episodeStep, std::size_t episode)
{
    TeamStep step;
    for (std::size_t agent = 0; agent < TeamCapacity; ++agent)
    {
        step.observations[agent * TeamObservationSize] =
            std::sin(0.3F * static_cast<float>(episodeStep + 7 * episode) + static_cast<float>(agent));
        step.observations[agent * TeamObservationSize + 1] = 0.1F * static_cast<float>(episodeStep);
    }
    step.available = {1, static_cast<std::uint8_t>(episodeStep < DestroyedAt ? 1 : 0), 0};
    return step;
}

/** @brief The members of every scripted episode: the agents present at its first step. */
constexpr std::array<std::uint8_t, TeamCapacity> TeamMembers{1, 1, 0};

/**
 * @brief Trains a team learner on the scripted episodes.
 * @param inspect True to call Means and PeekCritic between every Act and its Observe.
 */
void TrainTeam(graph::TeamGraphLearner& learner, std::uint64_t updates, bool inspect, double rewardOffset = 0.0)
{
    std::uint64_t const target = learner.Updates() + updates;
    std::size_t clock = 0;
    std::array<float, TeamCapacity> values{};
    double inspected = 0.0;
    while (learner.Updates() < target)
    {
        std::size_t const episode = clock / EpisodeSteps;
        std::size_t const episodeStep = clock % EpisodeSteps;
        TeamStep const now = TeamStepOf(episodeStep, episode);
        std::array<float, TeamCapacity> chosen{};
        learner.Act(now.observations.data(), now.available.data(), chosen.data(), false);
        if (inspect && !learner.Recurrent())
        {
            learner.PeekCritic(now.observations.data(), now.available.data(), TeamMembers.data(), values.data(), nullptr);
            inspected += static_cast<double>(values[0]) + static_cast<double>(learner.Means()[0]);
        }
        TeamStep const next = TeamStepOf(episodeStep + 1, episode);
        std::array<double, TeamCapacity> const rewards{rewardOffset + 0.5 + chosen[0], rewardOffset + 0.5 - chosen[1], 0.0};
        bool const last = episodeStep + 1 == EpisodeSteps;
        (void)learner.Observe(next.observations.data(), next.available.data(), rewards.data(),
            last ? runtime::StepEnd::Truncated : runtime::StepEnd::Running);
        ++clock;
    }
    Check(std::isfinite(inspected), "team accessors: the values and means are finite");
}

/** @brief The value and critic input of each member, computed from the models as Observe does. */
struct TeamReference final
{
    std::array<float, TeamCapacity> values{};
    std::vector<float> critics;
    std::vector<float> means;
};

TeamReference ReferenceOf(graph::TeamGraphLearner& learner, TestProject const& project, TeamStep const& step)
{
    graph::TeamGraphModels& models = learner.Models();
    std::size_t const width = project.graphs.teamCritic->width;
    std::size_t const criticSize = project.task.critic->size;
    std::array<float const*, TeamCapacity> rows{};
    std::vector<bool> members(TeamCapacity);
    std::vector<bool> alive(TeamCapacity);
    for (std::size_t agent = 0; agent < TeamCapacity; ++agent)
    {
        members[agent] = TeamMembers[agent] != 0;
        alive[agent] = step.available[agent] != 0;
        rows[agent] = members[agent] ? step.observations.data() + agent * TeamObservationSize : nullptr;
    }
    TeamReference reference;
    reference.means.assign(TeamCapacity * models.OutputSize(), 0.F);
    reference.critics.assign(TeamCapacity * criticSize, 0.F);
    std::vector<float> features(TeamCapacity * width, 0.F);
    models.ActorMeansAndFeatures(rows.data(), TeamCapacity, reference.means.data(),
        models.Actor().Find(project.graphs.teamCritic->features), width, features.data());
    graph::TeamCriticBuilder builder(*project.graphs.teamCritic, *project.task.critic, TeamCapacity);
    builder.Build(features.data(), members, alive, reference.critics.data());
    std::array<float const*, TeamCapacity> criticRows{};
    for (std::size_t agent = 0; agent < TeamCapacity; ++agent)
    {
        criticRows[agent] = members[agent] ? reference.critics.data() + agent * criticSize : nullptr;
    }
    models.CriticValues(criticRows.data(), TeamCapacity, reference.values.data());
    for (std::size_t agent = 0; agent < TeamCapacity; ++agent)
    {
        if (members[agent])
        {
            reference.values[agent] = static_cast<float>(learner.ValueStatistics().Denormalize(reference.values[agent]));
        }
    }
    return reference;
}

/** @brief Means and PeekCritic between Act and Observe leave the training as it was, bit for bit. */
void TeamAccessorsChangeNothing(TestProject const& project, std::filesystem::path const& folder)
{
    graph::TeamGraphLearner plain(project.task, project.graphs, project.settings, RolloutSteps);
    graph::TeamGraphLearner inspected(project.task, project.graphs, project.settings, RolloutSteps);
    TrainTeam(plain, Updates, false);
    TrainTeam(inspected, Updates, true);
    plain.SaveTraining(folder / "plain.ppokit", project.Identity());
    inspected.SaveTraining(folder / "inspected.ppokit", project.Identity());
    Check(plain.LastUpdate().policyLoss == inspected.LastUpdate().policyLoss
            && plain.LastUpdate().valueLoss == inspected.LastUpdate().valueLoss,
        "MAPPO accessors: the update statistics are the same with and without Means and PeekCritic");
    Check(PayloadOf(folder / "plain.ppokit") == PayloadOf(folder / "inspected.ppokit"),
        "MAPPO accessors: the training checkpoint is the same, byte for byte");

    // A peek names its team: it neither needs nor disturbs the learner's episode.
    TeamStep const step = TeamStepOf(1, 0);
    std::array<std::uint8_t, TeamCapacity> const joined{1, 1, 1};
    std::array<float, TeamCapacity> values{};
    bool refused = false;
    try
    {
        inspected.PeekCritic(step.observations.data(), joined.data(), TeamMembers.data(), values.data(), nullptr);
    }
    catch (std::invalid_argument const&)
    {
        refused = true;
    }
    Check(refused, "PeekCritic: an available agent that is not a member is refused");
    inspected.PeekCritic(step.observations.data(), step.available.data(), nullptr, values.data(), nullptr);
    Check(values[2] == 0.F && std::isfinite(values[0]), "PeekCritic: without members, the available agents are the team");
}

/** @brief Two active agents, one lost mid-episode, one slot never filled. */
void AuditTeam(TestProject const& project, std::filesystem::path const& folder, view::Xray const& trace)
{
    schema::Project manifest;
    manifest.root = project.root;
    auto audit = [&](std::filesystem::path const& file) {
        return tools::AuditProjectDecisions(manifest, folder / "policy.ppokit", file);
    };
    auto const result = audit(folder / "episode.xray");
    Check(result.episodes == 1 && result.records == EpisodeSteps + 1, "team audit: complete episode");
    Check(result.criticValuesChecked, "team audit: verify values with the matching training checkpoint");
    Check(result.agentDecisions == std::vector<std::size_t>{EpisodeSteps, DestroyedAt, 0}
            && result.decisions == EpisodeSteps + DestroyedAt, "team audit: count only available slots");

    auto const empty = folder / "empty.xray";
    {
        view::XrayWriter writer(empty, trace.header);
        std::vector<float> const zeros(trace.layout.RecordFloats());
        Check(writer.Write(0, 0, PPOKIT_STEP_TERMINATED, false, zeros.data())
                && writer.Write(0, 1, PPOKIT_STEP_TERMINATED, true, zeros.data()) && writer.Finish(true),
            "team audit: write a structurally complete episode without decisions");
    }
    try
    {
        audit(empty);
        Check(false, "team audit accepted zero available decisions");
    }
    catch (std::runtime_error const& error)
    {
        Check(Contains(error.what(), "no available decisions"), "team audit: diagnose empty population");
    }

    auto reject = [&](std::size_t step, std::size_t field, float value, std::string const& reason) {
        auto records = trace.records;
        records[step].rows[trace.layout.RowFloats() + field] = value;
        auto const file = folder / "altered.xray";
        {
            view::XrayWriter writer(file, trace.header);
            for (auto const& record : records)
                Check(writer.Write(record.episode, record.step, record.end, record.terminal, record.rows.data()),
                    "team audit: write altered record");
            Check(writer.Finish(true), "team audit: publish altered trace");
        }
        try
        {
            audit(file);
            Check(false, "team audit accepted altered " + reason);
        }
        catch (std::runtime_error const& error)
        {
            Check(Contains(error.what(), reason) && Contains(error.what(), "agent 1"),
                "team audit: identify altered " + reason + " on agent 1");
        }
    };
    reject(0, trace.layout.Action(), 7.F, "action");
    reject(0, trace.layout.GaussianMean(), 7.F, "distribution");
    reject(0, view::XrayLayout::Available, 0.5F, "availability");
    reject(DestroyedAt, trace.layout.CriticInput(), 7.F, "critic input");
    for (auto const step : {std::size_t{0}, DestroyedAt, EpisodeSteps})
    {
        float const value = trace.records[step].Row(trace.layout, 1)[trace.layout.Value()];
        reject(step, trace.layout.Value(), std::nextafter(value, 1000.F), "critic value");
    }
}

/** @brief tests/fixtures/team_graph: the team policy, the centralized critic input and its value. */
void ShadowOfATeam(bool normalizedValues)
{
    constexpr double RewardOffset = 5.0;
    std::string const name = normalizedValues ? "team_normalized" : "team";
    std::filesystem::path const folder = Folder(name);
    std::filesystem::path const fixture = PPOKIT_TEAM_GRAPH_PROJECT;
    for (auto const* file : {"task.json", "network.json"})
        std::filesystem::copy_file(fixture / file, folder / file);
    auto training = nlohmann::ordered_json::parse(TextOf(fixture / "training.json"));
    if (normalizedValues)
        training["ppo"]["value_normalization"] = "running";
    WriteText(folder / "training.json", training.dump());
    TestProject project(folder);
    if (!normalizedValues)
    {
        TeamAccessorsChangeNothing(project, folder);
    }
    graph::TeamGraphLearner learner(project.task, project.graphs, project.settings, RolloutSteps);
    TrainTeam(learner, Updates, true, normalizedValues ? RewardOffset : 0.0);
    learner.SaveTraining(folder / "training.ppokit", project.Identity());
    learner.SavePolicy(folder / "policy.ppokit", project.Identity());
    Check(learner.ValueStatistics().Enabled() == normalizedValues,
        name + ": the critic learns normalized targets only when training.json asks");

    auto const library = network::NetworkLibrary::Open(PPOKIT_SHARED_GRAPH_NETWORK, {}, &project.task);
    network::TeamPolicy policy(library, project.root, folder / "policy.ppokit");
    tools::XrayProbe probe(project.Setup(folder / "policy.ppokit", folder / "training.ppokit"));
    view::XrayHeader const& header = probe.Header();
    view::XrayLayout const layout = probe.Layout();
    std::size_t const criticSize = project.task.critic->size;
    Check(header.agentCapacity == TeamCapacity && header.hasValue && header.hasCriticInput && !header.recurrent
            && header.criticGroups.size() == 5 && layout.criticSize == criticSize && header.update == Updates,
        name + ": the header describes the team and its centralized critic input");

    std::filesystem::path const file = folder / "episode.xray";
    view::XrayWriter writer(file, header);
    probe.RecordTo(&writer);
    bool sameAction = true;
    bool sameDistribution = true;
    bool sameValue = true;
    bool sameCritic = true;
    bool absentIsEmpty = true;
    bool returnUnits = true;
    policy.StartEpisode();
    probe.StartEpisode(0);
    for (std::size_t step = 0; step < EpisodeSteps; ++step)
    {
        TeamStep const now = TeamStepOf(step, 2);
        std::array<float, TeamCapacity> actions{};
        policy.Act(now.observations.data(), now.available.data(), actions.data());
        probe.Decide(now.observations.data(), now.available.data(), actions.data());
        TeamReference const reference = ReferenceOf(learner, project, now);
        sameAction = sameAction && SameBits(probe.ShadowActions(), actions.data(), TeamCapacity);
        for (std::size_t agent = 0; agent < TeamCapacity; ++agent)
        {
            float const* const row = probe.Rows() + agent * layout.RowFloats();
            bool const present = now.available[agent] != 0;
            sameDistribution = sameDistribution && row[view::XrayLayout::Available] == (present ? 1.F : 0.F)
                && row[layout.GaussianMean()] == (present ? actions[agent] : 0.F)
                && row[layout.GaussianLogStd()] == (present ? learner.Models().LogStd(0) : 0.F);
            sameValue = sameValue && row[layout.Value()] == reference.values[agent];
            sameCritic = sameCritic
                && SameBits(row + layout.CriticInput(), reference.critics.data() + agent * criticSize, criticSize);
        }
        float const* const absent = probe.Rows() + 2 * layout.RowFloats();
        absentIsEmpty = absentIsEmpty && absent[layout.Value()] == 0.F && absent[layout.CriticInput()] == 0.F
            && absent[layout.Action()] == 0.F;
        // The raw critic output of agent 0, in the critic's scale.
        double const raw = learner.ValueStatistics().Normalize(reference.values[0]);
        returnUnits = returnUnits
            && (std::abs(raw - static_cast<double>(probe.Rows()[layout.Value()])) > 0.5) == normalizedValues;
        TeamStep const next = TeamStepOf(step + 1, 2);
        std::array<double, TeamCapacity> const rewards{1.0, 2.0, 0.0};
        std::array<double, TeamCapacity> const channels{1.0, 2.0, 0.0};
        bool const last = step + 1 == EpisodeSteps;
        probe.Close(rewards.data(), channels.data(), last ? runtime::StepEnd::Truncated : runtime::StepEnd::Running,
            next.observations.data(), next.available.data());
    }
    Check(sameAction && probe.Verified(),
        name + ": the shadow's actions equal those of ppokit_team_policy_act, bit for bit");
    Check(sameDistribution, name + ": each present agent's mean is its action; absent and destroyed agents have none");
    Check(sameValue, name + ": the recorded value of each member equals the centralized critic's own, de-normalized");
    Check(sameCritic, name + ": the recorded critic input is the one the critic reads");
    Check(absentIsEmpty, name + ": the row of an agent that never existed is empty");
    Check(returnUnits, name + ": the value is recorded in the unit of the returns");
    Check(probe.Finish(), name + ": the file is finished");

    view::Xray const xray = view::ReadXray(file);
    AuditTeam(project, folder, xray);
    TeamReference const last = ReferenceOf(learner, project, TeamStepOf(EpisodeSteps, 2));
    float const* const terminal = xray.records[EpisodeSteps].rows.data();
    Check(xray.header.verified && xray.records.size() == EpisodeSteps + 1
            && terminal[layout.Value()] == last.values[0]
            && terminal[layout.RowFloats() + layout.Value()] == last.values[1]
            && xray.records[1].rows[layout.RowFloats() + layout.Reward()] == 2.F
            && xray.records[1].rows[layout.RowFloats() + layout.Channels()] == 2.F,
        name + ": the file holds the team's rewards and the value of the state a truncated episode ended in");
    // After its destruction agent 1 is still a member: no decision, but a value.
    float const* const destroyed = xray.records[DestroyedAt].rows.data() + layout.RowFloats();
    Check(destroyed[view::XrayLayout::Available] == 0.F && destroyed[layout.GaussianMean()] == 0.F
            && destroyed[layout.Value()] != 0.F,
        name + ": a destroyed member keeps a value and has no distribution");

    schema::Project manifest;
    manifest.root = folder;
    auto const checked = [&] {
        return tools::AuditProjectDecisions(manifest, folder / "policy.ppokit", file).criticValuesChecked;
    };
    std::filesystem::rename(folder / "training.ppokit", folder / "saved.ppokit");
    Check(!checked(), name + ": missing checkpoint leaves values unchecked");
    std::error_code error;
    std::filesystem::create_symlink("training.ppokit", folder / "training.ppokit", error);
    if (!error) // Creating symlinks can require additional privileges on Windows.
    {
        Check(!checked(), name + ": an unresolvable checkpoint leaves values unchecked");
        std::filesystem::remove(folder / "training.ppokit");
    }
    TrainTeam(learner, 1, false);
    learner.SaveTraining(folder / "training.ppokit", project.Identity());
    Check(!checked(), name + ": another generation leaves values unchecked");
}

/** @brief Identical actor inputs isolate the per-slot mask and activity rule from the raw logits. */
void AuditMaskedCategoricalTeam()
{
    auto const fixture = std::filesystem::path(PPOKIT_TEAM_GRAPH_PROJECT);
    auto const root = Folder("masked_categorical_team");
    auto task = nlohmann::ordered_json::parse(TextOf(fixture / "task.json"));
    task["observation"]["allowed"] = {{"size", 3}};
    task["observation"]["gate"] = {{"fields", {"enabled"}}};
    task["actions"]["move"] = {{"head", "categorical"}, {"names", {"move"}}, {"categories", 3},
        {"mask", "allowed"}, {"active", {{"move", {{"when", "enabled"}, {"above", 0}}}}}};
    auto graph = nlohmann::ordered_json::parse(TextOf(fixture / "network.json"));
    graph["actor"]["nodes"]["policy"]["type"] = "categorical_head";
    WriteText(root / "task.json", task.dump());
    WriteText(root / "network.json", graph.dump());
    std::filesystem::copy_file(fixture / "training.json", root / "training.json");

    TestProject const project(root);
    graph::TeamGraphLearner learner(project.task, project.graphs, project.settings, RolloutSteps);
    auto const training = root / "training.ppokit";
    auto const policyFile = root / "policy.ppokit";
    learner.SaveTraining(training, project.Identity());
    learner.SavePolicy(policyFile, project.Identity());
    auto const library = network::NetworkLibrary::Open(PPOKIT_SHARED_GRAPH_NETWORK, {}, &project.task);
    network::TeamPolicy policy(library, root, policyFile);
    tools::XrayProbe probe(project.Setup(policyFile, training));
    auto const file = root / "episode.xray";
    view::XrayWriter writer(file, probe.Header());
    probe.RecordTo(&writer);
    policy.StartEpisode();
    probe.StartEpisode(0);
    // Two actor inputs, three mask bits and the activity flag, in task declaration order.
    std::array<float, 6 * TeamCapacity> const observations{
        0.25F, 0.5F, 0, 1, 0, 1,
        0.25F, 0.5F, 0, 0, 1, 1,
        0.25F, 0.5F, 0, 0, 1, 0};
    std::array<std::uint8_t, TeamCapacity> const available{1, 1, 1};
    std::array<float, TeamCapacity> actions{};
    policy.Act(observations.data(), available.data(), actions.data());
    Check(actions == std::array<float, TeamCapacity>{1.F, 2.F, 0.F},
        "categorical team: distinct forced categories and an available slot with an inactive action");
    probe.Decide(observations.data(), available.data(), actions.data());
    std::array<double, TeamCapacity> const rewards{};
    probe.Close(rewards.data(), nullptr, runtime::StepEnd::Terminated, observations.data(), available.data());
    Check(probe.Verified() && probe.Finish(), "categorical team: record decisions verified against the policy DLL");

    schema::Project manifest;
    manifest.root = root;
    auto const audit = tools::AuditProjectDecisions(manifest, policyFile, file);
    Check(audit.criticValuesChecked && audit.decisions == 3 && audit.agentDecisions == std::vector<std::size_t>{1, 1, 1}
            && audit.episodes == 1 && audit.records == 2,
        "categorical team: the audit counts every available slot, including the inactive action");
    auto const trace = view::ReadXray(file);
    auto reject = [&](std::size_t step, std::size_t agent, auto change, std::string const& reason) {
        auto records = trace.records;
        change(records[step].rows.data() + agent * trace.layout.RowFloats());
        auto const altered = root / "altered.xray";
        {
            view::XrayWriter changed(altered, trace.header);
            for (auto const& record : records)
                Check(changed.Write(record.episode, record.step, record.end, record.terminal, record.rows.data()),
                    "categorical team: write altered record");
            Check(changed.Finish(true), "categorical team: publish altered trace");
        }
        try
        {
            (void)tools::AuditProjectDecisions(manifest, policyFile, altered);
            Check(false, "categorical team: accepted " + reason);
        }
        catch (std::runtime_error const& error)
        {
            Check(Contains(error.what(), reason) && Contains(error.what(), "agent " + std::to_string(agent)),
                "categorical team: identify " + reason + " on the altered slot");
        }
    };
    auto const mask = view::XrayLayout::Observation + *project.task.actions.front().maskOffset;
    auto const gate = view::XrayLayout::Observation + project.task.activities.front().feature;
    reject(0, 1, [mask](float* row) { std::swap(row[mask + 1], row[mask + 2]); }, "action");
    reject(0, 2, [gate](float* row) { row[gate] = 1.F; }, "action");
    reject(0, 1, [&](float* row) { row[trace.layout.CategoricalLogit()] += 1.F; }, "distribution");
    reject(1, 2, [&](float* row) { row[trace.layout.Value()] = 1.F; }, "critic value");
}

/** @brief team_line_graph with a gru block in the actor: actions verified, no value (version 1). */
void ShadowOfATeamWithMemory(bool actor)
{
    std::string text = TextOf(std::filesystem::path(PPOKIT_TEAM_LINE_GRAPH_PROJECT) / "network.json");
    std::string const dense = actor ? R"("embed": { "type": "dense", "width": 4, "activation": "tanh" })"
        : R"("trunk": { "type": "mlp", "layers": 1, "width": 16, "activation": "relu" })";
    std::size_t const at = text.find(dense);
    Check(at != std::string::npos, "team with memory: the fixture has the block to replace");
    if (at == std::string::npos)
    {
        return;
    }
    text.replace(at, dense.size(), actor ? R"("embed": { "type": "gru", "width": 4 })"
                                         : R"("trunk": { "type": "lstm", "width": 5 })");
    std::filesystem::path const root = WriteProject(actor ? "team_memory" : "team_critic_memory",
        std::filesystem::path(PPOKIT_TEAM_LINE_GRAPH_PROJECT) / "task.json", text);
    std::filesystem::copy_file(std::filesystem::path(PPOKIT_TEAM_LINE_GRAPH_PROJECT) / "training.json",
        root / "training.json");
    TestProject const project(root);
    graph::TeamGraphLearner learner(project.task, project.graphs, project.settings, RolloutSteps, 1,
        project.sequenceLength);
    TrainTeam(learner, 1, true);
    learner.SaveTraining(root / "training.ppokit", project.Identity());
    learner.SavePolicy(root / "policy.ppokit", project.Identity());

    auto const library = network::NetworkLibrary::Open(PPOKIT_SHARED_GRAPH_NETWORK, {}, &project.task);
    network::TeamPolicy policy(library, root, root / "policy.ppokit");
    tools::XrayProbe probe(project.Setup(root / "policy.ppokit", root / "training.ppokit"));
    view::XrayLayout const layout = probe.Layout();
    Check(probe.Header().recurrent == actor && !probe.Header().hasValue && probe.Header().hasCriticInput == !actor
            && Contains(probe.ValueNote(), "memory"),
        "team with memory: no value and, with actor memory, no critic input");
    bool sameAction = true;
    bool sameMean = true;
    for (std::uint32_t episode = 0; episode < 2; ++episode)
    {
        policy.StartEpisode();
        probe.StartEpisode(episode);
        for (std::size_t step = 0; step < EpisodeSteps; ++step)
        {
            TeamStep const now = TeamStepOf(step, episode);
            std::array<float, TeamCapacity> actions{};
            policy.Act(now.observations.data(), now.available.data(), actions.data());
            probe.Decide(now.observations.data(), now.available.data(), actions.data());
            sameAction = sameAction && SameBits(probe.ShadowActions(), actions.data(), TeamCapacity);
            sameMean = sameMean && probe.Rows()[layout.GaussianMean()] == actions[0]
                && probe.Rows()[layout.Value()] == 0.F;
            std::array<double, TeamCapacity> const rewards{0.0, 0.0, 0.0};
            std::array<double, 2 * TeamCapacity> const channels{};
            bool const last = step + 1 == EpisodeSteps;
            TeamStep const next = TeamStepOf(step + 1, episode);
            probe.Close(rewards.data(), channels.data(), last ? runtime::StepEnd::Truncated : runtime::StepEnd::Running,
                next.observations.data(), next.available.data());
        }
    }
    Check(sameAction && probe.Verified(),
        "team with memory: the shadow's actions equal the DLL's over two episodes, bit for bit");
    Check(sameMean, "team with memory: the distribution is recorded, the value is not");
    bool refused = false;
    try
    {
        std::array<float, TeamCapacity> values{};
        TeamStep const step = TeamStepOf(0, 0);
        learner.PeekCritic(step.observations.data(), step.available.data(), nullptr, values.data(), nullptr);
    }
    catch (std::logic_error const&)
    {
        refused = true;
    }
    Check(refused == actor, "PeekCritic preserves the legacy refusal for actor memory alone");
}

} // namespace

int main()
{
    try
    {
        // games/pong/network.json names the Visualiseur of its observers: found in the build.
        component::SetKnownModules({PPOKIT_PONG_VISUALISER});
        BackendsWithAShadow();
        ShadowOfAGaussianPolicy();
        ValueNeedsAMatchingTrainingArtifact();
        NormalizedCriticIsRecordedInReturnUnits();
        ShadowOfAPolicyThatSelectsColumnsOfASet();
        ShadowOfACategoricalPolicy();
        ControlledPaddleShift();
        ShiftedLimitOfADynamicRange();
        ShadowOfAPolicyWithMemory(false);
        ShadowOfAPolicyWithMemory(true);
        ShadowOfATeam(false);
        ShadowOfATeam(true);
        AuditMaskedCategoricalTeam();
        ShadowOfATeamWithMemory(true);
        ShadowOfATeamWithMemory(false);
    }
    catch (std::exception const& failure)
    {
        std::cerr << "FAILED: unexpected exception: " << failure.what() << '\n';
        ++failures;
    }
    std::filesystem::remove_all(std::filesystem::temp_directory_path() / "ppokit_xray_probe_tests");
    if (failures != 0)
    {
        std::cerr << failures << " check(s) failed\n";
        return EXIT_FAILURE;
    }
    std::cout << "PPOKit X-ray probe tests passed\n";
    return EXIT_SUCCESS;
}
