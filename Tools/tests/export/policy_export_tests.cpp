// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file tests/policy_export_tests.cpp
 * @brief Proof of `ppokit-run export` (ppokit/tools/policy_export.hpp): the generated C99
 *        header, compiled by the system C compiler, plays the actions of the network library.
 * @details For each policy (the scaffold reach project: Gaussian; games/pong: categorical;
 * the switch task with a gru block: memory, Gaussian and Bernoulli; a task written here that
 * uses every other vector block, a fixed and a running normalization, an action mask and an
 * activity rule; a task of lines and grids for conv1d, conv2d and pool2d with every padding; a
 * task of sets for every set block (entity_encoder, concat_sets, set_attention, masked_attention
 * with keys and with mask_fill, masked_pool); the team of tests/fixtures/team_graph and the
 * BluePatrol attention actor of tests/fixtures/blue_attention: the actor one agent runs) the test
 * trains a few updates, exports the header, compiles it with
 * `cc -std=c99 -pedantic -Wall -Wextra -Werror` together with a second file that includes the
 * declarations alone, runs it on a few hundred observations of a seeded stream cut into
 * episodes, and compares its actions bit for bit with those of ppokit_policy_act
 * (ppokit_team_policy_act for the team) in deterministic play. Without a C compiler the
 * comparison is skipped with a message and the generation alone is checked.
 */
#include "ppokit/tools/policy_export.hpp"

#include "ppokit/artifacts/sha256.hpp"
#include "ppokit/graph/graph_learner.hpp"
#include "ppokit/graph/team_graph_learner.hpp"
#include "ppokit/heads/action_distribution.hpp"
#include "ppokit/network/network_library.hpp"
#include "ppokit/runtime/rollout.hpp"
#include "ppokit/component/native_module.hpp"
#include "ppokit/schema/block_graph_schema.hpp"
#include "ppokit/schema/task_schema.hpp"
#include "ppokit/schema/train_schema.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace ppokit;
namespace fs = std::filesystem;

/** @brief Sizes of the trainings: small rollouts, a few updates (enough for running statistics). */
constexpr std::size_t RolloutSteps = 32;
constexpr std::size_t Minibatch = 16;
constexpr std::size_t Epochs = 2;
constexpr std::uint64_t Updates = 3;
/** @brief Steps of an episode of the compared stream: the memory is reset between two episodes. */
constexpr std::size_t EpisodeSteps = 7;
/** @brief Observations compared for each policy. */
constexpr std::size_t ComparedSteps = 301;
/** @brief Seeds of the observation streams: one for the training, one for the comparison. */
constexpr std::uint32_t TrainingStreamSeed = 20240607;
constexpr std::uint32_t ComparedStreamSeed = 977;
/** @brief Observations are drawn uniformly in +/- this bound. */
constexpr float ObservationBound = 2.F;
constexpr std::size_t TeamCapacity = 3;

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

std::string TextOf(fs::path const& path)
{
    std::ifstream in(path, std::ios::binary);
    return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

void WriteText(fs::path const& path, std::string const& text)
{
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out << text;
}

fs::path Folder(std::string const& name)
{
    fs::path const folder = fs::temp_directory_path() / "ppokit_policy_export_tests" / name;
    fs::remove_all(folder);
    fs::create_directories(folder);
    return folder;
}

/** @brief Makes the drawn values of one observation valid for a task (category numbers, masks). */
using ObservationShaper = void (*)(float* observation);

void AsDrawn(float* /*observation*/) {}

/** @brief The files of a project folder, with the small training sizes of these tests. */
struct TestProject final
{
    explicit TestProject(fs::path const& folder)
        : root(folder), task(schema::LoadTaskSchema(folder / "task.json")),
          graphs(schema::LoadBlockGraph(folder / "network.json", task))
    {
        if (fs::exists(folder / "training.json"))
        {
            schema::TrainingPlan const plan = schema::LoadTrainingPlan(folder / "training.json");
            settings = plan.ppo.Settings();
            sequenceLength = plan.ppo.SequenceLength();
        }
        settings.minibatch = Minibatch;
        settings.epochs = Epochs;
    }

    tools::PolicyExportSetup Setup(fs::path const& policy, std::string const& prefix) const
    {
        tools::PolicyExportSetup setup;
        setup.task = &task;
        setup.graphs = &graphs;
        setup.settings = settings;
        setup.sequenceLength = sequenceLength;
        setup.policyFile = policy;
        setup.prefix = prefix;
        return setup;
    }

    artifacts::ArtifactIdentity Identity() const { return schema::ArtifactIdentityOf(task, graphs); }

    fs::path root;
    schema::TaskSchema task;
    schema::BlockGraphSchema graphs;
    core::PpoSettings settings;
    std::size_t sequenceLength = tools::PolicyExportSetup::DefaultSequenceLength;
};

/** @brief A project folder written for a test: a task and the text of its networks. */
fs::path WriteProject(std::string const& name, std::string const& taskText, std::string const& networkText)
{
    fs::path const folder = Folder(name);
    WriteText(folder / "task.json", taskText);
    WriteText(folder / "network.json", networkText);
    return folder;
}

/** @brief A seeded stream of observations, the same on every platform. */
class ObservationStream final
{
public:
    ObservationStream(std::uint32_t seed, std::size_t size, ObservationShaper shape)
        : engine_(seed), observation_(size), shape_(shape)
    {
    }

    std::vector<float> const& Next()
    {
        for (float& value : observation_)
        {
            value = (2.F * heads::UnitUniform<float>(engine_) - 1.F) * ObservationBound;
        }
        shape_(observation_.data());
        return observation_;
    }

private:
    std::mt19937 engine_;
    std::vector<float> observation_;
    ObservationShaper shape_;
};

/** @brief Trains a single-agent learner on the scripted stream and saves its policy file. */
fs::path TrainSingle(TestProject const& project, fs::path const& folder, ObservationShaper shape)
{
    graph::GraphLearnerCore learner(schema::BuildGraph(project.graphs.actor), schema::BuildGraph(project.graphs.critic),
        schema::MakePolicyLayout(project.graphs, project.task), project.settings, project.task.observation.size,
        project.task.actionSize);
    learner.SetSequenceLength(project.sequenceLength);
    learner.ReserveRollout(RolloutSteps);
    std::size_t const observationSize = project.task.observation.size;
    runtime::DynamicRolloutBuffer buffer(RolloutSteps, observationSize, project.task.actionSize, 1);
    runtime::DynamicTransition row;
    row.action.resize(project.task.actionSize);
    ObservationStream stream(TrainingStreamSeed, observationSize, shape);
    std::vector<float> next = stream.Next();
    for (std::size_t step = 0; learner.Updates() < Updates; ++step)
    {
        row.observation = next;
        next = stream.Next();
        learner.Decide(row.observation.data(), row.action.data(), row.logProbability, row.value);
        row.reward = 0.25 * row.observation[0] - 0.1 * row.action[0];
        row.nextValue = learner.Value(next.data());
        row.end = step % EpisodeSteps == EpisodeSteps - 1 ? runtime::StepEnd::Truncated : runtime::StepEnd::Running;
        buffer.Append(row, 0);
        if (learner.Recurrent())
        {
            learner.RecordStep(buffer.Size() - 1, 0, row.end);
        }
        if (buffer.Full())
        {
            (void)learner.Update(buffer);
        }
    }
    fs::path const policy = folder / "policy.ppokit";
    learner.SavePolicy(policy, project.Identity());
    return policy;
}

/** @brief True when the build found a C compiler that runs. */
bool CompilerAvailable()
{
    std::string const compiler = PPOKIT_C_COMPILER;
    if (compiler.empty())
    {
        return false;
    }
    std::string const command = "\"" + compiler + "\" --version > \"" + (Folder("compiler") / "version.txt").string()
        + "\" 2>&1";
    return std::system(command.c_str()) == 0;
}

char UpperLetter(char letter) noexcept
{
    return letter >= 'a' && letter <= 'z' ? static_cast<char>(letter - 'a' + 'A') : letter;
}

std::string UpperCase(std::string text)
{
    std::transform(text.begin(), text.end(), text.begin(), UpperLetter);
    return text;
}

/** @brief The program that plays a file of observations with the header, one episode every `argv[3]` steps. */
std::string DriverSource(std::string const& prefix)
{
    std::string const upper = UpperCase(prefix);
    return "#define " + upper + "_IMPLEMENTATION\n#include \"policy.h\"\n#include \"policy.h\"\n"
        "#include <stdio.h>\n#include <stdlib.h>\n\nint declared_sizes(void);\n\n"
        "int main(int argc, char** argv)\n{\n"
        "    " + prefix + "_state state;\n"
        "    float observation[" + upper + "_OBSERVATION_SIZE];\n"
        "    float action[" + upper + "_ACTION_SIZE];\n"
        "    FILE* in;\n    FILE* out;\n    long episode, step = 0;\n"
        "    if (argc != 4 || declared_sizes() != " + upper + "_OBSERVATION_SIZE + " + upper + "_ACTION_SIZE) return 2;\n"
        "    in = fopen(argv[1], \"rb\");\n    out = fopen(argv[2], \"wb\");\n    episode = atol(argv[3]);\n"
        "    if (in == 0 || out == 0 || episode <= 0) return 3;\n"
        "    while (fread(observation, sizeof(float), " + upper + "_OBSERVATION_SIZE, in) == " + upper
        + "_OBSERVATION_SIZE) {\n"
        "        if (step % episode == 0) " + prefix + "_reset(&state);\n"
        "        " + prefix + "_act(&state, observation, action);\n"
        "        if (fwrite(action, sizeof(float), " + upper + "_ACTION_SIZE, out) != " + upper + "_ACTION_SIZE) return 4;\n"
        "        ++step;\n    }\n"
        "    fclose(in);\n    return fclose(out) == 0 ? 0 : 5;\n}\n";
}

/** @brief A second source file that includes the declarations alone, as the rest of a game does. */
std::string DeclarationsSource(std::string const& prefix)
{
    std::string const upper = UpperCase(prefix);
    return "#include \"policy.h\"\n\nint declared_sizes(void);\n\nint declared_sizes(void)\n{\n"
        "    return " + upper + "_OBSERVATION_SIZE + " + upper + "_ACTION_SIZE + 0 * (int)sizeof(" + prefix
        + "_state) + 0 * " + upper + "_MEMORY_SIZE;\n}\n";
}

void WriteFloats(fs::path const& path, std::vector<float> const& values)
{
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<char const*>(values.data()), static_cast<std::streamsize>(values.size() * sizeof(float)));
}

std::vector<float> ReadFloats(fs::path const& path)
{
    std::string const bytes = TextOf(path);
    std::vector<float> values(bytes.size() / sizeof(float));
    std::memcpy(values.data(), bytes.data(), values.size() * sizeof(float));
    return values;
}

/**
 * @brief Compiles the header in `folder` with the strict flags and plays `observations`.
 * @return The actions of the compiled header; empty when it did not compile or run (failures counted).
 */
std::vector<float> PlayCompiled(std::string const& name, fs::path const& folder, std::string const& prefix,
    std::vector<float> const& observations, std::size_t episodeSteps)
{
    WriteText(folder / "driver.c", DriverSource(prefix));
    WriteText(folder / "declarations.c", DeclarationsSource(prefix));
    WriteFloats(folder / "observations.bin", observations);
    fs::path const program = folder / "driver_program";
    std::string const compile = std::string("\"") + PPOKIT_C_COMPILER + "\" -std=c99 -pedantic -Wall -Wextra -Werror -O2 -o \""
        + program.string() + "\" \"" + (folder / "driver.c").string() + "\" \"" + (folder / "declarations.c").string()
        + "\" -lm > \"" + (folder / "compile.log").string() + "\" 2>&1";
    bool const compiled = std::system(compile.c_str()) == 0;
    Check(compiled, name + ": the header compiles as C99 with -pedantic -Wall -Wextra -Werror: "
            + TextOf(folder / "compile.log"));
    if (!compiled)
    {
        return {};
    }
    std::string const run = "\"" + program.string() + "\" \"" + (folder / "observations.bin").string() + "\" \""
        + (folder / "actions.bin").string() + "\" " + std::to_string(episodeSteps);
    bool const ran = std::system(run.c_str()) == 0;
    Check(ran, name + ": the compiled header plays the observations");
    return ran ? ReadFloats(folder / "actions.bin") : std::vector<float>{};
}

/** @brief The stream of the comparison, one observation after the other. */
std::vector<float> ComparedObservations(std::size_t size, ObservationShaper shape, std::size_t count)
{
    ObservationStream stream(ComparedStreamSeed, size, shape);
    std::vector<float> observations;
    for (std::size_t step = 0; step < count; ++step)
    {
        std::vector<float> const& observation = stream.Next();
        observations.insert(observations.end(), observation.begin(), observation.end());
    }
    return observations;
}

/** @brief The deterministic actions of ppokit_policy_act on the stream, an episode every EpisodeSteps steps. */
std::vector<float> PlayLibrary(TestProject const& project, fs::path const& policyFile,
    std::vector<float> const& observations)
{
    auto const library = network::NetworkLibrary::Open(PPOKIT_SHARED_GRAPH_NETWORK, {}, &project.task);
    network::Policy policy(library, project.root, policyFile);
    std::size_t const observationSize = project.task.observation.size;
    std::size_t const actionSize = project.task.actionSize;
    std::size_t const steps = observations.size() / observationSize;
    std::vector<float> actions(steps * actionSize);
    for (std::size_t step = 0; step < steps; ++step)
    {
        if (step % EpisodeSteps == 0)
        {
            policy.StartEpisode();
        }
        policy.Act(observations.data() + step * observationSize, actions.data() + step * actionSize, true);
    }
    return actions;
}

bool SameBits(std::vector<float> const& left, std::vector<float> const& right)
{
    return left.size() == right.size() && !left.empty()
        && std::memcmp(left.data(), right.data(), left.size() * sizeof(float)) == 0;
}

/** @brief Number of actions that are not all the same value: a policy that ignores its input proves nothing. */
bool Varies(std::vector<float> const& actions, std::size_t actionSize)
{
    for (std::size_t index = actionSize; index < actions.size(); ++index)
    {
        if (actions[index] != actions[index % actionSize])
        {
            return true;
        }
    }
    return false;
}

/**
 * @brief Trains, exports, compiles and compares one single-agent policy.
 * @return The text of the generated header.
 */
std::string ProveSingle(std::string const& name, fs::path const& projectFolder, std::string const& prefix,
    ObservationShaper shape, bool compiler)
{
    TestProject const project(projectFolder);
    fs::path const folder = Folder(name);
    fs::path const policyFile = TrainSingle(project, folder, shape);
    std::string const header = tools::ExportPolicyHeader(project.Setup(policyFile, prefix));
    WriteText(folder / "policy.h", header);
    Check(header == tools::ExportPolicyHeader(project.Setup(policyFile, prefix)),
        name + ": the same policy gives the same header, byte for byte");
    Check(Contains(header, "_OBSERVATION_SIZE " + std::to_string(project.task.observation.size) + "\n")
            && Contains(header, "_ACTION_SIZE " + std::to_string(project.task.actionSize) + "\n")
            && Contains(header, "update " + std::to_string(Updates)) && Contains(header, "task '" + project.task.name + "'")
            && Contains(header, artifacts::Sha256OfFile(policyFile)),
        name + ": the header gives the sizes and the identity of the model");
    std::vector<float> const observations = ComparedObservations(project.task.observation.size, shape, ComparedSteps);
    std::vector<float> const expected = PlayLibrary(project, policyFile, observations);
    Check(Varies(expected, project.task.actionSize), name + ": the actions of the library depend on the observation");
    if (compiler)
    {
        std::vector<float> const played = PlayCompiled(name, folder, prefix, observations, EpisodeSteps);
        Check(SameBits(played, expected), name + ": the compiled header plays the actions of ppokit_policy_act, bit for bit, on "
                + std::to_string(ComparedSteps) + " observations");
    }
    return header;
}

void GaussianPolicyOfReach(bool compiler)
{
    std::string const header = ProveSingle("reach", PPOKIT_REACH_DIR, "reach", AsDrawn, compiler);
    Check(Contains(header, "[0] target.dx") && Contains(header, "[1] target.dy") && Contains(header, "[0] move.vx")
            && Contains(header, "REACH_MEMORY_SIZE 0") && Contains(header, "void reach_act(reach_state* state")
            && Contains(header, "#ifdef REACH_IMPLEMENTATION") && Contains(header, "Observation normalization: none"),
        "reach: the header names the observation features and the actions of task.json");
    Check(!Contains(header, "malloc") && !Contains(header, "#include <stdlib.h>"), "reach: the header allocates nothing");
}

void CategoricalPolicyOfPong(bool compiler)
{
    std::string const header = ProveSingle("pong", PPOKIT_PONG_DIR, "pong", AsDrawn, compiler);
    Check(Contains(header, "[0] move.move  (a category number: 0 to 2") && Contains(header, "pong_priv_mode("),
        "pong: the action is the number of the most likely category");
}

constexpr char SwitchTask[] = R"({
  "schema": "ppokit.task/1", "name": "switch", "namespace": "ppokit::tests::switch_task",
  "observation": { "state": { "fields": ["signal", "target"] } },
  "actions": { "move": { "head": "gaussian", "names": ["position"], "bounds": [-1, 1], "map": "clip" },
               "press": { "head": "bernoulli", "names": ["press"] } },
  "rewards": { "Tracking": { "label": "Distance to the target" }, "Switch": { "label": "Correct switch decision" } }
})";

constexpr char GruNetworks[] = R"({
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
    "nodes": { "state": { "type": "input", "from": "observation.state" },
               "middle": { "type": "dense", "width": 5, "activation": "tanh" }, "value": { "type": "value" } },
    "edges": [ ["state", "middle"], ["middle", "value"] ]
  }
})";

void RecurrentPolicyWithAGru(bool compiler)
{
    fs::path const project = WriteProject("gru_project", SwitchTask, GruNetworks);
    std::string const header = ProveSingle("gru", project, "memory_agent", AsDrawn, compiler);
    Check(Contains(header, "MEMORY_AGENT_MEMORY_SIZE 6") && Contains(header, "float memory[6];")
            && Contains(header, "memory_agent_priv_gru(") && Contains(header, "a decision: 0 or 1"),
        "gru: the state holds the memory of the gru block, cleared by reset");
}

/**
 * @brief A task for every other exported block: a running and a fixed normalization, category
 *        numbers for an embedding, an action mask and an activity rule.
 */
constexpr char BlocksTask[] = R"({
  "schema": "ppokit.task/1", "name": "blocks", "namespace": "ppokit::tests::export_blocks",
  "observation": {
    "state":   { "fields": ["position", "speed", "heading", "fuel"], "normalize": "running" },
    "trim":    { "fields": ["pitch", "roll"],
                 "normalize": { "mode": "fixed", "center": [0.5, -0.25], "scale": [2, 0.5], "clip": 1.5 } },
    "kind":    { "fields": ["kind", "phase"] },
    "allowed": { "fields": ["low", "middle", "high"] }
  },
  "actions": {
    "move":  { "head": "gaussian", "names": ["throttle", "brake"], "bounds": [-1, 1], "map": "clip",
               "active": { "brake": { "when": "fuel", "above": 0.25 } } },
    "press": { "head": "bernoulli", "names": ["press"] },
    "gear":  { "head": "categorical", "names": ["gear"], "categories": 3, "mask": "allowed" }
  },
  "rewards": { "Goal": { "label": "Goal reached" } }
})";

constexpr char BlocksNetworks[] = R"({
  "schema": "ppokit.graph/2",
  "actor": {
    "nodes": {
      "state":    { "type": "input", "from": "observation.state" },
      "trim":     { "type": "input", "from": "observation.trim" },
      "kind":     { "type": "input", "from": "observation.kind" },
      "embedded": { "type": "embedding", "categories": 4, "width": 3 },
      "picked":   { "type": "select", "indices": [3, 0] },
      "joined":   { "type": "concat" },
      "first":    { "type": "dense", "width": 12, "activation": "gelu" },
      "second":   { "type": "dense", "width": 12, "activation": "elu" },
      "third":    { "type": "dense", "width": 12, "activation": "leaky_relu" },
      "fourth":   { "type": "dense", "width": 12, "activation": "sigmoid" },
      "fifth":    { "type": "dense", "width": 12, "activation": "relu" },
      "sixth":    { "type": "dense", "width": 12, "activation": "identity" },
      "summed":   { "type": "add" },
      "normed":   { "type": "layer_norm" },
      "memory":   { "type": "lstm", "width": 7 },
      "recall":   { "type": "gru", "width": 5 },
      "trunk":    { "type": "mlp", "layers": 2, "width": 10, "activation": "tanh" },
      "move":     { "type": "gaussian_head" },
      "press":    { "type": "bernoulli_head" },
      "gear":     { "type": "categorical_head" }
    },
    "edges": [ ["kind", "embedded"], ["state", "picked"], ["state", "joined.in1"], ["trim", "joined.in2"],
               ["embedded", "joined.in3"], ["picked", "joined.in4"], ["joined", "first"], ["first", "second"],
               ["second", "third"], ["third", "fourth"], ["fourth", "fifth"], ["fifth", "sixth"],
               ["first", "summed.in1"], ["sixth", "summed.in2"], ["third", "summed.in3"], ["summed", "normed"],
               ["normed", "memory"], ["memory", "recall"], ["recall", "trunk"], ["trunk", "move"],
               ["trunk", "press"], ["trunk", "gear"] ]
  },
  "critic": {
    "nodes": { "state": { "type": "input", "from": "observation.state" }, "value": { "type": "value" } },
    "edges": [ ["state", "value"] ]
  }
})";

/** @brief Places of the values of BlocksTask that must be category numbers or flags. */
constexpr std::size_t BlocksKind = 6;
constexpr std::size_t BlocksAllowed = 8;
constexpr std::size_t BlocksCategories = 4;
constexpr std::size_t BlocksGears = 3;

/** @brief Category numbers 0..3 from the drawn values, and a mask that always allows one gear. */
void ShapeBlocks(float* observation)
{
    for (std::size_t feature = 0; feature < 2; ++feature)
    {
        float const drawn = (observation[BlocksKind + feature] + ObservationBound) / (2.F * ObservationBound);
        observation[BlocksKind + feature] =
            std::min(static_cast<float>(BlocksCategories - 1), std::floor(drawn * static_cast<float>(BlocksCategories)));
    }
    bool allowed = false;
    for (std::size_t gear = 0; gear < BlocksGears; ++gear)
    {
        observation[BlocksAllowed + gear] = observation[BlocksAllowed + gear] > 0.F ? 1.F : 0.F;
        allowed = allowed || observation[BlocksAllowed + gear] > 0.5F;
    }
    if (!allowed)
    {
        observation[BlocksAllowed + BlocksGears - 1] = 1.F;
    }
}

void EveryExportedBlock(bool compiler)
{
    fs::path const project = WriteProject("blocks_project", BlocksTask, BlocksNetworks);
    std::string const header = ProveSingle("blocks", project, "blocks", ShapeBlocks, compiler);
    Check(Contains(header, "BLOCKS_MEMORY_SIZE 19") && Contains(header, "blocks_priv_lstm(")
            && Contains(header, "blocks_priv_embedding(") && Contains(header, "blocks_priv_layer_norm(")
            && Contains(header, "blocks_priv_normalize(observation, input)")
            && Contains(header, "Observation normalization: baked in")
            && Contains(header, "allowed where observation[8 + category] > 0.5")
            && Contains(header, "0 unless (double)observation[3] > 0.25"),
        "blocks: the normalization, the mask, the activity rule and the memory of lstm and gru are in the header");
}

/** @brief Lines and grids: a lidar of 2 channels x 12 ranges, an image of 2 channels x 4 rows x 5 columns. */
constexpr char GridsTask[] = R"({
  "schema": "ppokit.task/1", "name": "grids", "namespace": "ppokit::tests::export_grids",
  "observation": { "scan": { "size": 24 }, "image": { "size": 40 } },
  "actions": { "move": { "head": "gaussian", "names": ["turn", "speed"], "bounds": [-1, 1], "map": "clip" } },
  "rewards": { "Goal": { "label": "Goal reached" } }
})";

/** @brief conv1d with each padding and a stride, conv2d with each padding and a stride, pool2d max and mean. */
constexpr char GridsNetworks[] = R"({
  "schema": "ppokit.graph/2",
  "actor": {
    "nodes": {
      "scan":    { "type": "input", "from": "observation.scan" },
      "image":   { "type": "input", "from": "observation.image" },
      "ring":    { "type": "conv1d", "channels": 2, "filters": 3, "kernel": 3, "padding": "circular", "activation": "relu" },
      "coarse":  { "type": "conv1d", "channels": 3, "filters": 2, "kernel": 3, "stride": 2, "padding": "zero" },
      "plain":   { "type": "conv1d", "channels": 2, "filters": 2, "kernel": 4, "activation": "gelu" },
      "grid":    { "type": "conv2d", "channels": 2, "height": 4, "width": 5, "filters": 3, "kernel": 3,
                   "padding": "circular_width", "activation": "elu" },
      "deeper":  { "type": "conv2d", "channels": 3, "height": 4, "width": 5, "filters": 2, "kernel": 2, "stride": 2,
                   "padding": "zero", "activation": "leaky_relu" },
      "valid":   { "type": "conv2d", "channels": 2, "height": 4, "width": 5, "filters": 2, "kernel": 2,
                   "activation": "sigmoid" },
      "maxed":   { "type": "pool2d", "mode": "max", "channels": 3, "height": 4, "width": 5, "kernel": 2 },
      "averaged": { "type": "pool2d", "mode": "mean", "channels": 2, "height": 4, "width": 5, "kernel": 3, "stride": 1 },
      "joined":  { "type": "concat" },
      "trunk":   { "type": "mlp", "layers": 1, "width": 12, "activation": "tanh" },
      "move":    { "type": "gaussian_head" }
    },
    "edges": [ ["scan", "ring"], ["ring", "coarse"], ["scan", "plain"], ["image", "grid"], ["grid", "deeper"],
               ["grid", "maxed"], ["image", "valid"], ["image", "averaged"], ["coarse", "joined.in1"],
               ["plain", "joined.in2"], ["deeper", "joined.in3"], ["maxed", "joined.in4"], ["valid", "joined.in5"],
               ["averaged", "joined.in6"], ["joined", "trunk"], ["trunk", "move"] ]
  },
  "critic": {
    "nodes": { "scan": { "type": "input", "from": "observation.scan" }, "value": { "type": "value" } },
    "edges": [ ["scan", "value"] ]
  }
})";

void ConvolutionsAndPooling(bool compiler)
{
    fs::path const project = WriteProject("grids_project", GridsTask, GridsNetworks);
    std::string const header = ProveSingle("grids", project, "grids", AsDrawn, compiler);
    Check(Contains(header, "grids_priv_convolve(") && Contains(header, "grids_priv_pad(")
            && Contains(header, "grids_priv_pool2d("),
        "grids: conv1d, conv2d and pool2d are written");
}

/** @brief Sets of tracks, of mates and of one objective, each entity flagged present by its last feature. */
constexpr char SetsTask[] = R"({
  "schema": "ppokit.task/1", "name": "sets", "namespace": "ppokit::tests::export_sets",
  "observation": {
    "own": { "fields": ["north", "east", "heading", "speed"] },
    "tracks": { "set": { "capacity": 5, "features": 4, "mask": "last" } },
    "mates": { "set": { "capacity": 3, "features": 4, "mask": "last" } },
    "objective": { "set": { "capacity": 1, "features": 4, "mask": "last" } }
  },
  "actions": { "move": { "head": "gaussian", "names": ["turn", "speed"], "bounds": [-1, 1], "map": "clip" },
               "fire": { "head": "bernoulli", "names": ["fire"] } },
  "rewards": { "Goal": { "label": "Goal reached" } }
})";

/** @brief Every set block: encoders (one encoding absent entities), concat_sets, set_attention, attentions, pools. */
constexpr char SetsNetworks[] = R"({
  "schema": "ppokit.graph/2",
  "actor": {
    "nodes": {
      "own":        { "type": "input", "from": "observation.own" },
      "tracks":     { "type": "input", "from": "observation.tracks" },
      "mates":      { "type": "input", "from": "observation.mates" },
      "objective":  { "type": "input", "from": "observation.objective" },
      "tracks_in":  { "type": "entity_encoder", "width": 6, "activation": "tanh" },
      "mates_in":   { "type": "entity_encoder", "width": 6, "activation": "relu", "encode_absent": true },
      "goal_in":    { "type": "entity_encoder", "width": 6, "activation": "identity" },
      "all":        { "type": "concat_sets" },
      "among":      { "type": "set_attention", "residual": true },
      "again":      { "type": "set_attention" },
      "keyed":      { "type": "entity_encoder", "width": 6, "activation": "tanh" },
      "query":      { "type": "dense", "width": 6, "activation": "tanh" },
      "attend":     { "type": "masked_attention", "keys": true },
      "filled":     { "type": "masked_attention", "mask_fill": -1e9 },
      "mean":       { "type": "masked_pool", "mode": "mean" },
      "max":        { "type": "masked_pool", "mode": "max" },
      "floor":      { "type": "masked_pool", "mode": "max", "mask_fill": -2 },
      "features":   { "type": "concat" },
      "trunk":      { "type": "mlp", "layers": 1, "width": 16, "activation": "tanh" },
      "move":       { "type": "gaussian_head" },
      "fire":       { "type": "bernoulli_head" }
    },
    "edges": [ ["tracks", "tracks_in"], ["mates", "mates_in"], ["objective", "goal_in"],
               ["tracks_in", "all.in1"], ["mates_in", "all.in2"], ["goal_in", "all.in3"],
               ["all", "among"], ["among", "again"], ["among", "keyed"], ["own", "query"],
               ["query", "attend.query"], ["again", "attend.set"], ["keyed", "attend.keys"],
               ["query", "filled.query"], ["tracks_in", "filled.set"],
               ["again", "mean"], ["mates_in", "max"], ["goal_in", "floor"],
               ["own", "features.in1"], ["attend", "features.in2"], ["filled", "features.in3"],
               ["mean", "features.in4"], ["max", "features.in5"], ["floor", "features.in6"],
               ["features", "trunk"], ["trunk", "move"], ["trunk", "fire"] ]
  },
  "critic": {
    "nodes": { "own": { "type": "input", "from": "observation.own" }, "value": { "type": "value" } },
    "edges": [ ["own", "value"] ]
  }
})";

void SetsAndAttention(bool compiler)
{
    fs::path const project = WriteProject("sets_project", SetsTask, SetsNetworks);
    std::string const header = ProveSingle("sets", project, "sets", AsDrawn, compiler);
    Check(Contains(header, "sets_priv_presence(") && Contains(header, "sets_priv_entity_encoder(")
            && Contains(header, "sets_priv_set_attention(") && Contains(header, "sets_priv_masked_attention(")
            && Contains(header, "sets_priv_masked_pool(") && Contains(header, "(input of a set)"),
        "sets: the presence of the entities and every set block are written");
}

/** @brief The actions of ppokit_team_policy_act for teams whose agents are all present, agent after agent. */
std::vector<float> PlayTeamLibrary(TestProject const& project, fs::path const& policyFile,
    std::vector<float> const& observations)
{
    auto const library = network::NetworkLibrary::Open(PPOKIT_SHARED_GRAPH_NETWORK, {}, &project.task);
    network::TeamPolicy policy(library, project.root, policyFile);
    std::size_t const capacity = project.task.maximumAgents;
    std::size_t const teamObservation = capacity * project.task.observation.size;
    std::size_t const teamAction = capacity * project.task.actionSize;
    std::size_t const steps = observations.size() / teamObservation;
    std::vector<std::uint8_t> const available(capacity, 1);
    std::vector<float> actions(steps * teamAction);
    policy.StartEpisode();
    for (std::size_t step = 0; step < steps; ++step)
    {
        policy.Act(observations.data() + step * teamObservation, available.data(), actions.data() + step * teamAction);
    }
    return actions;
}

/**
 * @brief Exports the actor of a team (MAPPO) as initialized, and compares the header, which
 *        plays the row of one agent, with ppokit_team_policy_act on every agent of the teams.
 * @return The text of the generated header.
 */
std::string ProveTeam(std::string const& name, TestProject const& project, std::string const& prefix, bool compiler)
{
    fs::path const folder = Folder(name);
    graph::TeamGraphLearner learner(project.task, project.graphs, project.settings, RolloutSteps);
    fs::path const policyFile = folder / "policy.ppokit";
    learner.SavePolicy(policyFile, project.Identity());
    std::string const header = tools::ExportPolicyHeader(project.Setup(policyFile, prefix));
    WriteText(folder / "policy.h", header);
    std::size_t const capacity = project.task.maximumAgents;
    std::size_t const teamSteps = ComparedSteps / capacity;
    std::vector<float> const observations =
        ComparedObservations(project.task.observation.size, AsDrawn, teamSteps * capacity);
    std::vector<float> const expected = PlayTeamLibrary(project, policyFile, observations);
    Check(Varies(expected, project.task.actionSize), name + ": the actions of the library depend on the observation");
    if (compiler)
    {
        // Without memory every row is computed alone: the rows of the teams are played one after the other.
        std::vector<float> const played = PlayCompiled(name, folder, prefix, observations, observations.size());
        Check(SameBits(played, expected),
            name + ": the compiled header plays the actions of ppokit_team_policy_act for each agent, bit for bit");
    }
    return header;
}

/** @brief The actor of a team (MAPPO): the header plays the row of one agent. */
void ActorOfATeam(bool compiler)
{
    TestProject const project(PPOKIT_TEAM_GRAPH_PROJECT);
    std::string const header = ProveTeam("team", project, "team", compiler);
    Check(project.task.maximumAgents == TeamCapacity && Contains(header, "TEAM_OBSERVATION_SIZE 2")
            && !Contains(header, "critic"),
        "team: the header is the actor of one agent; the centralized critic is not exported");
}

/**
 * @brief The BluePatrol attention actor (tests/fixtures/blue_patrol task, blue_attention
 *        networks, with the team critic a team learner needs): sets of red and blue tracks,
 *        entity encoders, attentions and pools, nine agents.
 */
void BluePatrolAttention(bool compiler)
{
    fs::path const folder = Folder("blue_project");
    fs::copy_file(PPOKIT_ATTENTION_TASK, folder / "task.json");
    std::ifstream graphInput(PPOKIT_ATTENTION_GRAPH);
    nlohmann::ordered_json graph = nlohmann::ordered_json::parse(graphInput);
    graph["team_critic"] = {{"features", "features"}, {"pad_features", true}, {"own", "critic.own"},
        {"mean", "critic.team_mean"}, {"max", "critic.team_max"}, {"living_fraction", "critic.living_fraction"},
        {"team_fraction", "critic.team_fraction"}};
    WriteText(folder / "network.json", graph.dump(2));
    TestProject const project(folder);
    std::string const header = ProveTeam("blue_attention", project, "blue", compiler);
    Check(tools::UnsupportedExportBlocks(project.graphs.actor).empty() && Contains(header, "blue_priv_masked_attention(")
            && Contains(header, "blue_priv_masked_pool(") && Contains(header, "blue_priv_entity_encoder("),
        "blue_attention: the BluePatrol attention actor is exported whole");
}

std::string ExportError(tools::PolicyExportSetup const& setup)
{
    try
    {
        (void)tools::ExportPolicyHeader(setup);
    }
    catch (std::exception const& failure)
    {
        return failure.what();
    }
    return "";
}

void UnsupportedBlocksAreRefusedByName()
{
    // A component DLL computes outside PPOKit: its arithmetic cannot be written in C.
    TestProject const reach(PPOKIT_REACH_DIR);
    schema::BlockGraphSchema graphs = reach.graphs;
    schema::BlockSpec component;
    component.name = "probe";
    component.type = schema::BlockType::Component;
    graphs.actor.blocks.insert(graphs.actor.blocks.begin(), component);
    std::vector<std::string> const unsupported = tools::UnsupportedExportBlocks(graphs.actor);
    Check(unsupported == std::vector<std::string>{"'probe' (component DLL)"}, "a component block is not exported");
    tools::PolicyExportSetup setup = reach.Setup("no-such-policy.ppokit", "reach");
    setup.graphs = &graphs;
    std::string const error = ExportError(setup);
    Check(Contains(error, "does not support") && Contains(error, "'probe' (component DLL)")
            && Contains(error, "The C export writes") && Contains(error, "set_attention"),
        "an unsupported block is refused with its name and type before the policy is read: " + error);

    Check(tools::UnsupportedExportBlocks(reach.graphs.actor).empty(), "the reach actor has no unsupported block");
    Check(Contains(ExportError(reach.Setup("no-such-policy.ppokit", "Reach")), "C identifier in lower case")
            && Contains(ExportError(reach.Setup("no-such-policy.ppokit", "2d")), "C identifier")
            && !tools::IsPolicyExportPrefix("") && !tools::IsPolicyExportPrefix("my-agent")
            && tools::IsPolicyExportPrefix("agent_2"),
        "a prefix that is not a lower-case C identifier is refused");
    Check(!ExportError(reach.Setup("no-such-policy.ppokit", "reach")).empty(), "a missing policy file is an error");
    Check(Contains(ExportError(tools::PolicyExportSetup{}), "a task and its networks"),
        "an export without project is refused in words");
}

} // namespace

int main()
{
    try
    {
        // games/pong/network.json names the Visualiseur of its observers: found in the build.
        component::SetKnownModules({PPOKIT_PONG_VISUALISER});
        bool const compiler = CompilerAvailable();
        if (!compiler)
        {
            std::cout << "SKIPPED: no C compiler ('" << PPOKIT_C_COMPILER
                      << "'): the headers are generated but not compiled nor compared.\n";
        }
        GaussianPolicyOfReach(compiler);
        CategoricalPolicyOfPong(compiler);
        RecurrentPolicyWithAGru(compiler);
        EveryExportedBlock(compiler);
        ConvolutionsAndPooling(compiler);
        SetsAndAttention(compiler);
        ActorOfATeam(compiler);
        BluePatrolAttention(compiler);
        UnsupportedBlocksAreRefusedByName();
    }
    catch (std::exception const& failure)
    {
        std::cerr << "FAILED: unexpected exception: " << failure.what() << '\n';
        ++failures;
    }
    if (failures != 0)
    {
        std::cerr << failures << " policy export check(s) failed\n";
        return EXIT_FAILURE;
    }
    std::cout << "Policy export tests passed\n";
    return EXIT_SUCCESS;
}
