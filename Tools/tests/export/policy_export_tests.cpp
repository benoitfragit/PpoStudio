// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Proof of `ppokit-run export` (ppokit/tools/policy_export.hpp): the generated C99
 *        header, compiled by the system C compiler, plays the actions of the network library.
 * @details For each policy (the scaffold reach project: Gaussian; games/pong: categorical;
 * the switch task with a gru block: memory, Gaussian and Bernoulli; a task written here that
 * uses every other vector block, a fixed and a running normalization, an action mask and an
 * activity rule; a task of lines and grids for conv1d, conv2d and pool2d with every padding; a
 * task of sets for every set block (entity_encoder, concat_sets, set_attention, masked_attention
 * with keys and with mask_fill, masked_pool); the team of tests/fixtures/team_graph and the
 * attention actor of tests/fixtures/blue_attention: the actor one agent runs) the test
 * trains a few updates, exports the header, compiles it with
 * `cc -std=c99 -pedantic -Wall -Wextra -Werror` (and the conversion warnings) together with a second file that includes the
 * declarations alone, runs it on a few hundred observations of a seeded stream cut into
 * episodes, and compares its actions bit for bit with those of ppokit_policy_act
 * (ppokit_team_policy_act for the team) in deterministic play, clipped to the bounds of task.json as
 * the environment clips them. The generated self test must pass, find a changed weight, and refuse
 * wrong observations; the MISRA addon of cppcheck must find nothing but the deviations written in the
 * report. Without a C compiler or without cppcheck, that part is skipped with a message.
 */
#include "ppokit/tools/policy_export.hpp"
#include "onnx_codec.hpp"
#include "onnx_exchange.hpp"

#include "ppokit/artifacts/sha256.hpp"
#include "ppokit/graph/graph_learner.hpp"
#include "ppokit/graph/team_graph_learner.hpp"
#include "ppokit/heads/action_distribution.hpp"
#include "ppokit/network/network_library.hpp"
#include "ppokit/runtime/rollout.hpp"
#include "ppokit/component/native_module.hpp"
#include "ppokit/schema/action_commands.hpp"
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
#include <limits>
#include <map>
#include <random>
#include <set>
#include <sstream>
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
        "        if (" + prefix + "_act(&state, observation, action) != " + upper + "_OK) return 6;\n"
        "        if (fwrite(action, sizeof(float), " + upper + "_ACTION_SIZE, out) != " + upper + "_ACTION_SIZE) return 4;\n"
        "        ++step;\n    }\n"
        "    fclose(in);\n    return fclose(out) == 0 ? 0 : 5;\n}\n";
}

/** @brief What a careful embedded project turns on; a warning fails the test. */
constexpr char StrictFlags[] = "-std=c99 -pedantic -Wall -Wextra -Wconversion -Wsign-conversion -Wdouble-promotion "
    "-Wshadow -Wstrict-prototypes -Wmissing-prototypes -Wundef -Wcast-qual -Wswitch-default -Wvla -Werror -O2";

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
    std::string const compile = std::string("\"") + PPOKIT_C_COMPILER + "\" " PPOKIT_C_FLAGS " " + StrictFlags + " -o \""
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

/** @brief Actions of the library as the environment receives them: clipped, or the command of a tanh, as task.json says. */
void ClipAsTheEnvironment(schema::TaskSchema const& task, std::vector<float>& actions)
{
    schema::ActionCommands const commands(task);
    for (std::size_t row = 0; row < actions.size(); row += task.actionSize) commands.Apply(&actions[row]);
    for (schema::ActionGroup const& group : task.actions)
    {
        if (group.head != schema::ActionHead::Gaussian || group.mapping != schema::ActionMapping::Clip)
        {
            continue;
        }
        for (std::size_t row = 0; row < actions.size(); row += task.actionSize)
        {
            for (std::size_t axis = group.offset; axis < group.offset + group.Size(); ++axis)
            {
                actions[row + axis] = std::clamp(actions[row + axis], static_cast<float>(group.lowerBound),
                    static_cast<float>(group.upperBound));
            }
        }
    }
}

/** @brief Compiles and runs a C program of `folder`. @return Whether it compiled and ended with 0. */
bool RunC(fs::path const& folder, std::string const& source, std::string const& flags = {})
{
    fs::path const program = folder / (source + "_program");
    std::string const log = " > \"" + (folder / (source + ".log")).string() + "\" 2>&1";
    std::string const compile = std::string("\"") + PPOKIT_C_COMPILER + "\" " PPOKIT_C_FLAGS " " + StrictFlags + " " + flags + " -o \""
        + program.string() + "\" \"" + (folder / source).string() + "\" -lm" + log;
    return std::system(compile.c_str()) == 0 && std::system(("\"" + program.string() + "\"" + log).c_str()) == 0;
}

/** @brief The rules the MISRA addon of cppcheck reports, each with its first place; "error" for a failed run. */
std::map<std::string, std::string> MisraFindings(fs::path const& folder, std::string const& flags)
{
    fs::path const log = folder / "misra.txt";
    std::string const command = std::string("\"") + PPOKIT_CPPCHECK + "\" --addon=misra --std=c99 --platform=unix32 "
        "--enable=all --inconclusive --suppress=missingIncludeSystem --suppress=checkersReport --suppress=unusedFunction --quiet " + flags
        + " --template=\"finding {id} {file}:{line} {message}\" \"" + (folder / "policy_test.c").string() + "\" > \""
        + log.string() + "\" 2>&1";
    std::map<std::string, std::string> findings;
    if (std::system(command.c_str()) != 0)
    {
        findings["error"] = TextOf(log);
    }
    std::istringstream lines(TextOf(log));
    for (std::string line; std::getline(lines, line);)
    {
        std::istringstream words(line);
        std::string mark, id;
        if (words >> mark >> id && mark == "finding")
        {
            std::string const prefix = "misra-c2012-";
            findings.emplace(id.compare(0, prefix.size(), prefix) == 0 ? id.substr(prefix.size()) : id, line);
        }
        else if (!line.empty())
        {
            findings.emplace("error", line);
        }
    }
    return findings;
}

/** @brief The rules of every accepted deviation some header needed: one nobody needs must leave the list. */
std::set<std::string> usedDeviations;

void FollowsMisra(std::string const& name, fs::path const& folder, std::string const& prefix)
{
    if (std::string(PPOKIT_CPPCHECK).empty())
    {
        return;
    }
    std::set<std::string> accepted;
    for (tools::MisraDeviation const& deviation : tools::PolicyExportDeviations())
    {
        accepted.insert(deviation.rule);
    }
    // As a firmware sees it: the console part of the test is left out, the policy is in the same file.
    std::string const upper = UpperCase(prefix);
    for (auto const& [rule, place] : MisraFindings(folder, "-D" + upper + "_TEST_NO_MAIN -D" + upper + "_IMPLEMENTATION"))
    {
        usedDeviations.insert(rule);
        Check(accepted.count(rule) != 0, name + ": a finding of cppcheck that is not an accepted deviation: " + place);
    }
}

/** @brief The three files of an export, in `folder`: the self test passes, and fails for another policy. */
void ProveCompanions(std::string const& name, fs::path const& folder, std::string const& prefix,
    tools::PolicyExportFiles const& files, bool compiler)
{
    WriteText(folder / "policy.h", files.header);
    WriteText(folder / "policy_test.c", files.test);
    WriteText(folder / "policy_report.md", files.report);
    Check(Contains(files.report, "not certified") && Contains(files.report, "| **Total** |")
            && Contains(files.report, "policy_test.c") && Contains(files.report, "MISRA C:2012"),
        name + ": the report gives the costs and says what it is not");
    Check(Contains(files.test, "_test_actions[16]"), name + ": the self test replays decisions");
    FollowsMisra(name, folder, prefix);
    if (!compiler)
    {
        return;
    }
    Check(RunC(folder, "policy_test.c") && Contains(TextOf(folder / "policy_test.c.log"), "OK: 16 decisions")
            && Contains(TextOf(folder / "policy_test.c.log"), "largest difference 0\n"),
        name + ": the self test passes, bit for bit: " + TextOf(folder / "policy_test.c.log"));
    // The same test beside a header whose last weights, the biases of a head, are others.
    fs::path const other = Folder(name + "_changed");
    std::string header = files.header;
    std::size_t const table = header.rfind("static const float " + prefix + "_priv_w");
    std::size_t const begin = header.find('{', table) + 1;
    std::size_t const end = header.find('}', begin);
    std::size_t const values = 1 + static_cast<std::size_t>(std::count(header.begin() + static_cast<std::ptrdiff_t>(begin),
        header.begin() + static_cast<std::ptrdiff_t>(end), ','));
    // One of the two pushes at least moves the actions, whatever the policy decides.
    bool found = false;
    std::string log;
    for (bool const first : {true, false})
    {
        std::string changed = first ? "50.0f" : "-50.0f";
        for (std::size_t value = 1; value < values; ++value)
        {
            changed += first ? ", -50.0f" : ", 50.0f";
        }
        WriteText(other / "policy.h", header.substr(0, begin) + changed + header.substr(end));
        WriteText(other / "policy_test.c", files.test);
        found = found || !RunC(other, "policy_test.c");
        log = TextOf(other / "policy_test.c.log");
        Check(Contains(log, ": 16 decisions"), name + ": the self test runs with changed weights: " + log);
    }
    Check(found, name + ": the self test finds changed weights: " + log);
}

/** @brief The check itself works: it finds a rule that is broken on purpose. */
void MisraRulesAreChecked()
{
    if (std::string(PPOKIT_CPPCHECK).empty())
    {
        return;
    }
    fs::path const folder = Folder("misra_control");
    WriteText(folder / "policy_test.c", "int broken(int x);\nint broken(int x)\n{\n    if (x > 0) return 1;\n    return 0;\n}\n");
    Check(MisraFindings(folder, "").count("15.5") != 0, "cppcheck reports a rule broken on purpose");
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

// The exact same observations and native decisions also serve as the independent
// ONNX Runtime oracle (onnx_parity.py). Normal CTest needs no ONNX installation.
void ProveOnnx(std::string const& name, TestProject const& project, fs::path const& policy,
    std::vector<float> const& observations, std::vector<float> const& expected)
{
    auto const folder = policy.parent_path();
    auto const setup = project.Setup(policy, "policy");
    auto const model = folder / "actor.onnx";
    auto const restored = folder / "restored.ppokit";
    tools::onnx::Export(setup, model);
    tools::onnx::Import(setup, model, restored);
    Check(TextOf(policy) == TextOf(restored), name + ": ONNX restores the exact original bytes");
    WriteFloats(folder / "onnx_input.bin", observations);
    WriteFloats(folder / "onnx_action.bin", expected);
    WriteText(folder / "reset.txt", std::to_string(EpisodeSteps));

    if (name == "team")
    {
        // Frozen 2.9.0 export of tests/fixtures/team_graph, seed 3, update zero.
        auto const fixture = fs::path(PPOKIT_TEAM_GRAPH_PROJECT) / "actor-2.9.0.onnx";
        Check(artifacts::Sha256OfFile(fixture) == "3851f99800ce32a4d2104a9a5ef7ac3ff15598f062cbe8062d4a36b655b72b85",
            "preserve the original 2.9.0 ONNX fixture across generator changes");
        auto const original = folder / "original.ppokit";
        tools::onnx::Import(setup, fixture, original);
        Check(artifacts::Sha256OfFile(original) == "c2f5fdaf1b9ac3453ae6b54e6c6688fbc6eaad5f2340b06dd2922fb6d5d50af9",
            "the frozen 2.9.0 MAPPO export still restores its original policy");
    }
    if (name == "pong")
    {
        auto const bytes = TextOf(model);
        Check(Contains(bytes, R"(["ball.ball_x","ball.ball_y","ball.ball_vx","ball.ball_vy","paddle.paddle_x"])")
                && Contains(bytes, R"("name":"move.move")") && Contains(bytes, R"("range":[0,2])"),
            "ONNX describes every input and the action range in task order");
    }
    if (name != "reach") return;
    auto task = project.task;
    task.actions.front().upperBound = 0.2;
    auto const descriptions = nlohmann::json::parse(tools::onnx::ActionMetadata(task));
    Check(descriptions.at(0).at("range").at(1).get<double>() == static_cast<double>(0.2F),
        "ONNX action bounds describe the actual float32 commands");
    auto const changedModel = folder / "changed.onnx";
    bool changedRefused = false;
    try { tools::onnx::Export(setup, changedModel, std::string(64, '0')); }
    catch (tools::PolicyExportError const&) { changedRefused = true; }
    Check(changedRefused && !fs::exists(changedModel), "a new publication cannot replace the selected bytes");
    auto const refuse = [&](std::string const& label, std::string const& bytes) {
        auto const bad = folder / "damaged.onnx";
        WriteText(bad, bytes);
        auto const output = folder / "damaged.ppokit";
        bool refused = false;
        try { tools::onnx::Import(setup, bad, output); }
        catch (std::exception const&) { refused = true; }
        Check(refused && !fs::exists(output), "ONNX import leaves no file for " + label);
    };
    auto const bytes = TextOf(model);
    auto changed = bytes;
    changed.at(changed.find("Gemm")) = 'X';
    refuse("an edited graph with intact metadata", changed);
    auto const parsed = tools::onnx::ReadModel(bytes);
    auto const graph = parsed.graph;
    auto const digest = artifacts::Sha256Hex(graph);
    auto const hashAt = bytes.find(digest);
    auto const versionAt = bytes.find(tools::onnx::GeneratorKey);
    Check(hashAt != std::string::npos && versionAt != std::string::npos, "ONNX records the graph hash and generator");
    if (hashAt != std::string::npos && versionAt != std::string::npos)
    {
        // Rename the graph without changing any lengths. A matching SHA cannot
        // override the stricter byte comparison with the current generator.
        changed = bytes;
        changed.at(changed.find("PPOStudio actor")) = 'X';
        auto const updated = artifacts::Sha256Hex(std::string_view(changed).substr(bytes.find(graph), graph.size()));
        changed.replace(hashAt, digest.size(), updated);
        refuse("a rehashed graph from the same generator", changed);
        // The value field tag and the decimal string's length each use one byte.
        auto const version = versionAt + tools::onnx::GeneratorKey.size() + 2;
        auto invalid = bytes;
        invalid.at(version) = '0';
        refuse("a malformed graph generator", invalid);
        invalid = bytes;
        invalid.at(versionAt) = 'x';
        refuse("partially stripped graph metadata", invalid);
        invalid = bytes;
        invalid.at(bytes.find(parsed.observations) + 2) = 'X';
        refuse("an edited observation label", invalid);
        changed.at(version) = changed.at(version) == '1' ? '2' : '1';
        auto const other = folder / "other.onnx";
        auto const copy = folder / "other.ppokit";
        WriteText(other, changed);
        bool mismatch = false;
        auto different = project.task;
        different.name += "_different";
        auto incompatible = setup;
        incompatible.task = &different;
        try { tools::onnx::Import(incompatible, other, copy); }
        catch (std::exception const&) { mismatch = true; }
        Check(mismatch && !fs::exists(copy), "another generator still requires a matching project");
        tools::onnx::Import(setup, other, copy);
        Check(TextOf(copy) == TextOf(policy), "another generator restores the exact original bytes");
        changed.replace(hashAt, updated.size(), digest);
        refuse("a damaged graph from another generator", changed);
    }
    changed = bytes;
    changed.at(changed.find(TextOf(policy))) ^= 1;
    refuse("an edited policy", changed);
    refuse("truncated metadata", bytes.substr(0, bytes.size() - 1));
    refuse("overflowing size", std::string(1, '\x3a') + std::string(10, '\xff'));
    refuse("duplicate model", bytes + bytes);
    bool replaced = true;
    try { tools::onnx::Import(setup, model, restored); }
    catch (std::exception const&) { replaced = false; }
    Check(!replaced && TextOf(restored) == TextOf(policy), "ONNX import cannot replace an existing policy");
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
    tools::PolicyExportFiles const files = tools::ExportPolicy(project.Setup(policyFile, prefix), "policy.h");
    std::string const& header = files.header;
    ProveCompanions(name, folder, prefix, files, compiler);
    Check(header == tools::ExportPolicy(project.Setup(policyFile, prefix), "policy.h").header,
        name + ": the same policy gives the same header, byte for byte");
    Check(Contains(header, "_OBSERVATION_SIZE " + std::to_string(project.task.observation.size) + "\n")
            && Contains(header, "_ACTION_SIZE " + std::to_string(project.task.actionSize) + "\n")
            && Contains(header, "update " + std::to_string(Updates)) && Contains(header, "task '" + project.task.name + "'")
            && Contains(header, artifacts::Sha256OfFile(policyFile)),
        name + ": the header gives the sizes and the identity of the model");
    std::vector<float> const observations = ComparedObservations(project.task.observation.size, shape, ComparedSteps);
    std::vector<float> expected = PlayLibrary(project, policyFile, observations);
    ClipAsTheEnvironment(project.task, expected);
    ProveOnnx(name, project, policyFile, observations, expected);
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
            && Contains(header, "REACH_MEMORY_SIZE 0") && Contains(header, "int reach_act(reach_state* state")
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

constexpr char SquashTask[] = R"({
  "schema": "ppokit.task/1", "name": "squash", "namespace": "ppokit::tests::squash_task",
  "observation": { "state": { "fields": ["signal", "target"] } },
  "actions": { "valve": { "head": "gaussian", "names": ["inlet", "outlet"], "bounds": [0.25, 7.5], "map": "tanh",
                          "active": { "outlet": { "when": "target", "above": 0.0 } } },
               "move":  { "head": "gaussian", "names": ["position"], "bounds": [-1, 1], "map": "clip" } },
  "rewards": { "Tracking": { "label": "Distance to the target" }, "Switch": { "label": "Correct switch decision" } }
})";

constexpr char SquashNetworks[] = R"({
  "schema": "ppokit.graph/2",
  "actor": {
    "nodes": {
      "state": { "type": "input", "from": "observation.state" },
      "seen":  { "type": "mlp", "layers": 2, "width": 8, "activation": "relu" },
      "act":   { "type": "gaussian_head", "log_std": "state", "log_std_min": -20, "log_std_max": 2 }
    },
    "edges": [ ["state", "seen"], ["seen", "act"] ]
  },
  "critic": {
    "nodes": { "state": { "type": "input", "from": "observation.state" }, "value": { "type": "value" } },
    "edges": [ ["state", "value"] ]
  }
})";

/** @brief "map": "tanh": the header returns the command, not the value the policy gives. */
void CommandsOfATanh(bool compiler)
{
    std::string const header = ProveSingle("squash", WriteProject("squash_project", SquashTask, SquashNetworks), "squash", AsDrawn, compiler);
    Check(Contains(header, "tanhf(value)") && Contains(header, "squash_priv_squash(")
            && Contains(header, "a continuous value, brought between 0.25 and 7.5 by a tanh"),
        "squash: the header holds the tanh and says so");
    // Inactive: the middle of the bounds, what a value of 0 gives in training. Refused: 0 or the bound nearest to it.
    Check(Contains(header, "chosen[1U] = 3.875f;") && !Contains(header, "chosen[0U] = 3.875f;"),
        "squash: only the component that can be inactive starts from the middle of the bounds");
    Check(Contains(header, "{0.25f, 0.25f, 0.0f}"), "squash: a refused decision never plays half power");
}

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
    "move":  { "head": "gaussian", "names": ["throttle", "brake"], "bounds": [0.25, 0.75], "map": "clip",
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
            && Contains(header, "0.25f unless (double)observation[3U] > 0.25"),
        "blocks: the normalization, the mask, the activity rule and the memory of lstm and gru are in the header");
}

/**
 * @brief A program that plays a first observation, then a wrong one: it returns 10 + the answer to the second.
 * @details Before, it plays the first one with a single array for the observation and the action, as a game may.
 */
std::string RefusalSource(std::string const& prefix, std::string const& neutral)
{
    std::string const upper = UpperCase(prefix);
    return "#define " + upper + "_IMPLEMENTATION\n#include \"policy.h\"\n#include <stdio.h>\n#include <string.h>\n\n"
        "int main(void)\n{\n"
        "    static const float neutral[" + upper + "_ACTION_SIZE] = {" + neutral + "};\n"
        "    float shared[" + upper + "_OBSERVATION_SIZE + " + upper + "_ACTION_SIZE];\n"
        "    float rows[2][" + upper + "_OBSERVATION_SIZE];\n    float action[" + upper + "_ACTION_SIZE];\n"
        "    " + prefix + "_state state;\n    " + prefix + "_state before;\n    int answer;\n"
        "    FILE* in = fopen(\"refused.bin\", \"rb\");\n"
        "    if (in == NULL || fread(rows, sizeof(rows), 1, in) != 1) return 1;\n    fclose(in);\n"
        "    " + prefix + "_reset(&state);\n"
        "    if (" + prefix + "_act(&state, rows[0], action) != " + upper + "_OK) return 2;\n"
        "    memcpy(shared, rows[0], sizeof(rows[0]));\n    " + prefix + "_reset(&before);\n"
        "    if (" + prefix + "_act(&before, shared, shared) != " + upper + "_OK) return 5;\n"
        "    if (memcmp(shared, action, sizeof(action)) != 0) return 6;\n"
        "    before = state;\n    answer = " + prefix + "_act(&state, rows[1], action);\n"
        "    if (memcmp(&before, &state, sizeof(state)) != 0) return 3;\n"
        "    if (memcmp(neutral, action, sizeof(action)) != 0) return 4;\n    return 10 + answer;\n}\n";
}

/** @brief The training library refuses `wrong` after `valid`, and the header too, with the answer `answer`. */
void BothRefuse(std::string const& name, std::string const& projectName, std::string const& neutral,
    std::vector<float> const& valid, std::vector<float> const& wrong, int answer)
{
    fs::path const folder = fs::temp_directory_path() / "ppokit_policy_export_tests" / projectName;
    TestProject const project(folder.parent_path() / (projectName + "_project"));
    bool refused = false;
    try
    {
        (void)PlayLibrary(project, folder / "policy.ppokit", wrong);
    }
    catch (std::exception const&)
    {
        refused = true;
    }
    Check(refused, name + ": the training library refuses it");
    std::vector<float> rows = valid;
    rows.insert(rows.end(), wrong.begin(), wrong.end());
    WriteFloats(folder / "refused.bin", rows);
    WriteText(folder / "refusal.c", RefusalSource(projectName, neutral));
    std::string const command = "cd \"" + folder.string() + "\" && \"" + PPOKIT_C_COMPILER
        + "\" " PPOKIT_C_FLAGS " -std=c99 -O2 refusal.c -o refusal -lm && { ./refusal; test $? -eq " + std::to_string(10 + answer) + "; }";
    Check(std::system(command.c_str()) == 0,
        name + ": the header refuses it, with a neutral action and its memory unchanged, and may share one array");
}

void WrongObservationsAreRefused(bool compiler)
{
    if (!compiler)
    {
        return;
    }
    constexpr int BadInput = 1;
    constexpr int BadOutput = 2;
    std::string const neutral = "0.25f, 0.25f, 0.0f, 0.0f";
    std::vector<float> valid(BlocksAllowed + BlocksGears, 0.5F);
    valid[BlocksKind] = 3.F;
    valid[BlocksKind + 1] = 0.F;
    valid[BlocksAllowed] = 1.F;
    auto const refuse = [&](std::string const& name, std::size_t index, float value) {
        std::vector<float> wrong = valid;
        wrong[index] = value;
        BothRefuse(name, "blocks", neutral, valid, wrong, BadInput);
    };
    refuse("a value that is not a number", 0, std::nanf(""));
    refuse("an infinite value", BlocksAllowed + 1, -HUGE_VALF);
    refuse("a category that does not exist", BlocksKind, static_cast<float>(BlocksCategories));
    refuse("a negative category", BlocksKind + 1, -1.F);
    refuse("a fraction of a category", BlocksKind, 1.5F);
    refuse("a mask that allows nothing", BlocksAllowed, 0.F);
    // Finite values so large that the network overflows.
    std::vector<float> const calm(24 + 40, 0.5F);
    std::vector<float> const huge(calm.size(), std::numeric_limits<float>::max());
    BothRefuse("a tanh that receives no number", "squash", "0.25f, 0.25f, 0.0f", {0.5F, 0.5F}, {std::nanf(""), 0.5F}, BadInput);
    BothRefuse("a network that overflows", "grids", "0.0f, 0.0f", calm, huge, BadOutput);
}

std::string ExportError(tools::PolicyExportSetup const& setup)
{
    try
    {
        (void)tools::ExportPolicy(setup, "policy.h");
    }
    catch (std::exception const& failure)
    {
        return failure.what();
    }
    return "";
}

/** @brief The three raw fields of a dynamic range, beside fields that the model normalizes. */
constexpr char RangeTask[] = R"({
  "schema": "ppokit.task/1", "name": "range", "namespace": "ppokit::tests::export_range",
  "observation": {
    "flight": { "fields": ["altitude", "tas_mps", "tas_min_mps", "tas_max_mps"],
                "normalize": { "mode": "running", "exclude": ["tas_mps", "tas_min_mps", "tas_max_mps"] } }
  },
  "actions": { "throttle": { "head": "gaussian", "names": ["throttle"], "bounds": [0.25, 1], "map": "clip" },
               "brake": { "head": "bernoulli", "names": ["brake"] } },
  "rewards": { "Goal": { "label": "Goal reached" } }
})";

constexpr char RangeNetworks[] = R"({
  "schema": "ppokit.graph/2",
  "actor": {
    "nodes": {
      "flight":   { "type": "input", "from": "observation.flight" },
      "altitude": { "type": "select", "indices": [0] },
      "speed":    { "type": "select", "indices": [1] },
      "minimum":  { "type": "select", "indices": [2] },
      "maximum":  { "type": "select", "indices": [3] },
      "relative": { "type": "dynamic_range" },
      "centered": { "type": "dynamic_range", "mode": "centered" },
      "margins":  { "type": "dynamic_range", "mode": "margins", "scale": 100 },
      "joined":   { "type": "concat" },
      "trunk":    { "type": "dense", "width": 8, "activation": "tanh" },
      "memory":   { "type": "gru", "width": 6 },
      "throttle": { "type": "gaussian_head" },
      "brake":    { "type": "bernoulli_head" }
    },
    "edges": [ ["flight", "altitude"], ["flight", "speed"], ["flight", "minimum"], ["flight", "maximum"],
               ["speed", "relative.value"], ["minimum", "relative.minimum"], ["maximum", "relative.maximum"],
               ["speed", "centered.value"], ["minimum", "centered.minimum"], ["maximum", "centered.maximum"],
               ["speed", "margins.value"], ["minimum", "margins.minimum"], ["maximum", "margins.maximum"],
               ["relative", "joined.in1"], ["centered", "joined.in2"], ["margins", "joined.in3"],
               ["altitude", "joined.in4"], ["joined", "trunk"], ["trunk", "memory"], ["memory", "throttle"],
               ["memory", "brake"] ]
  },
  "critic": {
    "nodes": { "flight": { "type": "input", "from": "observation.flight" }, "value": { "type": "value" } },
    "edges": [ ["flight", "value"] ]
  }
})";

/** @brief Speeds around limits that move at every step, the speed outside them at times. */
void ShapeRange(float* observation)
{
    observation[2] = 200.F + 25.F * observation[2];
    observation[3] = observation[2] + 60.F + 25.F * observation[3];
    observation[1] = 250.F + 50.F * observation[1];
}

/** @brief The three modes before a memory, trained, then the rows that both sides refuse without touching the memory. */
void DynamicRangesBeforeAMemory(bool compiler)
{
    fs::path const project = WriteProject("range_project", RangeTask, RangeNetworks);
    std::string const header = ProveSingle("range", project, "range", ShapeRange, compiler);
    Check(Contains(header, "if (!range_priv_range_place(false, b2[0U], b3[0U], b4[0U], b5)) {")
            && Contains(header, "range_priv_range_margins(100.0f, ") && Contains(header, "RANGE_MEMORY_SIZE 6")
            && Contains(header, "if ((status == RANGE_OK) && (!finite)) {")
            && Contains(header, "a minimum that is not below its maximum"),
        "range: the header computes each mode, and keeps the status of a refused range");
    fs::path const folder = fs::temp_directory_path() / "ppokit_policy_export_tests" / "range";
    Check(Contains(TextOf(folder / "policy_report.md"), "except 14 in `double` for the observation normalization and the dynamic ranges"),
        "range: the report counts the operations in double");
    if (!compiler)
    {
        return;
    }
    constexpr int BadInput = 1;
    constexpr float Largest = std::numeric_limits<float>::max();
    std::vector<float> const valid{1.F, 250.F, 150.F, 350.F};
    auto const refuse = [&](std::string const& name, std::vector<float> const& wrong) {
        BothRefuse("a dynamic range with " + name, "range", "0.25f, 0.0f", valid, wrong, BadInput);
    };
    refuse("equal limits", {1.F, 250.F, 250.F, 250.F});
    refuse("every value at zero", {0.F, 0.F, 0.F, 0.F});
    refuse("limits in the wrong order", {1.F, 250.F, 350.F, 150.F});
    refuse("a limit that is not a number", {1.F, 250.F, std::nanf(""), 350.F});
    refuse("an infinite limit", {1.F, 250.F, 150.F, HUGE_VALF});
    refuse("a result too large for a float", {1.F, Largest, 0.F, 1e-3F});
}

/** @brief Gives every output of the blocks as an action: one head, whose weights copy its input. */
constexpr char RangesTask[] = R"({
  "schema": "ppokit.task/1", "name": "ranges", "namespace": "ppokit::tests::export_ranges",
  "observation": { "flight": { "fields": ["tas_mps", "tas_min_mps", "tas_max_mps"], "convention": "m/s" } },
  "actions": { "out": { "head": "gaussian", "names": ["low", "high", "relative", "centered"], "map": "none" } },
  "rewards": { "Goal": { "label": "Goal reached" } }
})";

constexpr char RangesNetworks[] = R"({
  "schema": "ppokit.graph/2",
  "actor": {
    "nodes": {
      "flight":   { "type": "input", "from": "observation.flight" },
      "speed":    { "type": "select", "indices": [0] },
      "minimum":  { "type": "select", "indices": [1] },
      "maximum":  { "type": "select", "indices": [2] },
      "relative": { "type": "dynamic_range", "mode": "relative" },
      "centered": { "type": "dynamic_range", "mode": "centered" },
      "margins":  { "type": "dynamic_range", "mode": "margins", "scale": 100 },
      "joined":   { "type": "concat" },
      "out":      { "type": "gaussian_head" }
    },
    "edges": [ ["flight", "speed"], ["flight", "minimum"], ["flight", "maximum"],
               ["speed", "relative.value"], ["minimum", "relative.minimum"], ["maximum", "relative.maximum"],
               ["speed", "centered.value"], ["minimum", "centered.minimum"], ["maximum", "centered.maximum"],
               ["speed", "margins.value"], ["minimum", "margins.minimum"], ["maximum", "margins.maximum"],
               ["margins", "joined.in1"], ["relative", "joined.in2"], ["centered", "joined.in3"], ["joined", "out"] ]
  },
  "critic": {
    "nodes": { "flight": { "type": "input", "from": "observation.flight" }, "value": { "type": "value" } },
    "edges": [ ["flight", "value"] ]
  }
})";

/** @brief A program that writes, for each row of observations.bin, the status then the action. */
std::string StatusSource()
{
    return "#define RANGES_IMPLEMENTATION\n#include \"policy.h\"\n#include <stdio.h>\n\nint main(void)\n{\n"
        "    float row[RANGES_OBSERVATION_SIZE];\n    float out[1 + RANGES_ACTION_SIZE];\n    ranges_state state;\n"
        "    FILE* in = fopen(\"rows.bin\", \"rb\");\n    FILE* to = fopen(\"answers.bin\", \"wb\");\n"
        "    if (in == NULL || to == NULL) return 1;\n    ranges_reset(&state);\n"
        "    while (fread(row, sizeof(row), 1, in) == 1) {\n"
        "        out[0] = (float)ranges_act(&state, row, &out[1]);\n"
        "        if (fwrite(out, sizeof(out), 1, to) != 1) return 2;\n    }\n"
        "    fclose(in);\n    return fclose(to) == 0 ? 0 : 3;\n}\n";
}

/** @brief The rows of the specification and hostile rows: the same bits, or a refusal, in the library and in the header. */
void DynamicRangeValues(bool compiler)
{
    TestProject const project(WriteProject("ranges_project", RangesTask, RangesNetworks));
    fs::path const folder = Folder("ranges");
    fs::path const policy = folder / "policy.ppokit";
    graph::GraphLearnerCore learner(schema::BuildGraph(project.graphs.actor), schema::BuildGraph(project.graphs.critic),
        schema::MakePolicyLayout(project.graphs, project.task), project.settings, project.task.observation.size,
        project.task.actionSize);
    auto const parameters = learner.Actor().Parameters();
    std::size_t const size = project.task.actionSize;
    for (std::size_t index = 0; index < parameters.at(0)->value.size(); ++index)
    {
        parameters[0]->value[index] = index % (size + 1) == 0 ? 1.F : 0.F;
    }
    std::fill(parameters.at(1)->value.begin(), parameters[1]->value.end(), 0.F);
    learner.SavePolicy(policy, project.Identity());

    // Speed, minimum, maximum, then the two margins over 100 m/s, relative and centered: the table of the specification.
    std::vector<std::vector<float>> const specified{
        {250.F, 150.F, 350.F, 1.F, 1.F, 0.5F, 0.F}, {250.F, 240.F, 260.F, 0.1F, 0.1F, 0.5F, 0.F},
        {250.F, 240.F, 340.F, 0.1F, 0.9F, 0.1F, -0.8F}, {250.F, 260.F, 360.F, -0.1F, 1.1F, -0.1F, -1.2F},
        {250.F, 150.F, 250.F, 1.F, 0.F, 1.F, 1.F}, {250.F, 250.F, 350.F, 0.F, 1.F, 0.F, -1.F},
        {250.F, 140.F, 240.F, 1.1F, -0.1F, 1.1F, 1.2F},
        // A width that a float cannot hold, and the narrowest one at this speed.
        {0.F, -0x1p127F, 0x1p127F, 0x1p127F / 100.F, 0x1p127F / 100.F, 0.5F, 0.F},
        {250.F, 250.F, 250.F + 0x1p-16F, 0.F, 0x1p-16F / 100.F, 0.F, -1.F}};
    std::vector<float> rows;
    for (std::vector<float> const& row : specified) rows.insert(rows.end(), row.begin(), row.begin() + 3);
    std::mt19937 engine(ComparedStreamSeed);
    auto const wide = [&engine] {
        float const sign = heads::UnitUniform<float>(engine) < 0.5F ? -1.F : 1.F;
        return sign * std::pow(2.F, 250.F * heads::UnitUniform<float>(engine) - 122.F);
    };
    for (std::size_t row = 0; row < 20000; ++row)
    {
        float const first = wide();
        float limit = wide();
        // One row in four has the narrowest interval there is, one in sixteen an empty one.
        if (row % 4 == 0) limit = std::nextafter(first, HUGE_VALF);
        if (row % 16 == 1) limit = first;
        rows.insert(rows.end(), {row % 3 == 0 ? first : wide(), first, limit});
    }
    std::vector<float> accepted;
    std::vector<float> expected;
    std::vector<float> answers;
    for (std::size_t at = 0; at < rows.size(); at += 3)
    {
        std::vector<float> action(size, 0.F);
        bool taken = true;
        try { learner.Mean(&rows[at], action.data()); }
        catch (std::invalid_argument const&) { taken = false; }
        answers.push_back(taken ? 0.F : 1.F);
        if (!taken) std::fill(action.begin(), action.end(), 0.F);
        answers.insert(answers.end(), action.begin(), action.end());
        if (!taken) continue;
        accepted.insert(accepted.end(), &rows[at], &rows[at] + 3);
        expected.insert(expected.end(), action.begin(), action.end());
    }
    std::size_t const taken = accepted.size() / 3;
    Check(taken > 5000 && taken < rows.size() / 3 - 5000, "ranges: many rows are taken, many are refused");
    for (std::size_t row = 0; row < specified.size(); ++row)
    {
        for (std::size_t axis = 0; axis < size; ++axis)
        {
            float const value = specified[row][3 + axis];
            Check(std::abs(expected[row * size + axis] - value) <= 1.2e-7F * std::max(1.F, std::abs(value)),
                "ranges: the library gives the values of the specification, row " + std::to_string(row));
        }
    }
    tools::PolicyExportFiles const files = tools::ExportPolicy(project.Setup(policy, "ranges"), "policy.h");
    ProveCompanions("ranges", folder, "ranges", files, compiler);
    Check(Contains(files.report, "in `double` for the dynamic ranges: slower"), "ranges: the report says what needs double");
    ProveOnnx("ranges", project, policy, accepted, expected);
    WriteFloats(folder / "onnx_rows.bin", rows);
    WriteFloats(folder / "onnx_answers.bin", answers);

    // The saved policy knows its mode and its scale: another project is refused, before any file is written.
    for (auto const& [from, to] : std::map<std::string, std::string>{
             {R"("mode": "relative")", R"("mode": "centered")"}, {R"("scale": 100)", R"("scale": 50)"}})
    {
        std::string other = RangesNetworks;
        other.replace(other.find(from), from.size(), to);
        TestProject const changed(WriteProject("ranges_other_project", RangesTask, other));
        bool refused = false;
        try { tools::onnx::Import(changed.Setup(policy, "policy"), folder / "actor.onnx", folder / "other.ppokit"); }
        catch (std::exception const&) { refused = true; }
        Check(refused && !fs::exists(folder / "other.ppokit"), "ranges: ONNX import refuses a project with " + to);
        Check(!ExportError(changed.Setup(policy, "ranges")).empty(), "ranges: so does the C export");
        refused = false;
        try { tools::onnx::Export(changed.Setup(policy, "policy"), folder / "other.onnx"); }
        catch (std::exception const&) { refused = true; }
        Check(refused && !fs::exists(folder / "other.onnx"), "ranges: and the ONNX export, which writes nothing");
    }
    if (!compiler)
    {
        return;
    }
    WriteFloats(folder / "rows.bin", rows);
    WriteText(folder / "status.c", StatusSource());
    std::string const command = "cd \"" + folder.string() + "\" && \"" + PPOKIT_C_COMPILER
        + "\" " PPOKIT_C_FLAGS " -std=c99 -O2 status.c -o status -lm && ./status";
    Check(std::system(command.c_str()) == 0, "ranges: the header plays every row");
    Check(SameBits(ReadFloats(folder / "answers.bin"), answers),
        "ranges: the header refuses the rows the library refuses, and gives the same bits for the others");
}

constexpr char FarTask[] = R"({"schema": "ppokit.task/1", "name": "t", "namespace": "a::b", "observation": {"s":
{"fields": ["north", "east"], "normalize": {"mode": "fixed", "center": [5000000, 400000], "scale": [100, 100]}}},
"actions": {"a": {"head": "gaussian", "names": ["a", "b"], "bounds": [-1, 1], "map": "clip"}}, "rewards": {"G":
{"label": "g"}}})";


constexpr char FarNetworks[] = R"({"schema": "ppokit.graph/2", "actor": {"nodes": {"s": {"type": "input", "from":
"observation.s"}, "d": {"type": "dense", "width": 16, "activation": "tanh"}, "h": {"type": "gaussian_head"}}, "edges":
[["s", "d"], ["d", "h"]]}, "critic": {"nodes": {"s": {"type": "input", "from": "observation.s"}, "v": {"type":
"value"}}, "edges": [["s", "v"]]}})";


constexpr char OverflowTask[] = R"({"schema": "ppokit.task/1", "name": "team_graph", "namespace":
"ppokit::tests::team_graph", "agents": {"min": 1, "max": 3}, "observation": {"line": {"fields": ["offset",
"elapsed"]}, "foes": {"set": {"capacity": 1, "features": 4, "mask": "last"}}}, "critic": {"own": {"size": 4},
"team_mean": {"size": 4}, "team_max": {"size": 4}, "living_fraction": {"size": 1}, "team_fraction": {"size": 1}},
"actions": {"move": {"head": "bernoulli", "names": ["velocity"]}}, "rewards": {"Progress": {"label": "Gain"}}})";


constexpr char OverflowNetworks[] = R"({"schema": "ppokit.graph/2", "actor": {"nodes": {"line": {"type": "input",
"from": "observation.line"}, "embed": {"type": "dense", "width": 4, "activation": "relu"}, "trunk": {"type": "mlp",
"layers": 1, "width": 32, "activation": "relu"}, "policy": {"type": "bernoulli_head"}, "foes_in": {"type": "input",
"from": "observation.foes"}, "near": {"type": "masked_pool", "mode": "max", "mask_fill": -3.4e+38}, "both": {"type":
"concat"}}, "edges": [["embed", "trunk"], ["trunk", "policy"], ["foes_in", "near"], ["line", "both.in1"], ["near",
"both.in2"], ["both", "embed"]]}, "critic": {"nodes": {"own": {"type": "input", "from": "critic.own"}, "team_mean":
{"type": "input", "from": "critic.team_mean"}, "team_max": {"type": "input", "from": "critic.team_max"},
"living_fraction": {"type": "input", "from": "critic.living_fraction"}, "team_fraction": {"type": "input", "from":
"critic.team_fraction"}, "all": {"type": "concat"}, "trunk": {"type": "mlp", "layers": 1, "width": 16, "activation":
"relu"}, "value": {"type": "value"}}, "edges": [["own", "all.in1"], ["team_mean", "all.in2"], ["team_max", "all.in3"],
["living_fraction", "all.in4"], ["team_fraction", "all.in5"], ["all", "trunk"], ["trunk", "value"]]}, "team_critic":
{"features": "embed", "own": "critic.own", "mean": "critic.team_mean", "max": "critic.team_max", "living_fraction":
"critic.living_fraction", "team_fraction": "critic.team_fraction"}})";


void PlaceFar(float* observation)
{
    observation[0] = 5000000.F + 100.F * observation[0];
    observation[1] = 400000.F + 100.F * observation[1];
}

/** @brief A normalized feature far from 0 beside its scale: a position in meters on a map. */
void ANormalizationFarFromZeroIsReplayed(bool compiler)
{
    (void)ProveSingle("far", WriteProject("far_project", FarTask, FarNetworks), "far", PlaceFar, compiler);
}

/**
 * @brief A team whose network overflows when its set is empty, which its deterministic play accepts: the export
 *        succeeds, and its self test, whose file name holds the marks of the template, passes.
 */
void AnOverflowDoesNotEnterTheSelfTest(bool compiler)
{
    TestProject const project(WriteProject("overflow_project", OverflowTask, OverflowNetworks));
    fs::path const folder = Folder("overflow");
    graph::TeamGraphLearner learner(project.task, project.graphs, project.settings, RolloutSteps);
    for (graph::Parameter* const parameter : learner.Models().Actor().Parameters())
    {
        for (float& value : parameter->value)
        {
            value *= 2.F;
        }
    }
    learner.SavePolicy(folder / "policy.ppokit", project.Identity());
    tools::onnx::Export(project.Setup(folder / "policy.ppokit", "overflow"), folder / "actor.onnx");
    tools::PolicyExportFiles const files =
        tools::ExportPolicy(project.Setup(folder / "policy.ppokit", "overflow"), "agent@p@end.h");
    WriteText(folder / "agent@p@end.h", files.header);
    WriteText(folder / "agent_test.c", files.test);
    Check(!compiler || RunC(folder, "agent_test.c"),
        "overflow: the self test of a team passes: " + TextOf(folder / "agent_test.c.log"));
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

/** @brief Sets whose columns are chosen: from an input (away from offset 0), from a layer, one column, the presence dropped. */
constexpr char SetColumnsNetworks[] = R"({
  "schema": "ppokit.graph/2",
  "actor": {
    "nodes": {
      "own":      { "type": "input", "from": "observation.own" },
      "tracks":   { "type": "input", "from": "observation.tracks" },
      "mates":    { "type": "input", "from": "observation.mates" },
      "place":    { "type": "select", "indices": [2, 0] },
      "beside":   { "type": "select", "indices": [1, 1] },
      "all":      { "type": "concat_sets" },
      "encoded":  { "type": "entity_encoder", "width": 6, "activation": "tanh" },
      "few":      { "type": "select", "indices": [5, 0, 3] },
      "single":   { "type": "select", "indices": [1] },
      "mean":     { "type": "masked_pool", "mode": "mean" },
      "max":      { "type": "masked_pool", "mode": "max" },
      "features": { "type": "concat" },
      "move":     { "type": "gaussian_head" },
      "fire":     { "type": "bernoulli_head" }
    },
    "edges": [ ["tracks", "place"], ["mates", "beside"], ["place", "all.in1"], ["beside", "all.in2"],
               ["all", "encoded"], ["encoded", "few"], ["few", "mean"], ["few", "single"], ["single", "max"],
               ["own", "features.in1"], ["mean", "features.in2"], ["max", "features.in3"],
               ["features", "move"], ["features", "fire"] ]
  },
  "critic": {
    "nodes": { "own": { "type": "input", "from": "observation.own" }, "value": { "type": "value" } },
    "edges": [ ["own", "value"] ]
  }
})";

void ColumnsOfSets(bool compiler)
{
    fs::path const project = WriteProject("set_columns_project", SetsTask, SetColumnsNetworks);
    std::string const header = ProveSingle("set_columns", project, "columns", AsDrawn, compiler);
    Check(Contains(header, "for (size_t entity = 0U; entity < 5U; ++entity) {"),
        "columns of sets: every entity gives its chosen columns");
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
std::string ProveTeam(std::string const& name, TestProject const& project, std::string const& prefix, bool compiler,
    ObservationShaper shape = AsDrawn)
{
    fs::path const folder = Folder(name);
    graph::TeamGraphLearner learner(project.task, project.graphs, project.settings, RolloutSteps);
    fs::path const policyFile = folder / "policy.ppokit";
    learner.SavePolicy(policyFile, project.Identity());
    tools::PolicyExportFiles const files = tools::ExportPolicy(project.Setup(policyFile, prefix), "policy.h");
    std::string const& header = files.header;
    ProveCompanions(name, folder, prefix, files, compiler);
    std::size_t const capacity = project.task.maximumAgents;
    std::size_t const teamSteps = ComparedSteps / capacity;
    std::vector<float> const observations =
        ComparedObservations(project.task.observation.size, shape, teamSteps * capacity);
    std::vector<float> expected = PlayTeamLibrary(project, policyFile, observations);
    ClipAsTheEnvironment(project.task, expected);
    ProveOnnx(name, project, policyFile, observations, expected);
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

/** @brief Export a trained LSTM with running statistics. Its GRU critic stays on the training side. */
void RecurrentTeamActor(bool compiler)
{
    auto const fixture = fs::path(PPOKIT_TEAM_GRAPH_PROJECT);
    auto task = nlohmann::ordered_json::parse(TextOf(fixture / "task.json"));
    auto networks = nlohmann::ordered_json::parse(TextOf(fixture / "network.json"));
    task["observation"]["line"]["normalize"] = "running";
    networks["actor"]["nodes"]["embed"] = {{"type", "lstm"}, {"width", 4}};
    networks["critic"]["nodes"]["trunk"] = {{"type", "gru"}, {"width", 5}};
    TestProject const project(WriteProject("team_memory_project", task.dump(), networks.dump()));
    graph::TeamGraphLearner learner(project.task, project.graphs, project.settings, RolloutSteps);
    std::size_t const capacity = project.task.maximumAgents;
    std::size_t const width = project.task.observation.size;
    std::vector<std::uint8_t> const available(capacity, 1);
    auto const actionSize = project.task.actionSize;
    std::vector<float> actions(capacity * actionSize);
    std::vector<double> const rewards(capacity, 0.1);
    ObservationStream training(TrainingStreamSeed, capacity * width, AsDrawn);
    auto current = training.Next();
    for (std::size_t step = 0; step < RolloutSteps; ++step)
    {
        learner.Act(current.data(), available.data(), actions.data(), false);
        current = training.Next();
        learner.Observe(current.data(), available.data(), rewards.data(), runtime::StepEnd::Running);
    }
    std::string const name = "team_memory";
    auto const folder = Folder(name);
    auto const file = folder / "policy.ppokit";
    learner.SavePolicy(file, project.Identity());
    std::string const prefix = "squad";
    auto const files = tools::ExportPolicy(project.Setup(file, prefix), "policy.h");
    Check(learner.ObservationStatistics().Known(0) && Contains(files.header, "SQUAD_MEMORY_SIZE 8")
            && Contains(files.header, "squad_priv_normalize(") && !Contains(files.header, "squad_priv_gru("),
        "only the trained actor memory and its frozen statistics travel");
    ProveCompanions(name, folder, prefix, files, compiler);

    // Keep the first agent's stream to replay with one state, while the library plays the entire team.
    auto const library = network::NetworkLibrary::Open(PPOKIT_SHARED_GRAPH_NETWORK, {}, &project.task);
    network::TeamPolicy policy(library, project.root, file);
    ObservationStream comparison(ComparedStreamSeed, capacity * width, AsDrawn);
    std::vector<float> observations, expected;
    for (std::size_t step = 0; step < ComparedSteps; ++step)
    {
        if (step % EpisodeSteps == 0) policy.StartEpisode();
        auto const& team = comparison.Next();
        policy.Act(team.data(), available.data(), actions.data());
        observations.insert(observations.end(), team.data(), team.data() + width);
        expected.insert(expected.end(), actions.data(), actions.data() + actionSize);
    }
    ClipAsTheEnvironment(project.task, expected);
    Check(Varies(expected, project.task.actionSize), "the recurrent team actor changes its command");
    ProveOnnx(name, project, file, observations, expected);
    if (compiler)
    {
        Check(SameBits(PlayCompiled(name, folder, prefix, observations, EpisodeSteps), expected),
            "the compiled recurrent team actor matches the library bit for bit through resets");
    }
}

/** @brief The same team, whose actor reads the margins of a speed between limits: each agent has its own. */
void DynamicRangeOfATeam(bool compiler)
{
    auto task = nlohmann::json::parse(TextOf(fs::path(PPOKIT_TEAM_GRAPH_PROJECT) / "task.json"));
    auto networks = nlohmann::ordered_json::parse(TextOf(fs::path(PPOKIT_TEAM_GRAPH_PROJECT) / "network.json"));
    task["observation"]["line"] = {{"fields", {"altitude", "tas_mps", "tas_min_mps", "tas_max_mps"}}};
    auto& actor = networks["actor"];
    for (int field = 1; field <= 3; ++field)
    {
        std::string const name = graph::DynamicRangeNode::Ports.at(static_cast<std::size_t>(field - 1));
        actor["nodes"][name + "_field"] = {{"type", "select"}, {"indices", {field}}};
        actor["edges"].push_back({"line", name + "_field"});
        actor["edges"].push_back({name + "_field", "range." + name});
    }
    actor["nodes"]["range"] = {{"type", "dynamic_range"}, {"mode", "margins"}, {"scale", 100}};
    actor["edges"][0][0] = "range";
    TestProject const project(WriteProject("team_range_project", task.dump(), networks.dump()));
    std::string const header = ProveTeam("team_range", project, "team_range", compiler, ShapeRange);
    Check(Contains(header, "team_range_priv_range_margins(100.0f, "), "team range: the header computes the margins");
}

/**
 * @brief A whole attention actor of a team (tests/fixtures/blue_patrol task, blue_attention
 *        networks, with the team critic a team learner needs): sets of red and blue tracks,
 *        entity encoders, attentions and pools, nine agents.
 */
void TeamAttention(bool compiler)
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
        "blue_attention: the attention actor is exported whole");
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
        if (std::string(PPOKIT_CPPCHECK).empty())
        {
            std::cout << "SKIPPED: no cppcheck: the MISRA C rules are not checked.\n";
        }
        MisraRulesAreChecked();
        GaussianPolicyOfReach(compiler);
        CategoricalPolicyOfPong(compiler);
        RecurrentPolicyWithAGru(compiler);
        CommandsOfATanh(compiler);
        EveryExportedBlock(compiler);
        ConvolutionsAndPooling(compiler);
        SetsAndAttention(compiler);
        ColumnsOfSets(compiler);
        ActorOfATeam(compiler);
        RecurrentTeamActor(compiler);
        DynamicRangeOfATeam(compiler);
        TeamAttention(compiler);
        WrongObservationsAreRefused(compiler);
        DynamicRangesBeforeAMemory(compiler);
        DynamicRangeValues(compiler);
        ANormalizationFarFromZeroIsReplayed(compiler);
        AnOverflowDoesNotEnterTheSelfTest(compiler);
        for (tools::MisraDeviation const& deviation : tools::PolicyExportDeviations())
        {
            Check(std::string(PPOKIT_CPPCHECK).empty() || usedDeviations.count(deviation.rule) != 0,
                std::string("the MISRA deviation ") + deviation.rule + " is still needed");
        }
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
