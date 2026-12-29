// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file src/environment/environment_library.cpp
 * @brief Loading an environment DLL and calling its C API from C++.
 */
#include "ppokit/environment/environment_library.hpp"

#include "ppokit/component/native_module.hpp"
#include "ppokit/environment/python_game.hpp"
#include "ppokit/schema/project.hpp"
#include "ppokit/schema/task_schema.hpp"

#include "python_environment.hpp"

#include <array>
#include <stdexcept>

namespace ppokit::environment {

namespace {

constexpr std::size_t ErrorCapacity = 1024;

/** @brief Finds one function of the C API, or says which is missing. */
template<typename Function>
void Bind(void* module, char const* name, Function& function, std::filesystem::path const& path)
{
    function = reinterpret_cast<Function>(component::NativeSymbol(module, name));
    if (function == nullptr)
    {
        throw std::runtime_error(path.string() + ": not a PPOKit environment library (no " + name
            + "; export the environment with PPOKIT_ENVIRONMENT)");
    }
}

} // namespace

std::shared_ptr<EnvironmentLibrary const> EnvironmentLibrary::OpenFor(schema::Project const& project,
    std::filesystem::path const& file)
{
    bool const python = IsPythonGame(file);
    return Open(python ? std::filesystem::absolute(file).string() : file.string(),
        python ? project.root : std::filesystem::path(), project.environmentRunProfile);
}

std::shared_ptr<EnvironmentLibrary const> EnvironmentLibrary::Open(std::string const& reference,
    std::filesystem::path const& directory, bool requireRunProfile)
{
    std::shared_ptr<EnvironmentLibrary> library(new EnvironmentLibrary());
    if (IsPythonGame(reference))
    {
        library->OpenPython(reference, directory, requireRunProfile);
        return library;
    }
    library->path_ = component::ResolveNativeModule(reference, directory, "environment library");
    library->handle_ = component::OpenNativeModule(library->path_);
    void* const module = library->handle_;
    std::filesystem::path const& path = library->path_;
    EnvironmentFunctions& f = library->functions_;
    Bind(module, "ppokit_environment_info", f.info, path);
    f.info(&library->info_);
    // The version first: a DLL of another ABI may lack functions of this one.
    if (library->info_.abi != PPOKIT_ENVIRONMENT_ABI)
    {
        throw std::runtime_error(path.string() + ": environment ABI " + std::to_string(library->info_.abi)
            + ", this program reads " + std::to_string(PPOKIT_ENVIRONMENT_ABI) + ": rebuild it");
    }
    if (library->info_.agentCapacity == 0)
    {
        throw std::runtime_error(path.string() + ": an environment holds at least one agent");
    }
    Bind(module, "ppokit_environment_create", f.create, path);
    Bind(module, "ppokit_environment_reset", f.reset, path);
    Bind(module, "ppokit_environment_reset_evaluation", f.resetEvaluation, path);
    Bind(module, "ppokit_environment_begin_step", f.beginStep, path);
    Bind(module, "ppokit_environment_episode_metrics", f.episodeMetrics, path);
    Bind(module, "ppokit_environment_step", f.step, path);
    Bind(module, "ppokit_environment_set_learning", f.setLearning, path);
    Bind(module, "ppokit_environment_training_state", f.trainingState, path);
    Bind(module, "ppokit_environment_restore_training_state", f.restoreTrainingState, path);
    Bind(module, "ppokit_environment_apply_curriculum_stage", f.applyCurriculumStage, path);
    Bind(module, "ppokit_environment_set_weights", f.setWeights, path);
    Bind(module, "ppokit_environment_weights", f.weights, path);
    Bind(module, "ppokit_environment_error", f.error, path);
    Bind(module, "ppokit_environment_destroy", f.destroy, path);
    if (requireRunProfile)
    {
        Bind(module, "ppokit_environment_run_profile_v1", f.runProfile, path);
        Bind(module, "ppokit_environment_reset_inference_v1", f.resetInference, path);
    }
    f.scenarioEditable = reinterpret_cast<PpokitScenarioEditableV1*>(
        component::NativeSymbol(module, "ppokit_environment_scenario_editable_v1"));
    f.validateScenario = reinterpret_cast<PpokitValidateScenarioV1*>(
        component::NativeSymbol(module, "ppokit_environment_validate_scenario_v1"));
    f.hasTeacher = reinterpret_cast<decltype(f.hasTeacher)>(
        component::NativeSymbol(module, "ppokit_environment_has_teacher_v1"));
    f.teacher = reinterpret_cast<decltype(f.teacher)>(component::NativeSymbol(module, "ppokit_environment_teacher_v1"));
    return library;
}

void EnvironmentLibrary::OpenPython(std::string const& reference, std::filesystem::path const& directory,
    bool requireRunProfile)
{
    std::filesystem::path const written(reference);
    path_ = std::filesystem::absolute(written.is_absolute() ? written : directory / written).lexically_normal();
    if (!std::filesystem::is_regular_file(path_)) throw std::runtime_error(path_.string() + ": no such Python file");
    if (requireRunProfile) throw std::runtime_error(path_.string() + ": a Python game has no environment/1 run profile");
    // The game is checked against task.json, by name and size, when an environment is created.
    // The file may be in a folder of the project, src/ for example.
    std::filesystem::path root = path_.parent_path();
    while (!std::filesystem::exists(root / "project.json") && root.has_relative_path()) root = root.parent_path();
    std::error_code unknown;
    if (!std::filesystem::exists(root / "project.json")
        || (!directory.empty() && !std::filesystem::equivalent(root, directory, unknown)))
        throw std::runtime_error(path_.string() + ": the Python file of a game must be in the folder of its project");
    schema::TaskSchema const task = schema::LoadTaskSchema(schema::LoadProject(root).Task());
    if (task.world)
    {
        throw std::runtime_error("task.json: world: a Python game draws itself, in its own window: remove \"world\"");
    }
    pythonTask_ = task.name;
    pythonContract_ = schema::SemanticHash(task);
    info_.abi = PPOKIT_ENVIRONMENT_ABI;
    info_.agentCapacity = static_cast<std::uint32_t>(task.maximumAgents);
    info_.observationSize = static_cast<std::uint32_t>(task.observation.size);
    info_.actionSize = static_cast<std::uint32_t>(task.actionSize);
    info_.rewardChannels = static_cast<std::uint32_t>(task.rewards.size());
    info_.metricCount = static_cast<std::uint32_t>(task.metrics.size());
    // Each environment has its own process.
    info_.parallelInstances = 1;
    info_.task = pythonTask_.c_str();
    functions_ = detail::PythonFunctions();
    if (!detail::DefinesTeacher(path_)) functions_.teacher = nullptr;
}

bool EnvironmentLibrary::HasScenarioEditor() const noexcept
{
    return functions_.scenarioEditable != nullptr && functions_.validateScenario != nullptr;
}

PpokitMatchFunctionV1* EnvironmentLibrary::MatchInterface() const noexcept
{
    return handle_ ? reinterpret_cast<PpokitMatchFunctionV1*>(
        component::NativeSymbol(handle_, "ppokit_environment_match_v1")) : nullptr;
}

bool EnvironmentLibrary::HasTeacher() const noexcept
{
    if (functions_.teacher == nullptr) return false;
    return !pythonTask_.empty() || (functions_.hasTeacher != nullptr && functions_.hasTeacher() == 1);
}

bool EnvironmentLibrary::CanEditScenario(std::string const& pointer) const noexcept
{
    return HasScenarioEditor() && functions_.scenarioEditable(pointer.c_str()) == 1;
}

void EnvironmentLibrary::ValidateScenario(std::filesystem::path const& project,
    std::filesystem::path const& candidate) const
{
    if (!HasScenarioEditor()) throw std::logic_error("environment has no complete scenario editor/1 capability");
    std::array<char, ErrorCapacity> error{};
    if (functions_.validateScenario(project.string().c_str(), candidate.string().c_str(), error.data(), error.size()) != 0)
        throw std::runtime_error(path_.string() + ": " + error.data());
}

PpokitRunProfileV1 EnvironmentLibrary::RunProfile(std::filesystem::path const& project, std::uint64_t update) const
{
    if (!functions_.runProfile) throw std::logic_error("project has no environment/1 run profile");
    std::array<char, ErrorCapacity> error{};
    PpokitRunProfileV1 profile{};
    if (functions_.runProfile(project.string().c_str(), update, &profile, error.data(), error.size()) != 0)
        throw std::runtime_error(path_.string() + ": " + error.data());
    if (!profile.maxUpdates || !profile.checkpointEvery || !profile.inferenceEpisodes
        || profile.randomizeTrainingSeed > 1 || profile.resumeIfAvailable > 1)
        throw std::runtime_error(path_.string() + ": invalid environment/1 run profile");
    return profile;
}

void EnvironmentLibrary::VerifyTaskContract(std::uint64_t expected) const
{
    if (handle_ != nullptr)
    {
        component::RequireNativeTaskContract(handle_, path_, expected);
    }
    else if (pythonContract_ != expected)
    {
        throw std::runtime_error(path_.string() + ": task.json changed while the project was read");
    }
}

EnvironmentLibrary::~EnvironmentLibrary()
{
    if (handle_ != nullptr)
    {
        component::CloseNativeModule(handle_);
    }
    else if (!pythonTask_.empty())
    {
        detail::ForgetPythonWorkers(path_);
    }
}

Environment::Environment(std::shared_ptr<EnvironmentLibrary const> library, std::filesystem::path const& project,
    std::uint64_t seed)
    : library_(std::move(library))
{
    std::array<char, ErrorCapacity> error{};
    environment_ = library_->Functions().create(project.string().c_str(), seed, error.data(), error.size());
    if (environment_ == nullptr)
    {
        throw std::runtime_error(std::string("environment: ") + error.data());
    }
}

Environment::~Environment()
{
    library_->Functions().destroy(environment_);
}

void Environment::Require(int code, char const* call) const
{
    if (code == detail::WindowClosedCode && IsPythonGame(library_->Path()))
    {
        throw GameWindowClosed(library_->Functions().error(environment_));
    }
    if (code != 0)
    {
        throw std::runtime_error(std::string("environment ") + call + ": " + library_->Functions().error(environment_));
    }
}

void Environment::Reset(float* observations, std::uint8_t* available, float* world)
{
    Require(library_->Functions().reset(environment_, observations, available, world), "reset");
}

void Environment::ResetEvaluation(std::uint32_t seed, std::uint32_t episode, std::uint32_t episodes,
    float* observations, std::uint8_t* available, float* world)
{
    Require(library_->Functions().resetEvaluation(
                environment_, seed, episode, episodes, observations, available, world),
        "reset_evaluation");
}

void Environment::ResetInference(std::uint32_t seed, std::uint32_t episode, std::uint32_t episodes,
    float* observations, std::uint8_t* available, float* world)
{
    auto const reset = library_->Functions().resetInference;
    if (!reset) throw std::logic_error("project has no native inference reset");
    Require(reset(environment_, seed, episode, episodes, observations, available, world), "reset_inference");
}

void Environment::BeginStep(float* observations, std::uint8_t* available, float* world)
{
    Require(library_->Functions().beginStep(environment_, observations, available, world), "begin_step");
}

void Environment::EpisodeMetrics(double* metrics) const
{
    Require(library_->Functions().episodeMetrics(environment_, metrics), "episode_metrics");
}

runtime::StepEnd Environment::Step(float const* actions, float* observations, std::uint8_t* available, float* world,
    double* rewards, double* rewardChannels)
{
    std::uint32_t end = 0;
    Require(library_->Functions().step(
                environment_, actions, observations, available, world, rewards, rewardChannels, &end),
        "step");
    switch (end)
    {
    case PPOKIT_STEP_RUNNING:
        return runtime::StepEnd::Running;
    case PPOKIT_STEP_TERMINATED:
        return runtime::StepEnd::Terminated;
    case PPOKIT_STEP_TRUNCATED:
        return runtime::StepEnd::Truncated;
    default:
        throw std::runtime_error("environment step: unknown end " + std::to_string(end));
    }
}

void Environment::Teacher(float* action)
{
    if (!library_->HasTeacher()) throw std::logic_error("this environment has no teacher");
    Require(library_->Functions().teacher(environment_, action), "teacher");
}

void Environment::SetWeights(double const* weights)
{
    Require(library_->Functions().setWeights(environment_, weights), "set_weights");
}

void Environment::Weights(double* weights) const
{
    Require(library_->Functions().weights(environment_, weights), "weights");
}

void Environment::SetLearning(bool learning)
{
    Require(library_->Functions().setLearning(environment_, learning ? 1 : 0), "set_learning");
}

std::string Environment::TrainingState() const
{
    std::size_t size = 0;
    Require(library_->Functions().trainingState(environment_, nullptr, 0, &size), "training_state");
    std::string state(size, '\0');
    if (size > 0)
    {
        std::size_t written = 0;
        Require(library_->Functions().trainingState(environment_, state.data(), state.size(), &written),
            "training_state");
        if (written != size)
        {
            throw std::runtime_error("environment training_state: its size changed between two calls");
        }
    }
    return state;
}

void Environment::RestoreTrainingState(std::string const& state)
{
    Require(library_->Functions().restoreTrainingState(environment_, state.data(), state.size()),
        "restore_training_state");
}

void Environment::ApplyCurriculumStage(std::string const& name, std::string const& payload)
{
    Require(library_->Functions().applyCurriculumStage(environment_, name.c_str(), payload.c_str()),
        "apply_curriculum_stage");
}

} // namespace ppokit::environment
