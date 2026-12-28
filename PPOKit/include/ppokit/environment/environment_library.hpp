// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file include/ppokit/environment/environment_library.hpp
 * @brief C++ side of an environment DLL (ppokit/environment/environment_abi.h).
 */
#pragma once

#include "ppokit/environment/run_profile.h"
#include "ppokit/runtime/step_end.hpp"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace ppokit::schema {
struct Project;
}

namespace ppokit::environment {

/** @brief Function table of a loaded environment DLL. */
struct EnvironmentFunctions final
{
    PpokitReadRunProfileV1* runProfile = nullptr;
    PpokitResetInferenceV1* resetInference = nullptr;
    PpokitScenarioEditableV1* scenarioEditable = nullptr;
    PpokitValidateScenarioV1* validateScenario = nullptr;
    decltype(&ppokit_environment_info) info = nullptr;
    decltype(&ppokit_environment_create) create = nullptr;
    decltype(&ppokit_environment_reset) reset = nullptr;
    decltype(&ppokit_environment_reset_evaluation) resetEvaluation = nullptr;
    decltype(&ppokit_environment_begin_step) beginStep = nullptr;
    decltype(&ppokit_environment_episode_metrics) episodeMetrics = nullptr;
    decltype(&ppokit_environment_step) step = nullptr;
    decltype(&ppokit_environment_set_learning) setLearning = nullptr;
    decltype(&ppokit_environment_training_state) trainingState = nullptr;
    decltype(&ppokit_environment_restore_training_state) restoreTrainingState = nullptr;
    decltype(&ppokit_environment_apply_curriculum_stage) applyCurriculumStage = nullptr;
    decltype(&ppokit_environment_set_weights) setWeights = nullptr;
    decltype(&ppokit_environment_weights) weights = nullptr;
    /** @brief Null together in a library without a teacher. */
    decltype(&ppokit_environment_has_teacher_v1) hasTeacher = nullptr;
    decltype(&ppokit_environment_teacher_v1) teacher = nullptr;
    /** @brief Null together in a library that knows nothing of signals. */
    decltype(&ppokit_environment_describe_signals_v1) describeSignals = nullptr;
    decltype(&ppokit_environment_select_signals_v1) selectSignals = nullptr;
    decltype(&ppokit_environment_write_signals_v1) writeSignals = nullptr;
    decltype(&ppokit_environment_error) error = nullptr;
    decltype(&ppokit_environment_destroy) destroy = nullptr;
};

class Environment;

/** @brief Which state is observed: the first of an episode, the one a step has reached, or the one the next decision reads. */
enum class StatePhase { Reset, Transition, Decision };

/**
 * @brief Makes the observation, the commands and the rewards of one environment out of what its library writes. ppokit-run gives one.
 * @details Every buffer has EnvironmentLibrary::Info().agentCapacity rows; a mask has one byte per agent.
 */
class StateSource
{
public:
    virtual ~StateSource() = default;
    /** @brief Once, before the first reset: chooses the signals. */
    virtual void Start(Environment& environment) = 0;
    /** @brief Before the first state of an episode: nothing is kept of the one before. */
    virtual void NewEpisode() = 0;
    /**
     * @brief What the library receives for these actions, in the present state.
     * @param acting The agents present. @return `actions` itself when none is changed.
     */
    virtual float const* Command(float const* actions, std::uint8_t const* acting) = 0;
    /** @brief The library does not receive the actions as they are decided. */
    virtual bool ChangesActions() const noexcept = 0;
    /**
     * @brief The observations of the present state.
     * @param written The rows the library wrote. @param available The agents present: the computed values of another are 0.
     * @param asked Those whose signals are read: the agents present, and one the step has just lost, for its reward.
     * @param observations Receives EnvironmentLibrary::Info().observationSize values for each agent.
     */
    virtual void Observe(StatePhase phase, Environment& environment, float const* written, std::uint8_t const* available,
        std::uint8_t const* asked, float* observations) = 0;
    /**
     * @brief The points of the step that led to the last state observed, from the one observed before it.
     * @param acted The agents of the step: another gets no points. @param points Receives one value per ComputedChannel for each agent, before its weight.
     */
    virtual void Reward(std::uint8_t const* acted, runtime::StepEnd end, double* points) = 0;
    /** @brief For the recording of one agent: the signals of the last state observed, and what each zone of compute.json last read,
     *  which may be the start of a longer row for the observation. */
    virtual std::vector<double> const* Signals() const noexcept { return nullptr; }
    virtual std::vector<double> const* ObservationInputs() const noexcept { return nullptr; }
    virtual std::vector<double> const* ActionInputs() const noexcept { return nullptr; }
    virtual std::vector<double> const* RewardInputs() const noexcept { return nullptr; }
    /** @brief What the frozen policies of the observation gave, one after the other. */
    virtual std::vector<double> PolicyValues() const { return {}; }
};

/** @brief A reward channel that a StateSource computes, for each agent. */
struct ComputedChannel final
{
    /** @brief Its place in the channels of the project: below WrittenRewardChannels(), it replaces one of the library. */
    std::size_t channel = 0;
    /** @brief Its first weight; a channel that replaces another starts with the weight the library gives. */
    double weight = 1.0;
};

/** @brief What a project computes on top of its library. */
struct ComputedSizes final
{
    std::size_t observation = 0;
    std::size_t rewardChannels = 0;
    /** @brief In the order of StateSource::Reward. */
    std::vector<ComputedChannel> channels;
};

/** @brief A loaded environment DLL; it stays loaded while an environment uses it. */
class EnvironmentLibrary final
{
public:
    /**
     * @brief Loads an environment DLL by path, or by bare name in `directory`; or the Python file
     *        of a project ("game.py", ppokit/environment/python_game.hpp).
     * @throws std::runtime_error when it is missing, is not an environment DLL, or was
     *         built for another ABI.
     */
    static std::shared_ptr<EnvironmentLibrary const> Open(std::string const& reference,
        std::filesystem::path const& directory = {}, bool requireRunProfile = false);

    /** @brief Read the required native profile for the learner update about to start. */
    PpokitRunProfileV1 RunProfile(std::filesystem::path const& project, std::uint64_t update) const;

    /** @brief Both optional scenario editor symbols must be present. */
    bool HasScenarioEditor() const noexcept;
    bool CanEditScenario(std::string const& pointer) const noexcept;
    /** @brief Validate a candidate with the native parser; throws its diagnostic on rejection. */
    void ValidateScenario(std::filesystem::path const& project, std::filesystem::path const& candidate) const;

    /** @brief Whether the environment knows a controller that Environment::Teacher can ask. */
    bool HasTeacher() const noexcept;

    /**
     * @brief The signals the environment describes, the JSON text "ppokit.signals/1"; empty when it describes none.
     * @throws std::runtime_error with the reason of the library, or when it has only a part of the three functions.
     */
    std::string DescribeSignals(std::filesystem::path const& project) const;

    /** @brief Check the immutable semantic identity of the loaded module against task.json. */
    void VerifyTaskContract(std::uint64_t expected) const;

    /** @brief Opens `file`, the environment of `project`: a DLL, or a Python file of its folder. @throws like Open. */
    static std::shared_ptr<EnvironmentLibrary const> OpenFor(schema::Project const& project, std::filesystem::path const& file);

    /** @brief One source for each environment. */
    using SourceFactory = std::function<std::unique_ptr<StateSource>()>;
    /**
     * @brief OpenFor, for a project that computes its observation or its rewards: its environments give rows of
     *        these sizes made by `factory`, and Info() says so.
     */
    static std::shared_ptr<EnvironmentLibrary const> OpenComputed(schema::Project const& project,
        std::filesystem::path const& file, ComputedSizes sizes, SourceFactory factory);
    /** @brief The values the library itself writes: Info().observationSize without a computation. */
    std::size_t WrittenObservationSize() const noexcept { return writtenObservationSize_; }
    /** @brief The rewards the library itself gives: Info().rewardChannels without a computation. */
    std::size_t WrittenRewardChannels() const noexcept { return writtenRewardChannels_; }

    ~EnvironmentLibrary();
    EnvironmentLibrary(EnvironmentLibrary const&) = delete;
    EnvironmentLibrary& operator=(EnvironmentLibrary const&) = delete;

    PpokitEnvironmentInfo const& Info() const noexcept { return info_; }
    EnvironmentFunctions const& Functions() const noexcept { return functions_; }
    std::filesystem::path const& Path() const noexcept { return path_; }

private:
    EnvironmentLibrary() = default;
    static std::shared_ptr<EnvironmentLibrary> Load(std::string const& reference,
        std::filesystem::path const& directory, bool requireRunProfile);
    /** @brief The Python file of a project instead of a DLL: its sizes are those of the task.json beside it. */
    void OpenPython(std::string const& reference, std::filesystem::path const& directory, bool requireRunProfile);

    std::filesystem::path path_;
    void* handle_ = nullptr;
    EnvironmentFunctions functions_;
    PpokitEnvironmentInfo info_{};
    /** @brief A Python game: the name and the identity of its task (no DLL holds them). */
    std::string pythonTask_;
    std::uint64_t pythonContract_ = 0;
    std::size_t writtenObservationSize_ = 0;
    std::size_t writtenRewardChannels_ = 0;
    std::vector<ComputedChannel> computedChannels_;
    SourceFactory sourceFactory_;
    friend class Environment;
};

/** @brief One environment of a project. Every call throws the DLL's reason. */
class Environment final
{
public:
    Environment(std::shared_ptr<EnvironmentLibrary const> library, std::filesystem::path const& project,
        std::uint64_t seed);
    ~Environment();
    Environment(Environment const&) = delete;
    Environment& operator=(Environment const&) = delete;

    /** @brief Starts an episode: observations and `available` have Info().agentCapacity rows. */
    void Reset(float* observations, std::uint8_t* available, float* world);
    /** @brief Starts episode `episode` of `episodes` of an evaluation campaign, from `seed`. */
    void ResetEvaluation(std::uint32_t seed, std::uint32_t episode, std::uint32_t episodes, float* observations,
        std::uint8_t* available, float* world);
    /** @brief Starts one episode using the native inference profile declared by the project. */
    void ResetInference(std::uint32_t seed, std::uint32_t episode, std::uint32_t episodes, float* observations,
        std::uint8_t* available, float* world);
    /** @brief Before a step that is not an episode's first: the state the agents act on (see the ABI). */
    void BeginStep(float* observations, std::uint8_t* available, float* world);
    /** @brief Metrics of the episode that just ended: Info().metricCount values. */
    void EpisodeMetrics(double* metrics) const;
    /**
     * @brief One step of the agents present.
     * @param actions, observations, available, world As ppokit_environment_step (environment_abi.h).
     * @param rewards agentCapacity rewards; @param rewardChannels agentCapacity x channels.
     * @return How the step ended, for the team.
     */
    runtime::StepEnd Step(float const* actions, float* observations, std::uint8_t* available, float* world,
        double* rewards, double* rewardChannels);
    /** @brief What the teacher would give Step now; once before each step. @throws std::logic_error without a teacher. */
    void Teacher(float* action);
    /**
     * @brief Which signals WriteSignals will be asked for: one byte per signal described, before the first reset.
     * @throws std::logic_error for a library without signals.
     */
    void SelectSignals(std::uint8_t const* wanted, std::size_t count);
    /**
     * @brief Writes the signals of the present state, one buffer per signal described (see the ABI).
     * @throws std::runtime_error naming a selected signal that the environment did not write.
     */
    void WriteSignals(std::uint8_t const* available, PpokitSignalBufferV1 const* signals, std::size_t count);
    /** @brief What makes the observation and the rewards of this environment; null when its library does. */
    StateSource const* Source() const noexcept { return source_.get(); }
    void SetWeights(double const* weights);
    void Weights(double* weights) const;
    /** @brief Whether the episodes that follow feed a learner (train) or only play (see the ABI). */
    void SetLearning(bool learning);
    /** @brief The training state to keep with the run's checkpoint (see the ABI). */
    std::string TrainingState() const;
    /** @brief Restores a state of TrainingState; the empty state starts a fresh run. */
    void RestoreTrainingState(std::string const& state);
    /** @brief Applies the payload selected by the common curriculum engine. */
    void ApplyCurriculumStage(std::string const& name, std::string const& payload);
    PpokitEnvironmentInfo const& Info() const noexcept { return library_->Info(); }

private:
    void Require(int code, char const* call) const;
    /** @brief Where the library writes its row: `observations`, or written_ when the observation is computed. */
    float* Written(float* observations) noexcept;
    /** @param phase After a step, the agents that acted in it are still read. */
    void Observe(float* observations, std::uint8_t const* available, StatePhase phase);
    /** @brief Adds the computed rewards to those of the library, which has given the first channels. */
    void Reward(runtime::StepEnd end, double* rewards, double* rewardChannels);
    /** @brief The weights the library is to use: 0 for a channel that is computed in its place. */
    void SendWeights(double const* weights);

    std::shared_ptr<EnvironmentLibrary const> library_;
    PpokitEnvironment* environment_ = nullptr;
    /** @brief Null when the library writes the observation. */
    std::unique_ptr<StateSource> source_;
    std::vector<float> written_;
    /** @brief Of every channel of the project, and the points of the computed ones; empty when no reward is computed. */
    std::vector<double> weights_;
    std::vector<double> points_;
    /** @brief The agents of the last observation, those before it when a step led to it, and both (StateSource). */
    std::vector<std::uint8_t> present_;
    std::vector<std::uint8_t> acted_;
    std::vector<std::uint8_t> asked_;
};

} // namespace ppokit::environment
