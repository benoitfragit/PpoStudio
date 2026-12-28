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

/** @brief Makes the observation of one environment out of what its library writes. ppokit-run gives one. */
class ObservationSource
{
public:
    virtual ~ObservationSource() = default;
    /** @brief Once, before the first reset: chooses the signals. */
    virtual void Start(Environment& environment) = 0;
    /**
     * @brief The observation of the present state.
     * @param written The row the library wrote. @param available One byte per agent.
     * @param observation Receives EnvironmentLibrary::Info().observationSize values.
     */
    virtual void Observe(Environment& environment, float const* written, std::uint8_t const* available, float* observation) = 0;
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
    using ObservationFactory = std::function<std::unique_ptr<ObservationSource>()>;
    /**
     * @brief OpenFor, for a project whose observation is computed: its environments give rows of `observationSize`
     *        values made by `factory`, and Info() says so.
     */
    static std::shared_ptr<EnvironmentLibrary const> OpenComputed(schema::Project const& project,
        std::filesystem::path const& file, std::size_t observationSize, ObservationFactory factory);
    /** @brief The values the library itself writes: Info().observationSize without a computation. */
    std::size_t WrittenObservationSize() const noexcept { return writtenObservationSize_; }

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
    ObservationFactory observationFactory_;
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
    void Observe(float* observations, std::uint8_t const* available);

    std::shared_ptr<EnvironmentLibrary const> library_;
    PpokitEnvironment* environment_ = nullptr;
    /** @brief Null when the library writes the observation. */
    std::unique_ptr<ObservationSource> source_;
    std::vector<float> written_;
};

} // namespace ppokit::environment
