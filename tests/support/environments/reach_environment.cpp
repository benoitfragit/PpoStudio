// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file tests/environments/reach_environment.cpp
 * @brief The reach task (examples/reach/task.hpp) as an environment DLL for ppokit-run,
 *        written with the environment SDK, plus a world state for the observers (the
 *        position of the agent and of its target) and two episode metrics for the
 *        evaluation suites: "reached" (flag) and "distance" (to the target at the end).
 *        Its training state counts the episodes trained (learning on) since the run started,
 *        so ppokit-run's tests see whether a run resumed it, started it afresh or archived it.
 *        Its objects share nothing, so they may step in parallel; built with
 *        PPOKIT_TEST_SERIAL_INSTANCES it does not say so (reach_serial_environment), for the
 *        tests of environments that must take turns. Built that way it has no teacher either, as a
 *        library made before there were any. Built with PPOKIT_TEST_WIDE_WORLD (reach_wide_environment)
 *        its world also has a terrain, too large for a frame of the live view.
 */
#include "task.hpp"

#include "ppokit/environment/sdk.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>

namespace {

using reach_example::ReachTask;
using Layout = reach_example::Layout;

/** @brief World of task.json: agent x, y and target x, y, recovered from the observation (then a terrain of zeros). */
#if defined(PPOKIT_TEST_WIDE_WORLD)
constexpr std::size_t WorldSize = 4 + 16000;
#else
constexpr std::size_t WorldSize = 4;
#endif
constexpr std::size_t Channels = Layout::Reward::Count;
/**
 * @brief Factor of the reward channels from the step of unbounded-step.fixture on: rewards
 *        still finite that overflow a learner's value error, an update it cannot make at a
 *        step a test chooses (the failed update of the ppokit-run tests).
 */
constexpr double UnboundedRewardScale = 1.0e300;

/** @brief The number a fixture file of the project holds; 0 without the file. */
unsigned long long FixtureStep(std::filesystem::path const& file)
{
    unsigned long long step = 0;
    std::ifstream input(file);
    if (input && !(input >> step))
    {
        throw std::runtime_error(file.filename().string() + " holds the number of a step");
    }
    return step;
}

/** @brief The step that fails for the environment of `seed`: fail-seeds.fixture holds pairs "seed step"; 0: none. */
unsigned long long FailingStepOf(std::filesystem::path const& file, unsigned long long seed)
{
    unsigned long long failing = 0;
    unsigned long long step = 0;
    std::ifstream input(file);
    while (input >> failing >> step)
    {
        if (failing == seed) return step;
    }
    return 0;
}

/** @brief Calls of environments in progress, of every instance: watch-creation.fixture. */
std::atomic<int> callsInProgress{0};

struct CallInProgress final
{
    CallInProgress() noexcept { ++callsInProgress; }
    ~CallInProgress() { --callsInProgress; }
    CallInProgress(CallInProgress const&) = delete;
    CallInProgress& operator=(CallInProgress const&) = delete;
};

/**
 * @brief Ends this process as the system ends one it kills (kill-seed.fixture): SIGKILL on
 *        POSIX, as for a process killed for lack of memory; on Windows the exit code of a
 *        crash (STATUS_ACCESS_VIOLATION, 0xC0000005).
 */
[[noreturn]] void EndAsKilled()
{
#if defined(_WIN32)
    std::_Exit(-1073741819);
#else
    std::raise(SIGKILL);
    std::_Exit(137);
#endif
}

class ReachEnvironment final
{
public:
    /** @brief "reached" and "distance", in the order of the test's task.json "metrics". */
    static constexpr std::size_t MetricCount = 2;
#if !defined(PPOKIT_TEST_SERIAL_INSTANCES)
    /** @brief Every state is in the object: several environments of a run may step on several threads. */
    static constexpr bool ParallelInstances = true;
#endif

    ReachEnvironment(std::filesystem::path const& project, std::uint64_t seed)
        : task_(static_cast<std::uint32_t>(seed)),
          deferClock_(std::filesystem::exists(project / "defer-clock.fixture")),
          slowStep_(std::filesystem::exists(project / "slow-step.fixture")),
          project_(project),
          seed_(seed),
          stagedState_(std::filesystem::exists(project / "stage-state.fixture"))
    {
        // Lets a test see what ppokit-run has done by the time an environment cannot be created.
        if (std::filesystem::exists(project / "refuse-creation.fixture"))
        {
            throw std::runtime_error("the reach environment refuses to start (refuse-creation.fixture)");
        }
        // Lets a test see that a copy leads to the files a game reads beside its project: one path a line.
        std::ifstream needed(project / "read-files.fixture");
        for (std::string file; std::getline(needed, file);)
        {
            if (!std::filesystem::is_regular_file(project / file))
                throw std::runtime_error("the reach environment does not find " + file + " (read-files.fixture)");
        }
        // Lets a test see how ppokit-run reports an environment that fails during a step.
#if defined(PPOKIT_TEST_SERIAL_INSTANCES)
        // Lets a test read the order in which ppokit-run calls instances that take turns.
        if (std::filesystem::exists(project / "call-order.fixture") && !Calls().is_open())
        {
            Calls().open(project / "calls.txt", std::ios::app);
        }
#endif
        // Lets a test see what a search does with a run the system ends: the environment of that seed is killed.
        unsigned long long const killedSeed = FixtureStep(project / "kill-seed.fixture");
        if (killedSeed != 0 && seed == killedSeed) EndAsKilled();
        failAtStep_ = FixtureStep(project / "fail-step.fixture");
        if (failAtStep_ == 0) failAtStep_ = FailingStepOf(project / "fail-seeds.fixture", seed);
        // An environment is created and destroyed while no other one is called (environment_abi.h).
        watchCreation_ = std::filesystem::exists(project / "watch-creation.fixture");
        RequireNoCall();
        unboundedFromStep_ = FixtureStep(project / "unbounded-step.fixture");
        holdAtStep_ = FixtureStep(project / "hold-step.fixture");
    }

    ~ReachEnvironment()
    {
        // Too late for a refusal: the test finds the file.
        if (watchCreation_ && callsInProgress != 0) std::ofstream(project_ / "destroyed-during-a-call.txt") << "";
    }
    ReachEnvironment(ReachEnvironment const&) = delete;
    ReachEnvironment& operator=(ReachEnvironment const&) = delete;

    void Reset(float* observation, float* world)
    {
        CallInProgress const call;
        episodeSteps_ = 0;
        auto const first = task_.Reset();
        std::copy(first.begin(), first.end(), observation);
        toTarget_ = {first[0], first[1]};
        WriteWorld(first, world);
    }

    ppokit::runtime::StepEnd Step(float const* action, float* observation, float* world, double* rewardChannels)
    {
        CallInProgress const call;
        NoteCall("step");
        if (slowStep_)
        {
            // Lets a test see what ppokit-run does with an environment whose steps are worth threads.
            auto const until = std::chrono::steady_clock::now() + std::chrono::microseconds(200);
            while (std::chrono::steady_clock::now() < until) {}
        }
        ++steps_;
        if (learning_ && steps_ == holdAtStep_) Hold();
        if (!learning_ && steps_ == 1 && std::filesystem::exists(project_ / "hold-evaluation.fixture")) Hold();
        if (steps_ == failAtStep_)
        {
            throw std::runtime_error("the reach environment fails at step " + std::to_string(steps_)
                + (FixtureStep(project_ / "fail-step.fixture") != 0
                        ? std::string(" (fail-step.fixture)") : " of seed " + std::to_string(seed_) + " (fail-seeds.fixture)"));
        }
        reach_example::Action applied{};
        std::copy(action, action + applied.size(), applied.begin());
        reach_example::Observation next{};
        auto outcome = task_.Step(applied, next);
        // stage-state.fixture: the stage "near" ends its episodes after NearSteps steps.
        if (stagedState_ && stage_ == "near" && ++episodeSteps_ >= NearSteps
            && outcome.end == ppokit::runtime::StepEnd::Running)
            outcome.end = ppokit::runtime::StepEnd::Truncated;
        std::copy(next.begin(), next.end(), observation);
        toTarget_ = {next[0], next[1]};
        std::copy(task_.LastRewardChannels(), task_.LastRewardChannels() + Channels, rewardChannels);
        if (unboundedFromStep_ != 0 && steps_ >= unboundedFromStep_)
        {
            for (std::size_t channel = 0; channel < Channels; ++channel) rewardChannels[channel] *= UnboundedRewardScale;
        }
        WriteWorld(next, world);
        reached_ = outcome.end == ppokit::runtime::StepEnd::Terminated;
        distance_ = std::hypot(static_cast<double>(next[0]), static_cast<double>(next[1]));
        if (learning_ && outcome.end != ppokit::runtime::StepEnd::Running)
        {
            ++trainedEpisodes_;
        }
        if (deferClock_ && outcome.end == ppokit::runtime::StepEnd::Running)
        {
            auto& clock = observation[Layout::Observation::Clock::Offset];
            pendingClock_ = clock;
            clock = 0.F;
        }
        return outcome.end;
    }

#if !defined(PPOKIT_TEST_SERIAL_INSTANCES)
    /** @brief Straight to the target, asking for more than the bounds allow; fail-teacher.fixture: it cannot play. */
    void Teacher(float* action)
    {
        if (std::filesystem::exists(project_ / "fail-teacher.fixture"))
            throw std::runtime_error("the teacher is ill (fail-teacher.fixture)");
        if (std::filesystem::exists(project_ / "nan-teacher.fixture"))
        {
            for (std::size_t axis = 0; axis < toTarget_.size(); ++axis) action[axis] = std::numeric_limits<float>::quiet_NaN();
            return;
        }
        for (std::size_t axis = 0; axis < toTarget_.size(); ++axis) action[axis] = 20.F * toTarget_[axis];
    }
#endif

    /** @brief In the deferred fixture the clock becomes visible at the next decision boundary. */
    void BeginStep(float* observation, std::uint8_t* /*available*/, float* /*world*/)
    {
        NoteCall("begin");
        if (!deferClock_) return;
        if (!pendingClock_) throw std::logic_error("BeginStep requires a continuing transition");
        observation[Layout::Observation::Clock::Offset] = *pendingClock_;
        pendingClock_.reset();
    }

    void SetLearning(bool learning) noexcept { learning_ = learning; }

    /**
     * @brief The episodes trained since the run started; with stage-state.fixture, then the
     *        curriculum stage last applied, as an environment that keeps its stage in its state.
     */
    std::string TrainingState() const
    {
        return std::to_string(trainedEpisodes_) + (stagedState_ ? " " + stage_ : std::string());
    }

    void RestoreTrainingState(std::string const& state)
    {
        std::istringstream text(state);
        trainedEpisodes_ = 0;
        text >> trainedEpisodes_;
        if (stagedState_) text >> stage_;
    }

    /** @brief stage-state.fixture: keeps the stage, which shortens the episodes of "near". */
    void ApplyCurriculumStage(std::string const& name, std::string const& /*payload*/)
    {
        if (stagedState_) stage_ = name;
    }

    void EpisodeMetrics(double* metrics) const
    {
        metrics[0] = reached_ ? 1.0 : 0.0;
        metrics[1] = distance_;
    }

    void SetWeights(double const* weights) { task_.SetRewardWeights({weights, weights + Channels}); }

    void Weights(double* weights) const
    {
        std::vector<double> const current = task_.RewardWeights();
        std::copy(current.begin(), current.end(), weights);
    }

private:
    void RequireNoCall() const
    {
        if (watchCreation_ && callsInProgress != 0)
            throw std::runtime_error("an environment is created while another one is called");
    }
    bool watchCreation_ = false;
#if defined(PPOKIT_TEST_SERIAL_INSTANCES)
    /** @brief Shared by the instances, as the state of a library that does not declare parallel instances may be. */
    static std::ofstream& Calls()
    {
        static std::ofstream calls;
        return calls;
    }
    static unsigned NextInstance()
    {
        static unsigned created = 0;
        return created++;
    }
    void NoteCall(char const* call)
    {
        if (Calls().is_open()) Calls() << instance_ << ' ' << call << '\n';
    }
    /** @brief Rank of creation among the instances of the process. */
    unsigned const instance_ = NextInstance();
#else
    void NoteCall(char const* /*call*/) noexcept {}
#endif
    bool learning_ = true;
    unsigned long long trainedEpisodes_ = 0;
    /** @brief The target's offset is the observation's first two values; the agent is at the origin of it. */
    static void WriteWorld(reach_example::Observation const& observation, float* world) noexcept
    {
        if (world == nullptr)
        {
            return;
        }
        std::fill(world, world + WorldSize, 0.F);
        world[2] = observation[0];
        world[3] = observation[1];
    }

    /**
     * @brief Says that the held step is reached ("held.txt"), then waits for the test ("release.txt"),
     *        at most a minute: the test acts at a known place of a training, whatever the machine.
     */
    void Hold() const
    {
        std::ofstream(project_ / "held.txt") << steps_;
        auto const last = std::chrono::steady_clock::now() + std::chrono::minutes(1);
        while (!std::filesystem::exists(project_ / "release.txt") && std::chrono::steady_clock::now() < last)
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }

    ReachTask task_;
    bool const deferClock_;
    bool const slowStep_;
    std::filesystem::path const project_;
    std::uint64_t const seed_;
    /** @brief stage-state.fixture: the stage is kept in the training state and "near" ends episodes early. */
    bool const stagedState_;
    std::string stage_;
    unsigned long long episodeSteps_ = 0;
    static constexpr unsigned long long NearSteps = 3;
    std::optional<float> pendingClock_;
    std::array<float, 2> toTarget_{};
    bool reached_ = false;
    double distance_ = 0.0;
    /** @brief Steps made by this environment, and the one that throws (0: none; fail-step.fixture). */
    unsigned long long steps_ = 0;
    unsigned long long failAtStep_ = 0;
    /** @brief The training step that waits for the test (0: none; hold-step.fixture). */
    unsigned long long holdAtStep_ = 0;
    /** @brief The step from which the rewards are UnboundedRewardScale times larger (0: never; unbounded-step.fixture). */
    unsigned long long unboundedFromStep_ = 0;
};

} // namespace

PPOKIT_ENVIRONMENT(ReachEnvironment, "reach", Layout::Observation::Size, Layout::Action::Size, Channels, WorldSize)
