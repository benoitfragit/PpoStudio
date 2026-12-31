// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file src/environment/python_environment.cpp
 * @brief The C API of an environment, answered by a Python process (python_worker.py).
 */
#include "python_environment.hpp"

#include "python_process.hpp"
#include "python_worker.hpp"

#include "ppokit/environment/python_game.hpp"
#include "ppokit/environment/python_requests.hpp"
#include "ppokit/schema/project.hpp"
#include "ppokit/schema/task_schema.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace ppokit::environment {
namespace {

namespace fs = std::filesystem;

std::atomic<bool> showGames{false};
/** @brief The calls of this thread send their request and return: AskStep and AskReset. */
thread_local bool onlyAsking = false;
// Only the isolated check reads raw rows. Its caller validates present agents and names each faulty signal.
thread_local bool checkingSignals = false;

/** @brief Sets onlyAsking until its end. */
struct OnlyAsking final
{
    OnlyAsking() noexcept { onlyAsking = true; }
    ~OnlyAsking() { onlyAsking = false; }
    OnlyAsking(OnlyAsking const&) = delete;
    OnlyAsking& operator=(OnlyAsking const&) = delete;
};

/** @brief A path of the environment; empty when the variable is not set. */
fs::path PathVariable(char const* name)
{
#if defined(_WIN32)
    std::wstring const wide(name, name + std::strlen(name));
    wchar_t const* const value = _wgetenv(wide.c_str());
#else
    char const* const value = std::getenv(name);
#endif
    return value == nullptr ? fs::path() : fs::path(value);
}

void SetVariable(std::string const& name, fs::path const& value)
{
#if defined(_WIN32)
    _wputenv_s(std::wstring(name.begin(), name.end()).c_str(), value.wstring().c_str());
#else
    ::setenv(name.c_str(), value.c_str(), 1);
#endif
}

/** @brief The interpreter of a virtual environment, or an empty path. */
fs::path PythonOf(fs::path const& virtualEnvironment)
{
#if defined(_WIN32)
    fs::path const python = virtualEnvironment / "Scripts" / "python.exe";
#else
    fs::path const python = virtualEnvironment / "bin" / "python";
#endif
    std::error_code error;
    // Not canonical: the link of a virtual environment is what tells Python which packages to use.
    return !virtualEnvironment.empty() && fs::is_regular_file(python, error) ? fs::absolute(python, error) : fs::path();
}

/** @brief The first of the PATH's folders that holds `name`. */
fs::path OnPath(char const* name)
{
#if defined(_WIN32)
    constexpr fs::path::value_type Separator = L';';
    fs::path const file = std::string(name) + ".exe";
#else
    constexpr fs::path::value_type Separator = ':';
    fs::path const file = name;
#endif
    fs::path::string_type const folders = PathVariable("PATH").native();
    fs::path alias;
    std::size_t begin = 0;
    while (begin <= folders.size())
    {
        std::size_t const end = std::min(folders.find(Separator, begin), folders.size());
        fs::path const candidate = fs::path(folders.substr(begin, end - begin)) / file;
        std::error_code error;
        if (end > begin && fs::exists(candidate, error)) return candidate;
#if defined(_WIN32)
        // The Python of the Microsoft Store is an alias that only starts: it cannot be opened as a file.
        if (end > begin && alias.empty() && GetFileAttributesW(candidate.c_str()) != INVALID_FILE_ATTRIBUTES)
            alias = candidate;
#endif
        begin = end + 1;
    }
    return alias;
}

} // namespace

bool IsPythonGame(fs::path const& library)
{
    return library.extension() == ".py";
}

fs::path FindPython(fs::path const& project)
{
    if (fs::path const chosen = PathVariable(PythonVariable); !chosen.empty()) return chosen;
    for (char const* folder : {".venv", "venv"})
        if (fs::path const python = PythonOf(project / folder); !python.empty()) return python;
    if (fs::path const python = PythonOf(PathVariable("VIRTUAL_ENV")); !python.empty()) return python;
#if defined(_WIN32)
    // python3.exe is often only a link to the Microsoft Store.
    char const* const names[] = {"python", "python3"};
#else
    char const* const names[] = {"python3", "python"};
#endif
    for (char const* name : names)
        if (fs::path const python = OnPath(name); !python.empty()) return python;
    return {};
}

void UsePython(fs::path const& interpreter)
{
    SetVariable(PythonVariable, interpreter);
}

void ShowPythonGames(bool show) noexcept
{
    showGames = show;
}

InspectPythonSignals::InspectPythonSignals() noexcept : previous_(checkingSignals) { checkingSignals = true; }
InspectPythonSignals::~InspectPythonSignals() { checkingSignals = previous_; }

void AskStep(Environment& game, float const* actions)
{
    OnlyAsking const asking;
    game.Step(actions, nullptr, nullptr, nullptr, nullptr, nullptr);
}

void AskReset(Environment& game)
{
    OnlyAsking const asking;
    game.Reset(nullptr, nullptr, nullptr);
}

namespace detail {
namespace {

using Json = nlohmann::json;

/** @brief A Python process that has loaded the file of a project. */
struct Worker final
{
    Worker(fs::path const& game, fs::path const& python) : script(game), process(python, Start(++running))
    {
        // The program itself is sent rather than written on the command line, which Windows limits.
        process.Send(python::Worker, sizeof python::Worker - 1);
    }

    ~Worker() { --running; }

    /** @brief The line that starts worker number `number`: a processor for each one that watches for its requests. */
    static std::string Start(unsigned number)
    {
        return std::string("watching = ") + (number <= std::thread::hardware_concurrency() ? "True" : "False")
            + "; import os; requests = os.dup(0); stream = open(requests, 'rb'); exec(compile(stream.read("
            + std::to_string(sizeof python::Worker - 1) + "), 'ppokit_python_worker', 'exec'))";
    }

    static inline std::atomic<unsigned> running{0};

    fs::path script;
    PythonProcess process;
    /** @brief The answer to its last request has not been read yet. */
    bool waiting = false;
    /** @brief It failed in the middle of an answer or ended: it cannot be used again. */
    bool lost = false;
};

/**
 * @brief The processes whose environment is destroyed, kept for the next ones: a campaign
 *        creates an environment per seed, and Python takes a while to load a game.
 */
struct Pool final
{
    std::mutex mutex;
    std::vector<std::unique_ptr<Worker>> idle;
    /** @brief Those that were told to end and have not yet. */
    std::vector<std::unique_ptr<Worker>> leaving;
    /** @brief Until when one of those that are leaving is expected to end. */
    std::chrono::steady_clock::time_point patience;
    /** @brief The script whose make() has succeeded once in this program. */
    fs::path checked;

    /**
     * @brief Tells a game to end. The next one is told when it has: they may write the same file when they close.
     * @details A slow one holds the next for a moment only, and no longer at all once none has ended for ClosingTime.
     */
    void Dismiss(std::unique_ptr<Worker> worker) noexcept
    {
        constexpr std::chrono::milliseconds Turn{250};
        if (leaving.empty()) Expect();
        bool const ended = worker->process.Leave(std::min(Turn, Rest()));
        if (DropEnded() || ended) Expect();
        if (ended) return;
        try
        {
            leaving.push_back(std::move(worker));
        }
        catch (std::exception const&)
        {
            // No memory to remember it: its destructor waits for it here.
        }
    }

    /**
     * @brief Waits for the games that were told to end, and ends those that hang together.
     * @details They share the processors, so the time of all starts again each time one ends. With the turns of Dismiss, this
     *          takes 2.25 s for each game at the very most, when each ends just in time, and 4 s in all when none ends.
     */
    void Finish() noexcept
    {
        while (!leaving.empty())
        {
            leaving.front()->process.Leave(Rest());
            if (!DropEnded()) break;
            Expect();
        }
        leaving.clear();
    }

private:
    void Expect() noexcept { patience = std::chrono::steady_clock::now() + PythonProcess::ClosingTime; }
    std::chrono::milliseconds Rest() const noexcept
    {
        return std::chrono::duration_cast<std::chrono::milliseconds>(patience - std::chrono::steady_clock::now());
    }

    /** @return Whether one of those that were leaving has ended. */
    bool DropEnded() noexcept
    {
        auto const ended = std::remove_if(leaving.begin(), leaving.end(),
            [](std::unique_ptr<Worker> const& worker) { return worker->process.Leave(std::chrono::milliseconds(0)); });
        bool const any = ended != leaving.end();
        leaving.erase(ended, leaving.end());
        return any;
    }
};

Pool& Workers()
{
    static Pool pool;
    return pool;
}

/** @brief The description of task.json that the Python side checks the game against. */
Json Describe(schema::TaskSchema const& task)
{
    Json actions = Json::array();
    for (schema::ActionGroup const& group : task.actions)
    {
        actions.push_back({{"name", group.name}, {"head", schema::ActionHeadName(group.head)}, {"size", group.Size()},
            {"categories", group.categories}, {"bounds", {group.lowerBound, group.upperBound}},
            // The bounds of "tanh" are those of the game too: its commands arrive within them.
            {"clip", group.mapping != schema::ActionMapping::None}});
    }
    std::string fields;
    for (schema::ObservationGroup const& group : task.observation.groups)
        fields += (fields.empty() ? "" : " + ") + group.name + " " + std::to_string(group.Size());
    Json rewards = Json::array();
    for (schema::RewardChannel const& channel : task.rewards) rewards.push_back(channel.name);
    Json metrics = Json::array();
    for (schema::EpisodeMetric const& metric : task.metrics) metrics.push_back(metric.name);
    return {{"agents", task.maximumAgents}, {"observation", task.observation.size}, {"fields", fields},
        {"actions", actions}, {"rewards", rewards}, {"metrics", metrics}};
}

/** @brief A seed every Python generator accepts: a small one stays itself. */
std::uint32_t PythonSeed(std::uint64_t seed) noexcept
{
    return static_cast<std::uint32_t>((seed ^ (seed >> 32U)) & 0x7FFFFFFFU);
}

/** @brief One environment: its process, and the text of its last error. */
class Game final
{
public:
    Game(fs::path const& project, std::uint64_t seed)
    {
        schema::Project const manifest = schema::LoadProject(project);
        schema::TaskSchema const task = schema::LoadTaskSchema(manifest.Task());
        std::error_code unknown;
        script_ = fs::absolute(manifest.root / manifest.environmentLibrary, unknown).lexically_normal();
        agents_ = task.maximumAgents;
        observationSize_ = task.observation.size;
        actionSize_ = task.actionSize;
        channels_ = task.rewards.size();
        metrics_ = task.metrics.size();
        for (schema::RewardChannel const& channel : task.rewards) weights_.push_back(channel.weight);
        points_.resize(agents_ * channels_);

        Pool& pool = Workers();
        bool checked = false;
        std::vector<std::unique_ptr<Worker>> former;
        {
            std::lock_guard<std::mutex> const lock(pool.mutex);
            former.swap(pool.leaving);
            checked = pool.checked == script_;
            for (auto worker = pool.idle.begin(); worker != pool.idle.end() && !worker_; ++worker)
            {
                if ((*worker)->script != script_) continue;
                worker_ = std::move(*worker);
                pool.idle.erase(worker);
                break;
            }
        }
        if (!worker_)
        {
            fs::path const python = FindPython(manifest.root);
            if (python.empty())
                throw std::runtime_error("this game is written in Python, and no Python was found: install it, or name it in "
                    + std::string(PythonVariable));
            worker_ = std::make_unique<Worker>(script_, python);
        }
        Json const request{{"script", script_.u8string()}, {"seed", PythonSeed(seed)}, {"show", showGames.load()},
            {"task", Describe(task)}};
        Ask('N', request.dump());
        // Check needs both imports to finish before it starts timing reset and step.
        // Other callers can still overlap startup once the first game is known to work.
        if (!checked || checkingSignals)
        {
            Answer();
            std::lock_guard<std::mutex> const lock(pool.mutex);
            pool.checked = script_;
        }
    }

    ~Game()
    {
        if (!worker_) return;
        Pool& pool = Workers();
        std::lock_guard<std::mutex> const lock(pool.mutex);
        if (worker_->lost || worker_->waiting) pool.Dismiss(std::move(worker_));
        else pool.idle.push_back(std::move(worker_));
    }

    void AskReset(std::optional<std::uint32_t> seed)
    {
        char request[6] = {'R', static_cast<char>(seed ? 1 : 0)};
        std::uint32_t const value = seed.value_or(0);
        std::memcpy(request + 2, &value, sizeof value);
        Ask(request, sizeof request);
        asked_ = 'R';
    }

    void Reset(std::optional<std::uint32_t> seed, float* observations, std::uint8_t* available)
    {
        if (asked_ != 'R') AskReset(seed);
        asked_ = 0;
        Answer();
        ReadRows(observations, available);
    }

    void AskStep(float const* actions)
    {
        request_.resize(1 + agents_ * actionSize_ * sizeof(float));
        request_[0] = 'S';
        std::memcpy(request_.data() + 1, actions, request_.size() - 1);
        Ask(request_.data(), request_.size());
        asked_ = 'S';
    }

    std::uint32_t Step(float const* actions, float* observations, std::uint8_t* available, double* rewards, double* channels)
    {
        if (asked_ != 'S') AskStep(actions);
        asked_ = 0;
        Answer();
        std::uint8_t end = 0;
        Read(&end, 1);
        ReadRows(observations, available);
        Read(points_.data(), points_.size() * sizeof(double));
        for (std::size_t agent = 0; agent < agents_; ++agent)
        {
            rewards[agent] = 0.0;
            for (std::size_t channel = 0; channel < channels_; ++channel)
            {
                std::size_t const index = agent * channels_ + channel;
                if (!std::isfinite(points_[index]) && !checkingSignals)
                    throw std::runtime_error("the game gave a reward that is not a number");
                channels[index] = weights_[channel] * points_[index];
                rewards[agent] += channels[index];
            }
        }
        return end;
    }

    void Metrics(double* metrics)
    {
        Ask("M", 1);
        Answer();
        Read(metrics, metrics_ * sizeof(double));
    }

    void Teacher(float* action)
    {
        Ask("T", 1);
        Answer();
        Read(action, actionSize_ * sizeof(float));
    }

    void Stage(std::string const& payload)
    {
        Ask('C', payload);
        Answer();
    }

    void SetWeights(double const* weights) { weights_.assign(weights, weights + channels_); }
    void Weights(double* weights) const { std::copy(weights_.begin(), weights_.end(), weights); }

private:
    void Ask(void const* data, std::size_t size)
    {
        if (asked_ != 0) throw std::logic_error("a Python game was asked for something before its last answer was read");
        if (worker_->waiting) Answer();
        // A program that is gone is noticed when its answer is read.
        worker_->process.Send(data, size);
        worker_->waiting = true;
    }

    void Ask(char letter, std::string const& text)
    {
        auto const size = static_cast<std::uint32_t>(text.size());
        std::string request(1 + sizeof size, letter);
        std::memcpy(request.data() + 1, &size, sizeof size);
        request += text;
        Ask(request.data(), request.size());
    }

    void Read(void* data, std::size_t size)
    {
        if (worker_->process.Receive(data, size)) return;
        worker_->lost = true;
        throw std::runtime_error("the Python program of " + script_.filename().u8string()
            + " ended unexpectedly; what it wrote before may say why");
    }

    /** @brief Waits for the answer of the last request; its error becomes an exception. */
    void Answer()
    {
        worker_->waiting = false;
        std::uint8_t status = 0;
        Read(&status, 1);
        if (status == 0) return;
        std::uint32_t size = 0;
        Read(&size, sizeof size);
        std::string text(size, '\0');
        Read(text.data(), text.size());
        // The sentence, then the traceback of the game when there is one.
        if (std::size_t const end = text.find('\0'); end != std::string::npos)
        {
            std::cerr << text.substr(end + 1) << std::flush;
            text.resize(end);
        }
        if (status == 2) throw GameWindowClosed(text);
        throw std::runtime_error(text);
    }

    void ReadRows(float* observations, std::uint8_t* available)
    {
        Read(available, agents_);
        std::size_t const count = agents_ * observationSize_;
        Read(observations, count * sizeof(float));
        if (checkingSignals) return;
        for (std::size_t index = 0; index < count; ++index)
        {
            if (std::isfinite(observations[index])) continue;
            // The rest of the answer has not been read.
            worker_->lost = true;
            throw std::runtime_error("the game showed a value that is not a number: observation "
                + std::to_string(index % observationSize_ + 1) + " of " + std::to_string(observationSize_));
        }
    }

    fs::path script_;
    std::unique_ptr<Worker> worker_;
    std::size_t agents_ = 1;
    std::size_t observationSize_ = 0;
    std::size_t actionSize_ = 0;
    std::size_t channels_ = 0;
    std::size_t metrics_ = 0;
    std::vector<double> weights_;
    std::vector<double> points_;
    std::vector<char> request_;
    /** @brief The request sent before the call that reads its answer: a step, a reset, or none. */
    char asked_ = 0;
};

/** @brief What the handle of the C API points to. */
struct Handle final
{
    std::unique_ptr<Game> game;
    std::string error;
};

template<typename Body>
int Guarded(PpokitEnvironment const* opaque, Body&& body) noexcept
{
    auto* const handle = reinterpret_cast<Handle*>(const_cast<PpokitEnvironment*>(opaque));
    try
    {
        body(*handle->game);
        return 0;
    }
    catch (GameWindowClosed const& closed)
    {
        handle->error = closed.what();
        return WindowClosedCode;
    }
    catch (std::exception const& failure)
    {
        handle->error = failure.what();
    }
    catch (...)
    {
        handle->error = "unknown exception";
    }
    return 1;
}

PpokitEnvironment* Create(char const* project, std::uint64_t seed, char* error, std::size_t errorSize)
{
    try
    {
        auto handle = std::make_unique<Handle>();
        handle->game = std::make_unique<Game>(fs::path(project), seed);
        return reinterpret_cast<PpokitEnvironment*>(handle.release());
    }
    catch (std::exception const& failure)
    {
        if (error != nullptr && errorSize > 0) std::snprintf(error, errorSize, "%s", failure.what());
    }
    return nullptr;
}

int Reset(PpokitEnvironment* environment, float* observations, std::uint8_t* available, float*)
{
    return Guarded(environment, [&](Game& game) {
        if (onlyAsking) game.AskReset(std::nullopt);
        else game.Reset(std::nullopt, observations, available);
    });
}

int ResetEvaluation(PpokitEnvironment* environment, std::uint32_t seed, std::uint32_t episode, std::uint32_t,
    float* observations, std::uint8_t* available, float*)
{
    // Another seed for each episode of the campaign, always the same one.
    std::uint32_t const own = PythonSeed(std::uint64_t{seed} * 1000003U + episode);
    return Guarded(environment, [&](Game& game) { game.Reset(own, observations, available); });
}

int BeginStep(PpokitEnvironment*, float*, std::uint8_t*, float*)
{
    return 0;
}

int EpisodeMetrics(PpokitEnvironment const* environment, double* metrics)
{
    return Guarded(environment, [&](Game& game) { game.Metrics(metrics); });
}

int Step(PpokitEnvironment* environment, float const* actions, float* observations, std::uint8_t* available, float*,
    double* rewards, double* channels, std::uint32_t* end)
{
    return Guarded(environment, [&](Game& game) {
        if (onlyAsking) game.AskStep(actions);
        else *end = game.Step(actions, observations, available, rewards, channels);
    });
}

int SetLearning(PpokitEnvironment*, int)
{
    return 0;
}

int TrainingState(PpokitEnvironment const*, char*, std::size_t, std::size_t* size)
{
    *size = 0;
    return 0;
}

int RestoreTrainingState(PpokitEnvironment* environment, char const*, std::size_t size)
{
    return Guarded(environment, [&](Game&) {
        if (size != 0) throw std::runtime_error("a Python game keeps no training state");
    });
}

int ApplyCurriculumStage(PpokitEnvironment* environment, char const*, char const* payload)
{
    return Guarded(environment, [&](Game& game) { game.Stage(payload); });
}

int Teacher(PpokitEnvironment* environment, float* actions)
{
    return Guarded(environment, [&](Game& game) { game.Teacher(actions); });
}

int SetWeights(PpokitEnvironment* environment, double const* weights)
{
    return Guarded(environment, [&](Game& game) { game.SetWeights(weights); });
}

int Weights(PpokitEnvironment const* environment, double* weights)
{
    return Guarded(environment, [&](Game& game) { game.Weights(weights); });
}

char const* Error(PpokitEnvironment const* environment)
{
    return reinterpret_cast<Handle const*>(environment)->error.c_str();
}

void Destroy(PpokitEnvironment* environment)
{
    delete reinterpret_cast<Handle*>(environment);
}

} // namespace

EnvironmentFunctions PythonFunctions() noexcept
{
    // Without it, each Python goes through a set of names in an order of its own: a training could not be repeated.
    if (PathVariable("PYTHONHASHSEED").empty()) SetVariable("PYTHONHASHSEED", "0");
    EnvironmentFunctions functions;
    functions.create = &Create;
    functions.reset = &Reset;
    functions.resetEvaluation = &ResetEvaluation;
    functions.beginStep = &BeginStep;
    functions.episodeMetrics = &EpisodeMetrics;
    functions.step = &Step;
    functions.setLearning = &SetLearning;
    functions.trainingState = &TrainingState;
    functions.restoreTrainingState = &RestoreTrainingState;
    functions.applyCurriculumStage = &ApplyCurriculumStage;
    functions.teacher = &Teacher;
    functions.setWeights = &SetWeights;
    functions.weights = &Weights;
    functions.error = &Error;
    functions.destroy = &Destroy;
    return functions;
}

bool DefinesTeacher(fs::path const& script)
{
    std::ifstream file(script, std::ios::binary);
    std::string line;
    while (std::getline(file, line))
    {
        if (line.rfind("def teacher(", 0) == 0) return true;
    }
    return false;
}

void ForgetPythonWorkers(fs::path const& script) noexcept
{
    Pool& pool = Workers();
    std::lock_guard<std::mutex> const lock(pool.mutex);
    auto const others = std::stable_partition(pool.idle.begin(), pool.idle.end(),
        [&script](std::unique_ptr<Worker> const& worker) { return worker->script != script; });
    std::for_each(others, pool.idle.end(), [&pool](std::unique_ptr<Worker>& worker) { pool.Dismiss(std::move(worker)); });
    pool.idle.erase(others, pool.idle.end());
    pool.Finish();
    if (pool.checked == script) pool.checked.clear();
}

} // namespace detail
} // namespace ppokit::environment
