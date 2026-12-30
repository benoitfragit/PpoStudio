// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file src/network/network_library.cpp
 * @brief Loading a network DLL and calling its C API from C++.
 */
#include "ppokit/network/network_library.hpp"

#include "ppokit/component/native_module.hpp"
#include "ppokit/schema/task_schema.hpp"

#include <array>
#include <limits>
#include <stdexcept>
#include <string_view>

namespace ppokit::network {

namespace {

constexpr std::size_t ErrorCapacity = 1024;

/** @brief Finds one function of the C API, or says which is missing. */
template<typename Function>
void Bind(void* module, char const* name, Function& function, std::filesystem::path const& path)
{
    function = reinterpret_cast<Function>(component::NativeSymbol(module, name));
    if (function == nullptr)
    {
        throw std::runtime_error(path.string() + ": not a PPOKit network library (no " + name
            + ")");
    }
}

/** @brief Finds an optional function of the C API; leaves it null when the library does not have it. */
template<typename Function>
void BindOptional(void* module, char const* name, Function& function)
{
    function = reinterpret_cast<Function>(component::NativeSymbol(module, name));
}

/** @brief Resolve only on explicit requests, keeping ABI 6 function tables unchanged. */
struct ProbeExtension final
{
    explicit ProbeExtension(void* module)
    {
        if (module == nullptr) return;
        BindOptional(module, "ppokit_learner_set_probe_interval_v1", set);
        BindOptional(module, "ppokit_learner_probe_count_v1", count);
        BindOptional(module, "ppokit_learner_probe_v1", read);
    }

    bool Available() const noexcept { return set && count && read; }

    PpokitSetProbeIntervalV1 set = nullptr;
    PpokitProbeCountV1 count = nullptr;
    PpokitReadProbeV1 read = nullptr;
};

struct TeamDiagnosticExtension final
{
    explicit TeamDiagnosticExtension(void* module)
    {
        if (module == nullptr) return;
        BindOptional(module, "ppokit_team_set_diagnostics_v1", set);
        BindOptional(module, "ppokit_team_diagnostics_v1", read);
    }

    PpokitSetTeamDiagnosticsV1 set = nullptr;
    PpokitTeamDiagnosticsV1 read = nullptr;
};

/** @brief Finds the functions that collect apart from learning, for one agent or a team; all of them or none. */
CollectionFunctions BindCollection(void* module, bool team)
{
    CollectionFunctions f;
    BindOptional(module, "ppokit_graph_collector_create", f.create);
    BindOptional(module, "ppokit_collector_load", f.load);
    BindOptional(module, "ppokit_collector_restart_episode", f.restartEpisode);
    BindOptional(module, "ppokit_collector_act", f.act);
    BindOptional(module, "ppokit_collector_observe", f.observe);
    BindOptional(module, "ppokit_collector_full", f.full);
    BindOptional(module, "ppokit_collector_segment", f.segment);
    BindOptional(module, "ppokit_collector_error", f.error);
    BindOptional(module, "ppokit_collector_destroy", f.destroy);
    bool complete = f.create && f.load && f.restartEpisode && f.act && f.observe && f.full && f.segment && f.error
        && f.destroy;
    if (team)
    {
        BindOptional(module, "ppokit_team_learner_snapshot", f.teamSnapshot);
        BindOptional(module, "ppokit_team_learner_merge", f.teamMerge);
        BindOptional(module, "ppokit_team_learner_update", f.teamUpdate);
        complete = complete && f.teamSnapshot && f.teamMerge && f.teamUpdate;
    }
    else
    {
        BindOptional(module, "ppokit_learner_snapshot", f.snapshot);
        BindOptional(module, "ppokit_learner_merge", f.merge);
        complete = complete && f.snapshot && f.merge;
    }
    return complete ? f : CollectionFunctions{};
}

/** @brief The functions that collect apart. @throws std::runtime_error when the library has none. */
CollectionFunctions const& RequireCollection(NetworkLibrary const& library)
{
    if (!library.CollectsApart())
    {
        throw std::runtime_error(library.Path().string() + ": this network library cannot collect apart from learning: rebuild it");
    }
    return library.Functions().collection;
}

/** @brief A count for the C interface. @throws std::length_error for one it cannot hold. */
std::uint32_t Count32(std::size_t count)
{
    if (count > std::numeric_limits<std::uint32_t>::max())
    {
        throw std::length_error("network library: count too large");
    }
    return static_cast<std::uint32_t>(count);
}

std::string_view ViewOf(PpokitBytes const& bytes) noexcept
{
    return {static_cast<char const*>(bytes.data), bytes.size};
}

std::vector<PpokitBytes> BytesOf(std::vector<std::string_view> const& views)
{
    std::vector<PpokitBytes> bytes;
    bytes.reserve(views.size());
    for (std::string_view const view : views)
    {
        bytes.push_back({view.data(), view.size()});
    }
    return bytes;
}

/** @brief Refuses a single-agent object on a team DLL, or the reverse. */
void RequireKind(NetworkLibrary const& library, bool team)
{
    bool const isTeam = library.Info().agentCapacity > 1;
    if (isTeam != team)
    {
        throw std::runtime_error(library.Path().string() + (isTeam ? ": the networks of a team (agentCapacity "
            + std::to_string(library.Info().agentCapacity) + ") have no single-agent policy or learner"
            : ": single-agent networks have no team policy or learner"));
    }
}

} // namespace

bool UndoesFailedUpdates(char const* backend) noexcept
{
    if (backend == nullptr) return false;
    std::string_view const name(backend);
    return name == FixedGraphBackend || name == PPOKIT_GRAPH_DYNAMIC_BACKEND;
}

std::shared_ptr<NetworkLibrary const> NetworkLibrary::Open(std::string const& reference,
    std::filesystem::path const& directory, schema::TaskSchema const* task)
{
    std::shared_ptr<NetworkLibrary> library(new NetworkLibrary());
    library->path_ = component::ResolveNativeModule(reference, directory, "network library");
    library->handle_ = component::OpenNativeModule(library->path_);
    void* const module = library->handle_;
    std::filesystem::path const& path = library->path_;
    NetworkFunctions& f = library->functions_;
    Bind(module, "ppokit_network_info", f.info, path);
    f.info(&library->info_);
    // The version first: a DLL of another ABI may lack functions of this one.
    if (library->info_.abi != PPOKIT_NETWORK_ABI)
    {
        throw std::runtime_error(path.string() + ": network ABI " + std::to_string(library->info_.abi)
            + ", this program reads " + std::to_string(PPOKIT_NETWORK_ABI) + ": rebuild it");
    }
    // The shared graph module has no compiled task. Bind the validated task per client.
    bool const dynamicGraph = library->info_.backend != nullptr
        && std::string_view(library->info_.backend) == PPOKIT_GRAPH_DYNAMIC_BACKEND;
    if (dynamicGraph)
    {
        if (task == nullptr || task->maximumAgents == 0 || task->observation.size == 0 || task->actionSize == 0
            || task->maximumAgents > std::numeric_limits<std::uint32_t>::max()
            || task->observation.size > std::numeric_limits<std::uint32_t>::max()
            || task->actionSize > std::numeric_limits<std::uint32_t>::max())
        {
            throw std::runtime_error(path.string() + ": the shared graph backend requires a valid task");
        }
        library->taskName_ = task->name;
        library->graphContract_ = schema::SemanticHash(*task);
        library->info_.task = library->taskName_.c_str();
        library->info_.agentCapacity = static_cast<std::uint32_t>(task->maximumAgents);
        library->info_.observationSize = static_cast<std::uint32_t>(task->observation.size);
        library->info_.actionSize = static_cast<std::uint32_t>(task->actionSize);
    }
    if (library->info_.agentCapacity == 0)
    {
        throw std::runtime_error(path.string() + ": the networks act for at least one agent");
    }
    if (library->info_.agentCapacity == 1)
    {
        if (dynamicGraph)
            Bind(module, "ppokit_graph_policy_open", f.graphPolicyOpen, path);
        else
            Bind(module, "ppokit_policy_open", f.policyOpen, path);
        Bind(module, "ppokit_policy_act", f.policyAct, path);
        Bind(module, "ppokit_policy_reset", f.policyReset, path);
        Bind(module, "ppokit_policy_error", f.policyError, path);
        Bind(module, "ppokit_policy_close", f.policyClose, path);
        if (dynamicGraph)
            Bind(module, "ppokit_graph_learner_create", f.graphLearnerCreate, path);
        else
            Bind(module, "ppokit_learner_create", f.learnerCreate, path);
        Bind(module, "ppokit_learner_environments", f.learnerEnvironments, path);
        Bind(module, "ppokit_learner_decide", f.learnerDecide, path);
        Bind(module, "ppokit_learner_value", f.learnerValue, path);
        Bind(module, "ppokit_learner_append", f.learnerAppend, path);
        Bind(module, "ppokit_learner_restart_episode", f.learnerRestartEpisode, path);
        Bind(module, "ppokit_learner_full", f.learnerFull, path);
        Bind(module, "ppokit_learner_update", f.learnerUpdate, path);
        Bind(module, "ppokit_learner_save", f.learnerSave, path);
        Bind(module, "ppokit_learner_load", f.learnerLoad, path);
        Bind(module, "ppokit_learner_updates", f.learnerUpdates, path);
        Bind(module, "ppokit_learner_error", f.learnerError, path);
        Bind(module, "ppokit_learner_destroy", f.learnerDestroy, path);
        BindOptional(module, "ppokit_learner_set_threads", f.learnerSetThreads);
        BindOptional(module, "ppokit_learner_decide_all", f.learnerDecideAll);
        BindOptional(module, "ppokit_learner_value_all", f.learnerValueAll);
    }
    else
    {
        if (dynamicGraph)
            Bind(module, "ppokit_graph_team_policy_open", f.graphTeamPolicyOpen, path);
        else
            Bind(module, "ppokit_team_policy_open", f.teamPolicyOpen, path);
        Bind(module, "ppokit_team_policy_act", f.teamPolicyAct, path);
        Bind(module, "ppokit_team_policy_reset", f.teamPolicyReset, path);
        Bind(module, "ppokit_team_policy_error", f.teamPolicyError, path);
        Bind(module, "ppokit_team_policy_close", f.teamPolicyClose, path);
        if (dynamicGraph)
            Bind(module, "ppokit_graph_team_learner_create", f.graphTeamLearnerCreate, path);
        else
            Bind(module, "ppokit_team_learner_create", f.teamLearnerCreate, path);
        Bind(module, "ppokit_team_learner_environments", f.teamLearnerEnvironments, path);
        Bind(module, "ppokit_team_learner_act", f.teamLearnerAct, path);
        Bind(module, "ppokit_team_learner_observe", f.teamLearnerObserve, path);
        Bind(module, "ppokit_team_learner_restart_episode", f.teamLearnerRestartEpisode, path);
        Bind(module, "ppokit_team_learner_statistics", f.teamLearnerStatistics, path);
        Bind(module, "ppokit_team_learner_settings", f.teamLearnerSettings, path);
        Bind(module, "ppokit_team_learner_probe_count", f.teamLearnerProbeCount, path);
        Bind(module, "ppokit_team_learner_probe", f.teamLearnerProbe, path);
        Bind(module, "ppokit_team_learner_save", f.teamLearnerSave, path);
        Bind(module, "ppokit_team_learner_load", f.teamLearnerLoad, path);
        Bind(module, "ppokit_team_learner_updates", f.teamLearnerUpdates, path);
        Bind(module, "ppokit_team_learner_error", f.teamLearnerError, path);
        Bind(module, "ppokit_team_learner_destroy", f.teamLearnerDestroy, path);
        BindOptional(module, "ppokit_team_learner_set_threads", f.teamLearnerSetThreads);
    }
    if (dynamicGraph)
    {
        f.collection = BindCollection(module, library->info_.agentCapacity > 1);
    }
    return library;
}

void NetworkLibrary::VerifyTaskContract(std::uint64_t expected) const
{
    if (graphContract_)
    {
        if (*graphContract_ != expected)
            throw std::runtime_error(path_.string() + ": bound graph task contract differs from task.json");
        return;
    }
    component::RequireNativeTaskContract(handle_, path_, expected);
}

bool NetworkLibrary::SupportsSingleAgentProbes() const
{
    return info_.agentCapacity == 1 && graphContract_ && ProbeExtension(handle_).Available();
}

bool NetworkLibrary::CollectsApart() const noexcept
{
    return functions_.collection.create != nullptr;
}

NetworkLibrary::~NetworkLibrary()
{
    if (handle_ != nullptr)
    {
        component::CloseNativeModule(handle_);
    }
}

Policy::Policy(std::shared_ptr<NetworkLibrary const> library, std::filesystem::path const& project,
    std::filesystem::path const& policyFile)
    : library_(std::move(library))
{
    RequireKind(*library_, false);
    std::array<char, ErrorCapacity> error{};
    auto const& functions = library_->Functions();
    if (library_->graphContract_)
    {
        policy_ = functions.graphPolicyOpen(project.string().c_str(), policyFile.string().c_str(),
            *library_->graphContract_, error.data(), error.size());
    }
    else
    {
        policy_ = functions.policyOpen(project.string().c_str(), policyFile.string().c_str(), error.data(), error.size());
    }
    if (policy_ == nullptr)
    {
        throw std::runtime_error(std::string("policy: ") + error.data());
    }
}

Policy::~Policy()
{
    library_->Functions().policyClose(policy_);
}

void Policy::Act(float const* observation, float* action, bool deterministic)
{
    if (library_->Functions().policyAct(policy_, observation, action, deterministic ? 1 : 0) != 0)
    {
        throw std::runtime_error(std::string("policy: ") + library_->Functions().policyError(policy_));
    }
}

void Policy::StartEpisode()
{
    if (library_->Functions().policyReset(policy_) != 0)
    {
        throw std::runtime_error(std::string("policy: ") + library_->Functions().policyError(policy_));
    }
}

Learner::Learner(std::shared_ptr<NetworkLibrary const> library, std::filesystem::path const& project,
    std::uint64_t seed)
    : library_(std::move(library))
{
    RequireKind(*library_, false);
    std::array<char, ErrorCapacity> error{};
    auto const& functions = library_->Functions();
    if (library_->graphContract_)
    {
        learner_ = functions.graphLearnerCreate(project.string().c_str(), seed, *library_->graphContract_, error.data(), error.size());
    }
    else
    {
        learner_ = functions.learnerCreate(project.string().c_str(), seed, error.data(), error.size());
    }
    if (learner_ == nullptr)
    {
        throw std::runtime_error(std::string("learner: ") + error.data());
    }
}

Learner::~Learner()
{
    library_->Functions().learnerDestroy(learner_);
}

void Learner::Require(int code, char const* call) const
{
    if (code != 0)
    {
        throw std::runtime_error(std::string("learner ") + call + ": " + library_->Functions().learnerError(learner_));
    }
}

void Learner::DecideAll(float const* const* observations, float* const* actions, double* logProbabilities,
    double* values)
{
    NetworkFunctions const& functions = library_->Functions();
    if (functions.learnerDecideAll != nullptr)
    {
        Require(functions.learnerDecideAll(learner_, observations, actions, logProbabilities, values), "decide");
        return;
    }
    std::size_t const environments = Environments();
    for (std::size_t environment = 0; environment < environments; ++environment)
    {
        Decide(observations[environment], actions[environment], logProbabilities[environment], values[environment],
            static_cast<std::uint32_t>(environment));
    }
}

bool Learner::ValuesAtOnce() const noexcept
{
    return library_->Functions().learnerValueAll != nullptr;
}

void Learner::ValueAll(std::uint32_t const* environments, float const* const* observations, double* values,
    std::size_t count)
{
    NetworkFunctions const& functions = library_->Functions();
    if (functions.learnerValueAll != nullptr)
    {
        Require(functions.learnerValueAll(learner_, static_cast<std::uint32_t>(count), environments, observations,
                    values),
            "value");
        return;
    }
    for (std::size_t index = 0; index < count; ++index)
    {
        values[index] = Value(observations[index], environments[index]);
    }
}

bool Learner::SetUpdateThreads(std::size_t threads)
{
    if (library_->Functions().learnerSetThreads == nullptr)
    {
        return false;
    }
    Require(library_->Functions().learnerSetThreads(learner_, static_cast<std::uint32_t>(threads)), "set threads");
    return true;
}

std::string_view Learner::Snapshot(std::size_t first, std::size_t count)
{
    PpokitBytes bytes{};
    Require(RequireCollection(*library_).snapshot(learner_, Count32(first), Count32(count), &bytes), "snapshot");
    return ViewOf(bytes);
}

void Learner::Merge(std::vector<std::string_view> const& segments)
{
    std::vector<PpokitBytes> const bytes = BytesOf(segments);
    Require(RequireCollection(*library_).merge(learner_, bytes.data(), Count32(bytes.size())), "merge");
}

std::size_t Learner::Environments() const
{
    return library_->Functions().learnerEnvironments(learner_);
}

void Learner::Decide(float const* observation, float* action, double& logProbability, double& value,
    std::uint32_t environment)
{
    Require(library_->Functions().learnerDecide(learner_, environment, observation, action, &logProbability, &value),
        "decide");
}

double Learner::Value(float const* observation, std::uint32_t environment)
{
    double value = 0.0;
    Require(library_->Functions().learnerValue(learner_, environment, observation, &value), "value");
    return value;
}

void Learner::Append(PpokitTransition const& transition, std::uint32_t environment)
{
    Require(library_->Functions().learnerAppend(learner_, environment, &transition), "append");
}

void Learner::RestartEpisode()
{
    Require(library_->Functions().learnerRestartEpisode(learner_), "restart episode");
}

bool Learner::Full() const
{
    return library_->Functions().learnerFull(learner_) != 0;
}

PpokitUpdateStatistics Learner::Update()
{
    PpokitUpdateStatistics statistics{};
    // The neutral values of the version-6 fields, for a library that does not fill them.
    statistics.valueDeviation = 1.0;
    Require(library_->Functions().learnerUpdate(learner_, &statistics), "update");
    return statistics;
}

void Learner::SetProbeInterval(std::uint32_t every)
{
    ProbeExtension const probes(library_->graphContract_ ? library_->handle_ : nullptr);
    if (!probes.Available())
    {
        if (every == 0) return;
        throw std::runtime_error(library_->Path().string() + ": single-agent probe extension v1 unavailable");
    }
    Require(probes.set(learner_, every), "set probe interval");
}

std::vector<PpokitBlockProbe> Learner::Probes() const
{
    ProbeExtension const probes(library_->graphContract_ ? library_->handle_ : nullptr);
    if (!probes.Available()) return {};
    std::uint32_t const count = probes.count(learner_);
    std::vector<PpokitBlockProbe> result(count);
    for (std::uint32_t i = 0; i < count; ++i)
    {
        // Another reader may fail concurrently. The handle's last error is shared.
        if (probes.read(learner_, i, &result[i]) != 0)
        {
            throw std::runtime_error("cannot read single-agent probe " + std::to_string(i));
        }
        auto const& block = result[i];
        if (!block.network || !block.block || !block.type || block.samples > std::numeric_limits<std::size_t>::max())
        {
            throw std::runtime_error("invalid single-agent probe record");
        }
    }
    return result;
}

void Learner::Save(std::filesystem::path const& trainingFile, std::filesystem::path const& policyFile)
{
    std::string const training = trainingFile.string();
    std::string const policy = policyFile.string();
    Require(library_->Functions().learnerSave(learner_, training.empty() ? nullptr : training.c_str(),
                policy.empty() ? nullptr : policy.c_str()),
        "save");
}

void Learner::Load(std::filesystem::path const& trainingFile)
{
    Require(library_->Functions().learnerLoad(learner_, trainingFile.string().c_str()), "load");
}

std::uint64_t Learner::Updates() const
{
    return library_->Functions().learnerUpdates(learner_);
}

TeamPolicy::TeamPolicy(std::shared_ptr<NetworkLibrary const> library, std::filesystem::path const& project,
    std::filesystem::path const& policyFile)
    : library_(std::move(library))
{
    RequireKind(*library_, true);
    std::array<char, ErrorCapacity> error{};
    auto const& functions = library_->Functions();
    if (library_->graphContract_)
    {
        policy_ = functions.graphTeamPolicyOpen(project.string().c_str(), policyFile.string().c_str(),
            *library_->graphContract_, error.data(), error.size());
    }
    else
    {
        policy_ = functions.teamPolicyOpen(project.string().c_str(), policyFile.string().c_str(), error.data(),
            error.size());
    }
    if (policy_ == nullptr)
    {
        throw std::runtime_error(std::string("team policy: ") + error.data());
    }
}

TeamPolicy::~TeamPolicy()
{
    library_->Functions().teamPolicyClose(policy_);
}

void TeamPolicy::Act(float const* observations, std::uint8_t const* available, float* actions)
{
    if (library_->Functions().teamPolicyAct(policy_, observations, available, actions) != 0)
    {
        throw std::runtime_error(std::string("team policy: ") + library_->Functions().teamPolicyError(policy_));
    }
}

void TeamPolicy::StartEpisode()
{
    if (library_->Functions().teamPolicyReset(policy_) != 0)
    {
        throw std::runtime_error(std::string("team policy: ") + library_->Functions().teamPolicyError(policy_));
    }
}

TeamLearner::TeamLearner(std::shared_ptr<NetworkLibrary const> library, std::filesystem::path const& project,
    std::uint64_t seed)
    : library_(std::move(library))
{
    RequireKind(*library_, true);
    std::array<char, ErrorCapacity> error{};
    auto const& functions = library_->Functions();
    if (library_->graphContract_)
    {
        learner_ = functions.graphTeamLearnerCreate(project.string().c_str(), seed, *library_->graphContract_,
            error.data(), error.size());
    }
    else
    {
        learner_ = functions.teamLearnerCreate(project.string().c_str(), seed, error.data(), error.size());
    }
    if (learner_ == nullptr)
    {
        throw std::runtime_error(std::string("team learner: ") + error.data());
    }
}

TeamLearner::~TeamLearner()
{
    library_->Functions().teamLearnerDestroy(learner_);
}

bool TeamLearner::SetUpdateThreads(std::size_t threads)
{
    if (library_->Functions().teamLearnerSetThreads == nullptr)
    {
        return false;
    }
    Require(library_->Functions().teamLearnerSetThreads(learner_, static_cast<std::uint32_t>(threads)), "set threads");
    return true;
}

void TeamLearner::Require(int code, char const* call) const
{
    if (code != 0)
    {
        throw std::runtime_error(
            std::string("team learner ") + call + ": " + library_->Functions().teamLearnerError(learner_));
    }
}

std::string_view TeamLearner::Snapshot(std::size_t first, std::size_t count)
{
    PpokitBytes bytes{};
    Require(RequireCollection(*library_).teamSnapshot(learner_, Count32(first), Count32(count), &bytes), "snapshot");
    return ViewOf(bytes);
}

void TeamLearner::Merge(std::vector<std::string_view> const& segments)
{
    std::vector<PpokitBytes> const bytes = BytesOf(segments);
    Require(RequireCollection(*library_).teamMerge(learner_, bytes.data(), Count32(bytes.size())), "merge");
}

void TeamLearner::Update()
{
    Require(RequireCollection(*library_).teamUpdate(learner_), "update");
}

std::size_t TeamLearner::Environments() const
{
    return library_->Functions().teamLearnerEnvironments(learner_);
}

void TeamLearner::RequireSingleEnvironment() const
{
    if (Environments() != 1)
    {
        throw std::logic_error("team learner: " + std::to_string(Environments())
            + " environments step together; give one buffer per environment");
    }
}

void TeamLearner::Act(float const* observations, std::uint8_t const* available, float* actions, bool deterministic)
{
    RequireSingleEnvironment();
    Act(&observations, &available, &actions, deterministic);
}

void TeamLearner::Act(float const* const* observations, std::uint8_t const* const* available, float* const* actions,
    bool deterministic)
{
    Require(library_->Functions().teamLearnerAct(learner_, observations, available, actions, deterministic ? 1 : 0),
        "act");
}

bool TeamLearner::Observe(float const* observations, std::uint8_t const* available, double const* rewards,
    std::uint32_t end)
{
    RequireSingleEnvironment();
    return Observe(&observations, &available, &rewards, &end);
}

bool TeamLearner::Observe(float const* const* observations, std::uint8_t const* const* available,
    double const* const* rewards, std::uint32_t const* ends)
{
    int updated = 0;
    Require(library_->Functions().teamLearnerObserve(learner_, observations, available, rewards, ends, &updated),
        "observe");
    return updated != 0;
}

void TeamLearner::RestartEpisode()
{
    Require(library_->Functions().teamLearnerRestartEpisode(learner_), "restart episode");
}

PpokitUpdateStatistics TeamLearner::Statistics() const
{
    PpokitUpdateStatistics statistics{};
    // The neutral values of the version-6 fields, for a library that does not fill them.
    statistics.valueDeviation = 1.0;
    Require(library_->Functions().teamLearnerStatistics(learner_, &statistics), "statistics");
    return statistics;
}

PpokitTeamSettings TeamLearner::Settings() const
{
    PpokitTeamSettings settings{};
    // The neutral values of the version-6 fields, for a library that does not fill them.
    settings.entropyScheduleUpdates = 1000;
    settings.minimumActorLearningRate = 1e-6;
    settings.maximumActorLearningRate = 1e-2;
    Require(library_->Functions().teamLearnerSettings(learner_, &settings), "settings");
    return settings;
}

void TeamLearner::SetDiagnostics(std::uint32_t every, std::string const& roles, std::string const& identities)
{
    TeamDiagnosticExtension const api(library_->graphContract_ ? library_->handle_ : nullptr);
    if (!api.set || !api.read)
        throw std::runtime_error(library_->Path().string() + ": MAPPO diagnostics require a newer shared graph module");
    Require(api.set(learner_, every, roles.c_str(), identities.c_str()), "configure diagnostics");
}

std::string TeamLearner::Diagnostics() const
{
    TeamDiagnosticExtension const api(library_->graphContract_ ? library_->handle_ : nullptr);
    if (!api.set || !api.read) return {};
    char const* result = nullptr;
    Require(api.read(learner_, &result), "read diagnostics");
    if (!result) throw std::runtime_error("MAPPO diagnostics returned a null result");
    return result;
}

std::vector<PpokitBlockProbe> TeamLearner::Probes() const
{
    std::uint32_t const count = library_->Functions().teamLearnerProbeCount(learner_);
    std::vector<PpokitBlockProbe> probes(count);
    for (std::uint32_t index = 0; index < count; ++index)
    {
        Require(library_->Functions().teamLearnerProbe(learner_, index, &probes[index]), "probe");
    }
    return probes;
}

void TeamLearner::Save(std::filesystem::path const& trainingFile, std::filesystem::path const& policyFile)
{
    std::string const training = trainingFile.string();
    std::string const policy = policyFile.string();
    Require(library_->Functions().teamLearnerSave(learner_, training.empty() ? nullptr : training.c_str(),
                policy.empty() ? nullptr : policy.c_str()),
        "save");
}

void TeamLearner::Load(std::filesystem::path const& trainingFile)
{
    Require(library_->Functions().teamLearnerLoad(learner_, trainingFile.string().c_str()), "load");
}

std::uint64_t TeamLearner::Updates() const
{
    return library_->Functions().teamLearnerUpdates(learner_);
}

Collector::Collector(std::shared_ptr<NetworkLibrary const> library, std::filesystem::path const& project,
    std::size_t environments)
    : library_(std::move(library)), environments_(environments)
{
    std::array<char, ErrorCapacity> error{};
    collector_ = RequireCollection(*library_).create(project.string().c_str(), Count32(environments),
        *library_->graphContract_, error.data(), error.size());
    if (collector_ == nullptr)
    {
        throw std::runtime_error(std::string("collector: ") + error.data());
    }
}

Collector::~Collector()
{
    library_->Functions().collection.destroy(collector_);
}

void Collector::Require(int code, char const* call) const
{
    if (code != 0)
    {
        throw std::runtime_error(std::string("collector ") + call + ": " + library_->Functions().collection.error(collector_));
    }
}

void Collector::Load(std::string_view snapshot)
{
    Require(library_->Functions().collection.load(collector_, snapshot.data(), snapshot.size()), "load");
}

void Collector::RestartEpisode()
{
    Require(library_->Functions().collection.restartEpisode(collector_), "restart episode");
}

void Collector::Act(float const* const* observations, std::uint8_t const* const* available, float* const* actions)
{
    Require(library_->Functions().collection.act(collector_, observations, available, actions), "act");
}

void Collector::Observe(float const* const* observations, std::uint8_t const* const* available,
    double const* const* rewards, std::uint32_t const* ends)
{
    Require(library_->Functions().collection.observe(collector_, observations, available, rewards, ends), "observe");
}

bool Collector::Full() const
{
    return library_->Functions().collection.full(collector_) != 0;
}

std::string_view Collector::Segment()
{
    PpokitBytes bytes{};
    Require(library_->Functions().collection.segment(collector_, &bytes), "segment");
    return ViewOf(bytes);
}

} // namespace ppokit::network
