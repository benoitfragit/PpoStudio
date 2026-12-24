// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file tests/networks/recording_network.cpp
 * @brief A network DLL of the reach task that writes down every learner call a host makes,
 *        for the tests of the order of those calls (ppokit-run's single-agent training).
 * @details Built twice: recording_network exports only the functions of a library written
 * before the optional ppokit_learner_decide_all and ppokit_learner_value_all, and
 * recording_batch_network (PPOKIT_TEST_BATCH_FUNCTIONS) exports them too. Its learner
 * collects from Environments environments, decides a zero action, values every state 0 and
 * "updates" (counts) every RolloutSteps steps of each environment. Each call appends one line
 * to `<project>/abi-calls.txt`:
 *   decide <environment>          value <environment>          append <environment> <end>
 *   decide_all <count>            value_all <environment>...   update
 */
#include "ppokit/network/network_abi.h"

#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <string>

namespace {

constexpr std::uint32_t Environments = 3;
constexpr std::uint32_t ObservationSize = 3;
constexpr std::uint32_t ActionSize = 2;
constexpr std::uint32_t RolloutSteps = 4;
constexpr char const* CallFile = "abi-calls.txt";
constexpr char const* StateTag = "recording";

/** @brief Copies `message` into the caller's `error` buffer, cut to fit. */
void WriteError(std::string const& message, char* error, std::size_t errorSize) noexcept
{
    if (error == nullptr || errorSize == 0)
    {
        return;
    }
    std::size_t const length = message.size() < errorSize - 1 ? message.size() : errorSize - 1;
    message.copy(error, length);
    error[length] = '\0';
}

/** @brief Writes "<tag> <updates>" to `file`; an empty path writes nothing. */
bool WriteState(char const* file, std::uint64_t updates)
{
    if (file == nullptr || *file == '\0')
    {
        return true;
    }
    std::filesystem::create_directories(std::filesystem::path(file).parent_path());
    std::ofstream out(file);
    out << StateTag << ' ' << updates << '\n';
    return static_cast<bool>(out);
}

} // namespace

struct PpokitLearner final
{
    std::ofstream calls;
    std::uint64_t appended = 0;
    std::uint64_t updates = 0;
    std::string error;
};

struct PpokitPolicy final
{
};

extern "C" {

PPOKIT_NETWORK_EXPORT void ppokit_network_info(PpokitNetworkInfo* info)
{
    info->abi = PPOKIT_NETWORK_ABI;
    info->agentCapacity = 1;
    info->observationSize = ObservationSize;
    info->actionSize = ActionSize;
    info->task = "reach";
    info->backend = "test/recording";
}

PPOKIT_NETWORK_EXPORT PpokitPolicy* ppokit_policy_open(const char* /*project*/, const char* /*policyFile*/,
    char* /*error*/, size_t /*errorSize*/)
{
    return new PpokitPolicy();
}

PPOKIT_NETWORK_EXPORT int ppokit_policy_act(PpokitPolicy* /*policy*/, const float* /*observation*/, float* action,
    int /*deterministic*/)
{
    for (std::uint32_t index = 0; index < ActionSize; ++index)
    {
        action[index] = 0.F;
    }
    return 0;
}

PPOKIT_NETWORK_EXPORT int ppokit_policy_reset(PpokitPolicy* /*policy*/) { return 0; }
PPOKIT_NETWORK_EXPORT const char* ppokit_policy_error(const PpokitPolicy* /*policy*/) { return ""; }
PPOKIT_NETWORK_EXPORT void ppokit_policy_close(PpokitPolicy* policy) { delete policy; }

PPOKIT_NETWORK_EXPORT PpokitLearner* ppokit_learner_create(const char* project, uint64_t /*seed*/, char* error,
    size_t errorSize)
{
    try
    {
        auto* const learner = new PpokitLearner();
        learner->calls.open(std::filesystem::path(project) / CallFile, std::ios::app);
        return learner;
    }
    catch (std::exception const& failure)
    {
        WriteError(failure.what(), error, errorSize);
        return nullptr;
    }
}

PPOKIT_NETWORK_EXPORT uint32_t ppokit_learner_environments(const PpokitLearner* /*learner*/) { return Environments; }

PPOKIT_NETWORK_EXPORT int ppokit_learner_decide(PpokitLearner* learner, uint32_t environment,
    const float* /*observation*/, float* action, double* logProbability, double* value)
{
    learner->calls << "decide " << environment << '\n';
    for (std::uint32_t index = 0; index < ActionSize; ++index)
    {
        action[index] = 0.F;
    }
    *logProbability = 0.0;
    *value = 0.0;
    return 0;
}

PPOKIT_NETWORK_EXPORT int ppokit_learner_value(PpokitLearner* learner, uint32_t environment,
    const float* /*observation*/, double* value)
{
    learner->calls << "value " << environment << '\n';
    *value = 0.0;
    return 0;
}

PPOKIT_NETWORK_EXPORT int ppokit_learner_append(PpokitLearner* learner, uint32_t environment,
    const PpokitTransition* transition)
{
    learner->calls << "append " << environment << ' ' << transition->end << '\n';
    ++learner->appended;
    return 0;
}

PPOKIT_NETWORK_EXPORT int ppokit_learner_restart_episode(PpokitLearner* /*learner*/) { return 0; }

PPOKIT_NETWORK_EXPORT int ppokit_learner_full(const PpokitLearner* learner)
{
    return learner->appended == std::uint64_t{RolloutSteps} * Environments ? 1 : 0;
}

PPOKIT_NETWORK_EXPORT int ppokit_learner_update(PpokitLearner* learner, PpokitUpdateStatistics* statistics)
{
    learner->calls << "update\n";
    learner->appended = 0;
    *statistics = PpokitUpdateStatistics{};
    statistics->updates = ++learner->updates;
    return 0;
}

PPOKIT_NETWORK_EXPORT int ppokit_learner_save(PpokitLearner* learner, const char* trainingFile, const char* policyFile)
{
    try
    {
        if (WriteState(trainingFile, learner->updates) && WriteState(policyFile, learner->updates))
        {
            return 0;
        }
        learner->error = "cannot write the state";
    }
    catch (std::exception const& failure)
    {
        learner->error = failure.what();
    }
    return 1;
}

PPOKIT_NETWORK_EXPORT int ppokit_learner_load(PpokitLearner* learner, const char* trainingFile)
{
    std::ifstream in(trainingFile);
    std::string tag;
    if (in >> tag >> learner->updates && tag == StateTag)
    {
        return 0;
    }
    learner->error = std::string(trainingFile) + ": not a recording state";
    return 1;
}

PPOKIT_NETWORK_EXPORT uint64_t ppokit_learner_updates(const PpokitLearner* learner) { return learner->updates; }
PPOKIT_NETWORK_EXPORT const char* ppokit_learner_error(const PpokitLearner* learner) { return learner->error.c_str(); }
PPOKIT_NETWORK_EXPORT void ppokit_learner_destroy(PpokitLearner* learner) { delete learner; }

#if defined(PPOKIT_TEST_BATCH_FUNCTIONS)
PPOKIT_NETWORK_EXPORT int ppokit_learner_decide_all(PpokitLearner* learner, const float* const* /*observations*/,
    float* const* actions, double* logProbabilities, double* values)
{
    learner->calls << "decide_all " << Environments << '\n';
    for (std::uint32_t environment = 0; environment < Environments; ++environment)
    {
        for (std::uint32_t index = 0; index < ActionSize; ++index)
        {
            actions[environment][index] = 0.F;
        }
        logProbabilities[environment] = 0.0;
        values[environment] = 0.0;
    }
    return 0;
}

PPOKIT_NETWORK_EXPORT int ppokit_learner_value_all(PpokitLearner* learner, uint32_t count,
    const uint32_t* environments, const float* const* /*observations*/, double* values)
{
    learner->calls << "value_all";
    for (std::uint32_t index = 0; index < count; ++index)
    {
        learner->calls << ' ' << environments[index];
        values[index] = 0.0;
    }
    learner->calls << '\n';
    return 0;
}
#endif

} // extern "C"
