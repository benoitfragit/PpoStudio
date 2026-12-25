/* SPDX-FileCopyrightText: 2026 benoitfragit
   SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 */
/**
 * @file agent_abi.h
 * @brief The C functions of ppokit_graph_network behind ppokit::host::Agent. Not a public interface: agent.cpp calls them.
 * @details No exception and no memory crosses them. A call that can fail returns a PpokitHostStatus and
 *          keeps its message for ppokit_host_error(), on the thread of the call.
 */
#pragma once

#include <stddef.h>
#include <stdint.h>

#if !defined(_WIN32)
#define PPOKIT_HOST_FUNCTION __attribute__((visibility("default")))
#elif defined(PPOKIT_HOST_BUILD)
#define PPOKIT_HOST_FUNCTION __declspec(dllexport)
#else
#define PPOKIT_HOST_FUNCTION __declspec(dllimport)
#endif

#if defined(__cplusplus)
extern "C" {
#endif

/** @brief Which exception agent.cpp throws. */
typedef enum PpokitHostStatus
{
    PPOKIT_HOST_OK = 0,
    PPOKIT_HOST_INVALID_ARGUMENT = 1,
    PPOKIT_HOST_LOGIC_ERROR = 2,
    PPOKIT_HOST_RUNTIME_ERROR = 3,
    PPOKIT_HOST_NO_MEMORY = 4
} PpokitHostStatus;

/** @brief ppokit::host::AgentOptions; the texts are UTF-8. */
typedef struct PpokitHostOptions
{
    char const* project;
    char const* control;
    uint64_t updates;
    uint64_t saveEvery;
    int32_t learn;
    int32_t resume;
} PpokitHostOptions;

typedef struct PpokitHostSizes
{
    size_t observation;
    size_t action;
    size_t rewards;
} PpokitHostSizes;

typedef struct PpokitHostAgent PpokitHostAgent;

PPOKIT_HOST_FUNCTION int ppokit_host_open(PpokitHostOptions const* options, PpokitHostAgent** agent, PpokitHostSizes* sizes);
PPOKIT_HOST_FUNCTION void ppokit_host_close(PpokitHostAgent* agent);
PPOKIT_HOST_FUNCTION int ppokit_host_act(PpokitHostAgent* agent, float const* observation, float* action);
/** @brief `end` is a ppokit::runtime::StepEnd. */
PPOKIT_HOST_FUNCTION int ppokit_host_learn(PpokitHostAgent* agent, double const* rewards, int32_t end,
    float const* nextObservation, int32_t* updated);
PPOKIT_HOST_FUNCTION int ppokit_host_save(PpokitHostAgent* agent);
PPOKIT_HOST_FUNCTION int ppokit_host_finish(PpokitHostAgent* agent);
PPOKIT_HOST_FUNCTION int ppokit_host_learning(PpokitHostAgent const* agent);
PPOKIT_HOST_FUNCTION int ppokit_host_paused(PpokitHostAgent const* agent);
PPOKIT_HOST_FUNCTION uint64_t ppokit_host_updates(PpokitHostAgent const* agent);
/** @brief Writes as many weights as PpokitHostSizes::rewards. */
PPOKIT_HOST_FUNCTION void ppokit_host_weights(PpokitHostAgent const* agent, double* weights);
/** @brief Message of the last failed call of this thread. */
PPOKIT_HOST_FUNCTION char const* ppokit_host_error(void);

#if defined(__cplusplus)
}
#endif
