// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#pragma once
#include "ppokit/environment/environment_abi.h"

/* Optional extension of environment ABI 8. Buffers live for one call and use
   the same agent capacity, observation and action layout as the learning side.
   The game owns its opposing side, scripts, observations, masks and results. */
enum PpokitMatchOperationV1
{
    PPOKIT_MATCH_BEGIN = 1,   /* Before reset. Empty script selects the supplied policy. */
    PPOKIT_MATCH_OBSERVE,     /* Fill observations and availability before a simultaneous step. */
    PPOKIT_MATCH_ACTIONS,     /* Copy opponent actions for the next step. */
    PPOKIT_MATCH_RESULT       /* At episode end. Learner wins +1, draws 0, loses -1. */
};

typedef struct PpokitMatchV1
{
    uint32_t operation;
    uint64_t seed;
    char const* script;
    float* observations;
    uint8_t* available;
    float const* actions;
    int32_t result;
} PpokitMatchV1;

typedef int PpokitMatchFunctionV1(PpokitEnvironment*, PpokitMatchV1*);

#ifdef __cplusplus
/* Include sdk.hpp before using this macro. No exception enters the runner. */
#define PPOKIT_OPPONENT(Class)                                                                                       \
    extern "C" PPOKIT_ENVIRONMENT_EXPORT int ppokit_environment_match_v1(PpokitEnvironment* env, PpokitMatchV1* call) \
    {                                                                                                                \
        return ppokit::environment::sdk::Guarded<Class>(env, [&](Class& self) { self.Match(*call); });              \
    }
#endif
