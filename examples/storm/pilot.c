/* SPDX-FileCopyrightText: 2026 benoitfragit
   SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 */
/* The trained pilot in C99. agent.h comes from: ppokit-run export */
#define POLICY_IMPLEMENTATION
#include "agent.h"

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif

/* One decision. The memory of the pilot is state->memory: 64 numbers. */
EXPORT int steer(policy_state* state, const float seen[POLICY_OBSERVATION_SIZE])
{
    float action[POLICY_ACTION_SIZE];
    return policy_act(state, seen, action) == POLICY_OK ? (int)action[0] : 1; /* 1: straight ahead */
}
