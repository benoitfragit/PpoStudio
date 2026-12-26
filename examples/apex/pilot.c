/* SPDX-FileCopyrightText: 2026 benoitfragit
   SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 */
/* The trained driver in C99. agent.h comes from: ppokit-run export */
#define POLICY_IMPLEMENTATION
#include "agent.h"

static policy_state memory;

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif

EXPORT void start(void) /* at the start of every race */
{
    policy_reset(&memory);
}

EXPORT int steer(const float seen[POLICY_OBSERVATION_SIZE])
{
    float action[POLICY_ACTION_SIZE];
    return policy_act(&memory, seen, action) == POLICY_OK ? (int)action[0] : 3; /* 3: wheel straight */
}
