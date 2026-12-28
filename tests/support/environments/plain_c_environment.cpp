// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file tests/support/environments/plain_c_environment.cpp
 * @brief A library written without the SDK, as before the teacher and the signals: the functions every version asks for.
 * @details With PPOKIT_TEST_PARTIAL_SIGNALS it has one of the three functions of the signals, which is refused.
 */
#include "ppokit/environment/environment_abi.h"

struct PpokitEnvironment
{
    double weight;
};

namespace {
PpokitEnvironment only{1.0};
}

void ppokit_environment_info(PpokitEnvironmentInfo* info) { *info = {PPOKIT_ENVIRONMENT_ABI, 1, 1, 1, 1, 0, 0, 0, "plain_c"}; }
PpokitEnvironment* ppokit_environment_create(char const*, uint64_t, char*, size_t) { return &only; }
int ppokit_environment_reset(PpokitEnvironment*, float* observations, uint8_t* available, float*)
{
    observations[0] = 0.5F;
    available[0] = 1;
    return 0;
}
int ppokit_environment_reset_evaluation(PpokitEnvironment* self, uint32_t, uint32_t, uint32_t, float* observations,
    uint8_t* available, float* world)
{
    return ppokit_environment_reset(self, observations, available, world);
}
int ppokit_environment_begin_step(PpokitEnvironment*, float*, uint8_t*, float*) { return 0; }
int ppokit_environment_episode_metrics(PpokitEnvironment const*, double*) { return 0; }
int ppokit_environment_step(PpokitEnvironment*, float const*, float*, uint8_t*, float*, double*, double*, uint32_t* end)
{
    *end = PPOKIT_STEP_RUNNING;
    return 0;
}
int ppokit_environment_set_learning(PpokitEnvironment*, int) { return 0; }
int ppokit_environment_training_state(PpokitEnvironment const*, char*, size_t, size_t* size)
{
    *size = 0;
    return 0;
}
int ppokit_environment_restore_training_state(PpokitEnvironment*, char const*, size_t) { return 0; }
int ppokit_environment_apply_curriculum_stage(PpokitEnvironment*, char const*, char const*) { return 0; }
int ppokit_environment_set_weights(PpokitEnvironment* self, double const* weights)
{
    self->weight = weights[0];
    return 0;
}
int ppokit_environment_weights(PpokitEnvironment const* self, double* weights)
{
    weights[0] = self->weight;
    return 0;
}
char const* ppokit_environment_error(PpokitEnvironment const*) { return ""; }
void ppokit_environment_destroy(PpokitEnvironment*) {}

#if defined(PPOKIT_TEST_PARTIAL_SIGNALS)
int ppokit_environment_describe_signals_v1(char const*, char*, size_t, size_t* size, char*, size_t)
{
    *size = 0;
    return 0;
}
#endif
