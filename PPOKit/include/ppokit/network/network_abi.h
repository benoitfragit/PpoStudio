// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file include/ppokit/network/network_abi.h
 * @brief Stable C API of a network DLL: the networks of one project, for inference and
 *        for training, whatever computes them inside.
 * @details Declarative single-agent tasks share ppokit_graph_network. Native backends
 * can also expose this ABI for a fixed task. A client sees
 * only plain C types, so any compiler or language can load it. Every buffer belongs to
 * the caller; a call never allocates on the caller's behalf. Functions return 0 on
 * success; on failure the handle's `error` function explains.
 *
 * For a shared graph module, info.backend is PPOKIT_GRAPH_DYNAMIC_BACKEND and its dimensions
 * and task pointer are unset. The client binds a validated task and passes its semantic hash
 * to ppokit_graph_policy_open or ppokit_graph_learner_create (ppokit_graph_team_policy_open or
 * ppokit_graph_team_learner_create for a team task). The module validates the hash before
 * opening a handle; all subsequent calls use the ordinary single-agent (or team) ABI.
 *
 * Inference with a fixed-task module, in a few lines:
 * @code
 * PpokitPolicy* policy = ppokit_policy_open("projects/T6", "projects/T6/checkpoints/policy.ppokit", error, sizeof error);
 * ppokit_policy_reset(policy);                         // at the start of each episode
 * ppokit_policy_act(policy, observation, action, 1);   // 1: deterministic (the mean)
 * ppokit_policy_close(policy);
 * @endcode
 *
 * Training: decide, step the environment, append, and update when the rollout is full
 * (environment 0 is the only one of a learner that collects from a single environment):
 * @code
 * PpokitLearner* learner = ppokit_learner_create("projects/T6", 0, error, sizeof error);
 * ppokit_learner_decide(learner, 0, observation, action, &logProbability, &value);
 * ... environment step ...
 * ppokit_learner_append(learner, 0, &transition);
 * if (ppokit_learner_full(learner)) ppokit_learner_update(learner, &statistics);
 * @endcode
 *
 * Several environments: a learner may collect from several environments stepped together
 * (training.json "ppo": {"environments": N}); ppokit_learner_environments says how many, 1
 * for a learner that follows a single one. At each step the host decides for environment 0,
 * then 1... (the sampling draws in that order), steps them all, then appends one transition
 * per environment in the same order. A rollout holds as many transitions as with one
 * environment, shared equally, and no advantage trace crosses two environments.
 *
 * A team (agentCapacity above 1, e.g. MAPPO with a centralized critic) exports the
 * ppokit_team_* functions instead: the learner chooses the actions of every present agent
 * at once, then observes the step that followed and updates by itself when its rollout is
 * full. Buffers have agentCapacity rows, as the environment ABI lays them out; `available`
 * says which rows hold a present agent. How the critic is fed stays inside the learner.
 * The host gives one buffer per environment (ppokit_team_learner_environments of them, in
 * environment order): a team learner of a single environment reads the first of each.
 * @code
 * PpokitTeamLearner* learner = ppokit_team_learner_create("projects/BluePatrol", 0, error, sizeof error);
 * ppokit_team_learner_act(learner, &observations, &available, &actions, 0);
 * ... environment step: observations, available, rewards, end ...
 * ppokit_team_learner_observe(learner, &observations, &available, &rewards, &end, &updated);
 * if (updated) ppokit_team_learner_statistics(learner, &statistics);
 * @endcode
 * A host that resets the environments without their episodes having ended (between two
 * rollouts, for a curriculum stage) says so with ppokit_team_learner_restart_episode.
 */
#ifndef PPOKIT_NETWORK_ABI_H
#define PPOKIT_NETWORK_ABI_H

#include "ppokit/abi/step_end.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief ABI version; a client refuses a DLL of another one.
 * @details Version 3: a team learner also exports ppokit_team_learner_restart_episode.
 * Version 4: a learner says how many environments it collects from (ppokit_learner_environments,
 * ppokit_team_learner_environments); decide, value and append name their environment; a team
 * learner's act and observe take one buffer per environment.
 * Version 5: networks may keep a memory of the earlier steps of an episode (a gru block). A
 * host says when an episode starts: ppokit_policy_reset and ppokit_team_policy_reset before
 * the first step of each episode a policy plays, ppokit_learner_restart_episode when it
 * abandons the episodes a learner was following (a learner sees the other episode ends in
 * the steps it is given). Networks without memory accept these calls and do nothing.
 * Version 6: PpokitUpdateStatistics also reports the optimizer (gradient norms, learning
 * rates, entropy coefficient), value clipping and the normalization statistics.
 */
#define PPOKIT_NETWORK_ABI 6u

/**
 * @brief Shared graph module with contract-checked creation functions (version 2: also the
 *        team policy and learner of a team task).
 */
#define PPOKIT_GRAPH_DYNAMIC_BACKEND "graph/dynamic/2"

#if defined(_WIN32)
#define PPOKIT_NETWORK_EXPORT __declspec(dllexport)
#else
#define PPOKIT_NETWORK_EXPORT __attribute__((visibility("default")))
#endif

/** @brief What the DLL computes. */
typedef struct PpokitNetworkInfo
{
    uint32_t abi;
    /** @brief 1: the ppokit_policy_* and ppokit_learner_* functions; above 1: ppokit_team_*. */
    uint32_t agentCapacity;
    /** @brief Values of one agent's observation. */
    uint32_t observationSize;
    /** @brief Values of one agent's action. */
    uint32_t actionSize;
    /** @brief Task name of task.json. */
    const char* task;
    /** @brief Engine inside, e.g. "graph" (PPOKit graph engine) or "rltools". */
    const char* backend;
} PpokitNetworkInfo;

/** @brief One step of experience, in the caller's memory. */
typedef struct PpokitTransition
{
    /** @brief observationSize values, as given to ppokit_learner_decide. */
    const float* observation;
    /** @brief actionSize values, as ppokit_learner_decide wrote them. */
    const float* action;
    double logProbability;
    double value;
    /** @brief Total (weighted) reward of the step. */
    double reward;
    /** @brief Continuing step: critic value at the next decision, after begin_step.
     * Truncation: value at the final observation before reset. Ignored on termination. */
    double nextValue;
    uint32_t end;
} PpokitTransition;

/** @brief Diagnostics of one update. */
typedef struct PpokitUpdateStatistics
{
    uint64_t updates;
    double policyLoss;
    double valueLoss;
    double entropy;
    double approximateKl;
    double clipFraction;
    double explainedVariance;
    uint64_t actorKlSkips;
    /* A team learner's diagnostics (0 for a single agent). */
    /** @brief Mean |advantage| of the learnable rows, before normalization. */
    double advantageAbsMean;
    /** @brief Mean standard deviation of the actions after the update. */
    double actionStdMean;
    uint64_t learnableRows;
    uint64_t criticRows;
    /* Optimizer diagnostics (version 6), the same definitions for PPO and MAPPO. */
    /** @brief Mean global L2 norm of the actor gradients before clipping, over the minibatches. */
    double actorGradientNorm;
    /** @brief Mean global L2 norm of the critic gradients before clipping (0 when one loss trains both). */
    double criticGradientNorm;
    /** @brief Learning rates the update stepped with (0 when the learner does not report them). */
    double actorLearningRate;
    double criticLearningRate;
    /** @brief Entropy coefficient the update used (its schedule applied). */
    double entropyCoefficient;
    /** @brief Fraction of the critic samples held by value clipping (0 without it). */
    double valueClipFraction;
    /** @brief Value target statistics (0 and 1 without value normalization). */
    double valueMean;
    double valueDeviation;
    /** @brief Policy shift caused by publishing new observation statistics (0 without running normalization). */
    double normalizationKl;
} PpokitUpdateStatistics;

/** @brief PPO settings a team learner trains with (its own settings file). */
typedef struct PpokitTeamSettings
{
    double gamma;
    double lambda;
    double clip;
    double entropyCoefficient;
    uint32_t epochs;
    uint32_t minibatch;
    /* Version 6. A learner without these options may leave them: the host presets their defaults
       (constant schedules, no value normalization, entropyScheduleUpdates 1000, rate bounds 1e-6 and 1e-2). */
    /** @brief Entropy schedule: 0 constant, 1 linear, 2 exponential. */
    uint32_t entropySchedule;
    /** @brief Value normalization: 0 none, 1 running. */
    uint32_t valueNormalization;
    double finalEntropyCoefficient;
    uint64_t entropyScheduleUpdates;
    double valueClip;
    /** @brief Actor learning rate schedule: 0 constant, 1 KL-adaptive, within the two bounds. */
    uint32_t learningRateSchedule;
    double minimumActorLearningRate;
    double maximumActorLearningRate;
} PpokitTeamSettings;

/** @brief Activity of one block of a network during a probed update. */
typedef struct PpokitBlockProbe
{
    /** @brief "actor" or "critic". Strings stay valid until the learner's next call. */
    const char* network;
    const char* block;
    const char* type;
    uint64_t samples;
    double mean;
    double deviation;
    double minimum;
    double maximum;
    double deadShare;
    double saturatedShare;
    int hasGradient;
    double gradientNorm;
} PpokitBlockProbe;

typedef struct PpokitPolicy PpokitPolicy;
typedef struct PpokitLearner PpokitLearner;
typedef struct PpokitTeamPolicy PpokitTeamPolicy;
typedef struct PpokitTeamLearner PpokitTeamLearner;
/** @brief Plays some environments of a learner's rollout without learning (see "Collecting apart"). */
typedef struct PpokitCollector PpokitCollector;

/** @brief Bytes of a library, read-only: valid until the next call on the handle that gave them. */
typedef struct PpokitBytes
{
    const void* data;
    size_t size;
} PpokitBytes;

/** @brief Shared graph export ppokit_graph_policy_open; expectedContract is the task semantic hash. */
typedef PpokitPolicy* (*PpokitGraphPolicyOpen)(const char* project, const char* policyFile,
    uint64_t expectedContract, char* error, size_t errorSize);
/** @brief Shared graph export ppokit_graph_learner_create; expectedContract is the task semantic hash. */
typedef PpokitLearner* (*PpokitGraphLearnerCreate)(const char* project, uint64_t seed,
    uint64_t expectedContract, char* error, size_t errorSize);
/** @brief Shared graph export ppokit_graph_team_policy_open, for a team task. */
typedef PpokitTeamPolicy* (*PpokitGraphTeamPolicyOpen)(const char* project, const char* policyFile,
    uint64_t expectedContract, char* error, size_t errorSize);
/** @brief Shared graph export ppokit_graph_team_learner_create, for a team task. */
typedef PpokitTeamLearner* (*PpokitGraphTeamLearnerCreate)(const char* project, uint64_t seed,
    uint64_t expectedContract, char* error, size_t errorSize);

/**
 * @brief Optional single-agent shared graph extension v1. Resolve all three symbols
 * together. ABI 6 modules without them continue to train without probes.
 * ppokit_learner_set_probe_interval_v1 selects one-based absolute update multiples
 * (every = 10 selects 10, 20, ... including resumed updates, zero disables probing).
 * ppokit_learner_probe_count_v1 returns zero before a successful scheduled update.
 * ppokit_learner_probe_v1 reads one block by index, actor first. Its strings remain
 * valid across reads until update, successful load, reconfiguration or destruction.
 * Concurrent count and read calls on one learner require distinct output buffers.
 * Wait for all readers before other calls on that learner, including access to the
 * shared last error. Keep mutations exclusive while using borrowed strings.
 */
typedef int (*PpokitSetProbeIntervalV1)(PpokitLearner* learner, uint32_t every);
typedef uint32_t (*PpokitProbeCountV1)(const PpokitLearner* learner);
typedef int (*PpokitReadProbeV1)(const PpokitLearner* learner, uint32_t index, PpokitBlockProbe* output);

/**
 * Optional shared graph team extension v1. Resolve both symbols together. Calls on
 * a learner are exclusive. ppokit_team_set_diagnostics_v1 takes comma-delimited
 * slot labels (empty for unknown) between rollouts. Zero disables. The string
 * from ppokit_team_diagnostics_v1 is empty without a sample and otherwise a
 * ppokit.team-diagnostics/1 JSON object valid until the next learner call.
 */
typedef int (*PpokitSetTeamDiagnosticsV1)(PpokitTeamLearner* learner, uint32_t every,
    const char* roles, const char* identities);
typedef int (*PpokitTeamDiagnosticsV1)(PpokitTeamLearner* learner, const char** result);

/**
 * @brief Optional shared graph export ppokit_graph_collector_create, for one agent or a team:
 *        the networks of a project, made to collect the steps of `environments` environments.
 * @details The project must ask for one generator per environment (training.json "random":
 * "per_environment"). expectedContract is the task semantic hash.
 */
typedef PpokitCollector* (*PpokitGraphCollectorCreate)(const char* project, uint32_t environments,
    uint64_t expectedContract, char* error, size_t errorSize);

/** @brief Fills `info`; never fails. */
PPOKIT_NETWORK_EXPORT void ppokit_network_info(PpokitNetworkInfo* info);

/**
 * @brief Opens a policy for inference.
 * @param project Folder of task.json and network.json (the networks' structure).
 * @param policyFile policy.ppokit (or a training checkpoint) holding the weights.
 * @param error Receives the reason on failure; may be NULL.
 * @param errorSize Bytes of `error`; a longer message is cut to fit.
 * @return The policy, or NULL with the reason in `error`.
 */
PPOKIT_NETWORK_EXPORT PpokitPolicy* ppokit_policy_open(const char* project, const char* policyFile, char* error,
    size_t errorSize);
/**
 * @brief Writes actionSize values: the mean when `deterministic`, else a sample.
 * @details The values of the network, before any "map" of task.json. With "map": "tanh" the caller turns
 * them into commands within the bounds, low + (high - low) * (tanh(value) + 1) / 2, as
 * ppokit/schema/action_commands.hpp does for ppokit-run and Studio.
 */
PPOKIT_NETWORK_EXPORT int ppokit_policy_act(PpokitPolicy* policy, const float* observation, float* action,
    int deterministic);
/**
 * @brief An episode starts: the next ppokit_policy_act is its first step.
 * @details A policy with a memory (a gru block) continues from one step to the next: this
 * clears the memory, as the learner did at each episode start. Call it before the first step
 * of every episode; a policy without memory does nothing.
 */
PPOKIT_NETWORK_EXPORT int ppokit_policy_reset(PpokitPolicy* policy);
PPOKIT_NETWORK_EXPORT const char* ppokit_policy_error(const PpokitPolicy* policy);
PPOKIT_NETWORK_EXPORT void ppokit_policy_close(PpokitPolicy* policy);

/**
 * @brief Creates a learner with new networks, PPO settings from training.json.
 * @param project Folder of task.json, network.json and training.json.
 * @param seed 0 for the seed of training.json, else this one.
 * @param error Receives the reason on failure; may be NULL.
 * @param errorSize Bytes of `error`; a longer message is cut to fit.
 */
PPOKIT_NETWORK_EXPORT PpokitLearner* ppokit_learner_create(const char* project, uint64_t seed, char* error,
    size_t errorSize);
/**
 * @brief Environments the learner collects from at each step (training.json "environments");
 *        1 for a learner that follows a single environment.
 */
PPOKIT_NETWORK_EXPORT uint32_t ppokit_learner_environments(const PpokitLearner* learner);
/**
 * @brief Samples an action; writes its log-probability and the critic value.
 * @param learner The learner.
 * @param environment Environment the observation comes from (below ppokit_learner_environments).
 * @param observation The observation (observationSize values).
 * @param action Receives the sampled action (actionSize values), before any "map", as ppokit_policy_act: what
 *        the caller gives back to the learner is this value, what it gives to the environment is the command.
 * @param logProbability Receives its log-probability.
 * @param value Receives the critic value of the observation.
 */
PPOKIT_NETWORK_EXPORT int ppokit_learner_decide(PpokitLearner* learner, uint32_t environment,
    const float* observation, float* action, double* logProbability, double* value);
/** @brief Critic value of an observation of `environment`. */
PPOKIT_NETWORK_EXPORT int ppokit_learner_value(PpokitLearner* learner, uint32_t environment,
    const float* observation, double* value);
/**
 * @brief Stores one step of `environment`; fails when the rollout is full (update first).
 * @details The environments append in turn at each step, environment 0 first; a step appended
 * out of turn fails.
 */
PPOKIT_NETWORK_EXPORT int ppokit_learner_append(PpokitLearner* learner, uint32_t environment,
    const PpokitTransition* transition);
/**
 * @brief The host abandoned the episodes in progress: it reset its environments without
 *        their episodes having ended (between two rollouts, for a curriculum stage).
 * @details A learner whose networks keep a memory clears it for every environment, so that
 * the new episodes do not continue the abandoned ones, and fails during a rollout (the steps
 * already collected would run into the new episodes); another learner does nothing. The
 * episodes that end in a step given to ppokit_learner_append need no call.
 */
PPOKIT_NETWORK_EXPORT int ppokit_learner_restart_episode(PpokitLearner* learner);
/** @brief 1 when the rollout is full: time to update. */
PPOKIT_NETWORK_EXPORT int ppokit_learner_full(const PpokitLearner* learner);
/** @brief One PPO update on the rollout, which is then emptied. */
PPOKIT_NETWORK_EXPORT int ppokit_learner_update(PpokitLearner* learner, PpokitUpdateStatistics* statistics);
/** @brief Saves training state and/or policy; NULL skips a file. Training requires an empty rollout. */
PPOKIT_NETWORK_EXPORT int ppokit_learner_save(PpokitLearner* learner, const char* trainingFile, const char* policyFile);
/** @brief Resumes from a training state saved by the same networks. */
PPOKIT_NETWORK_EXPORT int ppokit_learner_load(PpokitLearner* learner, const char* trainingFile);
/** @brief Updates made, including those of a resumed state. */
PPOKIT_NETWORK_EXPORT uint64_t ppokit_learner_updates(const PpokitLearner* learner);
PPOKIT_NETWORK_EXPORT const char* ppokit_learner_error(const PpokitLearner* learner);
PPOKIT_NETWORK_EXPORT void ppokit_learner_destroy(PpokitLearner* learner);

/* ---- Optional functions --------------------------------------------------------------- */
/* A library may leave these out (the ABI version is the same with and without them): a host
   looks each one up and does without the ones it does not find. */

/**
 * @brief Optional. Threads the following updates of the learner may compute on, the caller's
 *        included: 1 for the calling thread alone (as before any call), 0 for one per processor.
 * @details The threads change the time an update takes and nothing it computes: weights,
 * optimizer states and statistics are the same, bit for bit, whatever their number.
 */
PPOKIT_NETWORK_EXPORT int ppokit_learner_set_threads(PpokitLearner* learner, uint32_t threads);
/**
 * @brief Optional. ppokit_learner_decide for every environment at once, environment 0 first:
 *        the same actions, log-probabilities and values as the calls in turn, bit for bit (the
 *        sampling draws in environment order), from one pass of the networks.
 * @param learner The learner.
 * @param observations, actions One buffer per environment (ppokit_learner_environments of them).
 * @param logProbabilities, values One value per environment.
 */
PPOKIT_NETWORK_EXPORT int ppokit_learner_decide_all(PpokitLearner* learner, const float* const* observations,
    float* const* actions, double* logProbabilities, double* values);
/**
 * @brief Optional. ppokit_learner_value for `count` observations at once, each of another
 *        environment: the same values as the calls in turn, bit for bit.
 * @param learner The learner.
 * @param count Number of observations.
 * @param environments The environment of each observation.
 * @param observations One observation per entry.
 * @param values Receives `count` values.
 */
PPOKIT_NETWORK_EXPORT int ppokit_learner_value_all(PpokitLearner* learner, uint32_t count,
    const uint32_t* environments, const float* const* observations, double* values);

/* ---- Team (agentCapacity above 1) ---------------------------------------------------- */

/** @brief Opens a team policy for inference (deterministic actions). */
PPOKIT_NETWORK_EXPORT PpokitTeamPolicy* ppokit_team_policy_open(const char* project, const char* policyFile,
    char* error, size_t errorSize);
/** @brief Writes the actions of the present agents (agentCapacity x actionSize; absent rows 0). */
PPOKIT_NETWORK_EXPORT int ppokit_team_policy_act(PpokitTeamPolicy* policy, const float* observations,
    const uint8_t* available, float* actions);
/**
 * @brief An episode starts: the next ppokit_team_policy_act is its first step (see
 *        ppokit_policy_reset). A team policy without memory does nothing.
 */
PPOKIT_NETWORK_EXPORT int ppokit_team_policy_reset(PpokitTeamPolicy* policy);
PPOKIT_NETWORK_EXPORT const char* ppokit_team_policy_error(const PpokitTeamPolicy* policy);
PPOKIT_NETWORK_EXPORT void ppokit_team_policy_close(PpokitTeamPolicy* policy);

/**
 * @brief Creates a team learner with new networks, settings from the project.
 * @param project Folder of task.json, network.json and training.json.
 * @param seed 0 for the seed of the project, else this one.
 * @param error Receives the reason on failure; may be NULL.
 * @param errorSize Bytes of `error`; a longer message is cut to fit.
 */
PPOKIT_NETWORK_EXPORT PpokitTeamLearner* ppokit_team_learner_create(const char* project, uint64_t seed,
    char* error, size_t errorSize);
/**
 * @brief Environments the learner collects from at each step (see the file comment); 1 for a
 *        learner that follows a single environment.
 */
PPOKIT_NETWORK_EXPORT uint32_t ppokit_team_learner_environments(const PpokitTeamLearner* learner);
/**
 * @brief Actions of the present agents. `deterministic` 0: sampled, and the step awaits its
 *        observation; 1: the means, nothing recorded (only between two updates' rollouts).
 * @param learner The learner.
 * @param observations, available, actions One buffer per environment, in environment order.
 * @param deterministic 0 to sample, 1 for the means (see above).
 */
PPOKIT_NETWORK_EXPORT int ppokit_team_learner_act(PpokitTeamLearner* learner, const float* const* observations,
    const uint8_t* const* available, float* const* actions, int deterministic);
/**
 * @brief Records the step after the sampled actions: next decision observations and availability (after
 *        begin_step for a continuing episode, before reset at an episode boundary),
 *        each agent's reward, the team's end. Updates when the rollout is full.
 * @param learner The learner.
 * @param observations, available, rewards One buffer per environment, in environment order.
 * @param ends The end of each environment's team.
 * @param updated Receives 1 when an update was made.
 */
PPOKIT_NETWORK_EXPORT int ppokit_team_learner_observe(PpokitTeamLearner* learner,
    const float* const* observations, const uint8_t* const* available, const double* const* rewards,
    const uint32_t* ends, int* updated);
/**
 * @brief The host abandoned the episodes in progress: it reset its environments between two
 *        rollouts (a curriculum stage that rebuilds the world, possibly with another team).
 * @details The learner forgets the episodes it was following: the next ppokit_team_learner_act
 * opens new ones, whose present agents are their teams. Without this call the learner would
 * read a new episode as the continuation of the abandoned one. Only between two rollouts
 * (right after an update, or before the first step): fails while a rollout is being
 * collected, whose steps would otherwise join two episodes without an end between them.
 */
PPOKIT_NETWORK_EXPORT int ppokit_team_learner_restart_episode(PpokitTeamLearner* learner);
/** @brief Diagnostics of the last update. */
PPOKIT_NETWORK_EXPORT int ppokit_team_learner_statistics(const PpokitTeamLearner* learner,
    PpokitUpdateStatistics* statistics);
/** @brief The PPO settings the learner trains with, for the run journal. */
PPOKIT_NETWORK_EXPORT int ppokit_team_learner_settings(const PpokitTeamLearner* learner, PpokitTeamSettings* settings);
/** @brief Blocks probed during the last update: 0 when the learner did not probe it (its own rhythm). */
PPOKIT_NETWORK_EXPORT uint32_t ppokit_team_learner_probe_count(const PpokitTeamLearner* learner);
/** @brief Probe `index` (below the count) of the last update. */
PPOKIT_NETWORK_EXPORT int ppokit_team_learner_probe(const PpokitTeamLearner* learner, uint32_t index,
    PpokitBlockProbe* probe);
/** @brief Saves the training state (resumable) and/or the policy; NULL skips a file. Between rollouts only. */
PPOKIT_NETWORK_EXPORT int ppokit_team_learner_save(PpokitTeamLearner* learner, const char* trainingFile,
    const char* policyFile);
/** @brief Resumes from a training state saved by the same networks. */
PPOKIT_NETWORK_EXPORT int ppokit_team_learner_load(PpokitTeamLearner* learner, const char* trainingFile);
PPOKIT_NETWORK_EXPORT uint64_t ppokit_team_learner_updates(const PpokitTeamLearner* learner);
PPOKIT_NETWORK_EXPORT const char* ppokit_team_learner_error(const PpokitTeamLearner* learner);
PPOKIT_NETWORK_EXPORT void ppokit_team_learner_destroy(PpokitTeamLearner* learner);
/** @brief Optional (see ppokit_learner_set_threads): the threads of a team learner's updates. */
PPOKIT_NETWORK_EXPORT int ppokit_team_learner_set_threads(PpokitTeamLearner* learner, uint32_t threads);

/* ---- Collecting apart from learning (optional) --------------------------------------- */
/* All of these functions or none, for the agent count of the task. They need training.json
   "random": "per_environment": the steps of an environment then depend on this environment
   alone, whoever plays it, and a learner that merges the segments of several collectors is, bit
   for bit, the learner that collected everything itself. One update:

     ppokit_learner_snapshot(learner, first, count, &snapshot);        for each collector
     ppokit_collector_load(collector, snapshot.data, snapshot.size);   (maybe on another computer)
     while (!ppokit_collector_full(collector)) {
         ppokit_collector_act(collector, observations, available, actions);
         ... every environment steps ...
         ppokit_collector_observe(collector, observations, available, rewards, ends);
     }
     ppokit_collector_segment(collector, &segment);
     ppokit_learner_merge(learner, segments, segmentCount);            every environment once
     ppokit_learner_update(learner, &statistics);

   A team uses ppokit_team_learner_snapshot, _merge and _update, then ppokit_team_learner_statistics.
   Collectors are independent of each other: each may run on its own thread. */

/**
 * @brief Starts a collection from a snapshot; what was being collected is forgotten.
 * @details Fails, the collector unchanged, for damaged bytes, for other networks and for
 * another number of environments than the collector was made for.
 */
PPOKIT_NETWORK_EXPORT int ppokit_collector_load(PpokitCollector* collector, const void* snapshot, size_t size);
/**
 * @brief The host reset its environments: every episode starts at the next act (see
 *        ppokit_team_learner_restart_episode). After a load, before its first act.
 */
PPOKIT_NETWORK_EXPORT int ppokit_collector_restart_episode(PpokitCollector* collector);
/**
 * @brief Samples the actions of every environment of the collector.
 * @param collector The collector.
 * @param observations One buffer per environment: agentCapacity rows of observations.
 * @param available One buffer per environment, the present agents; unused for a single agent (may be NULL).
 * @param actions One buffer per environment, receives agentCapacity rows of actions (absent rows 0).
 */
PPOKIT_NETWORK_EXPORT int ppokit_collector_act(PpokitCollector* collector, const float* const* observations,
    const uint8_t* const* available, float* const* actions);
/**
 * @brief Records the step every environment made after the actions.
 * @details The buffers are those of ppokit_team_learner_observe: next decision observations and
 * availability (after begin_step for a continuing episode, before the reset at its end),
 * agentCapacity rewards and one end per environment. A failed act or observe ends the
 * collection: load a snapshot to start another.
 */
PPOKIT_NETWORK_EXPORT int ppokit_collector_observe(PpokitCollector* collector, const float* const* observations,
    const uint8_t* const* available, const double* const* rewards, const uint32_t* ends);
/** @brief 1 when every environment has played its steps: time for ppokit_collector_segment. */
PPOKIT_NETWORK_EXPORT int ppokit_collector_full(const PpokitCollector* collector);
/** @brief The steps collected, for the learner; fails before the collection is full. */
PPOKIT_NETWORK_EXPORT int ppokit_collector_segment(PpokitCollector* collector, PpokitBytes* segment);
PPOKIT_NETWORK_EXPORT const char* ppokit_collector_error(const PpokitCollector* collector);
PPOKIT_NETWORK_EXPORT void ppokit_collector_destroy(PpokitCollector* collector);

/**
 * @brief What a collector needs to play environments `first` to `first + count - 1` for the
 *        next rollout. Between two rollouts only.
 */
PPOKIT_NETWORK_EXPORT int ppokit_learner_snapshot(PpokitLearner* learner, uint32_t first, uint32_t count,
    PpokitBytes* snapshot);
/**
 * @brief Takes the segments that hold, together, every environment once, in any order. The
 *        rollout is then full: ppokit_learner_update learns from it.
 * @details Fails, the learner unchanged, when one segment is damaged, comes from other networks
 * or another policy than the learner's present one, or when an environment is missing or given twice.
 */
PPOKIT_NETWORK_EXPORT int ppokit_learner_merge(PpokitLearner* learner, const PpokitBytes* segments, uint32_t count);
/** @brief ppokit_learner_snapshot of a team learner. */
PPOKIT_NETWORK_EXPORT int ppokit_team_learner_snapshot(PpokitTeamLearner* learner, uint32_t first, uint32_t count,
    PpokitBytes* snapshot);
/** @brief ppokit_learner_merge of a team learner; ppokit_team_learner_update follows. */
PPOKIT_NETWORK_EXPORT int ppokit_team_learner_merge(PpokitTeamLearner* learner, const PpokitBytes* segments,
    uint32_t count);
/** @brief The update of a merged rollout; its results are read as after ppokit_team_learner_observe. */
PPOKIT_NETWORK_EXPORT int ppokit_team_learner_update(PpokitTeamLearner* learner);

#ifdef __cplusplus
}
#endif

#endif /* PPOKIT_NETWORK_ABI_H */
