# Algorithms and computation

[Documentation](../README.md) › Reference

How a learning algorithm plugs into PPOStudio, and what all of them share.

## The parts

| Part | Where |
|---|---|
| The two interfaces, `SingleAgentAlgorithm` and `TeamAlgorithm` | [algorithm.hpp](../../PPOKit/engine/ppokit/algorithms/algorithm.hpp) |
| The table of the algorithms | [registry.hpp](../../PPOKit/engine/ppokit/algorithms/registry.hpp) |
| PPO, MAPPO and DQN | [ppo_algorithm.hpp](../../PPOKit/engine/ppokit/algorithms/ppo_algorithm.hpp), [mappo_algorithm.hpp](../../PPOKit/engine/ppokit/algorithms/mappo_algorithm.hpp), [dqn_algorithm.hpp](../../PPOKit/engine/ppokit/algorithms/dqn_algorithm.hpp) |
| The blocks of `network.json`, their gradients, and Adam | [graph](../../PPOKit/engine/ppokit/graph) |

The command line and the library for a host program collect steps and call `Update` through these interfaces. They know the
algorithm only to name its settings and its metrics. Whatever the algorithm, a policy is the actor of `network.json`, in the same file format.

## Add an algorithm

1. Declare its name in `TrainingAlgorithms` and its parameters in the schema of `training.json`
   ([train_schema.hpp](../../PPOKit/engine/ppokit/schema/train_schema.hpp)). A catalog like
   [dqn_settings.hpp](../../PPOKit/engine/ppokit/core/dqn_settings.hpp) gives the reading, the ranges and the messages.
2. Write a class that implements one of the two interfaces. Build its networks from the blocks of the graph: the vectors, the threads and
   the checks come with them. A failed `Update` must leave the last good networks.
3. Add its line to the table of `registry.hpp`.
4. Give its metrics their names in the journal ([run_log.cpp](../../PPOKit/src/runtime/run_log.cpp)) and their help in Studio
   ([ppo_help.cpp](../../Studio/editor/training/ppo_help.cpp)).
5. Test one update against the formulas of its paper, computed apart in double precision, as
   [dqn_tests.cpp](../../PPOKit/tests/graph/dqn_tests.cpp) does; then a resumed training, a failed update and the refusals.

An algorithm that is absent from `training.json` changes nothing: a file without `"algorithm"` trains with PPO, or MAPPO for a team.

## DQN

One agent, one choice in a list (one `categorical` head), no memory block (`gru`, `lstm`) and no running normalisation of the
observations. The outputs of the head are the values of the actions. The targets are those of
[Mnih et al., 2015](https://doi.org/10.1038/nature14236), or of Double DQN
([van Hasselt et al., 2016](https://arxiv.org/abs/1509.06461), the default).

`"loss"` says what an error of the network costs. Up to an error of 1, both choices are the same: half its square.

- `"huber"`, the default: beyond 1, the cost grows straight, so the gradient no longer grows with the error.
- `"squared"`: always half the square. The gradient follows the error, until `max_gradient_norm` (10 by default, 0 for no limit)
  scales it down.

Try `"squared"` when the metric `action_value_mean` grows without limit and the return stays low.
This is what happens on CartPole-v1 with the settings of [CleanRL](https://docs.cleanrl.dev/rl-algorithms/dqn/), which
uses the squared loss (without the half: twice our loss and gradient, which Adam almost cancels when `max_gradient_norm` is 0). Mean return of the last 100 training episodes after 500,000 steps, 10 trainings each: 9.6 with `"huber"`, 492.5 with
`"squared"`, 488.7 published. With settings close to the defaults of PPOStudio, for 200,000 steps, we found no
difference between the two (257 and 263, with a deviation near 90): the default stays `"huber"`.

The replay memory is not written in the checkpoints: a resumed training fills it again before it learns as before, so it does not give the numbers of
a training that was never stopped. Observations are shared between consecutive steps, but large pictures still
need memory: `replay_steps` x the size of an observation x 4 bytes. The memory holds weighted rewards: after a change of a reward weight
during a training, DQN still learns from the old weights until these steps have left the memory. PPO and MAPPO switch at once.

## The processor

The loops of the blocks and of Adam have three versions: plain (SSE2 on x64), AVX2 and AVX-512. The best one the processor has is chosen when the
library loads. All three give **the same numbers, bit for bit**, with any number of threads: a model does not depend on the
machine's vectors. To test or measure a lower version, start the program with the environment variable `PPOKIT_SIMD` set to `avx2` or
`baseline`.

For this, a kernel never fuses a multiply and an add, and sums in the same order in every version. Keep it so:
`PPOKitKernelsTests` compares them.

<!-- SPDX-FileCopyrightText: 2026 benoitfragit
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
