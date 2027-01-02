# Algorithms and computation

[Documentation](../README.md) › Reference

How a learning algorithm plugs into PPOStudio, and what all of them share.

## The parts

| Part | Where |
|---|---|
| The two interfaces, `SingleAgentAlgorithm` and `TeamAlgorithm` | [algorithm.hpp](../../PPOKit/engine/ppokit/algorithms/algorithm.hpp) |
| The table of the algorithms | [registry.hpp](../../PPOKit/engine/ppokit/algorithms/registry.hpp) |
| PPO, MAPPO, DQN, SAC and imitation | [ppo_algorithm.hpp](../../PPOKit/engine/ppokit/algorithms/ppo_algorithm.hpp), [mappo_algorithm.hpp](../../PPOKit/engine/ppokit/algorithms/mappo_algorithm.hpp), [dqn_algorithm.hpp](../../PPOKit/engine/ppokit/algorithms/dqn_algorithm.hpp), [sac_algorithm.hpp](../../PPOKit/engine/ppokit/algorithms/sac_algorithm.hpp), [imitation_algorithm.hpp](../../PPOKit/engine/ppokit/algorithms/imitation_algorithm.hpp) |
| The replay memory of DQN and SAC | [replay_memory.hpp](../../PPOKit/engine/ppokit/algorithms/replay_memory.hpp) |
| A training that goes on from a copy | [starting_point.hpp](../../PPOKit/engine/ppokit/algorithms/starting_point.hpp) |
| The files imitation learns from | [demonstrations.hpp](../../PPOKit/engine/ppokit/demonstrations/demonstrations.hpp) |
| The blocks of `network.json`, their gradients, and Adam | [graph](../../PPOKit/engine/ppokit/graph) |

The command line and the library for a host program collect steps and call `Update` through these interfaces. They know the
algorithm only to name its settings and its metrics, and, for imitation, to open its demonstrations and to play its teacher. Whatever the algorithm, a policy is the actor of `network.json`, in the same file format.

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
   [dqn_tests.cpp](../../PPOKit/tests/graph/dqn_tests.cpp) , [sac_tests.cpp](../../PPOKit/tests/graph/sac_tests.cpp) and [imitation_tests.cpp](../../PPOKit/tests/graph/imitation_tests.cpp) do; then a resumed training, a failed update and the refusals.

An algorithm that is absent from `training.json` changes nothing: a file without `"algorithm"` trains with PPO, or MAPPO for a team.

`training.json` holds the settings of the algorithm it names, and those of PPO. When Studio saves another choice, the file it replaces is kept beside
it, as `training.sac.json` for SAC: choose SAC again, and its settings are back. `ppokit-run improve` reads them too. Studio does not replace a file it cannot read: it names it, to correct or delete.

An agent goes on only with the algorithm that trained it. Another algorithm starts a new agent, and the former one is archived.

## MAPPO memory and observation statistics

For a team, choose **Network → Critic** and insert **Memory → GRU** or **LSTM** between the critic's features and its
value block. The actor can independently have either kind of memory or none. Keep `team_critic.features` on the
actor block you want the team summary to use. Each agent still plays from its own observation and actor memory.
The critic runs only on the training side.

In **Task → Observations**, edit a team observation group, check **Normalize → Automatic**, save and confirm.
The switch leaves fixed scales, custom options and action masks alone. Feed the original values to the policy,
including when you export it. Remove any equivalent scaling in the host before enabling this option.
Changing the graph or the normalization changes the model identity. Keep the matching project files with each
checkpoint. Existing projects need no edits.

The same choices work in JSON. For the [team example](../../tests/fixtures/team_line_graph/network.json),
replace `critic.nodes.trunk` with `{"type":"lstm","width":16}`. Optionally replace `actor.nodes.embed` with
`{"type":"gru","width":4}`. Set `"normalize":"running"` inside `observation.line` in `task.json`.
To keep elapsed time raw, use `"normalize":{"mode":"running","exclude":["elapsed"]}` instead.
In `training.json`, `ppo.sequence_length` applies to both networks. Choose 1 through `ppo.minibatch`.
A length of 1 keeps the state but stops gradients at each step. Without memory this setting is ignored.

### What changes during an update

- Collection and the PPO epochs use the last published statistics. At the end of the epochs only learnable
  rows contribute to new moments. Missing items, presence flags and excluded fields stay out of the estimates.
  Action masks and activity conditions always use raw observations. Evaluation reads frozen moments.
- For each sampled action, evaluate the updated actor twice from the same collected state, including the LSTM
  cell. With `d = log p(new statistics) − log p(old statistics)` for that action, `normalization_kl` is the
  mean of `expm1(d) − d`. This is a sampled diagnostic of the statistics change, separate from the PPO ratio.
  Neither pass advances the live actor. A failed update restores the previous statistics.
- Before optimization, the central critic reads the stored inputs in time order, with one state per environment
  and team slot. A destroyed member still trains the critic. Absent slots and padding contribute no gradient.
  A terminal step has zero bootstrap. A time limit uses the final observation before resetting. A continuing
  rollout carries the state across updates. Looking ahead for a value never commits that extra step.
- The trainer shuffles chunks and detaches each initial state. Each network uses its own state at the cut.
  A new episode resets both memories. Within an episode a returning member restarts the actor and retains
  the critic's history. A checkpoint restores training parameters and statistics. The host starts new episodes
  after loading, as before. A policy export contains no critic.

This follows [Yu et al., recurrent MAPPO, Algorithm 1](https://arxiv.org/abs/2103.01955) and the separate
[actor and critic](https://github.com/marlbenchmark/on-policy/blob/de66d7a4b23fac2513f56f96f73b3f5cb96695ac/onpolicy/algorithms/r_mappo/algorithm/r_actor_critic.py)
and [sequence sampler](https://github.com/marlbenchmark/on-policy/blob/de66d7a4b23fac2513f56f96f73b3f5cb96695ac/onpolicy/utils/shared_buffer.py)
in on-policy at `de66d7a`. PPOStudio reconstructs the critic states on the learner, keeps partial chunks and
uses the existing member and learnable masks. With the [GAE convention of Schulman et al., Eq. 16](https://arxiv.org/abs/1506.02438),
`δ = r + γ V(next) − V(current)` and `A = δ + γ λ A(next)` within the same trajectory. The trace stops at
episode and rollout ends. Observation statistics and the sampled KL follow PPOStudio's single-agent PPO convention.

## DQN

One agent, one choice in a list (one `categorical` head), no memory block (`gru`, `lstm`) and no running normalisation of the
observations. The outputs of the head are the values of the actions. The targets are those of
[Mnih et al., 2015](https://doi.org/10.1038/nature14236), or of Double DQN
([van Hasselt et al., 2016](https://arxiv.org/abs/1509.06461), the default). A step cut by a time limit (`truncated`) counts what
would have followed, unless its last observation allows no choice (its `"mask"` is all zeros): the step is then worth its reward alone.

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

## SAC

One agent, continuous actions (`gaussian` heads only), no memory block and no running normalisation of the observations. SAC learns
to be rewarded and to stay as random as it can: the *entropy* of the policy measures the second, the *temperature* sets its weight.
The formulas are those of [Haarnoja et al., 2018](https://arxiv.org/abs/1812.05905), with the conventions of
[Stable-Baselines3 2.9.2](https://github.com/DLR-RM/stable-baselines3/blob/v2.9.2/stable_baselines3/sac/sac.py): two critics, two targets that
follow them slowly, and a temperature learned to hold a target entropy.

It asks three things of a project, and says which one is missing:

- in `task.json`, `"map": "tanh"` for every action ([below](#the-tanh-map));
- in `network.json`, a critic that reads the action: `{"type": "input", "from": "action"}`, or `"action.<group>"` for one group. Draw one
  critic: SAC builds the second one and the two targets from it. The critic reads the actions between -1 and 1, whatever their bounds;
- in `network.json`, `"log_std": "state"` in the `gaussian_head`, with `"log_std_min": -20` and `"log_std_max": 2`, the bounds of Stable-Baselines3.

A gradient step, in this order, on `minibatch` steps drawn from the replay memory:

| What moves | What it descends | Rate |
|---|---|---|
| Temperature alpha (its logarithm) | -mean(log alpha x (log p(a\|s) + H)), H = `entropy_per_action` x number of actions | `critic_learning_rate` |
| Critics Q1 and Q2, together | 1/2 (mean (Q1 - y)^2 + mean (Q2 - y)^2), y = r + `gamma` (min(T1, T2)(s', a') - alpha log p(a'\|s')) | `critic_learning_rate` |
| Actor | mean(alpha log p(a\|s) - min(Q1, Q2)(s, a)), with the critics just updated | `learning_rate` |
| Targets T1 and T2 | T = (1 - `target_rate`) T + `target_rate` Q | |

The alpha of the last three rows is the one before its own step. After a step that ends its episode (`terminated`), y = r; a step cut by a time limit
(`truncated`) counts what would have followed. `"temperature": "fixed"` keeps alpha at `initial_temperature`.

The first `random_steps` steps play uniform actions. No gradient step runs before the memory holds `random_steps` steps and a whole
minibatch: until then the updates count, and their metrics are 0. One gradient step per step collected (`gradient_steps` = `rollout_steps`, the default)
is the usual ratio. A gradient step costs much more than a step of most simulators: count on it for the time of a training, and use
`--threads` with wide networks.

The default settings are those of [CleanRL](https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/sac_continuous_action.py) where it differs from
Stable-Baselines3: `critic_learning_rate` 1e-3 (3e-4 in Stable-Baselines3) and `random_steps` 5000 (100). Two are ours: the steps come
in blocks of 256, followed by 256 gradient steps, where both references alternate one and one, and the starting temperature.

`initial_temperature` starts at 0.1, not at 1 as in the paper and in Stable-Baselines3. The entropy paid at the start stays in the
action values long after the temperature has fallen. With small rewards they can then exceed what the best ending pays: the agent
prefers to go on rather than to finish. On the cart example, 3 trainings out of 3 lost what they had learned for a while with 1,
and none with 0.1. Pendulum-v1 gives the same score with both (10 trainings each, 20,000 steps: -158.5 with 1, -158.3 with 0.1).

As for DQN, the replay memory is not in the checkpoints. A resumed training plays its policy, not random actions, and learns again as soon as
its memory holds a minibatch: short sessions learn too. `ppokit-run train` says how many updates only fill the memory. One long training
is still better than many short ones, which each start from an empty memory: on the tanks example, sessions of 5 updates end near 0.99 cm where
one training of 80 updates ends near 0.84 cm (mean of the last tests, 5 seeds).
The training checkpoint holds the actor, both critics, both targets, the temperature and the state of the three optimizers; a policy file holds the actor.

## Imitation

The agent copies a *teacher*: a controller that already does the job, a rule, a person. This is supervised learning (*behavioural
cloning*): the right answer is known for each situation, so no reward is needed and nothing is played while it learns. One agent, any
action, no memory block (`gru`, `lstm`). It is trained by `ppokit-run` or Studio: a host program that learns while it plays
(`host::Agent`) refuses it, and can play the copy afterwards.

Choose it when somebody or something already does the job well enough, and what you want is the same behaviour in a network: to
replace a slow or closed program, to get C code, or to look at what it does. A copy does not aim at being better than its teacher: [Improve a copy](#improve-a-copy) does.

An update makes `gradient_steps` corrections, each on `minibatch` decisions drawn at random among those learned from:

| `"loss"` | What a correction descends |
|---|---|
| `"squared"`, the default | the mean over the decisions of the sum of the squared distances between the mean of the policy and the command, for `gaussian` heads; -log of the probability of the choice for the others |
| `"likelihood"` | -log of the probability of what the teacher did, for every head. The spread of the actions is learned too |

One episode out of `validation_every` (5 by default) is *kept aside*: whole episodes, never single decisions, because two neighbouring decisions
are almost the same. The copy does not learn from them, it is compared with its teacher on them after each update:

| Metric | What it says |
|---|---|
| `agreement` | 1: always what the teacher did. 0: no better than always giving its average command (for a choice: never the same) |
| `imitation_loss` | the loss on the decisions learned from |
| `validation_loss` | the same loss on the episodes kept aside; absent when none is. When it rises while the other falls, the copy learns by heart |

The agreement is not the score. A copy makes small mistakes, which bring it to situations its teacher never showed, where it makes larger
ones ([Ross et al., 2011](https://arxiv.org/abs/1011.0686)). Only the tests (`eval/`) make it play: they choose the BEST, and `train` plays the teacher
on the same episodes first (the suites that follow a training), so that both scores can be compared. The best of many tests is a little flattered: compare the two on a
suite that did not choose it.

What to do when the copy is not good enough:

- **Good agreement, bad score**, or a `validation_loss` well above the other: record more demonstrations, from more varied starts.
- **Bad agreement on both**: the agent may not see what its teacher uses. A controller that adds up its error, such as a PID, cannot be
  copied by an agent that does not see that sum: add it to the observations.
- **A steady small offset**: the same reason, most often.

### Where demonstrations come from

**From the environment**, when it has a teacher: `void Teacher(float* action)` in its C++ class, or `def teacher(game, observation)` in a Python game. It gives
the command for the present state, in the unit of the environment. `ppokit-run demonstrate --project . --episodes 100` plays it and writes `demonstrations/teacher.csv`. With
`--best`, `--model` or `--policy`, a trained agent is the teacher. An environment without a teacher is unchanged, and one built before this version still loads.

**From your own files**: any `.csv` in `demonstrations/`, one line per decision. `ppokit-run demonstrations --project .` checks them and says what is
wrong, with the line.

| Column | Contents |
|---|---|
| `episode` | a number that changes when an episode starts |
| `observation.<group>.<field>` | what the agent sees, in the unit the environment gives it. `observation.<group>[<i>]` for a group without field names |
| `action.<group>.<name>` | what the teacher does, in the unit of the environment; for a choice, its number from 0 |
| `reward`, `end` | only to [improve the copy](#improve-a-copy) with SAC: the total reward this decision brought, and 1 if it ended the game, 0 otherwise (also 0 when a time limit cut the game). `demonstrate` writes both |

**Use the scale of the environment, not that of your instruments.** An environment often brings its values near -1 to 1: a level of 30 cm may be
written 1. A file in centimetres would read without a fault and teach nonsense. To know the names and the scale, record one episode of the environment, open
`demonstrations/teacher.csv`, and write your file like it. Then `ppokit-run demonstrations` lists the smallest and largest value of every column: look for one that stands out.

The order of the columns is free, and columns with other names are ignored and listed. The separator is a comma, a semicolon or a tab;
with one of the last two, `0,5` is read as 0.5. Do not write a thousands
separator: `1,234` is then 1.234. Without the column `episode` the whole file is one episode. At least two episodes are needed to keep one aside and check the copy. Another missing column, an empty cell, a value that is not a number or a command beyond its bounds is refused.

## Improve a copy

A copy does at best about as well as its teacher. A second training can start from it and learn by itself, with the rewards, to do better:

```sh
ppokit-run improve --project .
ppokit-run train --project . --fresh
```

In Studio: **Training > Improve the copy**, then **Train**. The first command changes three files, and trains nothing:

| File | What becomes of it |
|---|---|
| `demonstrations/copy.ppokit` | the BEST of the copy (or the one named by `--policy`), from which the training starts |
| `demonstrations/copy.training.json` | the settings of the copy. Put them back in `training.json` to copy again |
| `training.json` | the new algorithm and a section `improve` |

It chooses SAC when the critic of `network.json` reads the action, PPO otherwise (`--algorithm` to decide yourself), with the default settings of that algorithm,
or those of the file given with `--settings`. When you left that algorithm in Studio, its settings were kept (`training.sac.json`, or
`demonstrations/former.training.json`): they are taken back. `training.json` always keeps those of PPO: when `training.ppo.json` gives others, the command does not take them, and names
that file. What the section `improve` of those settings says is kept, but for `policy`: a `deviation`, a `critic_updates`, or
`"demonstrations": false` for the copy alone. It takes the BEST of the last training if that one
copied a teacher; `--policy FILE` (from the folder of the project) names another start. Nothing is written if the project cannot be trained that way: the reason is said instead.

| `"improve"` | Default | What it does |
|---|---|---|
| `"policy"` | none | the policy file whose actor is the first one. Same `task.json` and `network.json` as this project |
| `"demonstrations"` | `false` | SAC only: the demonstrations are the first steps of the replay memory, as if the agent had lived them |
| `"deviation"` | 0.2 | how far it tries around the decisions of the copy, as a share of half the range of a command (kept within the limits `network.json` or `ppo` give the log-std) |
| `"critic_updates"` | 5 | the critic learns alone first, for that many updates |

**Why the critic first.** The copy knows what to do, but the critic, which judges the decisions, knows nothing yet. An actor led by it would lose at once what it
copied. With SAC and demonstrations, the critics make `critic_updates` x `gradient_steps` gradient steps on them just before the first update that learns: nothing is
played for that. Otherwise the first `critic_updates` updates that learn leave the actor (and the temperature of SAC) as they are.

**Why the deviation is set again.** With the `"squared"` loss a copy never learns how much to vary; with `"likelihood"` it learns that of its teacher,
often none. The mean stays that of the copy, the deviation becomes the same in every state, and the training changes it from there.

**What the demonstrations bring.** Their share of the minibatches falls by itself as the agent plays: all of it at first, then less and less. Keeping them
at half of each minibatch, as [Ball et al., 2023](https://arxiv.org/abs/2302.02948) do, started as fast on the four tanks but ended worse. They need the columns `reward` and `end`, which `demonstrate` writes: a file without them is refused, with what to do. The last decision of an episode that a time limit cut is left out: the file does not say what followed. `replay_steps` must hold all of them.

The rewards in the file were counted with the weights of the environment, or those of `--reward-weights`; Studio gives those of `task.json`, to the recording as to the training. Other weights are
refused before anything changes: record the teacher again. (For your own files nothing is known of the weights: that check is yours.) A reward declared `"potential": true` is paid
otherwise by a training than it is recorded: with one, SAC starts from the copy alone. An `end` of 1 must be on the last line of its episode. A resumed training puts the demonstrations back in the memory, so keep the folder.

PPO never learns from what another did, so it takes the copy alone. On the four tanks it started better that way, but ended no better than from nothing; SAC with the
demonstrations learned faster ([the figures](../../examples/tanks/README.md#then-do-better-than-the-pid)). Prefer SAC when both are possible. Critics that share blocks with the actor (`"share"`) cannot learn first: set `"critic_updates": 0`, or
remove the sharing. DQN does not start from a copy: its network gives the value of each choice, a copy only which one to take. Teams are not supported yet.

`train` plays the teacher on the tests first, and the page **Progress** of Studio shows its score beside that of the agent.

## The tanh map

`"map"` in `task.json` says how the value a policy gives becomes the command of the environment, for a group of continuous actions:

| `"map"` | Command | Recorded and learned from |
|---|---|---|
| `"clip"` (default) | the value, clipped to `"bounds"` | the value |
| `"none"` | the value | the value |
| `"tanh"` | lower + (upper - lower) x (tanh(value) + 1) / 2 | the value |

With `"tanh"` a value of 0 is the middle of the bounds, and no value goes beyond them. The program that steps the environment does the computation
([action_commands.hpp](../../PPOKit/engine/ppokit/schema/action_commands.hpp)): an environment, in C++ or in Python, receives the
command and changes nothing. The library for a host program and the exported C code give the command too. The X-ray shows the value, on the scale of the mean and of the deviation.

SAC needs this map, because its formulas count the tanh. PPO and MAPPO accept it too. Changing the map changes the
meaning of the actions: a checkpoint trained with another one is refused.

## The processor

The loops of the blocks and of Adam have three versions: plain (SSE2 on x64), AVX2 and AVX-512. The best one the processor has is chosen when the
library loads. All three give **the same numbers, bit for bit**, with any number of threads: a model does not depend on the
machine's vectors. To test or measure a lower version, start the program with the environment variable `PPOKIT_SIMD` set to `avx2` or
`baseline`.

For this, a kernel never fuses a multiply and an add, and sums in the same order in every version. Keep it so:
`PPOKitKernelsTests` compares them.

<!-- SPDX-FileCopyrightText: 2026 benoitfragit
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
