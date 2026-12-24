# Training stability

[Documentation](../README.md) › Guides

Options that make PPO and MAPPO training more stable, and the two tools that tell you
whether you need them: `ppokit-run rewards` and `ppokit-run sweep`.

**Everything here is optional.** Without one of these keys in `training.json`, `task.json`
or `network.json`, a project trains, loads and evaluates exactly as before: same checkpoint
bytes, same journal, same replays.

Start simple. Train with the defaults, read the health verdicts
([PPO step by step](../tutorials/ppo-step-by-step.md)), and switch on one option at a time, checked by a
sweep on several seeds.

## Summary

| Option | File and key | Default | Effect |
|---|---|---|---|
| Observation normalization | `task.json`, observation group, `"normalize"` | absent (`none`) | actor inputs centred and scaled |
| Value-target normalization | `training.json` `ppo.value_normalization` | `none` | the critic regresses normalized returns |
| Value clipping | `ppo.value_clip` | `0` (off) | V stays near V_old |
| KL-adaptive actor learning rate | `ppo.learning_rate_schedule` | `constant` | `kl_adaptive`: ÷1.5 or ×1.5 |
| Bounds of the adaptive rate | `ppo.minimum_actor_learning_rate`, `ppo.maximum_actor_learning_rate` | `1e-6`, `1e-2` | |
| Entropy schedule | `ppo.entropy_schedule`, `ppo.final_entropy_coefficient`, `ppo.entropy_schedule_updates` | `constant`, `0`, `1000` | `linear` or `exponential` |
| KL guard | `ppo.target_kl` | `0` (off) | a minibatch beyond 1.5 × target skips its actor step |
| Gradient clipping | `ppo.max_gradient_norm` | `0` (off) | bounds the global gradient norm of an optimizer step |
| Orthogonal initialization | `network.json` root, `"initialization"` | `uniform` | `orthogonal` |
| Potential-based reward channel | `task.json` `rewards.<channel>.potential` | `false` | shaping γΦ(s′) − Φ(s) |

Journal metrics that go with them: `actor_gradient_norm`, `critic_gradient_norm`,
`effective_actor_learning_rate`, `effective_critic_learning_rate`,
`effective_entropy_coefficient`, `value_clip_fraction`, `value_mean`, `value_deviation`,
`normalization_kl`. They mean the same in PPO and MAPPO; the Studio's help describes each.

Timings (`decide_seconds`, `environment_seconds`, `record_seconds`, `collection_seconds`,
`update_seconds`, `environment_steps_per_second`) are written in a separate `timing` object
of the journal. They depend on the machine and take part in no determinism comparison.

## Observation normalization

Each group of the actor's observation in `task.json` may carry `"normalize"`:

```json
"speed": { "fields": ["airspeed", "climb"],
           "normalize": { "mode": "fixed", "center": [100, 0], "scale": [50, 5], "clip": 3 } },
"red":   { "set": { "capacity": 4, "fields": ["x", "y", "alive"], "mask": "alive" },
           "normalize": "running" }
```

- `"none"`: nothing (same as no key).
- `"fixed"`: `center` and `scale` given (one number, or one per field). No learned state.
- `"running"`: running mean and variance per field, shared by all entities of a set (an
  entity is normalized the same way whatever its slot).
- Options: `clip` (default 10), `epsilon` (default 1e-8, added to the variance), `exclude`
  (names or indices of fields left raw).

Formula: `x' = clamp((x − center) / scale, −clip, +clip)`, computed in double precision.
Left raw: the presence field (`mask`) of a set, absent entities (their padding zeros are
not moved), and in `running` mode a field until two values have been seen.

**When statistics move.** `running` statistics change at one deterministic point of each
update: at the end, after optimization. The next collection and the next update read the
statistics the policy was trained with. The policy shift this causes is measured
(`normalization_kl`). In MAPPO the KL-adaptive rate adds it to the update's KL.

**Scope.** Only the actor's observation is normalized. The key is refused in the `critic`
and `world` sections and on a categorical action-mask group. In MAPPO, `running` is
refused for an actor with memory.

**Compatibility.** Normalization is not part of the environment contract: no environment
library needs rebuilding. It is part of the model's identity: a model trained on raw
observations is refused, with an explicit message, if `task.json` starts normalizing, and
the reverse. `running` statistics are saved in the checkpoint (section
`observation_statistics`, in the policy file and the training file) and read back
identically. A checkpoint with invalid statistics is reported as damaged, never reset.

## Critic: value normalization and value clipping

`"value_normalization": "running"`: the critic learns the return on a normalized scale;
its output `v` stands for `mean + deviation × v`. Everything outside the critic keeps the
environment's scale: collection, GAE and bootstrap read the denormalized value, rewards
are never rescaled. Statistics are published once per update, after GAE and before the
first epoch.

`value_clip > 0` adds PPO's value clipping:
`max((v − c)², (V_old + clamp(v − V_old, ±value_clip) − c)²)`, on the same normalized
scale. `value_clip_fraction` is the share of samples where the clipped term wins.

Not implemented: PopArt. It would also have to transform Adam's moments, which PPOKit does
not do.

## Step size

**KL-adaptive learning rate** (`"learning_rate_schedule": "kl_adaptive"`, needs
`target_kl > 0`). After each update, the mean approximate KL over the actor's samples is
compared with `target_kl`:

- KL > 2 × target: rate ÷ 1.5;
- KL < target / 2: rate × 1.5;
- otherwise unchanged;

then bounded to `[minimum_actor_learning_rate, maximum_actor_learning_rate]`. The current
rate is part of the training state: a resumed run continues with it. The KL guard is
unchanged. The critic's rate never follows the actor's KL.

**Entropy schedule** (`"entropy_schedule": "linear"` or `"exponential"`): the coefficient
goes from `entropy_coefficient` to `final_entropy_coefficient` in
`entropy_schedule_updates` updates, then stays there. `exponential` requires two positive
coefficients. The coefficient depends only on the number of updates done: a resumed run
takes the same value as a continuous one.

## Orthogonal initialization

`"initialization": "orthogonal"` at the root of `network.json`: every dense layer
(`dense`, `mlp` and heads) receives an orthogonal matrix times a gain, and zero biases.
Gains: √2 after ReLU, 5/3 after tanh, 1 without activation, **0.01** for the policy head
and **1** for the value head. Other blocks keep the uniform initialization (±1/√fan_in).

It only changes the starting weights of a new training. It is not part of the graph's
hash: an existing checkpoint loads identically.

## The profile `ppokit-new` writes

The default template (`reach`) writes this `training.json`:

| Key | Value |
|---|---|
| `rollout_steps` | 512 |
| `minibatch` | 64 |
| `epochs` | 4 |
| `clip` | 0.2 |
| `lambda` | 0.95 |
| `actor_learning_rate`, `critic_learning_rate` | 3e-4 |
| `target_kl` | 0.01 |
| `max_gradient_norm` | 0.5 |
| `entropy_coefficient` | 0.01 |

The other templates differ slightly ([Templates](../reference/templates.md)). The options of this page
(normalization, adaptive rate, entropy schedule, orthogonal initialization) stay at their
defaults: switch them on per project, after a sweep shows they help on that project.

## Rewards

### Potential-based channel

`"potential": true` on a channel of `task.json`: the environment reports the potential
Φ(s) of the state reached, and `ppokit-run` (training only) replaces it by
`γ Φ(s′) − Φ(s)` with the training's `gamma`. Φ(s₀) is 0 at the start of an episode; a
terminated or departed agent takes Φ(s′) = 0; a truncation keeps `γ Φ(s′)`. This shaping
preserves the optimal policy (Ng, Harada and Russell, 1999) as long as Φ depends only on
the state. In evaluation and play the channel is reported as is.

### The reward analyzer: `ppokit-run rewards`

```
ppokit-run rewards --project . --last 20
```

It reads the journal and gives, per channel and per curriculum stage: share of the signal,
mean, variance, min/max, share of active steps, mean discounted sum per episode,
correlation with the return, non-finite values, then verdicts. Below 100 steps only
"non-finite" is given:

| Verdict | Condition |
|---|---|
| non-finite | at least one NaN or infinite value (left out of the figures) |
| never active | no non-zero value |
| dominant | more than 80 % of the total absolute value, with another channel active |
| saturated | the same value on at least 99 % of steps (it acts only through the episode length) |
| high variance | variance > 90 % of the total variance with less than 50 % of the signal |
| contradictory | correlation with the episode return < −0.5 (needs 10 episodes) |

Real output on a trained Pong project is in [the CLI guide](../reference/cli.md).

### Constraints

Not implemented: a PID-Lagrangian multiplier (Stooke, Achiam and Abbeel, 2020). Today a
constraint is a penalty channel with a fixed weight, tuned by a sweep.

## Compare settings on several seeds: `ppokit-run sweep`

```
ppokit-run sweep --project DIR --spec FILE [--parallel N] [--resume]
```

```json
{
  "schema": "ppokit.sweep/1",
  "updates": 200,
  "seeds": [1, 2, 3],
  "settings": [ { "name": "base" },
                { "name": "kl", "ppo": { "learning_rate_schedule": "kl_adaptive", "target_kl": 0.01 } } ],
  "suite": "mypong_validation",
  "rank_by": "mean_return",
  "threads": 1,
  "output": "kl.sweep"
}
```

On the Pong template (`ppokit-run sweep --project mypong --spec kl.json --parallel 2`):

```
  rank settings             weights          seeds failed      mean    median       std       min       max      steps/s
  1    base                 base                 3      0     4.156     4.531     0.875     3.156     4.781    5.613e+04
  2    kl                   base                 3      0     2.583     3.781     2.102    0.1562     3.812    5.348e+04
```

Here the adaptive rate does not help: keep the defaults.

Each run (settings × weights × seed) trains a **copy** of the project without its
checkpoints (`train --fresh --updates N`), evaluates it independently
(`eval --suite S --model LATEST`) and writes `result.json`. The copy holds real files where
the project has symbolic links, and must write only inside itself
([Copies of a project](../reference/cli.md#copies-of-a-project)). `summary.json` and `summary.txt` rank
the configurations by fewer failed seeds first (a run that gives no score), then by the mean
of the criterion over the evaluated seeds (with median, deviation, min, max, mean return,
gates passed, transitions and transitions/s): a failed seed counts against its
configuration.

- The source project is never written and nothing is promoted to BEST. It is copied once,
  into `base/` in the output, and every run copies that snapshot.
- An existing output is refused without `--resume`, which only reruns unfinished runs, and
  a second sweep into an output that a sweep is using is refused.
- A run whose training ends before `updates` without an error and without completing its
  curriculum (a time limit) is a failed seed, counted in `"stopped_early"`. A run whose
  curriculum completed before `updates` has succeeded: it is evaluated where it ended,
  ranked like any run and counted in `"curriculum_completed"`.
- `output` is relative to the spec's folder (default `<spec name>.sweep`) and must be
  **outside the project**.
- Seeds range from 0 to 4294967295.
- `rank_by` is any metric the suite reports, built-in or of the task, and a `weights`
  variant trains its copies with `train --reward-weights` (see
  [the CLI guide](../reference/cli.md)).

To know whether a difference is more than the luck of the seeds, add a
[`reference`](../reference/cli.md#is-the-difference-more-than-luck) to the spec, with at least 6 seeds.

For a ready-made search around your current settings, see `ppokit-run tune` in
[the CLI guide](../reference/cli.md).

## Compatibility notes

- The rl_tools backend (`GaussianMlpLearner`) refuses `learning_rate_schedule`,
  `entropy_schedule`, `value_normalization` and `value_clip` away from their defaults: it
  does not apply them.
- The journal and the checkpoints keep their format. New fields and sections are written
  only when used, and read as optional.

## Not implemented

- PopArt and the PID-Lagrangian.
- Normalization of the critic's inputs (`critic` and `world` sections).
- `running` normalization in MAPPO with a memory actor.
- In the Studio: overlaying the curves of a sweep, and settings for normalization and
  initialization (edit the JSON files).

<!-- SPDX-FileCopyrightText: 2026 benoitfragit
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
