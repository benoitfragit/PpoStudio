# PPO step by step on Pong

[Documentation](../README.md) › Tutorials

This page explains what happens when the `pong` template learns, with the numbers of the
template. It assumes you ran the [quickstart](quickstart.md): a project `mypong`, built and
trained. Every output below comes from that project (Linux, Release build; your timings
will differ, the update counts will not for the same seed).

## 1. The task

A paddle slides along the bottom of a court and must return a bouncing ball. Open
`task.json`:

| Part | In `task.json` | What it is |
|---|---|---|
| Observation | `"ball": ["ball_x", "ball_y", "ball_vx", "ball_vy"]`, `"paddle": ["paddle_x"]` | 5 numbers per step. Positions are in [-1, 1]; velocities are in units of the default ball speed. |
| Action | `"move": { "head": "categorical", "categories": 3 }` | one choice per step: 0 left, 1 stay, 2 right |
| Rewards | `"Hit"`, `"Miss"` | two **reward channels**: +1 for each return, -1 for a missed ball |
| Metric | `"success": { "kind": "flag" }` | 1 when the episode reached 5 returns |
| Scenario | `"ball_speed"` | what a curriculum may change; 0.025 by default |
| World | `"ball"`, `"paddle"`, `"score"` | what the viewer draws; the policy never sees it |

An episode ends (it *terminates*) at the first missed ball or after 5 returns. It is
*truncated* after 1000 steps. The C++ of the game is `task.hpp` (`Reset`, `Step`); the
layout header `mypong_layout.hpp` is generated from `task.json` at build time, so the two
cannot disagree.

The best possible return is 5 (five returns, no miss). The untrained policy of update 0
scores -0.625 on the validation episodes.

## 2. The networks

PPO trains two networks, described in `network.json` ([all blocks](../reference/blocks.md)):

- the **actor** (the policy): 5 inputs, two hidden layers of 32 `tanh` units, a
  `categorical_head` that gives 3 logits, hence the probability of left, stay and right;
- the **critic**: the same inputs and trunk, and a `value` output: the return it expects
  from this state.

![The actor of Pong in the Studio: the ball and the paddle go into a concat, then an MLP, then a head with three choices](../images/studio/studio-network.png)

The two do not share weights here. The actor decides; the critic only helps it learn.

## 3. One update, step by step

The Studio draws it with the numbers of your project, in **Overview → Show how it learns**:

![One update of PPO: collect 512 steps, compute the advantages, update the policy, update the critic, repeat](../images/studio/studio-ppo-update.png)

`training.json` of the template:

```json
"ppo": { "rollout_steps": 512, "minibatch": 64, "epochs": 4,
         "actor_learning_rate": 0.0003, "critic_learning_rate": 0.001,
         "target_kl": 0.02, "seed": 1 }
```

Everything else takes its default: `gamma` 0.99, `lambda` 0.95, `clip` 0.2,
`entropy_coefficient` 0. One **update** of `ppokit-run train` does four things.

**Collect.** The current actor plays 512 steps (`rollout_steps`). At each step it draws an
action from its distribution (sampling is how it explores) and the learner records the
observation, the action, its log-probability, the critic's value and the reward. Episodes
end and restart inside those 512 steps; the update line counts the episodes that ended:

```
update 1/1000  episodes 8  mean return -0.75  explained variance 0.0416107
```

**Advantages (GAE).** For each step, how much better the outcome was than the critic
expected. With `delta_t = r_t + gamma V(s_t+1) - V(s_t)`, the advantage is
`A_t = delta_t + gamma lambda A_t+1`, computed backwards. A terminated episode has no
future (`V(s_t+1)` is dropped); a truncated one keeps it. `lambda` 0.95 trades bias
against variance. The critic's target is `V(s_t) + A_t`. The advantages are then normalized
over the rollout (mean 0, variance 1).

**Clipped policy update.** The 512 steps are shuffled into minibatches of 64, and the
whole set is used 4 times (`epochs`): 32 gradient steps per update. For each sample, with
`r = pi_new(a|s) / pi_old(a|s)`, PPO maximizes `min(r A, clip(r, 0.8, 1.2) A)`. Once the
policy moved a sample's probability by more than 20 % in the direction the advantage asks,
that sample stops pushing. This is what keeps PPO stable. With `target_kl` 0.02, a
minibatch whose sampled KL exceeds 1.5 × 0.02 skips its actor step (the KL guard).

**Critic update.** In the same minibatches, the critic regresses the targets (mean squared
error, Adam, learning rate 0.001).

Then the next update collects with the new actor. After 150 updates (76 800 steps,
2 seconds) the policy passes its validation suite.

## 4. Evaluation, not training curves, says it learned

The training return is noisy and comes from a sampling policy. Evaluation plays the
**deterministic** policy (the most likely action) on seeds training never uses.
`eval/validation.json` (8 seeds × 4 episodes, every 10 updates, gate
`success.rate >= 0.95`) decides when `--until-passed` stops.
`eval/confirmation.json` (32 other seeds × 2 episodes, gate `success.rate >= 0.85`) is
the honest final check:

```sh
ppokit-run eval --project . --suite mypong_confirmation
```

```
evaluation 'mypong_confirmation' at update 150: 64 episodes, passed  [success.rate 1 ok]
```

`success.rate` is the share of episodes where the task's `success` flag was 1. Do not
confuse it with the built-in `success_rate`, the share of episodes that *terminated*: in
Pong a missed ball terminates too.

## 5. Read the run: the health verdicts

`ppokit-run report --project .` writes `checkpoints/report.html`; **Training →
Progress** in the Studio shows the same verdicts live. Each one compares the mean of the last 5 updates with
10 updates earlier. Excerpt for the run above:

```
Verdict
Going well.
Episode return      Good  4.2 (flat)         Varies from update to update, with no clear fall over the last 10 updates.
Critic fit          Good  0.439 (falling)    It tracks some variation. Check for a consistent offset.
Policy change       Good  0.00139 (falling)  Updates move the policy by a healthy amount (below the target KL (0.02)).
Clipped samples     Good  1 % (flat)         Few samples hit the clip range.
Skipped actor steps Good  0 (rising)         The KL guard skipped a few actor steps lately: normal at the end of an update.
```

The verdicts say where to look, not whether the policy is good. Here the return wobbles
just under its maximum of 5, and the evaluation passed.

| Verdict | Threshold | What to change |
|---|---|---|
| Critic fit (explained variance) | below 0: problem; below 0.3: worth a look | compare the target scale and value loss before changing any setting |
| Policy change (approximate KL) | above `target_kl` (or 0.05 without one): worth a look; above twice that: problem | lower `actor_learning_rate` |
| Clipped samples (clip fraction) | above 30 % | lower `actor_learning_rate` |
| Skipped actor steps | any skip in the last update | the policy tried to move too far: lower `actor_learning_rate` |
| Exploration (entropy) | falling without a clear rise in comparable returns | check an independent evaluation before changing `entropy_coefficient` |
| Numerical stability | a non-finite statistic, or a value loss grown a thousandfold | restart from a good checkpoint with a lower learning rate; check the rewards' scale |

Explained variance measures how well predictions track changes in the targets.
For targets 1, 2 and 3, predictions 11, 12 and 13 score 1 despite an error of 10
on every sample. When target variance is at most `1e-8`, the runtime reports 0.
A negative score indicates greater residual variance than a constant predictor.
It cannot identify which training setting caused the result.
Compare two windows within the same curriculum stage. Check whether a reward weight
changed and whether the value loss rose at the same time. If the targets barely vary,
a low score alone gives little reason to change the critic learning rate.

For new Graph probes, Studio can identify tanh and sigmoid outputs of dense blocks
and the final layer of an MLP. More than half the sampled outputs must reach
`|x| >= 0.99` to trigger the warning. This captures both ends of tanh and only the
upper end of sigmoid. Look at the preceding block and the input ranges on several
updates. Older records labelled only `mlp` or `dense` retain the measured fraction
without an activation diagnosis.

## 6. When it does not learn

Work from the cheapest check to the most expensive. The report's **Learning assistant** is the
quickest start; [My agent does not learn](../guides/why-not-learning.md) walks through every tool
in order, with examples. This section covers the reward and the settings.

**1. Is the reward what you think?** `ppokit-run rewards` reads the journal:

```sh
ppokit-run rewards --project . --last 20
```

```
Updates 131-150: 10240 steps, 34 episodes
  channel                 weight   step mean      |step|   share    active     episode  discounted     corr
  Hit                          1     0.01289     0.01289     92%      1.3%       3.941       1.133    0.412
  Miss                         1   -0.001074    0.001074    7.7%      0.1%     -0.3235     -0.1017    0.235
  Hit (dominant): Dominant: 92% of the reward. The other channels hardly matter next to it; check their weights.
```

Here "dominant" is expected: a good paddle rarely misses. Other verdicts are "never
active", "saturated", "high variance", "contradictory" and "non-finite"
([details](../guides/training-stability.md#the-reward-analyzer-ppokit-run-rewards)).

In the Studio, change a weight in **Environment → Task**: the next **Train** takes it, without a rebuild.
**Training → Progress → Rewards** changes the weights of a running training live. On the command line, the
weights of `task.json` are compiled into the environment library: rebuild after changing one
(`cmake --build build --config Release` in the project's folder), or give them to the run with [`--reward-weights`](../reference/cli.md).

**2. Is the policy stepping too far or not at all?** Read the verdicts above.

**3. Let the computer try settings.** `tune` trains `training.json` and 14 variations of it
(learning rates ×3 and ÷3, entropy, clip, epochs, minibatch, gamma, lambda) and keeps the
best third at each of three budgets (successive halving):

```sh
ppokit-run tune --project . --suite mypong_validation --parallel 2
```

```
Tune: 15 candidates x 2 seeds around training.json, successive halving over 3 rungs (to updates 10, 30, 90; the best third continues, resumed), ranked by success.rate (higher is better) on suite 'mypong_validation', 2 at once, into .../mypong/checkpoints/tune.
Rung 1/3: 15 candidates, 30 runs, to update 10
...
  rank candidate            @10 upd      @30 upd      @90 upd  changes
  1    lr_high                    0       0.2344        0.625  actor_learning_rate 0.0003 -> 0.0009, critic_learning_rate 0.001 -> 0.003
  2    current                    0      0.01562       0.3906  (no change)
  3    gamma_long           0.03125      0.03125         0.25  gamma 0.99 -> 0.9967
...
Your current settings stay (success.rate 0.3906 after 90 updates): the best other candidate, lr_high (0.625), leads by 0.2344, not more than the noise of the seeds (1.504): nothing to change.
```

`lr_high` ranks first, but two seeds spread too much to trust its lead, so nothing changes.
Raise `--seeds` to settle a lead like this one. When a candidate does win, the last line gives the
command that applies it: `--apply` writes the winner into `training.json` and keeps the old
file as `training.json.before-tune`. The search ranks on the validation suite; confirm the
result on `mypong_confirmation`, which it never saw.

**4. Make the task easier first.** A curriculum (`curriculum.json`, two ball speeds) trains
on a slow ball, then a fast one. Switch it on in the Studio (Environment → Curriculum) or remove
`"curriculumEnabled": false` from `project.json`, then train with `--until-curriculum`:
on seed 1 this took 371 updates and the confirmation passed.

More options (normalization, schedules, gradient clipping): [Training stability](../guides/training-stability.md).
All commands and flags: [Command line](../reference/cli.md).

---

← [Teach a robot to walk](walking-robot.md) · [All the documentation](../README.md) · [MAPPO step by step](mappo-step-by-step.md) →

<!-- SPDX-FileCopyrightText: 2026 benoitfragit
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
