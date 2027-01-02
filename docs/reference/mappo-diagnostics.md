# Understand a MAPPO team

[Documentation](../README.md) › Reference

A team can keep winning while one robot stops acting. Sample the shared actor to look for unequal opportunities to
act, a nearly deterministic choice, or two roles that would change the actor in opposite directions. The observer
is off by default. It never projects, balances or applies a gradient.

## Try it on Starteam

Build [Starteam](../../examples/starteam/README.md) in a working copy. Open the fresh project in Studio.
In **Launch settings**, set **Length** to **8** updates **more**.
Open **Advanced settings** and check **Record** beside **MAPPO diagnostics**. Set **every** to 2 updates. Give the two slots identities `A,B` and, for
this experiment, comparison groups `first,second` in **Roles**. Start training. In **Training > Progress > Probes**,
compare two samples with the list of the card **Agents of the team**. Unfold **Actions of each agent** for the
direction decisions.

From the same example directory the equivalent short training run is

```sh
ppokit-run train --project . --updates 8 --team-diagnostics-every 2 --team-identities A,B --team-roles first,second
```

With a fresh project there are samples at updates 2, 4, 6 and 8. Results depend on the trained policy. On resume,
supply the same flags to keep sampling. The interval follows the absolute completed-update counter. Each sample
covers one rollout. The journal stores it in the update's optional `team` object, schema `ppokit.team-diagnostics/1`.
No model conversion is needed.

- A **slot** is the zero-based row of an environment, pooled across parallel instances. It is the column **Agent** of
  the tables.
- An **identity** is a unique label for a stable participant in that slot.
- A **role** groups slots for comparison. Several identities may share a role. The Starteam labels in this example
  compare the two rows. Neither robot has to open the door.

The labels do not enter observations. Leave identities or roles blank when they move between slots. Each optional list
needs one name per slot, in order, of 1–64 ASCII letters, digits, dots, hyphens or underscores. The train-only interval
is a positive 32-bit integer. Omit the options for ordinary training. Block probes are independent.

## Read the numbers

The engine records sums and denominators so that a role average weights steps equally. An unavailable value appears
as a dash. The journal also records member terminations and truncations separately.

| Quantity | Population and convention |
|---|---|
| Active steps | Steps with an actor decision / steps belonging to the team. A destroyed member may still receive rewards and have a critic target. Absent rows count nowhere. |
| Reward, critic value | Mean training reward and mean critic estimate per present step. |
| Share | Signed sum of the slot's rewards divided by the sum of absolute rewards over all member steps. Undefined when all rewards are zero. This describes recorded rewards only. Shared rewards cannot identify a causal contribution to victory. |
| Advantage | Mean generalized advantage (GAE) of active steps before normalization. The existing trainer computes termination and truncation bootstraps. |
| Variety | Entropy, in nats per active action component. Masked choices use the renormalized probabilities. Gaussian differential entropy is measured before clipping or tanh, and may be negative. |
| Saturated | Count divided by eligible decisions. A clipped Gaussian at or beyond a bound, absolute tanh at least 0.99, or a binary or categorical distribution assigning at least 0.99 probability to one decision. Unbounded Gaussians and forced categorical choices have no eligible sample. |

A low reward with little activity suggests checking the environment's availability flags before tuning an optimizer.
Compare similar activity levels and several samples, especially when a role has few rows.

With a [recurrent team critic](algorithms.md#mappo-memory-and-observation-statistics), the logged values use
each member's history. A critic query replays the collected prefix without advancing training. X-ray reports
the actor decision and marks the value unavailable when the critic needs history that the replay lacks.

## Shared gradients

When roles are supplied and the actor uses only built-in blocks, the first actor minibatch to pass the KL guard
provides one comparison. For role R, retain the actor output derivatives of its learnable rows, zero the other
derivatives and sum only its derivatives for shared Gaussian log standard deviations. The contribution is

```text
g_R = −(1 / N) ∑_{i active in R} ∇θ [min(r_i A_i, clip(r_i, 1−ε, 1+ε) A_i) + β H_i]
cos(R,S) = (g_R · g_S) / (||g_R||₂ ||g_S||₂)
```

N counts **all** active rows of that minibatch. The ratio r, advantages A as used in training, clipping, entropy H
and coefficient β come from the actual MAPPO objective. Backward propagation replays whole recurrent sequences with
their original initial states and masks. Norms are measured before gradient clipping. A role missing from the batch
has no norm. A missing or zero norm makes the cosine undefined. A negative cosine marks a conflict on this sample.
The next ordinary backward pass clears the gradient buffers before the update.

The [MAPPO paper](https://arxiv.org/abs/2103.01955) and
[reference trainer](https://github.com/marlbenchmark/on-policy/blob/de66d7a4b23fac2513f56f96f73b3f5cb96695ac/onpolicy/algorithms/r_mappo/r_mappo.py)
provide the shared-policy and active-mask context. The negative inner-product convention follows
[Gradient Surgery](https://arxiv.org/abs/2001.06782) and its
[reference implementation](https://github.com/tianheyu927/PCGrad/blob/c5fbd7c856526373828074f06875230f7f3ee79e/PCGrad_tf.py).
Here roles partition one training loss. No gradient surgery runs.

## Cost and SDK

Use 2–256 slots, at most 4,096 slot–action components and up to 16 distinct roles. Each represented role adds one
forward/backward replay on the sampled batch. Extra float and index buffers for the gradients are limited to 64 MiB.
Omit roles to skip replays. An external actor block disables the replay because it may own state. The sample explains
this in `gradient_note`. Journal storage grows with the number of samples, slots, heads and role pairs.

For a graph `ppokit::network::TeamLearner`, call `SetDiagnostics(2, "first,second", "A,B")` at an update boundary.
Call `Diagnostics()` immediately after an update to copy its JSON. An unsampled update returns an empty string.
A new training action, loading a checkpoint or reconfiguring clears the sample. Call `SetDiagnostics(0)` to disable.
The optional C symbols are `ppokit_team_set_diagnostics_v1` and `ppokit_team_diagnostics_v1`. Copy the returned
string before the next learner call. Older modules remain usable with diagnostics off.

The [numerical test](../../PPOKit/tests/graph/team_diagnostics_tests.cpp) independently differentiates a small
Gaussian objective by central differences, including log deviation and entropy. It checks the two role norms and their
cosine with absolute tolerance 0.0005. Other tests compare masked decisions, a rejected minibatch, recurrent updates
and checkpoint contents. The measurements do not establish any improvement in learning.

<!-- SPDX-FileCopyrightText: 2026 benoitfragit
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
