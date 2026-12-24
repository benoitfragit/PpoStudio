# MAPPO step by step on the team template

[Documentation](../README.md) › Tutorials

MAPPO is PPO for a team: several agents act together, one actor network is shared by all
of them, and the critic sees the whole team. This page walks through the `team` template.
Read [PPO step by step](ppo-step-by-step.md) first: everything there still holds. To write a team yourself, from an empty
folder, follow [From scratch, part 2](from-scratch-team.md).

## 1. Create, build, train

With PPOStudio installed as in the [quickstart](quickstart.md):

```sh
ppokit-new squad --template team
cd "squad"
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$HOME/ppostudio"
cmake --build build --config Release
ppokit-run train --project . --updates 600 --until-passed squad_validation --history-every 10
```

```
Training 'squad' up to update 600.
update 1/600  episodes 60  mean return -0.280264  explained variance 0.0120742
...
evaluation 'squad_validation' at update 70: 32 episodes, not passed  [success.rate 0.875 not met]
evaluation 'squad_validation' at update 80: 32 episodes, passed, new BEST  [success.rate 1 ok]
Suite 'squad_validation' passed at update 80, checkpoint saved.
```

18 seconds on 4 shared cores. Then the confirmation, on 32 seeds training never met:

```sh
ppokit-run eval --project . --suite squad_confirmation
```

```
evaluation 'squad_confirmation' at update 80: 64 episodes, passed  [success.rate 0.984375 ok]
```

The commands are the same in PowerShell.

## 2. The task: three agents, three targets

Three agents in a square arena must cover three targets, one agent on each, within 50
steps. Nobody tells an agent which target is its own: if all ran to the nearest one, two
would meet and a target would stay empty.

`task.json` declares the team with `"agents": { "min": 2, "max": 3 }`. Every agent has its
own observation:

| Group | Kind | Content |
|---|---|---|
| `own` | vector | the agent's place (`own_x`, `own_y`) |
| `mates` | masked set, capacity 2 | each teammate: `mate_dx`, `mate_dy`, `mate_present` |
| `targets` | masked set, capacity 3 | each target: `target_dx`, `target_dy`, `target_distance`, `target_lead` (how much closer this agent is than its nearest teammate), `target_present` |

A **set** holds up to `capacity` entities; the field named by `"mask"` says which entries
are present. With two agents (the first curriculum stage) there is one mate, and the second
slot is masked out.

Action per agent: `vx`, `vy`, a `gaussian` head bounded to [-1, 1].

Reward channels:

| Channel | Whose | Value |
|---|---|---|
| `Spread` | shared, written to every agent | how much closer the team came to "one agent on each target" |
| `AllCovered` | shared | +1 when every target is covered |
| `Crowding` | the agent's own | -0.02 per step spent too close to a teammate |

A shared channel is what makes the agents a team: each agent is rewarded for what the team
achieves.

## 3. One shared actor

![The actor of the team in the Studio: three inputs, two entity encoders, attention and pooling, then one summary](../images/studio/studio-team-actor.png)

The actor of `network.json` is applied to each agent's own observation, with the same
weights. It reads the sets with blocks that do not care how many entities are present, nor
in which order:

```
mates   -> entity_encoder (16) -> masked_pool mean ---------------------+
targets -> entity_encoder (16) -> masked_attention (query: own) -------+-> concat -> summary (dense 32) -> mlp 1x32 -> gaussian_head
                               \-> masked_pool max --------------------+
own --------------------------------------------------------------------+
```

- `entity_encoder`: the same small layer applied to each entity; absent ones give zero rows.
- `masked_attention`: the agent's own state (through a `dense` layer, the query) scores
  each present target, and the block returns the weighted mean of the targets. The agent
  learns which targets matter *from where it stands*.
- `masked_pool`: the mean or the maximum over present entities.

A `set_attention` block (entities looking at each other) is also available; it is not used
here. See [Network blocks](../reference/blocks.md#sets-entity_encoder-masked_attention-masked_pool-set_attention).

## 4. A centralized critic

The critic does not read the observation directly. The `team_critic` section of
`network.json` builds its input from the actor block `summary` (32 values), computed for
every agent of the team:

```json
"team_critic": { "features": "summary", "own": "critic.own", "mean": "critic.team_mean",
                 "max": "critic.team_max", "living_fraction": "critic.living_fraction",
                 "team_fraction": "critic.team_fraction" }
```

For each agent the critic sees its own `summary` row, the mean and the maximum of the
team's rows, and two fractions (agents still active, agents in the episode, each divided
by 3). These are the `"critic"` groups of `task.json`; their width (32) must be the width
of `summary`. So the critic judges the situation of the whole team, while each actor
still decides from what its agent sees. At play time only the actor runs.

Is the centralized critic required here? No. The template was also measured with a critic
that sees only the agent's own features (no team mean and max), 3 seeds: it still passes, at
110 / 180 / 80 updates instead of 80 / 120 / 50. The team critic makes learning about 1.4
times faster on this small game. What *is* required is that the agents see each other:
with the mates set masked and `target_lead` zeroed, no seed passed in 600 updates.

## 5. One update

![One update of MAPPO in the Studio: the boxes of PPO, then one actor for all the agents and one critic that judges the team](../images/studio/studio-mappo-update.png)

With `rollout_steps` 1024 and 3 agents, an update collects 1024 team steps, that is 3072
rows (one per agent and step). Each agent's rows form its own trajectory for GAE; the
advantages are normalized over all rows; the clipped PPO update runs on minibatches of 256
rows for 4 epochs, with one Adam for the shared actor and one for the critic. An agent
that leaves the episode early (destroyed) keeps sharing the return and still trains the
critic; a slot that was never present takes no part.

`training.json` of the template: `rollout_steps` 1024, `minibatch` 256, `epochs` 4,
`actor_learning_rate` 0.0003, `critic_learning_rate` 0.001, `target_kl` 0.02,
`max_gradient_norm` 0.5, `entropy_coefficient` 0.005.

## 6. What to watch

**Rewards.** `ppokit-run rewards --project . --last 20` after training:

```
Updates 61-80: 61440 steps, 3300 episodes
  channel                 weight   step mean      |step|   share    active     episode  discounted     corr
  Spread                       1     0.09183      0.1166     69%      100%        1.71       1.617    0.950
  AllCovered                   1      0.0521      0.0521     31%      5.2%        0.97      0.8236    0.230
  Crowding                     1   -0.001202    0.001202    0.7%      6.0%    -0.02236    -0.02057   -0.115
  No verdict: every channel looks reasonable over these updates.
```

`Spread` grows first (the agents approach targets), then `AllCovered` appears (they
finish), while `Crowding` stays small.

**The Time machine.** Build the timeline, then open it in the Studio (Training → Time
machine) or in the viewer:

```sh
ppokit-run timeline --xray --project . --suite squad_validation
```

```
Timeline of 'squad_validation': 9 snapshots, 32 episodes each.
update 0: mean return -0.545314, not passed
update 10: mean return 0.650285, not passed
...
update 70: mean return 2.50749, not passed
update 80: mean return 2.65466, passed
```

```sh
T=checkpoints/timeline/squad_validation
ppokit-viewer --view squad_visualiser --replay $T/00000000.ppkr --replay-label "update 0" \
  --replay $T/00000080.ppkr --replay-label "update 80"
```

At update 0 the agents stay huddled and cover 0 of 3 targets; agents too close to a
teammate are ringed in red. At update 80 they spread out and each target turns green.
Press X for the Decision X-ray and Tab to switch agent: what that agent saw (its
`target_lead` values), the action it took and, for the latest snapshot only, the critic's
value.

**Check the recording.** Before you draw conclusions from an X-ray, check that it matches the
policy, for every agent and for the critic:

```sh
ppokit-run eval --project . --suite squad_validation --model LATEST --replay --xray
ppokit-run xray-audit --project . --policy checkpoints/policy.ppokit \
  --xray-file checkpoints/evaluation_squad_validation.xray --expected-episodes 32
```

```
{"policy_sha256":"0c00236b...","xray_sha256":"1a9f773c...","task_contract":"","update":80,"records":384,"episodes":32,"decisions":1056,"agent_decisions":[352,352,352],"critic_values_checked":true}
```

Exit code 0 means that all 1056 decisions were reproduced, 352 for each of the three agents.
`critic_values_checked` says that the critic's values were too. Details:
[`xray-audit`](../reference/cli.md#xray-audit).

**It does not learn?** Follow [My agent does not learn](../guides/why-not-learning.md). To record the
Probes of a team, tick **Training → Settings → Show N advanced settings → Probe the network blocks**.

**Export.** `ppokit-run export` writes the actor one agent runs, sets and attention
included, as one C99 header: keep one state per agent (see
[Ship your agent](../guides/ship-your-agent.md)).

## 7. Make it yours

- Keep at least one shared reward channel.
- `team_critic.features` names one vector block of the actor; the `own`, `team_mean` and
  `team_max` groups of `"critic"` in `task.json` take its width.
- The critic of a team keeps no memory: a `gru` or `lstm` there is refused. Put memory in
  the actor; `team_critic.features` may follow it.
- The team may change size between episodes (a curriculum stage), not within one.

---

← [PPO step by step](ppo-step-by-step.md) · [All the documentation](../README.md)

<!-- SPDX-FileCopyrightText: 2026 benoitfragit
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
