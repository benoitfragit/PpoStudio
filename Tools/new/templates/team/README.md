# @NAME@

A PPOStudio project created by `ppokit-new @NAME@ --template team` (or the "Team" card of
"From a template" in the studio). It teaches **MAPPO, teamwork**: three agents in a square
arena must cover three targets, one agent on each. It already trains, and you can watch
the team learn to share the targets.

## The task

| | |
|---|---|
| Agents | 3 (2 in the first stage of the curriculum); all of them run the same actor |
| Observation, per agent | its own place; its teammates (a set, relative places); the targets (a set: relative place, distance, and `target_lead`: how much closer the agent is than its nearest teammate) |
| Action, per agent | `vx`, `vy` (a `gaussian` head) |
| Rewards | `Spread`, shared: how much the team came closer to "one agent on each target"; `AllCovered`, shared: +1 when every target is covered; `Crowding`, the agent's own: -0.02 per step spent too close to a teammate |
| Success | every target covered at the same time, within 50 steps (metric `success`) |
| World | the agents, the targets and the score, for the viewer only: the policy never sees it |

Nobody tells an agent which target is its own. If every agent ran to the nearest target,
two of them would often meet on the same one and the third target would stay empty: the
team succeeds only when the agents take *different* targets.

Two things make this a MAPPO project:

- **One shared actor.** `task.json` declares the team (`"agents": {"min": 2, "max": 3}`); the
  same network decides for each agent from that agent's own observation. Teammates and
  targets are *masked sets*: `network.json` reads them with `entity_encoder`,
  `masked_attention` and `masked_pool`, so the same weights serve two or three agents.
- **A centralized critic.** `"team_critic"` in `network.json` builds the critic's input from
  the actor block `summary` of *every* agent: the agent's own, then the mean and the maximum
  over the team. The critic judges a situation of the whole team; the actors still act from
  what each one sees.

## Build it once

The task is C++ (`task.hpp`), so its libraries are built once. With an installed PPOStudio,
in this folder:

```
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="@PREFIX@"
cmake --build build --config Release
```

The path at the end of the first line is the folder PPOStudio is installed in. The build
copies `@NAME@_environment`, `@NAME@_visualiser` and `ppokit_graph_network` beside
`project.json`: the folder is then ready for `ppokit-run` and `ppokit-studio`. Run the
second command again after each change of the C++ or of `task.json`.

## Train it and watch it learn

```
@TRAIN@
ppokit-run eval --project . --suite @NAME@_confirmation
ppokit-run eval --replay --xray --project . --suite @NAME@_validation
ppokit-viewer --view @NAME@_visualiser --replay checkpoints/evaluation_@NAME@_validation.ppkr
```

Training stops as soon as `@NAME@_validation` passes (every 10 updates: 8 seeds, 4
episodes each, success rate at least 0.9): on three seeds it took 50 to 120 updates, 10 to
20 seconds on two cores. With the curriculum switched on, train with
`--until-curriculum`: training stops when the last stage is passed.
`@NAME@_confirmation` then checks the policy on 32 seeds it never met (success rate at
least 0.8).

What to look at while it learns:

- **Success rate** of the validation suite stays at 0 for the first tens of updates, then
  climbs to 0.9 and more within a few tens of updates.
- **Mean return** climbs from about 0 to more than 2: the `Spread` channel grows first (the
  agents approach the targets), then `AllCovered` appears (they finish), while `Crowding`
  stays small (`ppokit-run rewards --project .` shows the share of each channel).
- In the viewer, an early snapshot shows agents that drift, or two of them (ringed in
  red) on the same target while another target stays grey; a late one shows each agent
  heading for a different target, and the three circles turning green.
  `--history-every 10` keeps a snapshot every 10 updates; the studio's Time machine plays
  them side by side (PageDown, PageUp).
- Press X in the viewer for the Decision X-ray, Tab to change agent: what that agent saw
  (its `target_lead` values) and the value the critic gave.

In `ppokit-studio`: open this folder, press Train, then Evaluate; the viewer opens from the
Time machine ("Play").

## The project folder

| File | What it is |
|------|------------|
| `project.json` | name, the program that trains, evaluates and plays it, its libraries |
| `task.json` | the team, each agent's observation (with two masked sets), the critic's groups, actions, reward channels, metrics, scenario, world |
| `network.json` | the shared actor, the centralized critic and its `team_critic` section, and the observer that feeds the viewer (`network.layout.json`: where the blocks are drawn) |
| `training.json` | PPO parameters |
| `curriculum.json` | two stages (a pair, then the trio), used when `"curriculumEnabled"` of `project.json` is switched on; train it with `--until-curriculum` |
| `eval/validation.json`, `eval/confirmation.json` | evaluation seeds and pass gates; the validation suite runs during training and keeps the best agent (`"best"`) |
| `task.hpp`, `environment.cpp` | the task in C++: arena, observations, rewards; the team adapter for `ppokit-run` |
| `world.hpp`, `visualiser.cpp` | what the viewer receives (one row per agent), and how it is drawn |
| `components/` | component DLLs the network uses |
| `checkpoints/` | training output: `latest.ppokit`, `policy.ppokit`, `metrics.jsonl`, and `best/`, the BEST agent that `ppokit-run play` and `export` use |

## Make it yours

1. Change the game in `task.hpp` (`Reset`, `Step`, `ObserveAgent`) and keep `task.json` in
   step: the layout header `@NAME@_layout.hpp` is generated from it at build time. The agents
   see a new observation only once it has an input in `network.json` too, in the actor.
2. A shared reward is written to every agent's row; an agent's own reward only to its row.
   Keep at least one shared channel: it is what makes the agents a team.
3. The width of the critic's groups `own`, `team_mean` and `team_max` in `task.json` is the
   width of the actor block named by `team_critic.features` (here `summary`, 32).
4. If you add something to see, add it to `world.hpp`, `task.json` "world" and
   `visualiser.cpp`. The world never changes what the policy observes.

A passing unit test does not mean the policy learned: only an evaluation, on seeds
training never sees, says that.

<!-- SPDX-FileCopyrightText: 2026 benoitfragit
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
