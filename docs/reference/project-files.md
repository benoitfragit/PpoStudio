# Project files

[Documentation](../README.md) › Reference

A project is one folder. Everything a trained agent needs lives in it, and every file
starts with its schema. Unknown keys are errors, so a typo never changes a layout
silently.

```
mypong/
  project.json            name, the program that runs it, its libraries         ppokit.project/1
  task.json               observation, actions, rewards, metrics, scenario      ppokit.task/1
  network.json            actor, critic, observers                              ppokit.graph/2
  network.layout.json     where the Studio draws the blocks                     ppokit.graph-layout/1
  training.json           PPO settings, optimizer, probes                       ppokit.train/1
  curriculum.json         stages from easy to hard (optional)                   ppokit.curriculum/1
  eval/*.json             evaluation suites                                     ppokit.eval/1
  models.json             named reference policies (optional)                   ppokit.models/1
  components/             component libraries the network uses
  task.hpp, environment.cpp, world.hpp, visualiser.cpp, CMakeLists.txt    the C++ of the task
  mypong_environment.so, mypong_visualiser.so, ppokit_graph_network.so    copied by the build
  checkpoints/            everything training and evaluation write (below)
```

On Windows the libraries end in `.dll`.

## project.json

```json
{
  "schema": "ppokit.project/1",
  "name": "mypong",
  "controlProtocol": "udp/1",
  "program": {
    "executable": "ppokit-run",
    "train": ["train", "--project", "{project}", "--updates", "800", "--history-every", "10", "--probe-every", "10"],
    "evaluate": ["eval", "--project", "{project}"],
    "inference": ["play", "--project", "{project}"]
  },
  "libraries": { "environment": "mypong_environment", "network": "ppokit_graph_network" },
  "externalCurriculum": "curriculum.json",
  "externalCurriculumProgress": "checkpoints/curriculum-status.json",
  "curriculumEnabled": false
}
```

| Key | Meaning |
|---|---|
| `name` | the project's name |
| `program` | what the Studio's Train, Evaluate and Play run. `{project}` stands for the folder. The executable is looked up in the folder, then among the programs of the build, then on the `PATH`. A command left out is not offered |
| `libraries` | the environment and network libraries `ppokit-run` loads, by name (without `lib`, without extension) or path; looked up in the folder, then among the libraries the PPOStudio build registered. An environment that ends in `.py` is a [Python game](#a-game-in-python) |
| `controlProtocol` | `"udp/1"`: the Studio can pause, stop and change weights of a run |
| `externalCurriculum` | the curriculum file; `externalCurriculumProgress` where its progress is written |
| `curriculumEnabled` | `false` switches the curriculum off and keeps its stages; absent means on |

Keys for programs other than `ppokit-run` (older projects with their own executable):
`settings`, `networkEditable`, `journal`, `checkpoints` (`root`, `training`, `policy`,
`training_policy`), `runProfile`, `learnerSettings`.

## task.json

The shape of what the agent sees and does. The C++ layout header (`<name>_layout.hpp`) is
generated from it at build time (`ppokit_bind_task_contract`), and the libraries record a
hash of it: a library built from another `task.json` is refused ("rebuild the libraries").

```json
{
  "schema": "ppokit.task/1",
  "name": "squad",
  "namespace": "squad_example",
  "agents": { "min": 2, "max": 3 },
  "observation": {
    "own": { "fields": ["own_x", "own_y"] },
    "targets": { "set": { "capacity": 3,
                          "fields": ["target_dx", "target_dy", "target_present"],
                          "mask": "target_present" } }
  },
  "critic": { "own": { "size": 32 } },
  "world": { "score": { "fields": ["covered_count", "target_count"] } },
  "actions": { "move": { "head": "gaussian", "names": ["vx", "vy"], "bounds": [-1, 1], "map": "clip" } },
  "rewards": { "Spread": { "label": "Team: closer to one target each", "weight": 1.0 } },
  "metrics": { "success": { "kind": "flag" }, "covered": { "kind": "number" } },
  "scenario": { "team_size": { "type": "int", "range": [2, 3], "default": 3 } }
}
```

| Section | Content |
|---|---|
| `name`, `namespace` | task name; C++ namespace of the generated header |
| `agents` | `min`, `max`: a team when `max` > 1 (MAPPO); absent for one agent |
| `observation` | groups, in order. A group has `fields` (names) or `size` (a count), or is a `set` with `capacity`, `fields` (or `features`) and `mask` (`"none"`, `"last"`, a field name or index). Optional `normalize` ([Training stability](../guides/training-stability.md#observation-normalization)) |
| `critic` | groups the centralized critic of a team reads (`size` each); see [MAPPO](../tutorials/mappo-step-by-step.md) |
| `world` | groups only the viewer and the observers read; the policy never sees them |
| `actions` | groups with a `head`: `gaussian` (`bounds`, `map`: `clip` or `none`), `bernoulli` (`on_zero`), `categorical` (`categories`, optional `mask`: a plain observation group with one flag per category). `names` or `size`. Optional `active`: `{"brake": {"when": "rollout", "above": 0.5}}` (or `at_most`): an inactive component is not drawn and takes no part in the loss |
| `rewards` | channels, in order: `label`, default `weight` (compiled into a C++ environment library: rebuild after a change, or change it on the Task page of the Studio), `potential` (shaping, see [Training stability](../guides/training-stability.md#potential-based-channel)) |
| `metrics` | per-episode values the environment reports: `kind` `flag` (gives `<m>.rate` in evaluations) or `number` (gives `<m>.mean`); optional `label`, `unit` |
| `scenario` | settings a curriculum may change: `type` `float`, `int` (`range`, `default`), `bool`, `enum` (`values`) |
| `contract` | optional name of the environment the networks are trained in (for instance an aircraft and its version); a checkpoint of another contract needs [`transfer`](cli.md#transfer) |

## network.json

The actor, the critic, optional `team_critic`, `components`, `observers` and
`initialization`. Every block: [Network blocks](blocks.md).

## training.json

```json
{
  "schema": "ppokit.train/1",
  "ppo": { "rollout_steps": 512, "minibatch": 64, "epochs": 4, "seed": 1 },
  "optimizer": { "adam": "reference" }
}
```

`ppo` keys, with their default and accepted range. A key left out takes its default.

| Key | Default | Range | Meaning |
|---|---|---|---|
| `gamma` | 0.99 | 0 to 1 | discount of future rewards: how far ahead the agent looks (**Horizon** in the Studio) |
| `lambda` | 0.95 | 0 to 1 | GAE bias/variance trade-off |
| `rollout_steps` | 2048 | 1 to 1048576 | steps collected per update (team steps for a team) |
| `environments` | 1 | 1 to 256 | environments stepped together; the rollout is shared between them |
| `minibatch` | 64 | 1 to 65536 | rows per gradient step |
| `epochs` | 4 | 1 to 100 | passes over the rollout per update |
| `sequence_length` | 16 | 1 to 4096 | steps a network with memory learns through |
| `actor_learning_rate` | 3e-4 | 1e-7 to 0.1 | Adam step of the actor |
| `critic_learning_rate` | 1e-3 | 1e-7 to 0.1 | Adam step of the critic |
| `clip` | 0.2 | 0.01 to 1 | PPO clip range |
| `target_kl` | 0 (off) | 0 to 1 | KL guard: a minibatch beyond 1.5 × target skips its actor step |
| `learning_rate_schedule` | `constant` | `constant`, `kl_adaptive` | see [Training stability](../guides/training-stability.md#step-size) |
| `minimum_actor_learning_rate`, `maximum_actor_learning_rate` | 1e-6, 1e-2 | 1e-7 to 0.1 | bounds of the adaptive rate |
| `entropy_coefficient` | 0 | 0 to 0.5 | bonus for exploring |
| `entropy_schedule` | `constant` | `constant`, `linear`, `exponential` | |
| `final_entropy_coefficient` | 0 | 0 to 0.5 | end value of the schedule |
| `entropy_schedule_updates` | 1000 | 1 to 1e7 | length of the schedule |
| `value_coefficient` | 0.5 | 0.01 to 10 | weight of the value loss when actor and critic share layers |
| `value_normalization` | `none` | `none`, `running` | |
| `value_clip` | 0 (off) | 0 to 100 | |
| `max_gradient_norm` | 0 (off) | 0 to 100 | bound of the global gradient norm |
| `initial_log_std` | -0.5 | -5 to 2 | starting log standard deviation of a Gaussian head |
| `minimum_log_std`, `maximum_log_std` | -5, 2 | -10 to 2, -10 to 5 | bounds of the log standard deviation |
| `seed` | 1 | 0 to 4294967295 | seed of the run |

`optimizer`: `adam` is `reference` (default) or `rltools`, with an optional `epsilon`
(default 1e-8, or 1e-7 for `rltools`). `probes.every`: measure the network blocks of a **team**
every N updates (the Studio's Probes tab); off without the section. A single agent trained by
`ppokit-run` ignores it: use `train --probe-every N`, or **Launch settings → Probes** in Studio. An agent in [your own loop](../tutorials/your-own-loop.md) follows it. A curriculum is not declared
here: it is `curriculum.json`.

A mistyped key is reported with a suggestion, for example
`train.json: ppo.gama: unknown PPO parameter (did you mean 'gamma'?)`.

## A game in Python

`"environment": "game.py"` names a Python file, in the folder of the project, instead of a library. There is nothing to build. The file
has a function `make(render_mode=None)` that returns a Gymnasium environment, or a PettingZoo parallel environment for
a team. [Teach an AI to play Flappy Bird](../tutorials/python-games.md) is the tutorial.

| What | How it works |
|---|---|
| the interpreter | the first that exists: the variable `PPOSTUDIO_PYTHON`, `.venv` or `venv` in the project, the active virtual environment, then `PATH` |
| `observation` | the numbers of the game, in its order; the sizes are checked before the training starts |
| `rewards` | one reward: that of the game. Several: the game gives each one by name in `info["rewards"]`. The weights are those of `task.json` when a new training starts; one that goes on keeps its own, unless `--reward-weights` changes them |
| `metrics` | read by name in the last `info` of an episode. A metric named `steps` needs nothing from the game: it is the length of the episode |
| `agents` | for a team, `min` and `max` are the number of names in `possible_agents` |
| `world` | not allowed: the game draws itself. `play` calls `make(render_mode="human")`. There is no replay |
| a curriculum stage | its `payload` holds arguments of `make()`, such as `{"pipe_gap": 160}` |
| the network library | nothing copies `ppokit_graph_network` into the project: the one installed beside `ppokit-run` is used |
| speed | each environment is a Python process of its own; `environments` near the number of processors is a good start |

## curriculum.json

```json
{
  "schema": "ppokit.curriculum/1",
  "id": "mypong-speed",
  "stages": [
    { "name": "slow", "payload": { "ball_speed": [0.015, 0.02] },
      "promotion": { "source": "episode", "metric": "success", "window": 50, "threshold": 0.8 } },
    { "name": "fast", "payload": { "ball_speed": [0.02, 0.035] },
      "promotion": { "source": "episode", "metric": "success", "window": 50, "threshold": 0.8 } }
  ]
}
```

The environment applies a stage's `payload`; PPOKit never reads it. A stage is promoted
when a window of training episodes reaches the threshold (`"source": "episode"`), by an
evaluation suite, or by a budget of updates. `"auto_advance": false` keeps a stage (a last
stage that must go on training). Train with `--until-curriculum` to stop when the last
stage passes: with `--until-passed` alone, Pong stopped at update 180 still in its first
stage and failed its confirmation.

Rehearsals keep earlier stages in training. `"block_updates"` (top level, default 20) cuts
training into blocks; a stage's `"rehearsal_weights"` gives each stage a number of blocks,
its own included, shared out by a smooth weighted round robin. A weight is a whole number
from 0 to 4294967295; it names the stage itself (at least 1) or an earlier stage (0 or more,
0 when left out). A negative, fractional or non-numeric weight, an unknown name or a later
stage is refused when the curriculum is read, the stage and the value named:

```json
{ "name": "hard", "rehearsal_weights": { "easy": 1, "medium": 1, "hard": 3 },
  "promotion": { "source": "evaluation", "suite": "hard_validation", "metric": "success.rate", "threshold": 0.9 } }
```

`"rehearsal_clock"` (top level) says where the blocks are counted from. `"stage"`, the
default, restarts the cycle at every promotion: a stage promoted within its first blocks
never reaches the rehearsals placed late in its cycle, and stages that pass quickly one after
another can train for a long time without rehearsing at all. `"run"` counts the blocks from
the start of the run, so the cycle goes on across promotions and each rehearsal keeps its
share however fast the stages pass; updates trained with the curriculum switched off are not
counted. Changing the clock changes the plan, and a run resumes only under the plan it
started with: to change it, start again from a `transfer`red checkpoint
(`train --resume --curriculum-stage NAME`).

The same holds for any change of the file (a threshold, a window, a payload): the progress
saved with a checkpoint belongs to the curriculum as it was, and a resumed `train` refuses it
(`saved state belongs to another curriculum plan`). `train --restart-curriculum` keeps the
trained agent and starts the changed curriculum again at the stage the training had reached
(by its name; at the stage after it when it was the last and passed; at the first stage when
the name is gone), or at `--curriculum-stage NAME`. Studio does this at the next **Train**
after you change the curriculum. The progress kept while the curriculum is switched off
follows the same rule when it is switched on again.

The schedule applies from the update a stage is promoted at: its first block may be a
rehearsal, and a run stopped right after the promotion resumes on the same block (a state
saved there by PPOStudio 0.4.0, which kept the new stage for that update, still resumes). A
completed curriculum stays on its final stage. An episode played in a rehearsal block trains
the policy like any other but never counts for the episode window of the stage being learned.
A campaign during training plays the stage being learned, even in a rehearsal block: the BEST
it promotes keeps that stage beside the training state, and `eval --best` replays it.

## eval/*.json: evaluation suites

```json
{
  "schema": "ppokit.eval/1",
  "suite": "mypong_validation",
  "seeds": [2001, 2002, 2003, 2004, 2005, 2006, 2007, 2008],
  "episodes": 4,
  "policy": "deterministic",
  "during_training": { "every_updates": 10 },
  "gates": { "success.rate": ">= 0.95" },
  "best": [
    { "metric": "success.rate", "prefer": "higher" },
    { "metric": "mean_return", "prefer": "higher" }
  ]
}
```

| Key | Meaning |
|---|---|
| `suite` | its name, used by `--suite` and `--until-passed` |
| `seeds` | a list, or `{"first": 7001, "count": 32}`; keep them apart from training |
| `episodes` | episodes per seed |
| `policy` | `deterministic` (the only value) |
| `gates` | conditions to pass: `">= x"` or `"<= x"` on a metric |
| `during_training` | `{"every_updates": N}`: a campaign runs every N updates and after the last one |
| `goal` | further conditions, in the gates' form, for `--until-passed` to stop |
| `best` | ordered criteria `[{"metric": ..., "prefer": "higher"|"lower"}]`: a passing campaign of a training that ranks above the current BEST replaces it, so the suite needs `during_training`. One suite per project may declare it; every template has one |
| `environment_scope` | `campaign` or `seed` |

Metrics: the built-in `mean_return`, `success_rate` (share of episodes that *terminated*),
`truncation_rate`, `mean_length`; and for each metric `m` of `task.json`, `m.rate` (a flag)
and `m.mean` (a number). In the templates, success is `success.rate`.

## checkpoints/

Written by `ppokit-run`. You can delete the folder to start over (or use `train --fresh`,
which archives it).

| Path | What | Written by |
|---|---|---|
| `latest.ppokit` | the training state: both networks, optimizers, random state (`ppokit.artifact/1`) | train; what train resumes |
| `policy.ppokit` | the actor alone, of the same update | train; what eval uses by default |
| `generation.json` | the published update: digests of both files, reward weights, environment state (`ppokit.generation/2`) | train |
| `environment_state/<update>.json` | the environment and curriculum state saved with a checkpoint (`ppokit.environment_state/1`) | train |
| `metrics.jsonl` | the run journal, one JSON line per event (`ppokit.run/1`) | train |
| `reward_weights.json` | the rewards whose weight was changed on the Task page and that no training took yet | the Studio, until the next Train |
| `reward_estimate.json` | the longest episode typed on the Task page, for the estimate of each reward; `train --fresh` leaves it | the Studio |
| `curriculum-status.json` | the curriculum's progress (`ppokit.curriculum-status/1`) | train with a curriculum |
| `best/` | the BEST: `policy.ppokit`, `training.ppokit`, and the manifest `<suite>.json` (`ppokit.best/2`); `best/stages/<stage>/` keeps the BEST of each curriculum stage left behind | a passing campaign that ranks above it |
| `evaluation_<suite>.json` | the last evaluation report of a suite | eval |
| `evaluation_<suite>.ppkr`, `.xray` | its replay and Decision X-ray | `eval --replay [--xray]` |
| `history/<update>/policy.ppokit`, `context.json`; `history/index.json` | the learning history (`ppokit.history/1`) | `train --history-every` |
| `timeline/<suite>/<update>.ppkr`, `.xray`, `timeline.json` | the timeline (`ppokit.timeline/1`) | `timeline` |
| `tune/summary.json`, `tune/base/`, `tune/runs/` | the last search (`ppokit.tune/1`), the snapshot of the project it searched, its runs | `tune` |
| `report.html` | the HTML report | `report` |
| `archive/run-<date>-<time>/` | a former run | `train --fresh` |

A checkpoint records the identity of what it was trained for: task hash, graph hash,
blocks, sizes. Loading it with another `task.json` or `network.json` is refused, and the
message says what changed. A structural change of the network makes old checkpoints
unusable on purpose; train with `--fresh`. Options that are off keep the identity: an
unchanged graph keeps its checkpoints.

## Other formats

| Schema | File |
|---|---|
| `ppokit.xray/1` | Decision X-ray beside a replay |
| `ppokit.bench/1` | `bench --json` |
| `ppokit.sweep/1`, `ppokit.sweep-summary/1` | sweep spec and its `summary.json` |
| `ppokit.component/1` | manifest of a component library |

<!-- SPDX-FileCopyrightText: 2026 benoitfragit
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
