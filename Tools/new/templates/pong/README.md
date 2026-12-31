# @NAME@

A PPOStudio project created by `ppokit-new @NAME@ --template pong` (or the "Pong" card of
"From a template" in the studio). It teaches **PPO with a discrete action**: a paddle slides
along the bottom of a court and returns a ball that bounces on the walls. It already
trains, and you can watch it play.

## The task

| | |
|---|---|
| Observation | `ball_x`, `ball_y`, `ball_vx`, `ball_vy`, `paddle_x` |
| Action | `move`, one choice among three (a `categorical` head): left, stay, right |
| Rewards | `Hit` +1 for each return, `Miss` -1 for a missed ball |
| Success | 5 returns (metric `success`); the first missed ball ends the episode |
| World | the ball, the paddle and the score, for the viewer only: the policy never sees it |

Each return changes the angle of the ball a little, so a paddle that stays still loses.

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
episodes each, success rate at least 0.95): usually between 100 and 300 updates, a few
seconds. With the curriculum switched on, train with `--until-curriculum`: training stops
when the last stage is passed. `@NAME@_confirmation` then checks the policy on 32 seeds it
never met.

What to look at while it learns:

- **Mean return** starts near -1 (the first ball is missed) and climbs to 5 (five returns).
- **Entropy** of the action falls: the three choices start equally likely, then the policy
  commits to one of them at each step.
- In the viewer, an early snapshot shows a paddle that drifts while the ball falls beside
  it; a late one follows the ball and waits under it. `--history-every 10` keeps a snapshot
  every 10 updates; the studio's Time machine plays them side by side (PageDown, PageUp).
- Press X in the viewer for the Decision X-ray: the probability of left, stay and right at
  each step, and the value the critic expects.

In `ppokit-studio`: open this folder, press Train, then Evaluate; the viewer opens from the
Time machine ("Play").

## The project folder

| File | What it is |
|------|------------|
| `project.json` | name, the program that trains, evaluates and plays it, its libraries |
| `task.json` | observation, actions, reward channels, metric, scenario, world |
| `network.json` | actor (a `categorical_head`), critic, and the observer that feeds the viewer (`network.layout.json`: where the blocks are drawn) |
| `training.json` | PPO parameters |
| `curriculum.json` | two stages of ball speed, used when `"curriculumEnabled"` of `project.json` is switched on; train it with `--until-curriculum` |
| `eval/validation.json`, `eval/confirmation.json` | evaluation seeds and pass gates; the validation suite runs during training and keeps the best agent (`"best"`) |
| `task.hpp`, `environment.cpp` | the task in C++: physics, observation, rewards; the thin adapter for `ppokit-run` |
| `world.hpp`, `visualiser.cpp` | what the viewer receives, and how it is drawn |
| `components/` | component DLLs the network uses |
| `checkpoints/` | training output: `latest.ppokit`, `policy.ppokit`, `metrics.jsonl`, and `best/`, the BEST agent that `ppokit-run play` and `export` use |

## Make it yours

1. Change the game in `task.hpp` (`Reset`, `Step`) and keep `task.json` in step: the layout
   header `@NAME@_layout.hpp` is generated from it at build time. The agent sees a new
   observation only once it has an input in `network.json` too, in the actor and in the critic.
2. A discrete action is a `categorical` group of `task.json` (`"categories": K`) and a
   `categorical_head` in `network.json`; the task receives the number of the choice.
3. If you add something to see, add it to `world.hpp`, `task.json` "world" and
   `visualiser.cpp`. The world never changes what the policy observes.

A passing unit test does not mean the policy learned: only an evaluation, on seeds
training never sees, says that.

<!-- SPDX-FileCopyrightText: 2026 benoitfragit
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
