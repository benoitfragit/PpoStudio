# Pong

A paddle slides along the bottom of a court and returns a ball that bounces on the left,
right and top walls. The episode succeeds after 5 returns and fails at the first missed
ball. Open `examples/pong/project/` in Studio from the same build. The simulation and
viewer sources are in `examples/pong/src/`.

The start screen of Studio trains this same game in one click, **Watch an AI learn Pong**: the task,
the network and the rewards are those of `project/`, and `demo/` holds only what differs, faster PPO
settings and a stricter validation (every game won).

## Run from the repository

From the repository root, build the runner and both Pong libraries once. A headless
build needs only CMake 3.21+ and a C++17 compiler.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DPPOSTUDIO_BUILD_DESKTOP=OFF
cmake --build build --target ppokit-run pong_environment pong_visualiser
./build/ppokit-run train --project examples/pong/project --updates 1000 --until-passed pong_validation --history-every 25
./build/ppokit-run eval --project examples/pong/project --suite pong_confirmation --replay --xray
```

With Visual Studio, add `--config Release` when building and run `build/Release/ppokit-run.exe`.
The build registers the libraries. Use the runner from that build with `examples/pong/project/`.
The installed example under `share/PPOStudio/examples/pong` has the libraries beside the
project files and works with the installed runner.

To check a decision before training further, change only the observed paddle
position (coordinate 4) and compare the probabilities of left, stay and right.

```sh
./build/ppokit-run xray-shift --project examples/pong/project --policy checkpoints/policy.ppokit --xray-file checkpoints/evaluation_pong_confirmation.xray --record 0 --coordinate 4 --delta 0.1 --lower -1 --upper 1
```

The [sensitivity check](https://benoitfragit.github.io/ppostudio-production/manual.html?page=reference/cli#xray-shift) leaves both the
recording and the policy untouched. To change the input while paused, use the
[interactive viewer](https://benoitfragit.github.io/ppostudio-production/manual.html?page=reference/cli#try-a-shift-in-the-viewer).

Start in `src/task.hpp` for reset, physics and rewards. `src/environment.cpp` connects the task
to PPOKit. `src/world.hpp` and `src/visualiser.cpp` define what the viewer receives and draws.

## The task

| | |
|---|---|
| Observation | `ball_x`, `ball_y`, `paddle_x` in [-1, 1] (the court is the unit square, rescaled); `ball_vx`, `ball_vy` in units of the default ball speed (0.025) |
| Action | `move`, categorical: left, stay, right |
| Rewards | `Hit` +1 for each return, `Miss` -1 for a missed ball |
| Success | 5 returns (metric `success`) |
| Scenario | `ball_speed` in [0.015, 0.035], 0.025 by default |

Each return changes the angle of the ball a little (spin), so a paddle that stays still
cannot succeed.

## Run the installed example

Copy the installed example to a writable folder, open a terminal there and put the
installation's `bin` on your `PATH`.

```
ppokit-run train --project . --updates 1000 --until-passed pong_validation
ppokit-run eval --project . --suite pong_confirmation
ppokit-run play --project .
```

Training stops as soon as the `pong_validation` suite passes (every 10 updates, 8 seeds ×
4 episodes, success rate ≥ 0.95). The update count can vary across platforms.
`pong_confirmation` then evaluates the policy on 32 other seeds (success rate ≥ 0.85).
You can also open the folder in `ppokit-studio` and use Train, Evaluate and Play there.

## Watch it

The task publishes a `world` (the ball, the paddle, the score) that the policy never sees:
it is what `pong_visualiser` draws in `ppokit-viewer`.

```
ppokit-run eval --replay --xray --project . --suite pong_validation
ppokit-viewer --view pong_visualiser --replay checkpoints/evaluation_pong_validation.ppkr
```

`eval --replay` records every step of the evaluation; the viewer plays it back (Space
pauses, the arrows step and change the speed, X opens the Decision X-ray: the probabilities
of left, stay and right at each step). In `ppokit-studio`, the Time machine plays the
snapshots of a training run kept with `--history-every`: an untrained paddle that lets the
ball go, then one that follows it. While a run trains or plays, `ppokit-viewer --view
pong_visualiser` shows it live (the observer `watch` of `network.json` sends the frames).
Adding the world changed nothing the policy learns from: same observation, rewards,
dynamics and trained weights as before.

## Project files

In the repository, the paths below are relative to `examples/pong/project/`.
In the installation, they are relative to `share/PPOStudio/examples/pong/`.

| File | What it is |
|------|------------|
| `project.json` | name, the program that trains, evaluates and plays it, its two libraries |
| `task.json` | observation, actions, reward channels, metric, scenario, world |
| `network.json` | actor (categorical head), critic, and the observer that feeds the viewer |
| `training.json` | PPO parameters |
| `curriculum.json` | two stages of ball speed, used when `"curriculumEnabled"` is switched on |
| `eval/validation.json`, `eval/confirmation.json` | evaluation seeds and pass gates |

<!-- SPDX-FileCopyrightText: 2026 benoitfragit
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
