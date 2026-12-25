# Pong

A paddle returns a ball. Five returns win the game, the first miss loses it. This folder is ready to train: nothing to build.

## Run it

Copy this folder to a place where you may write, open a terminal there, and put the `bin` folder of PPOStudio in your `PATH`.

```
ppokit-run train --project . --updates 1000 --until-passed pong_validation
ppokit-run eval --project . --suite pong_confirmation
ppokit-run play --project .
```

Training stops as soon as the agent passes its exam, `pong_validation`. `pong_confirmation` then tries it on other games.
You can also open the folder in `ppokit-studio` and use Train, Evaluate and Play there.

To change the rules, make your own Pong with the C++ SDK: `ppokit-new my_pong --template pong`.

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

## Project files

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
