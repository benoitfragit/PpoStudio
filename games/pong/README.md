# pong

A paddle slides along the bottom of a court and returns a ball that bounces on the left,
right and top walls. The episode succeeds after 5 returns and fails at the first missed
ball. It is the PPO example of PPOStudio: the CI trains it to check that the learner still
learns, and the release ships it ready to train.

The project was started with `ppokit-new pong` and keeps the same layout.

## The task

| | |
|---|---|
| Observation | `ball_x`, `ball_y`, `ball_vx`, `ball_vy`, `paddle_x` (the court is the unit square) |
| Action | `move`, categorical: left, stay, right |
| Rewards | `Hit` +1 for each return, `Miss` -1 for a missed ball |
| Success | 5 returns (metric `success`) |
| Scenario | `ball_speed` in [0.015, 0.035], 0.025 by default |

Each return changes the angle of the ball a little (spin), so a paddle that stays still
cannot succeed.

## Train it

From this folder:

```
ppokit-run train --project . --updates 1000 --until-passed pong_validation
ppokit-run eval --project . --suite pong_confirmation
ppokit-run play --project .
```

Training stops as soon as the `pong_validation` suite passes (every 10 updates, 8 seeds ×
4 episodes, success rate ≥ 0.95), usually after a few hundred updates and a few seconds.
`pong_confirmation` then evaluates the policy on 32 other seeds (success rate ≥ 0.85).
You can also open the folder in `ppokit-studio` and use Train, Evaluate and Inference there.

The installed folder is self-contained (the two libraries are inside it) and may be
read-only: copy it anywhere first, since training writes `checkpoints/` beside `project.json`.

## The project folder

| File | What it is |
|------|------------|
| `project.json` | name, the program that trains, evaluates and plays it, its two libraries |
| `task.json` | observation, actions, reward channels, metric, scenario |
| `network.json` | actor (categorical head) and critic |
| `training.json` | PPO parameters |
| `curriculum.json` | two stages of ball speed, used when `"curriculumEnabled"` is switched on |
| `eval/validation.json`, `eval/confirmation.json` | evaluation seeds and pass gates |
| `task.hpp`, `environment.cpp` | the task in C++ (source tree only) |
