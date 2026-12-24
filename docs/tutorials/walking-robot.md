# Teach a robot to walk, then to run

[Documentation](../README.md) › Tutorials

![The same robot three times: it limps on one leg, it walks on both, it runs](../images/walking-robot/robot-three-gaits.gif)

A robot with two legs, six motors, and nobody to tell it how to walk. It learns alone, on your computer, without a graphics card.
At first it limps. You find out why, you correct what you asked for, and it runs.

The robot lives in [MuJoCo](https://mujoco.org), a physics engine used in robotics. The program has its own loop: PPOStudio never
runs it, it only takes the place of the pilot, as in [Bring your own loop](your-own-loop.md).

| Step | You will |
|---|---|
| [1](#1-build-the-robot) | build the robot |
| [2](#2-first-try-go-forward) | ask it to go forward, and see it limp |
| [3](#3-why-it-limps) | find out why |
| [4](#4-second-try-a-metronome-and-a-mirror) | make it walk on both legs |
| [5](#5-third-try-run) | make it run |
| [6](#6-look-at-the-code) | read the loop and connect the Studio |
| [7](#7-your-own-robot) | replace the robot with yours |

| Word | Meaning |
|---|---|
| **agent** | the program that learns: it sees numbers and drives the motors |
| **reward** | points the agent gets at each step. It learns to get more of them |
| **weight** | what one reward counts for |
| **update** | one learning step, after 4096 steps of the robot |
| **gait** | a way to move: limp, walk, run |
| **stride** | one step of the right leg, then one of the left leg |

You need Windows or Linux on a usual PC (x86-64), a C++ compiler, CMake, and PPOStudio installed in `$HOME/ppostudio`
(see [Install](../install.md)).

## 1. Build the robot

```sh
cp -r $HOME/ppostudio/share/PPOStudio/examples/walker my_walker
cd my_walker
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$HOME/ppostudio"
cmake --build build --config Release
```

This downloads MuJoCo, ready built (13 MB), and GLFW, for the window, in `build/`. **They belong to this example alone**: PPOStudio does not use them, and
does not build this example. On Linux the window needs the X11 headers (`sudo apt install xorg-dev`). Without a screen, add
`-DWALKER_WINDOW=OFF` to the first `cmake` line: everything works but `--watch`.

## 2. First try: go forward

What do you ask of a robot that must walk? The simplest idea: pay it for going forward, pay it for staying up, and make effort
cost a little. These are the rewards of [task.json](../../examples/walker/task.json):

| Reward | Weight | What the program gives at each step |
|---|---|---|
| `Forward` | 1 | its speed, in metres a second. Above the speed asked for, it goes down again |
| `Upright` | 0.5 | 1 as long as it is up |
| `Effort` | -0.05 | the squares of the six motor commands, added |
| `Rhythm` | 0.5 | nothing in this first try |

```sh
./walker . --gait limp
```

(The first try is called `limp`: you will soon see why.) It takes about 4 minutes. At first the robot falls at once. Then it goes further each time (some lines left out):

```text
update 10: up to 1 m
update 50: up to 12 m
update 100: up to 24 m
update 150: up to 32 m
update 200: up to 36 m
10 tries of 25 seconds: 34 m on average, still up at the end 10 times
the same leg is in front 100 % of the time
```

Look at it:

```sh
./walker . --gait limp --watch
```

![The robot goes forward with the blue leg always in front](../images/walking-robot/robot-limps.gif)

It goes forward, it does not fall, and it is ugly. The blue leg is always in front, and the other one only pushes from behind.

## 3. Why it limps

**The robot did exactly what you asked.** Nobody asked it to use both legs. Early in its learning it found a way to go
forward on one leg, and this was paid. To use the other leg it would first have to fall again, so it stays with what works.

The last line counts it, over ten tries: the same leg is in front **100 % of the time**. For a robot that walks, it is 50 %.

More training did not help here: the same robot, trained two and a half times longer, still limped. What you ask must change.

## 4. Second try: a metronome and a mirror

Two ideas, both in [robot.hpp](../../examples/walker/robot.hpp).

**A metronome.** Eight strides in ten seconds. A beat is half a stride. On one beat the right leg must be in front, on the next beat the left one. The
reward `Rhythm` is positive when the leg of the beat is in front, and negative when it is behind:

```cpp
double const ahead = data_->qpos[RightHip] - data_->qpos[LeftHip];
double const rhythm = std::clamp(2.0 * ahead * std::sin(Beat()), -1.0, 1.0);
```

The robot must hear the metronome, or it could not follow it: the beat is among the numbers it sees (`beat_sin`, `beat_cos`).

**A mirror.** Walking is one step, done with one leg, then the same step with the other. So the agent learns only one step: on a beat, "leg 1"
is the right leg, on the next beat "leg 1" is the left leg. The program swaps them, in what the agent sees and in
what it does:

```cpp
int Swap(int joint) const { return std::sin(Beat()) >= 0.0 ? joint : (joint + 3) % 6; }
```

What one leg learns, the other one knows.

```sh
./walker . --gait walk --fresh
./walker . --gait walk --watch
```

`--fresh` starts from nothing. The first robot is kept in `checkpoints/archive/`.

![The robot walks on both legs](../images/walking-robot/robot-walks.gif)

After about 4 minutes it walks: 29 metres in 25 seconds, still up at the end 10 times out of 10, and each leg is in front half of the
time.

## 5. Third try: run

To run, only two numbers change, in `GaitNamed` of [main.cpp](../../examples/walker/main.cpp): the speed asked for, in metres a second, and the strides a second.

```cpp
if (name == "walk") return {1.2, 0.8};
if (name == "run") return {6.0, 1.6};
```

Nothing to write, `run` is already there:

```sh
./walker . --gait run --fresh
./walker . --gait run --watch
```

![The robot runs](../images/walking-robot/robot-runs.gif)

92 metres in 25 seconds: 13 km/h, still up at the end 10 times out of 10.

**Try your own gait.** Change the two numbers of `run`, build again (`cmake --build build --config Release`), then learn from nothing with
`--fresh`. Give it its 200 updates: after 60, no robot goes far. An agent knows only the gait it learned: `--gait` must be the same when
you learn and when you watch.

These numbers come from Linux. On another system or compiler the same command learns a slightly different robot.

## 6. Look at the code

| File | What it is |
|---|---|
| [robot.hpp](../../examples/walker/robot.hpp) | the robot in MuJoCo: `Step`, `Look`, `Now`. It knows nothing about PPOStudio |
| [main.cpp](../../examples/walker/main.cpp) | the loop, and the agent in it |
| [window.hpp](../../examples/walker/window.hpp) | the window of `--watch` |
| [task.json](../../examples/walker/task.json), [network.json](../../examples/walker/network.json), [training.json](../../examples/walker/training.json) | what the agent sees and does, its networks, its training |
| [walker.xml](../../examples/walker/walker.xml) | the body of the robot, from [dm_control](https://github.com/google-deepmind/dm_control) (Apache 2.0) |

The agent is in the loop with two calls:

```cpp
agent.Act(robot.Look().data(), motors.data());
Robot::Rewards const rewards = robot.Step(motors);
// ...
bool const updated = agent.Learn(rewards.data(), end, robot.Look().data());
```

Open the folder in `ppokit-studio`. **Train** goes on with the gait `run` until you press Stop, and **Play** opens the window. You can see the curve of each reward live, pause the learning, or change a weight while it runs. From a
terminal, `--updates 0` learns until the Studio stops it:
`./walker . --gait run --updates 0 --control ...`. See
[Watch and steer it from the Studio](your-own-loop.md#4-watch-and-steer-it-from-the-studio).

Three settings of `training.json` and `task.json` matter here. `"normalize": "running"` puts angles and speeds on the same scale.
`"value_normalization": "running"` does it for the rewards. `"rollout_steps": 4096` gives several tries to
each update.

## 7. Your own robot

1. Replace `walker.xml` with your MuJoCo model.
2. In `robot.hpp`, change what `Look` shows, what `Step` does and pays, and when `Now` says that it fell.
3. In `task.json`, write the same numbers, in the same order.
4. Start with the simplest reward. **Then watch what it does**, with `--watch`, before you change anything: a curve that rises does not
   say that the robot limps.

A real robot learns in a simulator like this one, never on the machine itself: it falls thousands of times before it walks.

---

← [Bring your own loop](your-own-loop.md) · [All the documentation](../README.md) · [PPO step by step](ppo-step-by-step.md) →

<!-- SPDX-FileCopyrightText: 2026 benoitfragit
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
